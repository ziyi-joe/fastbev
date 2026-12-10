# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import warnings

import mmcv
import torch
import torch.distributed as dist
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDistributedDataParallel
from mmcv.parallel.scatter_gather import scatter_kwargs
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

import mmdet
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed
from mmdet.datasets import replace_ImageToTensor
from nuscenes.utils.geometry_utils import transform_matrix

if mmdet.__version__ > '2.23.0':
    from mmdet.utils import setup_multi_processes
else:
    from mmdet3d.utils import setup_multi_processes

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg

import numpy as np
from tqdm import tqdm

from mmdet3d.core.bbox.structures.utils import xywhr2xyxyr
from mmdet3d.ops.iou3d.iou3d_utils import boxes_iou_bev

CLASSES = ('car', 'truck', 'trailer', 'bus', 'construction_vehicle',
           'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
           'barrier')
CLASS_NAMES = ('big_car', 'small_car', 'pedestrian', 'general_object')
IOU_THRESHOLDS = (0.3, 0.5, 0.7)


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet3D multi-GPU evaluation')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation.')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, e.g., "bbox"')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--no-aavt',
        action='store_true',
        help='Do not align after view transformer.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='max number of samples to evaluate (across all ranks)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation (deprecated, use --eval-options).')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, kwargs for dataset.evaluate()')
    parser.add_argument(
        '--launcher',
        choices=['pytorch', 'slurm', 'mpi'],
        default='pytorch',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.eval_options:
        raise ValueError(
            '--options and --eval-options cannot be both specified, '
            '--options is deprecated in favor of --eval-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --eval-options')
        args.eval_options = args.options
    return args


def _select_boxes(boxes, mask):
    """按 numpy/torch mask 取出 3D 框。"""
    mask_t = torch.as_tensor(
        np.ascontiguousarray(mask), device=boxes.tensor.device).bool()
    return boxes[mask_t]


def pairwise_bev_iou(boxes_a, boxes_b):
    """旋转框 BEV IoU，形状 (Na, Nb)。

    ``.bev`` 是 XYWHR（中心、长宽、yaw）。CUDA kernel 需要 XYXYR。
    相交面积除以并集面积，朝向参与计算。
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return boxes_a.tensor.new_zeros((len(boxes_a), len(boxes_b)))
    bev_a = xywhr2xyxyr(boxes_a.bev).float().cuda().contiguous()
    bev_b = xywhr2xyxyr(boxes_b.bev).float().cuda().contiguous()
    return boxes_iou_bev(bev_a, bev_b).cpu()


def _class_name(label):
    label = int(label)
    if 0 <= label < len(CLASS_NAMES):
        return CLASS_NAMES[label]
    return str(label)


def _average_precision(scores, tps, fps, total_gts):
    """按分数从高到低做 all-point interpolated AP。没有预测时 AP 为 0。

    精度先取右侧最大值包络，再对召回从 0 积到 1。这样第一次命中之前的面积也会算进去。
    """
    if total_gts == 0 or len(scores) == 0:
        return 0.0
    scores = np.asarray(scores, dtype=np.float64)
    tps = np.asarray(tps, dtype=np.float64)
    fps = np.asarray(fps, dtype=np.float64)
    order = np.argsort(-scores, kind='mergesort')
    tps = np.cumsum(tps[order])
    fps = np.cumsum(fps[order])
    recalls = tps / total_gts
    precisions = tps / np.maximum(tps + fps, 1e-8)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1])
    return float(ap)


def _match_frame(scores, ious, iou_threshold):
    """同一帧、同一类内按分数贪心匹配。每个 GT 最多配一个预测。"""
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    tps, fps, out_scores = [], [], []
    if ious is None:
        for idx in order:
            tps.append(0)
            fps.append(1)
            out_scores.append(float(scores[idx]))
        return tps, fps, out_scores

    matched = torch.zeros(ious.shape[1], dtype=torch.bool)
    for idx in order:
        row = ious[idx].clone()
        row[matched] = -1
        max_iou, gt_idx = row.max(dim=0)
        if float(max_iou) >= iou_threshold:
            tps.append(1)
            fps.append(0)
            matched[gt_idx] = True
        else:
            tps.append(0)
            fps.append(1)
        out_scores.append(float(scores[idx]))
    return tps, fps, out_scores


def calculate_bev_iou_ap(all_preds, all_gts, iou_thresholds=IOU_THRESHOLDS):
    """用旋转 BEV IoU 匹配，再按阈值算各类 AP。

    返回 (mAP, per_class_ap)。per_class_ap[label][thr] 是该类在该 IoU 下的 AP。
    每个 GT 只会被分数最高、且 IoU 达到阈值的预测匹配一次。
    """
    all_labels_list = [g['labels'] for g in all_gts if len(g['labels']) > 0]
    if not all_labels_list:
        return 0.0, {}
    unique_labels = np.unique(np.concatenate(all_labels_list))
    iou_thresholds = tuple(iou_thresholds)

    # 每个类先算一次 IoU，多个阈值共用
    class_frames = {}
    for label in unique_labels:
        total_gts = 0
        frames = []
        for pred, gt in zip(all_preds, all_gts):
            g_mask = gt['labels'] == label
            total_gts += int(np.count_nonzero(g_mask))
            p_mask = pred['labels'] == label
            if not np.any(p_mask):
                continue
            scores = np.asarray(pred['scores'][p_mask], dtype=np.float64)
            if not np.any(g_mask):
                frames.append((scores, None))
                continue
            ious = pairwise_bev_iou(
                _select_boxes(pred['boxes'], p_mask),
                _select_boxes(gt['boxes'], g_mask))
            frames.append((scores, ious))
        class_frames[int(label)] = (frames, total_gts)

    per_class_ap = {}
    aps = []
    for thr in iou_thresholds:
        print(f"\n--- Calculating AP for BEV IoU Threshold: {thr:.2f} ---")
        thr_aps = []
        for label in unique_labels:
            label = int(label)
            frames, total_gts = class_frames[label]
            if total_gts == 0:
                continue
            scores, tps, fps = [], [], []
            for frame_scores, ious in frames:
                ftps, ffps, fscores = _match_frame(frame_scores, ious, thr)
                tps.extend(ftps)
                fps.extend(ffps)
                scores.extend(fscores)
            ap = _average_precision(scores, tps, fps, total_gts)
            per_class_ap.setdefault(label, {})[thr] = ap
            thr_aps.append(ap)
            aps.append(ap)
            print(f"Class {_class_name(label)} AP@IoU={thr:.2f}: {ap:.4f}")
        if thr_aps:
            print(f"mAP@IoU={thr:.2f}: {float(np.mean(thr_aps)):.4f}")

    mean_ap = float(np.mean(aps)) if aps else 0.0
    return mean_ap, per_class_ap


def main():
    args = parse_args()

    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None

    # 初始化分布式环境
    init_dist(args.launcher, **cfg.dist_params)
    rank, world_size = get_dist_info()

    test_dataloader_default_args = dict(
        samples_per_gpu=1, workers_per_gpu=2, dist=True, shuffle=False)

    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        if cfg.data.test_dataloader.get('samples_per_gpu', 1) > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(
                cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        if cfg.data.test_dataloader.get('samples_per_gpu', 1) > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    test_loader_cfg = {
        **test_dataloader_default_args,
        **cfg.data.get('test_dataloader', {})
    }

    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(dataset, **test_loader_cfg)

    if not args.no_aavt:
        if '4D' in cfg.model.type:
            cfg.model.align_after_view_transfromation = True
    if 'num_proposals_test' in cfg and cfg.model.type == 'DAL':
        cfg.model.pts_bbox_head.num_proposals = cfg.num_proposals_test
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))

    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)

    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    if 'CLASSES' in checkpoint.get('meta', {}):
        model.CLASSES = checkpoint['meta']['CLASSES']
    else:
        model.CLASSES = dataset.CLASSES
    if 'PALETTE' in checkpoint.get('meta', {}):
        model.PALETTE = checkpoint['meta']['PALETTE']
    elif hasattr(dataset, 'PALETTE'):
        model.PALETTE = dataset.PALETTE

    model = MMDistributedDataParallel(
        model.cuda(),
        device_ids=[torch.cuda.current_device()],
        broadcast_buffers=False)

    if rank == 0:
        print(f"Starting multi-GPU evaluation with {world_size} GPUs")

    model.eval()
    local_preds = []
    local_gts = []

    max_samples = args.max_samples
    total_processed = 0

    for i, data in enumerate(tqdm(data_loader, disable=(rank != 0))):
        # 全局样本数限制：每张卡处理的帧数 * world_size
        if max_samples is not None and total_processed * world_size >= max_samples:
            break

        with torch.no_grad():
            # Manually scatter to unwrap DataContainers (PyTorch 1.13 DDP.forward
            # uses internal _to_kwargs which does not unwrap mmcv DataContainers)
            _, kwargs = scatter_kwargs(
                (), dict(return_loss=False, rescale=True, **data),
                [torch.cuda.current_device()])
            result, bev_map, instance_map = model.module(**kwargs[0])

        local_preds.append({
            'boxes': result[0]['boxes_3d'].to('cpu'),
            'scores': result[0]['scores_3d'].cpu().numpy(),
            'labels': result[0]['labels_3d'].cpu().numpy()
        })
        local_gts.append({
            'boxes': data['gt_bboxes_3d'].data[0][0],
            'labels': data['gt_labels_3d'].data[0][0].cpu().numpy()
        })
        total_processed += 1

    # 跨卡收集结果到 rank 0
    all_preds_gathered = [None] * world_size
    all_gts_gathered = [None] * world_size
    dist.all_gather_object(all_preds_gathered, local_preds)
    dist.all_gather_object(all_gts_gathered, local_gts)

    if rank == 0:
        # 按顺序合并：rank0[0], rank1[0], rank0[1], rank1[1], ... (与 DistributedSampler 对齐)
        all_preds = []
        all_gts = []
        max_len = max(len(p) for p in all_preds_gathered)
        for idx in range(max_len):
            for r in range(world_size):
                if idx < len(all_preds_gathered[r]):
                    all_preds.append(all_preds_gathered[r][idx])
                    all_gts.append(all_gts_gathered[r][idx])

        final_map, per_class_ap = calculate_bev_iou_ap(
            all_preds, all_gts, iou_thresholds=IOU_THRESHOLDS)
        print("\n" + "=" * 30)
        print(f"Final BEV IoU mAP "
              f"@ {', '.join(f'{t:.2f}' for t in IOU_THRESHOLDS)}: "
              f"{final_map:.4f}")
        print("=" * 30)
        header = "Class".ljust(16) + "".join(
            f"IoU@{t:.2f}".rjust(10) for t in IOU_THRESHOLDS)
        print(header)
        for label, ap_by_thr in per_class_ap.items():
            row = _class_name(label).ljust(16)
            row += "".join(
                f"{ap_by_thr.get(t, 0.0):.4f}".rjust(10)
                for t in IOU_THRESHOLDS)
            print(row)

        if args.out:
            import pickle
            print(f"Saving results to {args.out}")
            mmcv.dump(all_preds, args.out)


if __name__ == '__main__':
    main()
