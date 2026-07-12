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

CLASSES = ('car', 'truck', 'trailer', 'bus', 'construction_vehicle',
           'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone',
           'barrier')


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


def calculate_distance_ap(all_preds, all_gts, dist_threshold=2.0):
    """
    基于中心点距离匹配的 mAP 计算
    dist_threshold: 距离阈值（米），NuScenes 常用 0.5m, 1.0m, 2.0m, 4.0m
    """
    all_labels_list = [g['labels'] for g in all_gts if len(g['labels']) > 0]
    if not all_labels_list:
        return 0
    unique_labels = np.unique(np.concatenate(all_labels_list))
    aps = []
    class_name = ['big_car', 'small_car', 'pedestrian', 'general_object']

    for i, label in enumerate(unique_labels):
        scores, tps, fps = [], [], []
        total_gts = sum([sum(g['labels'] == label) for g in all_gts])

        if total_gts == 0:
            continue

        for p, g in zip(all_preds, all_gts):
            p_mask = p['labels'] == label
            g_mask = g['labels'] == label

            if not p_mask.any():
                continue

            p_centers = p['boxes'].gravity_center[p_mask][:, :2]
            p_score = p['scores'][p_mask]

            if not g_mask.any():
                fps.extend([1] * len(p_centers))
                tps.extend([0] * len(p_centers))
                scores.extend(p_score.tolist())
                continue

            g_centers = g['boxes'].gravity_center[g_mask][:, :2]

            dists = torch.cdist(p_centers, g_centers, p=2)

            sort_idx = np.argsort(-p_score)
            matched_gts = set()

            for idx in sort_idx:
                min_dist, argmin_dist = dists[idx].min(dim=0)
                if min_dist < dist_threshold and argmin_dist.item() not in matched_gts:
                    tps.append(1)
                    fps.append(0)
                    matched_gts.add(argmin_dist.item())
                else:
                    tps.append(0)
                    fps.append(1)
                scores.append(p_score[idx])

        scores = np.array(scores)
        tps = np.array(tps)
        fps = np.array(fps)

        sort_indices = np.argsort(-scores)
        tps = np.cumsum(tps[sort_indices])
        fps = np.cumsum(fps[sort_indices])

        recalls = tps / total_gts
        precisions = tps / (tps + fps)

        ap = np.trapz(precisions, recalls) if len(recalls) > 0 else 0
        aps.append(ap)
        print(f"Class {class_name[i]} AP@{dist_threshold}m: {ap:.4f}")

    return np.mean(aps) if aps else 0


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

        thresholds = [0.5, 1.0, 2.0, 4.0]
        mAPs = []
        for d_thresh in thresholds:
            print(f"\n--- Calculating AP for Distance Threshold: {d_thresh}m ---")
            current_map = calculate_distance_ap(
                all_preds, all_gts, dist_threshold=d_thresh)
            mAPs.append(current_map)

        final_nusc_map = np.mean(mAPs)
        print(f"\n" + "=" * 30)
        print(f"Final NuScenes Style mAP: {final_nusc_map:.4f}")
        print("=" * 30)

        if args.out:
            import pickle
            print(f"Saving results to {args.out}")
            mmcv.dump(all_preds, args.out)


if __name__ == '__main__':
    main()
