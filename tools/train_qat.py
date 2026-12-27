# Weight-tuning entry. tools/train.py is unchanged.
# Builds the hardware-aligned 2D and 3D DAL graphs and runs the FastBEV loss.
# Quant scales stay frozen. The float backbone and head stay frozen.
from __future__ import division

import os
import sys
import time
from os import path as osp

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import json

import mmcv
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (HOOKS, DistSamplerSeedHook, EpochBasedRunner, Hook,
                         OptimizerHook, build_optimizer, build_runner,
                         get_dist_info, init_dist, load_checkpoint)
from mmcv.utils import build_from_cfg

from mmdet import __version__ as mmdet_version
from mmdet.apis import set_random_seed
from mmdet.datasets import build_dataloader, replace_ImageToTensor
from mmdet.utils import get_root_logger
from mmseg import __version__ as mmseg_version

import bst_dal
import qat_bst_resize  # noqa: F401  registers bst.Resize
from mmdet3d import __version__ as mmdet3d_version
from mmdet3d.datasets import build_dataset as build_dataset3d
from mmdet3d.models import build_model
from mmdet3d.utils import collect_env, get_root_logger as get_mmdet3d_logger

from train import parse_args
from eval_dianchuang_metrics import IGNORE, evaluate_predictions, print_report


class QATMapEvalHook(Hook):
    """Run the Dianchuang val mAP on the attached QAT graphs."""

    def __init__(self, dataloader, interval=2000):
        self.dataloader = dataloader
        self.interval = int(interval)
        self._last_eval_iter = None

    def before_run(self, runner):
        self._evaluate(runner, 0)

    def after_train_iter(self, runner):
        cur = runner.iter + 1
        if self.interval > 0 and cur % self.interval == 0:
            self._evaluate(runner, cur)

    def after_run(self, runner):
        cur = runner.iter
        if self._last_eval_iter != cur:
            self._evaluate(runner, cur)

    def _evaluate(self, runner, cur_iter):
        if self._last_eval_iter == cur_iter:
            return
        model = runner.model
        was_training = model.training
        model.eval()
        preds, gts = [], []
        dataset = self.dataloader.dataset
        runner.logger.info(
            'QAT val mAP at iter %d on %d frames', cur_iter, len(dataset))
        for data in self.dataloader:
            with torch.no_grad():
                result = model(return_loss=False, rescale=True, **data)
            if isinstance(result, tuple):
                result = result[0]
            labels = result[0]['labels_3d'].cpu().numpy()
            scores = result[0]['scores_3d'].cpu().numpy()
            boxes = result[0]['boxes_3d']
            keep = np.where(labels != IGNORE)[0]
            p_boxes = boxes[keep]
            p_centers = p_boxes.gravity_center[:, :2].detach().cpu().numpy().astype(
                np.float32)
            p_tensor = p_boxes.tensor.detach().cpu().numpy().astype(np.float32)
            if len(p_tensor):
                p_tensor[:, :2] = p_centers

            gt_labels = data['gt_labels_3d'].data[0][0].cpu().numpy()
            gt_boxes = data['gt_bboxes_3d'].data[0][0]
            g_keep = np.where(gt_labels != IGNORE)[0]
            g_boxes = gt_boxes[g_keep]
            g_centers = g_boxes.gravity_center[:, :2].detach().cpu().numpy().astype(
                np.float32)
            g_tensor = g_boxes.tensor.detach().cpu().numpy().astype(np.float32)
            if len(g_tensor):
                g_tensor[:, :2] = g_centers

            preds.append({
                'centers': p_centers,
                'tensor': p_tensor,
                'scores': scores[keep],
                'labels': labels[keep],
            })
            gts.append({
                'centers': g_centers,
                'tensor': g_tensor,
                'labels': gt_labels[g_keep],
            })

        res = evaluate_predictions(preds, gts)
        res['iter'] = cur_iter
        res['frames'] = len(preds)
        print_report('qat_iter_{}'.format(cur_iter), res)
        runner.logger.info(
            'QAT val iter %d Overall mAP: %.4f | small_car=%.4f big_car=%.4f pedestrian=%.4f',
            cur_iter,
            res['mAP'],
            res['per_class']['small_car']['AP'] or 0.0,
            res['per_class']['big_car']['AP'] or 0.0,
            res['per_class']['pedestrian']['AP'] or 0.0,
        )
        out_dir = osp.join(runner.work_dir, 'eval_map')
        mmcv.mkdir_or_exist(out_dir)
        out_path = osp.join(out_dir, 'iter_{}.json'.format(cur_iter))
        with open(out_path, 'w') as f:
            json.dump(res, f, indent=2)
        runner.logger.info('Wrote %s', out_path)
        runner.log_buffer.output['mAP'] = float(res['mAP'])
        runner.log_buffer.ready = True
        self._last_eval_iter = cur_iter
        if was_training:
            model.train()


def _tuning_accelerator(config_path, onnx_path, json_path, result_path):
    """Weight tuning on an already aligned graph. Scales stay frozen."""
    return bst_dal.get_accelerator(
        config_path=config_path,
        acceleration_result_path=result_path,
        onnx_path=onnx_path,
        standard_json_path=json_path,
        stand_quantization_json_path=json_path,
        skip_hw_align=True,
        qat_stage_config={},
        tuning_stage_config=dict(
            algorithm='std',
            qdq_method='all_ste',
            enable_qat_int_th=32,
            memory_save=False,
            total_iter=10**9,
        ),
    )


def attach_qat(model, work_dir, cfg):
    """Freeze the float network and hang the two aligned DAL graphs on it."""
    for param in model.parameters():
        param.requires_grad = False
    os.makedirs(work_dir, exist_ok=True)
    acc_2d = _tuning_accelerator(
        cfg.qat_2d_config, cfg.qat_2d_onnx, cfg.qat_2d_json,
        osp.join(work_dir, 'tune_2d'))
    acc_3d = _tuning_accelerator(
        cfg.qat_3d_config, cfg.qat_3d_onnx, cfg.qat_3d_json,
        osp.join(work_dir, 'tune_3d'))
    model.qat_2d_model = acc_2d.set_model(None)
    model.qat_3d_model = acc_3d.set_model(None)
    return acc_2d, acc_3d


def freeze_except(qat_model, onnx_path, keep_node_substrings):
    """Train DAL initializers whose ONNX consumer node matches a substring.

    Weights live on ``initializers``, named after the ONNX tensor. Matching the
    consumer node keeps ``onnx::Conv_*`` weights that belong to ``/bbox_head/``.
    """
    import onnx
    from collections import defaultdict

    graph = onnx.load(onnx_path, load_external_data=False).graph
    consumers = defaultdict(list)
    for node in graph.node:
        for inp in node.input:
            consumers[inp].append(node.name)
    keep_torch = {}
    for onnx_name, torch_name in qat_model.initializer_name_map.items():
        used_by = ' '.join(consumers.get(onnx_name, []))
        if any(s in used_by or s in onnx_name for s in keep_node_substrings):
            keep_torch[torch_name] = f'{onnx_name} <- {used_by}'
    kept = []
    n_freeze = 0
    for pname, param in qat_model.named_parameters():
        leaf = pname.rsplit('.', 1)[-1]
        train = leaf in keep_torch
        param.requires_grad = train
        if train:
            kept.append(keep_torch[leaf])
        else:
            n_freeze += 1
    return kept, n_freeze


def train_detector_qat(model, dataset, cfg, accelerators, distributed=False,
                       validate=False, timestamp=None, meta=None):
    logger = get_root_logger(log_level=cfg.log_level)
    dataset = dataset if isinstance(dataset, (list, tuple)) else [dataset]
    data_loaders = [
        build_dataloader(
            ds,
            cfg.data.samples_per_gpu,
            cfg.data.workers_per_gpu,
            len(cfg.gpu_ids),
            dist=distributed,
            seed=cfg.seed,
            shuffle=cfg.get('shuffle', True)) for ds in dataset
    ]

    if distributed:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
            find_unused_parameters=cfg.get('find_unused_parameters', False))
    else:
        model = MMDataParallel(
            model.cuda(cfg.gpu_ids[0]), device_ids=cfg.gpu_ids)

    # Optimizer sees only DAL parameters. set_optimizer then adds the scales.
    # Re-apply the subset freeze after set_optimizer. Tuning does not turn
    # requires_grad back on, but the flags have to be final before the first step.
    optimizer = build_optimizer(model, cfg.optimizer)
    for accelerator in accelerators:
        accelerator.set_optimizer(optimizer)
    keep_nodes = cfg.get('qat_trainable_nodes', None)
    if keep_nodes is not None:
        raw_model = model.module if hasattr(model, 'module') else model
        pairs = (
            (raw_model.qat_2d_model, cfg.qat_2d_onnx),
            (raw_model.qat_3d_model, cfg.qat_3d_onnx),
        )
        for qat_model, onnx_path in pairs:
            kept, n_freeze = freeze_except(qat_model, onnx_path, tuple(keep_nodes))
            logger.info(
                'QAT subset %s: train %d, freeze %d',
                onnx_path, len(kept), n_freeze)
            for line in kept:
                logger.info('  train %s', line)

    if 'runner' not in cfg:
        cfg.runner = {
            'type': 'EpochBasedRunner',
            'max_epochs': cfg.total_epochs
        }
    runner = build_runner(
        cfg.runner,
        default_args=dict(
            model=model,
            optimizer=optimizer,
            work_dir=cfg.work_dir,
            logger=logger,
            meta=meta))
    runner.timestamp = timestamp

    if distributed and 'type' not in cfg.optimizer_config:
        optimizer_config = OptimizerHook(**cfg.optimizer_config)
    else:
        optimizer_config = cfg.optimizer_config
    runner.register_training_hooks(
        cfg.lr_config, optimizer_config, cfg.checkpoint_config, cfg.log_config,
        cfg.get('momentum_config', None))
    if distributed and isinstance(runner, EpochBasedRunner):
        runner.register_hook(DistSamplerSeedHook())

    if validate:
        val_samples_per_gpu = cfg.data.val.pop('samples_per_gpu', 1)
        if val_samples_per_gpu > 1:
            cfg.data.val.pipeline = replace_ImageToTensor(cfg.data.val.pipeline)
        val_dataset = build_dataset3d(cfg.data.val, dict(test_mode=True))
        val_dataloader = build_dataloader(
            val_dataset,
            samples_per_gpu=val_samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu,
            dist=distributed,
            shuffle=False)
        eval_cfg = cfg.get('evaluation', {})
        interval = int(eval_cfg.get('interval', 2000))
        runner.register_hook(
            QATMapEvalHook(val_dataloader, interval=interval), priority='LOW')

    if cfg.get('custom_hooks', None):
        for hook_cfg in cfg.custom_hooks:
            hook_cfg = hook_cfg.copy()
            priority = hook_cfg.pop('priority', 'NORMAL')
            hook = build_from_cfg(hook_cfg, HOOKS)
            runner.register_hook(hook, priority=priority)

    if cfg.resume_from:
        runner.resume(cfg.resume_from)
    elif cfg.load_from:
        runner.load_checkpoint(cfg.load_from)
    runner.run(data_loaders, cfg.workflow)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join(
            './work_dirs', osp.splitext(osp.basename(args.config))[0])
    if args.resume_from is not None and osp.exists(args.resume_from):
        cfg.resume_from = args.resume_from
    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)
    if args.wo_fp16:
        cfg.fp16 = None

    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        _, world_size = get_dist_info()
        cfg.gpu_ids = range(world_size)

    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_mmdet3d_logger(
        log_file=log_file, log_level=cfg.log_level, name='mmdet')

    meta = dict()
    env_info_dict = collect_env()
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    logger.info('Environment info:\n' + '-' * 60 + '\n' + env_info + '\n' + '-' * 60)
    meta['env_info'] = env_info
    meta['config'] = cfg.pretty_text
    logger.info(f'Distributed training: {distributed}')

    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config)

    model = build_model(
        cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    float_ckpt = cfg.get('qat_float_checkpoint', None)
    if float_ckpt:
        load_checkpoint(model, float_ckpt, map_location='cpu', strict=False)
        logger.info('Loaded float teacher weights from %s', float_ckpt)
    model.qat_bbox_kd = cfg.get('qat_bbox_kd', None)
    model.qat_head_kd = cfg.get('qat_head_kd', None)
    if model.qat_head_kd:
        logger.info('head distillation: %s', model.qat_head_kd)
    elif model.qat_bbox_kd:
        logger.info('bbox_pred distillation: %s', model.qat_bbox_kd)
    accelerators = attach_qat(model, cfg.work_dir, cfg)
    logger.info('QAT graphs attached. Float parameters are frozen.')

    datasets = [build_dataset3d(cfg.data.train)]
    if cfg.checkpoint_config is not None:
        cfg.checkpoint_config.meta = dict(
            mmdet_version=mmdet_version,
            mmseg_version=mmseg_version,
            mmdet3d_version=mmdet3d_version,
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=getattr(datasets[0], 'PALETTE', None))
    model.CLASSES = datasets[0].CLASSES
    train_detector_qat(
        model,
        datasets,
        cfg,
        accelerators,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)


if __name__ == '__main__':
    main()
