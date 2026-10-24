#!/usr/bin/env python3
"""Autolabel BEV lanes into FastBEV infos (lanes / lane_types polylines).

Uses the same SegHead + DBSCAN vectorization as 0607 deploy. Writes
dashed_lane / solid_lane / crosswalk so PreparePnPInput can rasterize
them on beijing/nv/dianchuang (lane loss now follows nonempty bev_map).

Example:
  python tools/autolabel_lanes_fastbev.py \\
      configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_bev_lane.py \\
      work_dirs/0607/epoch_30.pth \\
      --ann-file /path/to/dianchuang_infos.pkl \\
      --out /path/to/dianchuang_infos_with_lanes.pkl
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import pickle
import sys

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from tqdm import tqdm

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from draw_pred_dist import lane_postprocess  # noqa: E402

TYPE_MAP = {
    'dashed_lane': 'dashed_lane',
    'solid_lane': 'solid_lane',
    'crossing': 'crosswalk',
    'crosswalk': 'crosswalk',
}


def _unpack_simple_test(result):
    simple_out = result[0] if isinstance(result, (list, tuple)) else result
    if isinstance(simple_out, tuple):
        bbox_results, pred_bev, inst_map = simple_out
        return bbox_results, pred_bev, inst_map
    return simple_out, None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--max-frames', type=int, default=-1)
    parser.add_argument('--start-frame', type=int, default=0)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.train_cfg = None
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        cfg.data.test.ann_file = args.ann_file
    cfg.data.test.pipeline = [
        x for x in cfg.data.test.pipeline
    ]

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=min(4, int(cfg.data.get('workers_per_gpu', 4) or 0)),
        dist=False,
        shuffle=False,
    )
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[args.gpu])
    model.eval()

    n = len(dataset)
    end = n if args.max_frames < 0 else min(n, args.start_frame + args.max_frames)
    labeled = []
    n_with = 0
    for i, data in enumerate(tqdm(data_loader, total=end - args.start_frame)):
        if i < args.start_frame:
            continue
        if i >= end:
            break
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)
        _, pred_bev, inst_map = _unpack_simple_test(result)
        src = dataset.data_infos[i]
        info = dict(src)
        if pred_bev is None or inst_map is None:
            info['lanes'] = []
            info['lane_types'] = []
        else:
            vecs = lane_postprocess(pred_bev, inst_map)
            lanes, types = [], []
            for v in vecs:
                pts = np.asarray(v['points'], dtype=np.float32)
                if pts.ndim != 2 or pts.shape[0] < 2:
                    continue
                cat = TYPE_MAP.get(v.get('category', ''), None)
                if cat is None:
                    continue
                lanes.append(pts[:, :2])
                types.append(cat)
            info['lanes'] = lanes
            info['lane_types'] = types
            if lanes:
                n_with += 1
        labeled.append(info)

    os.makedirs(osp.dirname(osp.abspath(args.out)) or '.', exist_ok=True)
    out = dict(
        infos=labeled,
        metadata=dict(
            version='fastbev-lane-autolabel',
            src=args.ann_file,
            ckpt=args.checkpoint,
            n_frames=len(labeled),
            n_with_lanes=n_with,
        ),
    )
    with open(args.out, 'wb') as f:
        pickle.dump(out, f, protocol=4)
    print(f'Done: {n_with}/{len(labeled)} frames have lanes -> {args.out}')


if __name__ == '__main__':
    main()
