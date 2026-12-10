#!/usr/bin/env python3
"""Convert Dianchuang human-label pkl to a FastBEV infos pkl.

Source (converted_pse/merged_training_data.pkl):
  1920x1080 jpg, boxes and lanes in the Qirui roof-lidar frame,
  timestamps in nanoseconds, ego2global already integrated per scene.

FastBEV (version=beijing, ego_pose_valid=True):
  boxes and lane XY in ego, timestamps in microseconds,
  prev/next are nearest-first neighbour dicts so n_times=4 sees
  t-0.1s / t-0.2s / t-0.3s. sensor2lidar is set equal to sensor2ego
  so both projection paths match the ego-frame boxes.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import Counter, OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_dianchuang_to_lmdb import (  # noqa: E402
    build_adj_entry,
    fill_prev_next,
    load_gt_pkl,
    pad_boxes9,
    transform_boxes_lidar_to_ego,
    transform_lanes_lidar_to_ego,
)

CAM_NAMES = ('FRONT', 'FRONT_30')


def _quat_to_R(q):
    from pyquaternion import Quaternion
    return np.asarray(Quaternion(q).rotation_matrix, dtype=np.float32)


def convert_frame(src):
    l2e_r = src['lidar2ego_rotation']
    l2e_t = np.asarray(src['lidar2ego_translation'], dtype=np.float32)
    # Source clock is nanoseconds (dt ~1.02e8 ns = 0.102 s). FastBEV
    # divides timestamps by 1e6, so store microseconds.
    ts_us = int(src['timestamp']) // 1000

    names = np.asarray(src.get('gt_names', []))
    boxes = pad_boxes9(src.get('gt_boxes', np.zeros((0, 7), np.float32)))
    n_box = int(boxes.shape[0])
    if len(names) != n_box:
        names = np.array(['unknown'] * n_box, dtype=object)
    boxes = transform_boxes_lidar_to_ego(boxes, l2e_r, l2e_t)
    lanes, lane_types = transform_lanes_lidar_to_ego(
        src.get('lanes'), src.get('lane_types'), l2e_r, l2e_t)

    valid = src.get('valid_flag')
    if valid is None or len(np.asarray(valid).reshape(-1)) != n_box:
        valid_flag = np.ones((n_box,), dtype=bool)
    else:
        valid_flag = np.asarray(valid).reshape(-1).astype(bool)

    ego_t = np.asarray(src['ego2global_translation'], dtype=np.float32).copy()
    ego_q = [float(v) for v in src['ego2global_rotation']]

    cams = OrderedDict()
    for cam in CAM_NAMES:
        src_cam = src['cams'][cam]
        R = _quat_to_R(src_cam['sensor2ego_rotation'])
        t = np.asarray(src_cam['sensor2ego_translation'], dtype=np.float32).copy()
        K = np.asarray(src_cam['cam_intrinsic'], dtype=np.float32).copy()
        path = os.path.abspath(src_cam['data_path'])
        cams[cam] = {
            'data_path': path,
            'type': cam,
            'sample_data_token': '%s_%s' % (src['token'], cam),
            'sensor2ego_translation': t,
            'sensor2ego_rotation': [float(v) for v in src_cam['sensor2ego_rotation']],
            'ego2global_translation': ego_t.copy(),
            'ego2global_rotation': list(ego_q),
            'timestamp': ts_us,
            'sensor2lidar_rotation': R,
            'sensor2lidar_translation': t.copy(),
            'cam_intrinsic': K,
            'distortion': np.asarray(
                src_cam.get('distortion', np.zeros(5, dtype=np.float32)),
                dtype=np.float32).reshape(-1),
        }

    return {
        'token': str(src['token']),
        'timestamp': ts_us,
        'lidar_path': src.get('lidar_path') or '',
        'scene_token': src.get('scene_token', ''),
        'version': 'beijing',
        'cams': cams,
        'lidar2ego_rotation': [float(v) for v in l2e_r],
        'lidar2ego_translation': l2e_t.copy(),
        'ego2global_rotation': ego_q,
        'ego2global_translation': ego_t,
        'velo': np.zeros(2, dtype=np.float32),
        'gt_boxes': boxes,
        'gt_names': names,
        'gt_velocity': boxes[:, 7:9].copy() if n_box else np.zeros((0, 2), np.float32),
        'valid_flag': valid_flag,
        'num_lidar_pts': np.ones((n_box,), dtype=np.int32),
        'num_radar_pts': np.zeros((n_box,), dtype=np.int32),
        'sweeps': [],
        'lanes': lanes,
        'lane_types': lane_types,
        'prev': None,
        'next': None,
        'ego_pose_valid': True,
    }


def sort_by_scene_time(infos):
    groups = {}
    for info in infos:
        groups.setdefault(info['scene_token'], []).append(info)
    out = []
    for scene in sorted(groups):
        frames = groups[scene]
        frames.sort(key=lambda x: x['timestamp'])
        out.extend(frames)
    return out


# Fixed val split: 8 clips / 800 frames = 5.06% of 158 clips.
# One clip from each smaller session, two from 0918_145324, three from
# the largest session. Indices are evenly spaced inside each session so
# the held-out clips are not neighbours. Do not reshuffle this list.
VAL_CLIPS = (
    '0918_145324_sub_0082',
    '0918_145324_sub_0254',
    '0918_191640_20260918_191640_sub_0342',
    '20260920_163635_20260920_163635_sub_0036',
    '20260923_000023_sub_0061',
    '20260923_000023_sub_0204',
    '20260923_000023_sub_0318',
    '20260924_101624_sub_0026',
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--gt-pkl',
        default='/data_nas/datasets/dianchuang/converted_pse/merged_training_data.pkl')
    ap.add_argument(
        '--out-dir',
        default='/data1/ziyi/fastbev_train_data')
    args = ap.parse_args()

    gt = load_gt_pkl(args.gt_pkl)
    src_infos = gt['infos'] if isinstance(gt, dict) else gt
    print('source frames', len(src_infos))

    kept = []
    missing = 0
    for i, src in enumerate(src_infos):
        info = convert_frame(src)
        for cam in CAM_NAMES:
            if not os.path.isfile(info['cams'][cam]['data_path']):
                missing += 1
                break
        else:
            kept.append(info)
        if (i + 1) % 2000 == 0:
            print('  %d/%d kept=%d missing_img=%d' % (
                i + 1, len(src_infos), len(kept), missing))

    kept = sort_by_scene_time(kept)

    val_set = set(VAL_CLIPS)
    unknown = val_set - set(x['scene_token'] for x in kept)
    if unknown:
        raise SystemExit('val clips missing from conversion: %s' % sorted(unknown))
    train = [x for x in kept if x['scene_token'] not in val_set]
    val = [x for x in kept if x['scene_token'] in val_set]
    # Rebuild neighbours so a train frame never points at a val frame.
    fill_prev_next(train)
    fill_prev_next(val)

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, 'dianchuang_pse_human_train.pkl')
    val_path = os.path.join(args.out_dir, 'dianchuang_pse_human_val.pkl')
    meta = {
        'version': 'beijing',
        'source': args.gt_pkl,
        'val_clips': list(VAL_CLIPS),
        'val_fraction_clips': len(VAL_CLIPS) / float(len(set(x['scene_token'] for x in kept))),
    }
    with open(train_path, 'wb') as f:
        pickle.dump({'infos': train, 'metadata': meta}, f, protocol=4)
    with open(val_path, 'wb') as f:
        pickle.dump({'infos': val, 'metadata': meta}, f, protocol=4)
    print('train', train_path, 'frames', len(train), 'clips', len(set(x['scene_token'] for x in train)))
    print('val  ', val_path, 'frames', len(val), 'clips', len(VAL_CLIPS))

    n_box = int(sum(len(x['gt_boxes']) for x in kept))
    zs = np.concatenate([
        x['gt_boxes'][:, 2] for x in kept if len(x['gt_boxes'])
    ]) if n_box else np.zeros(0)
    types = Counter()
    for x in kept:
        types.update(x.get('lane_types') or [])
    dts = []
    for a, b in zip(kept, kept[1:]):
        if a['scene_token'] == b['scene_token']:
            dts.append(b['timestamp'] - a['timestamp'])
    print('  frames %d  missing_img %d  boxes %d' % (len(kept), missing, n_box))
    print('  scenes %d  with_prev %d' % (
        len(set(x['scene_token'] for x in kept)),
        sum(1 for x in kept if x['prev'])))
    if len(zs):
        print('  ego z min/mean/max %.2f %.2f %.2f' % (
            float(zs.min()), float(zs.mean()), float(zs.max())))
    print('  lanes', dict(types))
    if dts:
        print('  dt us min/med/max', min(dts), dts[len(dts)//2], max(dts))


if __name__ == '__main__':
    main()
