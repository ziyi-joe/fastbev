#!/usr/bin/env python3
"""Convert dianchuang raw clip(s) to a FastBEV inference pkl.

Reads 704x256 RGB bins + cur_vel/yawrate, scales 0904 calib from 1920x1088
to the bin resolution, dead-reckons ego2global per clip, and writes
prev/next as nearest-first dict-neighbours with ego_pose_valid=True so
temporal fusion (n_times=4, test_adj_ids=[0, 1, 2]) uses real history.
``data_path`` points at the original bins (not jpg). Layout is chosen at
load time from the dump date (0902–0905 HWC, 0907+ CHW).
Multiple --data-dirs become separate scene_tokens (no cross-clip adj).

Example:
  conda activate fastbev
  python tools/convert_dianchuang_infer_pkl.py \\
      --data-dirs /data1/ziyi/dianchuang_data/0902 \\
                  /data1/ziyi/dianchuang_data/0903_0 \\
                  /data1/ziyi/dianchuang_data/0903_1 \\
                  /data1/ziyi/dianchuang_data/0903_2 \\
      --out-pkl /data1/ziyi/dianchuang_data/fastbev_test.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mmdet3d.datasets.dianchuang_bin import RGB_SIZE  # noqa: E402

IMG_W, IMG_H = 704, 256
CALIB_W, CALIB_H = 1920, 1088
CAM_NAMES = ('FRONT', 'FRONT_30')
CAM_VIEW = {'FRONT': 'image0', 'FRONT_30': 'image1'}
MAX_ADJ = 8


def load_json(path):
    with open(path) as f:
        return json.load(f)


def scale_intrinsic(K, src_w, src_h, dst_w, dst_h):
    sx, sy = dst_w / float(src_w), dst_h / float(src_h)
    K = np.array(K, dtype=np.float64)
    K[0] *= sx
    K[1] *= sy
    return K.astype(np.float32)


def rot2quat(R):
    R = np.asarray(R, dtype=np.float64)
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    return [float(w), float(x), float(y), float(z)]


def yaw_to_quat(yaw):
    hy = 0.5 * float(yaw)
    return [float(np.cos(hy)), 0.0, 0.0, float(np.sin(hy))]


def load_cam_calib(intrinsic_path, extrinsic_path):
    K = scale_intrinsic(
        load_json(intrinsic_path)['camera_matrix'],
        CALIB_W, CALIB_H, IMG_W, IMG_H)
    ex = load_json(extrinsic_path)
    R_veh2cam = np.array(ex['rotation_matrix'], dtype=np.float64)
    cam_pos = np.array(ex['camera_position_in_vehicle'], dtype=np.float64)
    R_cam2ego = R_veh2cam.T
    t_cam2ego = (cam_pos / 1000.0).astype(np.float32)
    dist = np.array(
        load_json(intrinsic_path).get('dist_coeffs', [0, 0, 0, 0, 0]),
        dtype=np.float32).reshape(-1)
    R32 = R_cam2ego.astype(np.float32)
    return {
        'cam_intrinsic': K,
        'sensor2ego_rotation': rot2quat(R_cam2ego),
        'sensor2ego_translation': t_cam2ego,
        'sensor2lidar_rotation': R32.copy(),
        'sensor2lidar_translation': t_cam2ego.copy(),
        'distortion': dist,
    }


def list_frame_stems(data_dir):
    """Frame stems from ``{stem}_image0.bin`` (0918+) or ``{stem}.image0.bin``."""
    stems = []
    for name in os.listdir(data_dir):
        lower = name.lower()
        if lower.endswith('_image0.bin'):
            stems.append(name[:-len('_image0.bin')])
        elif lower.endswith('.image0.bin'):
            stems.append(name[:-len('.image0.bin')])

    def sort_key(s):
        head = s.split('.')[0]
        try:
            return (int(head), s)
        except ValueError:
            return (10 ** 18, s)

    return sorted(set(stems), key=sort_key)


def clip_bin(clip_dir, stem, kind):
    """``{stem}_{kind}.bin`` or legacy ``{stem}.{kind}.bin``."""
    for sep in ('_', '.'):
        path = os.path.join(clip_dir, '%s%s%s.bin' % (stem, sep, kind))
        if os.path.isfile(path):
            return path
    return None


def read_f32(path, default=0.0):
    if not path or not os.path.isfile(path):
        return default
    return float(np.fromfile(path, dtype=np.float32)[0])


def build_adj_entry(info):
    cams = OrderedDict()
    for name, cam in info['cams'].items():
        cams[name] = {
            'data_path': cam['data_path'],
            'sensor2ego_translation': cam['sensor2ego_translation'],
            'sensor2ego_rotation': cam['sensor2ego_rotation'],
            'cam_intrinsic': cam['cam_intrinsic'],
            'distortion': cam.get('distortion', np.zeros(5, dtype=np.float32)),
        }
    return {
        'timestamp': info['timestamp'],
        'ego2global_translation': info['ego2global_translation'],
        'ego2global_rotation': info['ego2global_rotation'],
        'lidar2ego_translation': info['lidar2ego_translation'],
        'lidar2ego_rotation': info['lidar2ego_rotation'],
        'cams': cams,
    }


def integrate_ego_poses(infos):
    """Dead-reckon ego2global independently per scene_token."""
    groups = {}
    for i, info in enumerate(infos):
        groups.setdefault(info['scene_token'], []).append(i)
    for ids in groups.values():
        x = y = yaw = 0.0
        for k, idx in enumerate(ids):
            info = infos[idx]
            t = np.array([x, y, 0.0], dtype=np.float32)
            q = yaw_to_quat(yaw)
            info['ego2global_translation'] = t
            info['ego2global_rotation'] = q
            info['ego_pose_valid'] = True
            for cam in info['cams'].values():
                cam['ego2global_translation'] = t.copy()
                cam['ego2global_rotation'] = list(q)
            if k + 1 >= len(ids):
                continue
            nxt = infos[ids[k + 1]]
            dt = (nxt['timestamp'] - info['timestamp']) / 1e6
            if dt <= 0:
                dt = 0.1
            v = float(np.asarray(info['velo']).reshape(-1)[0])
            x += v * np.cos(yaw) * dt
            y += v * np.sin(yaw) * dt
            # New dumps store per-frame yaw delta; legacy dumps store rad/s.
            if '_yaw_delta' in info:
                yaw += float(info['_yaw_delta'])
            else:
                yaw += float(info.get('_yawrate', 0.0)) * dt
    for info in infos:
        info.pop('_yawrate', None)
        info.pop('_yaw_delta', None)


def fill_prev_next(infos, max_adj=MAX_ADJ):
    """Nearest-first prev/next within the same scene only."""
    scene_groups = {}
    for idx, info in enumerate(infos):
        scene_groups.setdefault(info['scene_token'], []).append(idx)
    for ids in scene_groups.values():
        for local_i, idx in enumerate(ids):
            prev_ids = ids[max(0, local_i - max_adj):local_i]
            next_ids = ids[local_i + 1:local_i + 1 + max_adj]
            infos[idx]['prev'] = [
                build_adj_entry(infos[j]) for j in reversed(prev_ids)
            ]
            infos[idx]['next'] = [
                build_adj_entry(infos[j]) for j in next_ids
            ]


def convert_one_clip(data_dir, scene_token, cam_calib, args,
                     ts_offset_us, skipped):
    stems = list_frame_stems(data_dir)
    if args.num_frames > 0:
        stems = stems[args.start_frame:args.start_frame + args.num_frames]
    else:
        stems = stems[args.start_frame:]
    if not stems:
        print('skip empty clip %s' % data_dir)
        return []
    print('%s  %d frames  %s .. %s  scene=%s' % (
        data_dir, len(stems), stems[0], stems[-1], scene_token))

    dt_us = 1e6 / float(args.fps)
    infos = []
    for i, stem in enumerate(stems):
        bins, ok = {}, True
        for cam in CAM_NAMES:
            bpath = clip_bin(data_dir, stem, CAM_VIEW[cam])
            if not bpath or os.path.getsize(bpath) != RGB_SIZE:
                ok = False
                skipped.append((scene_token, stem, 'bad/missing ' + str(bpath)))
                break
            bins[cam] = os.path.abspath(bpath)
        if not ok:
            continue

        vel = read_f32(clip_bin(data_dir, stem, 'cur_vel'))
        yaw_delta = read_f32(clip_bin(data_dir, stem, 'yawrate'))
        jpath = os.path.join(data_dir, stem + '_result.json')
        ts = None
        if os.path.isfile(jpath):
            try:
                meta = load_json(jpath)
                ts = meta.get('filename_timestamp_unix_us')
                inp = meta.get('input') or {}
                if inp.get('speed') is not None:
                    vel = float(inp['speed'])
                if inp.get('yaw_delta') is not None:
                    yaw_delta = float(inp['yaw_delta'])
            except (ValueError, OSError, KeyError):
                pass
        if ts is None:
            ts = int(ts_offset_us + round(i * dt_us))

        token = '%s_%s' % (scene_token, stem)

        cams = OrderedDict()
        for cam in CAM_NAMES:
            c = cam_calib[cam]
            cams[cam] = {
                'data_path': bins[cam],
                'type': cam,
                'sample_data_token': '%s_%s' % (token, cam),
                'sensor2ego_translation': c['sensor2ego_translation'].copy(),
                'sensor2ego_rotation': list(c['sensor2ego_rotation']),
                'sensor2lidar_rotation': c['sensor2lidar_rotation'].copy(),
                'sensor2lidar_translation': c['sensor2lidar_translation'].copy(),
                'ego2global_translation': np.zeros(3, dtype=np.float32),
                'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],
                'timestamp': ts,
                'cam_intrinsic': c['cam_intrinsic'].copy(),
                'distortion': c['distortion'].copy(),
            }

        infos.append({
            'token': token,
            'timestamp': ts,
            'lidar_path': '',
            'scene_token': scene_token,
            'version': 'beijing',
            'cams': cams,
            'lidar2ego_rotation': [1.0, 0.0, 0.0, 0.0],
            'lidar2ego_translation': np.zeros(3, dtype=np.float32),
            'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],
            'ego2global_translation': np.zeros(3, dtype=np.float32),
            'velo': np.array([vel, 0.0], dtype=np.float32),
            'gt_boxes': np.zeros((0, 9), dtype=np.float32),
            'gt_names': np.array([], dtype=object),
            'gt_velocity': np.zeros((0, 2), dtype=np.float32),
            'valid_flag': np.zeros((0,), dtype=bool),
            'num_lidar_pts': np.zeros((0,), dtype=np.int32),
            'num_radar_pts': np.zeros((0,), dtype=np.int32),
            'sweeps': [],
            'lanes': [],
            'lane_types': [],
            'prev': [],
            'next': [],
            'ego_pose_valid': True,
            '_yaw_delta': yaw_delta,
        })
    return infos


def convert(args):
    calib_dir = os.path.expanduser(args.calib_dir)
    cam_calib = {
        'FRONT': load_cam_calib(
            os.path.join(calib_dir, 'cam2m_in.json'),
            os.path.join(calib_dir, 'camera_extrinsic_cam_2mp_from_points.json')),
        'FRONT_30': load_cam_calib(
            os.path.join(calib_dir, 'cam8m_in.json'),
            os.path.join(calib_dir, 'camera_extrinsic_cam_8mp_from_points.json')),
    }
    for name, c in cam_calib.items():
        K, t = c['cam_intrinsic'], c['sensor2ego_translation']
        print('%s: fx=%.2f fy=%.2f cx=%.2f cy=%.2f t=(%.3f, %.3f, %.3f) m' % (
            name, K[0, 0], K[1, 1], K[0, 2], K[1, 2], t[0], t[1], t[2]))

    if args.data_dirs:
        clip_dirs = [os.path.abspath(p) for p in args.data_dirs]
    else:
        root = os.path.abspath(args.data_dir)
        subs = sorted(
            os.path.join(root, n) for n in os.listdir(root)
            if n.startswith('sub_') and os.path.isdir(os.path.join(root, n))
        )
        clip_dirs = subs if subs else [root]

    infos, skipped = [], []
    # 1e12 us = 1e6 s offset between clips so timestamps never collide.
    clip_ts_stride = int(1e12)
    for clip_i, data_dir in enumerate(clip_dirs):
        scene = os.path.basename(data_dir.rstrip(os.sep))
        if args.scene_token and len(clip_dirs) == 1:
            scene = args.scene_token
        clip_infos = convert_one_clip(
            data_dir, scene, cam_calib, args,
            ts_offset_us=clip_i * clip_ts_stride, skipped=skipped)
        infos.extend(clip_infos)

    if not infos:
        raise SystemExit('no frames converted')

    integrate_ego_poses(infos)
    fill_prev_next(infos)

    meta = {
        'version': 'beijing',
        'data_dirs': clip_dirs,
        'calib_dir': os.path.abspath(os.path.expanduser(args.calib_dir)),
        'image_size': [IMG_W, IMG_H],
        'calib_size': [CALIB_W, CALIB_H],
        'fps': args.fps,
        'ego_pose': 'cur_vel+yawrate',
        'n_frames': len(infos),
        'scenes': sorted({x['scene_token'] for x in infos}),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_pkl)) or '.', exist_ok=True)
    with open(args.out_pkl, 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': meta}, f, protocol=4)

    print('Done: %d frames -> %s' % (len(infos), args.out_pkl))
    print('  skipped: %d' % len(skipped))
    for item in skipped[:10]:
        print('   ', item)
    from collections import Counter
    n_scene = Counter(x['scene_token'] for x in infos)
    print('  scenes : %s' % dict(n_scene))
    first, last = infos[0], infos[-1]
    print('  first %s pose=%s prev/next=%d/%d' % (
        first['token'], first['ego2global_translation'],
        len(first['prev']), len(first['next'])))
    print('  last  %s pose=%s prev/next=%d/%d' % (
        last['token'], last['ego2global_translation'],
        len(last['prev']), len(last['next'])))
    # Mid-frame of the last scene should have full prev history.
    last_scene = last['scene_token']
    scene_infos = [x for x in infos if x['scene_token'] == last_scene]
    mid = scene_infos[len(scene_infos) // 2]
    print('  mid   %s pose=%s prev/next=%d/%d vel=%.2f' % (
        mid['token'], mid['ego2global_translation'],
        len(mid['prev']), len(mid['next']), float(mid['velo'][0])))


def main():
    default_root = '/data1/ziyi/dianchuang_data'
    ap = argparse.ArgumentParser(
        description='Convert dianchuang raw bins to FastBEV inference pkl')
    ap.add_argument(
        '--data-dir', default=os.path.join(default_root, '0903_1'),
        help='single clip directory, or a dump root containing sub_* clips')
    ap.add_argument(
        '--data-dirs', nargs='+', default=None,
        help='one or more clip directories; each becomes its own scene')
    ap.add_argument(
        '--out-pkl',
        default=os.path.join(default_root, 'fastbev_test.pkl'))
    ap.add_argument(
        '--calib-dir',
        default=os.path.expanduser('~/ziyi/dianchuang_data/calib/0904'))
    ap.add_argument('--scene-token', default='',
                    help='override scene_token when converting a single clip')
    ap.add_argument('--fps', type=float, default=10.0,
                    help='clip frame rate, used for timestamp / pose dt')
    ap.add_argument('--start-frame', type=int, default=0)
    ap.add_argument('--num-frames', type=int, default=-1)
    convert(ap.parse_args())


if __name__ == '__main__':
    main()
