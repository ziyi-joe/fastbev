#!/usr/bin/env python3
"""Build a FastBEV training LMDB from Dianchuang raw bins + Sparse4D GT.

Images: 704x256 RGB .bin (image0=FRONT, image1=FRONT_30). LMDB ``data_path``
points at the original bins — they are not converted to jpg or rewritten.
Layout is mixed: 0902–0905 HWC interleaved RGB; 0907+ CHW planar RGB.
``LoadImageFromFile`` picks the layout from the dump date in the path.
Clip folders are taken from Sparse4D ``cams['FRONT']['data_path']`` so mixed
roots (0905 / 0907 / 0908 / 0918, token ``parent_sub_XXXX_frame``) work.

Filename stems (both resolved to ``{stem}_image0.bin`` or ``{stem}.image0.bin``):
  old: ``400.raw_0.jpg`` / ``400.image0.bin``
  new: ``0.1789743204248_raw_0.jpg`` / ``0.1789743204248_image0.bin``

Calibration: calib JSON; K scaled 1920x1088 -> 704x256.

Boxes and lanes: Sparse4D stores both in the qirui lidar frame
(align_qirui_lidar). FastBEV version=beijing does NOT call
transform_boxes_lidar_to_ego (it assumes GT is already ego), and the view
transform uses sensor2ego. So boxes and lane XY polylines are converted
lidar->ego here. sensor2lidar is set equal to sensor2ego so
LiDARInstance3DBoxes == ego, matching draw_pred / infer.

Lane types are normalized to FastBEV ``dashed_lane`` / ``solid_lane`` /
``crosswalk`` so ``PreparePnPInput`` can rasterize ``bev_map``.

Temporal fusion (n_times=4, train_adj_ids=[0, 1, 2]):
  ego2global is dead-reckoned per scene from cur_vel.bin + yawrate.bin
  (x-forward, y-left). ego_pose_valid=True so get_data_info uses prev/next
  instead of duplicating the current frame. prev/next are nearest-first
  dict-neighbours within the same scene (up to 8), so [0, 1, 2] is
  t-0.1s / t-0.2s / t-0.3s at 10 Hz.

Example:
  conda activate fastbev
  python tools/convert_dianchuang_to_lmdb.py --overwrite
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from collections import Counter, OrderedDict

import lmdb
import numpy as np
from pyquaternion import Quaternion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from mmdet3d.datasets.dianchuang_bin import (  # noqa: E402
    RGB_SIZE, bin_layout_from_path)

IMG_W, IMG_H = 704, 256
CALIB_W, CALIB_H = 1920, 1088
CAM_NAMES = ('FRONT', 'FRONT_30')
CAM_VIEW = {'FRONT': 'image0', 'FRONT_30': 'image1'}
MAX_ADJ = 8
# Sparse4D / Qirui aliases -> PreparePnPInput.type2int keys.
LANE_TYPE_ALIASES = {
    'dashed_lane': 'dashed_lane',
    'solid_lane': 'solid_lane',
    'crosswalk': 'crosswalk',
    'crossing': 'crosswalk',
    'road_line': 'dashed_lane',
    'lane_divider': 'dashed_lane',
}
# Strip these from Sparse4D / dump filenames to get the clip-frame stem.
_STEM_SUFFIXES = (
    '_raw_0.jpg', '_raw_1.jpg',
    '_nv12_0.jpg', '_nv12_1.jpg',
    '_image0.bin', '_image1.bin',
    '_cur_vel.bin', '_yawrate.bin',
    '_result.json',
    '.raw_0.jpg', '.raw_1.jpg',
    '.image0.bin', '.image1.bin',
    '.cur_vel.bin', '.yawrate.bin',
)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def scale_intrinsic(K, src_w, src_h, dst_w, dst_h):
    sx, sy = dst_w / src_w, dst_h / src_h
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


def T_from_Rt(R, t):
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = np.asarray(R, dtype=np.float64)
    M[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return M


def load_cam_calib(intrinsic_path, extrinsic_path):
    K = scale_intrinsic(
        load_json(intrinsic_path)['camera_matrix'],
        CALIB_W, CALIB_H, IMG_W, IMG_H)
    ex = load_json(extrinsic_path)
    R_veh2cam = np.array(ex['rotation_matrix'], dtype=np.float64)
    cam_pos = np.array(ex['camera_position_in_vehicle'], dtype=np.float64)
    R_cam2ego = R_veh2cam.T
    t_cam2ego = cam_pos / 1000.0
    dist = np.array(ex.get('dist_coeffs', load_json(intrinsic_path).get(
        'dist_coeffs', [0, 0, 0, 0, 0])), dtype=np.float32).reshape(-1)
    return {
        'cam_intrinsic': K,
        'R_cam2ego': R_cam2ego.astype(np.float32),
        't_cam2ego': t_cam2ego.astype(np.float32),
        'sensor2ego_rotation': rot2quat(R_cam2ego),
        'sensor2ego_translation': t_cam2ego.astype(np.float32),
        'distortion': dist,
    }


def transform_boxes_lidar_to_ego(boxes, lidar2ego_rot, lidar2ego_trans):
    """Lift (N, >=7) lidar boxes [x,y,z,w,l,h,yaw,(vx,vy)] into ego.

    Same yaw/xyz rule as mmdet3d.datasets.nuscenes_dataset.transform_boxes_lidar_to_ego.
    vx,vy are rotated by lidar2ego (no translation). w,l,h unchanged.
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return boxes
    T = T_from_Rt(
        Quaternion(lidar2ego_rot).rotation_matrix, lidar2ego_trans)
    out = boxes.copy()
    xyz = np.concatenate(
        [out[:, :3].astype(np.float64),
         np.ones((out.shape[0], 1), dtype=np.float64)], axis=1)
    out[:, :3] = (xyz @ T.T)[:, :3]
    delta_yaw = np.arctan2(T[1, 0], T[0, 0])
    yaw = out[:, 6] + delta_yaw
    out[:, 6] = (yaw + np.pi) % (2.0 * np.pi) - np.pi
    if out.shape[1] >= 9:
        vel = np.zeros((out.shape[0], 3), dtype=np.float64)
        vel[:, :2] = out[:, 7:9]
        out[:, 7:9] = (vel @ T[:3, :3].T)[:, :2]
    return out.astype(np.float32)


def normalize_lane_type(tp, default='dashed_lane'):
    if tp is None or tp == '':
        return default
    if isinstance(tp, (bytes, bytearray)):
        tp = tp.decode('utf-8', 'ignore')
    key = str(tp).strip()
    alias = LANE_TYPE_ALIASES.get(key) or LANE_TYPE_ALIASES.get(key.lower())
    if alias is not None:
        return alias
    try:
        return {0: 'dashed_lane', 1: 'crosswalk', 2: 'solid_lane'}[int(tp)]
    except (TypeError, ValueError):
        return None


def transform_lanes_lidar_to_ego(lanes, lane_types, lidar2ego_rot, lidar2ego_trans):
    """Lift Sparse4D lidar-XY polylines into FastBEV ego XY.

    Sparse4D ``label_dianchuang_data`` writes ``lanes`` / ``lane_types`` in the
    same lidar frame as ``gt_boxes``. FastBEV beijing rasterizes in ego XY
    (``PreparePnPInput.get_waymo_map``).
    """
    lanes = list(lanes or [])
    types = list(lane_types or [])
    if not lanes:
        return [], []
    if len(types) < len(lanes):
        types = types + [None] * (len(lanes) - len(types))
    T = T_from_Rt(
        Quaternion(lidar2ego_rot).rotation_matrix, lidar2ego_trans)
    out_l, out_t = [], []
    for ln, tp in zip(lanes, types):
        name = normalize_lane_type(tp)
        if name is None:
            continue
        pts = np.asarray(ln, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            continue
        n = pts.shape[0]
        if pts.shape[1] >= 3:
            xyz = np.concatenate(
                [pts[:, :3], np.ones((n, 1), dtype=np.float64)], axis=1)
        else:
            xyz = np.concatenate(
                [
                    pts[:, :2],
                    np.zeros((n, 1), dtype=np.float64),
                    np.ones((n, 1), dtype=np.float64),
                ],
                axis=1,
            )
        xy = (xyz @ T.T)[:, :2].astype(np.float32)
        out_l.append(np.ascontiguousarray(xy))
        out_t.append(name)
    return out_l, out_t


def frame_stem_from_filename(name):
    """Clip-frame stem from a Sparse4D / dump filename.

    ``400.raw_0.jpg`` / ``400.image0.bin`` -> ``400``
    ``0.1789743204248_raw_0.jpg`` / ``0.1789743204248_image0.bin``
        -> ``0.1789743204248``
    """
    name = os.path.basename(name)
    lower = name.lower()
    for suf in _STEM_SUFFIXES:
        if lower.endswith(suf):
            return name[:-len(suf)]
    return name.split('.')[0]


def clip_file(clip_dir, stem, kind):
    """Existing ``{stem}_{kind}.bin`` (0918+) or ``{stem}.{kind}.bin`` (legacy)."""
    for sep in ('_', '.'):
        path = os.path.join(clip_dir, '%s%s%s.bin' % (stem, sep, kind))
        if os.path.isfile(path):
            return path
    return None


def token_to_sub_frame(token):
    """Legacy 0905 tokens: ``sub_XXXX_<frame>`` (exactly 3 underscore parts)."""
    parts = token.split('_')
    if len(parts) != 3:
        raise ValueError('unexpected token %r' % token)
    return '%s_%s' % (parts[0], parts[1]), parts[2]


def clip_dir_and_frame(src):
    """Clip folder + frame stem from Sparse4D FRONT ``data_path``.

    Supports ``400.raw_0.jpg`` (legacy) and ``0.1789743204248_raw_0.jpg``
    (0918+, timestamp in the stem).
    """
    cams = src.get('cams') or {}
    cam = cams.get('FRONT') or next(iter(cams.values()), None)
    if not cam or not cam.get('data_path'):
        raise ValueError('missing FRONT data_path')
    path = os.path.abspath(cam['data_path'])
    clip_dir = os.path.dirname(path)
    frame = frame_stem_from_filename(path)
    if not frame:
        raise ValueError('cannot parse frame from %r' % path)
    return clip_dir, frame


def resolve_clip(src, data_root=''):
    try:
        return clip_dir_and_frame(src)
    except (ValueError, KeyError, StopIteration, TypeError):
        pass
    if data_root:
        sub, frame = token_to_sub_frame(str(src['token']))
        return os.path.join(data_root, sub), frame
    raise ValueError('cannot resolve clip for token %r' % src.get('token'))


def pad_boxes9(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 9), dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    if boxes.shape[1] >= 9:
        return boxes[:, :9].copy()
    pad = np.zeros((boxes.shape[0], 9 - boxes.shape[1]), dtype=np.float32)
    return np.concatenate([boxes[:, :boxes.shape[1]], pad], axis=1)


def load_gt_pkl(path):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except ModuleNotFoundError:

        class CoreUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith('numpy._core'):
                    module = 'numpy.core' + module[len('numpy._core'):]
                return super().find_class(module, name)

        with open(path, 'rb') as f:
            return CoreUnpickler(f).load()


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


def yaw_to_quat(yaw):
    """Vehicle-frame yaw (z-up, x-forward) -> [w, x, y, z]."""
    hy = 0.5 * float(yaw)
    return [float(np.cos(hy)), 0.0, 0.0, float(np.sin(hy))]


def load_yawrate(info):
    clip_dir = info.get('_src_clip_dir')
    frame = info.get('_src_frame')
    if not clip_dir or frame is None:
        return 0.0
    path = clip_file(clip_dir, frame, 'yawrate')
    if not path:
        return 0.0
    return float(np.fromfile(path, dtype=np.float32)[0])


def integrate_ego_poses(infos):
    """Dead-reckon ego2global per scene from cur_vel + yawrate.

    Vehicle frame is x-forward, y-left, z-up. FastBEV temporal fusion uses
    egoadj2egocurr = inv(egocurr2global) @ egoadj2global; without a real
    pose, beijing data falls back to duplicating the current frame.
    """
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
            yawrate = load_yawrate(info)
            x += v * np.cos(yaw) * dt
            y += v * np.sin(yaw) * dt
            yaw += yawrate * dt


SRC_TMP_KEYS = ('_src_clip_dir', '_src_frame')


def strip_src_tmp(infos):
    for info in infos:
        for k in SRC_TMP_KEYS:
            info.pop(k, None)


def fill_prev_next(infos, max_adj=MAX_ADJ):
    scene_groups = {}
    for idx, info in enumerate(infos):
        scene_groups.setdefault(info['scene_token'], []).append(idx)
    for ids in scene_groups.values():
        for local_i, idx in enumerate(ids):
            prev_ids = ids[max(0, local_i - max_adj):local_i]
            next_ids = ids[local_i + 1:local_i + 1 + max_adj]
            infos[idx]['prev'] = [
                build_adj_entry(infos[j]) for j in reversed(prev_ids)
            ] or []
            infos[idx]['next'] = [
                build_adj_entry(infos[j]) for j in next_ids
            ] or []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--data-root',
        default='',
        help='optional fallback clip root for legacy 3-part tokens '
             '(sub_XXXX_frame). Unused when FRONT data_path exists.')
    ap.add_argument(
        '--gt-pkl',
        default='/data1/ziyi/dianchuang_data/sparse_4d_0920_pseudo_gt.pkl')
    ap.add_argument(
        '--calib-dir',
        default=os.path.expanduser('~/ziyi/dianchuang_data/calib/0908'))
    ap.add_argument(
        '--lmdb-path',
        default='/data1/ziyi/fastbev_train_data/0920_dianchuang_data.lmdb')
    ap.add_argument('--map-size-gb', type=float, default=32.0)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument(
        '--drop-prefix-frames', type=int, default=0,
        help='drop the first N converted frames before writing LMDB '
             '(0905 garage used 310; keep 0 for mixed 0912/0920)')
    args = ap.parse_args()

    calib_dir = args.calib_dir
    cam_files = {
        'FRONT': (
            os.path.join(calib_dir, 'cam2m_in.json'),
            os.path.join(calib_dir, 'camera_extrinsic_cam_2mp_from_points.json'),
        ),
        'FRONT_30': (
            os.path.join(calib_dir, 'cam8m_in.json'),
            os.path.join(calib_dir, 'camera_extrinsic_cam_8mp_from_points.json'),
        ),
    }
    cam_calib = {
        name: load_cam_calib(intr, extr)
        for name, (intr, extr) in cam_files.items()
    }
    for name, c in cam_calib.items():
        K = c['cam_intrinsic']
        t = c['t_cam2ego']
        print('%s: fx=%.2f fy=%.2f cx=%.2f cy=%.2f t=(%.3f, %.3f, %.3f) m' % (
            name, K[0, 0], K[1, 1], K[0, 2], K[1, 2], t[0], t[1], t[2]))

    print('Loading GT', args.gt_pkl)
    gt = load_gt_pkl(args.gt_pkl)
    src_infos = gt['infos'] if isinstance(gt, dict) else gt
    print('  %d source frames, metadata=%s' % (
        len(src_infos), gt.get('metadata') if isinstance(gt, dict) else None))

    if os.path.exists(args.lmdb_path):
        if not args.overwrite:
            raise SystemExit(
                'LMDB already exists: %s (pass --overwrite)' % args.lmdb_path)
        shutil.rmtree(args.lmdb_path)

    kept = []
    skipped = []
    layout_counts = Counter()

    for i, src in enumerate(src_infos):
        token = str(src['token'])
        try:
            clip_dir, frame = resolve_clip(src, args.data_root)
        except ValueError as e:
            skipped.append((token, str(e)))
            continue
        bins = {}
        ok = True
        for cam in CAM_NAMES:
            bpath = clip_file(clip_dir, frame, CAM_VIEW[cam])
            if not bpath:
                ok = False
                skipped.append((token, 'missing %s/%s_%s.bin' % (
                    clip_dir, frame, CAM_VIEW[cam])))
                break
            if os.path.getsize(bpath) != RGB_SIZE:
                ok = False
                skipped.append((token, 'bad_bin_size ' + bpath))
                break
            bins[cam] = os.path.abspath(bpath)
        if not ok:
            continue
        layout_counts[bin_layout_from_path(bins['FRONT'])] += 1

        l2e_r = src['lidar2ego_rotation']
        l2e_t = np.asarray(src['lidar2ego_translation'], dtype=np.float32)

        cams = OrderedDict()
        for cam in CAM_NAMES:
            cc = cam_calib[cam]
            src_cam = src['cams'][cam]
            # beijing GT is ego-frame; FastBEV LiDARInstance3DBoxes == ego.
            cams[cam] = {
                'data_path': bins[cam],
                'type': cam,
                'sample_data_token': '%s_%s' % (token, cam),
                'sensor2ego_translation': cc['sensor2ego_translation'].copy(),
                'sensor2ego_rotation': list(cc['sensor2ego_rotation']),
                'ego2global_translation': np.zeros(3, dtype=np.float32),
                'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],
                'timestamp': src_cam.get('timestamp', src['timestamp']),
                'sensor2lidar_rotation': cc['R_cam2ego'].copy(),
                'sensor2lidar_translation': cc['sensor2ego_translation'].copy(),
                'cam_intrinsic': cc['cam_intrinsic'].copy(),
                'distortion': cc['distortion'].copy(),
            }

        vel_path = clip_file(clip_dir, frame, 'cur_vel')
        if vel_path:
            vel = float(np.fromfile(vel_path, dtype=np.float32)[0])
        else:
            vel = float(np.asarray(src.get('velo', [0.0])).reshape(-1)[0])

        names = np.asarray(src.get('gt_names', []))
        boxes = pad_boxes9(src.get('gt_boxes', np.zeros((0, 7), np.float32)))
        n_box = int(boxes.shape[0])
        if len(names) != n_box:
            names = np.array(['unknown'] * n_box, dtype=object)
        velo_obj = src.get('gt_velocity')
        if velo_obj is None or np.asarray(velo_obj).size != n_box * 2:
            gt_velocity = np.zeros((n_box, 2), dtype=np.float32)
        else:
            gt_velocity = np.asarray(velo_obj, dtype=np.float32).reshape(n_box, 2)
        boxes[:, 7:9] = gt_velocity
        # Sparse4D boxes are lidar-frame; beijing FastBEV expects ego-frame.
        boxes = transform_boxes_lidar_to_ego(boxes, l2e_r, l2e_t)
        gt_velocity = boxes[:, 7:9].copy() if n_box else gt_velocity
        lanes, lane_types = transform_lanes_lidar_to_ego(
            src.get('lanes'), src.get('lane_types'), l2e_r, l2e_t)

        valid = src.get('valid_flag')
        if valid is None or len(np.asarray(valid).reshape(-1)) != n_box:
            valid_flag = np.ones((n_box,), dtype=bool)
        else:
            valid_flag = np.asarray(valid).reshape(-1).astype(bool)

        kept.append({
            'token': token,
            'timestamp': int(src['timestamp']),
            'lidar_path': '',
            'scene_token': src.get('scene_token', os.path.basename(clip_dir)),
            'version': 'beijing',
            'cams': cams,
            'lidar2ego_rotation': list(l2e_r),
            'lidar2ego_translation': l2e_t.copy(),
            'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],
            'ego2global_translation': np.zeros(3, dtype=np.float32),
            'velo': np.array([vel, 0.0], dtype=np.float32),
            'gt_boxes': boxes,
            'gt_names': names,
            'gt_velocity': gt_velocity,
            'valid_flag': valid_flag,
            'num_lidar_pts': np.ones((n_box,), dtype=np.int32),
            'num_radar_pts': np.zeros((n_box,), dtype=np.int32),
            'sweeps': [],
            'lanes': lanes,
            'lane_types': lane_types,
            'prev': None,
            'next': None,
            'ego_pose_valid': True,
            '_src_clip_dir': clip_dir,
            '_src_frame': frame,
        })
        if (i + 1) % 500 == 0:
            print('  convert %d/%d  kept=%d skipped=%d' % (
                i + 1, len(src_infos), len(kept), len(skipped)))

    if args.drop_prefix_frames > 0:
        n_drop = min(args.drop_prefix_frames, len(kept))
        if n_drop:
            print('Dropping first %d frames: %s .. %s' % (
                n_drop, kept[0]['token'], kept[n_drop - 1]['token']))
            kept = kept[n_drop:]

    print('Integrating ego poses from vel + yawrate ...')
    integrate_ego_poses(kept)
    fill_prev_next(kept)
    strip_src_tmp(kept)
    n_pose = sum(1 for x in kept if x.get('ego_pose_valid'))
    n_prev = sum(1 for x in kept if x['prev'])
    print('  ego_pose_valid %d/%d, frames with prev %d/%d' % (
        n_pose, len(kept), n_prev, len(kept)))
    if kept:
        print('  first %s pose t=%s  last %s pose t=%s' % (
            kept[0]['token'], kept[0]['ego2global_translation'],
            kept[-1]['token'], kept[-1]['ego2global_translation']))

    print('Writing LMDB %s  (%d frames)' % (args.lmdb_path, len(kept)))
    os.makedirs(os.path.dirname(args.lmdb_path) or '.', exist_ok=True)
    env = lmdb.open(args.lmdb_path, map_size=int(args.map_size_gb * 1024**3))
    with env.begin(write=True) as txn:
        for i, info in enumerate(kept):
            txn.put(str(i).encode(), pickle.dumps(info, protocol=4))
            if (i + 1) % 1000 == 0:
                print('  put %d/%d' % (i + 1, len(kept)))
        txn.put(b'__len__', str(len(kept)).encode())
    env.close()

    print('Done.')
    print('  frames : %d' % len(kept))
    print('  skipped: %d' % len(skipped))
    for item in skipped[:20]:
        print('    ', item)
    if skipped:
        print('    ... %d total skipped' % len(skipped))
    n_box = int(sum(len(x['gt_boxes']) for x in kept))
    n_empty = int(sum(1 for x in kept if len(x['gt_boxes']) == 0))
    zs = np.concatenate([
        x['gt_boxes'][:, 2] for x in kept if len(x['gt_boxes'])
    ]) if n_box else np.zeros((0,), dtype=np.float32)
    print('  boxes  : %d  empty frames: %d' % (n_box, n_empty))
    n_lane = int(sum(len(x.get('lanes') or []) for x in kept))
    n_lane_fr = int(sum(1 for x in kept if x.get('lanes')))
    type_counts = Counter()
    for x in kept:
        for tp in (x.get('lane_types') or []):
            type_counts[tp] += 1
    print('  lanes  : %d polylines on %d frames  %s' % (
        n_lane, n_lane_fr, dict(type_counts)))
    if len(zs):
        print('  box z (ego, should be ~0.5-1.5 on ground): '
              'min=%.2f mean=%.2f max=%.2f' % (
                  float(zs.min()), float(zs.mean()), float(zs.max())))
    print('  layout : %s  (0902-0905=hwc, 0907+=chw, bins unchanged)' % (
        dict(layout_counts)))
    print('  lmdb   : %s' % args.lmdb_path)


if __name__ == '__main__':
    main()
