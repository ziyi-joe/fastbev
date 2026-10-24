#!/usr/bin/env python3
"""Visualize FastBEV training GT after the data pipeline.

Runs the config pipeline (load + PreparePnP + RandomAug + range filter)
and draws GT on the *augmented* camera images using the post-aug
lidar2img / ego2img matrices. Skips Normalize / FormatBundle / Collect so
the images stay uint8.

Layout: cameras stacked top-down on the left, BEV on the right. Ego history
is transformed into the current frame via inv(ego2global_curr) @ ego2global_hist.
Lane GT (``lanes`` / ``lane_types``) is drawn on both cameras (ego z=0) and BEV.

Example:
  conda run -n fastbev python tools/vis_gt_lmdb.py \\
      --config configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \\
      --ann-file /data1/ziyi/fastbev_train_data/0920_dianchuang_data.lmdb \\
      --output-dir ./vis_gt_0920 --max-frames 30 --sequential --test-pipeline
"""
from __future__ import annotations

import argparse
import copy
import os
import os.path as osp
import sys
from collections import Counter

import cv2
import numpy as np

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
mmdet3d_root = os.environ.get('MMDET3D')
if mmdet3d_root is not None and osp.exists(mmdet3d_root):
    sys.path.insert(0, mmdet3d_root)

W, L, H, YAW = 3, 4, 5, 6
BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
CLASS_COLORS = {
    'big_car': (0, 255, 255),
    'small_car': (255, 255, 0),
    'pedestrian': (0, 255, 0),
    'general_object': (0, 0, 255),
}
LANE_COLORS = {
    'solid_lane': (0, 255, 0),
    'dashed_lane': (0, 0, 255),
    'crosswalk': (255, 255, 0),
    'crossing': (255, 255, 0),
}
DEFAULT_LMDB = '/data1/ziyi/fastbev_train_data/0920_dianchuang_data.lmdb'
DEFAULT_CONFIG = osp.join(
    REPO_ROOT,
    'configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py')
SKIP_PIPELINE = (
    'NormalizeMultiviewImage',
    'DefaultFormatBundle3D',
    'Collect3D',
)


def parse_args():
    p = argparse.ArgumentParser(
        description='Visualize FastBEV GT after the data pipeline')
    p.add_argument('--config', default=DEFAULT_CONFIG,
                   help='FastBEV config whose train/test pipeline is applied')
    p.add_argument('--ann-file', default=DEFAULT_LMDB,
                   help='LMDB directory or infos pkl (overrides config ann_file)')
    p.add_argument('--output-dir', default='./vis_gt_lmdb',
                   help='directory for jpg / optional video')
    p.add_argument('--start-frame', type=int, default=0,
                   help='sequential start; ignored unless --sequential')
    p.add_argument('--max-frames', type=int, default=30,
                   help='number of frames to draw (-1 = all)')
    p.add_argument('--seed', type=int, default=0,
                   help='RNG seed for frame sampling and train-time image aug')
    p.add_argument('--sequential', action='store_true',
                   help='draw consecutive frames from --start-frame instead '
                        'of sampling at random')
    p.add_argument('--test-pipeline', action='store_true',
                   help='use the config test pipeline (no random resize/crop/'
                        'rot/flip). Default: train pipeline with aug')
    p.add_argument('--show-temporal', action='store_true',
                   help='also draw adjacent-time cameras from sequential fusion')
    p.add_argument('--cams', nargs='*', default=None,
                   help='camera keys, default: all current-frame cams')
    p.add_argument('--pc-range', nargs=6, type=float,
                   default=[0.0, -25.6, -5.0, 100.0, 25.6, 3.0],
                   metavar=('X0', 'Y0', 'Z0', 'X1', 'Y1', 'Z1'),
                   help='BEV extent; ObjectRangeFilter still uses the config range')
    p.add_argument('--no-range-filter', action='store_true',
                   help='drop ObjectRangeFilter so every stored box is drawn')
    p.add_argument('--image-height', type=int, default=400,
                   help='height of each camera panel; cameras are stacked '
                        'vertically and BEV is drawn to the right')
    p.add_argument('--no-bev', action='store_true')
    p.add_argument('--no-lanes', action='store_true',
                   help='do not overlay lane GT polylines')
    p.add_argument('--ego-hist-frames', type=int, default=-1,
                   help='past frames of the same scene to draw on BEV '
                        '(-1 = all previous in scene, 0 = off)')
    p.add_argument('--no-video', action='store_true')
    p.add_argument('--fps', type=float, default=5)
    p.add_argument('--exclude', default='',
                   help='comma-separated class names to drop')
    return p.parse_args()


def make_vis_pipeline(pipeline, is_train, no_range_filter):
    """Keep geometric / GT transforms; drop normalize + tensor packing."""
    out = []
    for step in pipeline:
        t = step['type']
        if t in SKIP_PIPELINE:
            continue
        if no_range_filter and t == 'ObjectRangeFilter':
            continue
        step = dict(step)
        if t == 'RandomAugImageMultiViewImage':
            step['is_train'] = bool(is_train)
        out.append(step)
    return out


def build_vis_dataset(args):
    from mmcv import Config
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(args.config)
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    if args.test_pipeline:
        src_pipe = cfg.get('test_pipeline', cfg.data.val.pipeline)
        is_train_aug = False
    else:
        src_pipe = cfg.get('train_pipeline', cfg.data.train.pipeline)
        is_train_aug = True

    ds_cfg = copy.deepcopy(cfg.data.train)
    ds_cfg.pipeline = make_vis_pipeline(
        src_pipe, is_train_aug, args.no_range_filter)
    ds_cfg.ann_file = args.ann_file
    ds_cfg.test_mode = True
    ds_cfg.filter_empty_gt = False
    if 'with_box2d' in ds_cfg:
        ds_cfg.with_box2d = False
    dataset = build_dataset(ds_cfg)
    print('  pipeline (%s):' % ('train-aug' if is_train_aug else 'test'))
    for step in ds_cfg.pipeline:
        print('    -', step['type'])
    return dataset


def quat_to_rotmat(q):
    """nuScenes / FastBEV quaternion [w, x, y, z] -> 3x3 rotation."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    w, x, y, z = q[:4]
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n if n > 1e-12 else 0.0
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ], dtype=np.float64)


def pose_to_mat(rot, trans):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rotmat(rot)
    T[:3, 3] = np.asarray(trans, dtype=np.float64).reshape(3)
    return T


def class_color(name):
    if name in CLASS_COLORS:
        return CLASS_COLORS[name]
    rng = np.random.RandomState(abs(hash(name)) % (2 ** 31))
    return tuple(int(c) for c in rng.randint(64, 256, size=3))


def box3d_to_corners(box3d):
    """8 corners, center origin (0.5, 0.5, 0.5), dims = [dx, dy, dz]."""
    box3d = np.asarray(box3d, dtype=np.float64)
    if box3d.ndim == 1:
        box3d = box3d.reshape(1, -1)
    if len(box3d) == 0:
        return np.zeros((0, 8, 3), dtype=np.float64)
    corners_norm = np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)
    corners_norm = corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]]
    corners_norm = corners_norm - np.array([0.5, 0.5, 0.5])
    corners = box3d[:, None, [W, L, H]] * corners_norm.reshape([1, 8, 3])
    rot_cos = np.cos(box3d[:, YAW])
    rot_sin = np.sin(box3d[:, YAW])
    rot_mat = np.tile(np.eye(3)[None], (box3d.shape[0], 1, 1))
    rot_mat[:, 0, 0] = rot_cos
    rot_mat[:, 0, 1] = -rot_sin
    rot_mat[:, 1, 0] = rot_sin
    rot_mat[:, 1, 1] = rot_cos
    corners = (rot_mat[:, None] @ corners[..., None]).squeeze(axis=-1)
    corners += box3d[:, None, :3]
    return corners


def project_corners(corners, lidar2img):
    n = corners.shape[0]
    pts = np.concatenate(
        [corners.reshape(-1, 3), np.ones((n * 8, 1), dtype=np.float64)], axis=1)
    pts = pts @ np.asarray(lidar2img, dtype=np.float64).reshape(4, 4).T
    depth = pts[:, 2].reshape(n, 8)
    pts[:, 2] = np.clip(pts[:, 2], 1e-5, 1e5)
    uv = (pts[:, :2] / pts[:, 2:3]).reshape(n, 8, 2)
    return uv, depth


def gt_corners_and_names(example, class_names, drop_classes):
    bboxes = example.get('gt_bboxes_3d')
    labels = np.asarray(example.get('gt_labels_3d', [])).reshape(-1)
    n = 0 if bboxes is None else len(bboxes)
    if n == 0:
        return np.zeros((0, 8, 3), dtype=np.float64), np.array([], dtype=object)
    corners = bboxes.corners
    if hasattr(corners, 'detach'):
        corners = corners.detach().cpu().numpy()
    else:
        corners = np.asarray(corners)
    corners = corners.astype(np.float64)
    names = np.array([
        class_names[int(i)] if 0 <= int(i) < len(class_names) else 'cls%d' % int(i)
        for i in labels
    ], dtype=object)
    if drop_classes:
        keep = np.array([str(n) not in drop_classes for n in names], dtype=bool)
        corners, names = corners[keep], names[keep]
    return corners, names


def to_uint8_bgr(img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img)


def draw_boxes_on_img(img, corners, names, lidar2img, thickness=2):
    img = np.ascontiguousarray(to_uint8_bgr(img).copy())
    if len(corners) == 0:
        return img, 0
    h, w = img.shape[:2]
    uv, depth = project_corners(corners, lidar2img)
    vis = 0
    for i in range(len(corners)):
        if (depth[i] > 0.1).sum() < 4:
            continue
        pts = uv[i]
        in_img = (
            (pts[:, 0] >= 0) & (pts[:, 0] < w)
            & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        )
        if in_img.sum() == 0:
            continue
        vis += 1
        color = class_color(str(names[i]))
        pts_i = np.clip(pts, -1e4, 1e5).astype(np.int32)
        for a, b in BOX_EDGES:
            cv2.line(img, tuple(pts_i[a]), tuple(pts_i[b]), color, thickness,
                     cv2.LINE_AA)
        valid = depth[i] > 0.1
        anchor = pts[valid].mean(axis=0) if valid.any() else pts.mean(axis=0)
        x, y = int(anchor[0]), int(max(anchor[1] - 8, 12))
        text = str(names[i])
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        x = min(max(x, 0), max(w - tw - 4, 0))
        y = min(max(y, th + 4), h - 1)
        cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 4), color, -1)
        cv2.putText(img, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 1, cv2.LINE_AA)
    return img, vis


def lane_color(name):
    return LANE_COLORS.get(str(name), (200, 200, 200))


def get_gt_lanes(example, info=None):
    """List of (name, (N, 2) ego-XY) from pipeline output or LMDB info."""
    lanes = example.get('lanes') if example is not None else None
    types = example.get('lane_types') if example is not None else None
    if not lanes and info is not None:
        lanes = info.get('lanes')
        types = info.get('lane_types')
    lanes = lanes or []
    types = types or []
    out = []
    for ln, tp in zip(lanes, types):
        pts = np.asarray(ln, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            continue
        out.append((str(tp), pts[:, :2]))
    return out


def project_xy_z0(pts_xy, lidar2img):
    """Project ego/lidar XY at z=0 through a 4x4 lidar2img."""
    n = len(pts_xy)
    xyz1 = np.concatenate(
        [pts_xy, np.zeros((n, 1), dtype=np.float64),
         np.ones((n, 1), dtype=np.float64)], axis=1)
    p = xyz1 @ np.asarray(lidar2img, dtype=np.float64).reshape(4, 4).T
    depth = p[:, 2]
    uv = p[:, :2] / np.clip(p[:, 2:3], 1e-5, 1e5)
    return uv, depth


def draw_lanes_on_img(img, lanes, lidar2img, thickness=2):
    img = np.ascontiguousarray(to_uint8_bgr(img).copy())
    if not lanes:
        return img
    h, w = img.shape[:2]
    for name, pts in lanes:
        color = lane_color(name)
        uv, depth = project_xy_z0(pts, lidar2img)
        is_line = name not in ('crosswalk', 'crossing')
        if is_line:
            for i in range(len(uv) - 1):
                if depth[i] <= 0.1 or depth[i + 1] <= 0.1:
                    continue
                p0 = (int(round(uv[i, 0])), int(round(uv[i, 1])))
                p1 = (int(round(uv[i + 1, 0])), int(round(uv[i + 1, 1])))
                ret, c0, c1 = cv2.clipLine((0, 0, w, h), p0, p1)
                if ret:
                    cv2.line(img, c0, c1, color, thickness, cv2.LINE_AA)
        else:
            for (u, v), d in zip(uv, depth):
                if d <= 0.1:
                    continue
                x, y = int(round(u)), int(round(v))
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(img, (x, y), 2, color, -1, cv2.LINE_AA)
    return img


def ego_triangle(x, y, yaw, length=4.0, half_w=1.0):
    """Rear-axle triangle in ego xy, heading = yaw (x-forward)."""
    local = np.array(
        [[0.0, half_w], [0.0, -half_w], [length, 0.0]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y], dtype=np.float64)


def hist_to_curr_xy(curr_rot, curr_trans, hist_rot, hist_trans):
    """Historical ego origin + yaw in the current ego/lidar frame.

    p_curr = inv(ego2global_curr) @ ego2global_hist @ [0, 0, 0, 1]
    """
    rel = np.linalg.inv(pose_to_mat(curr_rot, curr_trans)) @ pose_to_mat(
        hist_rot, hist_trans)
    yaw = np.arctan2(rel[1, 0], rel[0, 0])
    return rel[:2, 3], yaw


def collect_ego_history(infos, idx, max_frames, cache):
    """Past (+ current) ego poses of the same scene, oldest first.

    ``cache`` maps frame index -> (scene_token, ego2global_rotation,
    ego2global_translation) so consecutive frames reuse LMDB reads.
    """
    empty = (np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64))
    if max_frames == 0:
        return empty

    def pose_at(j):
        if j not in cache:
            inf = infos[j]
            cache[j] = (
                inf.get('scene_token'),
                inf.get('ego2global_rotation'),
                inf.get('ego2global_translation'),
            )
        return cache[j]

    scene, curr_r, curr_t = pose_at(idx)
    if curr_t is None or curr_r is None:
        return empty
    limit = 10 ** 9 if max_frames < 0 else int(max_frames)
    ids = [idx]
    j = idx - 1
    while j >= 0 and len(ids) - 1 < limit:
        prev_scene, prev_r, prev_t = pose_at(j)
        if scene is not None and prev_scene != scene:
            break
        if prev_t is None or prev_r is None:
            break
        ids.append(j)
        j -= 1
    ids.reverse()
    xys = np.zeros((len(ids), 2), dtype=np.float64)
    yaws = np.zeros((len(ids),), dtype=np.float64)
    for k, src_i in enumerate(ids):
        _, src_r, src_t = pose_at(src_i)
        xy, yaw = hist_to_curr_xy(curr_r, curr_t, src_r, src_t)
        xys[k] = xy
        yaws[k] = yaw
    return xys, yaws


def draw_bev(corners, names, pc_range, bev_h, ego_hist_xy=None, ego_hist_yaw=None,
             lanes=None):
    x0, y0, _, x1, y1, _ = [float(v) for v in pc_range]
    # History sits behind the current ego (x<0). Keep a rear margin so the
    # trail is visible; cap so a long scene does not squash the forward view.
    if ego_hist_xy is not None and len(ego_hist_xy) > 0:
        x0 = min(x0, max(float(ego_hist_xy[:, 0].min()) - 2.0, -40.0))
        y0 = min(y0, max(float(ego_hist_xy[:, 1].min()) - 2.0, y0 - 20.0))
        y1 = max(y1, min(float(ego_hist_xy[:, 1].max()) + 2.0, y1 + 20.0))
    span_x = max(x1 - x0, 1e-3)
    span_y = max(y1 - y0, 1e-3)
    bev_w = max(int(round(bev_h * span_y / span_x)), 64)
    bev = np.full((bev_h, bev_w, 3), 32, dtype=np.uint8)

    def to_uv(x, y, clip=True):
        u = (y1 - y) / span_y * (bev_w - 1)
        v = (x1 - x) / span_x * (bev_h - 1)
        if clip:
            u = np.clip(u, 0, bev_w - 1)
            v = np.clip(v, 0, bev_h - 1)
        return int(round(u)), int(round(v))

    grid = (70, 70, 70)
    x_grid0 = np.floor(x0 / 10.0) * 10.0
    for x in np.arange(x_grid0, x1 + 1e-3, 10):
        cv2.line(bev, to_uv(x, y0), to_uv(x, y1), grid, 1)
        cv2.putText(bev, '%dm' % int(x), to_uv(x, y0 + 1.5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 140), 1,
                    cv2.LINE_AA)
    for y in np.arange(y0, y1 + 1e-3, 10):
        cv2.line(bev, to_uv(x0, y), to_uv(x1, y), grid, 1)
    cv2.line(bev, to_uv(x0, 0), to_uv(x1, 0), (90, 90, 90), 1)
    cv2.line(bev, to_uv(0, y0), to_uv(0, y1), (90, 90, 90), 1)

    if lanes:
        for name, pts in lanes:
            color = lane_color(name)
            uv = np.array(
                [to_uv(p[0], p[1], clip=False) for p in pts], dtype=np.int32)
            if name in ('crosswalk', 'crossing'):
                for u, v in uv:
                    if 0 <= u < bev_w and 0 <= v < bev_h:
                        cv2.circle(bev, (u, v), 2, color, -1, cv2.LINE_AA)
            elif len(uv) >= 2:
                cv2.polylines(bev, [uv], False, color, 2, cv2.LINE_AA)

    if ego_hist_xy is not None and len(ego_hist_xy) > 0:
        pts = np.array(
            [to_uv(p[0], p[1], clip=False) for p in ego_hist_xy], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(bev, [pts], False, (0, 140, 255), 2, cv2.LINE_AA)
        n_hist = len(ego_hist_xy)
        # ghost ego poses, subsample so a long scene does not fill the BEV
        step = max(1, n_hist // 25)
        for k in range(0, n_hist - 1, step):
            hx, hy = float(ego_hist_xy[k, 0]), float(ego_hist_xy[k, 1])
            if hx < x0 or hx > x1 or hy < y0 or hy > y1:
                continue
            t = k / max(n_hist - 1, 1)
            color = (0, int(60 + 160 * t), int(180 + 75 * t))
            if ego_hist_yaw is not None:
                tri = ego_triangle(hx, hy, ego_hist_yaw[k])
                poly = np.array(
                    [to_uv(p[0], p[1], clip=False) for p in tri], dtype=np.int32)
                cv2.polylines(bev, [poly], True, color, 1, cv2.LINE_AA)
            cv2.circle(bev, to_uv(hx, hy), 3, color, -1, cv2.LINE_AA)

    ego = np.array([to_uv(0, 1.0), to_uv(0, -1.0), to_uv(4.0, 0)], np.int32)
    cv2.fillConvexPoly(bev, ego, (0, 220, 255))

    if len(corners):
        for i in range(len(corners)):
            color = class_color(str(names[i]))
            pts = np.array(
                [to_uv(corners[i, k, 0], corners[i, k, 1]) for k in (0, 3, 7, 4)],
                dtype=np.int32)
            cv2.polylines(bev, [pts], True, color, 2)

    cv2.putText(bev, 'BEV  x forward  y left', (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2, cv2.LINE_AA)
    legend_y = 56
    seen = []
    for name in names:
        name = str(name)
        if name in seen:
            continue
        seen.append(name)
        cv2.rectangle(bev, (12, legend_y - 12), (28, legend_y + 2),
                      class_color(name), -1)
        cv2.putText(bev, name, (34, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    class_color(name), 1, cv2.LINE_AA)
        legend_y += 22
    if ego_hist_xy is not None and len(ego_hist_xy) > 1:
        cv2.rectangle(bev, (12, legend_y - 12), (28, legend_y + 2),
                      (0, 140, 255), -1)
        cv2.putText(bev, 'ego hist (%d)' % (len(ego_hist_xy) - 1),
                    (34, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 140, 255), 1, cv2.LINE_AA)
        legend_y += 22
    if lanes:
        seen_l = []
        for name, _ in lanes:
            if name in seen_l:
                continue
            seen_l.append(name)
            cv2.rectangle(bev, (12, legend_y - 12), (28, legend_y + 2),
                          lane_color(name), -1)
            cv2.putText(bev, name, (34, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        lane_color(name), 1, cv2.LINE_AA)
            legend_y += 22
    return bev


def put_banner(img, text):
    img = img.copy()
    h, w = img.shape[:2]
    bar_h = max(28, h // 16)
    cv2.rectangle(img, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.putText(img, text, (8, int(bar_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def resize_h(img, height):
    h, w = img.shape[:2]
    if h == height:
        return img
    return cv2.resize(img, (max(1, int(round(w * height / h))), height),
                      interpolation=cv2.INTER_AREA)


def pad_to_width(img, width):
    h, w = img.shape[:2]
    if w >= width:
        return img
    out = np.zeros((h, width, 3), dtype=img.dtype)
    out[:, :w] = img
    return out


def stack_cameras(cam_imgs, height):
    """Resize each camera to `height`, pad to a shared width, stack top-down."""
    resized = [resize_h(img, height) for img in cam_imgs]
    width = max(p.shape[1] for p in resized)
    return np.concatenate([pad_to_width(p, width) for p in resized], axis=0)


def current_cam_count(example, n_imgs):
    intr = example.get('intrinsic')
    if isinstance(intr, (list, tuple)) and len(intr) > 0:
        return min(len(intr), n_imgs)
    return min(2, n_imgs)


def iter_cam_panels(example, all_cams, cam_keys, show_temporal):
    """Yield (cam_name, img, lidar2img, banner_tag) for panels to draw."""
    imgs = example['img']
    extrinsics = example['lidar2img']['extrinsic']
    n_imgs = min(len(imgs), len(extrinsics))
    n_curr = current_cam_count(example, n_imgs)
    name_to_i = {name: i for i, name in enumerate(all_cams)}
    sel = []
    for name in cam_keys:
        if name not in name_to_i:
            raise SystemExit('Unknown cam %r. Available: %s' % (name, all_cams))
        idx = name_to_i[name]
        if idx >= n_curr:
            raise SystemExit(
                'Cam %r is not a current-frame camera (n_curr=%d)' % (
                    name, n_curr))
        sel.append((name, idx))

    t_max = (n_imgs + n_curr - 1) // n_curr if show_temporal else 1
    for t in range(t_max):
        tag = 't0' if t == 0 else 't-%d' % t
        for name, idx in sel:
            i = t * n_curr + idx
            if i >= n_imgs:
                continue
            yield name, imgs[i], extrinsics[i], tag


def main():
    args = parse_args()
    drop = set(x.strip() for x in args.exclude.split(',') if x.strip())
    print('Loading', args.ann_file)
    print('  config', args.config)
    dataset = build_vis_dataset(args)
    infos = dataset.data_infos
    class_names = list(dataset.CLASSES)
    n_all = len(dataset)
    if args.sequential:
        end = n_all if args.max_frames < 0 else min(
            n_all, args.start_frame + args.max_frames)
        start = max(0, args.start_frame)
        frame_ids = list(range(start, end))
        print('  %d frames total, sequential [%d, %d)' % (n_all, start, end))
    else:
        n_draw = n_all if args.max_frames < 0 else min(n_all, args.max_frames)
        rng = np.random.RandomState(args.seed)
        frame_ids = rng.choice(n_all, size=n_draw, replace=False).tolist()
        print('  %d frames total, random %d frames (seed=%d)' % (
            n_all, n_draw, args.seed))

    if not frame_ids:
        raise SystemExit('No frames to draw')

    os.makedirs(args.output_dir, exist_ok=True)
    sample = infos[frame_ids[0]]
    all_cams = list(sample['cams'].keys())
    cam_keys = list(args.cams) if args.cams else all_cams

    writer = None
    cls_hist = Counter()
    n_ok = 0
    pose_cache = {}
    for i in frame_ids:
        # Reproducible per-frame train aug (RandomAug uses np.random).
        np.random.seed(args.seed + int(i))
        try:
            example = dataset[i]
        except Exception as e:
            print('  skip %d: %s' % (i, e))
            continue
        corners, names = gt_corners_and_names(example, class_names, drop)
        cls_hist.update(str(n) for n in names.tolist())
        lanes = [] if args.no_lanes else get_gt_lanes(example, infos[i])

        cam_panels = []
        token = example.get('sample_idx', infos[i].get('token', i))
        for cam_name, img, lidar2img, tag in iter_cam_panels(
                example, all_cams, cam_keys, args.show_temporal):
            vis_img = draw_lanes_on_img(img, lanes, lidar2img)
            vis_img, vis = draw_boxes_on_img(
                vis_img, corners, names, lidar2img)
            cam_panels.append(put_banner(
                vis_img, '%s %s  box=%d/%d lane=%d  %s' % (
                    cam_name, tag, vis, len(corners), len(lanes), token)))
        if not cam_panels:
            print('  skip %d: no camera panels' % i)
            continue

        cam_stack = stack_cameras(cam_panels, args.image_height)
        if args.no_bev:
            canvas = cam_stack
        else:
            ego_xy, ego_yaw = collect_ego_history(
                infos, i, args.ego_hist_frames, pose_cache)
            bev = draw_bev(
                corners, names, args.pc_range, cam_stack.shape[0],
                ego_hist_xy=ego_xy, ego_hist_yaw=ego_yaw, lanes=lanes)
            canvas = np.concatenate([cam_stack, bev], axis=1)
        out_path = osp.join(args.output_dir, '%06d.jpg' % i)
        cv2.imwrite(out_path, canvas)
        n_ok += 1

        if not args.no_video:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(
                    osp.join(args.output_dir, 'gt.mp4'), fourcc, args.fps,
                    (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)

        if (n_ok % 20) == 0:
            print('  %d frames' % n_ok)

    if writer is not None:
        writer.release()
        print('video ->', osp.join(args.output_dir, 'gt.mp4'))
    print('Done. %d frames -> %s' % (n_ok, args.output_dir))
    print('  class counts:', dict(cls_hist))


if __name__ == '__main__':
    main()
