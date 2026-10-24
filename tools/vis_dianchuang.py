#!/usr/bin/env python3
"""
Visualization script for FastBEV inference on dianchuang real-vehicle data.

Projects 3D detection boxes onto both camera views (FRONT = 2MP image0,
FRONT_30 = 8MP image1) and draws a BEV top-down view, then saves annotated
frames. Used to verify camera intrinsics/extrinsics: if a camera's
calibration is correct, the projected 3D boxes should align with the objects
in its image.

Data format (all dianchuang data since 0826):
  <DATA_ROOT>/sub_XXXX/{rgb,nv12}/dianchuang_infos.pkl + images/
  rgb images 704x256, nv12 images 1920x1080; rgb/nv12 timestamps correspond.

Usage:
   python tools/vis_dianchuang.py \
       configs/fastbev/exp/paper/fastbev_m0_dianchuang_infer_v2.py \
       /root/ziyi/fastbev/work_dirs/0607/epoch_30.pth \
       --ann-file /path/to/dianchuang_infos.pkl \
       --image-root /path/to/images \
       --work-dir ./pkl_conv \
       --output-dir ./vis_output \
       --start-frame 0 --max-frames 50

  --ann-file accepts a numpy>=2-pickled pkl with Windows data_paths: it is
  auto-remapped to --image-root and re-serialized as a numpy<2 native pkl.
  See vis_dianchuang_batch.sh for batch runs over segments/formats.
"""

import argparse
import os
import pickle
import sys

import cv2
import mmcv
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.datasets.dianchuang_bin import (
    is_dianchuang_bin, try_read_dianchuang_bin_bgr)
from mmdet3d.models import build_model

# ── Box edge indices for drawing 3D cuboids ──
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0),   # bottom face
             (4, 5), (5, 6), (6, 7), (7, 4),   # top face
             (0, 4), (1, 5), (2, 6), (3, 7)]   # vertical edges

# ── Class colors (BGR) ──
CLASS_COLORS = {
    0: (0, 255, 255),     # big_car - yellow
    1: (255, 255, 0),     # small_car - cyan
    2: (0, 255, 0),       # pedestrian - green
    3: (0, 0, 255),       # general_object - red
}

CLASS_NAMES = ['big_car', 'small_car', 'pedestrian', 'general_object']


def lidar2camera_coords(points_lidar, lidar2camera):
    """Transform points from LiDAR to camera 3D coordinates."""
    pts_homo = np.concatenate(
        [points_lidar, np.ones((points_lidar.shape[0], 1), dtype=points_lidar.dtype)], axis=1)
    pts_cam_homo = pts_homo @ lidar2camera.T
    return pts_cam_homo[:, :3]


def project_camera_to_img(points_camera, intrinsic):
    """Project camera 3D points to image plane."""
    valid = points_camera[:, 2] > 0.5
    z_safe = np.where(points_camera[:, 2:3] > 0.5, points_camera[:, 2:3], 1.0)
    pts_norm = points_camera[:, :3] / z_safe
    pts_2d = pts_norm @ intrinsic.T
    return pts_2d[:, :2], valid


def clip_line_at_camera_plane(p1, p2, z_threshold=0.5):
    """Clip a 3D line segment at the camera near plane z=z_threshold."""
    z1, z2 = p1[2], p2[2]
    if z1 >= z_threshold and z2 >= z_threshold:
        return p1.copy(), p2.copy(), True
    if z1 < z_threshold and z2 < z_threshold:
        return None, None, False
    t = (z_threshold - z1) / (z2 - z1)
    p_clip = p1 + t * (p2 - p1)
    if z1 < z_threshold:
        return p_clip, p2.copy(), True
    else:
        return p1.copy(), p_clip, True


def clip_line_to_img_bounds(p1, p2, width, height):
    """Clip 2D line segment to image boundaries (Cohen-Sutherland)."""
    x1, y1 = p1
    x2, y2 = p2
    t_min, t_max = 0.0, 1.0
    dx, dy = x2 - x1, y2 - y1
    for p, q in [(x1, -dx), (width - 1 - x1, dx), (y1, -dy), (height - 1 - y1, dy)]:
        if abs(q) < 1e-6:
            if p < 0:
                return None, None, False
        else:
            t = p / q
            if q < 0:
                t_min = max(t_min, t)
            else:
                t_max = min(t_max, t)
            if t_min > t_max:
                return None, None, False
    return (int(x1 + t_min * dx), int(y1 + t_min * dy)), \
           (int(x1 + t_max * dx), int(y1 + t_max * dy)), True


def draw_boxes_on_image(img, boxes_3d, labels, scores, lidar2camera, intrinsic,
                        danger_flags=None, velocities=None, ttcs=None):
    """Draw 3D bounding boxes on an image.

    Args:
        img: BGR image (numpy array).
        boxes_3d: LiDARInstance3DBoxes or tensor [N, 9] in ego frame.
        labels: tensor of class indices.
        scores: tensor of confidence scores.
        lidar2camera: 4x4 transform from ego/lidar to camera frame.
        intrinsic: 3x3 camera intrinsic matrix.
        danger_flags: optional list[bool], TTC collision-risk boxes drawn red.
        velocities: optional list of (vx, vy, speed) or None per box.
        ttcs: optional list of TTC seconds or None per box.
    """
    h, w = img.shape[:2]
    vis_scale = max(h / 400.0, 0.6)
    line_thickness = max(2, int(round(2 * vis_scale)))
    danger_thickness = max(line_thickness + 1, int(round(3 * vis_scale)))
    font_scale = 0.5 * vis_scale
    text_thickness = max(1, int(round(2 * vis_scale)))
    danger_color = (0, 0, 255)

    if hasattr(boxes_3d, 'tensor'):
        corners_ego = boxes_3d.tensor.cpu().numpy()
    else:
        corners_ego = boxes_3d.cpu().numpy()

    # Get 8 corners per box in ego frame
    if hasattr(boxes_3d, 'corners'):
        corners = boxes_3d.corners.numpy()  # [N, 8, 3]
    else:
        # Compute corners from [x,y,z,w,l,h,yaw,vx,vy]
        corners = compute_box_corners(corners_ego)

    N = corners.shape[0]
    corners_flat = corners.reshape(-1, 3)

    # Transform to camera coords
    corners_cam = lidar2camera_coords(corners_flat, lidar2camera)
    corners_cam = corners_cam.reshape(N, 8, 3)

    for i in range(N):
        label_idx = int(labels[i].item()) if hasattr(labels[i], 'item') else int(labels[i])
        score = float(scores[i].item()) if hasattr(scores[i], 'item') else float(scores[i])
        is_dangerous = bool(danger_flags[i]) if danger_flags is not None and i < len(danger_flags) else False
        color = danger_color if is_dangerous else CLASS_COLORS.get(label_idx, (128, 128, 128))
        thickness = danger_thickness if is_dangerous else line_thickness

        for idx1, idx2 in BOX_EDGES:
            p1c = corners_cam[i, idx1]
            p2c = corners_cam[i, idx2]
            p1c_clip, p2c_clip, ok = clip_line_at_camera_plane(p1c, p2c)
            if not ok:
                continue
            pts_cam = np.array([p1c_clip, p2c_clip])
            pts_img, _ = project_camera_to_img(pts_cam, intrinsic)
            p1i = pts_img[0].astype(int)
            p2i = pts_img[1].astype(int)
            p1i, p2i, ok = clip_line_to_img_bounds(p1i, p2i, w, h)
            if ok:
                cv2.line(img, tuple(p1i), tuple(p2i), color=color, thickness=thickness)

        # Draw label + score + speed at projected center of bottom face
        bottom_center_cam = corners_cam[i, :4].mean(axis=0)  # bottom 4 corners avg
        if bottom_center_cam[2] > 0.5:
            pt_img, valid = project_camera_to_img(bottom_center_cam.reshape(1, 3), intrinsic)
            if valid[0]:
                tx, ty = int(pt_img[0, 0]), int(pt_img[0, 1])
                if 0 <= tx < w and 0 <= ty < h:
                    text = f'{CLASS_NAMES[label_idx]} {score:.2f}'
                    if velocities is not None and i < len(velocities) and velocities[i] is not None:
                        text += f' {velocities[i][2]:.1f}m/s'
                    if ttcs is not None and i < len(ttcs) and ttcs[i] is not None and ttcs[i] < 90:
                        text += f' TTC={ttcs[i]:.1f}s'
                    cv2.putText(img, text, (tx, ty - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, text_thickness)


def compute_box_corners(boxes):
    """Compute 8 corners from [x, y, z, w, l, h, yaw, vx, vy] boxes.

    Matches ``LiDARInstance3DBoxes.corners``: width along the x (forward)
    axis, length along the y (left) axis, bottom-centered z, rotated by yaw
    around the z axis.

    Args:
        boxes: [N, 9] numpy array (x,y,z,w,l,h,yaw,vx,vy).

    Returns:
        corners: [N, 8, 3] numpy array.
    """
    N = boxes.shape[0]
    corners = np.zeros((N, 8, 3), dtype=np.float32)

    for i in range(N):
        x, y, z = boxes[i, 0], boxes[i, 1], boxes[i, 2]
        w, l, h = boxes[i, 3], boxes[i, 4], boxes[i, 5]
        yaw = boxes[i, 6]

        cos_y = np.cos(yaw)
        sin_y = np.sin(yaw)

        # Corner order matches LiDARInstance3DBoxes.corners:
        # (x0y0z0, x0y0z1, x0y1z1, x0y1z0, x1y0z0, x1y0z1, x1y1z1, x1y1z0)
        dx = np.array([-w / 2, -w / 2, -w / 2, -w / 2, w / 2, w / 2, w / 2, w / 2])
        dy = np.array([-l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2])
        dz = np.array([0, h, h, 0, 0, h, h, 0])

        corners[i, :, 0] = x + dx * cos_y - dy * sin_y
        corners[i, :, 1] = y + dx * sin_y + dy * cos_y
        corners[i, :, 2] = z + dz

    return corners


def draw_bev(ax, boxes_3d, labels, scores, score_thr=0.0, danger_flags=None):
    """Draw BEV top-down view with ego vehicle and detections.

    Uses the same corners as ``draw_boxes_on_image`` (i.e.
    ``LiDARInstance3DBoxes.corners``) so the BEV orientation matches the
    camera projections. In that convention the length is along the y (left)
    axis and the width along the x (forward) axis.

    Args:
        ax: matplotlib axis.
        boxes_3d: LiDARInstance3DBoxes or numpy array [N, 9].
        labels: tensor/numpy of class indices.
        scores: tensor/numpy of scores.
        score_thr: minimum score to draw.
        danger_flags: optional list[bool] to draw TTC-risk boxes in red.
    """
    # Draw ego vehicle
    ego_l, ego_w = 4.0, 2.0
    ego_corners = np.array([
        [ego_l / 2, -ego_w / 2],
        [ego_l / 2, ego_w / 2],
        [-ego_l / 2, ego_w / 2],
        [-ego_l / 2, -ego_w / 2],
        [ego_l / 2, -ego_w / 2],
    ])
    # x-axis = right(-left), y-axis = forward; ego at bottom-center.
    ax.fill(-ego_corners[:, 1], ego_corners[:, 0],
            facecolor='#4FC3F7', edgecolor='#E3F2FD', linewidth=1.5, zorder=5)
    ax.plot(-ego_corners[:, 1], ego_corners[:, 0],
            color='#E3F2FD', linewidth=1.5, zorder=5)

    # Handle the empty-detection case: LiDARInstance3DBoxes.corners asserts
    # when the box list is empty, so bail out after drawing ego.
    if hasattr(boxes_3d, 'tensor'):
        n_boxes = boxes_3d.tensor.shape[0]
    elif hasattr(boxes_3d, '__len__'):
        n_boxes = len(boxes_3d)
    else:
        n_boxes = boxes_3d.shape[0]
    if n_boxes == 0:
        return

    if hasattr(boxes_3d, 'corners'):
        corners = boxes_3d.corners.cpu().numpy()  # [N, 8, 3] in ego frame
    else:
        box_data = boxes_3d.cpu().numpy() if hasattr(boxes_3d, 'cpu') else boxes_3d
        corners = compute_box_corners(box_data)

    # Bottom-face corner indices of LiDARInstance3DBoxes.corners (z0 plane),
    # in closed-loop order: x0y0z0 -> x0y1z0 -> x1y1z0 -> x1y0z0.
    bottom_idx = [0, 2, 6, 4, 0]
    # Bright colors for dark BEV background
    color_hex = {0: '#FFD54F', 1: '#4FC3F7', 2: '#69F0AE', 3: '#FFAB40'}

    for i in range(len(corners)):
        score = float(scores[i]) if hasattr(scores, '__len__') else float(scores[i])
        if score < score_thr:
            continue
        label_idx = int(labels[i]) if hasattr(labels, '__len__') else int(labels[i])

        xs = corners[i, bottom_idx, 0]  # forward
        ys = corners[i, bottom_idx, 1]  # left
        is_dangerous = bool(danger_flags[i]) if danger_flags is not None and i < len(danger_flags) else False
        c = '#FF5252' if is_dangerous else color_hex.get(label_idx, '#B0BEC5')
        ax.plot(-ys, xs, color=c, linewidth=2.5 if is_dangerous else 1.6)
        ax.text(-ys[0], xs[0], f'{CLASS_NAMES[label_idx]} {score:.2f}',
                fontsize=6, color=c)


def render_bev_to_array(boxes_3d, labels, scores, bev_range, out_size,
                        danger_flags=None, ego_vel=None):
    """Render the BEV view to a fixed-size (square) RGB numpy array.

    Uses a figure/axes that exactly fill the canvas so there is no whitespace,
    unlike the previous ``plt.subplots`` + ``tight_layout`` approach whose
    layout varied per frame.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    bg = '#121212'
    dpi = 100
    fig = plt.figure(figsize=(out_size / dpi, out_size / dpi), dpi=dpi,
                     facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(bg)
    ax.set_xlim(-bev_range / 2, bev_range / 2)
    ax.set_ylim(0, bev_range)
    ax.set_aspect('equal')
    ax.grid(True, color='#3A3A3A', alpha=0.85, linewidth=0.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#555555')
    ax.text(0.02, 0.98, 'BEV', transform=ax.transAxes,
            fontsize=11, va='top', ha='left', color='#EEEEEE',
            fontweight='bold')
    if ego_vel is not None:
        ax.text(0.98, 0.98,
                f'{ego_vel:.1f} m/s  ({ego_vel * 3.6:.0f} km/h)',
                transform=ax.transAxes, fontsize=10, va='top', ha='right',
                color='#FFD54F', fontweight='bold')
    draw_bev(ax, boxes_3d, labels, scores, score_thr=0.0, danger_flags=danger_flags)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()  # drop alpha
    plt.close(fig)
    return buf


def get_camera_lidar2camera(info, cam_key):
    """Build lidar2camera 4x4 from pkl info for a given camera.

    Since lidar == ego in dianchuang data, this is equivalent to ego2cam.
    """
    sensor2lidar_rot = info['cams'][cam_key]['sensor2lidar_rotation']
    sensor2lidar_trans = info['cams'][cam_key]['sensor2lidar_translation']

    # lidar2sensor = inverse of sensor2lidar
    lidar2sensor_r = np.linalg.inv(sensor2lidar_rot)
    lidar2sensor_t = -lidar2sensor_r @ sensor2lidar_trans

    lidar2cam = np.eye(4, dtype=np.float32)
    lidar2cam[:3, :3] = lidar2sensor_r
    lidar2cam[:3, 3] = lidar2sensor_t
    return lidar2cam


def load_pkl_compat(path):
    """Load a FastBEV pkl, tolerating numpy>=2.0-pickled files under numpy<2.

    numpy>=2.0 pickles arrays via the ``numpy._core`` module, which does not
    exist in numpy<2, so a plain ``pickle.load`` raises ModuleNotFoundError.
    In that case retry with an Unpickler that maps ``numpy._core.*`` ->
    ``numpy.core.*`` (numpy 1.23 still ships the deprecated ``numpy.core``
    alias). Re-serializing afterwards with this env yields a native numpy<2
    pickle that mmcv/dataset can load normally.
    """
    def _plain_load():
        with open(path, 'rb') as f:
            return pickle.load(f)

    try:
        return _plain_load()
    except ModuleNotFoundError as e:
        if 'numpy._core' not in str(e):
            raise

    class _CoreUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith('numpy._core'):
                module = 'numpy.core' + module[len('numpy._core'):]
            return super().find_class(module, name)

    with open(path, 'rb') as f:
        return _CoreUnpickler(f).load()


def remap_pkl_paths(pkl_path, out_pkl, image_root, stride=1):
    """Rewrite ``data_path`` in a FastBEV pkl so images resolve on this host.

    A pkl may reference images by paths that are invalid on the current machine
    (e.g. ``H:\\aebs项目资料\\...\\images\\0_image0.jpg`` from a Windows host).
    For every camera frame -- the current one plus all ``prev``/``next``
    neighbours used by temporal fusion -- if the stored path does not exist,
    fall back to ``<image_root>/<basename>``. The patched pkl is written to
    ``out_pkl`` as a native (numpy<2) pickle that mmcv can load.

    Args:
        pkl_path: input FastBEV annotation pkl.
        out_pkl: path of the patched pkl to write.
        image_root: directory that holds the images (basenames must match).
    """
    data = load_pkl_compat(pkl_path)

    def _basename(p):
        # Windows separator may appear in paths authored on another host
        # (os.path.basename on Linux only splits on '/').
        return p.replace('\\', '/').split('/')[-1]

    def _remap_cams(cams):
        for cam_name, cam in cams.items():
            p = cam.get('data_path', '')
            if not p or os.path.exists(p):
                continue
            cand = os.path.join(image_root, _basename(p))
            if os.path.exists(cand):
                cam['data_path'] = cand
            else:
                print(f'  Warning: image not found for {p} '
                      f'(tried {cand})')

    for info in data['infos']:
        _remap_cams(info['cams'])
        # prev/next may be dict-neighbours (with their own cams) or int
        # indices into data['infos']; ints reference other infos whose cams
        # are remapped by the loop above, so only dicts need direct handling.
        for adj_list in (info.get('prev'), info.get('next')):
            if adj_list:
                for adj in adj_list:
                    if isinstance(adj, dict):
                        _remap_cams(adj.get('cams', {}))

    if stride is not None and int(stride) > 1:
        subsample_infos_hz(data, int(stride))

    with open(out_pkl, 'wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Remapped data_path to {image_root} -> {out_pkl}')
    return out_pkl


def _adj_entry_from_info(info):
    """Compact prev/next neighbour used by sequential temporal fusion."""
    cams = {}
    for name, cam in info.get('cams', {}).items():
        cams[name] = {
            'data_path': cam.get('data_path'),
            'sensor2ego_translation': cam.get('sensor2ego_translation'),
            'sensor2ego_rotation': cam.get('sensor2ego_rotation'),
            'sensor2lidar_rotation': cam.get('sensor2lidar_rotation'),
            'sensor2lidar_translation': cam.get('sensor2lidar_translation'),
            'ego2global_translation': cam.get(
                'ego2global_translation', info.get('ego2global_translation')),
            'ego2global_rotation': cam.get(
                'ego2global_rotation', info.get('ego2global_rotation')),
            'cam_intrinsic': cam.get('cam_intrinsic'),
            'timestamp': cam.get('timestamp', info.get('timestamp')),
        }
    return {
        'timestamp': info.get('timestamp'),
        'token': info.get('token'),
        'ego2global_translation': info.get('ego2global_translation'),
        'ego2global_rotation': info.get('ego2global_rotation'),
        'lidar2ego_translation': info.get('lidar2ego_translation'),
        'lidar2ego_rotation': info.get('lidar2ego_rotation'),
        'cams': cams,
        'ego_pose_valid': info.get('ego_pose_valid', True),
    }


def subsample_infos_hz(data, stride, max_adj=8):
    """Keep every ``stride``-th frame and rebuild nearest-first prev/next.

    30 fps -> 10 Hz uses stride=3 so test_adj_ids=[0,1,2] become
    t-0.1s / t-0.2s / t-0.3s, matching 10 Hz training.
    """
    if stride is None or stride <= 1:
        return data
    infos = list(data['infos'])[::int(stride)]
    n = len(infos)
    for i, info in enumerate(infos):
        prev_ids = range(max(0, i - max_adj), i)
        next_ids = range(i + 1, min(n, i + 1 + max_adj))
        info['prev'] = [_adj_entry_from_info(infos[j]) for j in reversed(list(prev_ids))]
        info['next'] = [_adj_entry_from_info(infos[j]) for j in next_ids]
    data['infos'] = infos
    print(f'Subsampled infos stride={stride}: {n} frames, rebuilt prev/next')
    return data


def main():
    parser = argparse.ArgumentParser(description='Visualize FastBEV inference on dianchuang data')
    parser.add_argument('config', help='Inference config file path')
    parser.add_argument('checkpoint', help='Checkpoint file path')
    parser.add_argument('--output-dir', type=str, default='./vis_output',
                        help='Output directory for visualized frames')
    parser.add_argument('--start-frame', type=int, default=0,
                        help='First frame index to visualize')
    parser.add_argument('--max-frames', type=int, default=-1,
                        help='Maximum frames to visualize (-1 = all)')
    parser.add_argument('--score-thr', type=float, default=0.3,
                        help='Score threshold for drawing boxes')
    parser.add_argument('--bev-range', type=float, default=50.0,
                        help='BEV plot range (meters)')
    parser.add_argument('--image-height', type=int, default=400,
                        help='Fixed height (px) of each panel in the output '
                             'canvas (camera views keep aspect ratio, BEV is '
                             'square)')
    parser.add_argument('--no-bev', action='store_true',
                        help='Skip BEV view, only draw camera views')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device id')

    parser.add_argument('--work-dir', type=str, default=None,
                        help='Directory for the remapped (re-serialized) '
                             'annotation pkl when --image-root is given '
                             '(default: a temp directory)')

    # ── Existing pkl mode (direct inference, no raw conversion) ──
    parser.add_argument('--ann-file', type=str, default=None,
                        help='Path to an existing FastBEV-format annotation '
                             'pkl to infer directly. Overrides the ann_file '
                             'from the config. The pkl must embed camera '
                             'calibration and reference the images.')
    parser.add_argument('--image-root', type=str, default=None,
                        help='Base directory holding the images referenced by '
                             '--ann-file. Any data_path that does not exist '
                             'is re-mapped to <image-root>/<basename>. Needed '
                             'when the pkl stores paths from another host '
                             '(e.g. Windows "H:\\\\...\\images\\").')

    # ── Detection post-processing (NMS / threshold) overrides ──
    # These override cfg.model.test_cfg before building the model. If not
    # given, the values in the config file are used.
    parser.add_argument('--use-scale-nms', type=str, default=None,
                        choices=['True', 'False'],
                        help='Override use_scale_nms: True=per-class scale '
                             'NMS (uses nms_type_list/nms_thr_list/...), '
                             'False=plain rotate NMS (uses nms_thr)')
    parser.add_argument('--nms-thr', type=float, default=None,
                        help='Override nms_thr: plain rotate NMS IoU '
                             'threshold (only used when use_scale_nms=False)')
    parser.add_argument('--head-score-thr', type=float, default=None,
                        help='Override score_thr: head-level detection '
                             'threshold applied before NMS')
    parser.add_argument('--nms-type-list', type=str, default=None,
                        help='Override nms_type_list, comma-separated per '
                             'class, e.g. "rotate,rotate,circle,circle"')
    parser.add_argument('--nms-thr-list', type=str, default=None,
                        help='Override nms_thr_list, comma-separated floats '
                             'per class (lower = stronger suppression), '
                             'e.g. "0.05,0.1,0.1,0.1"')
    parser.add_argument('--nms-radius-thr-list', type=str, default=None,
                        help='Override nms_radius_thr_list, comma-separated '
                             'floats per class (circle NMS radius in m), '
                             'e.g. "4,12,1.0,1.0"')
    parser.add_argument('--nms-rescale-factor', type=str, default=None,
                        help='Override nms_rescale_factor, comma-separated '
                             'floats per class (larger = boxes enlarged '
                             'before NMS = stronger suppression), '
                             'e.g. "1.2,0.7,2.5,2.0"')
    parser.add_argument('--exclude-classes', type=str, default=None,
                        help='Comma-separated class names or indices to NOT '
                             'visualize, e.g. "general_object" or "3". '
                             'Available: ' + ', '.join(CLASS_NAMES))
    parser.add_argument('--fov-front', type=float, default=None,
                        help='Full horizontal FOV (deg) of FRONT (2MP, 120). '
                             'If both --fov-front and --fov-front-30 are '
                             'given, detections whose center is outside the '
                             'union of the two camera FOV cones are dropped '
                             '(they are physically invisible -> false det.)')
    parser.add_argument('--fov-front-30', type=float, default=None,
                        help='Full horizontal FOV (deg) of FRONT_30 '
                             '(8MP, 30). See --fov-front.')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.work_dir is not None:
        os.makedirs(args.work_dir, exist_ok=True)

    # ── Build config, dataset, model ──
    cfg = Config.fromfile(args.config)

    # ── Apply NMS / detection-threshold overrides (if given) ──
    if args.use_scale_nms is not None:
        cfg.model.test_cfg.use_scale_nms = (args.use_scale_nms == 'True')
    if args.nms_thr is not None:
        cfg.model.test_cfg.nms_thr = args.nms_thr
    if args.head_score_thr is not None:
        cfg.model.test_cfg.score_thr = args.head_score_thr
    if args.nms_type_list is not None:
        cfg.model.test_cfg.nms_type_list = args.nms_type_list.split(',')
    if args.nms_thr_list is not None:
        cfg.model.test_cfg.nms_thr_list = [
            float(x) for x in args.nms_thr_list.split(',')]
    if args.nms_radius_thr_list is not None:
        cfg.model.test_cfg.nms_radius_thr_list = [
            float(x) for x in args.nms_radius_thr_list.split(',')]
    if args.nms_rescale_factor is not None:
        cfg.model.test_cfg.nms_rescale_factor = [
            float(x) for x in args.nms_rescale_factor.split(',')]

    # ── Existing pkl mode: point the test dataset at a given pkl directly ──
    # start-frame / max-frames select frames from the pkl (no reset needed).
    if args.ann_file is not None:
        ann_file = args.ann_file
        if args.image_root is not None:
            if args.work_dir is None:
                import tempfile
                args.work_dir = tempfile.mkdtemp(prefix='fastbev_pkl_')
            ann_file = remap_pkl_paths(
                args.ann_file,
                os.path.join(args.work_dir, 'dianchuang_infos_remap.pkl'),
                args.image_root)
            cfg.data.test.data_root = args.work_dir
        else:
            # No remap: images must already be reachable at the stored paths.
            print(f'Using annotation pkl directly: {ann_file}')
        cfg.data.test.ann_file = ann_file

    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])

    cfg.model.train_cfg = None
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True

    print('Building dataset ...')
    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=False,
        shuffle=False)

    print('Building model ...')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[args.gpu])
    model.eval()

    # ── Iterate frames ──
    end_idx = len(data_loader) if args.max_frames < 0 else min(args.max_frames + args.start_frame, len(data_loader))
    print(f'Visualizing frames {args.start_frame} to {end_idx - 1} ({end_idx - args.start_frame} frames) ...')

    for i, data in enumerate(tqdm(data_loader, total=end_idx - args.start_frame)):
        if i < args.start_frame:
            continue
        if i >= end_idx:
            break

        # Get pkl info for this sample
        info = dataset.data_infos[i]
        cam_names = list(info['cams'].keys())  # ['FRONT', 'FRONT_30']

        # Run inference
        with torch.no_grad():
            result = model(return_loss=False, rescale=True, **data)

        # result is a list over the batch; each element is the output of
        # simple_test: (bbox_results, prev_bev, instance_map), where
        # bbox_results is a list of per-sample dicts.
        simple_out = result[0]
        if isinstance(simple_out, tuple):
            bbox_results = simple_out[0]
        else:
            bbox_results = simple_out
        det = bbox_results[0]

        boxes = det['boxes_3d']
        scores = det['scores_3d']
        labels = det['labels_3d']

        # Filter by score
        if hasattr(scores, 'cpu'):
            mask = scores.cpu().numpy() > args.score_thr
        else:
            mask = scores.numpy() > args.score_thr

        if isinstance(boxes, torch.Tensor):
            boxes_filt = boxes[mask] if mask.sum() > 0 else boxes[:0]
            scores_filt = scores[mask] if mask.sum() > 0 else scores[:0]
            labels_filt = labels[mask] if mask.sum() > 0 else labels[:0]
        else:
            boxes_filt = boxes[mask]
            scores_filt = scores[mask]
            labels_filt = labels[mask]

        # ── Exclude classes (e.g. general_object / pillars) ──
        if args.exclude_classes:
            exclude_idx = set()
            for tok in args.exclude_classes.split(','):
                tok = tok.strip()
                if tok in CLASS_NAMES:
                    exclude_idx.add(CLASS_NAMES.index(tok))
                elif tok.isdigit():
                    exclude_idx.add(int(tok))
            if exclude_idx:
                if hasattr(labels_filt, 'cpu'):
                    lab = labels_filt.cpu().numpy()
                else:
                    lab = labels_filt
                keep = np.array([l not in exclude_idx for l in lab])
                if keep.sum() > 0:
                    boxes_filt = boxes_filt[keep]
                    scores_filt = scores_filt[keep]
                    labels_filt = labels_filt[keep]
                else:
                    boxes_filt = boxes_filt[:0]
                    scores_filt = scores_filt[:0]
                    labels_filt = labels_filt[:0]

        # ── FOV filter: drop detections outside the camera FOV union ──
        # Boxes whose center is outside the union of the two cameras'
        # horizontal FOV cones cannot be seen by either camera, so they are
        # hallucinated and removed. Both cameras point forward (yaw ~ 0).
        if args.fov_front is not None and args.fov_front_30 is not None:
            half_fov = max(args.fov_front, args.fov_front_30) / 2.0  # deg
            if hasattr(boxes_filt, 'tensor'):
                xy = boxes_filt.tensor[:, :2].cpu().numpy()
            else:
                xy = boxes_filt[:, :2]
                if hasattr(xy, 'cpu'):
                    xy = xy.cpu().numpy()
                else:
                    xy = np.asarray(xy)
            if xy.shape[0] > 0:
                ang = np.abs(np.arctan2(xy[:, 1], xy[:, 0])) * 180.0 / np.pi
                fov_keep = ang <= half_fov
                if fov_keep.sum() > 0:
                    boxes_filt = boxes_filt[fov_keep]
                    scores_filt = scores_filt[fov_keep]
                    labels_filt = labels_filt[fov_keep]
                else:
                    boxes_filt = boxes_filt[:0]
                    scores_filt = scores_filt[:0]
                    labels_filt = labels_filt[:0]

        # ── Load and annotate each camera image ──
        annotated_imgs = {}
        for ci, cam_name in enumerate(cam_names):
            img_path = info['cams'][cam_name]['data_path']
            if is_dianchuang_bin(img_path):
                img = try_read_dianchuang_bin_bgr(img_path)
            else:
                img = cv2.imread(img_path)
            if img is None:
                print(f'Warning: cannot read {img_path}')
                annotated_imgs[cam_name] = np.zeros((256, 704, 3), dtype=np.uint8)
                continue

            intrinsic = info['cams'][cam_name]['cam_intrinsic'].copy()
            lidar2cam = get_camera_lidar2camera(info, cam_name)

            if len(boxes_filt) > 0:
                draw_boxes_on_image(img, boxes_filt, labels_filt, scores_filt,
                                    lidar2cam, intrinsic)

            cv2.putText(img, f'{cam_name}', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            annotated_imgs[cam_name] = img

        # ── Assemble output image (fixed size, minimal whitespace) ──
        if args.no_bev:
            # Stack images vertically at native resolution
            combined = np.vstack(list(annotated_imgs.values()))
            out_path = os.path.join(args.output_dir, f'{i:06d}.jpg')
            cv2.imwrite(out_path, combined)
        else:
            panels = []
            for cam_name in cam_names:
                img = annotated_imgs[cam_name]
                h, w = img.shape[:2]
                new_w = int(round(w * args.image_height / h))
                panels.append(cv2.resize(img, (new_w, args.image_height),
                                         interpolation=cv2.INTER_AREA))

            bev_rgb = render_bev_to_array(
                boxes_filt, labels_filt, scores_filt,
                bev_range=args.bev_range, out_size=args.image_height)
            panels.append(cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2BGR))

            combined = cv2.hconcat(panels)
            out_path = os.path.join(args.output_dir, f'{i:06d}.jpg')
            cv2.imwrite(out_path, combined)

    print(f'Done. Visualizations saved to {args.output_dir}/')


if __name__ == '__main__':
    main()
