# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import warnings

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)

import mmdet
from mmdet3d.apis import single_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import multi_gpu_test, set_random_seed
from mmdet.datasets import replace_ImageToTensor
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import cv2

if mmdet.__version__ > '2.23.0':
    # If mmdet version > 2.23.0, setup_multi_processes would be imported and
    # used from mmdet instead of mmdet3d.
    from mmdet.utils import setup_multi_processes
else:
    from mmdet3d.utils import setup_multi_processes

try:
    # If mmdet version > 2.23.0, compat_cfg would be imported and
    # used from mmdet instead of mmdet3d.
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('output_path', help='checkpoint file')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args

# def lidar2img(points_lidar, a, b, camrera_info):
#     points_lidar_homogeneous = \
#         np.concatenate([points_lidar,
#                         np.ones((points_lidar.shape[0], 1),
#                                 dtype=points_lidar.dtype)], axis=1)
#     camera2lidar = np.eye(4, dtype=np.float32)
#     camera2lidar[:3, :3] = camrera_info['sensor2lidar_rotation']
#     camera2lidar[:3, 3] = camrera_info['sensor2lidar_translation']
#     lidar2camera = np.linalg.inv(camera2lidar)
#     points_camera_homogeneous = points_lidar_homogeneous @ lidar2camera.T
#     points_camera = points_camera_homogeneous[:, :3]
#     valid = np.ones((points_camera.shape[0]), dtype=bool)
#     valid = np.logical_and(points_camera[:, -1] > 0.5, valid)
#     points_camera = points_camera / points_camera[:, 2:3]
#     camera2img = camrera_info['cam_intrinsic'][0].numpy()
#     points_img = points_camera @ camera2img.T
#     points_img = points_img[:, :2]
#     return points_img, valid


def ego2img(points_ego, info):
    points_ego_homogeneous = \
        np.concatenate([points_ego,
                        np.ones((points_ego.shape[0], 1),
                                dtype=points_ego.dtype)], axis=1)
    camera2lidar = np.eye(4, dtype=np.float32)
    camera2lidar[:3, :3] = info['sensor2lidar_rotation'].numpy()[0]
    camera2lidar[:3, 3] = info['sensor2lidar_translation'].numpy()[0]
    lidar2camera = np.linalg.inv(camera2lidar)
    lidar2ego = np.eye(4, dtype=np.float32)
    lidar2ego[:3, :3] = Quaternion(info['lidar2ego_rotation']).rotation_matrix
    lidar2ego[:3, 3] = info['lidar2ego_translation']
    ego2lidar = np.linalg.inv(lidar2ego)
    ego2camera = lidar2camera @ ego2lidar
    points_camera_homogeneous = (ego2camera @ points_ego_homogeneous.T).T
    points_camera = points_camera_homogeneous[:, :3]
    valid = np.ones((points_camera.shape[0]), dtype=bool)
    valid = np.logical_and(points_camera[:, -1] > 0.5, valid)
    points_camera = points_camera / points_camera[:, 2:3]
    camera2img = info['cam_intrinsic'][0].numpy()
    points_img = points_camera @ camera2img.T
    points_img = points_img[:, :2]
    return points_img, valid


def lidar2img(points_lidar, lidar2camera, intrinsic, info):
    points_lidar_homogeneous = \
        np.concatenate([points_lidar,
                        np.ones((points_lidar.shape[0], 1),
                                dtype=points_lidar.dtype)], axis=1)
    points_camera_homogeneous = points_lidar_homogeneous @ lidar2camera.T
    points_camera = points_camera_homogeneous[:, :3]
    valid = np.ones((points_camera.shape[0]), dtype=bool)
    valid = np.logical_and(points_camera[:, -1] > 0.5, valid)
    points_camera = points_camera / points_camera[:, 2:3]
    points_img = points_camera @ intrinsic.T
    points_img = points_img[:, :2]
    return points_img, valid


def lidar2camera_coords(points_lidar, lidar2camera):
    """将 LiDAR 坐标转换为相机坐标系下的 3D 坐标（不做投影）"""
    points_lidar_homogeneous = np.concatenate(
        [points_lidar, np.ones((points_lidar.shape[0], 1), dtype=points_lidar.dtype)], axis=1)
    points_camera_homogeneous = points_lidar_homogeneous @ lidar2camera.T
    return points_camera_homogeneous[:, :3]


def project_camera_to_img(points_camera, intrinsic):
    """将相机坐标系下的 3D 点投影到图像平面"""
    # 只对有效点做透视除法
    points_img = points_camera.copy()
    valid = points_img[:, 2] > 0.5
    # 避免除零
    z_safe = np.where(points_img[:, 2:3] > 0.5, points_img[:, 2:3], 1.0)
    points_normalized = points_img[:, :3] / z_safe
    points_img_2d = points_normalized @ intrinsic.T
    return points_img_2d[:, :2], valid


def clip_line_at_camera_plane(p1_cam, p2_cam, z_threshold=0.5):
    """
    在相机平面 z=z_threshold 处裁剪线段

    Args:
        p1_cam, p2_cam: 相机坐标系下的两个 3D 端点
        z_threshold: 相机前方阈值

    Returns:
        p1_clip, p2_clip: 裁剪后的两个端点
        should_draw: 是否应该绘制这条线
    """
    z1, z2 = p1_cam[2], p2_cam[2]

    # 两点都在前方，不需要裁剪
    if z1 >= z_threshold and z2 >= z_threshold:
        return p1_cam.copy(), p2_cam.copy(), True

    # 两点都在后方，不绘制
    if z1 < z_threshold and z2 < z_threshold:
        return None, None, False

    # 一个在前一个在后，计算与 z=z_threshold 平面的交点
    t = (z_threshold - z1) / (z2 - z1)

    # 交点坐标
    p_clip = p1_cam + t * (p2_cam - p1_cam)

    if z1 < z_threshold:
        # p1 在后，用交点替换 p1
        return p_clip, p2_cam.copy(), True
    else:
        # p2 在后，用交点替换 p2
        return p1_cam.copy(), p_clip, True


def clip_line_to_img_bounds(p1, p2, width, height):
    """
    将 2D 线段裁剪到图像边界内 (Cohen-Sutherland 简化版)

    Args:
        p1, p2: 两个 2D 端点 (x, y)
        width, height: 图像尺寸

    Returns:
        p1_clip, p2_clip: 裁剪后的端点
        should_draw: 是否应该绘制
    """
    x1, y1 = p1
    x2, y2 = p2

    # 参数化裁剪
    t_min, t_max = 0.0, 1.0
    dx, dy = x2 - x1, y2 - y1

    # 检查四条边界: x=0, x=width, y=0, y=height
    for p, q in [(x1, -dx), (width - x1, dx), (y1, -dy), (height - y1, dy)]:
        if abs(q) < 1e-6:
            # 线段平行于边界
            if p < 0:
                return None, None, False  # 线段完全在边界外
        else:
            t = p / q
            if q < 0:
                t_min = max(t_min, t)
            else:
                t_max = min(t_max, t)
            if t_min > t_max:
                return None, None, False  # 线段完全在边界外

    new_p1 = (int(x1 + t_min * dx), int(y1 + t_min * dy))
    new_p2 = (int(x1 + t_max * dx), int(y1 + t_max * dy))
    return new_p1, new_p2, True


def check_point_in_img(points, height, width):
    valid = np.logical_and(points[:, 0] >= 0, points[:, 1] >= 0)
    valid = np.logical_and(
        valid, np.logical_and(points[:, 0] < width, points[:, 1] < height))
    return valid


def get_lidar2global(infos):
    lidar2ego = np.eye(4, dtype=np.float32)
    lidar2ego[:3, :3] = Quaternion(infos['lidar2ego_rotation']).rotation_matrix
    lidar2ego[:3, 3] = infos['lidar2ego_translation']
    ego2global = np.eye(4, dtype=np.float32)
    ego2global[:3, :3] = Quaternion(
        infos['ego2global_rotation']).rotation_matrix
    ego2global[:3, 3] = infos['ego2global_translation']
    return ego2global @ lidar2ego

def get_lidar_to_ego_pose(rec, nusc):
    lidar_sample_data = nusc.get('sample_data', rec['data']['LIDAR_TOP'])
    sd_cs = nusc.get("calibrated_sensor", lidar_sample_data["calibrated_sensor_token"]) # 传感器相对于自车坐标系的安装位置和朝向
    lidar_to_ego = transform_matrix(sd_cs["translation"], Quaternion(sd_cs["rotation"]), inverse=False)
    return lidar_to_ego


def write_text(img, text, pos):
    color = (255, 139, 0)
    img = cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    return img


TTC_RISK_THR = 4.0  # matches infer_config ttc_w1
DANGER_COLOR = (0, 0, 255)  # BGR red


def match_obstacle_index(box_xy, cam_output, max_dist=1.5):
    """Match a detection to cam_output by ego (x, y). cam_output is det_thresh-filtered."""
    if cam_output is None:
        return None
    xs = cam_output.get('Obstacle_Pos_X', None)
    if xs is None or len(xs) == 0:
        return None
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(cam_output['Obstacle_Pos_Y'], dtype=np.float64)
    dist = np.hypot(xs - float(box_xy[0]), ys - float(box_xy[1]))
    j = int(np.argmin(dist))
    if dist[j] <= max_dist:
        return j
    return None


def collect_obstacle_vis(boxes, cam_output, ttc_risk_thr=TTC_RISK_THR):
    """Align TTC risk / velocity / TTC with a box list.

    Returns:
        danger_flags (list[bool]), velocities (list[tuple|None]), ttcs (list[float|None])
        velocities entries are (vx, vy, speed) in the current ego frame
        (absolute / world speed after ego-motion compensation).
    """
    if boxes is None:
        return [], [], []
    if hasattr(boxes, 'tensor'):
        if len(boxes.tensor) == 0:
            return [], [], []
        xy = boxes.tensor.detach().cpu().numpy()[:, :2]
    else:
        arr = np.asarray(boxes)
        if len(arr) == 0:
            return [], [], []
        xy = arr[:, :2]
    n = len(xy)
    danger_flags = [False] * n
    velocities = [None] * n
    ttcs = [None] * n
    if cam_output is None or len(cam_output.get('Obstacle_Pos_X', [])) == 0:
        return danger_flags, velocities, ttcs
    aeb_list = cam_output.get('AEB_level', None)
    for i in range(n):
        j = match_obstacle_index(xy[i], cam_output)
        if j is None:
            continue
        if 'Obstacle_Abs_Vel_X' in cam_output:
            vx = float(cam_output['Obstacle_Abs_Vel_X'][j])
            vy = float(cam_output['Obstacle_Abs_Vel_Y'][j])
        else:
            vx = float(cam_output['Obstacle_Rel_Vel_X'][j])
            vy = float(cam_output['Obstacle_Rel_Vel_Y'][j])
        ttc = float(cam_output['Obstacle_TTC'][j])
        aeb = int(aeb_list[j]) if aeb_list is not None else 0
        velocities[i] = (vx, vy, float(np.hypot(vx, vy)))
        ttcs[i] = ttc
        danger_flags[i] = bool(aeb >= 1 or ttc < ttc_risk_thr)
    return danger_flags, velocities, ttcs


def draw_overlay_text(img, text, org, color=(0, 255, 255), font_scale=0.6, thickness=2):
    """Draw text with a dark background so it stays readable on the image."""
    x, y = int(org[0]), int(org[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    y = max(th + 4, min(y, img.shape[0] - baseline - 2))
    x = max(0, min(x, img.shape[1] - tw - 1))
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + baseline + 2),
                  (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, font_scale, color, thickness,
                cv2.LINE_AA)
    return img


# BGR. 0-3 match dianchuang: big_car / small_car / pedestrian / general_object
color_map = {
    0: (0, 165, 255),     # orange - big_car
    1: (0, 255, 255),     # yellow - small_car
    2: (255, 0, 255),     # magenta - pedestrian
    3: (0, 255, 0),       # green - general_object
    4: (0, 0, 255),       # red
    5: (255, 0, 0),       # blue
    6: (255, 165, 0),     # orange
    7: (128, 0, 128),     # purple
    8: (0, 128, 128),     # teal
    9: (128, 128, 128),   # gray
}

CLASS_NAMES = ['big_car', 'small_car', 'pedestrian', 'general_object']


def det_post_process(pts_bbox, img, lidar2camera, intrinsic, info, ego_cur_vel=0.0, cam_output=None, box_thickness=4):
    from mmdet3d.core import bbox3d2result
    from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes as LB
    import numpy as np
    draw_boxes_indexes_img_view = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5),
                                   (5, 6), (6, 7), (7, 4), (0, 4), (1, 5),
                                   (2, 6), (3, 7)]
    # color_map = {0: (255, 255, 0), 1: (0, 255, 255)}

    corners_ego = pts_bbox['boxes_3d'].corners.numpy()
    # label = pts_bbox['labels_3d']
    corners_ego = corners_ego.reshape(-1, 3)
    pred_flag = np.ones((corners_ego.shape[0] // 8, ), dtype=np.bool)

    imgs = []
    views = ['CAM_FRONT']
    img_height, img_width = img.shape[0], img.shape[1]

    for view in views:
        # 1. 获取相机坐标系下的 3D 角点
        corners_camera = lidar2camera_coords(corners_ego, lidar2camera)
        corners_camera = corners_camera.reshape(-1, 8, 3)

        danger_flags, velocities, ttcs = collect_obstacle_vis(
            pts_bbox['boxes_3d'], cam_output)
        vis_scale = max(img_height / 400.0, 0.6)
        font_scale = 0.55 * vis_scale
        text_thickness = max(1, int(round(2 * vis_scale)))
        danger_thickness = max(box_thickness + 1, int(round(box_thickness * 1.4)))

        for aid in range(corners_camera.shape[0]):
            is_dangerous = bool(danger_flags[aid]) if aid < len(danger_flags) else False
            label_id = int(pts_bbox['labels_3d'][aid].item())
            color = DANGER_COLOR if is_dangerous else color_map.get(label_id, (0, 0, 255))
            edge_thickness = danger_thickness if is_dangerous else box_thickness
            # 3. 绘制每条边，使用正确的裁剪逻辑
            for index in draw_boxes_indexes_img_view:

                p1_cam = corners_camera[aid, index[0]]
                p2_cam = corners_camera[aid, index[1]]

                # 在相机平面处裁剪
                p1_clip, p2_clip, should_draw = clip_line_at_camera_plane(p1_cam, p2_cam)

                if should_draw:
                    # 投影到图像
                    pts_cam = np.array([p1_clip, p2_clip])
                    pts_img, _ = project_camera_to_img(pts_cam, intrinsic)

                    p1_img = pts_img[0].astype(int)
                    p2_img = pts_img[1].astype(int)

                    # 裁剪到图像边界
                    p1_img, p2_img, should_draw = clip_line_to_img_bounds(
                        p1_img, p2_img, img_width, img_height)

                    if should_draw:
                        cv2.line(img, tuple(p1_img), tuple(p2_img),
                                 color=color, thickness=edge_thickness)

            # 速度 / TTC 标在投影框上方
            pts_img, valid = project_camera_to_img(corners_camera[aid], intrinsic)
            vis_pts = pts_img[valid]
            if vis_pts.shape[0] == 0:
                continue
            text_parts = []
            if aid < len(velocities) and velocities[aid] is not None:
                vx, vy, vel = velocities[aid]
                text_parts.append(f'{vel:.1f}m/s')
            if aid < len(ttcs) and ttcs[aid] is not None and ttcs[aid] < 90:
                text_parts.append(f'TTC={ttcs[aid]:.1f}s')
            if text_parts:
                pos_x = int(np.mean(vis_pts[:, 0]))
                pos_y = int(np.min(vis_pts[:, 1])) - int(8 * vis_scale)
                draw_overlay_text(
                    img, ' '.join(text_parts), (pos_x, pos_y),
                    color=DANGER_COLOR if is_dangerous else (0, 255, 255),
                    font_scale=font_scale, thickness=text_thickness)

        imgs.append(img)
    return imgs
 