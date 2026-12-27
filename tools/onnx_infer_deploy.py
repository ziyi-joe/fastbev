# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import json
import mmcv
import os
import sys
import torch
import warnings
import yaml
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)
from os import path as osp

mmdet3d_root = os.environ.get('MMDET3D')
if mmdet3d_root is not None and osp.exists(mmdet3d_root):
    sys.path.insert(0, mmdet3d_root)
    print(f"using mmdet3d: {mmdet3d_root}")

from mmdet3d.apis import single_gpu_test, multi_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import  set_random_seed
from mmdet.datasets import replace_ImageToTensor
from IPython import embed
from draw_det_utils import (CLASS_NAMES, collect_obstacle_vis, color_map,
                            det_post_process, draw_overlay_text)
from draw_pred_dist import MultiObjectKalman, _unpack_result, _write_boxes
import ipdb
from tqdm import tqdm
import cv2
import onnxruntime as ort
import math
from mmdet3d.core import bbox3d2result
from mmdet3d.core.bbox import LiDARInstance3DBoxes
import copy
import numpy as np
from collections import deque
from infer_differential import (cal_cam_output, frame_period, get_system_aeb_level,
                                parse_dump_timestamp, yaw_delta_to_rate)
from yaw_sincos2 import output_yaw_deltas
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

def fit_line_segment_pca(points):
    # 1. PCA 拟合直线方向
    pca = PCA(n_components=1)
    pca.fit(points)
    
    # 2. 得到中心点和方向向量
    center = pca.mean_
    direction = pca.components_[0]
    
    # 3. 将所有点投影到该方向上
    # 投影公式：p' = center + ( (p - center) · direction ) * direction
    projections = []
    for p in points:
        dist = np.dot(p - center, direction)
        projections.append(dist)
    
    # 4. 找到投影的最远两端
    min_dist, max_dist = min(projections), max(projections)
    endpoint1 = center + min_dist * direction
    endpoint2 = center + max_dist * direction
    
    return np.array([endpoint1, endpoint2])

def parse_args():
    parser = argparse.ArgumentParser(
        description='ONNX inference on raw dianchuang dumps (no pkl/dataloader)')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('save_path', help='fig save path')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where results will be saved')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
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
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function (deprecate), '
        'change to --eval-options instead.')
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)

    parser.add_argument(
        '--vis',
        action='store_true',
        help='whether vis')
    parser.add_argument(
        '--debug',
        action='store_true',
        help='whether debug')
    parser.add_argument('--debug_num', type=int, default=50)
    
    parser.add_argument('--extrinsic-noise', '-n', type=float, default=0)
    parser.add_argument('--infer-config', default='tools/infer_config_dianchuang.yaml',
                        help='path to inference hyperparameter config yaml')
    parser.add_argument('--onnx-2d', required=True,
                        help='path to the 2D ONNX model')
    parser.add_argument('--onnx-3d', required=True,
                        help='path to the 3D ONNX model')
    parser.add_argument('--data-dir', required=True,
                        help='raw dianchuang .bin directory '
                             '({stem}.image0.bin or {stem}_image0.bin, '
                             'plus image1 / cur_vel / yawrate)')
    parser.add_argument('--calib-json',
                        default=os.path.expanduser(
                            '~/ziyi/dianchuang_data/calib/1202config.npu.json'),
                        help='npu calib json with camera0/camera1 '
                             'intrinsic (704x256) and ego2cam')
    parser.add_argument('--start-frame', type=int, default=0,
                        help='first frame index (default 0)')
    parser.add_argument('--num-frames', type=int, default=-1,
                        help='number of frames (-1 = all)')
    parser.add_argument(
        '--no-kalman',
        action='store_true',
        help='keep raw detections; default smooths boxes before AEB and vis')
    parser.add_argument(
        '--kf-max-age',
        type=int,
        default=None,
        help='drop a track after this many missed frames '
             '(default: det_3d.track_len)')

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


def _compute_projection(img_meta, stride):
    projection = []
    intrinsic = torch.tensor(img_meta["lidar2img"]["intrinsic"][:3, :3])
    intrinsic[:2] /= stride
    extrinsics = map(torch.tensor, img_meta["lidar2img"]["extrinsic"])
    for extrinsic in extrinsics:
        projection.append(intrinsic @ extrinsic[:3])
    return torch.stack(projection)


def get_points(n_voxels, voxel_size, origin):
    points = torch.stack(
        torch.meshgrid(
            [
                torch.arange(n_voxels[0]),
                torch.arange(n_voxels[1]),
                torch.arange(n_voxels[2]),
            ],
            indexing='ij'
        )
    )
    new_origin = origin - n_voxels / 2.0 * voxel_size
    points = points * voxel_size.view(3, 1, 1, 1) + new_origin.view(3, 1, 1, 1)
    return points


def backproject_inplace(features, points, projection):
    '''
    function: 2d feature + predefined point cloud -> 3d volume
    input:
        features: [6, 64, 225, 400]
        points: [3, 200, 200, 12]
        projection: [6, 3, 4]
    output:
        volume: [64, 200, 200, 12]
    '''
    # input: features
    # no change: points
    # change: projection
    # projection = torch.tensor(np.load("/workspace/fastbev/debug_gather/projection.npy")).to(features.device)  # test fix index
    n_images, n_channels, height, width = features.shape  # 6, 64, 64, 176
    n_x_voxels, n_y_voxels, n_z_voxels = points.shape[-3:]  # 3, 200, 200, 4
    # [3, 200, 200, 4] -> [1, 3, 160000] -> [6, 3, 160000]
    points = points.view(1, 3, -1).expand(n_images, 3, -1)
    # [6, 3, 160000] -> [6, 4, 160000]
    points = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
    # ego_to_cam
    # [6, 3, 4] * [6, 4, 160000] -> [6, 3, 160000]
    points_2d_3 = torch.bmm(projection, points)  # lidar2img
    x = (points_2d_3[:, 0] / points_2d_3[:, 2]).round().long()  # [6, 160000]
    y = (points_2d_3[:, 1] / points_2d_3[:, 2]).round().long()  # [6, 160000]
    z = points_2d_3[:, 2]  # [6, 160000]
    valid = (x >= 0) & (y >= 0) & (x < width) & (y < height) & (z > 0)  # [6, 160000]

    # method2：特征填充，只填充有效特征，重复特征直接覆盖
    volume = torch.zeros(
        (n_channels, points.shape[-1]), device=features.device
    ).type_as(features)  # 64, 160000
    for i in range(n_images):
        volume[:, valid[i]] = features[i, :, y[i, valid[i]], x[i, valid[i]]]

    volume = volume.view(n_channels, n_x_voxels, n_y_voxels, n_z_voxels)
    return volume


def ego_step_transform(v, w, delta_t):
    """Map a point in the next ego frame into the current ego frame.

    Straight line when yaw rate is ~0, otherwise a constant-speed arc.
    """
    v = float(np.asarray(v).reshape(-1)[0])
    w = float(np.asarray(w).reshape(-1)[0])
    theta = w * delta_t
    if abs(w) < 1e-5:
        dx = v * delta_t
        dy = 0.0
    else:
        dx = (v / w) * np.sin(theta)
        dy = (v / w) * (1.0 - np.cos(theta))
    transform = np.eye(4, dtype=np.float64)
    transform[0, 0] = np.cos(theta)
    transform[0, 1] = -np.sin(theta)
    transform[1, 0] = np.sin(theta)
    transform[1, 1] = np.cos(theta)
    transform[0, 3] = dx
    transform[1, 3] = dy
    return transform


class EgoGlobalPose(object):
    """Dead-reckon ego2global from cur_vel and yawrate."""

    def __init__(self):
        self.ego2global = np.eye(4, dtype=np.float64)

    def advance(self, vel, yawrate, dt):
        # step maps next-ego points into the current ego frame.
        self.ego2global = self.ego2global @ ego_step_transform(vel, yawrate, dt)


def get_ego_transforms(ego_vels, ego_yawrates, dt=0.5, dts=None):
    """
    计算历史帧到当前帧的变换矩阵
    :param ego_vels: 速度列表 [..., v_{t-2}, v_{t-1}, v_t]
    :param ego_yawrates: 角速度列表 [..., w_{t-2}, w_{t-1}, w_t]，单位 rad/s
    :param dt: 帧间时间间隔 (秒)。dts 给出时按每一帧自己的间隔。
    :param dts: 与 ego_vels 等长，第 i 项是进入该帧的时间间隔
    :return: 4个 4x4 矩阵的列表 [T_{t-3->t}, T_{t-2->t}, T_{t-1->t}]
    """

    def get_local_transform(v, w, delta_t):
        return ego_step_transform(v, w, delta_t)

    def step_dt(index):
        if dts is None:
            return dt
        return float(dts[index])

    # 存储相邻帧之间的变换: T_{t-3->t-2}, T_{t-2->t-1}, T_{t-1->t}
    adj_transforms = []
    # -1是当前帧
    for i in range(-2, -5, -1):
        v = ego_vels[i]
        w = ego_yawrates[i]
        adj_transforms.append(get_local_transform(v, w, step_dt(i)))

    # 通过矩阵乘法累积到当前帧 (Target: Current Frame t)
    # T_{t-1 -> t}
    T_1_to_curr = adj_transforms[0]
    
    # T_{t-2 -> t} = T_{t-1 -> t} * T_{t-2 -> t-1}
    T_2_to_curr = T_1_to_curr @ adj_transforms[1]
    
    # T_{t-3 -> t} = T_{t-2 -> t} * T_{t-3 -> t-2}
    T_3_to_curr = T_2_to_curr @ adj_transforms[2]
    # T_4_to_curr = T_3_to_curr @ adj_transforms[-4]

    return [np.eye(4), T_1_to_curr, T_2_to_curr, T_3_to_curr]


def project_2d_to_3d(mlvl_feat, img_metas, stride, voxel_size=None, n_voxels=None):
    if n_voxels is None:
        n_voxels = [200, 128, 4]
    if voxel_size is None:
        voxel_size = [0.5, 0.4, 1.5]
    mlvl_volumes = []
    
    # [bs*seq*nv, c, h, w] -> [bs, seq*nv, c, h, w]
    mlvl_feat = mlvl_feat.reshape([1, -1] + list(mlvl_feat.shape[1:]))  # 1,24,64,64,176
    # [bs, seq*nv, c, h, w] -> list([bs, nv, c, h, w])
    mlvl_feat_split = torch.split(mlvl_feat, 2, dim=1)  # bs, 2, 64, 64, 176 * 4(seq)

    volume_list = []
    for seq_id in range(len(mlvl_feat_split)):
        volumes = []
        img_meta = copy.deepcopy(img_metas)
        
        feat_i = mlvl_feat_split[seq_id][0]  # [nv, c, h, w]
        img_meta["lidar2img"]["extrinsic"] = img_meta["lidar2img"]["extrinsic"][seq_id*2:(seq_id+1)*2]
        if isinstance(img_meta["img_shape"], list):
            img_meta["img_shape"] = img_meta["img_shape"][seq_id*2:(seq_id+1)*2]
            img_meta["img_shape"] = img_meta["img_shape"][0]
        height = math.ceil(img_meta["img_shape"][0] / stride)
        width = math.ceil(img_meta["img_shape"][1] / stride)

        # 通过内外参，计算3D空间中某个点在图像上的哪个像素
        projection = _compute_projection(
            img_meta, stride).to(feat_i.device)
        # 生成3D采样点
        points = get_points(  # [3, vx, vy, vz]  -> 3, 200, 200, 4 (数值 * 坐标)
            n_voxels=torch.tensor(n_voxels),
            voxel_size=torch.tensor(voxel_size),
            origin=torch.tensor(img_meta["lidar2img"]["origin"]),
        ).to(feat_i.device)

        volume = backproject_inplace(
            feat_i[:, :, :height, :width], points, projection)  # [c, vx, vy, vz]
        
        volume = volume.permute(3, 0, 1, 2).reshape(1, 256, 200, 128)
        volume_list.append(volume)
    return volume_list


def is_ego_crossing_lane(lane_vectors, ego_half_width=1.0, x_range=(0.0, 5.0)):
    """
    判断自车是否压线。

    在自车坐标系中，自车位于原点，x 为前向，y 为横向。
    对每条 solid_lane / dashed_lane，将其折线段逐段插值，
    若任意插值点满足：
      - x 在 [0, x_range[1]] 内（自车正前方附近）
      - |y| < ego_half_width（横向进入自车宽度范围）
    则判定为压线。

    Args:
        lane_vectors: lane_postprocess 返回的向量列表，每项含
                      'category' 和 'points' (Nx2, ego坐标系 (x,y))
        ego_half_width: 自车半宽（米），默认 1.0 m
        x_range: 纵向检测范围 (x_min, x_max)，默认检测自车正前方 0~5 m

    Returns:
        bool: True 表示压线，False 表示未压线
    """
    x_min, x_max = x_range
    for vector in lane_vectors:
        if vector['category'] not in ('solid_lane', 'dashed_lane'):
            continue
        points = vector['points']
        if len(points) < 2:
            continue
        # 逐段线性插值，步长约 0.1 m
        for k in range(len(points) - 1):
            p0, p1 = points[k], points[k + 1]
            seg_len = np.linalg.norm(p1 - p0)
            if seg_len < 1e-6:
                continue
            n_steps = max(int(seg_len / 0.1), 1)
            ts = np.linspace(0.0, 1.0, n_steps + 1)
            interp = p0 + ts[:, None] * (p1 - p0)  # (n_steps+1, 2)
            xs, ys = interp[:, 0], interp[:, 1]
            mask = (xs >= x_min) & (xs <= x_max) & (np.abs(ys) < ego_half_width)
            if np.any(mask):
                return True
    return False


def lane_postprocess(bev_map, instance_map, voxel_size=(0.5, 0.4), pc_range=(0, -25.6),
                     cls_thr=None, min_pixel=3, dbscan_eps=0.45, dbscan_min_samples=5):
    """
    车道线后处理：从 bev_map 和 instance_map 提取向量化车道线

    Args:
        bev_map: [1, 4, 200, 128] 语义分割图
            C维度: 0=空白, 1=divider(车道线), 2=crossing(人行横道), 3=curb(路沿)
        instance_map: [1, 16, 200, 128] 实例嵌入图
            同一instance的像素在channel维度距离较近
        voxel_size: (dx, dy) 每个voxel的物理尺寸(米)
        pc_range: (x_min, y_min) 点云范围起点

    Returns:
        list of dict: 每个dict包含:
            - 'category': 类别名称 ('divider', 'crossing', 'curb')
            - 'class_id': 类别ID (1, 2, 3)
            - 'points': Nx2 array, 自车坐标系下的(x, y)坐标
    """
    if isinstance(bev_map, torch.Tensor):
        bev_map = bev_map[0].cpu().numpy()  # [4, 200, 128]
    if isinstance(instance_map, torch.Tensor):
        instance_map = instance_map[0].cpu().numpy()  # [16, 200, 128]

    # 获取语义分割结果 (argmax)
    semantic_map = np.argmax(bev_map, axis=0)  # [200, 128]

    # 类别映射
    category_map = {0: 'dashed_lane', 1: 'crossing', 2:'solid_lane'}

    if cls_thr is None:
        cls_thr = [0.5, 0.45, 0.5]

    # 存储所有车道线向量
    lane_vectors = []

    # 对每个类别分别处理
    for class_id, category_name in category_map.items():
        # 获取当前类别的mask
        # class_mask = (semantic_map == class_id)  # [200, 128]
        class_mask = (bev_map[class_id] > cls_thr[class_id])

        if not np.any(class_mask):
            continue

        # 获取该类别像素的instance embedding
        ys, xs = np.where(class_mask)
        if len(xs) < min_pixel:  # 像素太少，跳过
            continue

        # 提取这些像素的embedding [N, 16]
        embeddings = instance_map[:, ys, xs].T  # [N, 16]

        # 使用DBSCAN聚类实例
        # 同一instance的像素embedding距离较近
        clustering = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples, metric='euclidean')
        labels = clustering.fit_predict(embeddings)

        # 对每个实例进行处理
        unique_labels = set(labels) - {-1}  # 排除噪声点

        for inst_label in unique_labels:
            # 获取该实例的像素坐标
            inst_mask = (labels == inst_label)
            inst_ys = ys[inst_mask]
            inst_xs = xs[inst_mask]

            if len(inst_xs) < min_pixel:  # 像素太少
                continue

            # 将像素坐标转换为自车坐标系
            # BEV图: 行对应x轴(前向), 列对应y轴(横向)
            # 行索引0对应x_min(近处), 行索引199对应x_max(远处)
            # 列索引0对应y_min(左侧), 列索引127对应y_max(右侧)

            # 方法1: 使用拟合+排序来得到有序点集
            points = pixel_to_ego_coords(inst_xs, inst_ys, voxel_size, pc_range)
            if len(points) < 5:
                continue
            if class_id == 0 or class_id == 2:
                ordered_points = fit_line_segment_pca(points)
            else:
                # 对点进行排序，使其成为有序向量
                ordered_points = order_points_to_vector(points)

            lane_vectors.append({
                'category': category_name,
                'class_id': class_id,
                'points': ordered_points
            })

    return lane_vectors


def pixel_to_ego_coords(xs, ys, voxel_size=(0.5, 0.4), pc_range=(0, -25.6)):
    """
    将像素坐标转换为自车坐标系

    Args:
        xs: 像素的列坐标 (y方向)
        ys: 像素的行坐标 (x方向)
        voxel_size: (dx, dy) 物理尺寸
        pc_range: (x_min, y_min) 点云范围

    Returns:
        points: Nx2 array, (x, y) 坐标
    """
    dx, dy = voxel_size
    x_min, y_min = pc_range

    # BEV图的行对应x轴(前向)，列对应y轴(横向)
    # x = x_min + row * dx
    # y = y_min + col * dy
    x_coords = x_min + ys * dx
    y_coords = y_min + xs * dy

    points = np.stack([x_coords, y_coords], axis=1)
    return points


def order_points_to_vector(points):
    """
    将无序点集排序为有序向量

    Args:
        points: Nx2 array, 无序的(x, y)坐标

    Returns:
        ordered_points: Mx2 array, 有序的(x, y)坐标
    """
    if len(points) < 3:
        return points

    # 使用基于距离的方法排序
    # 方法: 找到距离最远的两个点作为端点，然后沿着主轴方向排序

    # 1. 计算主方向 (PCA)
    centered = points - points.mean(axis=0)
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    main_dir = eigenvectors[:, np.argmax(eigenvalues)]

    # 2. 沿主方向投影并排序
    projections = centered @ main_dir
    sorted_indices = np.argsort(projections)
    ordered_points = points[sorted_indices]

    # 3. (可选) 对点进行稀疏化，减少点数
    # 使用 Douglas-Peucker 算法或简单采样
    ordered_points = simplify_points(ordered_points, min_distance=0.3)

    return ordered_points


def simplify_points(points, min_distance=0.3):
    """
    简化点集，保持最小距离

    Args:
        points: Nx2 array
        min_distance: 点之间的最小距离(米)

    Returns:
        simplified_points: Mx2 array
    """
    if len(points) <= 2:
        return points

    simplified = [points[0]]
    for i in range(1, len(points)):
        dist = np.linalg.norm(points[i] - simplified[-1])
        if dist >= min_distance:
            simplified.append(points[i])

    # 确保最后一个点被包含
    if np.linalg.norm(points[-1] - simplified[-1]) > 0.1:
        simplified.append(points[-1])

    return np.array(simplified)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def onnx_output_channels(session, name):
    for item in session.get_outputs():
        if item.name == name:
            shape = item.shape
            if len(shape) >= 2 and isinstance(shape[1], int):
                return shape[1]
            return None
    return None


def check_bbox_head_matches_onnx(model, onnx_3d):
    """DC500 yaw80 ONNX keeps 80-channel bbox_pred; old heads expect 72."""
    bbox_ch = onnx_output_channels(onnx_3d, 'bbox_pred')
    head_name = type(model.bbox_head).__name__
    print(f'3D bbox_pred channels={bbox_ch}, bbox_head={head_name}')
    if bbox_ch == 80 and head_name != 'DC500Yaw80Head':
        raise RuntimeError(
            'This 3D ONNX uses yaw80 bbox_pred [N,80,H,W] with '
            'sin(2dr)/cos(2dr). Use the DC500 inference.py so '
            'DC500Yaw80Head can restore yaw before NMS.')
    if bbox_ch == 72 and head_name == 'DC500Yaw80Head':
        raise RuntimeError(
            'DC500Yaw80Head expects yaw80 bbox_pred [N,80,H,W], '
            f'but the 3D ONNX bbox_pred channels={bbox_ch}.')


def render_bev_panel(bev_map, boxes_3d, labels_3d, voxel_size, pc_range,
                     scale=4, cam_output=None):
    """Top-down BEV. +x is up, +y (left) is image left.

    Obstacle speed is the tracked absolute speed in the ego frame, same
    numbers as the front-view overlay.
    """
    bev_map = np.asarray(bev_map)
    if bev_map.ndim == 4:
        bev_map = bev_map[0]
    _, nx, ny = bev_map.shape
    dx, dy = float(voxel_size[0]), float(voxel_size[1])
    x_min, y_min = float(pc_range[0]), float(pc_range[1])
    canvas = np.zeros((nx, ny, 3), dtype=np.uint8)
    if bev_map.shape[0] > 0:
        canvas[bev_map[0] > 0.45] = (0, 0, 255)    # dashed
    if bev_map.shape[0] > 2:
        canvas[bev_map[2] > 0.40] = (0, 255, 0)    # solid
    if bev_map.shape[0] > 1:
        canvas[bev_map[1] > 0.50] = (255, 0, 0)    # crossing
    canvas = cv2.resize(
        canvas, (ny * scale, nx * scale), interpolation=cv2.INTER_NEAREST)

    def ego_to_px(x, y):
        col = (float(y) - y_min) / dy
        row = (float(x) - x_min) / dx
        px = (ny - 1 - col) * scale + scale * 0.5
        py = (nx - 1 - row) * scale + scale * 0.5
        return int(round(px)), int(round(py))

    box_thickness = max(2, scale // 2)
    ego_l, ego_w = 3.0, 1.8
    ego_pts = np.array([
        [ego_l / 2, ego_w / 2],
        [ego_l / 2, -ego_w / 2],
        [-ego_l / 2, -ego_w / 2],
        [-ego_l / 2, ego_w / 2],
    ], dtype=np.float64)
    ego_poly = np.array([ego_to_px(p[0], p[1]) for p in ego_pts], dtype=np.int32)
    cv2.polylines(canvas, [ego_poly], True, (255, 255, 255), box_thickness,
                  cv2.LINE_AA)

    n_box = 0 if boxes_3d is None else len(boxes_3d)
    _, velocities, _ = collect_obstacle_vis(boxes_3d, cam_output)
    if n_box > 0:
        corners = boxes_3d.corners
        if hasattr(corners, 'detach'):
            corners = corners.detach().cpu().numpy()
        labels = labels_3d.detach().cpu().numpy() if hasattr(
            labels_3d, 'detach') else np.asarray(labels_3d)
        centers = boxes_3d.tensor.detach().cpu().numpy()[:, :2]
        for mot_id in range(n_box):
            bev_c = corners[mot_id, ::2, :2]
            pts = np.array(
                [ego_to_px(bev_c[k, 0], bev_c[k, 1]) for k in (0, 1, 3, 2)],
                dtype=np.int32)
            label_id = int(labels[mot_id])
            color = color_map.get(label_id, (0, 255, 255))
            cv2.polylines(
                canvas, [pts], True, color, box_thickness, cv2.LINE_AA)
            if mot_id >= len(velocities) or velocities[mot_id] is None:
                continue
            vx, vy, speed = velocities[mot_id]
            cx, cy = float(centers[mot_id, 0]), float(centers[mot_id, 1])
            if speed > 0.5:
                arrow_m = min(8.0, max(2.5, speed * 0.4))
                p0 = ego_to_px(cx, cy)
                p1 = ego_to_px(cx + vx / speed * arrow_m,
                               cy + vy / speed * arrow_m)
                cv2.arrowedLine(
                    canvas, p0, p1, color, box_thickness, cv2.LINE_AA,
                    tipLength=0.25)
            draw_overlay_text(
                canvas, f'{speed:.1f}m/s',
                (int(pts[:, 0].mean()), int(pts[:, 1].min()) - 4),
                color=(0, 255, 255), font_scale=0.12 * scale, thickness=1)

    legend_scale = 0.32 * max(scale / 2.0, 1.0)
    y = int(16 * max(scale / 2.0, 1.0))
    step = int(16 * max(scale / 2.0, 1.0))
    sw = int(10 * max(scale / 2.0, 1.0))
    for k, name in enumerate(CLASS_NAMES):
        cv2.rectangle(canvas, (6, y - sw), (6 + sw, y), color_map[k], -1)
        cv2.putText(
            canvas, name, (10 + sw, y), cv2.FONT_HERSHEY_SIMPLEX, legend_scale,
            (255, 255, 255), 1, cv2.LINE_AA)
        y += step
    cv2.putText(
        canvas, 'BEV', (6, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
        legend_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def stack_front_and_bev(front_bgr, bev_bgr, front_scale=2.0):
    """BEV on the left. Front view stays near 2x so the taller BEV reads larger."""
    bev_h = bev_bgr.shape[0]
    front_h = min(bev_h, int(round(front_bgr.shape[0] * front_scale)))
    front_w = int(round(front_bgr.shape[1] * front_h / front_bgr.shape[0]))
    front = cv2.resize(front_bgr, (front_w, front_h), interpolation=cv2.INTER_LINEAR)
    if front_h < bev_h:
        padded = np.zeros((bev_h, front_w, 3), dtype=np.uint8)
        top = (bev_h - front_h) // 2
        padded[top:top + front_h] = front
        front = padded
    gap = np.zeros((bev_h, 4, 3), dtype=np.uint8)
    return np.concatenate([bev_bgr, gap, front], axis=1)


AEB_LEVEL_NAMES = {
    0: '无报警', 1: 'W1软提醒', 2: 'W2强提醒',
    3: 'B1部分刹车', 4: 'B2中度刹车', 5: 'B3紧急全刹',
}
# cv2.putText only has Latin glyphs. Chinese bytes are drawn as '?'.
AEB_LEVEL_BANNER = {
    0: 'AEB 0',
    1: 'AEB 1 W1',
    2: 'AEB 2 W2',
    3: 'AEB 3 B1',
    4: 'AEB 4 B2',
    5: 'AEB 5 B3',
}


def draw_aeb_banner(img, level):
    """Draw the system AEB level at the top center of the stacked image."""
    level = int(level)
    text = AEB_LEVEL_BANNER.get(level, f'AEB {level}')
    color = (0, 0, 255) if level >= 1 else (0, 220, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(img.shape[0] / 640.0, 0.9)
    thickness = max(2, int(round(font_scale * 2)))
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x = max(0, (img.shape[1] - tw) // 2)
    y = th + 14
    draw_overlay_text(
        img, text, (x, y), color=color, font_scale=font_scale,
        thickness=thickness)
    return img


# Raw dianchuang AEBS dump and 0908config.npu.json intrinsics are both 704x256.
# ego2cam is in meters and is used as stored.
IMG_W, IMG_H = 704, 256
N_TIMES, N_CAMS = 4, 2
# image0 = 2MP FRONT, image1 = 8MP FRONT_30
NPU_CAMS = (('FRONT', 'camera0'), ('FRONT_30', 'camera1'))


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def load_cameras_from_npu(path):
    """Load FRONT/FRONT_30 from a npu calib json.

    camera0 is the 2MP front camera (image0), camera1 is the 8MP front-30
    camera (image1). Intrinsics are already at 704x256. ego2cam is used as
    stored: X_cam = ego2cam @ X_ego.
    """
    cfg = _load_json(path)
    cameras = {}
    for cam_name, key in NPU_CAMS:
        cam = cfg[key]
        K = np.array(cam['intrinsic'], dtype=np.float32)
        ego2cam = np.array(cam['ego2cam'], dtype=np.float32)
        R = ego2cam[:3, :3]
        t_cam2ego = -R.T @ ego2cam[:3, 3]
        cameras[cam_name] = dict(ego2cam=ego2cam, K=K, t=t_cam2ego)
    return cameras


def list_raw_timestamps(data_dir):
    """Frame stems that have an image0 bin.

    Accepts ``{stem}.image0.bin`` and ``{stem}_image0.bin``
    (for example ``1215.1790607537840_image0.bin``).
    """
    stems = set()
    for name in os.listdir(data_dir):
        if name.endswith('_image0.bin'):
            stems.add(name[:-len('_image0.bin')])
        elif name.endswith('.image0.bin'):
            stems.add(name[:-len('.image0.bin')])

    def sort_key(stem):
        head = stem.split('.')[0]
        try:
            return (int(head), stem)
        except ValueError:
            return (10 ** 18, stem)

    return sorted(stems, key=sort_key)


def load_raw_bgr(path):
    from mmdet3d.datasets.dianchuang_bin import try_read_dianchuang_bin_bgr
    return try_read_dianchuang_bin_bgr(path)


def _frame_bin(data_dir, stem, kind):
    for sep in ('_', '.'):
        path = os.path.join(data_dir, f'{stem}{sep}{kind}.bin')
        if os.path.isfile(path):
            return path
    return os.path.join(data_dir, f'{stem}.{kind}.bin')


def load_raw_frame(data_dir, ts):
    img0 = load_raw_bgr(_frame_bin(data_dir, ts, 'image0'))
    img1 = load_raw_bgr(_frame_bin(data_dir, ts, 'image1'))
    vel_path = _frame_bin(data_dir, ts, 'cur_vel')
    yaw_path = _frame_bin(data_dir, ts, 'yawrate')
    if img0 is None or img1 is None:
        return None
    if not os.path.exists(vel_path) or not os.path.exists(yaw_path):
        return None
    vel = float(np.fromfile(vel_path, dtype=np.float32)[0])
    # The bin matches JSON yaw_delta: radians over this frame, not rad/s.
    yaw_delta = float(np.fromfile(yaw_path, dtype=np.float32)[0])
    return dict(ts=ts, img0=img0, img1=img1, vel=vel,
                yaw_delta=yaw_delta, timestamp=parse_dump_timestamp(ts))


def stack_multiview_imgs(frames, mean, std, to_rgb=True, n_times=N_TIMES):
    """Build [n_times*2, 3, H, W] tensor: current, t-1, t-2, t-3 (each FRONT+FRONT_30).

    `frames` is oldest-first. Missing history is padded with the oldest frame.
    """
    ordered = list(frames)[::-1]
    while len(ordered) < n_times:
        ordered.append(ordered[-1])
    imgs = []
    for fr in ordered[:n_times]:
        for bgr in (fr['img0'], fr['img1']):
            norm = mmcv.imnormalize(bgr, mean, std, to_rgb)
            imgs.append(norm.transpose(2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(np.stack(imgs, axis=0)))


def make_img_metas(img_h, img_w, origin):
    return {
        'img_shape': [(img_h, img_w, 3)] * (N_TIMES * N_CAMS),
        'lidar2img': {
            'intrinsic': np.eye(4, dtype=np.float32),
            'extrinsic': [np.eye(4, dtype=np.float32)
                          for _ in range(N_TIMES * N_CAMS)],
            'origin': np.array(origin, dtype=np.float32),
        },
        'box_type_3d': LiDARInstance3DBoxes,
    }


def main():
    args = parse_args()


    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    # Packaged configs such as DC500 import dc500_head from the config directory.
    cfg_dir = osp.dirname(osp.abspath(args.config))
    if cfg_dir not in sys.path:
        sys.path.insert(0, cfg_dir)

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    # import modules from string list.
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # set random seeds
    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    data_dir = args.data_dir
    calib_json = os.path.expanduser(args.calib_json)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f'data-dir not found: {data_dir}')
    if not os.path.isfile(calib_json):
        raise FileNotFoundError(f'calib-json not found: {calib_json}')

    cameras = load_cameras_from_npu(calib_json)
    print(f'calib: {calib_json}')
    for cam_name, cam in cameras.items():
        K, t = cam['K'], cam['t']
        print(f'{cam_name}: fx={K[0, 0]:.2f} fy={K[1, 1]:.2f} '
              f'cx={K[0, 2]:.2f} cy={K[1, 2]:.2f} '
              f't=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m')

    ego2cam0 = cameras['FRONT']['ego2cam']
    ego2cam1 = cameras['FRONT_30']['ego2cam']
    intrinsic0 = cameras['FRONT']['K']
    intrinsic1 = cameras['FRONT_30']['K']

    timestamps = list_raw_timestamps(data_dir)
    end = len(timestamps) if args.num_frames <= 0 else min(
        len(timestamps), args.start_frame + args.num_frames)
    timestamps = timestamps[max(0, args.start_frame):end]
    if not timestamps:
        raise RuntimeError(f'no frames in {data_dir}')
    print(f'loaded {len(timestamps)} frames from {data_dir}')

    norm_cfg = cfg.get('img_norm_cfg', dict(
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True))
    img_mean = np.array(norm_cfg['mean'], dtype=np.float32)
    img_std = np.array(norm_cfg['std'], dtype=np.float32)
    img_to_rgb = norm_cfg.get('to_rgb', True)
    pc_range_full = np.array(
        cfg.get('point_cloud_range', [0, -25.6, -5, 100.0, 25.6, 3]),
        dtype=np.float32)
    origin = (pc_range_full[:3] + pc_range_full[3:]) / 2.0

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))

    with open(args.infer_config, 'r') as f:
        infer_cfg = yaml.safe_load(f)
    g_cfg = infer_cfg['global']
    det_cfg = infer_cfg['det_3d']
    lane_cfg = infer_cfg['lane_postprocess']

    voxel_size_2d = g_cfg['voxel_size']          # [dx, dy]
    pc_range = g_cfg['pc_range']                  # [x_min, y_min]
    DT = 0.1  # 10 Hz frame interval
    track_len = det_cfg['track_len']
    det_thresh = det_cfg['det_thresh']
    max_connect_dist = det_cfg['max_connect_dist']
    front_thresh = det_cfg['front_thresh']
    ttc_w1 = det_cfg['ttc_w1']
    ttc_w2 = det_cfg['ttc_w2']
    ttc_b1 = det_cfg['ttc_b1']
    ttc_b2 = det_cfg['ttc_b2']
    ttc_b3 = det_cfg['ttc_b3']
    lateral_zone_y = det_cfg['lateral_zone_y']
    lateral_vel_thresh = det_cfg['lateral_vel_thresh']
    lateral_threat_level = det_cfg['lateral_threat_level']
    # 车身半宽 0.90 m（左右 0.82/0.98），前保险杠在原点前方约 3.44 m。
    ego_half_width = float(det_cfg.get('ego_half_width', 0.95))
    ego_front = float(det_cfg.get('ego_front', 3.44))
    ego_rear = float(det_cfg.get('ego_rear', -0.90))
    cls_thr = lane_cfg['cls_thr']
    min_pixel = lane_cfg['min_pixel']
    dbscan_eps, dbscan_min_samples = lane_cfg['DBSCAN_param']

    # n_voxels的xy维度由pc_range和voxel_size隐式确定，z维度固定为4
    n_voxels = [200, 128, 4]
    voxel_size_3d = voxel_size_2d + [1.5]        # 补充z方向体素尺寸

    onnx_2d = ort.InferenceSession(args.onnx_2d)
    onnx_3d = ort.InferenceSession(args.onnx_3d)
    check_bbox_head_matches_onnx(model, onnx_3d)
    output_names = ['dir_cls_preds', 'bbox_pred', 'cls_score',
                    'pred_bev_map', 'instance_map']
    has_yaw_pairs = any(o.name == 'yaw_sincos2' for o in onnx_3d.get_outputs())
    if has_yaw_pairs:
        output_names.append('yaw_sincos2')

    use_kalman = not args.no_kalman
    kf_max_age = track_len if args.kf_max_age is None else args.kf_max_age
    tracker = MultiObjectKalman(
        max_age=kf_max_age, default_dt=DT) if use_kalman else None
    ego_pose = EgoGlobalPose() if use_kalman else None
    if use_kalman:
        print(f'Kalman filter on: global-frame CV tracker '
              f'(max_age={kf_max_age}, dt={DT}s)')

    bbox_infos = deque([{}, {}, {}])
    ego_vels = deque([])
    ego_yawrates = deque([])
    ego_dts = deque([])
    aeb_tracks = {'next_id': 1, 'prev': [], 'gaps': {}, 'time': 0.0}
    prev_stamp = None
    # 4 帧给 BEV 时序对齐；track_len 给 AEB 跟踪，两者取较长者
    ego_hist_len = max(N_TIMES, track_len)
    frame_buf = deque(maxlen=N_TIMES)

    save_path = args.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    model.eval()

    i = -1
    skipped = 0
    for ts in tqdm(timestamps):
        frame = load_raw_frame(data_dir, ts)
        if frame is None:
            skipped += 1
            continue
        i += 1
        frame_buf.append(frame)

        dt = frame_period(prev_stamp, frame['timestamp'], fallback=DT)
        if frame['timestamp'] is not None:
            prev_stamp = frame['timestamp']
        else:
            prev_stamp = (0.0 if prev_stamp is None else prev_stamp) + dt
        frame['dt'] = dt
        frame['yawrate'] = yaw_delta_to_rate(frame['yaw_delta'], dt)
        ego_cur_vel = frame['vel']
        ego_vels.append(ego_cur_vel)
        ego_yawrates.append(frame['yawrate'])
        ego_dts.append(dt)
        if len(ego_vels) > ego_hist_len:
            ego_vels.popleft()
            ego_yawrates.popleft()
            ego_dts.popleft()

        img = stack_multiview_imgs(frame_buf, img_mean, img_std, img_to_rgb)
        img_metas = make_img_metas(IMG_H, IMG_W, origin)
        K0 = intrinsic0
        K1 = intrinsic1
        vp0 = np.eye(4, dtype=np.float32)
        vp1 = np.eye(4, dtype=np.float32)
        vp0[:K0.shape[0], :K0.shape[1]] = K0
        vp1[:K1.shape[0], :K1.shape[1]] = K1

        # 通过 ego 速度和 yawrate 计算历史 ego 到当前 ego 的转换矩阵
        if i > track_len:
            histego2curego_T = get_ego_transforms(
                ego_vels, ego_yawrates, dt=DT, dts=ego_dts)
        else:
            histego2curego_T = [np.eye(4) for _ in range(N_TIMES)]
        for j in range(N_TIMES):
            img_metas['lidar2img']['extrinsic'][j * 2] = vp0 @ (
                ego2cam0 @ histego2curego_T[j]).astype(np.float32)
            img_metas['lidar2img']['extrinsic'][j * 2 + 1] = vp1 @ (
                ego2cam1 @ histego2curego_T[j]).astype(np.float32)

        # 一阶段
        feat_2d = []
        for j in range(N_TIMES * N_CAMS):
            input_dict = {
                "img": img[j:j + 1].detach().cpu().numpy()
            }
            feat_2d.append(torch.from_numpy(onnx_2d.run(None, input_dict)[0]))
        feat_2d = torch.cat(feat_2d, dim=0)  # [8, 64, 64, 176]
        # 2d -> 3d
        stride = math.ceil(img.shape[-1] / feat_2d.shape[-1])
        bev_feat = project_2d_to_3d(feat_2d, img_metas, stride,
                                    voxel_size=voxel_size_3d, n_voxels=n_voxels)
        # 二阶段
        input_dict = {
            'bev_feat0': bev_feat[0].detach().cpu().numpy(),
            'bev_feat1': bev_feat[1].detach().cpu().numpy(),
            'bev_feat2': bev_feat[2].detach().cpu().numpy(),
            'bev_feat3': bev_feat[3].detach().cpu().numpy(),
        }
        output = onnx_3d.run(output_names, input_dict)
        if has_yaw_pairs:
            yaw = output_yaw_deltas(output[1], output[5])
            img_metas['post_nms_yaw_deltas'] = [torch.from_numpy(yaw[0]).cuda()]
        dir_cls_preds = torch.from_numpy(output[0]).cuda()
        bbox_pred = torch.from_numpy(output[1]).cuda()
        cls_score = torch.from_numpy(output[2]).cuda()
        bev_map = sigmoid(output[3][0])
        instance_map = output[4][0]
        # 解算box
        bbox_list = model.bbox_head.get_bboxes(
            [cls_score], [bbox_pred], [dir_cls_preds], [img_metas])
        bbox_results = [
            bbox3d2result(bboxes, scores, labels)
            for bboxes, scores, labels in bbox_list
        ]
        if use_kalman:
            boxes, labels, scores = _unpack_result(bbox_results)
            smoothed = tracker.step(
                boxes, labels, scores, ego_pose.ego2global, frame['timestamp'])
            _write_boxes(bbox_results, smoothed)
            ego_pose.advance(ego_cur_vel, frame['yawrate'], frame['dt'])
        front_img = frame['img0'].copy()

        bbox_infos.append(bbox_results[0])
        if len(bbox_infos) > track_len:
            bbox_infos.popleft()

        # 至少 track_len 帧后，开始输出
        if i <= track_len:
            continue
        lane_vectors = lane_postprocess(bev_map, instance_map,
                                        voxel_size=tuple(voxel_size_2d),
                                        pc_range=tuple(pc_range),
                                        cls_thr=cls_thr,
                                        min_pixel=min_pixel,
                                        dbscan_eps=dbscan_eps,
                                        dbscan_min_samples=int(dbscan_min_samples))
        cam_output = cal_cam_output(list(bbox_infos)[-track_len:],
                                    list(ego_vels)[-track_len:],
                                    list(ego_yawrates)[-track_len:],
                                    det_thresh=det_thresh,
                                    track_len=track_len,
                                    DT=frame['dt'],
                                    frame_dt=list(ego_dts)[-track_len:],
                                    max_connect_dist=max_connect_dist,
                                    front_thresh=front_thresh,
                                    ttc_w1=ttc_w1,
                                    ttc_w2=ttc_w2,
                                    ttc_b1=ttc_b1,
                                    ttc_b2=ttc_b2,
                                    ttc_b3=ttc_b3,
                                    lateral_zone_y=lateral_zone_y,
                                    lateral_vel_thresh=lateral_vel_thresh,
                                    lateral_threat_level=lateral_threat_level,
                                    lane_vectors=lane_vectors,
                                    tracker_state=aeb_tracks,
                                    ego_half_width=ego_half_width,
                                    ego_front=ego_front,
                                    ego_rear=ego_rear)
        cam_output['System_AEB_level'] = get_system_aeb_level(cam_output)
        # 打印AEBS报警等级
        aeb_level = cam_output['System_AEB_level']
        print(f"[AEBS] frame {i}: System_AEB_level={aeb_level} "
              f"({AEB_LEVEL_NAMES[aeb_level]}) "
              f"path={cam_output.get('path_source', '')} "
              f"dt={frame['dt']:.3f}s yaw_delta={frame['yaw_delta']:.5f}rad "
              f"yawrate={frame['yawrate']:.3f}rad/s "
              f"自车速度={ego_cur_vel:.2f}m/s ({ego_cur_vel * 3.6:.1f}km/h)")
        for k in range(len(cam_output['AEB_level'])):
            if cam_output['AEB_level'][k] >= 1:
                rel_vx = cam_output['Obstacle_Rel_Vel_X'][k]
                rel_vy = cam_output['Obstacle_Rel_Vel_Y'][k]
                abs_vx = rel_vx + ego_cur_vel
                print(f"  id={cam_output['track_id'][k]} "
                      f"assoc={cam_output['assoc_status'][k]} "
                      f"vel={cam_output['vel_source'][k]} "
                      f"level={cam_output['AEB_level'][k]} "
                      f"TTC={cam_output['Obstacle_TTC'][k]:.2f}s "
                      f"pos=({cam_output['Obstacle_Pos_X'][k]:.1f}, "
                      f"{cam_output['Obstacle_Pos_Y'][k]:.1f})m "
                      f"gap={cam_output['path_gap'][k]:.1f}m "
                      f"lat={cam_output['lat_offset'][k]:.1f}m "
                      f"rel_v=({rel_vx:.2f}, {rel_vy:.2f})m/s "
                      f"abs_vx={abs_vx:.2f}m/s ({abs_vx * 3.6:.1f}km/h)")
        vis_ego2cam = ego2cam0
        real_intr = intrinsic0
        bev_clr = {
            "solid_lane": [0, 255, 0],
            "crossing": [255, 0, 0],
            "dashed_lane": [0, 0, 255]
        }
        # 投影到前视图上可视化
        for vector in lane_vectors:
            if vector['category'] == 'curb':
                continue
            points = vector['points']
            points_ego_homogeneous = \
                np.concatenate([points, 0.0 * np.ones((points.shape[0], 1), dtype=points.dtype),
                                np.ones((points.shape[0], 1), dtype=points.dtype)
                                ], axis=1)
            points_camera_3d = (points_ego_homogeneous @ vis_ego2cam.T)[:, :3]
            # 过滤掉在相机后方的点（z <= 0）
            depths = points_camera_3d[:, 2]
            if np.any(depths <= 0):
                continue
            points_camera = points_camera_3d / depths[:, None]
            points_img = (points_camera @ real_intr.T)[:, :2]
            h, w = front_img.shape[:2]
            if vector['category'] in ['solid_lane', 'dashed_lane']:
                p0 = points_img[0].astype(np.int64)
                p1 = points_img[1].astype(np.int64)
                ret, p0c, p1c = cv2.clipLine((0, 0, w, h), tuple(p0), tuple(p1))
                if ret:
                    cv2.line(front_img, p0c, p1c, color=bev_clr[vector['category']], thickness=1)
            else:
                for point in points_img:
                    pt = point.astype(np.int64)
                    if 0 <= pt[0] < w and 0 <= pt[1] < h:
                        cv2.circle(front_img, tuple(pt), radius=2, color=bev_clr[vector['category']], thickness=-1)
        cam_output['is_lane_crossing'] = is_ego_crossing_lane(lane_vectors)

        if len(bbox_results[0]['boxes_3d'].tensor) > 0:
            show_imgs = det_post_process(
                bbox_results[0], front_img, vis_ego2cam, real_intr, None,
                ego_cur_vel, cam_output, box_thickness=1)[0]
        else:
            show_imgs = front_img
        bev_panel = render_bev_panel(
            bev_map, bbox_results[0]['boxes_3d'], bbox_results[0]['labels_3d'],
            voxel_size_2d, pc_range, scale=4, cam_output=cam_output)
        show_imgs = stack_front_and_bev(show_imgs, bev_panel)
        draw_aeb_banner(show_imgs, aeb_level)
        cv2.imwrite(f"{save_path}/{i}.jpg", show_imgs)
        print(f"img save to {save_path}/{i}.jpg")

    if skipped:
        print(f'skipped {skipped} incomplete frames')


if __name__ == '__main__':
    main()
