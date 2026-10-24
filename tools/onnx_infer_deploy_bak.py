# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import json
import mmcv
import os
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
    import sys
    sys.path.insert(0, mmdet3d_root)
    print(f"using mmdet3d: {mmdet3d_root}")

from mmdet3d.apis import single_gpu_test, multi_gpu_test
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import  set_random_seed
from mmdet.datasets import replace_ImageToTensor
from IPython import embed
from draw_det_utils import det_post_process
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
from infer_differential import cal_cam_output, get_system_aeb_level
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
    parser.add_argument('--data-dir', required=True,
                        help='raw dianchuang .bin directory '
                             '(*.image0.bin / *.image1.bin / *.cur_vel.bin / *.yawrate.bin)')
    parser.add_argument('--calib-dir',
                        default=os.path.expanduser(
                            '~/ziyi/dianchuang_data/calib/0823'),
                        help='camera intrinsic/extrinsic JSON directory')
    parser.add_argument('--start-frame', type=int, default=0,
                        help='first frame index (default 0)')
    parser.add_argument('--num-frames', type=int, default=-1,
                        help='number of frames (-1 = all)')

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


def get_ego_transforms(ego_vels, ego_yawrates, dt=0.5):
    """
    计算历史帧到当前帧的变换矩阵
    :param ego_vels: 速度列表 [..., v_{t-2}, v_{t-1}, v_t]
    :param ego_yawrates: 角速度列表 [..., w_{t-2}, w_{t-1}, w_t]
    :param dt: 帧间时间间隔 (秒)
    :return: 4个 4x4 矩阵的列表 [T_{t-3->t}, T_{t-2->t}, T_{t-1->t}]
    """
    
    # 确保我们只取最近的几帧数据进行增量计算
    # 计算 T_{i -> i+1} 的局部变换
    def get_local_transform(v, w, delta_t):
        v = float(np.asarray(v).reshape(-1)[0])
        w = float(np.asarray(w).reshape(-1)[0])
        theta = w * delta_t
        if abs(w) < 1e-5: # 直线行驶补偿
            dx = v * delta_t
            dy = 0
        else:
            # 圆弧运动模型
            dx = (v / w) * np.sin(theta)
            dy = (v / w) * (1 - np.cos(theta))
            
        T = np.eye(4)
        T[0, 0] = np.cos(theta)
        T[0, 1] = -np.sin(theta)
        T[1, 0] = np.sin(theta)
        T[1, 1] = np.cos(theta)
        T[0, 3] = dx
        T[1, 3] = dy
        return T

    # 存储相邻帧之间的变换: T_{t-3->t-2}, T_{t-2->t-1}, T_{t-1->t}
    adj_transforms = []
    # -1是当前帧
    for i in range(-2, -5, -1):
        v = ego_vels[i]
        w = ego_yawrates[i]
        adj_transforms.append(get_local_transform(v, w, dt))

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


# 标定图像分辨率 (宽, 高)
_CALIB_RES = (1920, 1088)


def scale_intrinsic_if_mismatch(intrinsic, img_w, img_h):
    """检测内参与图像尺寸是否匹配，不匹配则缩放内参。

    当 pkl 中存的是原始分辨率内参（如1080p的fx~1000）但图像已被预缩放
    （如704x256）时，pipeline 因 resize=1.0 不会自动修正。此处通过检查
    主点 cx/cy 是否超出图像范围来检测不匹配，并按标定分辨率 1920x1080
    做非等比缩放（与旧 pkl 的非等比拉伸一致）。
    """
    K = intrinsic.copy().astype(np.float32)
    cx, cy = float(K[0, 2]), float(K[1, 2])

    if cx <= img_w * 1.1 and cy <= img_h * 1.1:
        return K

    orig_w, orig_h = _CALIB_RES

    scale_x = float(img_w) / orig_w
    scale_y = float(img_h) / orig_h

    K[0, 0] *= scale_x
    K[1, 1] *= scale_y
    K[0, 2] *= scale_x
    K[1, 2] *= scale_y

    print(f"  [内参修正] cx={cx:.1f} cy={cy:.1f} 超出图像 {img_w}x{img_h}, "
          f"标定分辨率 {orig_w}x{orig_h}, 缩放 {scale_x:.4f}/{scale_y:.4f} -> "
          f"fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")
    return K


# Raw dianchuang AEBS dump: RGB 704x256 interleaved, calib at 1920x1088.
IMG_W, IMG_H = 704, 256
RGB_SIZE = IMG_W * IMG_H * 3
CALIB_W, CALIB_H = 1920, 1088
N_TIMES, N_CAMS = 4, 2
CAM_CALIB = {
    'FRONT': ('cam2m_in.json', 'cam2m_ex.json'),      # image0, 2MP
    'FRONT_30': ('cam8m_in.json', 'cam8m_ex.json'),   # image1, 8MP
}


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _scale_intrinsic(K, src_w, src_h, dst_w, dst_h):
    """Scale a 3x3 intrinsic matrix to a new resolution (per-axis ratio)."""
    sx, sy = dst_w / src_w, dst_h / src_h
    K = np.array(K, dtype=np.float32)
    K[0] *= sx
    K[1] *= sy
    return K


def load_camera_from_calib(intrinsic_path, extrinsic_path,
                           img_w=IMG_W, img_h=IMG_H):
    """Build ego2cam 4x4 and 3x3 K from calib JSONs (same convention as convert_dianchuang.py).

    OpenCV: X_cam = R_veh2cam @ X_veh + t, with camera position in vehicle t_cam.
    ego2cam = [R | -R @ t_cam].
    """
    K = _scale_intrinsic(_load_json(intrinsic_path)['camera_matrix'],
                         CALIB_W, CALIB_H, img_w, img_h)
    ex = _load_json(extrinsic_path)
    R_veh2cam = np.array(ex['rotation_matrix'], dtype=np.float32)
    t_cam2ego = np.array(ex['camera_position_in_vehicle'],
                         dtype=np.float32) / 1000.0
    ego2cam = np.eye(4, dtype=np.float32)
    ego2cam[:3, :3] = R_veh2cam
    ego2cam[:3, 3] = -R_veh2cam @ t_cam2ego
    return ego2cam, K, t_cam2ego


def list_raw_timestamps(data_dir):
    ts = set()
    for name in os.listdir(data_dir):
        stem = name.split('.')[0]
        if stem.isdigit():
            ts.add(int(stem))
    return sorted(ts)


def load_raw_bgr(path):
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != RGB_SIZE:
        return None
    rgb = raw.reshape(IMG_H, IMG_W, 3)
    return np.ascontiguousarray(rgb[:, :, ::-1])  # RGB -> BGR


def load_raw_jpg(data_dir, ts, cam_id):
    """加载原始分辨率 jpg (raw_0=FRONT 广角, raw_1=FRONT_30 长焦)。

    不存在时返回 None，可视化回退到 704x256 bin 图。
    """
    path = os.path.join(data_dir, f'{ts}.raw_{cam_id}.jpg')
    if not os.path.exists(path):
        return None
    return cv2.imread(path)


def load_raw_frame(data_dir, ts):
    img0 = load_raw_bgr(os.path.join(data_dir, f'{ts}.image0.bin'))
    img1 = load_raw_bgr(os.path.join(data_dir, f'{ts}.image1.bin'))
    vel_path = os.path.join(data_dir, f'{ts}.cur_vel.bin')
    yaw_path = os.path.join(data_dir, f'{ts}.yawrate.bin')
    if img0 is None or img1 is None:
        return None
    if not os.path.exists(vel_path) or not os.path.exists(yaw_path):
        return None
    vel = float(np.fromfile(vel_path, dtype=np.float32)[0])
    yawrate = float(np.fromfile(yaw_path, dtype=np.float32)[0])
    jpg0 = load_raw_jpg(data_dir, ts, 0)
    jpg1 = load_raw_jpg(data_dir, ts, 1)
    return dict(ts=ts, img0=img0, img1=img1, jpg0=jpg0, jpg1=jpg1,
                vel=vel, yawrate=yawrate)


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


def draw_lanes_on_img(img, lane_vectors, ego2cam, intrinsic, bev_clr,
                      line_thickness=5, circle_radius=5):
    """将自车坐标系下的车道线向量投影到单个相机图像上并绘制。"""
    h, w = img.shape[:2]
    for vector in lane_vectors:
        if vector['category'] == 'curb':
            continue
        points = vector['points']
        points_ego_homogeneous = \
            np.concatenate([points, 0.0 * np.ones((points.shape[0], 1), dtype=points.dtype),
                            np.ones((points.shape[0], 1), dtype=points.dtype)
                            ], axis=1)
        points_camera_3d = (points_ego_homogeneous @ ego2cam.T)[:, :3]
        # 过滤掉在相机后方的点（z <= 0）
        depths = points_camera_3d[:, 2]
        if np.any(depths <= 0):
            continue
        points_camera = points_camera_3d / depths[:, None]
        points_img = (points_camera @ intrinsic.T)[:, :2]
        if vector['category'] in ['solid_lane', 'dashed_lane']:
            p0 = points_img[0].astype(np.int64)
            p1 = points_img[1].astype(np.int64)
            ret, p0c, p1c = cv2.clipLine((0, 0, w, h), tuple(p0), tuple(p1))
            if ret:
                cv2.line(img, p0c, p1c, color=bev_clr[vector['category']],
                         thickness=line_thickness)
        else:
            for point in points_img:
                pt = point.astype(np.int64)
                if 0 <= pt[0] < w and 0 <= pt[1] < h:
                    cv2.circle(img, tuple(pt), radius=circle_radius,
                               color=bev_clr[vector['category']], thickness=-1)
    return img


def main():
    args = parse_args()


    if args.eval and args.format_only:
        raise ValueError('--eval and --format_only cannot be both specified')

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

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
    calib_dir = os.path.expanduser(args.calib_dir)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f'data-dir not found: {data_dir}')
    if not os.path.isdir(calib_dir):
        raise FileNotFoundError(f'calib-dir not found: {calib_dir}')

    cameras = {}
    for cam_name, (in_name, ex_name) in CAM_CALIB.items():
        ego2cam, K, t = load_camera_from_calib(
            os.path.join(calib_dir, in_name),
            os.path.join(calib_dir, ex_name))
        # 标定分辨率(1920x1088)下的原始内参，用于原分辨率可视化时按需缩放
        K_calib = np.array(
            _load_json(os.path.join(calib_dir, in_name))['camera_matrix'],
            dtype=np.float32)
        cameras[cam_name] = dict(ego2cam=ego2cam, K=K, K_calib=K_calib)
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
    DT = g_cfg['DT']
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
    cls_thr = lane_cfg['cls_thr']
    min_pixel = lane_cfg['min_pixel']
    dbscan_eps, dbscan_min_samples = lane_cfg['DBSCAN_param']

    # n_voxels的xy维度由pc_range和voxel_size隐式确定，z维度固定为4
    n_voxels = [200, 128, 4]
    voxel_size_3d = voxel_size_2d + [1.5]        # 补充z方向体素尺寸

    onnx_2d = ort.InferenceSession("/data_nas/ziyi/onnx/0515_2d_model.onnx")
    onnx_3d = ort.InferenceSession("/data_nas/ziyi/onnx/0515_3d_model.onnx")

    bbox_infos = deque([{}, {}, {}])
    ego_vels = deque([])
    ego_yawrates = deque([])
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

        ego_cur_vel = frame['vel']
        ego_vels.append(ego_cur_vel)
        ego_yawrates.append(frame['yawrate'])
        if len(ego_vels) > N_TIMES:
            ego_vels.popleft()
            ego_yawrates.popleft()

        img = stack_multiview_imgs(frame_buf, img_mean, img_std, img_to_rgb)
        img_metas = make_img_metas(IMG_H, IMG_W, origin)
        img_h, img_w = img.shape[-2], img.shape[-1]
        K0 = scale_intrinsic_if_mismatch(intrinsic0, img_w, img_h)
        K1 = scale_intrinsic_if_mismatch(intrinsic1, img_w, img_h)
        vp0 = np.eye(4, dtype=np.float32)
        vp1 = np.eye(4, dtype=np.float32)
        vp0[:K0.shape[0], :K0.shape[1]] = K0
        vp1[:K1.shape[0], :K1.shape[1]] = K1

        # 通过 ego 速度和 yawrate 计算历史 ego 到当前 ego 的转换矩阵
        if i > track_len:
            histego2curego_T = get_ego_transforms(ego_vels, ego_yawrates, dt=DT)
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
        output = onnx_3d.run(
            ['dir_cls_preds', 'bbox_pred', 'cls_score', 'pred_bev_map',
             'instance_map'], input_dict)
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
        bbox_infos.append(bbox_results[0])
        if len(bbox_infos) > track_len:
            bbox_infos.popleft()

        # 至少3帧后，开始输出
        if i <= track_len:
            continue
        cam_output = cal_cam_output(list(bbox_infos),
                                    list(ego_vels),
                                    list(ego_yawrates),
                                    det_thresh=det_thresh,
                                    track_len=track_len,
                                    DT=DT,
                                    max_connect_dist=max_connect_dist,
                                    front_thresh=front_thresh,
                                    ttc_w1=ttc_w1,
                                    ttc_w2=ttc_w2,
                                    ttc_b1=ttc_b1,
                                    ttc_b2=ttc_b2,
                                    ttc_b3=ttc_b3,
                                    lateral_zone_y=lateral_zone_y,
                                    lateral_vel_thresh=lateral_vel_thresh,
                                    lateral_threat_level=lateral_threat_level)
        cam_output['System_AEB_level'] = get_system_aeb_level(cam_output)
        # 打印AEBS报警等级
        aeb_level = cam_output['System_AEB_level']
        aeb_names = {0: '无报警', 1: 'W1软提醒', 2: 'W2强提醒',
                     3: 'B1部分刹车', 4: 'B2中度刹车', 5: 'B3紧急全刹'}
        print(f"[AEBS] frame {i}: System_AEB_level={aeb_level} "
              f"({aeb_names[aeb_level]}) "
              f"自车速度={ego_cur_vel:.2f}m/s ({ego_cur_vel * 3.6:.1f}km/h)")
        for k in range(len(cam_output['AEB_level'])):
            if cam_output['AEB_level'][k] >= 1:
                rel_vx = cam_output['Obstacle_Rel_Vel_X'][k]
                rel_vy = cam_output['Obstacle_Rel_Vel_Y'][k]
                abs_vx = rel_vx + ego_cur_vel  # 障碍物绝对纵向速度
                print(f"  障碍物{k}: level={cam_output['AEB_level'][k]} "
                      f"TTC={cam_output['Obstacle_TTC'][k]:.2f}s "
                      f"pos=({cam_output['Obstacle_Pos_X'][k]:.1f}, "
                      f"{cam_output['Obstacle_Pos_Y'][k]:.1f})m "
                      f"rel_v=({rel_vx:.2f}, {rel_vy:.2f})m/s "
                      f"abs_vx={abs_vx:.2f}m/s ({abs_vx * 3.6:.1f}km/h)")
        # 车道线后处理
        lane_vectors = lane_postprocess(bev_map, instance_map,
                                        voxel_size=tuple(voxel_size_2d),
                                        pc_range=tuple(pc_range),
                                        cls_thr=cls_thr,
                                        min_pixel=min_pixel,
                                        dbscan_eps=dbscan_eps,
                                        dbscan_min_samples=int(dbscan_min_samples))
        cam_output['is_lane_crossing'] = is_ego_crossing_lane(lane_vectors)

        bev_clr = {
            "solid_lane": [0, 255, 0],
            "crossing": [255, 0, 0],
            "dashed_lane": [0, 0, 255]
        }
        # ===== 可视化：原分辨率 raw jpg，同时绘制广角(FRONT)和长焦(FRONT_30) =====
        has_boxes = len(bbox_results[0]['boxes_3d'].tensor) > 0
        vis_panels = []
        for cam_title, cam_key, jpg_key, bin_key in [
                ('FRONT wide', 'FRONT', 'jpg0', 'img0'),
                ('FRONT_30 tele', 'FRONT_30', 'jpg1', 'img1')]:
            # 优先用原分辨率 jpg，缺失时回退到 704x256 bin 图
            if frame[jpg_key] is not None:
                canvas = frame[jpg_key].copy()
            else:
                canvas = frame[bin_key].copy()
            vis_h, vis_w = canvas.shape[:2]
            # 内参从标定分辨率缩放到可视化图像分辨率
            vis_K = _scale_intrinsic(cameras[cam_key]['K_calib'],
                                     CALIB_W, CALIB_H, vis_w, vis_h)
            vis_ego2cam = cameras[cam_key]['ego2cam']
            # 车道线投影到该相机视图
            draw_lanes_on_img(canvas, lane_vectors, vis_ego2cam, vis_K, bev_clr)
            # 3D bbox 投影到该相机视图
            if has_boxes:
                canvas = det_post_process(
                    bbox_results[0], canvas, vis_ego2cam, vis_K, None,
                    ego_cur_vel, cam_output)[0]
            cv2.putText(canvas, cam_title, (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
            vis_panels.append(canvas)

        # 统一高度后左右拼接两个相机视图
        target_h = max(p.shape[0] for p in vis_panels)
        vis_panels = [
            p if p.shape[0] == target_h else cv2.resize(
                p, (int(p.shape[1] * target_h / p.shape[0]), target_h))
            for p in vis_panels
        ]
        show_img = cv2.hconcat(vis_panels)
        cv2.imwrite(f"{save_path}/{i}.jpg", show_img)
        print(f"img save to {save_path}/{i}.jpg")

    if skipped:
        print(f'skipped {skipped} incomplete frames')


if __name__ == '__main__':
    main()
