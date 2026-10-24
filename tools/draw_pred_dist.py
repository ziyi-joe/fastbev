# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import mmcv
import os
import torch
import torch.distributed as dist
import warnings
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)
from os import path as osp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

mmdet3d_root = os.environ.get('MMDET3D')
if mmdet3d_root is not None and osp.exists(mmdet3d_root):
    import sys
    sys.path.insert(0, mmdet3d_root)
    print(f"using mmdet3d: {mmdet3d_root}")

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet.apis import set_random_seed
from mmdet.datasets import replace_ImageToTensor
from mmcv.parallel import scatter_kwargs
from draw_det_utils import CLASS_NAMES, color_map, det_post_process
from tqdm import tqdm
import cv2
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from scipy.interpolate import splprep, splev


def fit_line_segment_pca(points, n_points=6):
    pca = PCA(n_components=1)
    pca.fit(points)
    projections = np.dot(points - pca.mean_, pca.components_[0])
    sorted_points = points[np.argsort(projections)]

    dists = np.linalg.norm(np.diff(sorted_points, axis=0), axis=1)
    keep = np.concatenate([[True], dists > 1e-6])
    sorted_points = sorted_points[keep]

    if len(sorted_points) < 4:
        t = np.linspace(0, 1, n_points)
        t_src = np.linspace(0, 1, len(sorted_points))
        return np.stack([
            np.interp(t, t_src, sorted_points[:, 0]),
            np.interp(t, t_src, sorted_points[:, 1]),
        ], axis=1)

    k = min(3, len(sorted_points) - 1)
    tck, _ = splprep([sorted_points[:, 0], sorted_points[:, 1]], k=k, s=len(sorted_points))
    u_new = np.linspace(0, 1, n_points)
    xs, ys = splev(u_new, tck)
    return np.stack([xs, ys], axis=1)


def lane_postprocess(bev_map, instance_map, voxel_size=(0.5, 0.4), pc_range=(0, -25.6)):
    if isinstance(bev_map, torch.Tensor):
        bev_map = bev_map[0].cpu().numpy()
    if isinstance(instance_map, torch.Tensor):
        instance_map = instance_map[0].cpu().numpy()

    category_map = {0: 'dashed_lane', 1: 'crossing', 2: 'solid_lane'}
    lane_vectors = []
    cls_thr = [0.5, 0.45, 0.5]

    for class_id, category_name in category_map.items():
        class_mask = (bev_map[class_id] > cls_thr[class_id])
        if not np.any(class_mask):
            continue

        ys, xs = np.where(class_mask)
        if len(xs) < 3:
            continue

        embeddings = instance_map[:, ys, xs].T
        clustering = DBSCAN(eps=0.7, min_samples=5, metric='euclidean')
        labels = clustering.fit_predict(embeddings)
        unique_labels = set(labels) - {-1}

        for inst_label in unique_labels:
            inst_mask = (labels == inst_label)
            inst_ys = ys[inst_mask]
            inst_xs = xs[inst_mask]

            if len(inst_xs) < 3:
                continue

            points = pixel_to_ego_coords(inst_xs, inst_ys, voxel_size, pc_range)
            if len(points) < 5:
                continue
            if class_id == 0 or class_id == 2:
                ordered_points = fit_line_segment_pca(points)
            else:
                ordered_points = order_points_to_vector(points)

            lane_vectors.append({
                'category': category_name,
                'class_id': class_id,
                'points': ordered_points
            })

    return lane_vectors


def pixel_to_ego_coords(xs, ys, voxel_size=(0.5, 0.4), pc_range=(0, -25.6)):
    dx, dy = voxel_size
    x_min, y_min = pc_range
    x_coords = x_min + ys * dx
    y_coords = y_min + xs * dy
    return np.stack([x_coords, y_coords], axis=1)


def order_points_to_vector(points):
    if len(points) < 3:
        return points
    centered = points - points.mean(axis=0)
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    main_dir = eigenvectors[:, np.argmax(eigenvalues)]
    projections = centered @ main_dir
    sorted_indices = np.argsort(projections)
    ordered_points = points[sorted_indices]
    ordered_points = simplify_points(ordered_points, min_distance=0.3)
    return ordered_points


def simplify_points(points, min_distance=0.3):
    if len(points) <= 2:
        return points
    simplified = [points[0]]
    for i in range(1, len(points)):
        dist = np.linalg.norm(points[i] - simplified[-1])
        if dist >= min_distance:
            simplified.append(points[i])
    if np.linalg.norm(points[-1] - simplified[-1]) > 0.1:
        simplified.append(points[-1])
    return np.array(simplified)


def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet3D distributed draw predictions')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('save_path', help='fig save path')
    parser.add_argument('--out', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='pytorch',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument(
        '--vis',
        action='store_true',
        help='whether vis')
    parser.add_argument(
        '--start-frame',
        type=int,
        default=0,
        help='first frame index to visualize')
    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help='max frames to visualize (-1 = all remaining from --start-frame). '
             'Default: --debug_num')
    parser.add_argument('--debug_num', type=int, default=2000,
                        help='fallback frame cap when --max-frames is omitted')
    parser.add_argument('--extrinsic-noise', '-n', type=float, default=0)

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def visualize_single(i, scatter_data, result, bev_map, instance_map, save_path):
    """Visualize one sample and save to disk.

    scatter_data: output of scatter_kwargs — DataContainers unwrapped to tensors/lists.
    """
    bev_map_np = bev_map[0].sigmoid().cpu().numpy()
    instance_map_np = instance_map[0].cpu().numpy()

    # After scatter, img_metas is [dict] (list of dict, one per sample in batch)
    front_img = cv2.imread(scatter_data['img_metas'][0]['img_info'][0]['filename'])
    vis_info = scatter_data['vis_info']

    final_output_list = []
    cam_output = {}
    for bbox in result[0]['boxes_3d'].tensor:
        final_output_list.append(dict(
            Obstacle_Rel_Vel_X=bbox[7],
            Obstacle_Rel_Vel_Y=bbox[8],
            Obstacle_TTC=99.0
        ))
    keys = ['Obstacle_Rel_Vel_X', 'Obstacle_Rel_Vel_Y', 'Obstacle_TTC']
    for k in keys:
        cam_output[k] = [item[k] for item in final_output_list]

    bev_map_np[0, bev_map_np[1]>0.45] = 0
    bev_map_np[2, bev_map_np[1]>0.45] = 0
    lane_vectors = lane_postprocess(bev_map_np, instance_map_np)

    ego2cam = scatter_data['ego2cam'][0]
    intrinsic0 = vis_info['cam_intrinsic'].cpu().numpy()[0].astype(np.float32)
    bev_clr = {
        "solid_lane": [0, 255, 0],
        "crossing": [255, 0, 0],
        "dashed_lane": [0, 0, 255]
    }

    for vector in lane_vectors:
        if vector['category'] == 'curb':
            continue
        points = vector['points']
        points_ego_homogeneous = np.concatenate([
            points,
            0.0 * np.ones((points.shape[0], 1), dtype=points.dtype),
            np.ones((points.shape[0], 1), dtype=points.dtype)
        ], axis=1)
        points_camera_3d = (points_ego_homogeneous @ ego2cam.T)[:, :3]
        depths = points_camera_3d[:, 2]
        if np.any(depths <= 0):
            continue
        points_camera = points_camera_3d / depths[:, None]
        points_img = (points_camera @ intrinsic0.T)[:, :2]
        h, w = front_img.shape[:2]
        if vector['category'] in ['solid_lane', 'dashed_lane']:
            for seg_i in range(len(points_img) - 1):
                p0 = points_img[seg_i].astype(np.int64)
                p1 = points_img[seg_i + 1].astype(np.int64)
                ret, p0c, p1c = cv2.clipLine((0, 0, w, h), tuple(p0), tuple(p1))
                if ret:
                    cv2.line(front_img, p0c, p1c, color=bev_clr[vector['category']], thickness=2)
                    cv2.circle(front_img, tuple(p0), radius=3, color=bev_clr[vector['category']], thickness=-1)
                    cv2.circle(front_img, tuple(p1), radius=3, color=bev_clr[vector['category']], thickness=-1)
        else:
            for point in points_img:
                pt = point.astype(np.int64)
                if 0 <= pt[0] < w and 0 <= pt[1] < h:
                    cv2.circle(front_img, tuple(pt), radius=2, color=bev_clr[vector['category']], thickness=-1)

    if len(result[0]['boxes_3d'].tensor) > 0:
        show_imgs = det_post_process(
            result[0], front_img, ego2cam, intrinsic0, vis_info, 0.0,
            cam_output, box_thickness=1)[0]
    else:
        show_imgs = front_img

    x0, y0 = 8, 18
    for k, name in enumerate(CLASS_NAMES):
        y = y0 + k * 18
        cv2.rectangle(show_imgs, (x0, y - 10), (x0 + 14, y + 2), color_map[k], -1)
        cv2.putText(
            show_imgs, name, (x0 + 18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
            color_map[k], 1, cv2.LINE_AA)

    _, bev_h, bev_w = bev_map_np.shape
    fig, ax = plt.subplots(1, 2, figsize=(24, 12))
    bev_vis = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
    lane_clr = [255, 0, 0]
    road_clr = [0, 255, 0]
    crossing_clr = [0, 255, 255]
    bev_vis[bev_map_np[2] > 0.4] = tuple([int(0.6 * x) for x in lane_clr])
    bev_vis[bev_map_np[0] > 0.45] = tuple([int(0.6 * x) for x in road_clr])
    bev_vis[bev_map_np[1] > 0.5] = tuple([int(0.6 * x) for x in crossing_clr])
    bev_vis = np.flip(bev_vis, 0)
    bev_vis = np.flip(bev_vis, 1)
    ax[0].set_facecolor('black')
    ax[0].imshow(bev_vis, extent=[-bev_w / 2.0, bev_w / 2.0, 0, bev_h])
    ax[1].imshow(cv2.cvtColor(show_imgs, cv2.COLOR_BGR2RGB))

    mot_length = 3
    mot_width = 2
    ego_polygon = np.array(
        [[mot_length / 2, -mot_length / 2, -mot_length / 2, mot_length / 2,
          mot_length / 2],
         [mot_width / 2, mot_width / 2, -mot_width / 2, -mot_width / 2,
          mot_width / 2]]).T
    ego_polygon_vis = np.flip(ego_polygon, axis=1)
    ego_polygon_vis[..., 0] *= -1
    ax[0].plot(
        ego_polygon_vis[:, 0] / 0.5, ego_polygon_vis[:, 1] / 0.4, color='red')

    boxes_3d = result[0]['boxes_3d']
    labels_3d = result[0]['labels_3d']
    if len(boxes_3d.tensor) > 0:
        for mot_id in range(len(boxes_3d)):
            mot_polygon = boxes_3d.corners[mot_id, :, :2][::2].cpu().numpy()
            mot_polygon = np.array([
                mot_polygon[0], mot_polygon[1], mot_polygon[3],
                mot_polygon[2], mot_polygon[0]
            ])
            mot_polygon[..., 0] /= 0.5
            mot_polygon[..., 1] /= 0.4
            mot_polygon_vis = np.flip(mot_polygon, axis=1)
            mot_polygon_vis[..., 0] *= -1
            label_id = int(labels_3d[mot_id].item())
            bgr = color_map.get(label_id, (0, 0, 255))
            rgb = (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0)
            ax[0].plot(
                mot_polygon_vis[:, 0],
                mot_polygon_vis[:, 1],
                color=rgb,
                linestyle='-')

    ax[0].legend(
        handles=[
            Patch(color=(color_map[k][2] / 255.0, color_map[k][1] / 255.0,
                         color_map[k][0] / 255.0),
                  label=name)
            for k, name in enumerate(CLASS_NAMES)
        ],
        loc='upper right',
        fontsize=10,
        facecolor='black',
        edgecolor='white',
        labelcolor='white')

    ax[0].grid(True, color='0.35', alpha=0.5)
    ax[0].set_xlim(-bev_w / 2.0, bev_w / 2.0)
    ax[0].set_ylim(-10, bev_h)
    ax[0].axis('equal')
    ax[0].tick_params(colors='white')
    for spine in ax[0].spines.values():
        spine.set_color('white')
    ax[0].set_title('BEV', color='white')
    ax[1].grid(False)
    ax[1].set_title('Front')
    fig.tight_layout()
    fig.savefig(f"{save_path}/{i}.jpg")
    plt.close(fig)


def main():
    args = parse_args()

    if args.out is not None and not args.out.endswith(('.pkl', '.pickle')):
        raise ValueError('The output file must be a pkl file.')

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    cfg.model.pretrained = None
    samples_per_gpu = 1
    if isinstance(cfg.data.test, dict):
        cfg.data.test.test_mode = True
        samples_per_gpu = cfg.data.test.pop('samples_per_gpu', 1)
        if samples_per_gpu > 1:
            cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)
    elif isinstance(cfg.data.test, list):
        for ds_cfg in cfg.data.test:
            ds_cfg.test_mode = True
        samples_per_gpu = max(
            [ds_cfg.pop('samples_per_gpu', 1) for ds_cfg in cfg.data.test])
        if samples_per_gpu > 1:
            for ds_cfg in cfg.data.test:
                ds_cfg.pipeline = replace_ImageToTensor(ds_cfg.pipeline)

    # Init distributed env
    if args.launcher == 'none':
        distributed = False
        rank = 0
        world_size = 1
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        rank, world_size = get_dist_info()

    if args.seed is not None:
        set_random_seed(args.seed, deterministic=args.deterministic)

    # Build dataset and dataloader
    dataset = build_dataset(cfg.data.test)
    n_total = len(dataset)
    start_frame = max(0, min(args.start_frame, n_total))
    if args.max_frames is None:
        n_draw = args.debug_num
    elif args.max_frames < 0:
        n_draw = n_total - start_frame
    else:
        n_draw = args.max_frames
    end_frame = min(n_total, start_frame + max(0, n_draw))
    if start_frame != 0 or end_frame != n_total:
        from torch.utils.data import Subset
        dataset = Subset(dataset, list(range(start_frame, end_frame)))
    if rank == 0:
        print(f'Visualizing frames {start_frame} to {end_frame - 1} '
              f'({end_frame - start_frame} frames, dataset={n_total})')

    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=samples_per_gpu,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=distributed,
        shuffle=False)

    # Build model
    if args.vis:
        nms_thr = 0.0001
        try:
            cfg.model.test_cfg.nms_thr = nms_thr
        except Exception:
            cfg.test_cfg.nms_thr = nms_thr

    if args.extrinsic_noise > 0:
        for i in range(3):
            print('### test camera extrinsic robustness ###')
        cfg.model.extrinsic_noise = args.extrinsic_noise

    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    fp16_cfg = cfg.get('fp16', None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    if args.fuse_conv_bn:
        model = fuse_conv_bn(model)

    if distributed:
        model = MMDistributedDataParallel(
            model.cuda(),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False)
    else:
        model = MMDataParallel(model, device_ids=[0])

    # Create save dir (only rank 0)
    if rank == 0:
        os.makedirs(args.save_path, exist_ok=True)
    if distributed:
        dist.barrier()

    model.eval()

    # Each rank processes its own shard from the distributed sampler
    # The dataloader with dist=True uses DistributedSampler, so each rank
    # sees a disjoint subset. We track the global index via rank/world_size.
    n_vis = end_frame - start_frame
    show_iter = tqdm(enumerate(data_loader), disable=(rank != 0), total=len(data_loader))
    for local_i, data in show_iter:
        # global sample index: the distributed sampler interleaves by rank
        subset_i = local_i * world_size + rank
        if subset_i >= n_vis:
            break
        global_i = start_frame + subset_i

        with torch.no_grad():
            # Manually scatter DataContainers to GPU, bypassing DDP's forward
            # which does not call mmcv's scatter and leaves DataContainers unwrapped.
            device_id = torch.cuda.current_device()
            _, scatter_data = scatter_kwargs((), data, [device_id])
            scatter_data = scatter_data[0]
            result, bev_map, instance_map = model.module(
                return_loss=False, rescale=True, **scatter_data)

        # ego2cam for visualization — read from scatter_data (already on GPU as tensor)
        # Each element is [B, 4, 4]; take [0] to get the single-sample matrix.
        ego2cam_list = [ego2cam.cpu().numpy()[0].astype(np.float32)
                        for ego2cam in scatter_data['ego2cam']]
        scatter_data['ego2cam'] = ego2cam_list

        visualize_single(global_i, scatter_data, result, bev_map, instance_map, args.save_path)

    if distributed:
        dist.barrier()
    if rank == 0:
        print(f"Done. Results saved to {args.save_path}")


if __name__ == '__main__':
    main()
