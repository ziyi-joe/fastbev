# -*- coding: utf-8 -*-
"""Inference config for two-camera dianchuang real-vehicle data (20260811)."""

# ── Inherit model architecture ──
_base_ = [
    './fastbev_m0_r18_s256x704_v128x128x4_c192_d2_f4_train.py'
]

# ── Data paths ──
data_root = '/root/ziyi/dianchuang_data/fastbev_format_20260819_164505/'

# ── Pipeline ──
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

data_config = {
    'src_size': (256, 704),
    'input_size': (256, 704),
    'test_input_size': (256, 704),
    'test_resize': 0.0,
    'test_rotate': 0.0,
    'test_flip': False,
    'pad': (0, 0, 0, 0),
    'pad_divisor': 32,
    'pad_color': (0, 0, 0),
}

file_client_args = dict(backend='disk')

point_cloud_range = [0, -25.6, -5, 100.0, 25.6, 3]
class_names = ['big_car', 'small_car', 'pedestrian', 'general_object']

test_pipeline = [
    dict(type='MultiViewPipeline', sequential=True, n_images=2, n_times=4, transforms=[
        dict(type='LoadImageFromFile', file_client_args=file_client_args)]),
    dict(type='LoadAnnotations3D', with_bbox=False, with_label=False, with_bev_seg=False),
    dict(type='PreparePnPInput', local_mode=False),
    dict(type='RandomAugImageMultiViewImage', data_config=data_config, is_train=False),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
    dict(type='Collect3D', keys=['img', 'vis_info', 'gt_bboxes_3d', 'gt_labels_3d',
                                 'ego_vel', 'ego2cam', 'intrinsic', 'bev_map']),
]

# ── Dataset ──
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    test=dict(
        type='NuScenesMultiView_Map_Dataset2',
        data_root=data_root,
        ann_file=data_root + 'dianchuang_infos.pkl',
        pipeline=test_pipeline,
        classes=class_names,
        modality=dict(use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=True),
        test_mode=True,
        with_box2d=False,
        box_type_3d='LiDAR',
        load_interval=1,
        sequential=True,
        n_times=4,
        speed_mode='abs_velo',
        max_interval=10,
        min_interval=0,
        fix_direction=True,
        test_adj='prev',
        test_adj_ids=[0, 1, 2],
        test_time_id=None,
    ),
)

# ── Model: NMS 配置 ──
# 启用训练时的 per-class scale NMS（nms_type_list / nms_thr_list 等从 base 继承），
# 该配置针对 4 个 dianchuang 类别调过：big_car rotate thr=0.05、small_car rotate thr=0.1、
# pedestrian/general_object circle radius=1.0m。相比 use_scale_nms=False + nms_thr=0.2 的
# 普通 rotate NMS 抑制力度大得多，可显著减少重叠框。
model = dict(
    test_cfg=dict(
        use_scale_nms=True,
        nms_thr=0.2,
    )
)

# ── Checkpoint ──
load_from = '/root/ziyi/fastbev/onnx_deploy_delivery/model/epoch_30.pth'
