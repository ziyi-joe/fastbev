# -*- coding: utf-8 -*-
"""Step 4 Stage 1: Clean GT + Offline-Refined Pseudo-GT with FreeAnchor Ignore-Mask.

Zero model architecture / ONNX / inference-compute changes!
Uses the Step 3 offline MOT+RTS dual-threshold refined pseudo-GT pkl:
  - High-confidence track-confirmed boxes -> positive_bag_loss weighted by
    calibrated reliability score (use_gt_score_weight=True).
  - Gray-zone detections [low_thr, high_thr) -> gt_bboxes_ignore_3d masked out
    of negative_bag_loss (ignore_radius_m=2.0) so missed positives are NEVER
    punished as background!
  - Far-range blind zone (x >= 60m) on pseudo frames -> masked out of
    negative_bag_loss (pseudo_ignore_x_min=60.0) to prevent 60-100m collapse.
  - Gold LiDAR velocity from qirui_train.lmdb (weight 1.0) + gentle RTS pseudo
    velocity (pseudo_vel_weight=0.3); camera-only DC human velocity stays masked.

Note: Run Stage 2 clean cooldown right after Stage 1 to wash out residual pseudo bias!
"""
import os

_base_ = ['./fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py']

human_train = '/data2/ziyi/fastbev_train_data/dianchuang_human333_vel_train.pkl'
human_val = '/data2/ziyi/fastbev_train_data/dianchuang_human333_vel_val.pkl'
pseudo_train = os.environ.get(
    'PSEUDO_TRAIN',
    '/data2/ziyi/fastbev_train_data/dianchuang_1014_refined_dual_pseudo.pkl',
)
qirui_consensus_train = os.environ.get(
    'QIRUI_CONSENSUS_TRAIN',
    '/data2/ziyi/fastbev_train_data/qirui_prelabel1_consensus_hardvel.pkl',
)
human_repeat = int(os.environ.get('DC_REPEAT', '6'))

extra_train_files = [pseudo_train]
if qirui_consensus_train and os.path.isfile(qirui_consensus_train):
    extra_train_files.append(qirui_consensus_train)

qirui_vel_sidecars = [
    '/data2/ziyi/fastbev_train_data/qirui_train_vel_ego.pkl',
    '/data2/ziyi/fastbev_train_data/qirui_train2_vel_ego_gated.pkl',
]

point_cloud_range = [0, -25.6, -5, 100.0, 25.6, 3]
class_names = ['big_car', 'small_car', 'pedestrian', 'general_object']
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
data_config = {
    'src_size': (256, 704),
    'input_size': (256, 704),
    'resize': (0.0, 0.11),
    'crop': (-0.05, 0.05),
    'rot': (-5.4, 5.4),
    'flip': True,
    'test_input_size': (256, 704),
    'test_resize': 0.0,
    'test_rotate': 0.0,
    'test_flip': False,
    'pad': (0, 0, 0, 0),
    'pad_divisor': 32,
    'pad_color': (0, 0, 0),
}
file_client_args = dict(backend='disk')
n_time = 4
seq = True

train_pipeline = [
    dict(type='MultiViewPipeline', sequential=seq, n_images=2, n_times=n_time,
         transforms=[dict(type='LoadImageFromFile', file_client_args=file_client_args)]),
    dict(type='LoadAnnotations3D', with_bbox=False, with_label=False, with_bev_seg=False),
    dict(type='LoadPointsFromFile', dummy=True, coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='PreparePnPInput', local_mode=False),
    dict(type='RandomAugImageMultiViewImage', data_config=data_config),
    dict(
        type='PhotoMetricSensorAugMultiViewImage',
        color_prob=0.6,
        brightness_delta=24.0,
        contrast_range=(0.7, 1.3),
        saturation_range=(0.7, 1.3),
        night_prob=0.25,
        night_scale_range=(0.35, 0.75),
        night_gamma_range=(0.8, 1.25),
        noise_sigma_range=(2.0, 8.0),
        jpeg_prob=0.30,
        jpeg_quality_range=(55, 92),
        blur_prob=0.15,
    ),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect3D',
        keys=[
            'img', 'gt_bboxes_3d', 'gt_labels_3d',
            'gt_bboxes_ignore_3d', 'gt_score_weights', 'is_pseudo',
            'bev_map', 'instance_map', 'version',
        ],
    ),
]

model = dict(
    backbone=dict(norm_eval=True),
    bbox_head=dict(
        ignored_labels=None,
        vel_loss_weight=0.5,
        vel_loss_beta=0.5,
        use_gt_score_weight=True,
        ignore_radius_m=2.0,
        pseudo_ignore_x_min=60.0,
        # Only Layer-2 Qirui dual-source consensus frames carry allow_velocity_supervision=True;
        # Dianchuang human & pseudo frames stay velocity-masked via ignore_velocity_versions=['beijing'].
        pseudo_vel_weight=0.8,
    ),
    train_cfg=dict(
        code_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
    ),
)

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=12,
    train=dict(
        pipeline=train_pipeline,
        ann_file=[
            '/data1/ziyi/qirui_train.lmdb',
            '/data1/ziyi/qirui_train2.lmdb',
        ] + [human_train] * human_repeat + extra_train_files,
        velocity_sidecars=qirui_vel_sidecars,
        mask_invalid_velocity=True,
        # Mask noisy camera-only DC human velocity while keeping pseudo RTS
        # velocity only where gt_velocity_valid=True (handled per-frame).
        # Set ignore_velocity_versions=['beijing'] if you prefer 100% Qirui-only vel.
        ignore_velocity_versions=['beijing'],
        filter_empty_gt=False,
        with_box2d=False,
    ),
    val=dict(ann_file=human_val, mask_invalid_velocity=True),
    test=dict(ann_file=human_val, mask_invalid_velocity=True),
)

optimizer = dict(
    type='AdamW2',
    lr=6e-5,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys={'backbone': dict(lr_mult=0.25, decay_mult=1.0)}
    ),
)
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.1,
    power=1.0,
    min_lr=5e-6,
    by_epoch=False,
)

total_epochs = 4
checkpoint_config = dict(interval=1)
evaluation = dict(interval=99999999)
load_from = os.environ.get(
    'STEP4_INIT_CKPT',
    '/data2/ziyi/fastbev_work/1128_step2_clean_vel/latest.pth',
)
resume_from = None
work_dir = '/data2/ziyi/fastbev_work/1129_step4_stage1_pseudo_ignore'
