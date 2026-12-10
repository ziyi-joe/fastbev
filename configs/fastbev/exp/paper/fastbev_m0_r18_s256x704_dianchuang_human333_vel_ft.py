# -*- coding: utf-8 -*-
"""Step 2 (Option A - Clean Velocity): FastBEV finetune with zero arch changes.

Zero model architecture / ONNX / inference-compute changes!
Clean velocity supervision strategy (verified by quantitative velocity audit):
  - qirui_train.lmdb (198.5k manual LiDAR GT, 0.05 m/s static residual):
      supervises 3D Box + Class + Lane + GOLD-STANDARD ego velocity.
  - qirui_train2.lmdb (201.5k prelabelv2):
      supervises 3D Box + Class + Lane; velocity masked out (NaN -> 0 grad).
  - dianchuang_human333_vel_train.pkl x6 (195k same-domain camera-only human GT):
      supervises 3D Box + Class + Lane; velocity masked out via
      ignore_velocity_versions=['beijing'] so 17.3% copied-box plateaus and
      20260923_000023 CAN speed bias (+4.5 m/s) NEVER poison the velocity head.
  - Decoupled bag-weighted velocity SmoothL1 loss (vel_loss_weight=0.5,
      vel_loss_beta=0.5, code_weight[7:9]=0.0) so velocity converges cleanly
      without perturbing FreeAnchor positive bag matching or 3D localization.
  - Temporal-consistent photometric / night / blur / JPEG augmentation.
"""
_base_ = ['./fastbev_m0_r18_s256x704_dianchuang_human333_ft.py']

human_train = '/data2/ziyi/fastbev_train_data/dianchuang_human333_vel_train.pkl'
human_val = '/data2/ziyi/fastbev_train_data/dianchuang_human333_vel_val.pkl'
human_repeat = 6

# Only load gold-standard manual LiDAR velocity sidecar (0.05 m/s floor)
qirui_vel_sidecars = [
    '/data2/ziyi/fastbev_train_data/qirui_train_vel_ego.pkl',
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
    dict(type='Collect3D', keys=['img', 'gt_bboxes_3d', 'gt_labels_3d',
                                 'bev_map', 'instance_map', 'version']),
]

model = dict(
    backbone=dict(
        norm_eval=True,
    ),
    bbox_head=dict(
        ignored_labels=None,
        vel_loss_weight=0.5,
        vel_loss_beta=0.5,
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
        ] + [human_train] * human_repeat,
        velocity_sidecars=qirui_vel_sidecars,
        mask_invalid_velocity=True,
        ignore_velocity_versions=['beijing'],
        filter_empty_gt=False,
        with_box2d=False,
    ),
    val=dict(
        ann_file=human_val,
        mask_invalid_velocity=True,
    ),
    test=dict(
        ann_file=human_val,
        mask_invalid_velocity=True,
    ),
)

optimizer = dict(
    type='AdamW2',
    lr=8e-5,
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
    min_lr=2e-6,
    by_epoch=False,
)

total_epochs = 6
checkpoint_config = dict(interval=1)
evaluation = dict(interval=99999999)
load_from = '/data2/ziyi/fastbev_work/1126_dc_human333_ft/epoch_2.pth'
resume_from = None
work_dir = '/data2/ziyi/fastbev_work/1128_step2_clean_vel'
