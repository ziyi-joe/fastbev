# -*- coding: utf-8 -*-
"""Qirui + Dianchuang0828 pseudo-GT finetune of FastBEV r18 256x704.

Inherits the paper train config. Mixes Qirui LMDB with Sparse4D pseudo labels
on dianchuang rgb (704x256, 10 Hz). Loads from work_dirs/0921/epoch_4.pth.

DC is ~2.4k frames vs ~400k Qirui; repeat the DC pkl so target-domain samples
are a non-trivial fraction of each epoch (override with env DC_REPEAT).
"""
import os

_base_ = ['./fastbev_m0_r18_s256x704_v128x128x4_c192_d2_f4_train.py']

dc_train = '/data_nas/ziyi/dianchuang_data/fastbev_train_1014/1014_dianchuang_data.lmdb'  # 80600, with lanes
dc_val = '/data1/ziyi/dianchuang_data/fastbev_test.pkl'
dc_repeat = int(os.environ.get('DC_REPEAT', '1'))

point_cloud_range = [0, -25.6, -5, 100.0, 25.6, 3]
class_names = ['big_car', 'small_car', 'pedestrian', 'general_object']
local_mode = eval(os.environ.get('LOCAL_MODE', 'False'))
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# Native 256x704: do not sample scale < 1.0 (would shrink below the crop
# window). Crop jitter is also clamped to the extra pixels from resize.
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

# Re-declare pipelines so data_config / n_images=2 apply (lists are not merged).
train_pipeline = [
    dict(type='MultiViewPipeline', sequential=seq, n_images=2, n_times=n_time,
         transforms=[dict(type='LoadImageFromFile', file_client_args=file_client_args)]),
    dict(type='LoadAnnotations3D', with_bbox=False, with_label=False, with_bev_seg=False),
    dict(type='LoadPointsFromFile', dummy=True, coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='PreparePnPInput', local_mode=local_mode),
    dict(type='RandomAugImageMultiViewImage', data_config=data_config),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img', 'gt_bboxes_3d', 'gt_labels_3d',
                                 'bev_map', 'instance_map', 'version']),
]
test_pipeline = [
    dict(type='MultiViewPipeline', sequential=seq, n_images=2, n_times=n_time,
         transforms=[dict(type='LoadImageFromFile', file_client_args=file_client_args)]),
    dict(type='LoadAnnotations3D', with_bbox=False, with_label=False, with_bev_seg=False),
    dict(type='PreparePnPInput', local_mode=local_mode),
    dict(type='RandomAugImageMultiViewImage', data_config=data_config, is_train=False),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='KittiSetOrigin', point_cloud_range=point_cloud_range),
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),
    dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
    dict(type='Collect3D', keys=['img', 'vis_info', 'gt_bboxes_3d', 'gt_labels_3d',
                                 'ego_vel', 'ego2cam', 'intrinsic', 'bev_map']),
]

data = dict(
    train=dict(
        pipeline=train_pipeline,
        # ann_file=[
        #     '/data1/ziyi/qirui_train.lmdb',
        #     '/data1/ziyi/qirui_train2.lmdb',
        # ] + [dc_train] * dc_repeat,
        ann_file = dc_train,
        filter_empty_gt=False,
        with_box2d=False,
    ),
    val=dict(
        pipeline=test_pipeline,
        ann_file=dc_val,
        with_box2d=False,
        test_adj_ids=[0, 1, 2],
    ),
    test=dict(
        pipeline=test_pipeline,
        ann_file=dc_val,
        with_box2d=False,
        test_adj_ids=[0, 1, 2],
    ),
)

# Keep general_object (label 3) in the head, but drop every GT box of that
# class and do not train its classification channel.
# The 3D graph's last ReLU is neck_3d/model.5, not bbox_head.convs
# (num_convs=0). Replace that ReLU with clamp(-2, 2).
model = dict(
    neck_3d=dict(act_clip=2.0),
    bbox_head=dict(ignored_labels=[3]),
)

# Second-stage finetune from 0921/epoch_4.
# That run already decayed 1e-4 -> 5e-6 over 4 epochs: detection loss flattened,
# lane_emb was still falling, and the lr was on the floor. load_from (not
# resume) restarts poly at a lower base so it does not jump back toward 1e-4.
optimizer = dict(lr=2e-5)
lr_config = dict(
    policy='poly',
    warmup=None,
    warmup_iters=200,
    warmup_ratio=1e-5,
    power=1.0,
    min_lr=1e-6,
    by_epoch=False,
)
total_epochs = 6
checkpoint_config = dict(interval=1)
# Val is Sparse4D pseudo-GT (no nuScenes eval protocol). Skip during train.
evaluation = dict(interval=99999999)
load_from = '/root/ziyi/fastbev/work_dirs/1018/epoch_6.pth'
resume_from = None
work_dir = './work_dirs/1020'
