# -*- coding: utf-8 -*-
"""Step 4 Stage 2: Clean Cooldown (100% Human + LiDAR GT, zero pseudo labels).

Drops all pseudo labels after Stage 1 semi-supervised domain adaptation and
fine-tunes 3 epochs on pure Qirui (gold LiDAR velocity) + Dianchuang 325 human
labels at low lr (2e-5 -> 1e-6) to eliminate any residual pseudo bias while
preserving the domain-generalization gains learned in Stage 1.
"""
import os

_base_ = ['./fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py']

# Include both gold manual velocity (qirui_train) and residual-gated prelabelv2
# velocity (qirui_train2, 2-3x more high-speed >=10 m/s vehicles, 0.94 deg yaw align).
data = dict(
    train=dict(
        velocity_sidecars=[
            '/data2/ziyi/fastbev_train_data/qirui_train_vel_ego.pkl',
            '/data2/ziyi/fastbev_train_data/qirui_train2_vel_ego_gated.pkl',
        ],
    ),
)

optimizer = dict(
    type='AdamW2',
    lr=2e-5,
    weight_decay=0.01,
    paramwise_cfg=dict(
        custom_keys={'backbone': dict(lr_mult=0.2, decay_mult=1.0)}
    ),
)
lr_config = dict(
    policy='poly',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.1,
    power=1.0,
    min_lr=1e-6,
    by_epoch=False,
)

total_epochs = 3
checkpoint_config = dict(interval=1)
evaluation = dict(interval=99999999)
load_from = os.environ.get(
    'STAGE1_BEST_CKPT',
    '/data2/ziyi/fastbev_work/1129_step4_stage1_pseudo_ignore/latest.pth',
)
resume_from = None
work_dir = '/data2/ziyi/fastbev_work/1129_step4_stage2_clean_cooldown'
