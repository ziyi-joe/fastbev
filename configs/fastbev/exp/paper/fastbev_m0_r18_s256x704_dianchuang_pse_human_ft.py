# -*- coding: utf-8 -*-
"""Qirui + Dianchuang human labels, incremental FastBEV finetune.

Human set is converted_pse/merged_training_data.pkl: 158 clips, 15800
frames. 8 clips (800 frames) are held out and never trained.
The old 1014 pseudo LMDB is not used. The remaining 15000 human frames
are repeated 8 times (120k) and mixed with Qirui (399960 frames), so
about 23% of each epoch is human-labeled Dianchuang. DC_REPEAT overrides.

Does not include the 1014 pseudo LMDB, so human boxes are not trained against
the old pseudo labels of the same clips.
"""
import os

_base_ = ['./fastbev_m0_r18_s256x704_dianchuang0828_ft.py']

dc_train = '/data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl'
dc_val = '/data1/ziyi/fastbev_train_data/dianchuang_pse_human_val.pkl'
dc_repeat = int(os.environ.get('DC_REPEAT', '8'))

# 1020 dropped general_object (label 3). This run supervises it again.
# Eval still leaves that class out of mAP.
model = dict(
    bbox_head=dict(ignored_labels=None),
)

data = dict(
    train=dict(
        ann_file=[
            '/data1/ziyi/qirui_train.lmdb',
            '/data1/ziyi/qirui_train2.lmdb',
        ] + [dc_train] * dc_repeat,
        filter_empty_gt=False,
        with_box2d=False,
    ),
    val=dict(ann_file=dc_val),
    test=dict(ann_file=dc_val),
)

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
total_epochs = 4
checkpoint_config = dict(interval=1)
evaluation = dict(interval=99999999)
load_from = '/root/ziyi/fastbev/work_dirs/1020/latest.pth'
resume_from = None
work_dir = './work_dirs/1115_dc_pse_human_ft'
