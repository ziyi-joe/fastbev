# -*- coding: utf-8 -*-
"""Qirui human labels + updated Dianchuang human labels.

332 clips in merged_training_data_333clips.pkl. The fixed 8-clip val set
is held out (sub_0342 is not in this update and is copied from the
previous val pkl). Human frames are repeated 4 times so they stay about
a quarter of each epoch, the same mix that 1115 used. Loads 1115 epoch_4.
"""
_base_ = ['./fastbev_m0_r18_s256x704_dianchuang_pse_human_ft.py']

human_train = '/data2/ziyi/fastbev_train_data/dianchuang_human333_train.pkl'
human_val = '/data2/ziyi/fastbev_train_data/dianchuang_human333_val.pkl'
human_repeat = 4

model = dict(
    bbox_head=dict(ignored_labels=None),
)

data = dict(
    train=dict(
        ann_file=[
            '/data1/ziyi/qirui_train.lmdb',
            '/data1/ziyi/qirui_train2.lmdb',
        ] + [human_train] * human_repeat,
        filter_empty_gt=False,
        with_box2d=False,
    ),
    val=dict(ann_file=human_val),
    test=dict(ann_file=human_val),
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
load_from = '/root/ziyi/fastbev/work_dirs/1115_dc_pse_human_ft/epoch_4.pth'
resume_from = None
work_dir = '/data2/ziyi/fastbev_work/1126_dc_human333_ft'
