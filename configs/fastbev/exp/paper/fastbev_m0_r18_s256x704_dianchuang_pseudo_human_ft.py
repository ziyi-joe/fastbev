# -*- coding: utf-8 -*-
"""Qirui GT + Dianchuang human + Dianchuang pseudo, FastBEV finetune.

Val is the fixed 8 human clips and is not in either Dianchuang train file.
Pseudo is the 1014 corpus with those 158 human clips removed (1839 clips).
Human frames are repeated 12 times so clean labels stay about a quarter of
each epoch, matching the 1115 mix, while pseudo adds the same amount of
same-domain data. Loads 1115 epoch_4, the best checkpoint of that run.

Counts at DC_REPEAT=12:
  qirui 399960, human 15000x12=180000, pseudo 183793.
"""
import os

_base_ = ['./fastbev_m0_r18_s256x704_dianchuang_pse_human_ft.py']

human_train = '/data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl'
human_val = '/data1/ziyi/fastbev_train_data/dianchuang_pse_human_val.pkl'
pseudo_train = '/data_nas/ziyi/dianchuang_data/fastbev_dianchuang_1014_unlabeled_147375.pkl'
human_repeat = int(os.environ.get('DC_REPEAT', '12'))

model = dict(
    bbox_head=dict(ignored_labels=None),
)

data = dict(
    train=dict(
        ann_file=[
            '/data1/ziyi/qirui_train.lmdb',
            '/data1/ziyi/qirui_train2.lmdb',
        ] + [human_train] * human_repeat + [pseudo_train],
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
total_epochs = 8
checkpoint_config = dict(interval=1)
evaluation = dict(interval=99999999)
load_from = '/root/ziyi/fastbev/work_dirs/1115_dc_pse_human_ft/epoch_4.pth'
resume_from = None
work_dir = '/data2/ziyi/fastbev_work/1120_dc_pseudo_human_ft'
