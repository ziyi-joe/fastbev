#!/usr/bin/env bash
# 2000 random frames from the 1014 training LMDB.
# Model: work_dirs/1015_dc1014_ft/epoch_4.pth. No img_feat.npy.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export PYTHONUNBUFFERED=1
export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/train_lmdb_2000
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -u fyao/build_train_lmdb_pkl.py

python -u fyao/dump_quant.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang1014_ft.py \
  work_dirs/1015_dc1014_ft/epoch_4.pth \
  --cfg-options data.test.ann_file=/data_nas/fyao/dump_data/pkl/train_lmdb_2000.pkl \
  --max-frames 2000
