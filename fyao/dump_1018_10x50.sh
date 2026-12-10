#!/usr/bin/env bash
# 10 clips x 50 consecutive frames from the 1014 training LMDB.
# Model: work_dirs/1018/epoch_6.pth. No img_feat.npy.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export PYTHONUNBUFFERED=1
export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/1018_10x50
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -u fyao/build_1018_10x50_pkl.py

python -u fyao/dump_quant.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \
  work_dirs/1018/epoch_6.pth \
  --cfg-options data.test.ann_file=/data_nas/fyao/dump_data/pkl/1018_10x50.pkl \
  --max-frames 500
