#!/usr/bin/env bash
# 100 clips x 10 consecutive frames from dianchuang_pse_human_train.pkl.
# Model: work_dirs/1115_dc_pse_human_ft/epoch_4.pth. No img_feat.npy.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export PYTHONUNBUFFERED=1
export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/1115_100x10
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -u fyao/build_1115_100x10_pkl.py

python -u fyao/dump_quant.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_pse_human_ft.py \
  work_dirs/1115_dc_pse_human_ft/epoch_4.pth \
  --cfg-options data.test.ann_file=/data_nas/fyao/dump_data/pkl/1115_100x10.pkl \
  --max-frames 1000
