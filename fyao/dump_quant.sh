#!/usr/bin/env bash
# 500 subs x 4 frames from 20260921-20260928, epoch_4 of 1015_dc1014_ft.
# Does not write img_feat.npy. Progress bars go to stderr.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export PYTHONUNBUFFERED=1
export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/quant_2000
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -u fyao/build_quant_pkl.py

python -u fyao/dump_quant.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang1014_ft.py \
  work_dirs/1020/epoch_6.pth \
  --cfg-options data.test.ann_file=/data_nas/fyao/dump_data/pkl/quant_2000.pkl \
  --max-frames 2000
