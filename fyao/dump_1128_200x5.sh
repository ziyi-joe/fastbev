#!/usr/bin/env bash
# 200 clips x 5 consecutive frames from the 1128 step2 training mix.
# Model: 1128_step2_clean_vel/epoch_3.pth. No img_feat.npy.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export PYTHONUNBUFFERED=1
export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/1128_200x5
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -u fyao/build_1128_200x5_pkl.py

python -u fyao/dump_quant.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py \
  /data2/ziyi/fastbev_work/1128_step2_clean_vel/epoch_3.pth \
  --cfg-options data.test.ann_file=/data_nas/fyao/dump_data/pkl/1128_200x5.pkl \
  --max-frames 1000