#!/usr/bin/env bash
# Dump sub_0012 again, and also save the current-frame telephoto view.
# Wide files stay img.npy / img_feat.npy. Tele files are img_long.npy / img_feat_long.npy.
# Frame folders: $DUMP_DIR/<id>/ . pkl and sample_ids stay under the sibling pkl/ dir.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/sub_0012
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python fyao/dump_data_long.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \
  work_dirs/0921/epoch_4.pth \
  --cfg-options data.test.ann_file=/data_nas/fyao/dump_data/pkl/sub_0012.pkl \
  --max-frames 100
