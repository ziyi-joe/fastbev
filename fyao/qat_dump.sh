#!/usr/bin/env bash
# Calibration dump for the ONNX pair exported by export_onnx.sh:
#   config     configs/.../fastbev_m0_r18_s256x704_dianchuang0828_ft.py
#   checkpoint work_dirs/1020/epoch_6.pth
#
# 500 clips x 4 frames, dates 20260921-20260928. Per frame directory:
#   img_t{0..3}_{front,front30}.npy   2D ONNX input, (1, 3, 256, 704)
#   bev_feat{0..3}.npy                3D ONNX inputs, (1, 256, 200, 128)
# See qat_inputs.json written into DUMP_DIR.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export PYTHONUNBUFFERED=1
export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/qat_1020
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# python -u fyao/build_quant_pkl.py

python -u fyao/qat_dump.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \
  work_dirs/1020/epoch_6.pth \
  --cfg-options data.test.ann_file=/data_nas/fyao/dump_data/pkl/quant_2000.pkl \
  --max-frames 400
