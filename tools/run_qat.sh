#!/usr/bin/env bash
# QAT finetune. Does not call tools/train.py.
set -euo pipefail
cd "$(dirname "$0")/.."
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev_qat

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python tools/train_qat.py \
    configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_qat.py \
    --work-dir ./work_dirs/qat_1020_tune \
    --gpus 1 \
    --no-validate
