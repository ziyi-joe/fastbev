#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export DC_REPEAT="${DC_REPEAT:-8}"

torchrun --nproc_per_node=8 --master_port="${MASTER_PORT:-29531}" tools/train.py \
    ./configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \
    --work-dir=./work_dirs/0921/ \
    --launcher="pytorch" \
    --gpus 8
