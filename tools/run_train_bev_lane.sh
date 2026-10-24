#!/bin/bash
# BEV-lane finetune from 0607. Usage: bash tools/run_train_bev_lane.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
PORT="${MASTER_PORT:-29541}"

torchrun --nproc_per_node=8 --master_port="${PORT}" tools/train.py \
    ./configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_bev_lane.py \
    --work-dir=./work_dirs/0909_bev_lane/ \
    --launcher="pytorch" \
    --gpus 8
