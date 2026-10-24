#!/bin/bash
# Wait for Sparse4D 0908 and 0909 lane FT to free GPUs, then start FastBEV
# BEV-lane finetune. A hold file lets 0909 queue occupy the slot even before
# its train process exists, so this job cannot sneak in between.
set -euo pipefail
cd "$(dirname "$0")/.."

S4D_ROOT=/root/ziyi/Sparse4D
HOLD_FILE="${S4D_ROOT}/work_dirs/0909_s4d_lane/.hold_fastbev"
HOLD_FILE_V2="${S4D_ROOT}/work_dirs/0911_s4d_lane/.hold_fastbev"
HOLD_FILE_V3="${S4D_ROOT}/work_dirs/0912_s4d_lane/.hold_fastbev"
HOLD_FILE_V4="${S4D_ROOT}/work_dirs/0914_s4d_lane/.hold_fastbev"
HOLD_FILE_V5="${S4D_ROOT}/work_dirs/0915_s4d_lane/.hold_fastbev"
HOLD_FILE_V6="${S4D_ROOT}/work_dirs/0916_s4d_lane/.hold_fastbev"
HOLD_FILE_V7="${S4D_ROOT}/work_dirs/0917_s4d_lane/.hold_fastbev"
HOLD_FILE_V8="${S4D_ROOT}/work_dirs/0918_s4d_lane/.hold_fastbev"

source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

echo "============================================"
echo " Queue FastBEV BEV-lane after Sparse4D 0908/0909"
echo " Started: $(date)"
echo "============================================"

still_running() {
    if [ -f "${HOLD_FILE}" ] || [ -f "${HOLD_FILE_V2}" ] || [ -f "${HOLD_FILE_V3}" ] || [ -f "${HOLD_FILE_V4}" ] || [ -f "${HOLD_FILE_V5}" ] || [ -f "${HOLD_FILE_V6}" ] || [ -f "${HOLD_FILE_V7}" ] || [ -f "${HOLD_FILE_V8}" ]; then
        return 0
    fi
    pgrep -af 'work_dirs/0908_da_qirui8_beijing4_nv|work_dirs/0909_s4d_lane|work_dirs/0911_s4d_lane|work_dirs/0912_s4d_lane|work_dirs/0914_s4d_lane|work_dirs/0915_s4d_lane|work_dirs/0916_s4d_lane|work_dirs/0917_s4d_lane|work_dirs/0918_s4d_lane' \
        | grep -E 'tools/train.py|torch.distributed' \
        | grep -v -E 'pgrep|queue_train' >/dev/null
}

while still_running; do
    extra=""
    if [ -f "${HOLD_FILE}" ] || [ -f "${HOLD_FILE_V2}" ] || [ -f "${HOLD_FILE_V3}" ] || [ -f "${HOLD_FILE_V4}" ] || [ -f "${HOLD_FILE_V5}" ] || [ -f "${HOLD_FILE_V6}" ] || [ -f "${HOLD_FILE_V7}" ] || [ -f "${HOLD_FILE_V8}" ]; then
        extra=" hold_file=yes"
    fi
    echo "$(date '+%F %T') waiting: Sparse4D 0908/0909/0911/0912/0914/0915/0916/0917/0918 still occupying GPUs${extra}"
    sleep 60
done

echo "$(date '+%F %T') Sparse4D gone; waiting for GPU memory"

for i in $(seq 1 120); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    echo "$(date '+%F %T') GPU memory sum=${used} MiB"
    if [ "${used}" -lt 4000 ]; then
        break
    fi
    sleep 15
done
sleep 20

echo "$(date '+%F %T') starting BEV-lane train from 0607/epoch_30.pth"
exec bash tools/run_train_bev_lane.sh
