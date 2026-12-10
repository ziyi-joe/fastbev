#!/usr/bin/env bash
set -euo pipefail

cd /root/ziyi/fastbev
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
PY=/root/anaconda3/envs/fastbev/bin/python
TORCHRUN=/root/anaconda3/envs/fastbev/bin/torchrun
CFG=./configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py
WORKDIR=/data2/ziyi/fastbev_work/1128_step2_clean_vel

mkdir -p "$WORKDIR/eval"

echo "=== [Step 2 Option A - Clean Velocity] Starting 8-GPU FastBEV training at $(date) ==="
"$TORCHRUN" --nproc_per_node=8 --master_port=29537 tools/train.py \
    "$CFG" \
    --work-dir="$WORKDIR" \
    --launcher="pytorch" \
    --gpus 8 2>&1 | tee "$WORKDIR/train.log"

echo "=== [Step 2] Training finished at $(date). Running 4D eval on Dianchuang 8-clip + Qirui Gold LiDAR val ==="
pids=()
for ep in 1 2 3 4 5 6; do
    ckpt="$WORKDIR/epoch_${ep}.pth"
    if [ -f "$ckpt" ]; then
        gpu=$((ep - 1))
        (
            "$PY" tools/eval_dianchuang_metrics.py "$ckpt" \
                --cfg "$CFG" \
                --ignore-vel-prefix 20260923_000023 \
                --gpu "$gpu" \
                --out "$WORKDIR/eval/dc_epoch_${ep}_4d.json" \
                > "$WORKDIR/eval/dc_epoch_${ep}_4d.log" 2>&1
            "$PY" tools/eval_dianchuang_metrics.py "$ckpt" \
                --cfg "$CFG" \
                --ann /data1/ziyi/qirui_test.lmdb \
                --vel-sidecar /data2/ziyi/fastbev_train_data/qirui_test_vel_ego.pkl \
                --gpu "$gpu" \
                --out "$WORKDIR/eval/qirui_epoch_${ep}_4d.json" \
                > "$WORKDIR/eval/qirui_epoch_${ep}_4d.log" 2>&1
        ) &
        pids+=($!)
    fi
done

for pid in "${pids[@]}"; do
    wait "$pid"
done

echo "=== [Step 2] Dual-Benchmark 4D Evaluation Summary ==="
"$PY" -c "
import glob, json, os
for title, pat in [
    ('Dianchuang 8-clip Human Val (AVE excl. 20260923_000023 biased CAN)', '$WORKDIR/eval/dc_epoch_*_4d.json'),
    ('Qirui Gold LiDAR Val (qirui_test.lmdb, 0.05 m/s GT precision)',      '$WORKDIR/eval/qirui_epoch_*_4d.json'),
]:
    print('--- ' + title + ' ---')
    for p in sorted(glob.glob(pat)):
        d = json.load(open(p))
        pc = d['per_class']
        lo = d['localization']['overall']
        vo = d['velocity']['overall']
        r0 = d['by_range']['0-30m']['mAP']
        r1 = d['by_range']['30-60m']['mAP']
        r2 = d['by_range']['60-100m']['mAP']
        print(f\"{os.path.basename(p):24s} mAP={d['mAP']:.4f} (sc={pc['small_car']['AP']:.4f} bc={pc['big_car']['AP']:.4f} ped={pc['pedestrian']['AP']:.4f}) | 0-30={r0:.4f} 30-60={r1:.4f} 60-100={r2:.4f} | ATE={lo['ATE']:.3f}m(dx={lo['ATE_x']:.3f}) | AVE={vo['AVE']:.3f}m/s spd_RMSE={vo['speed_RMSE']:.3f}\")
" | tee "$WORKDIR/eval/summary.txt"
echo "=== [Step 2 Option A] All done at $(date) ==="
