#!/usr/bin/env bash
# Layer 2 (Qirui Prelabel1 Dual-Source Consensus Hard-Velocity Mining) + Step 4:
#   0. Wait if CPU pre-selection tmux `layer2_preselect` is still running
#   1. Layer 2: Infer pre-selected ~80k high-speed/cut-in Qirui prelabel1 clips
#      using freshly trained Step 3 1080p Teacher A -> cross-verify consensus vs
#      native prelabel -> /data2/ziyi/fastbev_train_data/qirui_prelabel1_consensus_hardvel.pkl
#   2. Step 4 Stage 1: Qirui manual (gold vel) + Qirui train2 (gated vel) +
#      Qirui prelabel1 consensus hard-vel + DC 325 human + DC 1014 refined pseudo
#      (with FreeAnchor Dual-Threshold Ignore-Mask + Far-Range Mask + Score Weighting)
#   3. Step 4 Stage 2: Clean Cooldown (100% Qirui manual + train2 gated + DC 325 human, 3 ep)
#   4. Auto-evaluate every epoch on BOTH Dianchuang 8-clip val & Qirui Gold LiDAR val!
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
PY_FB=/root/anaconda3/envs/fastbev/bin/python
TORCHRUN_FB=/root/anaconda3/envs/fastbev/bin/torchrun
PY_S4D=/root/anaconda3/envs/streampetr/bin/python

# ── Layer 2: Qirui Prelabel1 Dual-Source Consensus Hard-Velocity Mining ──
HARDVEL_S4D=/data2/ziyi/sparse4d_data/qirui_prelabel1_hardvel_s4d.pkl
S4D_R50_CFG=projects/configs/sparse4dv3_temporal_r50_dc325_vel_1080p.py
S4D_R50_CKPT=/data2/ziyi/sparse4d_work/1128_step3_s4d_r50_dc325_vel/latest.pth
HARDVEL_TEA_OUT=/data2/ziyi/sparse4d_work/qirui_prelabel1_hardvel_r50_raw014.pkl
HARDVEL_WORK=/data2/ziyi/sparse4d_work/qirui_prelabel1_hardvel_work
QIRUI_CONSENSUS_OUT=/data2/ziyi/fastbev_train_data/qirui_prelabel1_consensus_hardvel.pkl

while tmux has-session -t layer2_preselect 2>/dev/null; do
    echo "  [$(date '+%F %T')] Waiting for layer2_preselect CPU job to finish..."
    sleep 30
done

if [ -f "$HARDVEL_S4D" ] && [ -f "$S4D_R50_CKPT" ] && [ ! -f "$QIRUI_CONSENSUS_OUT" ]; then
    echo "=== [Layer 2.1] Running 8-GPU Step 3 Teacher A inference on high-speed Qirui prelabel1 at $(date) ==="
    (
        cd /root/ziyi/Sparse4D
        export PATH="/root/anaconda3/envs/streampetr/bin:$PATH"
        export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
        "$PY_S4D" tools/label_dianchuang_data.py \
            --gpus 8 \
            --port 29755 \
            --config "$S4D_R50_CFG" \
            --ckpt "$S4D_R50_CKPT" \
            --ann-file "$HARDVEL_S4D" \
            --work-root "$HARDVEL_WORK" \
            --out "$HARDVEL_TEA_OUT" \
            --score-thr 0.14 \
            --fp16 2>&1 | tee /data2/ziyi/sparse4d_work/layer2_infer.log

        echo "=== [Layer 2.2] Running Dual-Source Consensus + RTS Smoother at $(date) ==="
        "$PY_S4D" tools/mine_qirui_consensus_vel.py \
            --prelabel "$HARDVEL_S4D" \
            --teacher "$HARDVEL_TEA_OUT" \
            --out "$QIRUI_CONSENSUS_OUT" \
            --dist-thr 1.5 \
            --vel-diff-thr 1.5 \
            --min-hard-events-per-clip 5 2>&1 | tee /data2/ziyi/sparse4d_work/layer2_mine.log

        # Clean up temporary inference shards to keep /data2 disk lean
        rm -rf "$HARDVEL_WORK" "$HARDVEL_TEA_OUT"
    )
    echo "=== [Layer 2] Complete at $(date) -> $QIRUI_CONSENSUS_OUT ==="
elif [ -f "$QIRUI_CONSENSUS_OUT" ]; then
    echo "=== [Layer 2] Reusing existing $QIRUI_CONSENSUS_OUT ==="
else
    echo "=== [Layer 2] Skipped (missing $HARDVEL_S4D or $S4D_R50_CKPT) ==="
fi

# ── Step 4: Two-Stage FastBEV Training & Dual-Benchmark 4D Evaluation ──
cd /root/ziyi/fastbev
export QIRUI_CONSENSUS_TRAIN="$QIRUI_CONSENSUS_OUT"

CFG_S1=./configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_step4_stage1_pseudo_ignore.py
WORK_S1=/data2/ziyi/fastbev_work/1129_step4_stage1_pseudo_ignore

CFG_S2=./configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_step4_stage2_clean_cooldown.py
WORK_S2=/data2/ziyi/fastbev_work/1129_step4_stage2_clean_cooldown

mkdir -p "$WORK_S1/eval" "$WORK_S2/eval"

eval_dir() {
    local cfg="$1"
    local work="$2"
    local max_ep="$3"
    local pids=()
    for ep in $(seq 1 "$max_ep"); do
        ckpt="$work/epoch_${ep}.pth"
        if [ -f "$ckpt" ]; then
            gpu=$((ep - 1))
            (
                "$PY_FB" tools/eval_dianchuang_metrics.py "$ckpt" \
                    --cfg "$cfg" \
                    --ignore-vel-prefix 20260923_000023 \
                    --gpu "$gpu" \
                    --out "$work/eval/dc_epoch_${ep}_4d.json" \
                    > "$work/eval/dc_epoch_${ep}_4d.log" 2>&1
                "$PY_FB" tools/eval_dianchuang_metrics.py "$ckpt" \
                    --cfg "$cfg" \
                    --ann /data1/ziyi/qirui_test.lmdb \
                    --vel-sidecar /data2/ziyi/fastbev_train_data/qirui_test_vel_ego.pkl \
                    --gpu "$gpu" \
                    --out "$work/eval/qirui_epoch_${ep}_4d.json" \
                    > "$work/eval/qirui_epoch_${ep}_4d.log" 2>&1
            ) &
            pids+=($!)
        fi
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    "$PY_FB" -c "
import glob, json, os
for title, pat in [
    ('Dianchuang 8-clip Human Val', '$work/eval/dc_epoch_*_4d.json'),
    ('Qirui Gold LiDAR Val',        '$work/eval/qirui_epoch_*_4d.json'),
]:
    print('--- ' + title + ' ---')
    for p in sorted(glob.glob(pat)):
        d = json.load(open(p))
        pc = d['per_class']; lo = d['localization']['overall']; vo = d['velocity']['overall']
        r0 = d['by_range']['0-30m']['mAP']; r1 = d['by_range']['30-60m']['mAP']; r2 = d['by_range']['60-100m']['mAP']
        print(f\"{os.path.basename(p):24s} mAP={d['mAP']:.4f} (sc={pc['small_car']['AP']:.4f} bc={pc['big_car']['AP']:.4f} ped={pc['pedestrian']['AP']:.4f}) | 0-30={r0:.4f} 30-60={r1:.4f} 60-100={r2:.4f} | ATE={lo['ATE']:.3f}m(dx={lo['ATE_x']:.3f}) | AVE={vo['AVE']:.3f}m/s spd_RMSE={vo['speed_RMSE']:.3f}\")
" | tee "$work/eval/summary.txt"
}

echo "=== [Step 4 Stage 1] Starting 8-GPU FastBEV Pseudo+Ignore-Mask+Layer2 training at $(date) ==="
"$TORCHRUN_FB" --nproc_per_node=8 --master_port=29541 tools/train.py \
    "$CFG_S1" --work-dir="$WORK_S1" --launcher="pytorch" --gpus 8 \
    2>&1 | tee "$WORK_S1/train.log"

echo "=== [Step 4 Stage 1] Evaluating epochs 1..4 ==="
eval_dir "$CFG_S1" "$WORK_S1" 4

BEST_S1=$("$PY_FB" -c "
import glob, json
best_m, best_c = -1.0, '$WORK_S1/latest.pth'
for p in sorted(glob.glob('$WORK_S1/eval/dc_epoch_*_4d.json')):
    d = json.load(open(p))
    if d['mAP'] > best_m:
        best_m = d['mAP']; best_c = d['ckpt']
print(best_c)
")
echo "=== [Step 4 Stage 2] Best Stage 1 ckpt: $BEST_S1. Starting Clean Cooldown at $(date) ==="
export STAGE1_BEST_CKPT="$BEST_S1"
"$TORCHRUN_FB" --nproc_per_node=8 --master_port=29542 tools/train.py \
    "$CFG_S2" --work-dir="$WORK_S2" --launcher="pytorch" --gpus 8 \
    2>&1 | tee "$WORK_S2/train.log"

echo "=== [Step 4 Stage 2] Evaluating epochs 1..3 ==="
eval_dir "$CFG_S2" "$WORK_S2" 3

echo "=== [Layer 2 + Step 4] ALL DONE at $(date) ==="
