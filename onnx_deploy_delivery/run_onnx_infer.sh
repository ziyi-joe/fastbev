#!/bin/bash
# ONNX 部署推理。在 fastbev 环境里、本目录下执行。
# 用法:
#   ./run_onnx_infer.sh DATA_DIR [SAVE_DIR] [额外参数...]
# 10Hz 数据（如 0928 dump）加:
#   --infer-config tools/infer_config_10hz.yaml
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
if [ $# -lt 1 ]; then
  echo "usage: $0 DATA_DIR [SAVE_DIR] [extra args...]" >&2
  exit 1
fi
DATA_DIR="$1"
SAVE_DIR="${2:-$ROOT/work_dirs/viz}"
if [ $# -ge 2 ]; then
  shift 2
else
  shift
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python tools/onnx_infer_deploy.py \
  configs/fastbev_m0_dianchuang_infer_v2.py \
  "$SAVE_DIR" \
  --data-dir "$DATA_DIR" \
  --calib-dir "$ROOT/calib" \
  --infer-config "$ROOT/tools/infer_config_dianchuang.yaml" \
  "$@"
