#!/usr/bin/env bash
# Calibration dump for 1115_2d/3d ONNX.
# Model: pse_human config + work_dirs/1115_dc_pse_human_ft/epoch_4.pth
# Frames: first 400 of dianchuang_pse_human_train.pkl
# Does not write into qat_1020.
set -euo pipefail

cd /root/ziyi/fastbev
source /root/anaconda3/etc/profile.d/conda.sh
conda activate fastbev

export PYTHONUNBUFFERED=1
export DUMP_ID=0
export DUMP_DIR=/data_nas/fyao/dump_data/qat_1115
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python -u fyao/qat_dump.py \
  configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_pse_human_ft.py \
  work_dirs/1115_dc_pse_human_ft/epoch_4.pth \
  --cfg-options data.test.ann_file=/data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl \
  --max-frames 400

python - << 'PY'
import os
src = "/data_nas/fyao/dump_data/qat_1115"
dst = "/data_nas/fyao/dump_data/qat_1115_bst"
img_names = [
    "img_t0_front", "img_t0_front30",
    "img_t1_front", "img_t1_front30",
    "img_t2_front", "img_t2_front30",
    "img_t3_front", "img_t3_front30",
]
frames = sorted(
    (d for d in os.listdir(src) if d.isdigit()),
    key=lambda x: int(x),
)
if len(frames) != 400:
    raise SystemExit("expected 400 frame dirs, found %d" % len(frames))
img_dir = os.path.join(dst, "2d", "img")
os.makedirs(img_dir, exist_ok=True)
for k in range(4):
    os.makedirs(os.path.join(dst, "3d", "bev_feat%d" % k), exist_ok=True)
for frame in frames:
    fid = int(frame)
    folder = os.path.join(src, frame)
    for name in img_names:
        src_f = os.path.join(folder, name + ".npy")
        dst_f = os.path.join(img_dir, "%04d_%s.npy" % (fid, name))
        if not os.path.isfile(src_f):
            raise SystemExit("missing %s" % src_f)
        if os.path.lexists(dst_f):
            os.remove(dst_f)
        os.symlink(src_f, dst_f)
    for k in range(4):
        src_f = os.path.join(folder, "bev_feat%d.npy" % k)
        dst_f = os.path.join(dst, "3d", "bev_feat%d" % k, "%04d.npy" % fid)
        if not os.path.isfile(src_f):
            raise SystemExit("missing %s" % src_f)
        if os.path.lexists(dst_f):
            os.remove(dst_f)
        os.symlink(src_f, dst_f)
print("flattened %d frames -> %s" % (len(frames), dst))
PY
