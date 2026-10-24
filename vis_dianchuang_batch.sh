#!/bin/bash
# 对 dianchuang 路测数据批量推理 + 反投可视化（标定验证）。
# 数据格式（后续 dianchuang 数据均为此格式）：
#   <DATA_ROOT>/sub_XXXX/{rgb,nv12}/dianchuang_infos.pkl + images/
# rgb 图像 704x256，nv12 图像 1920x1080；rgb/nv12 同段时间戳一一对应。
#
# pkl 内为 numpy2 pickle 且 data_path 为 Windows 路径时无需手动转换：
# 脚本通过 --ann-file + --image-root 交给 tools/vis_dianchuang.py，
# 其 load_pkl_compat 自动处理 numpy._core 兼容、remap_pkl_paths 按文件名
# 重映射图像路径并重新序列化为 numpy<2 原生 pkl。
#
# 检测后处理参数可在下方直接调整，无需改代码。

# ── 数据 / 输出 ─────────────────────────────────────────────
DATA_ROOT="/data1/xuliu/dianchuang0826"
# 留空 = 处理 DATA_ROOT 下所有 sub_* 段；也可显式列出，如 "sub_0001,sub_0002"
SEGMENTS=""
# 每段处理的子数据，逗号分隔，可只留一个
FORMATS="rgb,nv12"
# 输出根目录，每段输出 <OUTPUT_ROOT>/<segment>_<format>/
OUTPUT_ROOT="${DATA_ROOT}/vis"
# 重映射后 pkl 的工作目录（自动创建）
WORK_ROOT="/tmp/dianchuang_pkl_conv"

START_FRAME=0
MAX_FRAMES=-1
GPU=0

# ── 模型 ────────────────────────────────────────────────────
CONFIG="configs/fastbev/exp/paper/fastbev_m0_dianchuang_infer_v2.py"
CHECKPOINT="/root/ziyi/fastbev/work_dirs/0607/epoch_30.pth"

# ── NMS 配置 ────────────────────────────────────────────────
# use_scale_nms=True  : 逐类别 scale NMS（用下方 per-class 参数，抑制强，推荐）
# use_scale_nms=False : 普通 rotate NMS（只用 nms_thr，抑制弱，易出现重叠框）
USE_SCALE_NMS="True"
NMS_THR="0.2"          # 普通 rotate NMS IoU（仅 use_scale_nms=False 生效）
HEAD_SCORE_THR="0.4"   # 检测阈值（NMS 前过滤）
# per-class 参数，顺序固定：big_car, small_car, pedestrian, general_object
NMS_THR_LIST="0.05,0.1,0.1,0.1"
NMS_RADIUS_THR_LIST="4,12,1.0,1.0"
NMS_RESCALE_FACTOR="1.2,0.7,2.5,2.0"
NMS_TYPE_LIST="rotate,rotate,circle,circle"
EXCLUDE_CLASSES="general_object"
FOV_FRONT="120"        # FRONT   (2MP 广角) 水平 FOV
FOV_FRONT_30="30"      # FRONT_30 (8MP 长焦) 水平 FOV

# ── 组装段列表 ──────────────────────────────────────────────
if [ -z "$SEGMENTS" ]; then
    SEGMENTS=$(ls -d "${DATA_ROOT}"/sub_* 2>/dev/null | xargs -n1 basename | paste -sd, -)
    if [ -z "$SEGMENTS" ]; then
        echo "No sub_* segment dirs under ${DATA_ROOT}"; exit 1
    fi
fi

# ── 循环段 x 格式 ────────────────────────────────────────────
IFS=',' read -ra SEG_ARR <<< "$SEGMENTS"
IFS=',' read -ra FMT_ARR <<< "$FORMATS"

for seg in "${SEG_ARR[@]}"; do
    for fmt in "${FMT_ARR[@]}"; do
        pkl="${DATA_ROOT}/${seg}/${fmt}/dianchuang_infos.pkl"
        imgroot="${DATA_ROOT}/${seg}/${fmt}/images"
        if [ ! -f "$pkl" ]; then
            echo "SKIP ${seg}/${fmt}: missing $pkl"; continue
        fi
        if [ ! -d "$imgroot" ]; then
            echo "SKIP ${seg}/${fmt}: missing images dir $imgroot"; continue
        fi
        outdir="${OUTPUT_ROOT}/${seg}_${fmt}"
        workdir="${WORK_ROOT}/${seg}_${fmt}"
        echo "========================================================"
        echo "RUN ${seg}/${fmt} -> $outdir"
        echo "========================================================"
        CUDA_VISIBLE_DEVICES="$GPU" conda run -n fastbev python tools/vis_dianchuang.py \
            "$CONFIG" "$CHECKPOINT" \
            --ann-file "$pkl" \
            --image-root "$imgroot" \
            --work-dir "$workdir" \
            --output-dir "$outdir" \
            --start-frame "$START_FRAME" \
            --max-frames "$MAX_FRAMES" \
            --use-scale-nms "$USE_SCALE_NMS" \
            --nms-thr "$NMS_THR" \
            --head-score-thr "$HEAD_SCORE_THR" \
            --nms-thr-list "$NMS_THR_LIST" \
            --nms-radius-thr-list "$NMS_RADIUS_THR_LIST" \
            --nms-rescale-factor "$NMS_RESCALE_FACTOR" \
            --nms-type-list "$NMS_TYPE_LIST" \
            --exclude-classes "$EXCLUDE_CLASSES" \
            --fov-front "$FOV_FRONT" \
            --fov-front-30 "$FOV_FRONT_30"
        echo "DONE ${seg}/${fmt} exit=$?"
    done
done

echo "All runs finished."
