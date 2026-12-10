export LOCAL_MODE=False
export BATCH_SIZE=1
# bash draw_pred_dist.sh [NUM_GPUS] [CONFIG] [CHECKPOINT] [SAVE_PATH] [START_FRAME] [MAX_FRAMES]
# MAX_FRAMES=-1 visualizes all remaining frames from START_FRAME.
NUM_GPUS=${1:-4}
CONFIG=${2:-/root/ziyi/fastbev/configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py}
CHECKPOINT=${3:-/root/ziyi/fastbev/work_dirs/0921/epoch_4.pth}
SAVE_PATH=${4:-work_dirs/0921/4_vis_w_kalman}
START_FRAME=${5:-102}
MAX_FRAMES=${6:-900}

torchrun --nproc_per_node=${NUM_GPUS} --master_port=10293 tools/draw_pred_dist.py \
    ${CONFIG} \
    ${CHECKPOINT} \
    ${SAVE_PATH} \
    --launcher pytorch \
    --start-frame ${START_FRAME} \
    --max-frames ${MAX_FRAMES}
