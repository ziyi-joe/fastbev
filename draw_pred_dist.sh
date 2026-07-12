export LOCAL_MODE=False
export BATCH_SIZE=1
NUM_GPUS=${1:-4}
CONFIG=${2:-./configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v128x128x4_c192_d2_f4_train.py}
CHECKPOINT=${3:-work_dirs/0607/epoch_30.pth}
SAVE_PATH=${4:-work_dirs/0607/30_vis}

torchrun --nproc_per_node=${NUM_GPUS} --master_port=10293 tools/draw_pred_dist.py \
    ${CONFIG} \
    ${CHECKPOINT} \
    ${SAVE_PATH} \
    --launcher pytorch
