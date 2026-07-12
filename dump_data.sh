export LOCAL_MODE=True
export DUMP_ID=0
export DUMP_DIR=/data_nas/ziyi/dump_data/0517_dump

python tools/dump_data.py configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v128x128x4_c192_d2_f4_train.py \
    work_dirs/0514/epoch_6.pth --eval mAP 
