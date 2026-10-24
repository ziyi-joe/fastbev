export DUMP_ID=0
export DUMP_DIR=/data_nas/ziyi/dump_data/0921_continuous_dump

python tools/dump_data.py /root/ziyi/fastbev/configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \
    work_dirs/0921/epoch_4.pth --eval mAP 
