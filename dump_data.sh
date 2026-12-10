export DUMP_ID=0
export DUMP_DIR=/data_nas/ziyi/dump_data/1115_dump

python tools/dump_data.py configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_pse_human_ft.py \
    work_dirs/1115_dc_pse_human_ft/epoch_4.pth --eval mAP \
    --cfg-options data.test.ann_file=/data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl 
