python tools/vis_gt_lmdb.py \
    --config configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \
    --ann-file /data1/ziyi/fastbev_train_data/0920_dianchuang_data.lmdb \
    --output-dir /root/ziyi/fastbev/work_dirs/vis_gt_0920 \
    --max-frames 500 \
    --sequential \
    --test-pipeline \
    --seed 0