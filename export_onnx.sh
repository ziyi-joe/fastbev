export LOCAL_MODE=True

python ./tools/export_onnx.py \
--config /root/ziyi/fastbev/configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py \
--checkpoint /data2/ziyi/fastbev_work/1129_step4_stage1_pseudo_ignore/epoch_3.pth \
--out 1129