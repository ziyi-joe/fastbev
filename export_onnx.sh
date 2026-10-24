export LOCAL_MODE=True

python ./tools/export_onnx.py \
--config /root/ziyi/fastbev/configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang0828_ft.py \
--checkpoint /root/ziyi/fastbev/work_dirs/0921/epoch_3.pth \
--out 1011