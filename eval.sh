export LOCAL_MODE=False

torchrun --nproc_per_node=8 tools/multi_eval.py \
      configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_pse_human_ft.py \
      work_dirs/1115_dc_pse_human_ft/epoch_4.pth \
      --launcher pytorch