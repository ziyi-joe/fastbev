export LOCAL_MODE=False

torchrun --nproc_per_node=8 tools/multi_eval.py \
      configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v128x128x4_c192_d2_f4_train.py \
      work_dirs/0607/epoch_30.pth \
      --launcher pytorch