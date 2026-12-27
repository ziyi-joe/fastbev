CUDA_VISIBLE_DEVICES=0 python tools/onnx_infer_deploy.py \
    /data2/ziyi/fastbev_work/1220_dc500_step4_s1_yaw80/queue1227/release/warm/inference.py \
    /root/ziyi/fastbev/work_dirs/onnx_deploy_viz \
    --onnx-3d /data_nas/ziyi/onnx/1227_3d_model.onnx \
    --onnx-2d /data_nas/ziyi/onnx/1227_2d_model.onnx \
    --data-dir /data_nas/ziyi/dianchuang_data/20260929_155905/sub_0072 \
    "$@"
    # --data-dir /data1/ziyi/dianchuang_data/0928_145645/sub_0012
