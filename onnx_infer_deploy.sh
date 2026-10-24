CUDA_VISIBLE_DEVICES=0 python tools/onnx_infer_deploy.py \
    configs/fastbev/exp/paper/fastbev_m0_dianchuang_infer_v2.py \
    /root/ziyi/fastbev/work_dirs/onnx_deploy_viz \
    --onnx-2d /data_nas/ziyi/onnx/0921_2d_model.onnx \
    --onnx-3d /data_nas/ziyi/onnx/0921_3d_model.onnx \
    --data-dir /data1/ziyi/dianchuang_data/0928_145645/sub_0012