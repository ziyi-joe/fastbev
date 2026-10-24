export LOCAL_MODE=False
CUDA_VISIBLE_DEVICES=0 python tools/onnx_infer_dianchuang.py \
    ./configs/fastbev/exp/paper/fastbev_m0_dianchuang0826_onnx.py \
    /root/ziyi/fastbev/work_dirs/onnx_viz_dianchuang0826_sub0001_rgb_10hz \
    --ann-file /root/ziyi/dianchuang_data/xuliu/dianchuang0826/sub_0001/rgb/dianchuang_infos.pkl \
    --image-root /root/ziyi/dianchuang_data/xuliu/dianchuang0826/sub_0001/rgb/images \
    --infer-config tools/infer_config_dianchuang.yaml \
    --frame-stride 3
