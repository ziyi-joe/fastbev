# Same bbox-head QAT as the 1115 run, on the PTQ pass that locks
# feat_2d / bev_feat / Concat to [-2, 2] and compiles the 2D net at batch 2.
_base_ = ['./fastbev_m0_r18_s256x704_dianchuang_pse_human_qat.py']

_bst = '/data_nas/fyao/dump_data/qat_1115_bst'
_hw = '/root/ziyi/fastbev/work_dirs/qat_1115_fix2'

qat_2d_config = (
    _bst + '/result_2d_fix2/bst_dal/autodal_results/config/qat_config.yaml')
qat_3d_config = (
    _bst + '/result_3d_fix2/bst_dal/autodal_results/config/qat_config.yaml')
qat_2d_onnx = _hw + '/hw_2d/model.onnx'
qat_2d_json = _hw + '/hw_2d/aligned_quant_standard_json.json'
qat_3d_onnx = _hw + '/hw_3d/model.onnx'
qat_3d_json = _hw + '/hw_3d/aligned_quant_standard_json.json'

work_dir = './work_dirs/qat_1115_fix2_tune'
