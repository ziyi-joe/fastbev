# QAT weight tuning for the 0921 ONNX pair. Float train.py does not use this.
# Artifacts stay on /data_nas. Stage 700 compilation is not part of this run.
_base_ = ['./fastbev_m0_r18_s256x704_dianchuang0828_qat.py']

qat_2d_config = (
    '/data_nas/ziyi/QAT/result_2d/bst_dal/autodal_results/config/qat_config.yaml')
qat_3d_config = (
    '/data_nas/ziyi/QAT/result_3d/bst_dal/autodal_results/config/qat_config.yaml')
qat_2d_onnx = '/data_nas/ziyi/QAT/hw_2d/model.onnx'
qat_2d_json = '/data_nas/ziyi/QAT/hw_2d/aligned_quant_standard_json.json'
qat_3d_onnx = '/data_nas/ziyi/QAT/hw_3d/model.onnx'
qat_3d_json = '/data_nas/ziyi/QAT/hw_3d/aligned_quant_standard_json.json'

load_from = None
resume_from = None
work_dir = '/data_nas/ziyi/QAT/qat_tune'
