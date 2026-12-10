from bst_fitting.hardware_proof.main import run_hardware_proof

run_hardware_proof(
    model_path="/data_nas/fyao/dump_data/qat_1115_bst/result_2d/bst_dal/autodal_results/model/bst_dal_last.onnx",
    json_path="/data_nas/fyao/dump_data/qat_1115_bst/result_2d/bst_dal/autodal_results/quant_params/quant_params_dict_standard.json",
    output_dir="/root/ziyi/fastbev/work_dirs/qat_1115/hw_2d",
    custom_scales={},
)
print("HW_2D_DONE", flush=True)
run_hardware_proof(
    model_path="/data_nas/fyao/dump_data/qat_1115_bst/result_3d/bst_dal/autodal_results/model/bst_dal_last.onnx",
    json_path="/data_nas/fyao/dump_data/qat_1115_bst/result_3d/bst_dal/autodal_results/quant_params/quant_params_dict_standard.json",
    output_dir="/root/ziyi/fastbev/work_dirs/qat_1115/hw_3d",
    custom_scales={},
)
print("HW_3D_DONE", flush=True)
