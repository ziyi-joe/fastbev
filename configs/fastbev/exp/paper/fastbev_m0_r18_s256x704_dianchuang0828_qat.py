# QAT finetune. Float train.py does not use this config.
# Geometric augmentation is off so the activation range stays close to the PTQ set.
import os

_base_ = ['./fastbev_m0_r18_s256x704_dianchuang0828_ft.py']

qat_2d_config = (
    '/data_nas/fyao/dump_data/qat_1020_bst/result_2d/'
    'bst_dal/autodal_results/config/qat_config.yaml')
qat_3d_config = (
    '/data_nas/fyao/dump_data/qat_1020_bst/result_3d/'
    'bst_dal/autodal_results/config/qat_config.yaml')
# Hardware-aligned graphs. Scale training used the files inside the yaml above.
qat_2d_onnx = '/root/ziyi/fastbev/work_dirs/qat_1020/hw_2d/model.onnx'
qat_2d_json = '/root/ziyi/fastbev/work_dirs/qat_1020/hw_2d/aligned_quant_standard_json.json'
qat_3d_onnx = '/root/ziyi/fastbev/work_dirs/qat_1020/hw_3d/model.onnx'
qat_3d_json = '/root/ziyi/fastbev/work_dirs/qat_1020/hw_3d/aligned_quant_standard_json.json'

data_config = dict(
    src_size=(256, 704),
    input_size=(256, 704),
    resize=(0.0, 0.0),
    crop=(0.0, 0.0),
    rot=(0.0, 0.0),
    flip=False,
    test_input_size=(256, 704),
    test_resize=0.0,
    test_rotate=0.0,
    test_flip=False,
    pad=(0, 0, 0, 0),
    pad_divisor=32,
    pad_color=(0, 0, 0),
)

file_client_args = dict(backend='disk')
train_pipeline = [
    dict(type='MultiViewPipeline', sequential=True, n_images=2, n_times=4,
         transforms=[dict(type='LoadImageFromFile', file_client_args=file_client_args)]),
    dict(type='LoadAnnotations3D', with_bbox=False, with_label=False, with_bev_seg=False),
    dict(type='LoadPointsFromFile', dummy=True, coord_type='LIDAR', load_dim=5, use_dim=5),
    dict(type='PreparePnPInput', local_mode=eval(os.environ.get('LOCAL_MODE', 'False'))),
    dict(type='RandomAugImageMultiViewImage', data_config=data_config, is_train=False),
    dict(type='ObjectRangeFilter', point_cloud_range=[0, -25.6, -5, 100.0, 25.6, 3]),
    dict(type='KittiSetOrigin', point_cloud_range=[0, -25.6, -5, 100.0, 25.6, 3]),
    dict(type='NormalizeMultiviewImage',
         mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
    dict(type='DefaultFormatBundle3D',
         class_names=['big_car', 'small_car', 'pedestrian', 'general_object']),
    dict(type='Collect3D', keys=['img', 'gt_bboxes_3d', 'gt_labels_3d',
                                 'bev_map', 'instance_map', 'version']),
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=4,
    train=dict(pipeline=train_pipeline),
)

# DAL weights come from the QAT ONNX, not this float checkpoint.
load_from = None
resume_from = None
work_dir = './work_dirs/qat_1020_tune'
# Weight tuning after hardware alignment. Separate from the scale-only run.
runner = dict(type='IterBasedRunner', max_iters=10000)
checkpoint_config = dict(interval=2000, by_epoch=False)
evaluation = dict(interval=99999999)
find_unused_parameters = True
