# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FastBEV is a Bird's-Eye View (BEV) 3D object detection system for autonomous driving using multi-view camera images. Based on MMDetection3D framework and targets nuScenes dataset.

**Architecture Pipeline:**
1. **2D Backbone**: ResNet-based feature extraction from multi-view cameras
2. **2D Neck**: FPN multi-scale feature fusion
3. **View Transformation**: Projects 2D features to 3D BEV space
4. **3D Neck**: M2BevNeck processes BEV features
5. **Detection Head**: FreeAnchor3DHead for 3D bounding box prediction

## Common Commands

### Environment Setup
```bash
conda create -n fastbev python=3.8
conda activate fastbev
pip install torch==1.10.0+cu113 torchvision==0.11.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.4.0 mmdet==2.14.0 mmsegmentation==0.14.1 ipdb timm
python setup.py develop
```

### Training
```bash
# Using shell script (8 GPUs)
bash tools/run_train.sh

# Single GPU
torchrun --nproc_per_node=1 --master_port=10292 tools/train.py \
    ./configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_v128x128x4_c192_d2_f4_train.py \
    --work-dir=./work_dirs/exp/ \
    --launcher="pytorch" \
    --gpus 1
```

### Testing
```bash
# Test PyTorch model
bash tools/run_test.sh

# Or directly
CUDA_VISIBLE_DEVICES=0 python tools/test.py <config_path> <checkpoint_path> --out results.pkl --format-only
CUDA_VISIBLE_DEVICES=0 python tools/eval.py <config_path> --out results.pkl --eval bbox
```

### Visualization
```bash
# Draw predictions (uses LOCAL_MODE=True for mini dataset)
bash draw_pred.sh
```

### ONNX Export
```bash
python ./tools/export_onnx.py --config <config_path> --checkpoint <checkpoint_path>
```

## Environment Variables

- `LOCAL_MODE=True` - Use mini dataset for local testing
- `BATCH_SIZE=<n>` - Override training batch size (default: 6)
- `CUDA_VISIBLE_DEVICES=<ids>` - GPU selection

## Test Modes

Config `test_cfg.test_mode` controls inference backend:
- `test_pth` - PyTorch model
- `test_onnx` - ONNX model (requires onnx_path in config)
- `test_custom` - Custom deployment backend

## Key Files

| File | Purpose |
|------|---------|
| `mmdet3d/models/detectors/fastbev.py` | Main detector implementation |
| `mmdet3d/datasets/pipelines/multi_view.py` | MultiViewPipeline for camera inputs |
| `mmdet3d/datasets/nuscenes_monocular_dataset_map_2.py` | Dataset implementation |
| `configs/fastbev/exp/paper/*.py` | Model variant configs (M0-M5) |

## Model Variants

Config naming: `fastbev_m{variant}_r{resnet}_s{H}x{W}_v{BEV}_c{channels}_d{depth}_f{frames}`

- M0: ResNet18, 256x704 input, 128x200x4 BEV
- M1: ResNet18, 320x880 input
- M2: ResNet34 backbone
- M4/M5: ResNet50 with larger BEV grid

## Dianchuang Real-Vehicle Data Pipeline

### Data Format (since 0826, all future dianchuang data)

```
<DATA_ROOT>/sub_XXXX/{rgb,nv12}/dianchuang_infos.pkl + images/
```

- Each segment `sub_XXXX` has two sub-datasets: `rgb` (704×256, `N_image0.jpg`/`N_image1.jpg`) and `nv12` (1920×1080, `N_nv12_0.jpg`/`N_nv12_1.jpg`); their timestamps correspond one-to-one.
- `dianchuang_infos.pkl` is nuScenes-style, `version='beijing'`, `ego_pose_valid=True`, `prev`/`next` dict-neighbours (real ego poses → temporal fusion).
- Pkls are pickled with numpy>=2 and may store Windows `data_path`s (`H:\...`); `tools/vis_dianchuang.py` auto-handles both (numpy._core compat + path remap + native re-serialize).
- Cameras: `FRONT` = 2MP image0, `FRONT_30` = 8MP image1. Intrinsics in the pkl are **calib 0823** (see table below).

### Inference + Visualization

```bash
# Batch: all segments x {rgb, nv12} -> $DATA_ROOT/vis/<segment>_<format>/
bash vis_dianchuang_batch.sh
#   tune SEGMENTS / FORMATS / MAX_FRAMES / NMS params at the top of the script

# Single segment, single format
conda run -n fastbev python tools/vis_dianchuang.py \
    configs/fastbev/exp/paper/fastbev_m0_dianchuang_infer_v2.py \
    /root/ziyi/fastbev/work_dirs/0607/epoch_30.pth \
    --ann-file /data1/xuliu/dianchuang0826/sub_0001/rgb/dianchuang_infos.pkl \
    --image-root /data1/xuliu/dianchuang0826/sub_0001/rgb/images \
    --work-dir /tmp/pkl_conv --output-dir ./vis_out \
    --start-frame 0 --max-frames -1
```

**Key config**: `configs/fastbev/exp/paper/fastbev_m0_dianchuang_infer_v2.py`  
**Checkpoint**: `/root/ziyi/fastbev/work_dirs/0607/epoch_30.pth`  
**Classes**: `['big_car', 'small_car', 'pedestrian', 'general_object']`  
**Model output**: 3D boxes `(x, y, z, w, l, h, yaw, vx, vy)` in LiDAR/ego frame.

### Camera Calibration (calib 0823)

| Camera | Intrinsics (1920×1088 calibrated) | Intrinsics (nv12 pkl, 1920×1080) | Intrinsics (rgb pkl, 704×256) |
|--------|-----------------------------------|----------------------------------|-------------------------------|
| FRONT (2MP) | `fx=1000.783 fy=1008.237 cx=952.437 cy=555.657` | `fx=1000.78 fy=1000.82 cx=952.44 cy=551.57` | `fx=366.95 fy=237.23 cx=349.23 cy=130.74` |
| FRONT_30 (8MP) | `fx=2923.499 fy=2944.838 cx=967.039 cy=539.244` | `fx=2923.50 fy=2923.18 cx=967.04 cy=535.28` | `fx=1071.95 fy=692.90 cx=354.58 cy=126.88` |

**Extrinsics (sensor2ego)**: translation `[1.893, 0.070, 1.171]` m (forward-facing cameras).  
**Mounting positions** (from 安装数据.txt): 98cm from right, 155cm from engine hood, 82cm from left, 279cm from rear, 117cm above ground.

## Code Style

- yapf with PEP8 base style
- isort with 79 char line length
- Known first-party: mmdet, mmseg, mmdet3d
