"""Write the bbox-head QAT checkpoint back onto the hardware-aligned ONNX."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))

import torch
from mmcv import Config

import qat_bst_resize  # noqa: F401
from train_qat import _tuning_accelerator

CFG = '/root/ziyi/fastbev/configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_pse_human_qat.py'
CKPT = '/root/ziyi/fastbev/work_dirs/qat_1115_bbox/iter_10000.pth'
OUT = {
    '2d': '/root/ziyi/fastbev/work_dirs/qat_1115_bbox/reload_2d',
    '3d': '/root/ziyi/fastbev/work_dirs/qat_1115_bbox/reload_3d',
}


def _subset(state, prefix):
    out = {}
    for key, value in state.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        if key.startswith(prefix):
            out[key[len(prefix):]] = value
    return out


def main():
    cfg = Config.fromfile(CFG)
    blob = torch.load(CKPT, map_location='cpu')
    state = blob['state_dict'] if isinstance(blob, dict) and 'state_dict' in blob else blob
    specs = (
        ('2d', 'qat_2d_model.', cfg.qat_2d_config, cfg.qat_2d_onnx, cfg.qat_2d_json),
        ('3d', 'qat_3d_model.', cfg.qat_3d_config, cfg.qat_3d_onnx, cfg.qat_3d_json),
    )
    for tag, prefix, config_path, onnx_path, json_path in specs:
        out_dir = OUT[tag]
        os.makedirs(out_dir, exist_ok=True)
        acc = _tuning_accelerator(config_path, onnx_path, json_path, out_dir)
        model = acc.set_model(None)
        params = [p for p in model.parameters() if p.requires_grad]
        acc.set_optimizer(torch.optim.SGD(params, lr=1e-5))
        sub = _subset(state, prefix)
        incompat = model.load_state_dict(sub, strict=False)
        print(tag, 'loaded', len(sub),
              'missing', len(incompat.missing_keys),
              'unexpected', len(incompat.unexpected_keys))
        acc._save_onnx_model(out_dir)
        saved = os.path.join(out_dir, 'bst_dal_last.onnx')
        print(tag, 'wrote', saved, os.path.getsize(saved))


if __name__ == '__main__':
    main()
