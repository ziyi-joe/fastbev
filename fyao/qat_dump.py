#!/usr/bin/env python3
"""Dump QAT calibration tensors for the 2D and 3D ONNX graphs.

Matches tools/export_onnx.py:

- 2D input ``img`` is one normalized image, shape (1, 3, 256, 704).
  Each sample has 4 timestamps x 2 cameras. Files are named
  ``img_t{k}_{front,front30}.npy``. t0 is the current frame, t1..t3 are
  the previous frames in ``test_adj_ids`` order. FRONT then FRONT_30,
  the same order as ``CAM_NAMES`` in convert_dianchuang_infer_pkl.
- 3D inputs are the four projected volumes already written by
  FastBEV.extract_feat: ``bev_feat0.npy`` .. ``bev_feat3.npy``,
  each (1, 256, 200, 128). ``bev_feat{k}`` is the projection of
  ``img_t{k}_front`` and ``img_t{k}_front30``.

``img_feat.npy`` is still written by the model. It is the 2D network
output of ``img_t0_front``, not a calibration input. The raw wide image
that MultiViewPipeline would save as ``img.npy`` is skipped.
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import mmdet3d.datasets.pipelines.multi_view as multi_view  # noqa: E402
import mmdet3d.models.detectors.fastbev as fastbev_det  # noqa: E402
import tools.dump_data as dump_data  # noqa: E402

IMG_SAVE = """
_qat_imgs = img.detach().float().cpu().numpy()
if _qat_imgs.shape != (8, 3, 256, 704):
    raise RuntimeError('qat img shape %s, expected (8, 3, 256, 704)' % (_qat_imgs.shape,))
_qat_names = (
    'img_t0_front', 'img_t0_front30',
    'img_t1_front', 'img_t1_front30',
    'img_t2_front', 'img_t2_front30',
    'img_t3_front', 'img_t3_front30',
)
for _qat_i, _qat_name in enumerate(_qat_names):
    np.save(f'{dump_path}/{_qat_name}.npy', _qat_imgs[_qat_i:_qat_i + 1])
""".strip('\n')

INPUTS = {
    'onnx_2d': {
        'input_name': 'img',
        'shape': [1, 3, 256, 704],
        'dtype': 'float32',
        'files': [
            'img_t0_front.npy', 'img_t0_front30.npy',
            'img_t1_front.npy', 'img_t1_front30.npy',
            'img_t2_front.npy', 'img_t2_front30.npy',
            'img_t3_front.npy', 'img_t3_front30.npy',
        ],
        'note': 'Each file is one 2D ONNX input. Already resized and normalized.',
    },
    'onnx_3d': {
        'input_names': ['bev_feat0', 'bev_feat1', 'bev_feat2', 'bev_feat3'],
        'shape': [1, 256, 200, 128],
        'dtype': 'float32',
        'files': ['bev_feat0.npy', 'bev_feat1.npy', 'bev_feat2.npy', 'bev_feat3.npy'],
        'note': 'bev_feat{k} is projected from img_t{k}_front and img_t{k}_front30.',
    },
    'not_calibration_input': ['img_feat.npy'],
}


def _compile(fn, src):
    src = textwrap.dedent(src)
    ns = fn.__globals__
    exec(compile(src, fn.__code__.co_filename, 'exec'), ns)
    return ns[fn.__name__]


def _insert_before(fn, old_line, block):
    src = inspect.getsource(fn)
    if old_line not in src:
        raise RuntimeError('original line not found:\n%s' % old_line)
    at = src.index(old_line)
    line_start = src.rfind('\n', 0, at) + 1
    indent = src[line_start:at]
    indented = '\n'.join(
        (indent + line) if line else line for line in block.split('\n'))
    src = src[:line_start] + indented + '\n' + src[line_start:]
    return _compile(fn, src)


def _replace_line(fn, old_line, new_line):
    src = inspect.getsource(fn)
    if old_line not in src:
        raise RuntimeError('original line not found:\n%s' % old_line)
    src = src.replace(old_line, new_line, 1)
    return _compile(fn, src)


def _write_layout(dump_dir):
    os.makedirs(dump_dir, exist_ok=True)
    path = os.path.join(dump_dir, 'qat_inputs.json')
    with open(path, 'w') as f:
        json.dump(INPUTS, f, indent=2)
    print('wrote %s' % path)


def _move_index_files():
    dump_dir = os.environ.get('DUMP_DIR')
    if not dump_dir:
        return
    pkl_dir = os.path.join(os.path.dirname(dump_dir.rstrip('/')), 'pkl')
    os.makedirs(pkl_dir, exist_ok=True)
    scene = os.path.basename(dump_dir.rstrip('/'))
    for ext in ('.txt', '.npy'):
        src = os.path.join(dump_dir, 'sample_ids' + ext)
        if os.path.isfile(src):
            dst = os.path.join(pkl_dir, scene + '_sample_ids' + ext)
            os.replace(src, dst)
            print('moved %s -> %s' % (src, dst))


def main():
    dump_dir = os.environ.get('DUMP_DIR')
    if not dump_dir:
        raise SystemExit('DUMP_DIR is not set')
    if os.environ.get('DUMP_ID') is None:
        raise SystemExit('DUMP_ID is not set')
    _write_layout(dump_dir)
    multi_view.MultiViewPipeline.__call__ = _replace_line(
        multi_view.MultiViewPipeline.__call__,
        'np.save(f"{dump_path}/img.npy", imgs[0])',
        'pass  # raw image is not the 2D ONNX input',
    )
    fastbev_det.FastBEV.extract_feat = _insert_before(
        fastbev_det.FastBEV.extract_feat,
        'np.save(f"{dump_path}/img_feat.npy", mlvl_feats[0][:1].detach().cpu().numpy())',
        IMG_SAVE,
    )
    dump_data.main()
    _move_index_files()


if __name__ == '__main__':
    main()
