#!/usr/bin/env python3
"""Quant dump: same saves as dump_data_long, except wide img_feat.npy is omitted.

Kept per frame:
  img.npy, img_long.npy, img_feat_long.npy, bev_feat0.npy .. bev_feat3.npy
"""
from __future__ import annotations

import inspect
import os
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import mmdet3d.datasets.pipelines.multi_view as multi_view  # noqa: E402
import mmdet3d.models.detectors.fastbev as fastbev_det  # noqa: E402
import tools.dump_data as dump_data  # noqa: E402


def _patch(fn, old_line, new_line):
    src = inspect.getsource(fn)
    if old_line not in src:
        raise RuntimeError('original line not found:\n%s' % old_line)
    src = src.replace(old_line, new_line, 1)
    src = textwrap.dedent(src)
    ns = fn.__globals__
    exec(compile(src, fn.__code__.co_filename, 'exec'), ns)
    return ns[fn.__name__]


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
    multi_view.MultiViewPipeline.__call__ = _patch(
        multi_view.MultiViewPipeline.__call__,
        'np.save(f"{dump_path}/img.npy", imgs[0])',
        'np.save(f"{dump_path}/img.npy", imgs[0])\n'
        '            np.save(f"{dump_path}/img_long.npy", imgs[1])',
    )
    fastbev_det.FastBEV.extract_feat = _patch(
        fastbev_det.FastBEV.extract_feat,
        'np.save(f"{dump_path}/img_feat.npy", mlvl_feats[0][:1].detach().cpu().numpy())',
        'np.save(f"{dump_path}/img_feat_long.npy", mlvl_feats[0][1:2].detach().cpu().numpy())',
    )
    dump_data.main()
    _move_index_files()


if __name__ == '__main__':
    main()
