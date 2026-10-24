#!/usr/bin/env python3
"""Same dump as tools/dump_data.py, plus the current-frame telephoto view.

Original saves are left untouched on disk. This only inserts one extra
``np.save`` next to each of them, using the same path and the next index:

- ``imgs[0]`` -> ``img.npy``          (FRONT, wide, original)
- ``imgs[1]`` -> ``img_long.npy``     (FRONT_30, tele)
- ``mlvl_feats[0][:1]`` -> ``img_feat.npy``       (original)
- ``mlvl_feats[0][1:2]`` -> ``img_feat_long.npy``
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


def _insert_save(fn, old_line, new_line):
    """Return ``fn`` with ``new_line`` inserted directly under ``old_line``."""
    src = inspect.getsource(fn)
    if old_line not in src:
        raise RuntimeError('original save not found:\n%s' % old_line)
    at = src.index(old_line)
    line_start = src.rfind('\n', 0, at) + 1
    indent = src[line_start:at]
    src = src.replace(old_line, old_line + '\n' + indent + new_line, 1)
    src = textwrap.dedent(src)
    ns = fn.__globals__
    exec(compile(src, fn.__code__.co_filename, 'exec'), ns)
    return ns[fn.__name__]


def main():
    multi_view.MultiViewPipeline.__call__ = _insert_save(
        multi_view.MultiViewPipeline.__call__,
        'np.save(f"{dump_path}/img.npy", imgs[0])',
        'np.save(f"{dump_path}/img_long.npy", imgs[1])',
    )
    fastbev_det.FastBEV.extract_feat = _insert_save(
        fastbev_det.FastBEV.extract_feat,
        'np.save(f"{dump_path}/img_feat.npy", mlvl_feats[0][:1].detach().cpu().numpy())',
        'np.save(f"{dump_path}/img_feat_long.npy", mlvl_feats[0][1:2].detach().cpu().numpy())',
    )
    dump_data.main()
    _move_index_files()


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


if __name__ == '__main__':
    main()
