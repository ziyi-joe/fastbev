#!/usr/bin/env python3
"""Dump 100 clips x 10 consecutive frames for the 1115 human-label model.

Model and training set match dump_data.sh:
  work_dirs/1115_dc_pse_human_ft/epoch_4.pth
  /data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl

Each clip stays inside one scene and starts at local index >= 3 so the
4-frame history is complete. Saves match the other fyao quant dumps:
img.npy, img_long.npy, img_feat_long.npy, bev_feat0.npy .. bev_feat3.npy.
Wide img_feat.npy is not written.
"""
from __future__ import annotations

import inspect
import json
import os
import pickle
import sys
import textwrap
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TRAIN_PKL = '/data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl'
OUT_PKL = '/data_nas/fyao/dump_data/pkl/1115_100x10.pkl'
MANIFEST = '/data_nas/fyao/dump_data/pkl/1115_100x10_manifest.json'
CONFIG = 'configs/fastbev/exp/paper/fastbev_m0_r18_s256x704_dianchuang_pse_human_ft.py'
CKPT = 'work_dirs/1115_dc_pse_human_ft/epoch_4.pth'
N_SEG = 100
N_FRAME = 10
MIN_PREV = 3
SEED = 20261120


def _date_of(scene):
    return scene.rsplit('_sub_', 1)[0]


def build_subset():
    with open(TRAIN_PKL, 'rb') as f:
        src = pickle.load(f)
    infos = src['infos']
    scenes = []
    cur = None
    for i, info in enumerate(infos):
        scene = info['scene_token']
        if scene != cur:
            scenes.append({
                'scene': scene,
                'date': _date_of(scene),
                'start': i,
                'length': 1,
            })
            cur = scene
        else:
            scenes[-1]['length'] += 1

    by_date = defaultdict(list)
    for scene in scenes:
        if scene['length'] >= MIN_PREV + N_FRAME:
            by_date[scene['date']].append(scene)
    dates = sorted(by_date)
    if not dates:
        raise RuntimeError('no scene long enough for %d frames' % N_FRAME)

    rng = np.random.RandomState(SEED)
    picked = []
    while len(picked) < N_SEG:
        progressed = False
        for date in dates:
            pool = by_date[date]
            if not pool:
                continue
            picked.append(pool.pop(int(rng.randint(0, len(pool)))))
            progressed = True
            if len(picked) == N_SEG:
                break
        if not progressed:
            break
    if len(picked) != N_SEG:
        raise RuntimeError('picked %d segments, need %d' % (len(picked), N_SEG))

    kept = []
    manifest = []
    segments = []
    missing = []
    for seg_id, scene in enumerate(picked):
        max_start = scene['length'] - N_FRAME
        local = int(rng.randint(MIN_PREV, max_start + 1))
        segments.append({
            'segment_id': seg_id,
            'scene': scene['scene'],
            'date': scene['date'],
            'pkl_start': scene['start'] + local,
            'local_start': local,
            'n_frames': N_FRAME,
            'dump_id_start': seg_id * N_FRAME,
        })
        for k in range(N_FRAME):
            idx = scene['start'] + local + k
            info = infos[idx]
            if info['scene_token'] != scene['scene']:
                raise RuntimeError('scene changed at %d' % idx)
            n_prev = len(info.get('prev') or [])
            if n_prev < MIN_PREV:
                raise RuntimeError('short history at %d: %d' % (idx, n_prev))
            front = info['cams']['FRONT']['data_path']
            tele = info['cams']['FRONT_30']['data_path']
            if not os.path.isfile(front) or not os.path.isfile(tele):
                missing.append((idx, front, tele))
            kept.append(info)
            manifest.append({
                'dump_id': len(kept) - 1,
                'segment_id': seg_id,
                'src_index': idx,
                'local_index': local + k,
                'token': info.get('token'),
                'scene': scene['scene'],
                'date': scene['date'],
                'n_prev': n_prev,
                'data_path': front,
            })
    if missing:
        raise RuntimeError('missing images, first: %s' % (missing[0],))

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    meta = {
        'source': TRAIN_PKL,
        'checkpoint': os.path.join(REPO, CKPT),
        'n_total': len(infos),
        'n_segments': N_SEG,
        'frames_per_segment': N_FRAME,
        'n_frames': len(kept),
        'min_prev': MIN_PREV,
        'seed': SEED,
        'segments': segments,
    }
    with open(OUT_PKL, 'wb') as f:
        pickle.dump({'infos': kept, 'metadata': meta}, f, protocol=4)
    with open(MANIFEST, 'w') as f:
        json.dump({'metadata': meta, 'frames': manifest}, f)
    print('pkl: %s (%d frames)' % (OUT_PKL, len(kept)))
    print('manifest: %s' % MANIFEST)
    for seg in segments:
        print('seg %d %s local %d-%d src %d' % (
            seg['segment_id'], seg['scene'], seg['local_start'],
            seg['local_start'] + N_FRAME - 1, seg['pkl_start']))
    return len(kept)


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


def dump(n_frames):
    import mmdet3d.datasets.pipelines.multi_view as multi_view
    import mmdet3d.models.detectors.fastbev as fastbev_det
    import tools.dump_data as dump_data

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
    sys.argv = [
        'dump_1115_100x10.py',
        CONFIG,
        CKPT,
        '--cfg-options', 'data.test.ann_file=%s' % OUT_PKL,
        '--max-frames', str(n_frames),
    ]
    dump_data.main()
    _move_index_files()


def main():
    n_frames = build_subset()
    dump(n_frames)


if __name__ == '__main__':
    main()
