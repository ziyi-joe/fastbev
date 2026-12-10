#!/usr/bin/env python3
"""Pick 100 clips of 10 consecutive frames from dianchuang_pse_human_train.pkl."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np

SRC_PKL = '/data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl'
OUT_PKL = '/data_nas/fyao/dump_data/pkl/1115_100x10.pkl'
MANIFEST = '/data_nas/fyao/dump_data/pkl/1115_100x10_manifest.json'
N_SEG = 100
N_FRAME = 10
MIN_PREV = 3
SEED = 20261119


def main():
    data = pickle.load(open(SRC_PKL, 'rb'))
    infos_all = data['infos']
    scenes = []
    cur = None
    for i, info in enumerate(infos_all):
        sc = info['scene_token']
        if sc != cur:
            scenes.append({'scene': sc, 'start': i, 'length': 1})
            cur = sc
        else:
            scenes[-1]['length'] += 1

    pool = [s for s in scenes if s['length'] >= MIN_PREV + N_FRAME]
    if len(pool) < N_SEG:
        raise RuntimeError('only %d scenes long enough, need %d' % (len(pool), N_SEG))

    rng = np.random.RandomState(SEED)
    chosen = rng.choice(len(pool), size=N_SEG, replace=False)
    picked = [pool[int(i)] for i in chosen]

    infos = []
    manifest = []
    segments = []
    for seg_id, scene in enumerate(picked):
        max_start = scene['length'] - N_FRAME
        local = int(rng.randint(MIN_PREV, max_start + 1))
        segments.append({
            'segment_id': seg_id,
            'scene': scene['scene'],
            'pkl_start': scene['start'] + local,
            'local_start': local,
            'n_frames': N_FRAME,
            'dump_id_start': seg_id * N_FRAME,
        })
        for k in range(N_FRAME):
            idx = scene['start'] + local + k
            info = infos_all[idx]
            if info['scene_token'] != scene['scene']:
                raise RuntimeError('scene changed at %d' % idx)
            n_prev = len(info.get('prev') or [])
            if n_prev < MIN_PREV:
                raise RuntimeError('short history at %d: %d' % (idx, n_prev))
            infos.append(info)
            cams = info['cams']
            manifest.append({
                'dump_id': len(infos) - 1,
                'segment_id': seg_id,
                'pkl_index': idx,
                'local_index': local + k,
                'token': info.get('token'),
                'scene': scene['scene'],
                'n_prev': n_prev,
                'data_path': cams['FRONT']['data_path'],
            })

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    meta = {
        'source': SRC_PKL,
        'checkpoint': '/root/ziyi/fastbev/work_dirs/1115_dc_pse_human_ft/epoch_4.pth',
        'n_total': len(infos_all),
        'n_segments': N_SEG,
        'frames_per_segment': N_FRAME,
        'n_frames': len(infos),
        'min_prev': MIN_PREV,
        'seed': SEED,
        'segments': segments,
    }
    with open(OUT_PKL, 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': meta}, f, protocol=4)
    with open(MANIFEST, 'w') as f:
        json.dump({'metadata': meta, 'frames': manifest}, f, indent=2)
    print('pkl: %s (%d frames)' % (OUT_PKL, len(infos)))
    print('manifest: %s' % MANIFEST)
    for seg in segments[:5]:
        print('seg %d %s local %d-%d' % (
            seg['segment_id'], seg['scene'], seg['local_start'],
            seg['local_start'] + N_FRAME - 1))
    print('... %d segments total' % len(segments))


if __name__ == '__main__':
    main()
