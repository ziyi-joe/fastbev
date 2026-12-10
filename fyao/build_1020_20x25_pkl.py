#!/usr/bin/env python3
"""Pick 20 clips of 25 consecutive frames from the 1014 training LMDB.

This is the training set used by work_dirs/1020/epoch_6.pth. Each clip stays
inside one scene and starts at local index >= 3 so the 4-frame history is
complete. Clips are spread across source dates.
"""
from __future__ import annotations

import json
import os
import pickle
from collections import defaultdict

import lmdb
import numpy as np
from tqdm import tqdm

LMDB_PATH = '/data_nas/ziyi/dianchuang_data/fastbev_train_1014/1014_dianchuang_data.lmdb'
OUT_PKL = '/data_nas/fyao/dump_data/pkl/1020_20x25.pkl'
MANIFEST = '/data_nas/fyao/dump_data/pkl/1020_20x25_manifest.json'
N_SEG = 20
N_FRAME = 25
MIN_PREV = 3
SEED = 20261024


def _date_of(info):
    parts = info['cams']['FRONT']['data_path'].strip('/').split('/')
    return parts[-3]


def main():
    env = lmdb.open(
        LMDB_PATH, readonly=True, lock=False, readahead=False, max_readers=1)
    scenes = []
    with env.begin() as txn:
        n_total = int(txn.get(b'__len__'))
        cur = None
        for i in tqdm(range(n_total), desc='scan scenes', unit='frame'):
            info = pickle.loads(txn.get(str(i).encode()))
            scene = info['scene_token']
            if scene != cur:
                scenes.append({
                    'scene': scene,
                    'date': _date_of(info),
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

        infos = []
        manifest = []
        segments = []
        for seg_id, scene in enumerate(picked):
            max_start = scene['length'] - N_FRAME
            local = int(rng.randint(MIN_PREV, max_start + 1))
            segments.append({
                'segment_id': seg_id,
                'scene': scene['scene'],
                'date': scene['date'],
                'lmdb_start': scene['start'] + local,
                'local_start': local,
                'n_frames': N_FRAME,
                'dump_id_start': seg_id * N_FRAME,
            })
            for k in range(N_FRAME):
                idx = scene['start'] + local + k
                info = pickle.loads(txn.get(str(idx).encode()))
                if info['scene_token'] != scene['scene']:
                    raise RuntimeError('scene changed at %d' % idx)
                n_prev = len(info.get('prev') or [])
                if n_prev < MIN_PREV:
                    raise RuntimeError('short history at %d: %d' % (idx, n_prev))
                infos.append(info)
                manifest.append({
                    'dump_id': len(infos) - 1,
                    'segment_id': seg_id,
                    'lmdb_index': idx,
                    'local_index': local + k,
                    'token': info.get('token'),
                    'scene': scene['scene'],
                    'date': scene['date'],
                    'n_prev': n_prev,
                    'data_path': info['cams']['FRONT']['data_path'],
                })

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    meta = {
        'source': LMDB_PATH,
        'checkpoint': '/root/ziyi/fastbev/work_dirs/1020/epoch_6.pth',
        'n_total': n_total,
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
    for seg in segments:
        print('seg %d %s local %d-%d lmdb %d' % (
            seg['segment_id'], seg['scene'], seg['local_start'],
            seg['local_start'] + N_FRAME - 1, seg['lmdb_start']))


if __name__ == '__main__':
    main()
