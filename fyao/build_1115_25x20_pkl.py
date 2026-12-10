#!/usr/bin/env python3
"""25 random clips x 20 consecutive frames from the full 1115 training mix.

Sources are the ones in dianchuang_pse_human_ft.py: qirui_train.lmdb,
qirui_train2.lmdb, and dianchuang_pse_human_train.pkl repeated 8 times.
A clip is one scene. The window starts at local index >= 3.
"""
from __future__ import annotations

import json
import os
import pickle

import lmdb
import numpy as np

OUT_PKL = '/data_nas/fyao/dump_data/pkl/1115_25x20.pkl'
MANIFEST = '/data_nas/fyao/dump_data/pkl/1115_25x20_manifest.json'
N_SEG = 25
N_FRAME = 20
MIN_PREV = 3
SEED = 20261122
DC_REPEAT = 8

SOURCES = [
    ('qirui_train', 'lmdb', '/data1/ziyi/qirui_train.lmdb', 1),
    ('qirui_train2', 'lmdb', '/data1/ziyi/qirui_train2.lmdb', 1),
    ('dianchuang_pse_human_train', 'pkl',
     '/data1/ziyi/fastbev_train_data/dianchuang_pse_human_train.pkl', DC_REPEAT),
]


class Source:
    def __init__(self, name, kind, path, repeat):
        self.name = name
        self.kind = kind
        self.path = path
        self.repeat = repeat
        self.env = None
        self.infos = None
        if kind == 'lmdb':
            self.env = lmdb.open(
                path, readonly=True, lock=False, readahead=False, max_readers=1)
            with self.env.begin() as txn:
                self.n = int(txn.get(b'__len__'))
        else:
            self.infos = pickle.load(open(path, 'rb'))['infos']
            self.n = len(self.infos)
        self.weight = self.n * repeat

    def get(self, idx):
        if self.kind == 'lmdb':
            with self.env.begin() as txn:
                return pickle.loads(txn.get(str(idx).encode()))
        return self.infos[idx]

    def bounds(self, idx):
        scene = self.get(idx)['scene_token']
        left, right = 0, idx
        while left < right:
            mid = (left + right) // 2
            if self.get(mid)['scene_token'] == scene:
                right = mid
            else:
                left = mid + 1
        start = left
        left, right = idx, self.n - 1
        while left < right:
            mid = (left + right + 1) // 2
            if self.get(mid)['scene_token'] == scene:
                left = mid
            else:
                right = mid - 1
        end = left
        if start > 0 and self.get(start - 1)['scene_token'] == scene:
            raise RuntimeError('scene is not contiguous: %s' % scene)
        if end + 1 < self.n and self.get(end + 1)['scene_token'] == scene:
            raise RuntimeError('scene is not contiguous: %s' % scene)
        return start, end, scene


def main():
    sources = [Source(*item) for item in SOURCES]
    weights = np.array([s.weight for s in sources], dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.RandomState(SEED)
    used = set()
    picked = []
    tries = 0
    while len(picked) < N_SEG:
        tries += 1
        if tries > 10000:
            raise RuntimeError('failed to sample %d segments' % N_SEG)
        src = sources[int(rng.choice(len(sources), p=weights))]
        idx = int(rng.randint(0, src.n))
        start, end, scene = src.bounds(idx)
        length = end - start + 1
        key = (src.name, scene)
        if key in used or length < MIN_PREV + N_FRAME:
            continue
        used.add(key)
        local = int(rng.randint(MIN_PREV, length - N_FRAME + 1))
        picked.append((src, start, local, scene, length))

    infos = []
    manifest = []
    segments = []
    for seg_id, (src, start, local, scene, length) in enumerate(picked):
        segments.append({
            'segment_id': seg_id,
            'source': src.name,
            'scene': scene,
            'scene_length': length,
            'src_start': start + local,
            'local_start': local,
            'n_frames': N_FRAME,
            'dump_id_start': seg_id * N_FRAME,
        })
        for k in range(N_FRAME):
            info = src.get(start + local + k)
            if info['scene_token'] != scene:
                raise RuntimeError('scene changed')
            n_prev = len(info.get('prev') or [])
            if n_prev < MIN_PREV:
                raise RuntimeError('short history %s %d' % (scene, n_prev))
            infos.append(info)
            manifest.append({
                'dump_id': len(infos) - 1,
                'segment_id': seg_id,
                'source': src.name,
                'src_index': start + local + k,
                'local_index': local + k,
                'token': str(info.get('token')),
                'scene': scene,
                'n_prev': n_prev,
                'data_path': info['cams']['FRONT']['data_path'],
            })

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    meta = {
        'sources': [
            {'name': s.name, 'path': s.path, 'n': s.n, 'repeat': s.repeat}
            for s in sources
        ],
        'checkpoint': '/root/ziyi/fastbev/work_dirs/1115_dc_pse_human_ft/epoch_4.pth',
        'n_segments': N_SEG,
        'frames_per_segment': N_FRAME,
        'n_frames': len(infos),
        'min_prev': MIN_PREV,
        'seed': SEED,
        'dc_repeat': DC_REPEAT,
        'segments': segments,
    }
    with open(OUT_PKL, 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': meta}, f, protocol=4)
    with open(MANIFEST, 'w') as f:
        json.dump({'metadata': meta, 'frames': manifest}, f, indent=2)
    print('pkl: %s (%d frames, tries %d)' % (OUT_PKL, len(infos), tries))
    print('manifest: %s' % MANIFEST)
    for seg in segments:
        print('seg %d %s %s local %d-%d' % (
            seg['segment_id'], seg['source'], seg['scene'],
            seg['local_start'], seg['local_start'] + N_FRAME - 1))


if __name__ == '__main__':
    main()
