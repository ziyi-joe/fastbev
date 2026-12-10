#!/usr/bin/env python3
"""1000 random clips x 3 random frames from the 1128 step2 training mix.

Frames inside a clip are non-consecutive. Each frame still requires local
index >= 3 so the embedded 4-frame history is complete. Sources match
fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py.
"""
from __future__ import annotations

import json
import os
import pickle

import lmdb
import numpy as np
from tqdm import tqdm

OUT_PKL = '/data_nas/fyao/dump_data/pkl/1128_1000x3.pkl'
MANIFEST = '/data_nas/fyao/dump_data/pkl/1128_1000x3_manifest.json'
N_SEG = 1000
N_FRAME = 3
MIN_PREV = 3
SEED = 20261208
HUMAN_REPEAT = 6

SOURCES = [
    ('qirui_train', 'lmdb', '/data1/ziyi/qirui_train.lmdb', 1),
    ('qirui_train2', 'lmdb', '/data1/ziyi/qirui_train2.lmdb', 1),
    ('dianchuang_human333_vel_train', 'pkl',
     '/data2/ziyi/fastbev_train_data/dianchuang_human333_vel_train.pkl',
     HUMAN_REPEAT),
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
        self.eligible = self._scan_eligible()

    def get(self, idx):
        if self.kind == 'lmdb':
            with self.env.begin() as txn:
                return pickle.loads(txn.get(str(idx).encode()))
        return self.infos[idx]

    def _scan_eligible(self):
        # need at least MIN_PREV + N_FRAME frames so we can pick N_FRAME
        # distinct locals from [MIN_PREV, length)
        need = MIN_PREV + N_FRAME
        out = []
        cur = None
        start = 0
        for i in tqdm(range(self.n), desc='scan %s' % self.name, unit='fr'):
            sc = self.get(i)['scene_token']
            if sc != cur:
                if cur is not None:
                    length = i - start
                    if length >= need:
                        out.append((start, length, cur))
                cur = sc
                start = i
        length = self.n - start
        if length >= need:
            out.append((start, length, cur))
        return out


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
        if tries > 2000000:
            raise RuntimeError('failed to sample %d segments' % N_SEG)
        si = int(rng.choice(len(sources), p=weights))
        src = sources[si]
        if not src.eligible:
            continue
        start, length, scene = src.eligible[int(rng.randint(len(src.eligible)))]
        key = (src.name, scene)
        if key in used:
            continue
        pool = np.arange(MIN_PREV, length)
        if len(pool) < N_FRAME:
            continue
        locals_ = sorted(int(x) for x in rng.choice(pool, size=N_FRAME, replace=False))
        used.add(key)
        picked.append((src, start, locals_, scene, length))

    infos = []
    manifest = []
    segments = []
    for seg_id, (src, start, locals_, scene, length) in enumerate(picked):
        segments.append({
            'segment_id': seg_id,
            'source': src.name,
            'scene': scene,
            'scene_length': length,
            'local_indices': locals_,
            'src_indices': [start + loc for loc in locals_],
            'n_frames': N_FRAME,
            'dump_id_start': seg_id * N_FRAME,
        })
        for k, local in enumerate(locals_):
            info = src.get(start + local)
            if info['scene_token'] != scene:
                raise RuntimeError('scene changed')
            n_prev = len(info.get('prev') or [])
            if n_prev < MIN_PREV:
                raise RuntimeError('short history %s %d' % (scene, n_prev))
            infos.append(info)
            manifest.append({
                'dump_id': len(infos) - 1,
                'segment_id': seg_id,
                'frame_in_seg': k,
                'source': src.name,
                'src_index': start + local,
                'local_index': local,
                'token': str(info.get('token')),
                'scene': scene,
                'n_prev': n_prev,
                'data_path': info['cams']['FRONT']['data_path'],
            })

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    meta = {
        'sources': [
            {'name': s.name, 'path': s.path, 'n': s.n, 'repeat': s.repeat,
             'n_eligible_scenes': len(s.eligible)}
            for s in sources
        ],
        'checkpoint': '/data2/ziyi/fastbev_work/1128_step2_clean_vel/epoch_3.pth',
        'n_segments': N_SEG,
        'frames_per_segment': N_FRAME,
        'n_frames': len(infos),
        'sampling': 'random_nonconsecutive_within_clip',
        'min_prev': MIN_PREV,
        'seed': SEED,
        'human_repeat': HUMAN_REPEAT,
        'segments': segments,
    }
    with open(OUT_PKL, 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': meta}, f, protocol=4)
    with open(MANIFEST, 'w') as f:
        json.dump({'metadata': meta, 'frames': manifest}, f, indent=2)
    print('pkl: %s (%d frames, tries %d)' % (OUT_PKL, len(infos), tries))
    print('manifest: %s' % MANIFEST)
    by_src = {}
    for seg in segments:
        by_src[seg['source']] = by_src.get(seg['source'], 0) + 1
    print('segments_by_source', by_src)


if __name__ == '__main__':
    main()
