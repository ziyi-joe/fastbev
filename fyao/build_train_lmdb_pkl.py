#!/usr/bin/env python3
"""Copy 2000 random frames out of the 1014 training LMDB into an infer pkl.

The LMDB records already contain image paths, camera calib, ego pose and
prev/next. This script does not read calib json. Frames with fewer than 3
previous frames are skipped so the 4-frame temporal window is complete.
"""
from __future__ import annotations

import json
import os
import pickle

import lmdb
import numpy as np
from tqdm import tqdm

LMDB_PATH = '/data_nas/ziyi/dianchuang_data/fastbev_train_1014/1014_dianchuang_data.lmdb'
OUT_PKL = '/data_nas/fyao/dump_data/pkl/train_lmdb_2000.pkl'
MANIFEST = '/data_nas/fyao/dump_data/pkl/train_lmdb_2000_manifest.json'
N_FRAME = 2000
MIN_PREV = 3
SEED = 20261018


def main():
    env = lmdb.open(
        LMDB_PATH, readonly=True, lock=False, readahead=False, max_readers=1)
    with env.begin() as txn:
        n_total = int(txn.get(b'__len__'))
        rng = np.random.RandomState(SEED)
        infos = []
        manifest = []
        seen = set()
        skipped_short = 0
        bar = tqdm(total=N_FRAME, desc='sample lmdb', unit='frame')
        while len(infos) < N_FRAME:
            idx = int(rng.randint(0, n_total))
            if idx in seen:
                continue
            seen.add(idx)
            raw = txn.get(str(idx).encode())
            if raw is None:
                continue
            info = pickle.loads(raw)
            prev = info.get('prev') or []
            if len(prev) < MIN_PREV:
                skipped_short += 1
                continue
            infos.append(info)
            manifest.append({
                'dump_id': len(infos) - 1,
                'lmdb_index': idx,
                'token': info.get('token'),
                'scene': info.get('scene_token'),
                'n_prev': len(prev),
            })
            bar.update(1)
        bar.close()

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    meta = {
        'source': LMDB_PATH,
        'n_total': n_total,
        'n_frames': len(infos),
        'min_prev': MIN_PREV,
        'seed': SEED,
        'skipped_short': skipped_short,
        'n_tried': len(seen),
    }
    with open(OUT_PKL, 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': meta}, f, protocol=4)
    with open(MANIFEST, 'w') as f:
        json.dump({'metadata': meta, 'frames': manifest}, f)
    print('pkl: %s (%d frames, skipped short %d)' % (
        OUT_PKL, len(infos), skipped_short))
    print('manifest: %s' % MANIFEST)


if __name__ == '__main__':
    main()
