#!/usr/bin/env python3
"""Sample 500 dianchuang clips and 4 frames each, write a 2000-frame infer pkl.

Dates are 20260921 through 20260928 under /data_nas/ziyi/dianchuang_data.
Each kept frame is at least the 4th frame of its clip, so the embedded
prev history covers the 4-frame temporal window. Raw bins are not copied.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from argparse import Namespace

import numpy as np
from tqdm import tqdm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from tools.convert_dianchuang_infer_pkl import (  # noqa: E402
    convert_one_clip, fill_prev_next, integrate_ego_poses, load_cam_calib)

DATA_ROOT = '/data_nas/ziyi/dianchuang_data'
CALIB_DIR = '/root/ziyi/dianchuang_data/calib/1202'
OUT_PKL = '/data_nas/fyao/dump_data/pkl/quant_2000.pkl'
MANIFEST = '/data_nas/fyao/dump_data/pkl/quant_2000_manifest.json'
DAY_LO = 20260921
DAY_HI = 20260928
N_SUB = 500
N_FRAME = 4
MIN_INDEX = 3
SEED = 20261018


def find_subs(root):
    subs = []
    for name in sorted(os.listdir(root)):
        if len(name) < 8 or not name[:8].isdigit():
            continue
        day = int(name[:8])
        if day < DAY_LO or day > DAY_HI:
            continue
        base = os.path.join(root, name)
        if not os.path.isdir(base):
            continue
        found = []
        for dirpath, dirnames, _ in os.walk(base):
            for dn in dirnames:
                if dn.startswith('sub_'):
                    found.append(os.path.join(dirpath, dn))
            # do not walk into a sub itself
            dirnames[:] = [d for d in dirnames if not d.startswith('sub_')]
        subs.extend(sorted(found))
    return subs


def main():
    subs = find_subs(DATA_ROOT)
    print('candidate subs: %d' % len(subs))
    if len(subs) < N_SUB:
        raise SystemExit('need %d subs, found %d' % (N_SUB, len(subs)))

    from tools.convert_dianchuang_infer_pkl import list_frame_stems
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(subs))
    chosen = []
    for i in order:
        path = subs[int(i)]
        n = len(list_frame_stems(path))
        if n >= MIN_INDEX + N_FRAME:
            chosen.append(path)
        if len(chosen) == N_SUB:
            break
    if len(chosen) < N_SUB:
        raise SystemExit('only %d subs have enough frames' % len(chosen))

    cam_calib = {
        'FRONT': load_cam_calib(
            os.path.join(CALIB_DIR, 'cam2m_in.json'),
            os.path.join(CALIB_DIR, 'camera_extrinsic_cam_2mp_from_points.json')),
        'FRONT_30': load_cam_calib(
            os.path.join(CALIB_DIR, 'cam8m_in.json'),
            os.path.join(CALIB_DIR, 'camera_extrinsic_cam_8mp_from_points.json')),
    }
    clip_args = Namespace(num_frames=-1, start_frame=0, fps=10.0)
    infos = []
    manifest = []
    skipped = []
    for clip_i, data_dir in enumerate(tqdm(chosen, desc='build pkl', file=sys.stderr)):
        rel = os.path.relpath(data_dir, DATA_ROOT)
        scene = rel.replace(os.sep, '_')
        clip_infos = convert_one_clip(
            data_dir, scene, cam_calib, clip_args,
            ts_offset_us=clip_i * int(1e12), skipped=skipped)
        if len(clip_infos) < MIN_INDEX + N_FRAME:
            raise SystemExit('short clip after convert: %s (%d)' % (
                data_dir, len(clip_infos)))
        integrate_ego_poses(clip_infos)
        fill_prev_next(clip_infos)
        eligible = np.arange(MIN_INDEX, len(clip_infos))
        pick = sorted(int(x) for x in rng.choice(eligible, N_FRAME, replace=False))
        for local_i in pick:
            info = clip_infos[local_i]
            infos.append(info)
            manifest.append({
                'dump_id': len(infos) - 1,
                'scene': scene,
                'sub_dir': data_dir,
                'local_index': local_i,
                'token': info['token'],
                'n_prev': len(info['prev']),
            })

    if len(infos) != N_SUB * N_FRAME:
        raise SystemExit('expected %d frames, got %d' % (N_SUB * N_FRAME, len(infos)))

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    meta = {
        'seed': SEED,
        'n_sub': N_SUB,
        'n_frame_per_sub': N_FRAME,
        'min_index': MIN_INDEX,
        'n_frames': len(infos),
        'day_range': [DAY_LO, DAY_HI],
        'calib_dir': CALIB_DIR,
        'skipped': skipped,
    }
    with open(OUT_PKL, 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': meta}, f, protocol=4)
    with open(MANIFEST, 'w') as f:
        json.dump({'metadata': meta, 'frames': manifest}, f)
    print('pkl: %s (%d frames)' % (OUT_PKL, len(infos)))
    print('manifest: %s' % MANIFEST)
    print('skipped bins: %d' % len(skipped))


if __name__ == '__main__':
    main()
