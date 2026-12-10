#!/usr/bin/env python3
"""Build smooth ego-frame velocity sidecars for FastBEV Qirui LMDB datasets.

Reads LMDB info dicts (qirui_train.lmdb / qirui_train2.lmdb), transforms lidar
gt_boxes into global coordinates, associates consecutive frames per scene via
class-consistent Hungarian matching in global XY, fits symmetric windowed OLS
velocity (half-window W=2 -> up to 5 frames = 0.4 s at 10 Hz), and rotates
back into the current ego frame:

    v_ego = (R_ego2global.T @ v_global)[:2]

Optional strict trajectory-quality gating (ideal for prelabelv2 / algorithm labels):
  - ``--min-track-len``: minimum track length (e.g. 5)
  - ``--min-window-pts``: minimum points in the local OLS window (e.g. 4)
  - ``--max-ols-resid``: maximum local 2D position RMSE (m) against linear fit (e.g. 0.20)
  - ``--exclude-classes``: class names whose velocity is always masked to NaN (e.g. general_object)

Invalid / gated-out boxes are stored as [np.nan, np.nan] so FastBEV cleanly
masks them out of velocity loss (strictly 0 gradient).
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import lmdb
import numpy as np
from pyquaternion import Quaternion
from scipy.optimize import linear_sum_assignment


def to_seconds(ts):
    ts = float(ts)
    if ts >= 1e17:
        return ts / 1e9
    if ts >= 1e14:
        return ts / 1e6
    if ts >= 1e11:
        return ts / 1e3
    return ts


def T_mat(q, t):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Quaternion(q).rotation_matrix
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def ols_velocities_and_resids(times_s, xyz_g, half_window=2, min_window_pts=2):
    n = len(times_s)
    v_g = np.full((n, 3), np.nan, dtype=np.float64)
    resids = np.full((n,), np.nan, dtype=np.float64)
    if n < 2:
        return v_g, resids
    t = np.asarray(times_s, dtype=np.float64)
    p = np.asarray(xyz_g, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        if (hi - lo) < min_window_pts:
            continue
        tw = t[lo:hi]
        pw = p[lo:hi]
        tbar = tw.mean()
        pbar = pw.mean(axis=0)
        tc = tw - tbar
        denom = float(np.dot(tc, tc))
        if denom < 1e-8:
            continue
        slope = (tc[:, None] * (pw - pbar[None, :])).sum(axis=0) / denom
        pred_xy = pbar[:2][None, :] + tc[:, None] * slope[:2][None, :]
        resid = float(np.sqrt(np.mean(np.sum((pw[:, :2] - pred_xy) ** 2, axis=1))))
        v_g[i] = slope
        resids[i] = resid
    return v_g, resids


def process_scene_args(task):
    records, cfg = task
    half_window = cfg["half_window"]
    max_gap_s = cfg["max_gap_s"]
    max_speed = cfg["max_speed"]
    min_track_len = cfg["min_track_len"]
    min_window_pts = cfg["min_window_pts"]
    max_ols_resid = cfg["max_ols_resid"]
    exclude_classes = cfg["exclude_classes"]

    records.sort(key=lambda r: r[0])
    vels_out = [np.full((len(r[2]), 2), np.nan, dtype=np.float32) for r in records]

    # Build tracks via frame-to-frame Hungarian matching
    next_id = 1
    track_obs = defaultdict(list)  # tid -> [(fi, bi, ts_s, xyz_g, cls_str)]
    prev_xyz = None
    prev_names = None
    prev_tids = None
    prev_ts = None

    for fi, (ts_s, _tok, xyz_g, names, _R) in enumerate(records):
        n = len(xyz_g)
        if n == 0:
            prev_xyz = None
            continue
        tids = np.full((n,), -1, dtype=np.int64)
        if prev_xyz is not None and prev_ts is not None:
            dt = ts_s - prev_ts
            if 1e-3 < dt <= max_gap_s and len(prev_xyz) > 0:
                gate = min(8.0, max(2.5, 35.0 * dt))
                diff = prev_xyz[:, None, :2] - xyz_g[None, :, :2]
                dist = np.linalg.norm(diff, axis=-1)
                same = prev_names[:, None] == names[None, :]
                cost = np.where(same & (dist <= gate), dist, 1e6)
                rows, cols = linear_sum_assignment(cost)
                for r, c in zip(rows, cols):
                    if cost[r, c] < 1e5:
                        tids[c] = prev_tids[r]
        for bi in range(n):
            if tids[bi] < 0:
                tids[bi] = next_id
                next_id += 1
            track_obs[int(tids[bi])].append((fi, bi, ts_s, xyz_g[bi], str(names[bi])))
        prev_xyz = xyz_g
        prev_names = names
        prev_tids = tids
        prev_ts = ts_s

    cls_valid = Counter()
    cls_total = Counter()
    for fi, (_ts, _tok, _xyz, names, _R) in enumerate(records):
        for nm in names:
            cls_total[str(nm)] += 1

    for _tid, obs in track_obs.items():
        if len(obs) < min_track_len:
            continue
        cls_name = obs[0][4]
        if cls_name in exclude_classes:
            continue
        # Sub-split if gap > max_gap_s
        subtracks = []
        cur = [obs[0]]
        for item in obs[1:]:
            dt = item[2] - cur[-1][2]
            if dt <= 1e-4 or dt > max_gap_s:
                subtracks.append(cur)
                cur = [item]
            else:
                cur.append(item)
        subtracks.append(cur)

        for sub in subtracks:
            if len(sub) < min_track_len:
                continue
            ts_arr = [x[2] for x in sub]
            xyz_arr = [x[3] for x in sub]
            v_g, resids = ols_velocities_and_resids(
                ts_arr, xyz_arr, half_window=half_window, min_window_pts=min_window_pts
            )
            for (fi, bi, _ts, _xyz, _c), vg, rd in zip(sub, v_g, resids):
                if not np.all(np.isfinite(vg)):
                    continue
                if max_ols_resid is not None and (not np.isfinite(rd) or rd > max_ols_resid):
                    continue
                R_e2g = records[fi][4]
                v_ego = R_e2g.T @ vg
                if float(np.hypot(v_ego[0], v_ego[1])) > max_speed:
                    continue
                vels_out[fi][bi] = v_ego[:2].astype(np.float32)
                cls_valid[cls_name] += 1

    out = {}
    for (_ts, tok, _xyz, _names, _R), v in zip(records, vels_out):
        out[tok] = v
    return out, cls_valid, cls_total


def build_sidecar(
    lmdb_path,
    out_path,
    half_window=2,
    max_gap_s=0.5,
    max_speed=40.0,
    min_track_len=2,
    min_window_pts=2,
    max_ols_resid=None,
    exclude_classes=(),
    workers=8,
):
    t0 = time.time()
    print(f"Scanning {lmdb_path} ...", flush=True)
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

    by_scene = defaultdict(list)
    with env.begin() as txn:
        raw_len = txn.get(b"__len__")
        n_total = int(raw_len.decode()) if raw_len is not None else txn.stat()["entries"]
        for i in range(n_total):
            buf = txn.get(str(i).encode())
            if buf is None:
                continue
            info = pickle.loads(buf)
            tok = str(info["token"])
            sc = str(info.get("scene_token") or "_noscene")
            ts_s = to_seconds(info["timestamp"])
            gb = np.asarray(info.get("gt_boxes", np.zeros((0, 7))), dtype=np.float64)
            names = np.asarray(info.get("gt_names", []), dtype=object)
            T_e2g = T_mat(info["ego2global_rotation"], info["ego2global_translation"])
            T_l2e = T_mat(info["lidar2ego_rotation"], info["lidar2ego_translation"])
            if gb.ndim == 2 and len(gb) > 0:
                T_l2g = T_e2g @ T_l2e
                xyz_h = np.concatenate([gb[:, :3], np.ones((len(gb), 1))], axis=1)
                xyz_g = (T_l2g @ xyz_h.T).T[:, :3]
            else:
                xyz_g = np.zeros((0, 3), dtype=np.float64)
                names = np.array([], dtype=object)
            by_scene[sc].append((ts_s, tok, xyz_g, names, T_e2g[:3, :3]))
            if (i + 1) % 50000 == 0:
                print(
                    f"  loaded {i + 1}/{n_total} ({time.time() - t0:.1f}s), "
                    f"scenes={len(by_scene)}",
                    flush=True,
                )
    env.close()
    print(
        f"Loaded {n_total} frames across {len(by_scene)} scenes in {time.time() - t0:.1f}s. "
        f"Tracking & smoothing with {workers} workers...",
        flush=True,
    )

    cfg = {
        "half_window": half_window,
        "max_gap_s": max_gap_s,
        "max_speed": max_speed,
        "min_track_len": min_track_len,
        "min_window_pts": min_window_pts,
        "max_ols_resid": max_ols_resid,
        "exclude_classes": set(exclude_classes or []),
    }
    tasks = [(recs, cfg) for recs in by_scene.values()]
    del by_scene

    t1 = time.time()
    velocities = {}
    tot_cls_valid = Counter()
    tot_cls_total = Counter()

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for si, (out_d, cv, ct) in enumerate(ex.map(process_scene_args, tasks, chunksize=8)):
                velocities.update(out_d)
                tot_cls_valid.update(cv)
                tot_cls_total.update(ct)
                if (si + 1) % 250 == 0:
                    print(f"  scenes {si + 1}/{len(tasks)} ({time.time() - t1:.1f}s)", flush=True)
    else:
        for si, task in enumerate(tasks):
            out_d, cv, ct = process_scene_args(task)
            velocities.update(out_d)
            tot_cls_valid.update(cv)
            tot_cls_total.update(ct)
            if (si + 1) % 250 == 0:
                print(f"  scenes {si + 1}/{len(tasks)} ({time.time() - t1:.1f}s)", flush=True)

    n_box = n_valid = 0
    speeds = []
    for v in velocities.values():
        if len(v) == 0:
            continue
        m = np.all(np.isfinite(v), axis=1)
        n_box += len(m)
        n_valid += int(m.sum())
        if m.any():
            speeds.append(np.linalg.norm(v[m], axis=1))
    sp = np.concatenate(speeds) if speeds else np.zeros((0,), dtype=np.float32)
    pcts = np.percentile(sp, [25, 50, 75, 90, 99]) if len(sp) else []
    print(
        f"Done {lmdb_path}: tokens={len(velocities)} boxes={n_box} "
        f"valid={n_valid} ({100.0 * n_valid / max(n_box, 1):.1f}%) "
        f"speed p25/50/75/90/99={np.round(pcts, 2)} total={time.time() - t0:.1f}s",
        flush=True,
    )
    for cname in ("small_car", "big_car", "pedestrian", "general_object"):
        ct_n = tot_cls_total[cname]
        cv_n = tot_cls_valid[cname]
        if ct_n:
            print(f"  {cname:16s}: valid={cv_n:8d}/{ct_n:8d} ({100.0 * cv_n / ct_n:.1f}%)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    payload = {
        "metadata": {
            "source": lmdb_path,
            "frame": "ego",
            "velocity_type": "abs_in_ego",
            "method": f"hungarian_global_ols_w{half_window}_gated",
            "half_window": half_window,
            "min_track_len": min_track_len,
            "min_window_pts": min_window_pts,
            "max_ols_resid": max_ols_resid,
            "exclude_classes": sorted(cfg["exclude_classes"]),
            "max_gap_s": max_gap_s,
            "max_speed_mps": max_speed,
            "tokens": len(velocities),
            "boxes": n_box,
            "valid_boxes": n_valid,
            "per_class_valid": dict(tot_cls_valid),
        },
        "velocities": velocities,
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    print(f"Wrote {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half-window", type=int, default=2)
    ap.add_argument("--max-gap-s", type=float, default=0.5)
    ap.add_argument("--max-speed", type=float, default=40.0)
    ap.add_argument("--min-track-len", type=int, default=2)
    ap.add_argument("--min-window-pts", type=int, default=2)
    ap.add_argument("--max-ols-resid", type=float, default=None)
    ap.add_argument("--exclude-classes", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    build_sidecar(
        args.lmdb,
        args.out,
        half_window=args.half_window,
        max_gap_s=args.max_gap_s,
        max_speed=args.max_speed,
        min_track_len=args.min_track_len,
        min_window_pts=args.min_window_pts,
        max_ols_resid=args.max_ols_resid,
        exclude_classes=args.exclude_classes,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
