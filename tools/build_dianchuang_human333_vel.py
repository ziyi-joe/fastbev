#!/usr/bin/env python3
"""Build FastBEV train/val pkls for Dianchuang 333 human clips with smooth ego velocity.

Uses exact human ``track_ids`` for the 332 clips in
``merged_training_data_333clips.pkl`` and class-consistent Hungarian tracking
in global XY for the legacy val clip ``sub_0342`` (which is absent from the
333-clip update and lacks ``track_ids``).

Velocity convention:
  - Computed in global 3D coordinates via symmetric windowed OLS slope
    (half-window W=2 -> up to 5 frames = 0.4 s at 10 Hz), splitting tracks on
    gaps > 0.5 s.
  - Rotated into the current ego frame: v_ego = (R_ego2global.T @ v_global)[:2].
  - Tracks of length 1 or |v_ego| > 40 m/s are marked invalid in
    ``gt_velocity_valid`` (and stored as 0.0 in ``gt_boxes[:, 7:9]`` and
    ``gt_velocity`` so legacy code never sees NaN; ``NuScenesDataset`` with
    ``mask_invalid_velocity=True`` turns invalid entries into NaN for masked
    training loss).
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
from pyquaternion import Quaternion
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_dianchuang_to_lmdb import fill_prev_next, load_gt_pkl  # noqa: E402
from convert_pse_human_to_fastbev import (  # noqa: E402
    CAM_NAMES,
    VAL_CLIPS,
    convert_frame,
    sort_by_scene_time,
)

SRC = "/data_nas/datasets/dianchuang/converted_pse/merged_training_data_333clips.pkl"
OLD_VAL = "/data1/ziyi/fastbev_train_data/dianchuang_pse_human_val.pkl"
OUT_DIR = "/data2/ziyi/fastbev_train_data"
PATH_FROM = "/Users/qianwang/Desktop/suzhen_vis/pse_500"
PATH_TO = "/data_nas/datasets/dianchuang/pse_500"
MISSING_VAL = "0918_191640_20260918_191640_sub_0342"


def rewrite_paths(src):
    for cam in src.get("cams", {}).values():
        path = cam.get("data_path") or ""
        if path.startswith(PATH_FROM):
            cam["data_path"] = PATH_TO + path[len(PATH_FROM):]


def ego2global_mat(info):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Quaternion(info["ego2global_rotation"]).rotation_matrix
    T[:3, 3] = np.asarray(info["ego2global_translation"], dtype=np.float64)
    return T


def ols_velocities_for_track(times_s, xyz_g, half_window=2):
    """Symmetric windowed OLS slope d(xyz_g)/dt for a continuous track."""
    n = len(times_s)
    v_g = np.full((n, 3), np.nan, dtype=np.float64)
    if n < 2:
        return v_g
    t = np.asarray(times_s, dtype=np.float64)
    p = np.asarray(xyz_g, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        tw = t[lo:hi]
        pw = p[lo:hi]
        tc = tw - tw.mean()
        denom = float(np.dot(tc, tc))
        if denom < 1e-8:
            continue
        pc = pw - pw.mean(axis=0, keepdims=True)
        v_g[i] = (tc[:, None] * pc).sum(axis=0) / denom
    return v_g


def assign_hungarian_tracks(frames, max_gap_s=0.5):
    """Build per-frame integer track_ids via global-XY class-consistent matching."""
    next_id = 1
    prev_xyz = None
    prev_names = None
    prev_tids = None
    prev_ts = None

    for info in frames:
        boxes = np.asarray(info["gt_boxes"], dtype=np.float64)
        names = np.asarray(info["gt_names"], dtype=object)
        n = len(boxes)
        ts = float(info["timestamp"]) / 1e6
        if n == 0:
            info["track_ids"] = np.zeros((0,), dtype=np.int64)
            prev_xyz = None
            continue
        T_e2g = ego2global_mat(info)
        xyz_h = np.concatenate([boxes[:, :3], np.ones((n, 1))], axis=1)
        xyz_g = (T_e2g @ xyz_h.T).T[:, :3]

        tids = np.full((n,), -1, dtype=np.int64)
        if prev_xyz is not None and prev_ts is not None:
            dt = ts - prev_ts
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
        for i in range(n):
            if tids[i] < 0:
                tids[i] = next_id
                next_id += 1
        info["track_ids"] = tids
        prev_xyz = xyz_g
        prev_names = names
        prev_tids = tids
        prev_ts = ts


def detect_stuck_can_frames(frames, span=5, ego_spd_thr=1.0, static_dp_thr=0.05, min_tracks=3, static_frac_thr=0.5):
    """Detect frames where CAN ego speed is frozen >1 m/s while ego is actually stopped.

    When ego is truly stationary at a red light, static objects have dp_ego/dt == 0.
    If ego2global is advancing > 1 m/s anyway (stuck CAN bus speed, e.g. 6.11 m/s
    in 20260923_000023_sub_0318), global differentiation injects fake +ego_spd into
    every static object. Flag those frames so their velocity targets are masked out.
    """
    n_f = len(frames)
    stuck = np.zeros((n_f,), dtype=bool)
    if n_f < 2:
        return stuck
    for fi in range(n_f):
        lo = max(0, fi - span)
        hi = min(n_f - 1, fi + span)
        if hi <= lo:
            continue
        f_lo, f_hi = frames[lo], frames[hi]
        dt = (f_hi["timestamp"] - f_lo["timestamp"]) / 1e6
        if dt <= 1e-3:
            continue
        ego_dp = np.linalg.norm(
            np.asarray(f_hi["ego2global_translation"], dtype=np.float64)
            - np.asarray(f_lo["ego2global_translation"], dtype=np.float64)
        )
        ego_spd = ego_dp / dt
        if ego_spd <= ego_spd_thr:
            continue
        t_lo = np.asarray(f_lo.get("track_ids", []), dtype=np.int64).reshape(-1)
        t_hi = np.asarray(f_hi.get("track_ids", []), dtype=np.int64).reshape(-1)
        if len(t_lo) == 0 or len(t_hi) == 0:
            continue
        map_lo = {int(t): idx for idx, t in enumerate(t_lo) if int(t) >= 0}
        b_lo = np.asarray(f_lo["gt_boxes"], dtype=np.float64)
        b_hi = np.asarray(f_hi["gt_boxes"], dtype=np.float64)
        n_tot = 0
        n_zero = 0
        for idx_hi, t in enumerate(t_hi):
            tid = int(t)
            if tid < 0 or tid not in map_lo:
                continue
            idx_lo = map_lo[tid]
            dp = float(np.linalg.norm(b_hi[idx_hi, :2] - b_lo[idx_lo, :2])) / dt
            n_tot += 1
            if dp < static_dp_thr:
                n_zero += 1
        if n_tot >= min_tracks and (n_zero / float(n_tot)) >= static_frac_thr:
            stuck[fi] = True
    return stuck


def compute_scene_velocities(frames, half_window=2, max_gap_s=0.5, max_speed=40.0):
    """Fill smoothed ego-frame gt_velocity, gt_boxes[:, 7:9], gt_velocity_valid."""
    frames.sort(key=lambda x: x["timestamp"])
    stuck_mask = detect_stuck_can_frames(frames)
    # Collect per-track observations: (frame_idx, box_idx, ts_s, xyz_g)
    track_obs = defaultdict(list)
    R_e2g_list = []

    for fi, info in enumerate(frames):
        T_e2g = ego2global_mat(info)
        R_e2g_list.append(T_e2g[:3, :3])
        boxes = np.asarray(info["gt_boxes"], dtype=np.float64)
        n = len(boxes)
        info["gt_velocity"] = np.zeros((n, 2), dtype=np.float32)
        info["gt_velocity_valid"] = np.zeros((n,), dtype=bool)
        info["can_pose_stuck"] = bool(stuck_mask[fi])
        if n == 0 or stuck_mask[fi]:
            continue
        tids = np.asarray(info.get("track_ids", []), dtype=np.int64).reshape(-1)
        if len(tids) != n:
            continue
        ts = float(info["timestamp"]) / 1e6
        xyz_h = np.concatenate([boxes[:, :3], np.ones((n, 1))], axis=1)
        xyz_g = (T_e2g @ xyz_h.T).T[:, :3]
        for bi in range(n):
            tid = int(tids[bi])
            if tid < 0:
                continue
            track_obs[tid].append((fi, bi, ts, xyz_g[bi]))

    for tid, obs in track_obs.items():
        if len(obs) < 2:
            continue
        # Split on temporal gaps > max_gap_s or non-increasing timestamps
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
            if len(sub) < 2:
                continue
            ts_arr = [x[2] for x in sub]
            xyz_arr = [x[3] for x in sub]
            v_g = ols_velocities_for_track(ts_arr, xyz_arr, half_window=half_window)
            for (fi, bi, _ts, _xyz), vg in zip(sub, v_g):
                if not np.all(np.isfinite(vg)):
                    continue
                v_ego = R_e2g_list[fi].T @ vg
                speed = float(np.hypot(v_ego[0], v_ego[1]))
                if speed > max_speed:
                    continue
                frames[fi]["gt_velocity"][bi] = v_ego[:2].astype(np.float32)
                frames[fi]["gt_velocity_valid"][bi] = True

    for info in frames:
        boxes = np.asarray(info["gt_boxes"], dtype=np.float32)
        if len(boxes):
            if boxes.shape[1] == 7:
                boxes = np.concatenate([boxes, info["gt_velocity"]], axis=1)
            else:
                boxes = boxes.copy()
                boxes[:, 7:9] = info["gt_velocity"]
            info["gt_boxes"] = boxes
    return int(stuck_mask.sum())


def summarize(name, infos):
    n_box = 0
    n_valid = 0
    speeds = []
    for info in infos:
        v = np.asarray(info["gt_velocity"], dtype=np.float32)
        m = np.asarray(info["gt_velocity_valid"], dtype=bool)
        n_box += len(m)
        n_valid += int(m.sum())
        if m.any():
            speeds.append(np.linalg.norm(v[m], axis=1))
    sp = np.concatenate(speeds) if speeds else np.zeros((0,), dtype=np.float32)
    static = float((sp < 0.5).mean()) if len(sp) else 0.0
    low = float(((sp >= 0.5) & (sp < 5.0)).mean()) if len(sp) else 0.0
    high = float((sp >= 5.0).mean()) if len(sp) else 0.0
    pcts = np.percentile(sp, [25, 50, 75, 90, 99]) if len(sp) else []
    n_stuck_frames = sum(1 for info in infos if info.get("can_pose_stuck", False))
    print(
        f"[{name}] frames={len(infos)} clips={len({x['scene_token'] for x in infos})} "
        f"stuck_can_frames={n_stuck_frames} "
        f"boxes={n_box} vel_valid={n_valid} ({100.0 * n_valid / max(n_box, 1):.1f}%)"
    )
    print(
        f"  speed buckets: <0.5={100*static:.1f}%  0.5-5={100*low:.1f}%  >=5={100*high:.1f}% "
        f"| p25/50/75/90/99={np.round(pcts, 2)}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--old-val", default=OLD_VAL)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--half-window", type=int, default=2)
    ap.add_argument("--max-gap-s", type=float, default=0.5)
    ap.add_argument("--max-speed", type=float, default=40.0)
    args = ap.parse_args()

    gt = load_gt_pkl(args.src)
    src_infos = gt["infos"] if isinstance(gt, dict) else gt
    print("source frames", len(src_infos), flush=True)

    kept = []
    missing = 0
    for i, src in enumerate(src_infos):
        rewrite_paths(src)
        info = convert_frame(src)
        for cam in CAM_NAMES:
            if not os.path.isfile(info["cams"][cam]["data_path"]):
                missing += 1
                break
        else:
            tids = src.get("track_ids")
            if tids is not None and len(tids) == len(info["gt_boxes"]):
                info["track_ids"] = np.asarray(tids, dtype=np.int64)
            else:
                info["track_ids"] = np.full((len(info["gt_boxes"]),), -1, dtype=np.int64)
            kept.append(info)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(src_infos)} kept={len(kept)} missing_img={missing}", flush=True)

    kept = sort_by_scene_time(kept)

    # Compute smooth ego-frame velocity per scene using human track_ids
    by_scene = defaultdict(list)
    for info in kept:
        by_scene[info["scene_token"]].append(info)
    for sc, frames in by_scene.items():
        compute_scene_velocities(
            frames,
            half_window=args.half_window,
            max_gap_s=args.max_gap_s,
            max_speed=args.max_speed,
        )

    present = set(by_scene.keys())
    val_set = set(VAL_CLIPS)
    absent = sorted(val_set - present)
    if absent != [MISSING_VAL]:
        raise SystemExit(f"unexpected missing val clips: {absent}")

    train = [x for x in kept if x["scene_token"] not in val_set]
    val = [x for x in kept if x["scene_token"] in val_set]

    # Add legacy sub_0342 val clip with Hungarian-tracked smooth velocity
    with open(args.old_val, "rb") as f:
        old_val = pickle.load(f)["infos"]
    old_0342 = [x for x in old_val if x["scene_token"] == MISSING_VAL]
    if len(old_0342) != 100:
        raise SystemExit(f"old sub_0342 frames {len(old_0342)}")
    old_0342.sort(key=lambda x: x["timestamp"])
    assign_hungarian_tracks(old_0342, max_gap_s=args.max_gap_s)
    compute_scene_velocities(
        old_0342,
        half_window=args.half_window,
        max_gap_s=args.max_gap_s,
        max_speed=args.max_speed,
    )
    val.extend(old_0342)
    val = sort_by_scene_time(val)

    fill_prev_next(train)
    fill_prev_next(val)

    os.makedirs(args.out_dir, exist_ok=True)
    meta = {
        "version": "beijing",
        "source": args.src,
        "val_clips": list(VAL_CLIPS),
        "val_0342": "copied from previous val pkl; Hungarian-tracked OLS velocity",
        "path_rewrite": [PATH_FROM, PATH_TO],
        "velocity_method": f"global_ols_w{args.half_window}_to_ego",
        "velocity_frame": "ego_abs",
        "max_gap_s": args.max_gap_s,
        "max_speed_mps": args.max_speed,
    }
    train_path = os.path.join(args.out_dir, "dianchuang_human333_vel_train.pkl")
    val_path = os.path.join(args.out_dir, "dianchuang_human333_vel_val.pkl")
    with open(train_path, "wb") as f:
        pickle.dump({"infos": train, "metadata": meta}, f, protocol=4)
    with open(val_path, "wb") as f:
        pickle.dump({"infos": val, "metadata": meta}, f, protocol=4)

    summarize("train", train)
    summarize("val", val)
    print("missing_img", missing)
    print("wrote", train_path)
    print("wrote", val_path)


if __name__ == "__main__":
    main()
