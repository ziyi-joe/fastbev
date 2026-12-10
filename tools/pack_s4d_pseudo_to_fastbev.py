#!/usr/bin/env python3
"""Turn a Sparse4D pseudo-GT pkl into a FastBEV beijing infos pkl.

Boxes and lanes stay in the Qirui roof-lidar frame in the Sparse4D file.
This lifts them to ego, drops a lower-score vehicle box when a big_car and
small_car sit on the same object, and fills prev/next for temporal fusion.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_dianchuang_to_lmdb import (  # noqa: E402
    fill_prev_next,
    transform_boxes_lidar_to_ego,
    transform_lanes_lidar_to_ego,
)
from convert_pse_human_to_fastbev import (  # noqa: E402
    _quat_to_R,
    sort_by_scene_time,
)

VEHICLE = {"big_car", "small_car"}


class _CoreUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def load_pkl(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except ModuleNotFoundError as exc:
            if "numpy._core" not in str(exc):
                raise
    with open(path, "rb") as f:
        return _CoreUnpickler(f).load()


def cross_class_vehicle_nms(boxes, names, scores, dist_m):
    """Keep the higher score when a big_car and small_car share a center."""
    n = len(names)
    if n <= 1 or dist_m <= 0:
        return np.ones(n, dtype=bool)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    order = np.argsort(-scores)
    keep = np.ones(n, dtype=bool)
    xy = np.asarray(boxes[:, :2], dtype=np.float32)
    for a in order:
        if not keep[a] or names[a] not in VEHICLE:
            continue
        for b in order:
            if b == a or not keep[b] or names[b] not in VEHICLE:
                continue
            if names[a] == names[b]:
                continue
            if scores[b] > scores[a]:
                continue
            if float(np.hypot(xy[a, 0] - xy[b, 0], xy[a, 1] - xy[b, 1])) <= dist_m:
                keep[b] = False
    return keep


def convert_frame(src, cross_dist):
    l2e_r = src["lidar2ego_rotation"]
    l2e_t = np.asarray(src["lidar2ego_translation"], dtype=np.float32)
    boxes = np.asarray(src.get("gt_boxes", np.zeros((0, 7), np.float32)), dtype=np.float32)
    if boxes.size == 0:
        boxes = np.zeros((0, 7), dtype=np.float32)
    names = np.asarray(src.get("gt_names", np.array([], dtype=object)), dtype=object)
    scores = np.asarray(src.get("gt_scores", np.zeros((len(names),), np.float32)), dtype=np.float32)
    vel = np.asarray(src.get("gt_velocity", np.zeros((len(names), 2), np.float32)), dtype=np.float32)
    tracks = np.asarray(src.get("track_ids", src.get("instance_inds", np.arange(len(names)))), dtype=np.int64)
    if boxes.ndim == 1:
        boxes = boxes.reshape(0, 7)
    n = boxes.shape[0]
    if len(names) != n:
        names = np.array(["unknown"] * n, dtype=object)
    if scores.shape[0] != n:
        scores = np.zeros((n,), dtype=np.float32)
    if vel.shape[0] != n:
        vel = np.zeros((n, 2), dtype=np.float32)
    if tracks.shape[0] != n:
        tracks = np.arange(n, dtype=np.int64)
    if n and boxes.shape[1] == 7:
        boxes = np.concatenate([boxes, vel[:, :2]], axis=1)
    keep = cross_class_vehicle_nms(boxes, names, scores, cross_dist)
    boxes, names, scores, tracks = boxes[keep], names[keep], scores[keep], tracks[keep]
    boxes = transform_boxes_lidar_to_ego(boxes, l2e_r, l2e_t)
    if boxes.shape[0] == 0:
        boxes = np.zeros((0, 9), dtype=np.float32)
    elif boxes.shape[1] < 9:
        pad = np.zeros((boxes.shape[0], 9 - boxes.shape[1]), dtype=np.float32)
        boxes = np.concatenate([boxes, pad], axis=1)
    lanes, lane_types = transform_lanes_lidar_to_ego(
        src.get("lanes"), src.get("lane_types"), l2e_r, l2e_t
    )
    n = boxes.shape[0]
    ego_t = np.asarray(src["ego2global_translation"], dtype=np.float32).copy()
    ego_q = [float(v) for v in src["ego2global_rotation"]]
    ts_us = int(src["timestamp"])
    cams = {}
    for cam, src_cam in src["cams"].items():
        R = _quat_to_R(src_cam["sensor2ego_rotation"])
        t = np.asarray(src_cam["sensor2ego_translation"], dtype=np.float32).copy()
        cams[cam] = {
            "data_path": os.path.abspath(src_cam["data_path"]),
            "type": cam,
            "sample_data_token": "%s_%s" % (src["token"], cam),
            "sensor2ego_translation": t,
            "sensor2ego_rotation": [float(v) for v in src_cam["sensor2ego_rotation"]],
            "ego2global_translation": ego_t.copy(),
            "ego2global_rotation": list(ego_q),
            "timestamp": ts_us,
            "sensor2lidar_rotation": R,
            "sensor2lidar_translation": t.copy(),
            "cam_intrinsic": np.asarray(src_cam["cam_intrinsic"], dtype=np.float32).copy(),
            "distortion": np.zeros(5, dtype=np.float32),
        }
    return {
        "token": str(src["token"]),
        "timestamp": ts_us,
        "lidar_path": "",
        "scene_token": src.get("scene_token", ""),
        "version": "beijing",
        "cams": cams,
        "lidar2ego_rotation": [float(v) for v in l2e_r],
        "lidar2ego_translation": l2e_t.copy(),
        "ego2global_rotation": ego_q,
        "ego2global_translation": ego_t,
        "velo": np.zeros(2, dtype=np.float32),
        "gt_boxes": boxes.astype(np.float32),
        "gt_names": names,
        "gt_velocity": boxes[:, 7:9].copy() if n else np.zeros((0, 2), dtype=np.float32),
        "gt_scores": scores.astype(np.float32),
        "valid_flag": np.ones((n,), dtype=bool),
        "num_lidar_pts": np.ones((n,), dtype=np.int32),
        "num_radar_pts": np.zeros((n,), dtype=np.int32),
        "track_ids": tracks.astype(np.int64),
        "sweeps": [],
        "lanes": lanes,
        "lane_types": lane_types,
        "prev": None,
        "next": None,
        "ego_pose_valid": True,
        "pseudo_gt": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cross-dist", type=float, default=1.5)
    args = ap.parse_args()
    data = load_pkl(args.src)
    src_infos = data["infos"] if isinstance(data, dict) else data
    dropped = 0
    infos = []
    for src in src_infos:
        names_src = src.get("gt_names")
        before = 0 if names_src is None else len(names_src)
        info = convert_frame(src, args.cross_dist)
        dropped += before - len(info["gt_names"])
        infos.append(info)
    infos = sort_by_scene_time(infos)
    fill_prev_next(infos)
    names = {}
    lanes = {}
    for info in infos:
        for n in info["gt_names"]:
            names[str(n)] = names.get(str(n), 0) + 1
        for t in info["lane_types"]:
            lanes[str(t)] = lanes.get(str(t), 0) + 1
    meta = dict((data.get("metadata") if isinstance(data, dict) else {}) or {})
    meta.update(
        {
            "version": "beijing",
            "pseudo_gt": True,
            "fastbev": True,
            "cross_class_vehicle_dist_m": args.cross_dist,
            "frames": len(infos),
            "clips": len({x["scene_token"] for x in infos}),
        }
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"infos": infos, "metadata": meta}, f, protocol=4)
    print("frames", len(infos), "clips", meta["clips"], "cross_class_dropped", dropped)
    print("boxes", names)
    print("lanes", lanes)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
