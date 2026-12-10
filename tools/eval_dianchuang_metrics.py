#!/usr/bin/env python3
"""Comprehensive 4D evaluation on the fixed 8-clip Dianchuang human val set.

Metrics reported (excluding general_object label 3 from means):
  1. Overall & per-class center-distance mAP @ (0.5, 1.0, 2.0, 4.0) m
     (exact same protocol as eval_one.py).
  2. Range-stratified mAP & Recall@2m: 0-30m, 30-60m, 60-100m.
  3. Localization TP errors (dist < 2.0m): ATE, ATE_x, ATE_y, AOE_deg, ASE
     overall and per range bucket.
  4. Direct velocity TP errors (dist < 2.0m, valid GT velocity only):
     AVE (L2 m/s), AVE_x, AVE_y, speed_MAE, speed_RMSE overall and per GT speed
     bucket: static (<0.5 m/s), low (0.5-5 m/s), high (>=5 m/s).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from tqdm import tqdm

sys.path.insert(0, "/root/ziyi/fastbev")
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model

DEFAULT_CFG = (
    "/root/ziyi/fastbev/configs/fastbev/exp/paper/"
    "fastbev_m0_r18_s256x704_dianchuang_human333_ft.py"
)
DEFAULT_ANN = "/data2/ziyi/fastbev_train_data/dianchuang_human333_vel_val.pkl"
NAMES = {0: "big_car", 1: "small_car", 2: "pedestrian"}
DISTS = (0.5, 1.0, 2.0, 4.0)
RANGES = (("0-30m", 0.0, 30.0), ("30-60m", 30.0, 60.0), ("60-100m", 60.0, 100.0))
SPEED_BUCKETS = (
    ("static(<0.5)", 0.0, 0.5),
    ("low(0.5-5)", 0.5, 5.0),
    ("high(>=5)", 5.0, 1e9),
)
IGNORE = 3


def _range_mask(xy, rmin, rmax):
    if rmin is None:
        return np.ones((len(xy),), dtype=bool)
    x = xy[:, 0]
    return (x >= rmin) & (x < rmax)


def ap_one(preds, gts, label, dist, rmin=None, rmax=None):
    scores, tps, fps = [], [], []
    total = 0
    for g in gts:
        g_mask = g["labels"] == label
        if rmin is not None and np.any(g_mask):
            g_xy = g["centers"][g_mask]
            total += int(_range_mask(g_xy, rmin, rmax).sum())
        else:
            total += int(np.sum(g_mask))
    if total == 0:
        return None, 0.0

    for p, g in zip(preds, gts):
        p_mask = p["labels"] == label
        if rmin is not None and np.any(p_mask):
            p_idx = np.where(p_mask)[0]
            p_idx = p_idx[_range_mask(p["centers"][p_idx], rmin, rmax)]
        else:
            p_idx = np.where(p_mask)[0]
        if len(p_idx) == 0:
            continue

        g_mask = g["labels"] == label
        if rmin is not None and np.any(g_mask):
            g_idx = np.where(g_mask)[0]
            g_idx = g_idx[_range_mask(g["centers"][g_idx], rmin, rmax)]
        else:
            g_idx = np.where(g_mask)[0]

        p_centers = torch.from_numpy(p["centers"][p_idx])
        p_score = p["scores"][p_idx]
        if len(g_idx) == 0:
            n = len(p_idx)
            fps.extend([1] * n)
            tps.extend([0] * n)
            scores.extend(p_score.tolist())
            continue
        g_centers = torch.from_numpy(g["centers"][g_idx])
        dists = torch.cdist(p_centers, g_centers, p=2)
        matched = set()
        for idx in np.argsort(-p_score):
            min_dist, argmin = dists[idx].min(dim=0)
            if float(min_dist) < dist and int(argmin) not in matched:
                tps.append(1)
                fps.append(0)
                matched.add(int(argmin))
            else:
                tps.append(0)
                fps.append(1)
            scores.append(float(p_score[idx]))

    if not scores:
        return 0.0, 0.0
    order = np.argsort(-np.asarray(scores))
    tp = np.cumsum(np.asarray(tps, dtype=np.float64)[order])
    fp = np.cumsum(np.asarray(fps, dtype=np.float64)[order])
    rec = tp / total
    prec = tp / np.maximum(tp + fp, 1e-12)
    ap = float(np.trapz(prec, rec)) if len(rec) else 0.0
    max_rec = float(rec[-1]) if len(rec) else 0.0
    return ap, max_rec


def angle_diff_deg(a, b):
    d = (a - b + np.pi) % (2.0 * np.pi) - np.pi
    return np.abs(np.degrees(d))


def scale_error(p_dims, g_dims):
    # 1 - 3D aligned IoU of dimensions (l, w, h)
    inter = np.prod(np.minimum(p_dims, g_dims), axis=-1)
    vp = np.prod(np.maximum(p_dims, 1e-4), axis=-1)
    vg = np.prod(np.maximum(g_dims, 1e-4), axis=-1)
    iou = inter / np.maximum(vp + vg - inter, 1e-6)
    return 1.0 - iou


def compute_tp_errors(preds, gts, match_dist=2.0):
    """Collect per-TP localization and velocity errors for dist < match_dist."""
    rows = []
    for p, g in zip(preds, gts):
        for lab in NAMES:
            p_idx = np.where(p["labels"] == lab)[0]
            g_idx = np.where(g["labels"] == lab)[0]
            if len(p_idx) == 0 or len(g_idx) == 0:
                continue
            p_c = torch.from_numpy(p["centers"][p_idx])
            g_c = torch.from_numpy(g["centers"][g_idx])
            p_sc = p["scores"][p_idx]
            dists = torch.cdist(p_c, g_c, p=2)
            matched = set()
            for k in np.argsort(-p_sc):
                md, arg = dists[k].min(dim=0)
                if float(md) < match_dist and int(arg) not in matched:
                    matched.add(int(arg))
                    pi = int(p_idx[k])
                    gi = int(g_idx[int(arg)])
                    pt = p["tensor"][pi]
                    gt = g["tensor"][gi]
                    dx = abs(float(pt[0] - gt[0]))
                    dy = abs(float(pt[1] - gt[1]))
                    ate = float(np.hypot(dx, dy))
                    aoe = float(angle_diff_deg(float(pt[6]), float(gt[6])))
                    ase = float(scale_error(pt[3:6][None], gt[3:6][None])[0])
                    pv = pt[7:9] if len(pt) >= 9 else np.zeros(2, dtype=np.float32)
                    gv = gt[7:9] if len(gt) >= 9 else np.full(2, np.nan, dtype=np.float32)
                    vel_ok = bool(np.all(np.isfinite(gv)))
                    rows.append({
                        "label": lab,
                        "gx": float(gt[0]),
                        "ate": ate,
                        "ate_x": dx,
                        "ate_y": dy,
                        "aoe_deg": aoe,
                        "ase": ase,
                        "vel_ok": vel_ok,
                        "pv": pv,
                        "gv": gv,
                    })

    def _agg_loc(sub):
        if not sub:
            return {"n_tp": 0}
        return {
            "n_tp": len(sub),
            "ATE": float(np.mean([r["ate"] for r in sub])),
            "ATE_x": float(np.mean([r["ate_x"] for r in sub])),
            "ATE_y": float(np.mean([r["ate_y"] for r in sub])),
            "AOE_deg": float(np.mean([r["aoe_deg"] for r in sub])),
            "ASE": float(np.mean([r["ase"] for r in sub])),
        }

    def _agg_vel(sub):
        vsub = [r for r in sub if r["vel_ok"]]
        if not vsub:
            return {"n_tp": 0}
        pv = np.stack([r["pv"] for r in vsub], axis=0)
        gv = np.stack([r["gv"] for r in vsub], axis=0)
        dv = pv - gv
        l2 = np.linalg.norm(dv, axis=1)
        pspd = np.linalg.norm(pv, axis=1)
        gspd = np.linalg.norm(gv, axis=1)
        spd_err = pspd - gspd
        return {
            "n_tp": len(vsub),
            "AVE": float(np.mean(l2)),
            "AVE_x": float(np.mean(np.abs(dv[:, 0]))),
            "AVE_y": float(np.mean(np.abs(dv[:, 1]))),
            "speed_MAE": float(np.mean(np.abs(spd_err))),
            "speed_RMSE": float(np.sqrt(np.mean(spd_err ** 2))),
            "pred_speed_mean": float(np.mean(pspd)),
            "gt_speed_mean": float(np.mean(gspd)),
        }

    loc = {"overall": _agg_loc(rows), "by_range": {}, "by_class": {}}
    for rname, rmin, rmax in RANGES:
        loc["by_range"][rname] = _agg_loc(
            [r for r in rows if rmin <= r["gx"] < rmax]
        )
    for lab, cname in NAMES.items():
        loc["by_class"][cname] = _agg_loc([r for r in rows if r["label"] == lab])

    vel = {"overall": _agg_vel(rows), "by_speed": {}, "by_range": {}, "by_class": {}}
    for sname, smin, smax in SPEED_BUCKETS:
        vel["by_speed"][sname] = _agg_vel(
            [
                r
                for r in rows
                if r["vel_ok"] and smin <= float(np.linalg.norm(r["gv"])) < smax
            ]
        )
    for rname, rmin, rmax in RANGES:
        vel["by_range"][rname] = _agg_vel(
            [r for r in rows if rmin <= r["gx"] < rmax]
        )
    for lab, cname in NAMES.items():
        vel["by_class"][cname] = _agg_vel([r for r in rows if r["label"] == lab])

    return loc, vel


def evaluate_predictions(preds, gts):
    # 1. Overall mAP
    per = {}
    means = []
    for lab, name in NAMES.items():
        dist_ap = {}
        rec2 = 0.0
        for d in DISTS:
            ap, rec = ap_one(preds, gts, lab, d)
            dist_ap[str(d)] = ap
            if d == 2.0:
                rec2 = rec
        vals = [v for v in dist_ap.values() if v is not None]
        mean = float(np.mean(vals)) if vals else None
        per[name] = {"AP": mean, "AP_dist": dist_ap, "Recall@2m": rec2}
        if mean is not None:
            means.append(mean)
    overall_map = float(np.mean(means)) if means else 0.0

    # 2. Range-stratified mAP
    by_range = {}
    for rname, rmin, rmax in RANGES:
        r_per = {}
        r_means = []
        for lab, name in NAMES.items():
            d_aps = []
            rec2 = 0.0
            for d in DISTS:
                ap, rec = ap_one(preds, gts, lab, d, rmin, rmax)
                if ap is not None:
                    d_aps.append(ap)
                if d == 2.0:
                    rec2 = rec
            rmean = float(np.mean(d_aps)) if d_aps else None
            r_per[name] = {"AP": rmean, "Recall@2m": rec2}
            if rmean is not None:
                r_means.append(rmean)
        by_range[rname] = {
            "mAP": float(np.mean(r_means)) if r_means else 0.0,
            "per_class": r_per,
        }

    # 3 & 4. Localization & Velocity TP errors
    loc, vel = compute_tp_errors(preds, gts, match_dist=2.0)
    return {
        "mAP": overall_map,
        "per_class": per,
        "by_range": by_range,
        "localization": loc,
        "velocity": vel,
    }


def print_report(tag, res):
    print(f"\n==================== {tag} ====================")
    pc = res["per_class"]
    print(
        f"Overall mAP: {res['mAP']:.4f} | "
        + "  ".join(
            f"{k}={pc[k]['AP']:.4f} (R@2m={pc[k]['Recall@2m']:.3f})"
            for k in ("small_car", "big_car", "pedestrian")
            if pc[k]["AP"] is not None
        )
    )
    print("Range-stratified mAP:")
    for rname, rd in res["by_range"].items():
        rpc = rd["per_class"]
        print(
            f"  {rname:8s}: mAP={rd['mAP']:.4f} | "
            + "  ".join(
                f"{k}={rpc[k]['AP']:.4f}(R={rpc[k]['Recall@2m']:.2f})"
                for k in ("small_car", "big_car", "pedestrian")
                if rpc[k]["AP"] is not None
            )
        )
    lo = res["localization"]["overall"]
    if lo["n_tp"]:
        print(
            f"Localization (dist<2m, n={lo['n_tp']}): "
            f"ATE={lo['ATE']:.3f}m (dx={lo['ATE_x']:.3f}m, dy={lo['ATE_y']:.3f}m) "
            f"AOE={lo['AOE_deg']:.1f}deg ASE={lo['ASE']:.3f}"
        )
        for rname, rl in res["localization"]["by_range"].items():
            if rl["n_tp"]:
                print(
                    f"  {rname:8s} (n={rl['n_tp']:4d}): "
                    f"ATE={rl['ATE']:.3f}m (dx={rl['ATE_x']:.3f}, dy={rl['ATE_y']:.3f}) "
                    f"AOE={rl['AOE_deg']:.1f}deg"
                )
    vo = res["velocity"]["overall"]
    if vo["n_tp"]:
        print(
            f"Velocity (valid GT, n={vo['n_tp']}): "
            f"AVE={vo['AVE']:.3f}m/s (dvx={vo['AVE_x']:.3f}, dvy={vo['AVE_y']:.3f}) "
            f"spd_MAE={vo['speed_MAE']:.3f} spd_RMSE={vo['speed_RMSE']:.3f} "
            f"(pred_mean={vo['pred_speed_mean']:.2f} vs gt_mean={vo['gt_speed_mean']:.2f})"
        )
        for sname, sv in res["velocity"]["by_speed"].items():
            if sv["n_tp"]:
                print(
                    f"  {sname:14s} (n={sv['n_tp']:4d}): "
                    f"AVE={sv['AVE']:.3f}m/s spd_MAE={sv['speed_MAE']:.3f} "
                    f"spd_RMSE={sv['speed_RMSE']:.3f} "
                    f"(pred={sv['pred_speed_mean']:.2f} vs gt={sv['gt_speed_mean']:.2f})"
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="Path to FastBEV checkpoint .pth")
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--ann", default=DEFAULT_ANN)
    ap.add_argument("--vel-sidecar", default="", help="Optional ego velocity sidecar pkl (e.g. for qirui_test.lmdb)")
    ap.add_argument("--ignore-vel-prefix", default="", help="Comma-separated scene_token prefixes excluded from AVE only")
    ap.add_argument("--out", default="", help="Optional output JSON path")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--score-thr", type=float, default=None)
    args = ap.parse_args()

    os.chdir("/root/ziyi/fastbev")
    cfg = Config.fromfile(args.cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    if args.score_thr is not None:
        cfg.model.test_cfg.score_thr = args.score_thr
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = args.ann
    cfg.data.test.mask_invalid_velocity = True
    cfg.data.test.ignore_velocity_versions = None
    if args.vel_sidecar:
        cfg.data.test.velocity_sidecars = [args.vel_sidecar]
    else:
        cfg.data.test.velocity_sidecars = None
    cfg.data.workers_per_gpu = args.workers

    ignore_vel_prefixes = [p.strip() for p in args.ignore_vel_prefix.split(",") if p.strip()]

    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=args.workers, dist=False, shuffle=False
    )
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu")
    torch.cuda.set_device(args.gpu)
    model = MMDataParallel(model, device_ids=[args.gpu]).eval()

    preds, gts = [], []
    for idx, data in enumerate(tqdm(loader, total=len(dataset), desc=os.path.basename(args.ckpt))):
        with torch.no_grad():
            result, _bev, _inst = model(return_loss=False, rescale=True, **data)
        labels = result[0]["labels_3d"].cpu().numpy()
        scores = result[0]["scores_3d"].cpu().numpy()
        boxes = result[0]["boxes_3d"]
        keep = np.where(labels != IGNORE)[0]
        p_boxes = boxes[keep]
        p_centers = p_boxes.gravity_center[:, :2].detach().cpu().numpy().astype(np.float32)
        p_tensor = p_boxes.tensor.detach().cpu().numpy().astype(np.float32)
        # Replace xyz with gravity_center for consistent ATE_x/ATE_y
        if len(p_tensor):
            p_tensor[:, :2] = p_centers

        gt_labels = data["gt_labels_3d"].data[0][0].cpu().numpy()
        gt_boxes = data["gt_bboxes_3d"].data[0][0]
        g_keep = np.where(gt_labels != IGNORE)[0]
        g_boxes = gt_boxes[g_keep]
        g_centers = g_boxes.gravity_center[:, :2].detach().cpu().numpy().astype(np.float32)
        g_tensor = g_boxes.tensor.detach().cpu().numpy().astype(np.float32)
        if len(g_tensor):
            g_tensor[:, :2] = g_centers
            if ignore_vel_prefixes:
                sc_tok = str(dataset.data_infos[idx].get("scene_token", ""))
                if any(sc_tok.startswith(pref) for pref in ignore_vel_prefixes):
                    g_tensor[:, 7:9] = np.nan

        preds.append({
            "centers": p_centers,
            "tensor": p_tensor,
            "scores": scores[keep],
            "labels": labels[keep],
        })
        gts.append({
            "centers": g_centers,
            "tensor": g_tensor,
            "labels": gt_labels[g_keep],
        })

    res = evaluate_predictions(preds, gts)
    res["ckpt"] = args.ckpt
    res["cfg"] = args.cfg
    res["ann"] = args.ann
    res["frames"] = len(preds)
    print_report(os.path.basename(os.path.dirname(args.ckpt)) + "/" + os.path.basename(args.ckpt), res)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print("Wrote", args.out)


if __name__ == "__main__":
    main()
