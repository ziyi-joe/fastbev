#!/usr/bin/env python3
"""Render top-vs-bottom visual comparison of two FastBEV checkpoints on val clips.

Follows work_dirs/1115_dc_pse_human_ft/vis_first_last.py layout:
  Each row = [FRONT (960x540) | FRONT_30 (960x540) | BEV (360x540)]
  Top row    = Model A (e.g. 1115_dc_pse_human_ft/epoch_4.pth)
  Bottom row = Model B (e.g. 1128_step2_clean_vel/epoch_3.pth)

Enhancements over vis_first_last.py:
  - Overlays subtle dashed GT boxes on BEV for direct FP/FN/localization inspection
  - Draws direct predicted velocity arrows (0.6 s horizon) on BEV & prints speed (m/s)
    on camera boxes so direct velocity quality is immediately visible
  - Saves both stacked MP4 and representative keyframe PNGs.
"""
from __future__ import annotations

import argparse
import io
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from tqdm import tqdm

sys.path.insert(0, "/root/ziyi/fastbev")
from mmdet3d.core.bbox import xywhr2xyxyr
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.ops.iou3d.iou3d_utils import nms_gpu
from tools.vis_dianchuang import draw_bev, draw_boxes_on_image

CROSS_CLASS_IOU = 0.1
DEFAULT_CFG = (
    "/root/ziyi/fastbev/configs/fastbev/exp/paper/"
    "fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py"
)
DEFAULT_ANN = "/data2/ziyi/fastbev_train_data/dianchuang_human333_vel_val.pkl"


def cross_class_nms(boxes_3d, labels, scores, iou_thr=CROSS_CLASS_IOU, device=None):
    n = int(boxes_3d.tensor.shape[0])
    if n <= 1:
        return boxes_3d, labels, scores, 0
    scores_t = (
        scores.detach().float()
        if torch.is_tensor(scores)
        else torch.as_tensor(scores, dtype=torch.float32)
    )
    dev = device if device is not None else torch.device("cuda")
    bev = xywhr2xyxyr(boxes_3d.bev.to(dev))
    keep = nms_gpu(bev, scores_t.to(dev).reshape(-1), iou_thr)
    keep_box = keep.to(boxes_3d.tensor.device)
    if torch.is_tensor(labels):
        labels = labels[keep.to(labels.device)]
    else:
        labels = np.asarray(labels)[keep.cpu().numpy()]
    scores_t = scores_t[keep.to(scores_t.device)]
    return boxes_3d[keep_box], labels, scores_t, n - int(keep.shape[0])


def _draw_gt_and_vel_on_bev(ax, gt_boxes, pred_boxes, pred_scores):
    """Overlay subtle dashed GT boxes and predicted velocity arrows on BEV."""
    bottom_idx = [0, 2, 6, 4, 0]
    if gt_boxes is not None and len(gt_boxes) > 0:
        gc = gt_boxes.corners.detach().cpu().numpy()
        for i in range(len(gc)):
            xs = gc[i, bottom_idx, 0]
            ys = gc[i, bottom_idx, 1]
            ax.plot(-ys, xs, color="#FFFFFF", linestyle="--", linewidth=0.9, alpha=0.45, zorder=2)

    if pred_boxes is not None and len(pred_boxes) > 0:
        pt = pred_boxes.tensor.detach().cpu().numpy()
        pc = pred_boxes.gravity_center[:, :2].detach().cpu().numpy()
        if pt.shape[1] >= 9:
            for i in range(len(pt)):
                vx, vy = float(pt[i, 7]), float(pt[i, 8])
                spd = float(np.hypot(vx, vy))
                if spd >= 0.5:
                    # BEV x = -y_ego, BEV y = x_ego; arrow length = 0.6 s displacement
                    x0, y0 = -float(pc[i, 1]), float(pc[i, 0])
                    dx, dy = -vy * 0.6, vx * 0.6
                    ax.arrow(
                        x0, y0, dx, dy,
                        head_width=0.7, head_length=0.9,
                        fc="#FF4081", ec="#FF4081", linewidth=1.3,
                        length_includes_head=True, zorder=8,
                    )


def render_row(dataset, model, index, frame_in_clip, tag, device):
    data = collate([dataset[index]], samples_per_gpu=1)
    with torch.no_grad():
        result, _bev, _inst = model(return_loss=False, rescale=True, **data)
    boxes, labels, scores, _dropped = cross_class_nms(
        result[0]["boxes_3d"],
        result[0]["labels_3d"],
        result[0]["scores_3d"],
        device=device,
    )
    gt_boxes = data["gt_bboxes_3d"].data[0][0]
    gt_labels = data["gt_labels_3d"].data[0][0].cpu().numpy()
    if len(gt_labels):
        g_keep = np.where(gt_labels != 3)[0]
        gt_boxes = gt_boxes[g_keep]

    # Build velocities list [(vx, vy, speed)] for draw_boxes_on_image
    pt = boxes.tensor.detach().cpu().numpy() if len(boxes) else np.zeros((0, 9))
    vel_list = []
    if len(pt) and pt.shape[1] >= 9:
        for i in range(len(pt)):
            vx, vy = float(pt[i, 7]), float(pt[i, 8])
            spd = float(np.hypot(vx, vy))
            vel_list.append((vx, vy, spd) if spd >= 0.3 else None)
    else:
        vel_list = None

    metas = data["img_metas"].data[0][0]
    names = [x["filename"] for x in metas["img_info"][:2]]
    raw = dataset.data_infos[index]
    panels = []
    for cam_i, name in enumerate(names):
        img = cv2.imread(name)
        if img is None:
            continue
        ego2cam = data["ego2cam"][cam_i]
        if torch.is_tensor(ego2cam):
            ego2cam = ego2cam.cpu().numpy()
        ego2cam = np.asarray(ego2cam[0] if ego2cam.ndim == 3 else ego2cam, np.float32)
        cam_name = ("FRONT", "FRONT_30")[cam_i]
        K = np.asarray(raw["cams"][cam_name]["cam_intrinsic"], np.float32)[:3, :3]
        draw_boxes_on_image(img, boxes, labels, scores, ego2cam, K, velocities=vel_list)
        cv2.putText(img, cam_name, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        panels.append(cv2.resize(img, (960, 540)))

    fig, ax = plt.subplots(figsize=(4, 8), dpi=90)
    draw_bev(ax, boxes, labels, scores)
    _draw_gt_and_vel_on_bev(ax, gt_boxes, boxes, scores)
    ax.set_xlim(-30, 30)
    ax.set_ylim(-5, 80)
    ax.set_aspect("equal")
    ax.set_facecolor("#1a1a1a")
    ax.set_title("BEV (dashed=GT, pink=vel)", color="white", fontsize=8, pad=4)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    bev_arr = cv2.imdecode(np.frombuffer(buf.read(), np.uint8), cv2.IMREAD_COLOR)
    bev = cv2.resize(bev_arr, (360, 540))

    canvas = np.concatenate(panels + [bev], axis=1)
    cv2.rectangle(canvas, (0, 0), (680, 42), (0, 0, 0), -1)
    cv2.putText(canvas, tag, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
    clip_lbl = f"{raw['scene_token']}  {frame_in_clip:03d}/100  n_det={len(boxes)}"
    cv2.putText(canvas, clip_lbl, (20, 522), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-ckpt", required=True)
    ap.add_argument("--top-tag", default="Top: 1115/epoch_4")
    ap.add_argument("--bot-ckpt", required=True)
    ap.add_argument("--bot-tag", default="Bottom: Step2/epoch_3")
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--ann", default=DEFAULT_ANN)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-name", default="val_first_vru_1115ep4_vs_step2ep3.mp4")
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument(
        "--clips",
        nargs="+",
        default=["0918_145324_sub_0082", "0918_191640_20260918_191640_sub_0342"],
    )
    ap.add_argument("--save-keyframes", nargs="*", type=int, default=[15, 65, 115, 165])
    args = ap.parse_args()

    os.chdir("/root/ziyi/fastbev")
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = Config.fromfile(args.cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    cfg.data.test.ann_file = args.ann
    cfg.data.test.mask_invalid_velocity = True
    cfg.data.test.ignore_velocity_versions = None
    cfg.data.test.velocity_sidecars = None

    dataset = build_dataset(cfg.data.test)
    infos = dataset.data_infos
    order = []
    for token in args.clips:
        ids = [i for i, x in enumerate(infos) if x["scene_token"] == token]
        if not ids:
            raise SystemExit(f"Clip {token} not found in {args.ann}")
        print(f"clip {token}: {len(ids)} frames")
        order.extend((idx, k + 1) for k, idx in enumerate(ids))

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(args.gpu)

    model_top = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model_top, args.top_ckpt, map_location="cpu")
    model_top = MMDataParallel(model_top, device_ids=[args.gpu]).eval()

    model_bot = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model_bot, args.bot_ckpt, map_location="cpu")
    model_bot = MMDataParallel(model_bot, device_ids=[args.gpu]).eval()

    out_mp4 = os.path.join(args.out_dir, args.out_name)
    writer = None
    kf_set = set(args.save_keyframes or [])

    for seq_i, (index, frame_in_clip) in enumerate(tqdm(order, desc="vis_compare")):
        top = render_row(dataset, model_top, index, frame_in_clip, args.top_tag, device)
        bot = render_row(dataset, model_bot, index, frame_in_clip, args.bot_tag, device)
        # Thin white divider bar between top and bottom
        div = np.full((4, top.shape[1], 3), 220, dtype=np.uint8)
        stacked = np.concatenate([top, div, bot], axis=0)
        if writer is None:
            h, w = stacked.shape[:2]
            writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
            if not writer.isOpened():
                raise SystemExit("VideoWriter failed")
        writer.write(stacked)
        if seq_i in kf_set:
            kf_path = os.path.join(
                args.out_dir, f"keyframe_{seq_i:03d}_{infos[index]['scene_token']}_f{frame_in_clip:03d}.png"
            )
            cv2.imwrite(kf_path, stacked)
            print("saved keyframe", kf_path, flush=True)

    writer.release()
    print(f"Wrote {out_mp4} ({len(order)} frames)")


if __name__ == "__main__":
    main()
