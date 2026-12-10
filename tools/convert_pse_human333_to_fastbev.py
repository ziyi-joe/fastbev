#!/usr/bin/env python3
"""Convert the 333-clip Dianchuang human pkl into FastBEV train/val infos.

Image paths in the pkl point at a Mac desktop copy. They are rewritten onto
/data_nas/datasets/dianchuang/pse_500. The fixed 8-clip val list stays out of
training. sub_0342 is not in this update, so its frames are copied from the
previous val pkl.
"""
from __future__ import annotations

import os
import pickle
import sys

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


def main():
    gt = load_gt_pkl(SRC)
    src_infos = gt["infos"] if isinstance(gt, dict) else gt
    print("source frames", len(src_infos))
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
            kept.append(info)
        if (i + 1) % 4000 == 0:
            print("  %d/%d kept=%d missing_img=%d" % (
                i + 1, len(src_infos), len(kept), missing))
    kept = sort_by_scene_time(kept)
    present = set(x["scene_token"] for x in kept)
    val_set = set(VAL_CLIPS)
    absent = sorted(val_set - present)
    if absent != [MISSING_VAL]:
        raise SystemExit("unexpected missing val clips: %s" % absent)
    train = [x for x in kept if x["scene_token"] not in val_set]
    val = [x for x in kept if x["scene_token"] in val_set]
    with open(OLD_VAL, "rb") as f:
        old_val = pickle.load(f)["infos"]
    old_0342 = [x for x in old_val if x["scene_token"] == MISSING_VAL]
    if len(old_0342) != 100:
        raise SystemExit("old sub_0342 frames %d" % len(old_0342))
    val.extend(old_0342)
    fill_prev_next(train)
    fill_prev_next(val)
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = {
        "version": "beijing",
        "source": SRC,
        "val_clips": list(VAL_CLIPS),
        "val_0342": "copied from previous val pkl; not in the 333-clip update",
        "path_rewrite": [PATH_FROM, PATH_TO],
    }
    train_path = os.path.join(OUT_DIR, "dianchuang_human333_train.pkl")
    val_path = os.path.join(OUT_DIR, "dianchuang_human333_val.pkl")
    with open(train_path, "wb") as f:
        pickle.dump({"infos": train, "metadata": meta}, f, protocol=4)
    with open(val_path, "wb") as f:
        pickle.dump({"infos": val, "metadata": meta}, f, protocol=4)
    print("train", len(train), "clips", len(set(x["scene_token"] for x in train)))
    print("val", len(val), "clips", len(set(x["scene_token"] for x in val)))
    print("missing_img", missing)
    print("wrote", train_path)
    print("wrote", val_path)


if __name__ == "__main__":
    main()
