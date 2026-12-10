#!/usr/bin/env python3
"""Portable FastBEV 3D detection-box inference + visualization.

Runs the detector on a FastBEV annotation pkl, projects the predicted 3D
boxes onto the FRONT / FRONT_30 camera images, renders a BEV top-down panel,
and writes one combined JPG per frame.

Portability notes (safe to copy to another machine):

* ``--checkpoint`` and ``--ann-file`` are required; no machine paths are
  hard-coded. ``--config`` defaults to the in-repo config.
* The annotation pkl stores *absolute* image ``data_path``s. If they do not
  exist here, use ``--remap OLD=NEW`` (prefix rewrite) or ``--image-root DIR``
  (flat ``DIR/<basename>.jpg`` fallback). The pkl is re-written with resolved
  paths to ``--work-dir`` and used for inference.

Extrinsic comparison mode:

* ``--new-extrinsic-dir DIR`` loads a second set of camera extrinsics (the
  ``camera_extrinsic_cam_{2mp,8mp}_from_points.json`` produced by
  ``extrinsic_from_points.py``), rebuilds the calibration, re-runs inference,
  and stacks the results: OLD (pkl) row on top, NEW (from_points) row on the
  bottom. Each row keeps the current FRONT | FRONT_30 | BEV order.
* Extrinsic JSON convention: ``P_cam = R @ P_vehicle + t`` with
  ``x-front / y-left / z-up`` vehicle frame, translation in mm
  (``t = -R @ camera_position_in_vehicle``). In this dataset the pkl treats
  lidar == ego, so we write ``sensor2ego = sensor2lidar = (Rᵀ, C)`` where
  ``R`` is ``rotation_matrix`` and ``C`` is ``camera_position_in_vehicle``/1000.

By default this renders the far-distance demo case: clip
``0918_145324_sub_0254`` (frames 127-140), where the 2MP wide FRONT camera
has no near car but the 8MP tele FRONT_30 camera still sees cars 60-100 m
down the lane. Pass ``--start-frame 0 --max-frames -1`` to render the whole
pkl instead.

Examples
--------
    # Default far-distance demo case (frames 127-140)
    python tools/vis_3d_boxes.py \
        --checkpoint /path/epoch_3.pth --ann-file /path/val.pkl --draw-gt

    # Single row (old extrinsics), first 20 frames
    python tools/vis_3d_boxes.py \
        --checkpoint /path/epoch_3.pth \
        --ann-file /path/val.pkl --max-frames 20 --draw-gt

    # Old vs new extrinsics, stacked top/bottom
    python tools/vis_3d_boxes.py \
        --checkpoint /path/epoch_3.pth --ann-file /path/val.pkl \
        --new-extrinsic-dir /data_nas/wangqian/tmp/ \
        --max-frames 20 --draw-gt
"""

import argparse
import copy
import json
import os
import pickle
import sys
import tempfile

import cv2
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from pyquaternion import Quaternion
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from tools.vis_dianchuang import (  # noqa: E402
    BOX_EDGES, CLASS_NAMES, clip_line_at_camera_plane, clip_line_to_img_bounds,
    compute_box_corners, draw_boxes_on_image, get_camera_lidar2camera,
    lidar2camera_coords, load_pkl_compat, project_camera_to_img,
    render_bev_to_array)

DEFAULT_CONFIG = (
    'configs/fastbev/exp/paper/'
    'fastbev_m0_r18_s256x704_dianchuang_human333_vel_ft.py')

# Camera name -> new-extrinsic JSON file inside --new-extrinsic-dir.
NEW_EXTRINSIC_FILES = {
    'FRONT': 'camera_extrinsic_cam_2mp_from_points.json',
    'FRONT_30': 'camera_extrinsic_cam_8mp_from_points.json',
}

# Default "far-distance" demo case. In dianchuang_pse_human_val.pkl the clip
# 0918_145324_sub_0254 (frames 100-199) has the strongest split between the
# 2MP wide FRONT camera and the 8MP tele FRONT_30 camera. Frames 127-140 are
# its longest contiguous run where the wide camera sees NO car within 30 m /
# +-44 deg while 2-3 cars still sit 60-100 m down the lane (tele front).
DEFAULT_START_FRAME = 127
DEFAULT_MAX_FRAMES = 14


# ──────────────────────────────────────────────────────────────────────────
# Image-path remapping (make the pkl usable on a different machine)
# ──────────────────────────────────────────────────────────────────────────
def _iter_cam_dicts(infos):
    """Yield every ``cams`` dict in the pkl, including prev/next neighbours."""
    for info in infos:
        yield info.get('cams', {})
        for key in ('prev', 'next'):
            adj = info.get(key)
            if isinstance(adj, dict):
                yield adj.get('cams', {})
            elif isinstance(adj, (list, tuple)):
                for a in adj:
                    if isinstance(a, dict):
                        yield a.get('cams', {})


def _apply_prefix_maps(path, maps):
    for old, new in maps:
        if old and path.startswith(old):
            return new + path[len(old):]
    return path


def remap_annotation_paths(ann_file, out_path, prefix_maps=(), image_root=None):
    """Resolve stored image paths and re-serialise the pkl to ``out_path``.

    Resolution order per ``data_path``:
      1. apply ``--remap`` prefix rewrites;
      2. if the candidate exists, keep it;
      3. else if ``--image-root`` is given, try ``<root>/<basename>``.

    Returns ``(total, missing_paths)``.
    """
    data = load_pkl_compat(ann_file)
    total = 0
    missing = []
    for cams in _iter_cam_dicts(data['infos']):
        for cam in cams.values():
            p = cam.get('data_path')
            if not p:
                continue
            total += 1
            cand = _apply_prefix_maps(p, prefix_maps)
            if os.path.exists(cand):
                cam['data_path'] = cand
                continue
            if image_root:
                flat = os.path.join(image_root,
                                    cand.replace('\\', '/').split('/')[-1])
                if os.path.exists(flat):
                    cam['data_path'] = flat
                    continue
            cam['data_path'] = cand
            missing.append(cand)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return total, missing


# ──────────────────────────────────────────────────────────────────────────
# New-extrinsic loading / pkl patching (comparison mode)
# ──────────────────────────────────────────────────────────────────────────
def load_new_extrinsics(extr_dir, cam_names):
    """Load the from-points extrinsics and convert to sensor2ego form.

    Returns ``{cam_name: dict(R_ec, C, quat)}`` for the cameras we can map.
    """
    out = {}
    for cam in cam_names:
        fn = NEW_EXTRINSIC_FILES.get(cam)
        if fn is None:
            print(f'  New extrinsic: no JSON mapping for camera {cam!r}, '
                  'keeping old calibration for it')
            continue
        path = os.path.join(extr_dir, fn)
        if not os.path.exists(path):
            print(f'  New extrinsic: file not found {path}, '
                  f'keeping old calibration for {cam!r}')
            continue
        with open(path, 'r') as f:
            j = json.load(f)
        R_ce = np.asarray(j['rotation_matrix'], dtype=np.float64)  # veh->cam
        C = np.asarray(j['camera_position_in_vehicle'],
                       dtype=np.float64) / 1000.0  # mm -> m (ego frame)
        R_ec = R_ce.T  # cam -> ego (sensor2ego rotation)
        quat = Quaternion(matrix=R_ec).elements  # [w, x, y, z]
        out[cam] = dict(R_ec=R_ec, C=C, quat=quat)
        print(f'  New extrinsic {cam}: C={np.round(C, 3)} m, '
              f'rot applied ({fn})')
    return out


def write_new_extrinsic_pkl(ann_file, out_path, cam_to_extr):
    """Write a copy of the pkl with current-frame cams re-calibrated.

    The pkl stores ``sensor2lidar == sensor2ego`` (lidar treated as ego), so
    both are set to ``(R_ec, C)`` for each remapped camera. Neighbour cams are
    left untouched: the sequential pipeline only reads their ``data_path`` and
    ego poses, deriving neighbour camera geometry from the current frame.
    """
    data = load_pkl_compat(ann_file)
    n_frames = 0
    for info in data['infos']:
        hit = False
        for cam_name, cam in info.get('cams', {}).items():
            e = cam_to_extr.get(cam_name)
            if e is None:
                continue
            cam['sensor2lidar_rotation'] = e['R_ec'].copy()
            cam['sensor2lidar_translation'] = e['C'].copy()
            cam['sensor2ego_rotation'] = e['quat'].copy()
            cam['sensor2ego_translation'] = e['C'].copy()
            hit = True
        if hit:
            n_frames += 1
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return n_frames


# ──────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────
def draw_gt_boxes_on_image(img,
                           gt_boxes,
                           gt_labels,
                           lidar2camera,
                           intrinsic,
                           color=(255, 255, 255),
                           thickness=1):
    """Draw ground-truth 3D cuboids on a camera image (in place)."""
    if gt_boxes.shape[0] == 0:
        return
    h, w = img.shape[:2]
    corners = compute_box_corners(np.asarray(gt_boxes, dtype=np.float32))
    n = corners.shape[0]
    corners_cam = lidar2camera_coords(corners.reshape(-1, 3),
                                      lidar2camera).reshape(n, 8, 3)

    for i in range(n):
        for i1, i2 in BOX_EDGES:
            p1, p2, ok = clip_line_at_camera_plane(corners_cam[i, i1],
                                                   corners_cam[i, i2])
            if not ok:
                continue
            pts, _ = project_camera_to_img(np.array([p1, p2]), intrinsic)
            a, b, ok = clip_line_to_img_bounds(pts[0].astype(int),
                                               pts[1].astype(int), w, h)
            if ok:
                cv2.line(img, tuple(a), tuple(b), color, thickness)

        bottom = corners_cam[i, :4].mean(axis=0)  # bottom-face center
        if bottom[2] > 0.5:
            pt, valid = project_camera_to_img(bottom.reshape(1, 3), intrinsic)
            if valid[0]:
                tx, ty = int(pt[0, 0]), int(pt[0, 1])
                if 0 <= tx < w and 0 <= ty < h:
                    li = int(gt_labels[i])
                    name = CLASS_NAMES[li] if 0 <= li < len(CLASS_NAMES) \
                        else str(li)
                    cv2.putText(img, f'GT:{name}', (tx, ty - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def filter_detections(det, score_thr, exclude_idx):
    """Return (boxes, scores, labels) filtered by score and excluded classes."""
    boxes = det['boxes_3d']
    scores = det['scores_3d']
    labels = det['labels_3d']

    score_np = scores.cpu().numpy() if hasattr(scores, 'cpu') \
        else np.asarray(scores)
    mask = score_np > score_thr

    boxes = boxes[mask] if mask.sum() > 0 else boxes[:0]
    scores = scores[mask] if mask.sum() > 0 else scores[:0]
    labels = labels[mask] if mask.sum() > 0 else labels[:0]

    if exclude_idx:
        lab = labels.cpu().numpy() if hasattr(labels, 'cpu') \
            else np.asarray(labels)
        keep = np.array([int(l) not in exclude_idx for l in lab], dtype=bool)
        if keep.sum() > 0:
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
        else:
            boxes = boxes[:0]
            scores = scores[:0]
            labels = labels[:0]

    return boxes, scores, labels


def parse_exclude(tokens):
    """Parse ``--exclude-classes`` into a set of class indices."""
    exclude_idx = set()
    if not tokens:
        return exclude_idx
    for tok in tokens.split(','):
        tok = tok.strip()
        if tok in CLASS_NAMES:
            exclude_idx.add(CLASS_NAMES.index(tok))
        elif tok.isdigit():
            exclude_idx.add(int(tok))
    return exclude_idx


def get_gt(info):
    """Extract in-class GT boxes/labels from a pkl info dict."""
    if 'gt_boxes' not in info or len(info['gt_boxes']) == 0:
        return np.zeros((0, 9), dtype=np.float32), np.zeros((0,), np.int64)
    gt_boxes = np.asarray(info['gt_boxes'], dtype=np.float32)
    gt_names = info.get('gt_names', None)
    if gt_names is None:
        labels = -np.ones(len(gt_boxes), dtype=np.int64)
    else:
        labels = np.array([CLASS_NAMES.index(n) if n in CLASS_NAMES else -1
                           for n in gt_names], dtype=np.int64)
    keep = labels >= 0
    return gt_boxes[keep], labels[keep]


def parse_remaps(specs):
    """Parse repeated ``--remap OLD=NEW`` args into (old, new) tuples."""
    maps = []
    for spec in specs or []:
        if '=' not in spec:
            raise ValueError(f'--remap expects OLD=NEW, got {spec!r}')
        old, new = spec.split('=', 1)
        maps.append((old, new))
    return maps


def resolve_ann_file(args):
    """Return an annotation pkl whose image paths are valid on this machine."""
    prefix_maps = parse_remaps(args.remap)
    if not prefix_maps and not args.image_root:
        return args.ann_file  # paths assumed already valid

    work_dir = args.work_dir or tempfile.mkdtemp(prefix='fastbev_remap_')
    out_pkl = os.path.join(work_dir, 'infos_remap.pkl')
    total, missing = remap_annotation_paths(args.ann_file, out_pkl,
                                            prefix_maps, args.image_root)
    print(f'Remapped image paths: {total - len(missing)}/{total} resolved '
          f'-> {out_pkl}')
    if missing:
        print(f'ERROR: {len(missing)} image path(s) could not be resolved. '
              'Use --remap OLD=NEW or --image-root to point at the images.')
        for m in missing[:10]:
            print('   missing:', m)
        if not args.allow_missing:
            sys.exit(2)
    return out_pkl


# ──────────────────────────────────────────────────────────────────────────
# Inference + panel assembly
# ──────────────────────────────────────────────────────────────────────────
def run_infer(model, data):
    """Run one forward pass and return the per-sample detection dict."""
    with torch.no_grad():
        result = model(return_loss=False, rescale=True, **data)
    simple_out = result[0]
    bbox_results = simple_out[0] if isinstance(simple_out, tuple) \
        else simple_out
    return bbox_results[0]


def annotate_cameras(info, boxes, labels, scores, gt_boxes, gt_labels):
    """Return a list of annotated camera images (predictions + optional GT)."""
    imgs = []
    for cam_name in info['cams']:
        path = info['cams'][cam_name]['data_path']
        img = cv2.imread(path)
        if img is None:
            print(f'Warning: cannot read {path}')
            img = np.zeros((256, 704, 3), dtype=np.uint8)
        else:
            intrinsic = info['cams'][cam_name]['cam_intrinsic'].copy()
            lidar2cam = get_camera_lidar2camera(info, cam_name)
            if gt_boxes is not None and gt_boxes.shape[0] > 0:
                draw_gt_boxes_on_image(img, gt_boxes, gt_labels, lidar2cam,
                                       intrinsic)
            if len(boxes) > 0:
                draw_boxes_on_image(img, boxes, labels, scores, lidar2cam,
                                    intrinsic)
        cv2.putText(img, cam_name, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        imgs.append(img)
    return imgs


def build_row(imgs, boxes, labels, scores, args):
    """Horizontally concatenate resized camera panels + optional BEV panel."""
    panels = []
    for img in imgs:
        h, w = img.shape[:2]
        new_w = int(round(w * args.image_height / h))
        panels.append(cv2.resize(img, (new_w, args.image_height),
                                 interpolation=cv2.INTER_AREA))
    if not args.no_bev:
        bev_rgb = render_bev_to_array(boxes, labels, scores,
                                      bev_range=args.bev_range,
                                      out_size=args.image_height)
        panels.append(cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2BGR))
    return cv2.hconcat(panels)


def with_label_strip(row, text, color):
    """Prepend a thin coloured caption strip above a row image."""
    strip = np.zeros((28, row.shape[1], 3), dtype=np.uint8)
    cv2.putText(strip, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return np.vstack([strip, row])


def main():
    parser = argparse.ArgumentParser(
        description='Portable FastBEV 3D box inference + visualization.')
    parser.add_argument('--config', default=DEFAULT_CONFIG,
                        help='Config file (in-repo default)')
    parser.add_argument('--checkpoint', required=True,
                        help='Model checkpoint (.pth)')
    parser.add_argument('--ann-file', required=True,
                        help='FastBEV-format annotation pkl to infer on')
    parser.add_argument('--output-dir', default='./vis_3d_boxes_out',
                        help='Directory for the rendered frames')

    # Image-path remapping for a different machine
    parser.add_argument('--remap', action='append', metavar='OLD=NEW',
                        help='Prefix rewrite applied to stored image paths. '
                             'Repeatable.')
    parser.add_argument('--image-root', default=None,
                        help='Flat image dir; fallback <root>/<basename>.jpg')
    parser.add_argument('--work-dir', default=None,
                        help='Where to write derived pkls '
                             '(default: a temp dir)')
    parser.add_argument('--allow-missing', action='store_true',
                        help='Continue even if some image paths are missing')

    # Second (new) camera-extrinsic set -> old/new comparison
    parser.add_argument('--new-extrinsic-dir', default=None,
                        help='Dir with camera_extrinsic_cam_{2mp,8mp}'
                             '_from_points.json; enables OLD/NEW comparison')

    # Frame selection / rendering. Defaults point at the far-distance demo
    # case (see DEFAULT_START_FRAME / DEFAULT_MAX_FRAMES); pass --start-frame 0
    # --max-frames -1 to render everything.
    parser.add_argument('--start-frame', type=int, default=DEFAULT_START_FRAME)
    parser.add_argument('--max-frames', type=int, default=DEFAULT_MAX_FRAMES,
                        help='Max frames to render (-1 = all)')
    parser.add_argument('--score-thr', type=float, default=0.3)
    parser.add_argument('--bev-range', type=float, default=50.0,
                        help='BEV plot depth/width in metres')
    parser.add_argument('--image-height', type=int, default=400,
                        help='Pixel height of each camera/BEV panel')
    parser.add_argument('--no-bev', action='store_true',
                        help='Skip the BEV panel (camera views only)')
    parser.add_argument('--draw-gt', action='store_true',
                        help='Overlay GT boxes (white) on camera views')
    parser.add_argument('--exclude-classes', default=None,
                        help='Comma-separated class names/indices to drop, '
                             'e.g. "general_object" or "3"')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    exclude_idx = parse_exclude(args.exclude_classes)

    ann_file = resolve_ann_file(args)

    # ── Optionally build a second pkl with the new extrinsics ──
    new_ann_file = None
    if args.new_extrinsic_dir:
        raw = load_pkl_compat(ann_file)
        cam_names = list(raw['infos'][0]['cams'].keys())
        print('Loading new extrinsics from '
              f'{args.new_extrinsic_dir} (cams: {cam_names}) ...')
        cam_to_extr = load_new_extrinsics(args.new_extrinsic_dir, cam_names)
        if not cam_to_extr:
            print('ERROR: no usable new-extrinsic JSON found; aborting.')
            sys.exit(2)
        work_dir = args.work_dir or tempfile.mkdtemp(prefix='fastbev_extr_')
        new_ann_file = os.path.join(work_dir, 'infos_new_extrinsic.pkl')
        n = write_new_extrinsic_pkl(ann_file, new_ann_file, cam_to_extr)
        print(f'Wrote recalibrated pkl ({n} frames) -> {new_ann_file}')

    # ── Config / datasets / model ──
    cfg = Config.fromfile(args.config)
    if cfg.get('custom_imports', None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg['custom_imports'])
    cfg.model.train_cfg = None

    old_test = copy.deepcopy(cfg.data.test)
    old_test.ann_file = ann_file
    old_test.test_mode = True
    print(f'Config : {args.config}')
    print(f'Ckpt   : {args.checkpoint}')
    print(f'Data   : {ann_file}')
    print('Building old dataset ...')
    old_ds = build_dataset(old_test)
    old_loader = build_dataloader(old_ds, samples_per_gpu=1,
                                  workers_per_gpu=args.workers, dist=False,
                                  shuffle=False)

    new_ds = new_loader = None
    if new_ann_file is not None:
        new_test = copy.deepcopy(cfg.data.test)
        new_test.ann_file = new_ann_file
        new_test.test_mode = True
        print('Building new-extrinsic dataset ...')
        new_ds = build_dataset(new_test)
        new_loader = build_dataloader(new_ds, samples_per_gpu=1,
                                      workers_per_gpu=args.workers, dist=False,
                                      shuffle=False)

    print('Building model ...')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[args.gpu])
    model.eval()

    total = len(old_loader)
    end_idx = total if args.max_frames < 0 else min(
        args.max_frames + args.start_frame, total)
    compare = new_loader is not None
    print(f"Rendering frames {args.start_frame}..{end_idx - 1} "
          f"({end_idx - args.start_frame} frames, "
          f"{'OLD vs NEW' if compare else 'single'}) -> {args.output_dir}/")

    iterator = zip(old_loader, new_loader) if compare else \
        ((d,) for d in old_loader)
    for i, batch in enumerate(tqdm(iterator, total=end_idx)):
        if i < args.start_frame:
            continue
        if i >= end_idx:
            break

        old_info = old_ds.data_infos[i]
        gt_boxes, gt_labels = get_gt(old_info) if args.draw_gt else (None, None)

        # Old-extrinsic inference + row
        det_old = run_infer(model, batch[0])
        b_old, s_old, l_old = filter_detections(det_old, args.score_thr,
                                                exclude_idx)
        imgs_old = annotate_cameras(old_info, b_old, l_old, s_old,
                                    gt_boxes, gt_labels)
        row_old = build_row(imgs_old, b_old, l_old, s_old, args)

        if not compare:
            cv2.imwrite(os.path.join(args.output_dir, f'{i:06d}.jpg'),
                        row_old)
            continue

        # New-extrinsic inference + row
        new_info = new_ds.data_infos[i]
        det_new = run_infer(model, batch[1])
        b_new, s_new, l_new = filter_detections(det_new, args.score_thr,
                                                exclude_idx)
        imgs_new = annotate_cameras(new_info, b_new, l_new, s_new,
                                    gt_boxes, gt_labels)
        row_new = build_row(imgs_new, b_new, l_new, s_new, args)

        out = np.vstack([
            with_label_strip(row_old, 'OLD extrinsics (pkl)', (0, 255, 255)),
            with_label_strip(row_new, 'NEW extrinsics (from_points)',
                             (0, 255, 0)),
        ])
        cv2.imwrite(os.path.join(args.output_dir, f'{i:06d}.jpg'), out)

    print(f'Done. Visualizations saved to {args.output_dir}/')


if __name__ == '__main__':
    main()
