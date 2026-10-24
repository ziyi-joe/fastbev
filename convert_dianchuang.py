#!/usr/bin/env python3
"""Convert dianchuang raw road-test data to FastBEV inference format.

Two front cameras:
  image0.bin  -> Camera0 (2MP wide)   -> "FRONT"
  image1.bin  -> Camera1 (8MP tele)   -> "FRONT_30"

Raw data (one set of files per frame, named by timestamp):
  <ts>.image0.bin   RGB image, 704x256 (interleaved), 540672 bytes
  <ts>.image1.bin   RGB image, 704x256 (interleaved), 540672 bytes
  <ts>.cur_vel.bin  float32 forward velocity (m/s)
  <ts>.yawrate.bin  float32 yaw rate (rad/s, not used by the model)

Calibration (JSON, per camera):
  - Intrinsics: camera_matrix calibrated at 1920x1088; here scaled to 704x256
    with separate x/y ratios (non-square pixels).
  - Extrinsics: OpenCV convention  X_cam = R @ X_veh + t ; vehicle frame origin
    at the rear-axle center, X=forward, Y=left, Z=up, units mm.
    sensor2ego_rotation   = R^T        (as [w,x,y,z] quaternion)
    sensor2ego_translation = camera_position_in_vehicle / 1000   (m)

Output:
  <out>/images/<ts>_image0.jpg, <ts>_image1.jpg
  <out>/dianchuang_infos.pkl          (nuScenes-compatible, for FastBEV)

Dependencies: numpy + opencv-python only (no scipy / tqdm).
"""

import argparse
import json
import os
import pickle

import cv2
import numpy as np

IMG_W, IMG_H = 704, 256         # raw AEBS image resolution
RGB_SIZE = IMG_W * IMG_H * 3     # bytes per image
CALIB_W, CALIB_H = 1920, 1088    # calibration resolution

CAM_NAMES = ['FRONT', 'FRONT_30']
CAM_VIEW = {'FRONT': 'image0', 'FRONT_30': 'image1'}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def scale_intrinsic(K, src_w, src_h, dst_w, dst_h):
    """Scale a 3x3 intrinsic matrix to a new resolution (per-axis ratio)."""
    sx, sy = dst_w / src_w, dst_h / src_h
    K = np.array(K, dtype=np.float32)
    K[0] *= sx   # fx, cx
    K[1] *= sy   # fy, cy
    return K


def rot2quat(R):
    """3x3 rotation matrix -> [w, x, y, z] quaternion (Shepperd's method)."""
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    return [float(w), float(x), float(y), float(z)]


def build_camera(intrinsic_path, extrinsic_path):
    """Build the FastBEV camera dict for one camera (FRONT or FRONT_30)."""
    K = scale_intrinsic(load_json(intrinsic_path)['camera_matrix'],
                        CALIB_W, CALIB_H, IMG_W, IMG_H)

    ex = load_json(extrinsic_path)
    R_veh2cam = np.array(ex['rotation_matrix'], dtype=np.float32)
    cam_pos = np.array(ex['camera_position_in_vehicle'], dtype=np.float32)
    # Standard OpenCV camera convention; no unroll needed.
    R_cam2ego = R_veh2cam.T
    t_cam2ego = cam_pos / 1000.0   # mm -> m

    return {
        'cam_intrinsic': K,
        'sensor2lidar_rotation': R_cam2ego.copy(),
        'sensor2lidar_translation': t_cam2ego.astype(np.float32),
        'sensor2ego_rotation': rot2quat(R_cam2ego),
        'sensor2ego_translation': t_cam2ego.astype(np.float32),
    }


def convert(data_dir, out_dir, cams, start_frame, num_frames, fps):
    img_dir = os.path.join(out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)

    timestamps = sorted({int(f.split('.')[0]) for f in os.listdir(data_dir)})
    end = len(timestamps) if num_frames <= 0 else min(
        len(timestamps), start_frame + num_frames)
    timestamps = timestamps[max(0, start_frame):end]

    frame_us = 1.0 / fps * 1e6
    infos, skipped = [], 0

    for n, ts in enumerate(timestamps):
        imgs, ok = {}, True
        for cam in CAM_NAMES:
            view = CAM_VIEW[cam]
            jpg = os.path.join(img_dir, f'{ts}_{view}.jpg')
            if not os.path.exists(jpg):
                raw = np.fromfile(os.path.join(data_dir, f'{ts}.{view}.bin'),
                                  dtype=np.uint8)
                if raw.size != RGB_SIZE:
                    ok = False
                    break
                rgb = raw.reshape(IMG_H, IMG_W, 3)
                cv2.imwrite(jpg, rgb[:, :, ::-1])   # RGB -> BGR
            imgs[cam] = jpg

        if not ok:
            skipped += 1
            continue

        vel = np.fromfile(os.path.join(data_dir, f'{ts}.cur_vel.bin'),
                          dtype=np.float32)[0]

        cams_dict = {}
        for cam in CAM_NAMES:
            c = cams[cam]
            cams_dict[cam] = {
                'data_path': imgs[cam],
                'sensor2lidar_rotation': c['sensor2lidar_rotation'].copy(),
                'sensor2lidar_translation': c['sensor2lidar_translation'].copy(),
                'sensor2ego_rotation': c['sensor2ego_rotation'].copy(),
                'sensor2ego_translation': c['sensor2ego_translation'].copy(),
                'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],
                'ego2global_translation': [0.0, 0.0, 0.0],
                'cam_intrinsic': c['cam_intrinsic'].copy(),
            }

        # prev/next are frame indices, nearest first (matches the v2 converter).
        prev = [n - o for o in range(1, 8) if n - o >= 0] or None
        nxt = [n + o for o in range(1, 8)
               if n + o < len(timestamps)] or None

        infos.append({
            'token': str(ts),
            'version': 'beijing',
            'timestamp': float(ts) * frame_us,
            'velo': np.array([vel, 0.0], dtype=np.float32),
            'lidar_path': '',
            'cams': cams_dict,
            'lidar2ego_rotation': [1.0, 0.0, 0.0, 0.0],
            'lidar2ego_translation': [0.0, 0.0, 0.0],
            'ego2global_rotation': [1.0, 0.0, 0.0, 0.0],
            'ego2global_translation': [0.0, 0.0, 0.0],
            'lanes': [],
            'lane_types': [],
            'prev': prev,
            'next': nxt,
            'gt_boxes': np.zeros((0, 7), dtype=np.float32),
            'gt_names': [],
            'gt_velocity': np.zeros((0, 2), dtype=np.float32),
        })

        if (n + 1) % 200 == 0:
            print(f'  {n + 1}/{len(timestamps)} frames')

    with open(os.path.join(out_dir, 'dianchuang_infos.pkl'), 'wb') as f:
        pickle.dump({'infos': infos, 'metadata': {'version': 'beijing'}}, f)

    print(f'Done: {len(infos)} frames -> {out_dir}')
    if skipped:
        print(f'  skipped {skipped} bad frames')
    return len(infos)


def main():
    ap = argparse.ArgumentParser(
        description='Convert dianchuang raw data to FastBEV format')
    ap.add_argument('--data-dir', required=True,
                    help='raw .bin data directory')
    ap.add_argument('--output-dir', required=True,
                    help='output directory (images/ + dianchuang_infos.pkl)')
    ap.add_argument('--intrinsics-cam0', required=True,
                    help='FRONT (2MP) intrinsics JSON')
    ap.add_argument('--extrinsics-cam0', required=True,
                    help='FRONT (2MP) extrinsics JSON')
    ap.add_argument('--intrinsics-cam1', required=True,
                    help='FRONT_30 (8MP) intrinsics JSON')
    ap.add_argument('--extrinsics-cam1', required=True,
                    help='FRONT_30 (8MP) extrinsics JSON')
    ap.add_argument('--start-frame', type=int, default=0,
                    help='first frame index (default 0)')
    ap.add_argument('--num-frames', type=int, default=-1,
                    help='number of frames (-1 = all, default)')
    ap.add_argument('--fps', type=float, default=30.0,
                    help='frames per second (default 30)')
    args = ap.parse_args()

    cams = {
        'FRONT': build_camera(args.intrinsics_cam0, args.extrinsics_cam0),
        'FRONT_30': build_camera(args.intrinsics_cam1, args.extrinsics_cam1),
    }
    for name, c in cams.items():
        K = c['cam_intrinsic']
        t = c['sensor2ego_translation']
        print(f'{name}: fx={K[0, 0]:.2f} fy={K[1, 1]:.2f} '
              f'cx={K[0, 2]:.2f} cy={K[1, 2]:.2f} '
              f't=({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}) m')

    convert(args.data_dir, args.output_dir, cams,
            args.start_frame, args.num_frames, args.fps)


if __name__ == '__main__':
    main()
