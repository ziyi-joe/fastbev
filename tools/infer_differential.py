import numpy as np


vis_mode = False             # 用于可视化debug
def get_motion_transform(ego_v, ego_yawrate, dt):
    """
    计算从上一帧坐标系到当前帧坐标系的变换矩阵 (Ego Motion Compensation)
    """
    dx = ego_v * dt
    dtheta = ego_yawrate * dt
    transform = np.array([
        [np.cos(dtheta),  np.sin(dtheta), -dx * np.cos(dtheta)],
        [-np.sin(dtheta), np.cos(dtheta),  dx * np.sin(dtheta)],
        [0, 0, 1]
    ])
    return transform


def transform_points(points, transform_matrix):
    """
    points: (N, 2)
    transform_matrix: (3, 3)
    return: (N, 2) 转换到当前帧的点
    """
    if len(points) == 0:
        return points
    points_h = np.c_[points, np.ones(len(points))]
    # (3, 3) @ (3, N) -> (3, N) -> .T -> (N, 3)
    points_curr_h = (transform_matrix @ points_h.T).T
    return points_curr_h[:, :2]


def get_dist_cost(boxes_a, boxes_b):
    """计算欧式距离"""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.empty((len(boxes_a), len(boxes_b)))
    # boxes shape: (N, 2)
    diff = boxes_a[:, np.newaxis, :] - boxes_b[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=2))
    return dist


def greedy_linear_assignment(cost_matrix):
    """贪婪匹配"""
    if cost_matrix.size == 0:
        return np.array([]), np.array([])
    cost = cost_matrix.copy()
    rows, cols = cost.shape
    # 记录匹配结果
    row_ind = []
    col_ind = []
    # 矩阵排序，优先处理最小代价
    sorted_indices = np.argsort(cost, axis=None)
    # 使用 mask 标记已匹配的行和列
    row_covered = np.zeros(rows, dtype=bool)
    col_covered = np.zeros(cols, dtype=bool)
    for idx in sorted_indices:
        r = idx // cols
        c = idx % cols
        if row_covered[r] or col_covered[c]:
            continue
        # 记录匹配
        row_ind.append(r)
        col_ind.append(c)
        # 标记
        row_covered[r] = True
        col_covered[c] = True
        # 提前终止：如果所有行或所有列都已匹配
        if len(row_ind) >= min(rows, cols):
            break
    return np.array(row_ind), np.array(col_ind)


def get_system_aeb_level(cam_output):
    """取所有障碍物AEB_level的最大值，返回系统级AEB指令整数0-5。"""
    levels = cam_output.get('AEB_level', [])
    return int(max(levels)) if levels else 0


def estimate_abs_velocity(compensated_history, times, max_abs_vel=40.0):
    """Fit object absolute velocity in the current ego frame.

    ``compensated_history`` is already ego-motion compensated, so a parked
    car should stay put and a moving car traces a line. Short windows at
    30 fps are dominated by detection jitter / ID switches; gate those.
    """
    xs = np.asarray(compensated_history[:, 0], dtype=np.float64)
    ys = np.asarray(compensated_history[:, 1], dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    if n < 2:
        return 0.0, 0.0
    dt_span = float(times[-1] - times[0])
    if abs(dt_span) < 1e-6:
        return 0.0, 0.0

    disp = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    # Parked / jitter: displacement below ~1.2 m/s over the window
    if disp < max(0.5, 1.2 * abs(dt_span)):
        return 0.0, 0.0

    disp_vx = (xs[-1] - xs[0]) / dt_span
    disp_vy = (ys[-1] - ys[0]) / dt_span

    sum_t = np.sum(times)
    sum_t_sq = np.sum(times ** 2)
    denom = n * sum_t_sq - sum_t ** 2
    if abs(denom) < 1e-6:
        abs_vx, abs_vy = disp_vx, disp_vy
    else:
        abs_vx = (n * np.sum(times * xs) - sum_t * np.sum(xs)) / denom
        abs_vy = (n * np.sum(times * ys) - sum_t * np.sum(ys)) / denom

    ls_speed = float(np.hypot(abs_vx, abs_vy))
    disp_speed = float(np.hypot(disp_vx, disp_vy))
    # LS inflated by a single jump (ID switch) → trust endpoints
    if ls_speed > disp_speed * 1.8 + 2.0:
        abs_vx, abs_vy = disp_vx, disp_vy
        ls_speed = disp_speed

    x0 = xs.mean() - abs_vx * times.mean()
    y0 = ys.mean() - abs_vy * times.mean()
    rmse = float(np.sqrt(np.mean((xs - (abs_vx * times + x0)) ** 2
                                 + (ys - (abs_vy * times + y0)) ** 2)))
    if rmse > 1.2:
        if disp < max(0.8, 2.0 * abs(dt_span)):
            return 0.0, 0.0
        abs_vx, abs_vy = disp_vx, disp_vy
        ls_speed = disp_speed

    if ls_speed > max_abs_vel and ls_speed > 1e-6:
        s = max_abs_vel / ls_speed
        abs_vx *= s
        abs_vy *= s
    return float(abs_vx), float(abs_vy)


def parse_dump_timestamp(stem):
    """``7200.1790698425454`` -> unix seconds.

    The fractional stem is ``filename_timestamp_unix_ms`` written without a
    decimal point: 10 digits of seconds, then the fractional second.
    """
    if stem is None or '.' not in str(stem):
        return None
    frac = str(stem).split('.', 1)[1]
    if not frac.isdigit() or len(frac) < 13:
        return None
    seconds = int(frac[:10])
    micro = frac[10:]
    return seconds + int(micro) / float(10 ** len(micro))


def frame_period(prev_ts, ts, fallback=0.1):
    """Seconds between two dump timestamps. Out-of-range gaps use fallback."""
    if prev_ts is None or ts is None:
        return float(fallback)
    dt = float(ts) - float(prev_ts)
    if not np.isfinite(dt) or dt < 0.02 or dt > 0.5:
        return float(fallback)
    return dt


def yaw_delta_to_rate(yaw_delta, dt):
    """Convert a per-frame yaw increment (rad) into rad/s.

    Dianchuang ``yawrate.bin`` stores the same value as JSON ``yaw_delta``.
    Callers that do ``theta = yawrate * dt`` then recover the original increment.
    """
    dt = float(dt)
    if not np.isfinite(dt) or dt < 1e-4:
        dt = 0.1
    return float(yaw_delta) / dt


def level_from_ttc(ttc, ttc_w1, ttc_w2, ttc_b1, ttc_b2, ttc_b3):
    if ttc <= ttc_b3:
        return 5
    if ttc <= ttc_b2:
        return 4
    if ttc <= ttc_b1:
        return 3
    if ttc <= ttc_w2:
        return 2
    if ttc <= ttc_w1:
        return 1
    return 0


def reconcile_longitudinal_speed(rel_along, gap_samples,
                                 sep_thr=0.8, conflict=-2.0, urgent=-1.5):
    """Check fitted along-path relative speed against bumper-gap rate.

    ``gap_samples`` is ``[(time, gap_m), ...]`` on one track. A positive gap
    rate means the net gap is growing. Returns ``(used_rel_along, source)``.
    """
    rel_along = float(rel_along)
    if not gap_samples or len(gap_samples) < 4:
        return rel_along, 'fit'
    tail = gap_samples[-6:]
    times = np.asarray([item[0] for item in tail], dtype=np.float64)
    gaps = np.asarray([item[1] for item in tail], dtype=np.float64)
    span = float(times[-1] - times[0])
    if span < 0.25:
        return rel_along, 'fit'
    rate = float((gaps[-1] - gaps[0]) / span)
    step = np.diff(gaps)
    if rate > sep_thr and np.all(step > 0.02) and rel_along < conflict:
        return rate, 'gap_reject_fit'
    if rate < urgent and np.all(step < -0.02) and rate < rel_along - 0.5:
        return rate, 'gap_urgent'
    return rel_along, 'fit'


def _box_poly(cx, cy, dx, dy, yaw):
    """BEV footprint. dx is along the box x axis, matching LiDARInstance3DBoxes."""
    hl = max(float(dx), 0.4) * 0.5
    hw = max(float(dy), 0.4) * 0.5
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]],
                     dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    # Same right-multiply as mmdet3d rotation_3d_in_axis(axis=2).
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot + np.array([cx, cy], dtype=np.float64)


def _ego_poly(x, y, heading, front, rear, half_width):
    local = np.array([
        [front, half_width],
        [front, -half_width],
        [rear, -half_width],
        [rear, half_width],
    ], dtype=np.float64)
    c, s = np.cos(heading), np.sin(heading)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y], dtype=np.float64)


def _polygons_overlap(poly_a, poly_b):
    for src in (poly_a, poly_b):
        edges = np.roll(src, -1, axis=0) - src
        for edge in edges:
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = float(np.hypot(axis[0], axis[1]))
            if norm < 1e-8:
                continue
            axis /= norm
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            if proj_a.max() < proj_b.min() - 1e-4 or proj_b.max() < proj_a.min() - 1e-4:
                return False
    return True


def _reaches_front_bumper(box, ego_x, ego_y, heading, ego_front):
    """True when any target corner is at or beyond the front bumper."""
    c, s = np.cos(heading), np.sin(heading)
    rel = box - np.array([ego_x, ego_y], dtype=np.float64)
    local_x = c * rel[:, 0] + s * rel[:, 1]
    return bool(np.any(local_x >= ego_front - 0.2))


def _arc_path(speed, yawrate, horizon, step=0.05):
    n = int(np.floor(float(horizon) / step)) + 1
    times = np.arange(n, dtype=np.float64) * step
    speed = max(float(speed), 0.0)
    yawrate = float(yawrate)
    if abs(yawrate) < 1e-3 or speed < 0.5:
        xs = speed * times
        ys = np.zeros_like(times)
        headings = np.zeros_like(times)
    else:
        xs = (speed / yawrate) * np.sin(yawrate * times)
        ys = (speed / yawrate) * (1.0 - np.cos(yawrate * times))
        headings = yawrate * times
    return dict(t=times, x=xs, y=ys, h=headings, s=speed * times)


def _polyline_y(points, x_query, extra=4.0):
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 2:
        return None
    pts = pts[np.argsort(pts[:, 0])]
    if float(pts[-1, 0] - pts[0, 0]) < 6.0:
        return None
    if x_query < float(pts[0, 0]) - 1.0 or x_query > float(pts[-1, 0]) + extra:
        return None
    if x_query <= float(pts[0, 0]):
        p0, p1 = pts[0], pts[1]
    elif x_query >= float(pts[-1, 0]):
        p0, p1 = pts[-2], pts[-1]
    else:
        index = int(np.searchsorted(pts[:, 0], x_query))
        p0, p1 = pts[index - 1], pts[index]
    dx = float(p1[0] - p0[0])
    if abs(dx) < 1e-4:
        return float(p0[1])
    mix = (float(x_query) - float(p0[0])) / dx
    return float(p0[1] + mix * (p1[1] - p0[1]))


def _lane_candidates(lane_vectors):
    left, right = [], []
    for vector in lane_vectors or []:
        if vector.get('category') not in ('solid_lane', 'dashed_lane'):
            continue
        pts = np.asarray(vector.get('points'), dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 2:
            continue
        if float(pts[:, 0].max() - pts[:, 0].min()) < 8.0:
            continue
        near = pts[(pts[:, 0] > -2.0) & (pts[:, 0] < 25.0)]
        if len(near) == 0:
            near = pts
        y_mean = float(near[:, 1].mean())
        if y_mean > 0.5:
            left.append(pts)
        elif y_mean < -0.5:
            right.append(pts)
    return left, right


def _closest_line(candidates, x_query=6.0):
    best, best_abs = None, 1e9
    for pts in candidates:
        y_val = _polyline_y(pts, x_query, extra=8.0)
        if y_val is None:
            y_val = _polyline_y(pts, 0.0, extra=8.0)
        if y_val is None:
            continue
        if abs(y_val) < best_abs:
            best, best_abs = pts, abs(y_val)
    return best


def ego_crossing_lane(lane_vectors, ego_half_width=0.95, x_range=(0.0, 5.0)):
    """True when a lane line enters the ego body ahead of the origin."""
    x_min, x_max = x_range
    for vector in lane_vectors or []:
        if vector.get('category') not in ('solid_lane', 'dashed_lane'):
            continue
        points = np.asarray(vector.get('points'), dtype=np.float64)
        if points.ndim != 2 or len(points) < 2:
            continue
        for k in range(len(points) - 1):
            p0, p1 = points[k], points[k + 1]
            seg_len = float(np.hypot(*(p1 - p0)))
            if seg_len < 1e-6:
                continue
            n_steps = max(int(seg_len / 0.1), 1)
            mix = np.linspace(0.0, 1.0, n_steps + 1)
            interp = p0 + mix[:, None] * (p1 - p0)
            xs, ys = interp[:, 0], interp[:, 1]
            hit = (xs >= x_min) & (xs <= x_max) & (np.abs(ys) < ego_half_width)
            if np.any(hit):
                return True
    return False


def _lane_path(left, right, speed, horizon):
    x_end = max(8.0, min(80.0, max(speed, 1.0) * horizon))
    xs, ys = [], []
    for x_query in np.linspace(0.0, x_end, int(x_end / 0.5) + 1):
        y_left = _polyline_y(left, float(x_query), extra=6.0)
        y_right = _polyline_y(right, float(x_query), extra=6.0)
        if y_left is None or y_right is None:
            break
        if not (2.2 <= y_left - y_right <= 6.2):
            break
        xs.append(float(x_query))
        ys.append(0.5 * (y_left + y_right))
    if len(xs) < 4:
        return None
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64) - ys[0]
    seg = np.hypot(np.diff(xs), np.diff(ys))
    station = np.concatenate([[0.0], np.cumsum(seg)])
    headings = np.zeros_like(station)
    tangent = np.stack([np.diff(xs), np.diff(ys)], axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    headings[:-1] = np.arctan2(tangent[:, 1], tangent[:, 0])
    headings[-1] = headings[-2]
    if abs(float(headings[min(8, len(headings) - 1)])) > 0.8:
        return None
    headings = np.unwrap(headings)
    speed = max(float(speed), 0.5)
    t_of_s = station / speed
    horizon_lane = min(float(horizon), float(t_of_s[-1]))
    times = np.arange(0.0, horizon_lane + 1e-6, 0.05)
    if len(times) < 2:
        return None
    x_i = np.interp(times, t_of_s, xs)
    y_i = np.interp(times, t_of_s, ys)
    h_i = np.interp(times, t_of_s, headings)
    s_i = speed * times
    if times[-1] + 0.05 < horizon:
        extra = np.arange(times[-1] + 0.05, horizon + 1e-6, 0.05)
        dt_extra = extra - times[-1]
        c_end, s_end = np.cos(h_i[-1]), np.sin(h_i[-1])
        x_i = np.concatenate([x_i, x_i[-1] + speed * dt_extra * c_end])
        y_i = np.concatenate([y_i, y_i[-1] + speed * dt_extra * s_end])
        h_i = np.concatenate([h_i, np.full(len(extra), h_i[-1])])
        s_i = np.concatenate([s_i, s_i[-1] + speed * dt_extra])
        times = np.concatenate([times, extra])
    return dict(t=times, x=x_i, y=y_i, h=h_i, s=s_i)


def build_ego_path(speed, yawrate, lane_vectors, horizon, half_width):
    """Lane centerline when the ego is between a credible pair and not crossing.

    Otherwise a constant-curvature arc from speed and yaw rate. The lane path
    is anchored at the current origin so a sideways bias in the lines does not
    teleport the body.
    """
    yawrate = float(np.clip(yawrate, -1.0, 1.0))
    speed = float(speed)
    horizon = float(max(horizon, 0.5))
    arc = _arc_path(speed, yawrate, horizon)
    if ego_crossing_lane(lane_vectors, ego_half_width=half_width):
        return arc, 'yaw'
    lefts, rights = _lane_candidates(lane_vectors)
    left, right = _closest_line(lefts), _closest_line(rights)
    if left is None or right is None:
        return arc, 'yaw'
    y_left = _polyline_y(left, 0.0, extra=2.0)
    y_right = _polyline_y(right, 0.0, extra=2.0)
    y_left_far = _polyline_y(left, 8.0, extra=6.0)
    y_right_far = _polyline_y(right, 8.0, extra=6.0)
    if None in (y_left, y_right, y_left_far, y_right_far):
        return arc, 'yaw'
    width_near = y_left - y_right
    width_far = y_left_far - y_right_far
    if not (2.4 <= width_near <= 5.8 and 2.4 <= width_far <= 5.8):
        return arc, 'yaw'
    if not (y_right + 0.2 < 0.0 < y_left - 0.2):
        return arc, 'yaw'
    lane = _lane_path(left, right, speed, horizon)
    if lane is None:
        return arc, 'yaw'
    return lane, 'lane'


def _closest_on_path(path, px, py):
    dist2 = (path['x'] - px) ** 2 + (path['y'] - py) ** 2
    index = int(np.argmin(dist2))
    heading = float(path['h'][index])
    c, s = np.cos(heading), np.sin(heading)
    dx = float(px - path['x'][index])
    dy = float(py - path['y'][index])
    lateral = -s * dx + c * dy
    return float(path['s'][index]), lateral, index


def _overlap_ttc(path, center, dx, dy, yaw, abs_vel, ego_front, ego_rear,
                 half_width, horizon):
    vx, vy = float(abs_vel[0]), float(abs_vel[1])
    for index, t in enumerate(path['t']):
        if t > horizon + 1e-6:
            break
        box = _box_poly(center[0] + vx * t, center[1] + vy * t, dx, dy, yaw)
        ego = _ego_poly(path['x'][index], path['y'][index], path['h'][index],
                        ego_front, ego_rear, half_width)
        if not _polygons_overlap(ego, box):
            continue
        if _reaches_front_bumper(box, path['x'][index], path['y'][index],
                                 path['h'][index], ego_front):
            return float(t)
    return None


def _step_dt(frame_dt, index, default):
    if frame_dt is None or index >= len(frame_dt):
        return float(default)
    dt = float(frame_dt[index])
    if not np.isfinite(dt) or dt < 1e-4:
        return float(default)
    return dt


def _relative_times(n, frame_dt, default):
    if frame_dt is None or len(frame_dt) != n:
        return (np.arange(n) - (n - 1)) * float(default)
    steps = np.asarray(
        [_step_dt(frame_dt, i, default) for i in range(n)], dtype=np.float64)
    times = np.cumsum(steps)
    times -= times[-1]
    return times


def _assign_track_ids(xy, tracker_state, ego_v, ego_w, dt, max_dist):
    n = len(xy)
    ids = [-1] * n
    status = ['new'] * n
    if tracker_state is None:
        return ids, status
    prev = tracker_state.get('prev', [])
    if prev and n:
        transform = get_motion_transform(ego_v, ego_w, dt)
        pred = np.stack([
            transform_points(np.asarray(item['xy'], dtype=np.float64)[None, :],
                             transform)[0]
            for item in prev
        ], axis=0)
        cost = get_dist_cost(pred, np.asarray(xy, dtype=np.float64))
        # A co-moving lead vehicle is ego_v*dt away from a static-world prediction.
        gate = max(float(max_dist), abs(float(ego_v)) * float(dt) + 1.0)
        rows, cols = greedy_linear_assignment(cost)
        for row, col in zip(rows, cols):
            if cost[row, col] < gate:
                ids[int(col)] = int(prev[int(row)]['id'])
                status[int(col)] = 'matched'
    next_id = int(tracker_state.get('next_id', 1))
    for i in range(n):
        if ids[i] < 0:
            ids[i] = next_id
            next_id += 1
            status[i] = 'new'
    tracker_state['next_id'] = next_id
    tracker_state['prev'] = [
        {'id': ids[i], 'xy': np.asarray(xy[i], dtype=np.float64)}
        for i in range(n)
    ]
    return ids, status


def cal_cam_output(bbox_infos,
                   ego_vels,
                   ego_yawrates,
                   det_thresh=0.4,
                   track_len=3,
                   DT=0.5,
                   max_connect_dist=3.0,
                   front_thresh=3.5,
                   ttc_w1=4.0,
                   ttc_w2=3.0,
                   ttc_b1=2.0,
                   ttc_b2=1.5,
                   ttc_b3=1.0,
                   lateral_zone_y=5.0,
                   lateral_vel_thresh=1.5,
                   lateral_threat_level=1,
                   lane_vectors=None,
                   frame_dt=None,
                   tracker_state=None,
                   ego_half_width=0.95,
                   ego_front=3.44,
                   ego_rear=-0.90,
                   path_yaw_window=5):
    """Forward collision warning from predicted ego path overlap.

    ``front_thresh`` / ``lateral_zone_y`` stay in the signature for older
    callers. The warning no longer uses a fixed lateral corridor. A target
    warns only when its future footprint meets the ego body along the
    predicted path, and the contact reaches the front bumper. ``lane_vectors``
    keeps the path in the current lane when the lines are credible and the
    body is not crossing. ``tracker_state`` persists track ids and bumper-gap
    history used to cross-check longitudinal speed.
    """
    del front_thresh, lateral_zone_y, lateral_vel_thresh, lateral_threat_level
    cam_output = {}
    # 1. 数据预处理：提取 XY 和 Box
    frames_dets = []
    for t in range(track_len):
        frame_data = bbox_infos[t]
        valid_mask = np.array(frame_data['scores_3d']) > det_thresh
        try:
            boxes = np.array(frame_data['boxes_3d'].tensor)[valid_mask]
        except:
            boxes = np.array(frame_data['boxes_3d'])[valid_mask]
        types = np.array(frame_data['labels_3d'])[valid_mask]
        dets = {'boxes': boxes, 'xy': boxes[:, :2], 'types': types}
        frames_dets.append(dets)

    # 2. Forward Tracking
    # active_tracks 结构: [{'history': [(frame_idx, pos_xy), ...]}, ...]
    active_tracks = []
    for t in range(track_len):
        dets_xy = frames_dets[t]['xy']
        # 第一帧，直接初始化轨迹
        if t == 0:
            for i in range(len(dets_xy)):
                active_tracks.append({'history': [(t, dets_xy[i])]})
            continue
        # 计算从 t-1 到 t 的变换矩阵
        step_dt = _step_dt(frame_dt, t, DT)
        T_prev_to_curr = get_motion_transform(
            ego_vels[t], ego_yawrates[t], step_dt)
        pred_positions = []
        track_indices = []  # 记录参与匹配的 active_track 索引
        for idx, track in enumerate(active_tracks):
            last_t, last_pos = track['history'][-1]
            # 只有上一帧存在的轨迹才参与预测匹配
            if last_t == t - 1:
                # 变换点到当前帧坐标系
                pred_pos = transform_points(last_pos[np.newaxis, :], T_prev_to_curr)[0]
                pred_positions.append(pred_pos)
                track_indices.append(idx)
        pred_positions = np.array(pred_positions)
        # 贪心匹配
        cost_matrix = get_dist_cost(pred_positions, dets_xy)
        matched_track_indices = set()
        matched_det_indices = set()
        if cost_matrix.size > 0:
            row_ind, col_ind = greedy_linear_assignment(cost_matrix)
            gate = max(float(max_connect_dist),
                       abs(float(ego_vels[t])) * step_dt + 0.6)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < gate:
                    real_track_idx = track_indices[r]
                    active_tracks[real_track_idx]['history'].append((t, dets_xy[c]))
                    matched_track_indices.add(real_track_idx)
                    matched_det_indices.add(c)
        for i in range(len(dets_xy)):
            if i not in matched_det_indices:
                active_tracks.append({'history': [(t, dets_xy[i])]})

    # 3. 自车路径：可信车道线优先，否则用最近几帧偏航的圆弧
    cur_t = track_len - 1
    current_frame_dets = frames_dets[cur_t]
    times_all = _relative_times(track_len, frame_dt, DT)
    yaw_hist = np.asarray(ego_yawrates, dtype=np.float64).reshape(-1)
    if yaw_hist.size == 0:
        path_yaw = 0.0
    else:
        path_yaw = float(np.mean(yaw_hist[-max(int(path_yaw_window), 1):]))
    path_yaw = float(np.clip(path_yaw, -1.0, 1.0))
    curr_ego_v = float(ego_vels[cur_t])
    path, path_source = build_ego_path(
        curr_ego_v, path_yaw, lane_vectors, ttc_w1, ego_half_width)
    h0 = float(path['h'][0])
    tangent = np.array([np.cos(h0), np.sin(h0)], dtype=np.float64)
    normal = np.array([-np.sin(h0), np.cos(h0)], dtype=np.float64)
    dt_now = _step_dt(frame_dt, cur_t, DT)
    track_ids, assoc_status = _assign_track_ids(
        current_frame_dets['xy'], tracker_state, curr_ego_v,
        float(ego_yawrates[cur_t]), dt_now, max_connect_dist)

    final_output_list = []
    for i in range(len(current_frame_dets['boxes'])):
        bbox = current_frame_dets['boxes'][i]
        obj_type = current_frame_dets['types'][i]
        center = current_frame_dets['xy'][i]
        matched_track = None
        for track in reversed(active_tracks):
            last_t, last_pos = track['history'][-1]
            if last_t == cur_t and np.linalg.norm(last_pos - center) < 0.01:
                matched_track = track
                break
        rel_vel_x = 0.0
        rel_vel_y = 0.0
        abs_vel_x = 0.0
        abs_vel_y = 0.0
        compensated_history = []
        vel_source = 'static_prior'
        if matched_track and len(matched_track['history']) >= 2:
            for (hist_t, hist_pos) in matched_track['history']:
                p_trans = hist_pos.copy()
                if hist_t < cur_t:
                    for k in range(hist_t + 1, cur_t + 1):
                        step = _step_dt(frame_dt, k, DT)
                        transform = get_motion_transform(
                            ego_vels[k], ego_yawrates[k], step)
                        p_trans = (transform @ np.append(p_trans, 1.0))[:2]
                compensated_history.append(p_trans)
            compensated_history = np.array(compensated_history)
            times = np.array(
                [times_all[item[0]] for item in matched_track['history']],
                dtype=np.float64)
            if len(times) > 1:
                abs_vel_x, abs_vel_y = estimate_abs_velocity(
                    compensated_history, times)
                rel_vel_x = abs_vel_x - curr_ego_v
                rel_vel_y = abs_vel_y
                vel_source = 'fit'

        dx = float(bbox[3]) if len(bbox) > 3 else 4.5
        dy = float(bbox[4]) if len(bbox) > 4 else 1.8
        dz = float(bbox[5]) if len(bbox) > 5 else 1.5
        box_yaw = float(bbox[6]) if len(bbox) > 6 else 0.0
        station, lat_offset, _ = _closest_on_path(path, center[0], center[1])
        path_gap = station - ego_front - 0.5 * max(dx, 0.4)
        tid = track_ids[i] if i < len(track_ids) else -1
        status = assoc_status[i] if i < len(assoc_status) else 'new'
        gap_samples = []
        if tracker_state is not None and tid >= 0:
            gap_book = tracker_state.setdefault('gaps', {})
            gap_book.setdefault(tid, []).append(
                (float(tracker_state.get('time', 0.0)), float(path_gap)))
            del gap_book[tid][:-15]
            gap_samples = list(gap_book[tid])
        in_corridor = abs(lat_offset) < ego_half_width + 0.5 * max(dy, 0.4) + 0.6
        if (status == 'matched' and in_corridor and path_gap > -1.0
                and vel_source == 'fit'):
            used_along, vel_source = reconcile_longitudinal_speed(
                float(np.array([rel_vel_x, rel_vel_y]) @ tangent), gap_samples)
            if vel_source != 'fit':
                rel_lat = float(np.array([rel_vel_x, rel_vel_y]) @ normal)
                rel_new = used_along * tangent + rel_lat * normal
                rel_vel_x = float(rel_new[0])
                rel_vel_y = float(rel_new[1])
                abs_vel_x = rel_vel_x + curr_ego_v
                abs_vel_y = rel_vel_y

        ttc = 99.0
        hit = _overlap_ttc(
            path, center, dx, dy, box_yaw, (abs_vel_x, abs_vel_y),
            ego_front, ego_rear, ego_half_width, ttc_w1)
        if hit is None:
            aeb_level = 0
        else:
            ttc = hit
            aeb_level = level_from_ttc(ttc, ttc_w1, ttc_w2, ttc_b1, ttc_b2, ttc_b3)

        obj_data = {
            'Obstacle_Pos_X': float(bbox[0]),
            'Obstacle_Pos_Y': float(bbox[1]),
            'Obstacle_Width': dy,
            'Obstacle_Height': dz,
            'Obstacle_Rel_Vel_X': float(rel_vel_x),
            'Obstacle_Rel_Vel_Y': float(rel_vel_y),
            'Obstacle_Abs_Vel_X': float(abs_vel_x),
            'Obstacle_Abs_Vel_Y': float(abs_vel_y),
            'Obstacle_TTC': float(ttc),
            'Obstacle_type': int(np.asarray(obj_type).reshape(-1)[0]),
            'AEB_level': int(aeb_level),
            'Main_obstacle': aeb_level >= 1,
            'Dangerous_obstacle': aeb_level >= 5,
            'track_id': int(tid),
            'assoc_status': status,
            'vel_source': vel_source,
            'path_gap': float(path_gap),
            'lat_offset': float(lat_offset),
        }
        if vis_mode:
            obj_data['Compensated_History'] = compensated_history
        final_output_list.append(obj_data)

    if tracker_state is not None:
        seen = set(track_ids)
        for tid in list(tracker_state.get('gaps', {})):
            if tid not in seen:
                del tracker_state['gaps'][tid]
        tracker_state['time'] = float(tracker_state.get('time', 0.0)) + dt_now

    keys = ['Obstacle_Pos_X', 'Obstacle_Pos_Y', 'Obstacle_Rel_Vel_X',
            'Obstacle_Rel_Vel_Y', 'Obstacle_Abs_Vel_X', 'Obstacle_Abs_Vel_Y',
            'Obstacle_type', 'Obstacle_Width',
            'Obstacle_Height', 'Obstacle_TTC',
            'AEB_level', 'Main_obstacle', 'Dangerous_obstacle',
            'track_id', 'assoc_status', 'vel_source', 'path_gap', 'lat_offset']
    if vis_mode:
        keys.append('Compensated_History')
    for key in keys:
        cam_output[key] = [item[key] for item in final_output_list]
    cam_output['path_source'] = path_source
    cam_output['path_yawrate'] = path_yaw
    return cam_output
