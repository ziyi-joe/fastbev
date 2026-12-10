# draw_pred_dist 检测框卡尔曼平滑

`tools/draw_pred_dist.py` 在画图前，对当前帧的 3D 检测框做跨帧平滑。前视和 BEV 用的是同一套平滑后的框。车道线和 BEV 语义图不参与滤波。

默认开启。原始检测用 `--no-kalman`。

```bash
# 默认：平滑后画图
bash draw_pred_dist.sh

# 关闭平滑
python tools/draw_pred_dist.py <config> <checkpoint> <save_path> --no-kalman
```

相关参数：

| 参数 | 默认 | 作用 |
|---|---|---|
| `--no-kalman` | 关 | 直接画网络输出 |
| `--kf-max-age` | 5 | 一条轨迹连续漏检超过这么多帧后删除 |
| `--kf-dt` | 0.1 秒 | 样本没有时间戳时使用的帧间隔 |

## 平滑了什么

网络框是 ego 系下的 `(x, y, z, w, l, h, yaw, vx, vy)`。`vx, vy` 按训练配置 `speed_mode='abs_velo'` 当作 **ego 系绝对速度**，再转到全局系。

| 量 | 是否平滑 | 做法 |
|---|---|---|
| `x, y, z` | 是 | 全局系匀速卡尔曼 |
| `vx, vy` | 是 | 同上，作为状态的一部分 |
| `yaw` | 是 | 全局系航向，残差按圆周角处理 |
| `w, l, h` | 是 | 匹配成功后指数滑动平均，不进卡尔曼状态 |
| 类别 | 否 | 轨迹出生时锁定，只用于关联 |
| 分数 | 否 | 仍用当前帧检测分数画图 |
| 框的个数 | 否 | 只改当前帧已有的框，不补漏检框 |
| 车道线 / BEV 语义 | 否 | 仍是单帧后处理 |

新轨迹的第一帧原样输出。从第二次匹配开始，位置、速度、航向换成滤波值，尺寸换成滑动平均。输出顺序和输入检测一致，类别和分数不用重排。

## 为什么在全局系做

框在每帧的 ego 系里。自车一动，静止目标的 ego 坐标也会变。如果直接在 ego 系里滤波，自车运动会被当成目标运动。

每帧从 `vis_info` 读取 `ego2global_rotation`（四元数 wxyz，或 3×3 旋转）和 `ego2global_translation`，组成 \(T_{ego \rightarrow global}\)。没有位姿时用单位阵，滤波退化为在当前 ego 系里做。

ego 点 \(p\)、速度 \(v=(v_x, v_y)\)、航向 \(\psi\) 转到全局：

\[
p_g = R p + t
\]
\[
v_g = R_{xy} \begin{bmatrix} v_x \\ v_y \end{bmatrix}
\]
\[
\psi_g = \mathrm{atan2}(f_y, f_x),\quad
f = R_{xy} \begin{bmatrix} \cos\psi \\ \sin\psi \end{bmatrix}
\]

\(R\) 是 \(T\) 的左上 3×3，\(R_{xy}\) 是它的左上 2×2。航向 0 沿 ego 的 +x，和 `LiDARInstance3DBoxes` 的 z 轴旋转一致。滤波结束后用 \(R^\top\) 变回当前帧 ego 系再画。

## 单条轨迹的卡尔曼

状态（全局系）：

\[
\mathbf{x} = [x,\ y,\ z,\ v_x,\ v_y,\ \psi]
\]

运动模型是平面匀速，高度和航向保持不变：

\[
F = \begin{bmatrix}
1 & 0 & 0 & \Delta t & 0 & 0 \\
0 & 1 & 0 & 0 & \Delta t & 0 \\
0 & 0 & 1 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{bmatrix}
\]

\(\Delta t\) 来自 `data_infos[frame]['timestamp']`（纳秒 / 微秒 / 毫秒 / 秒都会先化成秒）。没有时间戳时用 `--kf-dt`。相邻帧 \(\Delta t \le 0\) 或 \(\Delta t > 1\) 秒时清空全部轨迹，避免把两段不连续的数据连在一起。

过程噪声把 \(x, v_x\) 和 \(y, v_y\) 当成白噪声加速度。加速度标准差按类别：

| 类别 id | 类别 | \(\sigma_a\) (m/s²) |
|---|---|---|
| 0 | big_car | 2.5 |
| 1 | small_car | 3.0 |
| 2 | pedestrian | 5.0 |
| 3 | general_object | 3.0 |

\(z\) 的过程标准差是 \(0.2 \Delta t\) 米，\(\psi\) 是 \(0.5 \Delta t\) 弧度。

观测就是这 6 维，\(H = I\)。观测噪声标准差：

| 量 | 标准差 |
|---|---|
| \(x, y\) | 0.5 m |
| \(z\) | 0.3 m |
| \(v_x, v_y\) | 1.5 m/s |
| \(\psi\) | 0.2 rad |

全局速度小于 1 m/s 时，航向观测标准差放到 0.5 rad，减轻停车时朝向抖动把框拧来拧去。航向新息先折到 \((-\pi, \pi]\)。

新轨迹的初始协方差是 \(\mathrm{diag}(1,\ 1,\ 0.25,\ 16,\ 16,\ 0.25)\)，也就是位置约 1 m、高度 0.5 m、速度 4 m/s、航向 0.5 rad。

尺寸不进状态。匹配成功后：

\[
(w, l, h) \leftarrow 0.7\,(w, l, h)_{track} + 0.3\,(w, l, h)_{det}
\]

## 多目标怎么关联

每一帧先对已有轨迹做 predict，再和当前检测做一对一匹配。

- 类别不同的代价设为无穷大，不会把行人和车配到一起。
- 代价是全局系 \(xy\) 距离。超过门限的配对丢掉。
- 用匈牙利算法（`scipy.optimize.linear_sum_assignment`）求全局最优。

门限（米）：

| 类别 | 门限 |
|---|---|
| big_car | 8 |
| small_car | 6 |
| pedestrian | 2.5 |
| general_object | 3 |

轨迹已经漏了 \(k\) 帧时，门限再加 \(2k\) 米。刚更新过的轨迹不加。

匹配上的检测走 update，输出滤波框。没匹配上的检测新建轨迹，这一帧仍画原始框。没匹配上的轨迹只预测、不画；`time_since_update > kf-max-age` 后删除。因此中间漏几帧还能接回同一条轨迹，但漏检帧本身不会多画出一个框。

## 多卡时的帧顺序

`DistributedSampler` 把帧交错开：同一次迭代里 rank 0 是最早的一帧，rank 1 是下一帧。各卡如果各自滤波，看到的就不是连续时间。

多卡时每步做一次集合通信：

1. `all_gather` 各卡的框、类别、分数、ego2global、时间戳。
2. rank 0 按 rank 0、1、2… 的顺序调用 `MultiObjectKalman.step`。
3. `broadcast` 平滑后的框，各卡只取自己那一帧去画。

单卡或 `world_size == 1` 不走集合通信，本进程按 dataloader 顺序滤波。

## 代码位置

都在 `tools/draw_pred_dist.py`：

| 符号 | 作用 |
|---|---|
| `_KalmanBox` | 单条轨迹的 predict / update |
| `MultiObjectKalman` | 关联、生灭、对外仍收发 ego 框 |
| `_box_to_global` / `_state_to_ego` | ego 和全局系互转 |
| `_ego2global_from_vis` | 从 `vis_info` 取位姿 |
| `_kalman_step_synced` | 多卡按时间顺序推进滤波器 |
| `_write_boxes` | 写回 `result[0]['boxes_3d']`，随后 `visualize_single` 画图 |
