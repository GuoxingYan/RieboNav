"""计算行人代理胶囊之间的最小表面净距。"""

import math
import numpy as np


def minimum_capsule_clearance(first, second):
    """计算两组逐帧代理胶囊的最小表面净距，负值表示发生碰撞。"""
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    if first.ndim != 3 or second.ndim != 3 or first.shape[0] != second.shape[0]:
        raise ValueError("capsules 必须为帧数一致的 [T,C,7] 数组")
    if first.shape[2] != 7 or second.shape[2] != 7:
        raise ValueError("capsule 最后一维必须是两个端点与半径 [7]")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("capsule 数据必须全为有限值")
    if np.any(first[..., 6] < 0) or np.any(second[..., 6] < 0):
        raise ValueError("capsule 半径不能为负值")

    a0, a1, ar = first[..., :3], first[..., 3:6], first[..., 6]
    b0, b1, br = second[..., :3], second[..., 3:6], second[..., 6]
    minimum = np.inf
    for frame in range(first.shape[0]):
        p0, u = a0[frame], a1[frame] - a0[frame]
        q0, v = b0[frame], b1[frame] - b0[frame]
        w = p0[:, None, :] - q0[None, :, :]
        aa = np.einsum("ij,ij->i", u, u)[:, None]
        cc = np.einsum("ij,ij->i", v, v)[None, :]
        bb = u @ v.T
        dd = np.einsum("ijk,ik->ij", w, u)
        ee = np.einsum("ijk,jk->ij", w, v)

        def point_segment_distance(point, start, direction, length_squared):
            """计算逐点至线段的距离，并令零长度线段退化为点。"""
            offset = point - start
            projection = np.sum(offset * direction, axis=-1)
            parameter = np.clip(projection / np.maximum(length_squared, 1e-12), 0.0, 1.0)
            delta = offset - parameter[..., None] * direction
            return np.linalg.norm(delta, axis=-1)

        candidates = [
            point_segment_distance(w, np.zeros_like(q0)[None, :, :], v[None, :, :], cc),
            point_segment_distance(w + u[:, None, :], np.zeros_like(q0)[None, :, :], v[None, :, :], cc),
            point_segment_distance(-w, np.zeros_like(p0)[:, None, :], u[:, None, :], aa),
            point_segment_distance(-w + v[None, :, :], np.zeros_like(p0)[:, None, :], u[:, None, :], aa),
        ]
        denominator = aa * cc - bb * bb
        safe = np.maximum(denominator, 1e-12)
        s = (bb * ee - cc * dd) / safe
        t = (aa * ee - bb * dd) / safe
        interior = (denominator > 1e-12) & (s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0)
        interior_delta = w + s[..., None] * u[:, None, :] - t[..., None] * v[None, :, :]
        interior_distance = np.where(interior, np.linalg.norm(interior_delta, axis=-1), np.inf)
        center_distance = np.minimum.reduce([*candidates, interior_distance])
        surface = center_distance - ar[frame, :, None] - br[frame, None, :]
        minimum = min(minimum, float(surface.min()))
    return float(minimum)


def _capsule_clearance_series(robot_states, robot_times, capsules, fps, start_time,
                              robot_radius):
    """按机器人时间采样输出人体胶囊表面净距，并记录首次碰撞时刻。"""
    robot_states = np.asarray(robot_states, dtype=np.float64)
    robot_times = np.asarray(robot_times, dtype=np.float64)
    if len(robot_states) != len(robot_times):
        raise ValueError("机器人状态和时间戳长度必须一致")
    series = np.full(len(robot_states), np.inf, dtype=np.float64)
    minimum = math.inf
    collision_time = None
    for index in range(len(robot_states) - 1):
        interval = robot_times[index + 1] - robot_times[index]
        subdivisions = max(1, int(math.ceil(interval * fps * 8)))
        interval_minimum = math.inf
        for substep in range(subdivisions + 1):
            fraction_time = substep / subdivisions
            timestamp = robot_times[index] + fraction_time * interval
            frame = (timestamp - start_time) * fps
            if frame < 0 or frame > len(capsules) - 1:
                continue
            low = int(math.floor(frame))
            high = min(low + 1, len(capsules) - 1)
            alpha = frame - low
            current = capsules[low] * (1.0 - alpha) + capsules[high] * alpha
            state = robot_states[index] * (1.0 - fraction_time) + robot_states[index + 1] * fraction_time
            p0 = current[:, :3][:, [0, 2]]
            p1 = current[:, 3:6][:, [0, 2]]
            pr = current[:, 6]
            delta = p1 - p0
            point = state[:2]
            fraction = np.clip(np.sum((point[None, :] - p0) * delta, axis=1)
                               / np.maximum(np.sum(delta * delta, axis=1), 1e-12), 0.0, 1.0)
            closest = p0 + fraction[:, None] * delta
            clearance = float(np.min(np.linalg.norm(closest - point[None, :], axis=1)
                                     - pr - robot_radius))
            if substep == 0 or substep == subdivisions:
                sample_index = index if substep == 0 else index + 1
                if not np.isfinite(series[sample_index]):
                    series[sample_index] = clearance
                else:
                    series[sample_index] = min(series[sample_index], clearance)
            if clearance < minimum:
                minimum = clearance
            interval_minimum = min(interval_minimum, clearance)
            if clearance < 0 and collision_time is None:
                collision_time = float(timestamp)
        series[index] = min(series[index], interval_minimum)
        series[index + 1] = min(series[index + 1], interval_minimum)
    return series, collision_time


def _validate_render_frames(frames, tracks, robot_radius):
    """复核重采样后实际输出轨迹的人体胶囊净距。"""
    states = np.asarray([[position[0], position[2], yaw, 0.0, 0.0]
                         for position, yaw, _ in frames])
    times = np.asarray([timestamp for _, _, timestamp in frames])
    minimum = math.inf
    for track in tracks:
        series, hit = _capsule_clearance_series(
            states, times, track["capsules"], track["fps"],
            track["time_begin_s"], robot_radius)
        finite = series[np.isfinite(series)]
        if len(finite):
            minimum = min(minimum, float(finite.min()))
        if hit is not None:
            raise RuntimeError(f"输出帧重采样后发生行人碰撞：{hit:.3f}s")
    if not math.isfinite(minimum):
        raise RuntimeError("输出轨迹与行人时间范围没有交集，无法验证碰撞净距")
    return minimum


def moving_circle_clearance(first, second, first_radius, second_radius):
    """计算同步移动圆在每个采样区间内的最小表面净距。"""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 2:
        raise ValueError("移动圆轨迹必须为形状一致的 N×2 数组")
    if len(first) == 0 or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("移动圆轨迹不能为空且必须为有限值")
    relative = first - second
    if len(relative) == 1:
        return float(np.linalg.norm(relative[0]) - first_radius - second_radius)
    start, delta = relative[:-1], np.diff(relative, axis=0)
    fraction = np.clip(-np.sum(start * delta, axis=1)
                       / np.maximum(np.sum(delta * delta, axis=1), 1e-12), 0.0, 1.0)
    closest = start + fraction[:, None] * delta
    return float(np.linalg.norm(closest, axis=1).min() - first_radius - second_radius)


def _find_collision_timing(baseline_states, baseline_times, tracks, robot_radius,
                           search_radius_s=4.0, step_s=0.2):
    """用实际基线与行人胶囊真值搜索可复现的碰撞起播时刻。"""
    offsets = np.arange(-search_radius_s, search_radius_s + step_s * 0.5, step_s)
    candidates = [0.0, *sorted(offsets, key=abs)]
    for shift in candidates:
        first_hit = None
        for track in tracks:
            _, hit = _capsule_clearance_series(
                baseline_states, baseline_times, track["capsules"], track["fps"],
                float(track["time_begin_s"]) + shift, robot_radius)
            if hit is not None and (first_hit is None or hit < first_hit):
                first_hit = hit
        if first_hit is not None:
            return float(shift), float(first_hit)
    raise RuntimeError("行人起播时序搜索范围内基线未发生胶囊碰撞")
