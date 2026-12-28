"""生成曲率连续的导航运动原语、时间参数化轨迹及轨迹级语义标签。"""
import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

from src.navigation.motion import DEFAULT_ANGULAR_ACCELERATION


ACTION_TYPES = ("arc_u_turn", "dead_end_reverse", "s_curve", "tangent_curve")
TAG_ORDER = (
    "in_place_rotation_minor", "in_place_rotation_moderate", "in_place_rotation_major",
    "curved_trajectory_minor", "curved_trajectory_moderate", "curved_trajectory_major",
    "straight_forward", "straight_backward", "elevation_change",
    "obstacle_goal_bypass", "narrow_passage_detour", "edge_follow",
    "near_obstacle_avoid",
)


def assign_batch_actions(seed, batch_size, route_index, composition_mode="mixed",
                         composite_fraction=0.7):
    """根据批次索引确定性地均衡分配专题轨迹与复合动作。"""
    if batch_size < 1 or not 0 <= route_index < batch_size:
        raise ValueError("路线索引必须位于有效批次范围内")
    if composition_mode not in ("mixed", "single", "composite"):
        raise ValueError("generation.composition_mode 必须是 mixed、single 或 composite")
    if not 0.0 <= composite_fraction <= 1.0:
        raise ValueError("generation.composite_fraction 必须位于 [0, 1]")

    schedule_rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(batch_size), 0xA11C]))
    if composition_mode == "single":
        composite_count = 0
    elif composition_mode == "composite":
        composite_count = batch_size
    elif batch_size == 1:
        composite_count = 1
    else:
        composite_count = int(math.floor(batch_size * composite_fraction + 0.5))
        composite_count = min(batch_size - 1, max(1, composite_count))

    route_order = schedule_rng.permutation(batch_size)
    composite_indices = set(int(value) for value in route_order[:composite_count])
    single_order = [int(value) for value in route_order[composite_count:]]
    single_types = [ACTION_TYPES[index % len(ACTION_TYPES)]
                    for index in range(len(single_order))]
    schedule_rng.shuffle(single_types)

    route_rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(batch_size), int(route_index), 0xAC710]))
    if route_index in composite_indices:
        count = int(route_rng.integers(2, min(3, len(ACTION_TYPES)) + 1))
        actions = [str(value) for value in route_rng.choice(
            ACTION_TYPES, count, replace=False)]
        if "dead_end_reverse" in actions:
            actions.remove("dead_end_reverse")
            actions.append("dead_end_reverse")
        return {"composition": "composite", "actions": actions}
    single_index = single_order.index(route_index)
    return {"composition": "single", "actions": [single_types[single_index]]}


def rich_action_fallbacks(requested_actions):
    """为无法在场景中落地的 rich 动作生成有限、可审计的替代组合。"""
    requested = list(requested_actions)
    curved = [action for action in requested
              if action in ("arc_u_turn", "s_curve", "tangent_curve")]
    if not curved:
        curved = ["s_curve", "tangent_curve", "arc_u_turn"]
    alternatives = []
    for action in curved:
        candidate = [action]
        if candidate != requested and candidate not in alternatives:
            alternatives.append(candidate)
    if len(curved) > 1:
        for first, second in zip(curved, curved[1:]):
            candidate = [first, second]
            if candidate != requested and candidate not in alternatives:
                alternatives.append(candidate)
    return alternatives


def _integrate_turn(start_xz, heading, signed_angle, radius, spacing, ramp_scale=1.0):
    """用两侧欧拉螺线衔接恒曲率段，收短过渡时保持最大曲率不变。"""
    angle = abs(float(signed_angle))
    if angle <= 1e-8:
        return np.asarray([start_xz], dtype=np.float64), float(heading)
    if radius <= 0 or spacing <= 0:
        raise ValueError("转弯半径和曲线采样间距必须为正数")

    sign = 1.0 if signed_angle > 0 else -1.0
    max_curvature = 1.0 / float(radius)
    transition_angle = ramp_scale * min(angle / 2.0, math.pi / 4.0)
    transition_length = 2.0 * transition_angle / max_curvature
    constant_length = max(0.0, (angle - 2.0 * transition_angle) / max_curvature)
    total_length = 2.0 * transition_length + constant_length
    position = np.asarray(start_xz, dtype=np.float64).copy()
    # 对分段线性曲率求精确积分，避免最后一个短步改变出口切向。
    count = max(4, int(math.ceil(total_length / spacing)))
    s = np.linspace(0.0, total_length, count + 1)
    edge = np.minimum(s, total_length - s)
    phase = max_curvature * np.where(
        edge < transition_length, 0.5 * edge**2 / transition_length,
        edge - 0.5 * transition_length)
    headings = heading + sign * np.where(s > total_length / 2, angle - phase, phase)
    midpoints = (headings[1:] + headings[:-1]) / 2
    steps = (total_length / count) * np.column_stack((np.cos(midpoints), np.sin(midpoints)))
    return np.vstack((position, position + np.cumsum(steps, axis=0))), float(headings[-1])


def generate_curve_action(start, yaw, action, radius_m, angle_rad, spacing_m=0.05):
    """生成掉头、S 弯或切向弧线的三维折线，起终点曲率均为零。"""
    start = np.asarray(start, dtype=np.float64)
    if start.shape != (3,) or not np.isfinite(start).all():
        raise ValueError("曲线起点必须是有限 XYZ 坐标")
    if action not in ("arc_u_turn", "s_curve", "tangent_curve"):
        raise ValueError(f"不支持的曲线动作: {action}")
    if radius_m <= 0 or angle_rad <= 0:
        raise ValueError("曲线半径和转角必须为正数")

    direction = np.array([-math.sin(float(yaw)), -math.cos(float(yaw))])
    heading = math.atan2(direction[1], direction[0])
    xz = start[[0, 2]].copy()
    if action == "s_curve":
        first, heading = _integrate_turn(xz, heading, angle_rad, radius_m, spacing_m)
        second, heading = _integrate_turn(first[-1], heading, -angle_rad, radius_m, spacing_m)
        xz = np.concatenate((first, second[1:]), axis=0)
    else:
        xz, heading = _integrate_turn(
            xz, heading, angle_rad, radius_m, spacing_m)
    points = np.repeat(start[None, :], len(xz), axis=0)
    points[:, 0], points[:, 2] = xz[:, 0], xz[:, 1]
    return points


def smooth_clothoid_polyline(points, minimum_radius_m, spacing_m=0.05,
                             minimum_corner_angle_rad=0.12, *, ramp_scale=1.0):
    """按指定缓和段比例平滑折线，空间不足或接近 180 度折返时拒绝圆角。"""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("折线路径必须至少包含两个 XYZ 点")
    if minimum_radius_m <= 0 or spacing_m <= 0:
        raise ValueError("最小转弯半径和采样间距必须为正数")
    if not 0. < ramp_scale <= 1.:
        raise ValueError("缓和段比例必须大于 0 且不超过 1")

    clean = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point[[0, 2]] - clean[-1][[0, 2]]) > 1e-5:
            clean.append(point)
    points = np.asarray(clean, dtype=np.float64)
    if len(points) < 3:
        return points.copy()

    corners = []
    for index in range(1, len(points) - 1):
        incoming = points[index, [0, 2]] - points[index - 1, [0, 2]]
        outgoing = points[index + 1, [0, 2]] - points[index, [0, 2]]
        incoming_length, outgoing_length = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        incoming /= incoming_length
        outgoing /= outgoing_length
        angle = math.atan2(incoming[0] * outgoing[1] - incoming[1] * outgoing[0],
                           float(np.dot(incoming, outgoing)))
        if abs(angle) < minimum_corner_angle_rad:
            corners.append(None)
            continue
        if abs(angle) > math.radians(165.0):
            raise RuntimeError("折线路径包含无法用前进曲线安全平滑的近 180 度转折")
        curve, _ = _integrate_turn(np.zeros(2), 0.0, angle,
                                   float(minimum_radius_m), float(spacing_m), ramp_scale)
        local_displacement = curve[-1]
        incoming_heading = math.atan2(incoming[1], incoming[0])
        rotation = np.array([[math.cos(incoming_heading), -math.sin(incoming_heading)],
                             [math.sin(incoming_heading), math.cos(incoming_heading)]])
        displacement = rotation @ local_displacement
        matrix = np.column_stack((incoming, outgoing))
        try:
            trim_in, trim_out = np.linalg.solve(matrix, displacement)
        except np.linalg.LinAlgError as error:
            raise RuntimeError("转角几何退化，无法构造 clothoid 过渡") from error
        if trim_in <= 0 or trim_out <= 0:
            raise RuntimeError("当前转角与曲率方向不匹配，无法构造前进圆角")
        corners.append((float(trim_in), float(trim_out), angle))

    for segment in range(len(points) - 1):
        consumed = 0.0
        if segment > 0 and corners[segment - 1] is not None:
            consumed += corners[segment - 1][1]
        if segment < len(corners) and corners[segment] is not None:
            consumed += corners[segment][0]
        available = float(np.linalg.norm(points[segment + 1, [0, 2]]
                                         - points[segment, [0, 2]]))
        if consumed > available - 2.0 * spacing_m:
            raise RuntimeError("相邻折点间距不足以满足最小转弯半径")

    result = [points[0].copy()]
    for index in range(1, len(points) - 1):
        corner = corners[index - 1]
        if corner is None:
            result.append(points[index].copy())
            continue
        trim_in, trim_out, angle = corner
        incoming_vector = points[index, [0, 2]] - points[index - 1, [0, 2]]
        incoming_length = float(np.linalg.norm(incoming_vector))
        incoming = incoming_vector / incoming_length
        start_xz = points[index, [0, 2]] - trim_in * incoming
        heading = math.atan2(incoming[1], incoming[0])
        curve, _ = _integrate_turn(start_xz, heading, angle,
                                   float(minimum_radius_m), float(spacing_m), ramp_scale)
        start_fraction = (incoming_length - trim_in) / incoming_length
        start_y = points[index - 1, 1] + start_fraction * (
            points[index, 1] - points[index - 1, 1])
        outgoing_length = float(np.linalg.norm(
            points[index + 1, [0, 2]] - points[index, [0, 2]]))
        end_fraction = trim_out / outgoing_length
        end_y = points[index, 1] + end_fraction * (
            points[index + 1, 1] - points[index, 1])
        curve_3d = np.empty((len(curve), 3), dtype=np.float64)
        curve_3d[:, 0], curve_3d[:, 2] = curve[:, 0], curve[:, 1]
        curve_3d[:, 1] = np.linspace(start_y, end_y, len(curve))
        result.extend(curve_3d)
    result.append(points[-1].copy())
    return np.asarray(result, dtype=np.float64)


def resample_polyline(points, spacing_m=0.05):
    """按近似等弧长间隔重采样三维折线，并保留精确首尾位置。"""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2 or spacing_m <= 0:
        raise ValueError("重采样需要至少两个点及正数间距")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], lengths > 1e-8))
    points = points[keep]
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1e-8:
        raise ValueError("路径长度必须大于零")
    # 首末速度均为零，亚采样间距的短段也需要一个内部速度节点。
    count = max(2, int(math.ceil(cumulative[-1] / spacing_m)))
    samples = np.linspace(0.0, cumulative[-1], count + 1)
    output = np.column_stack([
        np.interp(samples, cumulative, points[:, axis]) for axis in range(3)
    ])
    output[0], output[-1] = points[0], points[-1]
    return output


def _path_course(points):
    """由采样点计算连续展开的 XZ 行进方向角。"""
    delta = np.empty((len(points), 2), dtype=np.float64)
    delta[0] = points[1, [0, 2]] - points[0, [0, 2]]
    delta[-1] = points[-1, [0, 2]] - points[-2, [0, 2]]
    if len(points) > 2:
        delta[1:-1] = points[2:, [0, 2]] - points[:-2, [0, 2]]
    course = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    return course


def _motion_stations(stations, limits, acceleration, deceleration, dt, *, half_window_s):
    """前后向传播局部限速，按匀加速积分里程，再平滑时钟以减小加速度突变。"""
    # v² 的可达上界沿弧长线性变化，前后两次累积最小值等价于逐段传播。
    cap = limits**2
    cap[0] = cap[-1] = 0.0
    forward = 2 * acceleration * stations
    cap = np.minimum.accumulate(cap - forward) + forward
    backward = 2 * deceleration * (stations[-1] - stations)
    cap = np.minimum.accumulate((cap - backward)[::-1])[::-1] + backward
    speed = np.sqrt(np.maximum(cap, 0.0))
    sums = speed[:-1] + speed[1:]
    if not np.isfinite(sums).all() or np.any(sums <= 1e-9):
        raise RuntimeError("运动段缺少可达的非零速度节点")
    duration = 2 * np.diff(stations) / sums
    times = np.r_[0.0, np.cumsum(duration)]
    steps = max(2, math.ceil(times[-1] / dt))
    query = np.linspace(0.0, times[-1], steps + 1)
    idx = np.searchsorted(times[1:-1], query, side="right")
    t = query - times[idx]
    acc = np.diff(speed) / duration
    travel = stations[idx] + t * (speed[idx] + 0.5 * acc[idx] * t)
    # 只平滑累计里程，沿原路径采样，避免逐坐标滤波切入障碍或越过端点。
    half = min(steps // 2, max(1, round(half_window_s / dt)))
    kernel = np.hanning(2 * half + 3)[1:-1]
    travel = np.convolve(np.pad(travel, 2 * half, mode="edge"),
                         kernel / kernel.sum(), mode="valid")
    travel[0], travel[-1] = 0.0, stations[-1]
    return travel


def time_parameterize_path(points, config, reverse=False):
    """按曲率局部限速，统一位置和朝向的弧长时钟，逐帧复核含启停的运动约束。"""
    motion = config["motion"]
    spacing = float(motion.get("curve_sample_spacing_m", 0.05))
    points = resample_polyline(points, spacing)
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(distances <= 1e-9):
        raise RuntimeError("路径存在重合采样点，请在折返处拆分运动段")
    stations = np.r_[0.0, np.cumsum(distances)]
    course = _path_course(points)
    yaw = np.unwrap(np.arctan2(-np.cos(course), -np.sin(course)))
    if reverse:
        yaw += math.pi
    model = motion.get("model", "differential_drive")
    if model == "ackermann":
        radius = float(motion.get("minimum_turn_radius_m", 1.0))
        # 在平滑朝向前检查几何，避免掩盖不满足底盘半径的急弯。
        horizontal = np.linalg.norm(np.diff(points[:, [0, 2]], axis=0), axis=1)
        curvature = np.abs(yaw[2:] - yaw[:-2]) / np.maximum(
            horizontal[1:] + horizontal[:-1], 1e-9)
        if np.any(curvature > 1.0 / radius + 0.04):
            raise RuntimeError("轨迹曲率超过 Ackermann 最小转弯半径限制")
    elif model != "differential_drive":
        raise ValueError("motion.model 必须是 differential_drive 或 ackermann")

    max_speed = float(motion["linear_speed_mps"])
    max_angular = float(motion["angular_speed_radps"])
    angular_acc = float(motion.get("max_angular_acceleration_radps2",
                                   DEFAULT_ANGULAR_ACCELERATION))
    lateral = float(motion.get("max_lateral_acceleration_mps2", 1.0))
    acceleration = float(motion["max_acceleration_mps2"])
    deceleration = float(motion["max_deceleration_mps2"])
    dt = 1.0 / float(motion["fps"])

    # 切线只消除约一个采样间隔内的噪声，固定两端方向用于动作接续。
    filtered = gaussian_filter1d(yaw, min(1.0, 0.05 / spacing), mode="nearest")
    filtered[0], filtered[-1] = yaw[0], yaw[-1]
    heading = CubicSpline(stations, filtered, bc_type="natural")
    kappa = np.maximum(np.abs(heading(stations, 1)), 1e-9)
    limits = np.minimum(max_speed, np.minimum(max_angular / kappa,
                                                np.sqrt(lateral / kappa)))
    # 角加速度包含曲率变化项 v²·dκ/ds，提前为弯道入口、出口和 S 弯反向减速。
    slope = np.maximum(np.abs(heading(stations, 2)), 1e-9)
    limits = np.minimum(limits, np.sqrt(angular_acc / slope))
    limits = minimum_filter1d(limits, size=3, mode="nearest")

    for _ in range(12):
        # 给加速和制动留出相同的缓冲时间，不随录制帧率改变过渡时长。
        travel = _motion_stations(stations, limits, acceleration, deceleration, dt,
                                  half_window_s=0.7)
        sampled = np.column_stack([np.interp(travel, stations, axis) for axis in points.T])
        angles = heading(travel)
        speed = np.linalg.norm(np.diff(sampled, axis=0), axis=1) / dt
        omega = np.diff(angles) / dt
        acc = np.diff(np.r_[0., speed, 0.]) / dt
        alpha = np.diff(np.r_[0., omega, 0.]) / dt
        ratio = np.maximum.reduce((speed / max_speed, np.abs(omega) / max_angular,
                                   np.sqrt(speed * np.abs(omega) / lateral)))
        correction = np.maximum.reduce((
            np.r_[0., ratio], np.r_[ratio, 0.], np.sqrt(np.abs(alpha) / angular_acc),
            np.sqrt(np.maximum(acc / acceleration, -acc / deceleration))))
        bad = correction > 1.0 + 1e-8
        if not bad.any():
            return [(point, float(angle), i * dt)
                    for i, (point, angle) in enumerate(zip(sampled, angles))]
        # 仅回退超限帧附近的可达速度，避免一个短转角拖慢整条长路线。
        idx = np.searchsorted(stations, travel[bad])
        local = np.maximum(np.r_[0., speed], np.r_[speed, 0.])[bad]
        # 匀速段与慢弯混合后，平滑时钟得到的帧速度可能高于原节点限速。
        # 同时约束两者，保证每轮回退都实际降低该处的速度上界。
        revised = np.full_like(limits, max_speed)
        target = np.minimum(local, limits[idx]) / (1.04 * correction[bad])
        np.minimum.at(revised, idx, target)
        limits = np.minimum(limits, minimum_filter1d(revised, size=5, mode="nearest"))
    raise RuntimeError("固定帧率重采样后仍无法满足线速度、角速度或加减速度约束")


def motion_smoothness(frames, fps):
    """根据最终等间隔位姿统计速度、角加速度和冲击度，起止按静止处理。"""
    points = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    yaw = np.unwrap([frame[1] for frame in frames])
    speed = np.linalg.norm(np.diff(points, axis=0), axis=1) * fps
    omega = np.diff(yaw) * fps
    acceleration = np.diff(np.r_[0., speed, 0.]) * fps
    angular_acc = np.diff(np.r_[0., omega, 0.]) * fps
    turning = (speed < 1e-6) & (np.abs(omega) > 1e-6)
    return {
        "in_place_turn_count": int(np.count_nonzero(turning & ~np.r_[False, turning[:-1]])),
        "in_place_turn_duration_s": float(turning.sum() / fps),
        "peak_speed_mps": float(speed.max()),
        "peak_angular_speed_radps": float(np.abs(omega).max()),
        "peak_acceleration_mps2": float(acceleration.max()),
        "peak_deceleration_mps2": float(-acceleration.min()),
        "peak_angular_acceleration_radps2": float(np.abs(angular_acc).max()),
        "rms_speed_jerk_mps3": float(np.sqrt(np.mean(np.diff(acceleration)**2)) * fps),
        "rms_angular_jerk_radps3": float(np.sqrt(np.mean(np.diff(angular_acc)**2)) * fps),
    }


def remap_motion_events(original, updated, events):
    """局部绕行后按首尾里程重新定位未改写的动作，拒绝套用旧帧号或反向匹配。"""
    if not events:
        return []

    def geometry(frames):
        """用三维行程作索引，停车期间的多帧共用一个位置。"""
        xyz = np.asarray([frame[0] for frame in frames], dtype=np.float64)
        progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        return xyz, progress, np.asarray([frame[1] for frame in frames])

    old, before, old_yaw = geometry(original)
    new, after, new_yaw = geometry(updated)
    result = []
    for event in events:
        interval = slice(event["start_frame"], event["end_frame"] + 1)
        # 只有接缝前的前缀和接缝后的后缀可以沿用语义，跨越重规划段的动作须重新核对。
        for offset in (0., after[-1] - before[-1]):
            target = before[interval] + offset
            if target[0] < -0.05 or target[-1] > after[-1] + 0.05:
                continue
            projected = np.column_stack([np.interp(target, after, axis) for axis in new.T])
            if np.max(np.linalg.norm(projected - old[interval], axis=1)) > 0.05:
                continue
            # 同一盲端的进出位置重合，必须核对车头方向才能保留倒车事件。
            start = len(after) - 1 - int(np.argmin(np.abs(after[::-1] - target[0])))
            end = int(np.argmin(np.abs(after - target[-1])))
            if end <= start or (result and start < result[-1]["end_frame"]):
                continue
            matched = np.clip(np.searchsorted(after, target), start, end)
            if np.min(np.cos(new_yaw[matched] - old_yaw[interval])) < math.cos(math.radians(15)):
                continue
            result.append({**event, "start_frame": start, "end_frame": end})
            break
    return result


def classify_trajectory_tags(frames, motion_events=None, elevation_threshold_m=0.15):
    """按现有标注规范从实际执行位姿汇总整条轨迹的 Tag 集合。"""
    if len(frames) < 2:
        return []
    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    yaws = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    displacement = np.diff(positions, axis=0)
    distance = np.linalg.norm(displacement[:, [0, 2]], axis=1)
    moving = distance > 1e-4
    tags = set()

    if np.ptp(positions[:, 1]) >= float(elevation_threshold_m):
        tags.add("elevation_change")

    forward = np.array([-np.sin(yaws[:-1]), -np.cos(yaws[:-1])]).T
    signed_distance = np.sum(displacement[:, [0, 2]] * forward, axis=1)
    for is_reverse, tag in ((False, "straight_forward"),
                            (True, "straight_backward")):
        selected = moving & ((signed_distance < -1e-5) if is_reverse
                             else (signed_distance > 1e-5))
        # 连续通过弯道时仍可能包含长直段，不能依赖停车来划分直行区间。
        boundaries = np.flatnonzero(np.diff(np.r_[False, selected, False]))
        for start, end in boundaries.reshape(-1, 2):
            progress = np.r_[0., np.cumsum(distance[start:end])]
            windows = np.searchsorted(progress, progress + 2.0)
            if any(np.ptp(yaws[start + left:start + right + 1]) < math.radians(5)
                   for left, right in enumerate(windows) if right < len(progress)):
                tags.add(tag)
                break

    for event in motion_events or []:
        if event.get("type") not in ("arc_u_turn", "tangent_curve", "s_curve"):
            continue
        start = max(0, min(len(yaws) - 1, int(event.get("start_frame", 0))))
        end = max(start + 1, min(len(yaws) - 1, int(event.get("end_frame", len(yaws) - 1))))
        # S 型首尾朝向接近，但中途完成了两次相反转向；应按事件内累计转向量标注。
        turn_angle = float(np.abs(np.diff(yaws[start:end + 1])).sum())
        if turn_angle < math.radians(15):
            continue
        if turn_angle < math.radians(45):
            tags.add("curved_trajectory_minor")
        elif turn_angle < math.radians(90):
            tags.add("curved_trajectory_moderate")
        else:
            tags.add("curved_trajectory_major")

    stationary = np.linalg.norm(displacement, axis=1) <= 1e-4
    rotation_start = None
    for index, is_stationary in enumerate(stationary):
        if is_stationary and rotation_start is None:
            rotation_start = index
        if (not is_stationary or index == len(stationary) - 1) and rotation_start is not None:
            rotation_end = index if not is_stationary else index + 1
            rotation = abs(float(yaws[min(rotation_end, len(yaws) - 1)]
                                - yaws[rotation_start]))
            if rotation >= math.radians(90):
                tags.add("in_place_rotation_major")
            elif rotation >= math.radians(45):
                tags.add("in_place_rotation_moderate")
            elif rotation >= math.radians(15):
                tags.add("in_place_rotation_minor")
            rotation_start = None
    return [tag for tag in TAG_ORDER if tag in tags]
