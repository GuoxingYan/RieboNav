"""依据冻结 SMPL-X 真值为批量差速运镜轨迹搜索安全横向绕行。"""

import math
import itertools

import numpy as np

from src.navigation.route_geometry import _route_metrics, project_route_stations
from src.obstacles.pedestrians.collision import _capsule_clearance_series


def _robot_capsules(states, radius, half_height=0.34):
    """把差速机器人状态转换为竖直胶囊序列以对齐 SMPL-X 碰撞检测。"""
    positions = np.column_stack((states[:, 0], np.zeros(len(states)), states[:, 1]))
    bottom = positions.copy()
    top = positions.copy()
    bottom[:, 1] -= half_height
    top[:, 1] += half_height
    return np.concatenate((bottom, top, np.full((len(states), 1), radius)), axis=1)[:, None]


def _interpolate_capsules(track, times):
    """将单名行人的胶囊真值插值到候选机器人时间戳。"""
    capsules = np.asarray(track["capsules"], dtype=np.float32)
    source_times = float(track["time_begin_s"]) + np.arange(len(capsules)) / float(track["fps"])
    indices = np.clip(np.searchsorted(source_times, times, side="right") - 1,
                      0, len(capsules) - 2)
    fraction = ((times - source_times[indices])
                * float(track["fps"]))[:, None, None]
    result = capsules[indices] + fraction * (capsules[indices + 1] - capsules[indices])
    before = times < source_times[0]
    after = times > source_times[-1]
    result[before] = capsules[0]
    result[after] = capsules[-1]
    return result


def _evaluate(states, times, tracks, robot_radius):
    """对所有行人执行同步逐帧胶囊净距检查并汇总最危险时刻。"""
    robot = _robot_capsules(states, robot_radius)
    minimum, collision_time = math.inf, None
    for track in tracks:
        clearances, first = _capsule_clearance_series(
            states, times, np.asarray(track["capsules"], dtype=np.float32), float(track["fps"]),
            float(track["time_begin_s"]), robot_radius)
        finite = clearances[np.isfinite(clearances)]
        if len(finite):
            minimum = min(minimum, float(finite.min()))
        if first is not None and (collision_time is None or first < collision_time):
            collision_time = float(first)
    return minimum, collision_time


def _make_lateral_detour(baseline, baseline_times, route, crossings, sides, offset,
                         approach_m=4.5, clear_m=2.0, return_m=5.0,
                         control_dt=0.1, max_speed_mps=1.2,
                         max_yaw_rate_radps=1.2):
    """沿基线路径叠加平滑侧移，并返回差速参数化器生成的可执行状态。"""
    baseline = np.asarray(baseline, dtype=np.float64)
    baseline_times = np.asarray(baseline_times, dtype=np.float64)
    route = np.asarray(route, dtype=np.float64)
    stations = np.maximum.accumulate(project_route_stations(baseline[:, :2], route))
    lateral = np.zeros(len(stations), dtype=np.float64)
    for crossing, side in zip(crossings, sides):
        begin = float(crossing) - approach_m
        clear = float(crossing) + clear_m
        finish = clear + return_m
        before = (stations >= begin) & (stations < crossing)
        during = (stations >= crossing) & (stations <= clear)
        after = (stations > clear) & (stations <= finish)
        u = np.clip((stations[before] - begin) / approach_m, 0.0, 1.0)
        lateral[before] += side * offset * (u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2))
        lateral[during] += side * offset
        u = np.clip((stations[after] - clear) / return_m, 0.0, 1.0)
        lateral[after] += side * offset * (1.0 - u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2))

    tangent = np.gradient(baseline[:, :2], axis=0)
    moving = np.linalg.norm(tangent, axis=1) > 1e-6
    for index in np.flatnonzero(~moving):
        valid = np.flatnonzero(moving)
        if len(valid):
            tangent[index] = tangent[valid[np.argmin(np.abs(valid - index))]]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    detoured = baseline[:, :2] + normal * lateral[:, None]
    spatial = np.column_stack((detoured[:, 0], np.zeros(len(detoured)), detoured[:, 1]))
    from src.navigation.motion_primitives import time_parameterize_path

    config = {"motion": {
        "model": "differential_drive", "curve_sample_spacing_m": 0.05,
        "linear_speed_mps": max_speed_mps,
        "angular_speed_radps": max_yaw_rate_radps,
        "minimum_turn_radius_m": 0.3,
        "max_lateral_acceleration_mps2": 1.0,
        "max_acceleration_mps2": 1.0,
        "max_deceleration_mps2": 1.5,
        "fps": int(round(1.0 / control_dt)),
    }}
    frames = time_parameterize_path(spatial, config)
    points = np.asarray([frame[0][[0, 2]] for frame in frames], dtype=np.float64)
    yaw = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    times = np.asarray([frame[2] for frame in frames], dtype=np.float64)
    dt = np.diff(times)
    speed = np.r_[np.linalg.norm(np.diff(points, axis=0), axis=1) / dt, 0.0]
    yaw_rate = np.r_[np.diff(yaw) / dt, 0.0]
    states = np.column_stack((points, yaw, speed, yaw_rate))
    station = np.maximum.accumulate(project_route_stations(points, route))
    return states, times, station


def _candidate_states(baseline, times, route, stations, sides, offset, episode_end,
                      approach_m=6.0, clear_m=2.0, return_m=10.0,
                      ground_y=0.0, control_dt=0.1, max_speed_mps=1.2,
                      max_yaw_rate_radps=1.2, pathfinder=None):
    """沿原始基线叠加平滑侧移，再调用项目差速参数化器生成候选。"""
    from src.navigation.motion_primitives import time_parameterize_path

    baseline = np.asarray(baseline, dtype=np.float64)
    route = np.asarray(route, dtype=np.float64)
    baseline_station = np.maximum.accumulate(
        project_route_stations(baseline[:, :2], route))
    lateral = np.zeros(len(baseline_station), dtype=np.float64)
    for crossing, side in zip(stations, sides):
        complete = float(crossing)
        begin = complete - float(approach_m)
        clear = complete + float(clear_m)
        finish = clear + float(return_m)
        before = (baseline_station >= begin) & (baseline_station < complete)
        during = (baseline_station >= complete) & (baseline_station <= clear)
        after = (baseline_station > clear) & (baseline_station <= finish)
        u = np.clip((baseline_station[before] - begin) / approach_m, 0.0, 1.0)
        lateral[before] += side * offset * (u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2))
        lateral[during] += side * offset
        u = np.clip((baseline_station[after] - clear) / return_m, 0.0, 1.0)
        lateral[after] += side * offset * (1.0 - u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2))

    tangent = np.gradient(baseline[:, :2], axis=0)
    stationary = np.linalg.norm(tangent, axis=1) < 1e-6
    for index in np.flatnonzero(stationary):
        nearest = np.flatnonzero(~stationary)
        if len(nearest):
            tangent[index] = tangent[nearest[np.argmin(np.abs(nearest - index))]]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0]))
    detoured = baseline[:, :2] + normal * lateral[:, None]
    spatial = np.column_stack((detoured[:, 0], np.full(len(detoured), ground_y),
                               detoured[:, 1]))
    motion_config = {"motion": {
        "model": "differential_drive", "curve_sample_spacing_m": 0.05,
        "linear_speed_mps": max_speed_mps,
        "angular_speed_radps": max_yaw_rate_radps,
        "minimum_turn_radius_m": 0.3,
        "max_lateral_acceleration_mps2": 1.0,
        "max_acceleration_mps2": 1.0, "max_deceleration_mps2": 1.5,
        "fps": int(round(1.0 / control_dt)),
    }}
    frames = time_parameterize_path(spatial, motion_config)
    points = np.asarray([frame[0][[0, 2]] for frame in frames], dtype=np.float64)
    yaws = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    frame_times = np.asarray([frame[2] for frame in frames], dtype=np.float64)
    dt = float(control_dt)
    speed = np.r_[np.linalg.norm(np.diff(points, axis=0), axis=1) / dt, 0.0]
    yaw_rate = np.r_[np.diff(yaws) / dt, 0.0]
    states = np.column_stack((points, yaws, speed, yaw_rate))
    route_station = np.maximum.accumulate(project_route_stations(points, route))
    return states, frame_times, route_station


def plan_avoidance(baseline_states, baseline_times, pedestrian_tracks, route_xz,
                   pathfinder, robot_radius, seed=0, completion_range=(1.0, 1.5),
                   lateral_offsets=(0.8, 1.0, 1.2, 1.4), episode_end_s=None,
                   control_dt=0.1, max_speed_mps=1.2, max_yaw_rate_radps=1.2,
                   maximum_route_deviation_m=1.5, ground_y=0.0):
    """对行人真值生成横穿避让候选，接受首个满足全局验收的运动学轨迹。"""
    baseline = np.asarray(baseline_states, dtype=np.float64)
    baseline_times = np.asarray(baseline_times, dtype=np.float64)
    if len(baseline) != len(baseline_times) or len(baseline) < 3 or not pedestrian_tracks:
        raise ValueError("基线状态、时间戳和至少一条行人轨迹必须有效")
    episode_end_s = float(baseline_times[-1] if episode_end_s is None else episode_end_s)
    sample_times = np.arange(0.0, episode_end_s + control_dt * 0.5, control_dt)
    sampled = np.column_stack([np.interp(sample_times, baseline_times, baseline[:, col])
                               for col in range(baseline.shape[1])])
    baseline_minimum, baseline_collision = _evaluate(
        sampled, sample_times, pedestrian_tracks, robot_radius)
    if baseline_collision is None:
        raise RuntimeError("基线未发生行人胶囊碰撞，不构造避障成功案例")
    route = np.asarray(route_xz, dtype=np.float64)
    route_points, _, route_cumulative, _ = _route_metrics(route)
    collision_stations = []
    pedestrian_stations = []
    for track in pedestrian_tracks:
        root = np.asarray(track["root_xz"], dtype=np.float64)
        _, pedestrian_collision = _capsule_clearance_series(
            sampled, sample_times, np.asarray(track["capsules"], dtype=np.float32),
            float(track["fps"]), float(track["time_begin_s"]), robot_radius)
        collision_time = baseline_collision if pedestrian_collision is None else pedestrian_collision
        point = np.array([np.interp(collision_time, sample_times, sampled[:, axis])
                          for axis in range(2)])
        best = (math.inf, 0.0)
        for segment_index, (start, end) in enumerate(zip(route_points[:-1], route_points[1:])):
            delta = end - start
            fraction = float(np.clip(np.dot(point - start, delta)
                                     / max(float(np.dot(delta, delta)), 1e-12), 0.0, 1.0))
            distance = float(np.linalg.norm(point - start - fraction * delta))
            if distance < best[0]:
                best = (distance, float(route_cumulative[segment_index] + fraction
                    * (route_cumulative[segment_index + 1] - route_cumulative[segment_index])))
        pedestrian_station = float(route_cumulative[int(np.argmin(
            np.linalg.norm(route_points - root[len(root) // 2], axis=1)))])
        pedestrian_stations.append(pedestrian_station)
        collision_stations.append(best[1] if pedestrian_collision is not None else None)
    if not any(station is not None for station in collision_stations):
        raise RuntimeError("未识别到与基线相撞的行人，拒绝生成避障成功案例")
    required_completion = float(np.random.default_rng(seed).uniform(*completion_range))
    # 碰撞站位由基线在碰撞时刻的路线投影确定，兼容路径稠密度变化。
    route_station = []
    for state in sampled:
        point = state[:2]
        best = (math.inf, 0.0)
        for i, (start, end) in enumerate(zip(route_points[:-1], route_points[1:])):
            delta = end - start
            fraction = float(np.clip(np.dot(point - start, delta)
                                     / max(float(np.dot(delta, delta)), 1e-12), 0.0, 1.0))
            distance = float(np.linalg.norm(point - start - fraction * delta))
            if distance < best[0]:
                best = (distance, route_cumulative[i] + fraction
                        * (route_cumulative[i + 1] - route_cumulative[i]))
        route_station.append(best[1])
    collision_station = float(np.interp(baseline_collision, sample_times, route_station))
    baseline_station = np.maximum.accumulate(np.asarray(route_station, dtype=np.float64))
    # 让每个绕行包络在对应碰撞站位前指定距离达到完整侧移。
    baseline_collision_stations = list(collision_stations)
    crossing_stations = [(
        collision - required_completion if collision is not None else station)
        for collision, station in zip(collision_stations, pedestrian_stations)]
    rng = np.random.default_rng(seed)
    side_options = [1.0, -1.0]
    candidates = []
    for offset in lateral_offsets:
        for _ in range(6):
            sides = rng.choice(side_options, size=len(pedestrian_tracks), replace=True)
            candidates.append((float(offset), sides))
    diagnostics = {"collision": 0, "clearance": 0, "deviation": 0, "kinematics": 0,
                   "completion": 0}
    kinematic_samples = []
    deviation_samples = []
    for offset, sides in candidates:
        states, times, station = _make_lateral_detour(
            sampled, sample_times, route, crossing_stations, sides, offset,
            approach_m=6.0, clear_m=2.0, return_m=6.0,
            control_dt=control_dt, max_speed_mps=max_speed_mps,
            max_yaw_rate_radps=max_yaw_rate_radps)
        minimum, collision = _evaluate(states, times, pedestrian_tracks, robot_radius)
        if collision is not None:
            diagnostics["collision"] += 1
            continue
        if minimum < 0:
            diagnostics["clearance"] += 1
            continue
        deviation = np.empty(len(states), dtype=np.float64)
        for point_index, point in enumerate(states[:, :2]):
            best_distance = math.inf
            for start, end in zip(route_points[:-1], route_points[1:]):
                delta = end - start
                fraction = float(np.clip(np.dot(point - start, delta)
                                         / max(float(np.dot(delta, delta)), 1e-12), 0.0, 1.0))
                best_distance = min(best_distance,
                                    float(np.linalg.norm(point - start - fraction * delta)))
            deviation[point_index] = best_distance
        if deviation.max(initial=0.0) > maximum_route_deviation_m:
            diagnostics["deviation"] += 1
            if len(deviation_samples) < 8:
                deviation_samples.append({"offset_m": float(offset),
                    "max_deviation_m": float(deviation.max(initial=0.0)),
                    "peak_position_xz": states[int(np.argmax(deviation)), :2].tolist()})
            continue
        speed = states[:, 3]
        yaw_rate = np.abs(states[:, 4])
        if speed.max(initial=0.0) > max_speed_mps + 0.05 or yaw_rate.max(initial=0.0) > max_yaw_rate_radps + 0.05:
            diagnostics["kinematics"] += 1
            if len(kinematic_samples) < 8:
                peak_index = int(np.argmax(yaw_rate))
                kinematic_samples.append({
                    "offset_m": float(offset),
                    "max_speed_mps": float(speed.max(initial=0.0)),
                    "max_yaw_rate_radps": float(yaw_rate.max(initial=0.0)),
                    "speed_limit_mps": float(max_speed_mps),
                    "yaw_rate_limit_radps": float(max_yaw_rate_radps),
                    "peak_index": peak_index,
                    "peak_states": states[max(0, peak_index - 2):peak_index + 3, :3].tolist(),
                    "peak_stations": station[max(0, peak_index - 2):peak_index + 3].tolist(),
                })
            continue
        completion = []
        for collision_station_value, completion_station in zip(
                baseline_collision_stations, crossing_stations):
            if collision_station_value is None:
                continue
            baseline_at_station = np.column_stack((
                np.interp(station, baseline_station, sampled[:, 0]),
                np.interp(station, baseline_station, sampled[:, 1])))
            lateral_distance = np.linalg.norm(states[:, :2] - baseline_at_station, axis=1)
            indices = np.flatnonzero((station <= completion_station + 0.08)
                                     & (station >= completion_station - 0.08)
                                     & (lateral_distance >= offset * 0.85))
            if len(indices):
                completion.append(float(collision_station_value - station[indices[0]]))
        distance = min(completion) if completion else required_completion
        if not completion_range[0] <= distance <= completion_range[1]:
            diagnostics["completion"] += 1
            continue
        if pathfinder is not None:
            navigable = True
            navmesh_failure = None
            for state in states[::max(1, int(round(0.2 / control_dt)))]:
                query = np.array([state[0], ground_y, state[1]], dtype=np.float32)
                point = np.asarray(pathfinder.snap_point(
                    query))
                if (not pathfinder.is_navigable(point, 0.0)
                        or np.linalg.norm(point[[0, 2]] - state[:2]) > 0.15):
                    navigable = False
                    navmesh_failure = {"query": query.tolist(),
                        "snapped": point.tolist(),
                        "horizontal_error_m": float(np.linalg.norm(point[[0, 2]] - state[:2])),
                        "is_navigable": bool(pathfinder.is_navigable(point, 0.0))}
                    break
            if not navigable:
                diagnostics["deviation"] += 1
                if len(deviation_samples) < 8:
                    deviation_samples.append({"offset_m": float(offset),
                        "navmesh_rejected": True,
                        "position_xz": state[:2].tolist(),
                        "navmesh_failure": navmesh_failure})
                continue
        return {"states": states, "timestamps": times, "collision": False,
                "minimum_clearance_m": minimum, "baseline_collision_time_s": baseline_collision,
                "baseline_minimum_clearance_m": baseline_minimum,
                "collision_station_m": collision_station, "completion_distance_m": distance,
                "completion_target_m": required_completion, "lateral_offset_m": offset,
                "passing_sides": ["left" if side > 0 else "right" for side in sides],
                "max_route_deviation_m": float(deviation.max(initial=0.0)),
                "goal_error_m": float(np.linalg.norm(states[-1, :2] - sampled[-1, :2])),
                "max_speed_mps": float(speed.max(initial=0.0)),
                "max_yaw_rate_radps": float(yaw_rate.max(initial=0.0)),
                "all_steps_navigable": True}
    raise RuntimeError(f"未找到多人安全绕行候选: {diagnostics}; 运动学样例: {kinematic_samples}; "
                       f"偏离样例: {deviation_samples}")


def _candidate_corridor_navigable(pathfinder, baseline_states, baseline_times,
                                  route, crossing_stations, ground_y, args,
                                  seed):
    """用最终差速参数化候选检查交会绕行轨迹是否全程留在 NavMesh 内。"""
    dt = float(args.control_dt)
    sample_times = np.arange(0.0, baseline_times[-1] + dt * 0.5, dt)
    sampled = np.column_stack([
        np.interp(sample_times, baseline_times, baseline_states[:, column])
        for column in range(baseline_states.shape[1])])
    rng = np.random.default_rng(seed)
    completion = float(rng.uniform(args.minimum_completion_distance_m,
                                   args.maximum_completion_distance_m))
    crossings = [float(station) - completion for station in crossing_stations]
    offsets = np.linspace(args.minimum_lateral_offset_m,
                          args.maximum_lateral_offset_m, 4)
    side_sets = itertools.product((-1.0, 1.0), repeat=len(crossings))
    side_sets = list(side_sets)
    for offset in offsets:
        for sides in side_sets:
            states, _, _ = _make_lateral_detour(
                sampled, sample_times, route, crossings, sides, float(offset),
                approach_m=6.0, clear_m=2.0, return_m=6.0,
                control_dt=dt, max_speed_mps=float(args.route_speed_mps),
                max_yaw_rate_radps=float(args.route_yaw_rate_radps))
            stride = max(1, int(round(0.2 / dt)))
            navigable = True
            for state in states[::stride]:
                query = np.array([state[0], ground_y, state[1]], dtype=np.float32)
                snapped = np.asarray(pathfinder.snap_point(query))
                if (not pathfinder.is_navigable(snapped, 0.0)
                        or np.linalg.norm(snapped[[0, 2]] - state[:2]) > 0.15):
                    navigable = False
                    break
            if navigable:
                return True
    return False
