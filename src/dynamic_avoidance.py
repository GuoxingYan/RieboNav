"""中文文件头：提供基于 PythonRobotics DWA 思路的差速动态避障实验。

算法参考 PythonRobotics Dynamic Window Approach，固定版本
ef64608ceb0012f2a0b3d532fddc80243e807cfa，版权所有者 Atsushi Sakai 等，MIT 许可。
本文件为独立适配实现，保留其许可文本如下：

MIT License
Copyright (c) 2016 - now Atsushi Sakai and other contributors
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import json
import math
import pickle
from pathlib import Path

import numpy as np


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


def _heading_to_target(position, yaw, target):
    """按 Habitat X/Z 平面约定计算目标朝向与前向距离。"""
    delta = np.asarray(target) - position
    distance = float(np.linalg.norm(delta))
    desired = math.atan2(-delta[0], -delta[1])
    error = math.atan2(math.sin(desired - yaw), math.cos(desired - yaw))
    return error, distance


def _step(state, speed, yaw_rate, dt):
    """推进差速模型状态，状态字段为 X/Z、朝向、线速度和角速度。"""
    x, z, yaw = state[:3]
    yaw = yaw + yaw_rate * dt
    return np.array([x - speed * math.sin(yaw) * dt,
                     z - speed * math.cos(yaw) * dt,
                     yaw, speed, yaw_rate], dtype=np.float64)


def _rate_limit(current, target, increase_limit, decrease_limit, dt):
    """按照正向加速和制动上限，将控制目标限制到本周期可执行范围。"""
    delta = float(target) - float(current)
    lower = -float(decrease_limit) * float(dt)
    upper = float(increase_limit) * float(dt)
    return float(current) + float(np.clip(delta, lower, upper))


def _lookahead_index(path_points, nearest_index, lookahead_distance):
    """按路线累计米数选取前视目标，避免路径采样密度改变控制器视野。"""
    points = np.asarray(path_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("路线点必须是非空的 N×2 数组")
    index = int(np.clip(nearest_index, 0, len(points) - 1))
    distance = max(0.0, float(lookahead_distance))
    remaining = distance
    while index < len(points) - 1:
        segment = float(np.linalg.norm(points[index + 1] - points[index]))
        if segment >= remaining:
            return index + 1
        remaining -= segment
        index += 1
    return len(points) - 1


def _predict(state, command, config, pedestrian_position, pedestrian_velocity,
             pedestrian_radius):
    """用与执行阶段相同的差速加速度限制预测机器人和行人短时轨迹。"""
    result = [np.asarray(state, dtype=np.float64)]
    current = result[0]
    steps = int(math.ceil(config["horizon"] / config["dt"]))
    for index in range(steps):
        speed = _rate_limit(current[3], command[0], config["max_accel"],
                            config["max_decel"], config["dt"])
        yaw_rate = _rate_limit(current[4], command[1], config["max_yaw_accel"],
                               config["max_yaw_accel"], config["dt"])
        current = _step(current, speed, yaw_rate, config["dt"])
        result.append(current)
    robot = np.asarray(result)
    times = np.arange(len(robot)) * config["dt"] + config["reaction_delay"]
    people = pedestrian_position + times[:, None] * pedestrian_velocity
    clearance = moving_circle_clearance(robot[:, :2], people,
                                        config["robot_radius"], pedestrian_radius)
    return robot, clearance


def _controller(state, path_points, target, pedestrian_position, pedestrian_velocity,
                 pedestrian_radius, config, pathfinder=None, y=0.0):
    """在动态窗口中采样差速指令并选择安全且接近参考路线的候选。"""
    dt = config["dt"]
    v_low = max(0.0, state[3] - config["max_decel"] * dt)
    v_high = min(config["max_speed"], state[3] + config["max_accel"] * dt)
    w_low = max(-config["max_yaw_rate"], state[4] - config["max_yaw_accel"] * dt)
    w_high = min(config["max_yaw_rate"], state[4] + config["max_yaw_accel"] * dt)
    distances = np.linalg.norm(path_points - state[None, :2], axis=1)
    nearest_index = int(np.argmin(distances))
    target_index = _lookahead_index(path_points, nearest_index,
                                    config.get("lookahead_distance", 1.0))
    tracking_target = path_points[target_index]
    heading_error, distance = _heading_to_target(state[:2], state[2], tracking_target)
    preferred_w = np.clip(1.8 * heading_error, -config["max_yaw_rate"], config["max_yaw_rate"])
    preferred_v = min(config["max_speed"], max(0.0, distance * 0.8))
    speeds = np.unique(np.r_[np.linspace(v_low, v_high, 5),
                             np.clip(preferred_v, v_low, v_high)])
    turns = np.unique(np.r_[np.linspace(w_low, w_high, 9),
                            np.clip(preferred_w, w_low, w_high)])
    candidates = []
    for speed in speeds:
        for yaw_rate in turns:
            trajectory, clearance = _predict(
                state, (float(speed), float(yaw_rate)), config,
                pedestrian_position, pedestrian_velocity, pedestrian_radius)
            if clearance < config["safety_margin"]:
                continue
            if pathfinder is not None:
                valid = True
                for sample in trajectory[::max(1, int(0.2 / dt)), :2]:
                    snapped = np.asarray(pathfinder.snap_point(
                        np.array([sample[0], y, sample[1]], dtype=np.float32)))
                    if (not pathfinder.is_navigable(snapped, 0.0)
                            or np.linalg.norm(snapped[[0, 2]] - sample) > 0.25):
                        valid = False
                        break
                if not valid:
                    continue
            goal_cost = np.linalg.norm(trajectory[-1, :2] - tracking_target)
            lane_cost = np.min(np.linalg.norm(trajectory[:, None, :2]
                                               - path_points[None, :, :], axis=2))
            speed_cost = (config["max_speed"] - speed) * 0.10
            smooth_cost = abs(yaw_rate - state[4]) * 0.08
            candidates.append((goal_cost + speed_cost + smooth_cost + 0.1 * lane_cost,
                               float(speed), float(yaw_rate)))
    if not candidates:
        braking_speed = max(0.0, state[3] - config["max_decel"] * dt)
        braking_yaw_rate = float(np.clip(
            state[4], max(-config["max_yaw_rate"], state[4] - config["max_yaw_accel"] * dt),
            min(config["max_yaw_rate"], state[4] + config["max_yaw_accel"] * dt)))
        _, braking_clearance = _predict(
            state, (braking_speed, braking_yaw_rate), config, pedestrian_position,
            pedestrian_velocity, pedestrian_radius)
        return braking_speed, braking_yaw_rate, braking_clearance >= config["safety_margin"]
    _, speed, yaw_rate = min(candidates)
    return speed, yaw_rate, True


def run_controller(start, goal, pedestrian_start, pedestrian_velocity,
                   pedestrian_start_time, config, avoid=True, pathfinder=None,
                   world_y=0.0, reference_path=None, pedestrian_track=None,
                   pedestrian_fps=None):
    """运行单条机器人轨迹与固定直线行人脚本的同步实验。"""
    route = np.asarray(reference_path if reference_path is not None else [goal], dtype=np.float64)
    first_delta = route[min(1, len(route) - 1)] - route[0]
    initial_yaw = math.atan2(-first_delta[0], -first_delta[1])
    state = np.array([start[0], start[1], initial_yaw, 0.0, 0.0], dtype=np.float64)
    dt = config["dt"]
    states, person_states = [state.copy()], []
    avoided_at, failure, elapsed = None, None, 0.0
    last_command = (0.0, 0.0)
    for _ in range(int(config["max_time"] / dt)):
        local_time = max(0.0, elapsed - pedestrian_start_time)
        if pedestrian_track is None:
            person = np.asarray(pedestrian_start, dtype=np.float64) + local_time * np.asarray(pedestrian_velocity)
            observed_velocity = np.asarray(pedestrian_velocity, dtype=np.float64)
        else:
            track_times = np.arange(len(pedestrian_track)) / float(pedestrian_fps)
            person = _interpolate_path(pedestrian_track, track_times,
                                       min(local_time, track_times[-1]))
            previous_time = max(0.0, local_time - 0.3)
            previous = _interpolate_path(pedestrian_track, track_times, previous_time)
            observed_velocity = ((person - previous) / max(local_time - previous_time, dt)
                                 if local_time > 0 else np.zeros(2))
        if (pedestrian_track is not None
                and local_time >= (len(pedestrian_track) - 1) / pedestrian_fps):
            observed_velocity = np.zeros(2)
        person_states.append(person)
        route_points = np.asarray(reference_path if reference_path is not None else [goal])
        nearest_index = int(np.argmin(np.linalg.norm(route_points - state[None, :2], axis=1)))
        tracking_target = route_points[_lookahead_index(
            route_points, nearest_index, config.get("lookahead_distance", 1.0))]
        nominal_error, nominal_distance = _heading_to_target(state[:2], state[2], tracking_target)
        nominal_w = float(np.clip(2.0 * nominal_error,
                                 max(-config["max_yaw_rate"], state[4] - config["max_yaw_accel"] * dt),
                                 min(config["max_yaw_rate"], state[4] + config["max_yaw_accel"] * dt)))
        nominal_speed = float(np.clip(min(config["max_speed"], nominal_distance * 0.8),
                                      max(0.0, state[3] - config["max_decel"] * dt),
                                      min(config["max_speed"], state[3] + config["max_accel"] * dt)))
        prediction_config = dict(config)
        prediction_config["robot_radius"] = config["planning_robot_radius"]
        predicted_clearance = _predict(
            state, (nominal_speed, nominal_w), prediction_config, person, observed_velocity,
            config["pedestrian_radius"])[1]
        if (avoid and elapsed >= pedestrian_start_time
                and elapsed >= config.get("earliest_avoidance_time", 0.0)
                and predicted_clearance < config["trigger_clearance"]):
            command = _controller(state, np.asarray(reference_path if reference_path is not None else [goal]),
                                   goal, person, observed_velocity,
                                   config["pedestrian_radius"], prediction_config, pathfinder,
                                   world_y)
            speed, yaw_rate, feasible = command
            if not feasible:
                failure = failure or f"no_safe_candidate_at_{elapsed:.2f}s"
            baseline_speed = min(config["max_speed"], max(0.0, np.linalg.norm(goal - state[:2])))
            if avoided_at is None and (speed < baseline_speed - 0.08 or abs(yaw_rate) > 0.08):
                avoided_at = elapsed
        else:
            route_points = np.asarray(reference_path if reference_path is not None else [goal])
            nearest_index = int(np.argmin(np.linalg.norm(route_points - state[None, :2], axis=1)))
            route_target = route_points[_lookahead_index(
                route_points, nearest_index, config.get("lookahead_distance", 1.0))]
            heading_error, distance = _heading_to_target(state[:2], state[2], route_target)
            yaw_rate = float(np.clip(2.0 * heading_error,
                                     max(-config["max_yaw_rate"], state[4] - config["max_yaw_accel"] * dt),
                                     min(config["max_yaw_rate"], state[4] + config["max_yaw_accel"] * dt)))
            speed_target = min(config["max_speed"], distance * 0.8)
            speed = float(np.clip(speed_target,
                                  max(0.0, state[3] - config["max_decel"] * dt),
                                  min(config["max_speed"], state[3] + config["max_accel"] * dt)))
        last_command = (speed, yaw_rate)
        state = _step(state, speed, yaw_rate, dt)
        states.append(state.copy())
        elapsed += dt
        if np.linalg.norm(goal - state[:2]) <= 0.15 and state[3] < 0.2:
            break
    local_time = max(0.0, elapsed - pedestrian_start_time)
    final_person = (np.asarray(pedestrian_start) + local_time * np.asarray(pedestrian_velocity)
                    if pedestrian_track is None else
                    _interpolate_path(pedestrian_track, np.arange(len(pedestrian_track))
                                      / float(pedestrian_fps),
                                      min(local_time, (len(pedestrian_track) - 1)
                                          / float(pedestrian_fps))))
    person_states.append(final_person)
    robot_states = np.asarray(states)
    person_states = np.asarray(person_states)
    clearance = moving_circle_clearance(robot_states[:, :2], person_states,
                                        config["robot_radius"], config["pedestrian_radius"])
    if clearance < 0 and failure is None:
        failure = "dynamic_collision"
    if elapsed >= config["max_time"] - dt:
        failure = failure or "timeout"
    return {"robot_states": robot_states, "pedestrian_states": person_states,
            "minimum_clearance_m": clearance, "collision": clearance < 0,
            "avoidance_start_time_s": avoided_at, "duration_s": elapsed,
            "goal_error_m": float(np.linalg.norm(goal - robot_states[-1, :2])),
            "failure_reason": failure, "last_command": last_command}


def _driver_root_and_radius(driver_path):
    """读取 SMPL-X driver 根轨迹，并估算用于局部预测的人体圆形 footprint。"""
    with Path(driver_path).open("rb") as stream:
        driver = pickle.load(stream)
    positions = np.asarray(driver["transl"], dtype=np.float64)
    capsules = np.asarray(driver["proxy_capsules"], dtype=np.float64)
    fps = float(driver["fps"])
    radius = float(np.percentile(capsules[..., 6], 90))
    return positions[:, [0, 2]], capsules, fps, max(radius, 0.3)


def _transform_driver_to_crossing(pedestrian, capsules, robot_path, half_length):
    """将行人根轨迹重采样到机器人路径的反向，并同步刚体旋转胶囊。"""
    pedestrian = np.asarray(pedestrian, dtype=np.float64)
    capsules = np.asarray(capsules, dtype=np.float64).copy()
    robot_path = np.asarray(robot_path, dtype=np.float64)
    if len(pedestrian) < 2 or capsules.ndim != 3 or capsules.shape[0] != len(pedestrian):
        raise ValueError("driver 轨迹和胶囊帧数必须一致且至少包含两个点")
    route_delta = robot_path[-1] - robot_path[0]
    route_norm = float(np.linalg.norm(route_delta))
    if route_norm <= 1e-8:
        raise ValueError("机器人路线长度必须为正")
    tangent = route_delta / route_norm
    reverse_direction = -tangent
    route_lengths = np.linalg.norm(np.diff(robot_path, axis=0), axis=1)
    route_cumulative = np.concatenate(([0.0], np.cumsum(route_lengths)))
    route_length = float(route_cumulative[-1])
    source_delta = pedestrian[-1] - pedestrian[0]
    source_norm = float(np.linalg.norm(source_delta))
    if source_norm <= 1e-8:
        raise ValueError("driver 根轨迹没有水平位移，无法反向映射")
    source_direction = source_delta / source_norm
    source_perpendicular = np.array([-source_direction[1], source_direction[0]])
    source_basis = np.vstack((source_direction, source_perpendicular))
    target_perpendicular = np.array([-reverse_direction[1], reverse_direction[0]])
    target_basis = np.vstack((reverse_direction, target_perpendicular))
    rotation = target_basis.T @ source_basis
    source_cumulative = np.concatenate(([0.0], np.cumsum(
        np.linalg.norm(np.diff(pedestrian, axis=0), axis=1))))
    source_length = float(source_cumulative[-1])
    if source_length <= 1e-8:
        raise ValueError("driver 根轨迹累计长度为零")
    normalized_distance = source_cumulative / source_length * route_length
    reverse_distance = route_length - normalized_distance
    transformed = np.column_stack([
        np.interp(reverse_distance, route_cumulative, robot_path[:, axis])
        for axis in range(2)])
    source = pedestrian.copy()
    for frame in range(len(capsules)):
        offset0 = capsules[frame][:, [0, 2]] - source[frame]
        offset1 = capsules[frame][:, [3, 5]] - source[frame]
        capsules[frame][:, [0, 2]] = offset0 @ rotation.T + transformed[frame]
        capsules[frame][:, [3, 5]] = offset1 @ rotation.T + transformed[frame]
    return transformed, capsules, np.asarray(robot_path, dtype=np.float64)


def _write_crossing_driver(source_path, output_path, robot_path, half_length):
    """将 driver 的根、胶囊和关节姿态同步映射到 A/B 路线的反向轨迹。"""
    with Path(source_path).open("rb") as stream:
        driver = pickle.load(stream)
    transl = np.asarray(driver["transl"], dtype=np.float64)
    capsules = np.asarray(driver["proxy_capsules"], dtype=np.float64)
    pedestrian = transl[:, [0, 2]]
    transformed, transformed_capsules, _ = _transform_driver_to_crossing(
        pedestrian, capsules, robot_path, half_length)
    source_delta = pedestrian[-1] - pedestrian[0]
    source_direction = source_delta / max(float(np.linalg.norm(source_delta)), 1e-12)
    route_delta = np.asarray(robot_path[-1]) - np.asarray(robot_path[0])
    route_tangent = route_delta / max(float(np.linalg.norm(route_delta)), 1e-12)
    reverse_direction = -route_tangent
    source_basis = np.vstack((source_direction, [-source_direction[1], source_direction[0]]))
    target_basis = np.vstack((reverse_direction, [-reverse_direction[1], reverse_direction[0]]))
    rotation_2d = target_basis.T @ source_basis
    rotation_3d = np.array([[rotation_2d[0, 0], 0.0, rotation_2d[0, 1]],
                            [0.0, 1.0, 0.0],
                            [rotation_2d[1, 0], 0.0, rotation_2d[1, 1]]])
    transformed_driver = dict(driver)
    transformed_transl = transl.copy()
    transformed_transl[:, 0] = transformed[:, 0]
    transformed_transl[:, 2] = transformed[:, 1]
    transformed_driver["transl"] = transformed_transl.astype(np.float32)
    transformed_driver["proxy_capsules"] = transformed_capsules.astype(np.float32)
    if "joint_mats" in driver:
        joint_mats = np.asarray(driver["joint_mats"], dtype=np.float64).copy()
        for frame in range(len(joint_mats)):
            world = np.eye(4, dtype=np.float64)
            world[:3, :3] = rotation_3d
            world[:3, 3] = transformed_transl[frame] - rotation_3d @ transl[frame]
            joint_mats[frame] = np.einsum("ab,jbc->jac", world, joint_mats[frame])
        transformed_driver["joint_mats"] = joint_mats.astype(np.float32)
    transformed_driver["experiment_transform"] = {
        "type": "reverse_robot_route_with_heading_reversed",
        "source_driver": str(Path(source_path).resolve()),
        "target_start_xz": transformed[0].tolist(),
    }
    with Path(output_path).open("wb") as stream:
        pickle.dump(transformed_driver, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return transformed_driver


def _interpolate_path(points, timestamps, query):
    """按绝对仿真时间线性插值行人根轨迹。"""
    return np.array([np.interp(query, timestamps, points[:, axis]) for axis in range(2)])


def _distance_to_polyline(points, line):
    """计算轨迹采样点到折线路径各线段的最短平面距离。"""
    points = np.asarray(points, dtype=np.float64)
    line = np.asarray(line, dtype=np.float64)
    if len(line) < 2:
        return np.linalg.norm(points - line[0], axis=-1)
    starts, delta = line[:-1], np.diff(line, axis=0)
    offsets = points[:, None, :] - starts[None, :, :]
    fraction = np.clip(np.sum(offsets * delta[None, :, :], axis=-1)
                       / np.maximum(np.sum(delta * delta, axis=1)[None, :], 1e-12), 0.0, 1.0)
    closest = starts[None, :, :] + fraction[..., None] * delta[None, :, :]
    return np.min(np.linalg.norm(points[:, None, :] - closest, axis=2), axis=1)


def fixed_episode_states(robot_states, pedestrian_track, pedestrian_fps,
                         pedestrian_start_delay, episode_dt, frame_count):
    """把机器人状态和固定行人轨迹采样到相同的绝对 episode 时钟。"""
    robot_states = np.asarray(robot_states, dtype=np.float64)
    track = np.asarray(pedestrian_track, dtype=np.float64)
    if robot_states.ndim != 2 or robot_states.shape[1] != 5 or len(robot_states) < 1:
        raise ValueError("机器人状态必须是非空 T×5 数组")
    if track.ndim != 2 or track.shape[1] != 2 or len(track) < 1:
        raise ValueError("行人轨迹必须是非空 T×2 数组")
    if frame_count < len(robot_states):
        raise ValueError("episode 帧数不能短于机器人状态")
    robot = np.concatenate((robot_states, np.repeat(robot_states[-1:],
                                                    frame_count - len(robot_states), axis=0)))
    timestamps = np.arange(frame_count, dtype=np.float64) * episode_dt
    track_times = np.arange(len(track), dtype=np.float64) / pedestrian_fps
    local_times = np.clip(timestamps - pedestrian_start_delay, 0.0, track_times[-1])
    people = np.column_stack([np.interp(local_times, track_times, track[:, axis])
                              for axis in range(2)])
    return {"robot_states": robot, "pedestrian_states": people,
            "timestamps": timestamps}


def _capsule_clearance(robot_states, robot_times, capsules, fps, start_time, robot_radius):
    """以时间细分方式检查机器人扫掠圆与插值行人胶囊的同步净距。"""
    clearances, collision_time = _capsule_clearance_series(
        robot_states, robot_times, capsules, fps, start_time, robot_radius)
    valid = clearances[np.isfinite(clearances)]
    return (float(valid.min()) if len(valid) else math.inf), collision_time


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


def _distance_series(first, second, first_radius, second_radius):
    """计算同步机器人与行人圆形 footprint 的逐帧表面净距。"""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError("机器人和行人轨迹必须按同一绝对时钟采样")
    return np.linalg.norm(first - second, axis=1) - first_radius - second_radius


def _write_trajectory_csv(path, timestamps, robot_states, pedestrian_states):
    """写出统一绝对时间轴上的机器人/行人轨迹，便于外部复核。"""
    import csv

    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp_s", "robot_x_m", "robot_z_m", "robot_yaw_rad",
                         "robot_speed_mps", "robot_yaw_rate_radps", "pedestrian_x_m",
                         "pedestrian_z_m"])
        for timestamp, robot, pedestrian in zip(timestamps, robot_states, pedestrian_states):
            writer.writerow([f"{timestamp:.6f}", *[f"{value:.6f}" for value in robot],
                             *[f"{value:.6f}" for value in pedestrian]])


def _trajectory_metrics(result, robot_path, finder, ground_y, goal, robot_radius,
                        pedestrian_radius, capsules, pedestrian_fps, start_delay):
    """汇总到达、偏离、速度约束、NavMesh 和连续胶囊净距验收指标。"""
    states = np.asarray(result["robot_states"], dtype=np.float64)
    timestamps = np.asarray(result["timestamps"], dtype=np.float64)
    dt = float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 0.1
    speed = states[:, 3]
    yaw_rate = states[:, 4]
    capsule_series, collision_time = _capsule_clearance_series(
        states, timestamps, capsules, pedestrian_fps, start_delay, robot_radius)
    center_clearance = _distance_series(
        states[:, :2], result["pedestrian_states"], robot_radius, pedestrian_radius)
    arrival = np.flatnonzero((np.linalg.norm(states[:, :2] - goal[None, :], axis=1) <= 0.25)
                             & (speed <= 0.2))
    navigable = all(
        finder.is_navigable(np.asarray(finder.snap_point(
            np.array([state[0], ground_y, state[1]], dtype=np.float32))), 0.0)
        for state in states)
    metrics = {
        "capsule_min_clearance_m": float(np.nanmin(capsule_series)),
        "capsule_collision_time_s": collision_time,
        "minimum_surface_clearance_m": float(np.min(capsule_series)),
        "minimum_center_surface_clearance_m": float(np.min(center_clearance)),
        "max_route_deviation_m": float(np.max(_distance_to_polyline(states[:, :2], robot_path))),
        "arrival_time_s": float(timestamps[arrival[0]]) if len(arrival) else None,
        "arrival_goal_error_m": float(np.linalg.norm(states[-1, :2] - goal)),
        "all_steps_navigable": bool(navigable),
        "max_speed_mps": float(np.max(np.abs(speed))),
        "max_abs_yaw_rate_radps": float(np.max(np.abs(yaw_rate))),
        "max_acceleration_mps2": float(np.max(np.diff(speed) / dt)) if len(speed) > 1 else 0.0,
        "max_deceleration_mps2": float(np.max(-np.diff(speed) / dt)) if len(speed) > 1 else 0.0,
        "max_yaw_acceleration_radps2": float(np.max(np.abs(np.diff(yaw_rate) / dt)))
        if len(yaw_rate) > 1 else 0.0,
    }
    result["capsule_clearance_series"] = capsule_series
    result["center_clearance_series"] = center_clearance
    return metrics


def run_experiment(args):
    """用相同输入运行无避障与避障两组对照并写出报告图表。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from habitat_sim.nav import PathFinder, ShortestPath

    driver_path = Path(args.driver).resolve()
    navmesh_path = Path(args.navmesh).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    finder = PathFinder()
    if not finder.load_nav_mesh(str(navmesh_path)):
        raise RuntimeError(f"无法加载 NavMesh：{navmesh_path}")
    start = np.asarray(args.start, dtype=np.float32)
    goal = np.asarray(args.goal, dtype=np.float32)
    path = ShortestPath()
    path.requested_start, path.requested_end = start, goal
    if not finder.find_path(path):
        raise RuntimeError("指定起终点不在同一 NavMesh 连通区域")
    robot_path = np.asarray(path.points, dtype=np.float64)[:, [0, 2]]
    pedestrian, capsules, pedestrian_fps, ped_radius = _driver_root_and_radius(driver_path)
    robot_start, robot_goal = robot_path[0], robot_path[-1]
    pedestrian, capsules, crossing = _transform_driver_to_crossing(
        pedestrian, capsules, robot_path, args.crossing_half_length)
    crossing_driver_path = output / "pedestrian_driver_crossing.pkl"
    _write_crossing_driver(driver_path, crossing_driver_path, robot_path,
                           args.crossing_half_length)
    pedestrian_start = pedestrian[0]
    # Driver 的根轨迹是唯一行人输入；起播延迟只改变其在 episode 绝对时钟中的相位。
    velocity = np.zeros(2, dtype=np.float64)
    dt = 0.1
    config = {"dt": dt, "max_speed": 1.2, "max_yaw_rate": 1.2,
              "max_yaw_accel": 4.0, "max_accel": 1.0, "max_decel": 1.5,
              "horizon": 2.5, "reaction_delay": 0.2, "robot_radius": args.robot_radius,
              "planning_robot_radius": args.robot_radius + 0.10,
              "pedestrian_radius": ped_radius, "safety_margin": 0.05,
              "trigger_clearance": 0.35,
              "max_time": args.max_time}
    # 机器人按给定路线 A->B 行驶；行人 driver 从 B 沿同一路线反向走回 A。
    start = robot_start
    goal = robot_goal
    reference_path = robot_path
    robot_nominal = run_controller(
        start, goal, pedestrian_start, velocity, 0.0, config,
        avoid=False, pathfinder=finder,
        world_y=float(path.points[0][1]), reference_path=reference_path,
        pedestrian_track=pedestrian, pedestrian_fps=pedestrian_fps)
    nominal_times = np.arange(len(robot_nominal["robot_states"])) * dt
    robot_length = float(np.linalg.norm(np.diff(robot_path, axis=0), axis=1).sum())
    collision_target_time = float(np.interp(robot_length * 0.5,
        np.concatenate(([0.0], np.cumsum(np.linalg.norm(
            np.diff(robot_nominal["robot_states"][:, :2], axis=0), axis=1)))),
        nominal_times))
    calibrated = []
    for delay in np.arange(collision_target_time - 1.5,
                           collision_target_time + 1.51, 0.05):
        candidate = run_controller(start, goal, pedestrian_start, velocity, delay, config,
                                   avoid=False, pathfinder=finder,
                                   world_y=float(path.points[0][1]), reference_path=reference_path,
                                   pedestrian_track=pedestrian, pedestrian_fps=pedestrian_fps)
        candidate_times = np.arange(len(candidate["robot_states"])) * dt
        candidate_clear, candidate_collision_time = _capsule_clearance(
            candidate["robot_states"], candidate_times, capsules, pedestrian_fps,
            float(delay), args.robot_radius)
        if candidate_clear < 0:
            calibrated.append((float(delay), candidate, candidate_clear, candidate_collision_time))
    if not calibrated:
        raise RuntimeError("未能自动标定无避障必撞的行人起播时间；请更换路线或行人 driver")
    # 优先选择最接近路线中点会面的必撞相位，使碰撞发生在 A/B 之间。
    selected_delay, base, baseline_clear, baseline_collision_time = min(
        calibrated, key=lambda item: abs(item[3] - collision_target_time)
        if item[3] is not None else math.inf)
    base["capsule_min_clearance_m"] = baseline_clear
    base["capsule_collision_time_s"] = baseline_collision_time
    base["collision"] = baseline_collision_time is not None
    base["pedestrian_start_delay_s"] = selected_delay
    if baseline_clear >= 0:
        raise RuntimeError("基线轨迹未发生碰撞；请调整行人路线、速度或 --pedestrian-delay")
    baseline_track = fixed_episode_states(
        base["robot_states"], pedestrian, pedestrian_fps, selected_delay, dt,
        int(math.ceil(args.episode_seconds / dt)))
    base["robot_states"] = baseline_track["robot_states"]
    base["pedestrian_states"] = baseline_track["pedestrian_states"]
    base["timestamps"] = baseline_track["timestamps"]
    base["metrics"] = _trajectory_metrics(
        base, robot_path, finder, float(path.points[0][1]), goal,
        args.robot_radius, ped_radius, capsules, pedestrian_fps, selected_delay)
    _write_trajectory_csv(
        output / "pedestrian_fixed_track.csv",
        np.arange(len(pedestrian), dtype=np.float64) / pedestrian_fps + selected_delay,
        np.column_stack((pedestrian[:, 0], pedestrian[:, 1],
                         np.zeros((len(pedestrian), 3), dtype=np.float64))),
        pedestrian)
    results = {"baseline_no_avoidance": base}
    # 实验允许读取未来真值，因此将动作触发限制在验收窗口中点附近；
    # 触发后具体速度/角速度仍由局部候选评估决定。
    config["earliest_avoidance_time"] = max(
        0.0, float(baseline_collision_time) - 1.25)
    for name in ("dynamic_avoidance",):
        result = run_controller(start, goal, pedestrian_start, velocity, selected_delay,
                                config, avoid=True, pathfinder=finder,
                                world_y=float(path.points[0][1]), reference_path=reference_path,
                                pedestrian_track=pedestrian, pedestrian_fps=pedestrian_fps)
        episode_frame_count = max(len(baseline_track["timestamps"]),
                                  len(result["robot_states"]))
        fixed_track = fixed_episode_states(
            result["robot_states"], pedestrian, pedestrian_fps, selected_delay, dt,
            episode_frame_count)
        if len(base["robot_states"]) < episode_frame_count:
            base["robot_states"] = np.concatenate((
                base["robot_states"], np.repeat(base["robot_states"][-1:],
                    episode_frame_count - len(base["robot_states"]), axis=0)))
            base["pedestrian_states"] = fixed_track["pedestrian_states"].copy()
            base["timestamps"] = fixed_track["timestamps"].copy()
            base["metrics"] = _trajectory_metrics(
                base, robot_path, finder, float(path.points[0][1]), goal,
                args.robot_radius, ped_radius, capsules, pedestrian_fps, selected_delay)
        result["robot_states"] = fixed_track["robot_states"]
        result["pedestrian_states"] = fixed_track["pedestrian_states"]
        result["timestamps"] = fixed_track["timestamps"]
        result["pedestrian_start_delay_s"] = selected_delay
        result["metrics"] = _trajectory_metrics(
            result, robot_path, finder, float(path.points[0][1]), goal,
            args.robot_radius, ped_radius, capsules, pedestrian_fps, selected_delay)
        result["collision"] = result["metrics"]["capsule_collision_time_s"] is not None
        result["baseline_collision_time_s"] = baseline_collision_time
        result["avoidance_lead_time_s"] = (
            baseline_collision_time - result["avoidance_start_time_s"]
            if result["avoidance_start_time_s"] is not None else None)
        result["success"] = (not result["collision"] and result["failure_reason"] is None
                              and result["metrics"]["arrival_goal_error_m"] <= 0.25
                              and result["metrics"]["minimum_surface_clearance_m"] >= 0.0
                              and result["avoidance_lead_time_s"] is not None
                              and 1.0 <= result["avoidance_lead_time_s"] <= 1.5
                              and result["metrics"]["all_steps_navigable"]
                              and result["metrics"]["max_route_deviation_m"] <= 1.0)
        results[name] = result
    report = {"config": config, "input_driver": str(crossing_driver_path.resolve()),
              "source_driver": str(driver_path),
              "navmesh": str(navmesh_path), "start_xz": start.tolist(),
              "goal_xz": goal.tolist(), "pedestrian_crossing_xz": crossing.tolist(),
              "pedestrian_driver_fps": pedestrian_fps, "scenarios": {}}
    for name, result in results.items():
        report["scenarios"][name] = {
            key: value for key, value in result.items()
            if key not in ("robot_states", "pedestrian_states", "timestamps",
                           "capsule_clearance_series", "center_clearance_series",
                           "metrics")}
        report["scenarios"][name].update(result.get("metrics", {}))
        report["scenarios"][name]["robot_frames"] = len(result["robot_states"])
        np.savez_compressed(output / f"{name}.npz", robot_states=result["robot_states"],
                            pedestrian_states=result["pedestrian_states"],
                            timestamps=result["timestamps"],
                            capsule_clearance=result["capsule_clearance_series"],
                            center_clearance=result["center_clearance_series"])
        _write_trajectory_csv(output / f"{name}.csv", result["timestamps"],
                              result["robot_states"], result["pedestrian_states"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(robot_path[:, 0], robot_path[:, 1], "--", color="#778899", label="Global route")
    for name, color in (("baseline_no_avoidance", "#d95f02"),
                        ("dynamic_avoidance", "#1b9e77")):
        states = results[name]["robot_states"]
        people = results[name]["pedestrian_states"]
        axes[0].plot(states[:, 0], states[:, 1], color=color, label=name)
        axes[0].plot(people[:, 0], people[:, 1], ":", color=color, alpha=0.8)
    axes[0].set_aspect("equal"); axes[0].grid(True); axes[0].legend()
    for name, color in (("baseline_no_avoidance", "#d95f02"),
                        ("dynamic_avoidance", "#1b9e77")):
        result = results[name]
        states = result["robot_states"]
        axes[1].plot(result["timestamps"], result["center_clearance_series"],
                     color=color, label=f"{name} surface clearance")
    axes[1].axhline(0.0, color="red", linestyle="--", label="collision")
    axes[1].set_xlabel("Simulation time (s)"); axes[1].set_ylabel("Surface clearance (m)")
    axes[1].grid(True); axes[1].legend()
    fig.tight_layout(); fig.savefig(output / "comparison.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for name, color in (("baseline_no_avoidance", "#d95f02"),
                        ("dynamic_avoidance", "#1b9e77")):
        result = results[name]
        axes[0].plot(result["timestamps"], result["center_clearance_series"],
                     color=color, label=name)
        axes[1].plot(result["timestamps"], result["robot_states"][:, 3],
                     color=color, label=name)
    axes[0].axhline(0.0, color="#b2182b", linestyle="--")
    axes[0].set_ylabel("Surface clearance (m)")
    axes[1].set_ylabel("Robot speed (m/s)"); axes[1].set_xlabel("Absolute episode time (s)")
    for axis in axes:
        axis.grid(True, alpha=0.3); axis.legend()
    fig.tight_layout(); fig.savefig(output / "clearance_speed_timeseries.png", dpi=180)
    plt.close(fig)
    report["experiment_contract"] = {
        "baseline_A_is_original_camera_trajectory": True,
        "dynamic_B_only_changes_robot_local_control": True,
        "same_pedestrian_driver_and_absolute_timeline": True,
        "same_fixed_episode_frame_count": len(results["baseline_no_avoidance"]["timestamps"]),
        "pedestrian_track_is_frozen": True,
        "pedestrian_track_source": str(driver_path),
        "pedestrian_track_transform": "arc_length_resampled_reverse_robot_route_with_heading_reversed",
        "avoidance_lead_time_acceptance_s": [1.0, 1.5],
        "robot_model_rendered": False,
    }
    report["success"] = bool(
        results["baseline_no_avoidance"]["collision"]
        and results["dynamic_avoidance"]["success"]
    )
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["success"]:
        raise RuntimeError("动态避障未通过验收；请查看 report.json 与轨迹图")


def main():
    """解析可复现实验输入并启动动态行人对照仿真。"""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", default="outputs/person-a.driver.pkl")
    parser.add_argument("--navmesh", default="data/scene_fullres/wanda.navmesh")
    parser.add_argument("--output", default="outputs/dynamic-avoidance")
    parser.add_argument("--start", nargs=3, type=float, default=[-36.0, 10.9, 5.0])
    parser.add_argument("--goal", nargs=3, type=float, default=[-30.0, 10.9, 5.0])
    parser.add_argument("--pedestrian-speed", type=float, default=0.85)
    parser.add_argument("--pedestrian-delay", type=float, default=0.0)
    parser.add_argument("--time-offset", type=float, default=8.0)
    parser.add_argument("--crossing-half-length", type=float, default=2.5)
    parser.add_argument("--robot-radius", type=float, default=0.25)
    parser.add_argument("--max-time", type=float, default=30.0)
    parser.add_argument("--episode-seconds", type=float, default=8.2)
    run_experiment(parser.parse_args())


if __name__ == "__main__":
    main()
