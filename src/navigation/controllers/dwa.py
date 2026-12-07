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

import math
import numpy as np
from src.obstacles.pedestrians.collision import moving_circle_clearance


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

def _interpolate_path(points, timestamps, query):
    """按绝对仿真时间线性插值行人根轨迹。"""
    return np.array([np.interp(query, timestamps, points[:, axis]) for axis in range(2)])
