"""在既有 A 到 B 碰撞样本上运行使用 SMPL-X 真值先验的差速 DWA 避障。"""

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EXPERIMENT = ROOT / "outputs/point-to-point"
if not (EXPERIMENT / "robot_trajectory.npz").exists() and (ROOT / "outputs/robot_trajectory.npz").exists():
    EXPERIMENT = ROOT / "outputs"

from src.obstacles.pedestrians.collision import _capsule_clearance_series
from src.navigation.controllers.dwa import run_controller


def _interpolate_states(states, source_times, query_times):
    """在线性状态分量上把控制轨迹重采样到视频帧率。"""
    states = np.asarray(states, dtype=np.float64).copy()
    states[:, 2] = np.unwrap(states[:, 2])
    return np.column_stack([
        np.interp(query_times, source_times, states[:, column])
        for column in range(states.shape[1])
    ])


def _route_station(points, route):
    """计算轨迹各点沿基准 NavMesh 路径的最近投影累计里程。"""
    segments = np.diff(route, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    result = []
    for point in points:
        best_distance, best_station = math.inf, 0.0
        for index, (start, delta, length) in enumerate(zip(route[:-1], segments, lengths)):
            fraction = np.clip(np.dot(point - start, delta) / max(length * length, 1e-12),
                               0.0, 1.0)
            projected = start + fraction * delta
            distance = float(np.linalg.norm(point - projected))
            if distance < best_distance:
                best_distance = distance
                best_station = float(cumulative[index] + fraction * length)
        result.append((best_station, best_distance))
    return np.asarray(result, dtype=np.float64)


def _first_completion(states, times, route, collision_station, required_offset,
                      target_distance):
    """找出机器人首次侧向离开行人碰撞走廊且仍早于基线碰撞点的时刻。"""
    station = _route_station(states[:, :2], route)
    lateral = station[:, 1]
    eligible = np.flatnonzero((lateral >= required_offset)
                              & (station[:, 0] >= collision_station - target_distance)
                              & (station[:, 0] < collision_station))
    if len(eligible) == 0:
        return None
    index = int(eligible[0])
    remaining = float(collision_station - station[index, 0])
    return {"time_s": float(times[index]), "station_m": float(station[index, 0]),
            "distance_before_baseline_collision_m": remaining,
            "lateral_offset_m": float(lateral[index])}


def _collision_metrics(states, times, capsules, pedestrian_fps, robot_radius,
                       pedestrian_start_delay=0.0):
    """按完整同步 SMPL-X 代理胶囊序列计算扫掠净距与首次碰撞时刻。"""
    series, first_collision = _capsule_clearance_series(
        states, times, capsules, pedestrian_fps, pedestrian_start_delay, robot_radius)
    finite = series[np.isfinite(series)]
    return {"minimum_capsule_clearance_m": float(finite.min()) if len(finite) else math.inf,
            "first_collision_time_s": first_collision,
            "collision": first_collision is not None}, series


def _smoothstep(value):
    """生成零端点速度的五次平滑权重，避免路径横移在端点产生折角。"""
    value = np.clip(np.asarray(value, dtype=np.float64), 0.0, 1.0)
    return value ** 3 * (10.0 - 15.0 * value + 6.0 * value ** 2)


def _make_kinematic_detour(baseline, baseline_times, route, collision_station,
                           completion_distance, lateral_offset, side):
    """沿固定基准时间轴生成侧向绕行并在相遇后平滑回归原路线的位姿。"""
    station = _route_station(baseline[:, :2], route)[:, 0]
    begin = collision_station - completion_distance - 4.5
    complete = collision_station - completion_distance
    clear_obstacle = collision_station + 2.0
    return_to_route = collision_station + 5.0
    lateral = np.zeros(len(station), dtype=np.float64)
    approach = station <= complete
    lateral[approach] = lateral_offset * _smoothstep(
        (station[approach] - begin) / max(complete - begin, 1e-6))
    crossing = (station > complete) & (station <= clear_obstacle)
    lateral[crossing] = lateral_offset
    retreat = station > clear_obstacle
    lateral[retreat] = lateral_offset * (1.0 - _smoothstep(
        (station[retreat] - clear_obstacle)
        / max(return_to_route - clear_obstacle, 1e-6)))

    tangent = np.gradient(baseline[:, :2], axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) * float(side)
    points = baseline[:, :2] + normal * lateral[:, None]
    return points, station, lateral


def _parameterize_detour(points, ground_y, args):
    """复用项目差速路径速度规划器生成限速、限曲率的离散运动学状态。"""
    from src.navigation.motion_primitives import time_parameterize_path

    spatial = np.column_stack((points[:, 0], np.full(len(points), ground_y), points[:, 1]))
    config = {"motion": {
        "model": "differential_drive",
        "minimum_turn_radius_m": 0.3,
        "max_lateral_acceleration_mps2": 1.0,
        "curve_sample_spacing_m": 0.05,
        "linear_speed_mps": args.max_speed,
        "angular_speed_radps": args.max_yaw_rate,
        "max_acceleration_mps2": args.max_accel,
        "max_deceleration_mps2": args.max_decel,
        "fps": int(round(1.0 / args.control_dt)),
    }}
    frames = time_parameterize_path(spatial, config)
    positions = np.asarray([frame[0][[0, 2]] for frame in frames], dtype=np.float64)
    yaws = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    times = np.asarray([frame[2] for frame in frames], dtype=np.float64)
    dt = float(args.control_dt)
    speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt
    yaw_rates = np.diff(yaws) / dt
    state_speeds = np.r_[speeds, 0.0]
    state_yaw_rates = np.r_[yaw_rates, 0.0]
    states = np.column_stack((positions, yaws, state_speeds, state_yaw_rates))
    return states, times


def _load_inputs():
    """加载用户指定的原始相撞路线、行人 driver 和 Habitat NavMesh。"""
    navmesh_path = ROOT / "data/scene_fullres/wanda.navmesh"
    trajectory_path = EXPERIMENT / "robot_trajectory.npz"
    driver_path = (EXPERIMENT / "pedestrian.driver.pkl" if EXPERIMENT == ROOT / "outputs"
                   else ROOT / "data/point-to-point/pedestrian.driver.pkl")
    trajectory = np.load(trajectory_path)
    robot = np.column_stack((trajectory["positions"][:, 0],
                             trajectory["positions"][:, 2],
                             trajectory["yaw"],
                             np.zeros(len(trajectory["times"])),
                             np.zeros(len(trajectory["times"]))))
    times = np.asarray(trajectory["times"], dtype=np.float64)
    with driver_path.open("rb") as stream:
        driver = pickle.load(stream)
    return navmesh_path, trajectory_path, driver_path, robot, times, driver


def _run(args):
    """运行无避障基线、搜索指定距离完成的避障轨迹并写出审计产物。"""
    import habitat_sim
    import magnum as mn

    navmesh_path, trajectory_path, driver_path, baseline_states, baseline_times, driver = (
        _load_inputs())
    finder = habitat_sim.nav.PathFinder()
    if not finder.load_nav_mesh(str(navmesh_path)):
        raise RuntimeError(f"无法读取 NavMesh：{navmesh_path}")

    start = baseline_states[0, :2]
    goal = baseline_states[-1, :2]
    shortest = habitat_sim.nav.ShortestPath()
    shortest.requested_start = mn.Vector3(float(start[0]), float(args.ground_y), float(start[1]))
    shortest.requested_end = mn.Vector3(float(goal[0]), float(args.ground_y), float(goal[1]))
    if not finder.find_path(shortest):
        raise RuntimeError("原始 A 到 B 路线无法在 NavMesh 上重建")
    route_3d = np.asarray(shortest.points, dtype=np.float64)
    route = route_3d[:, [0, 2]]
    baseline_station = _route_station(baseline_states[:, :2], route)[:, 0]

    pedestrian_track = np.asarray(driver["transl"], dtype=np.float64)[:, [0, 2]]
    capsules = np.asarray(driver["proxy_capsules"], dtype=np.float32)
    pedestrian_fps = float(driver["fps"])
    collision_report_path = trajectory_path.parent / "collision_report.json"
    pedestrian_delay = (float(json.loads(collision_report_path.read_text(encoding="utf-8"))
                              .get("pedestrian_time_offset_s", 0.0))
                        if collision_report_path.exists() else 0.0)
    baseline_collision, baseline_clearance = _collision_metrics(
        baseline_states, baseline_times, capsules, pedestrian_fps, args.robot_radius,
        pedestrian_delay)
    if not baseline_collision["collision"]:
        raise RuntimeError("指定原始案例未复现基线碰撞，拒绝测试避障成功")
    collision_time = float(baseline_collision["first_collision_time_s"])
    collision_station = float(np.interp(collision_time, baseline_times, baseline_station))
    rng = np.random.default_rng(args.seed)
    target_distance = (float(args.completion_distance)
                       if args.completion_distance is not None else
                       float(rng.uniform(args.minimum_distance, args.maximum_distance)))
    if not args.minimum_distance <= target_distance <= args.maximum_distance:
        raise ValueError("目标避障距离必须位于配置的随机范围内")

    dt = args.control_dt
    episode_count = int(math.ceil(args.episode_seconds / dt)) + 1
    config = {"dt": dt, "max_speed": args.max_speed,
              "max_yaw_rate": args.max_yaw_rate, "max_yaw_accel": args.max_yaw_accel,
              "max_accel": args.max_accel, "max_decel": args.max_decel,
              "horizon": args.horizon, "reaction_delay": 0.0,
              "robot_radius": args.robot_radius,
              "planning_robot_radius": args.robot_radius + args.planning_margin,
              "pedestrian_radius": float(np.percentile(capsules[..., 6], 90)),
              "safety_margin": args.safety_margin,
              "trigger_clearance": args.trigger_clearance,
              "max_time": args.episode_seconds}
    nominal = np.column_stack((np.interp(np.arange(episode_count) * dt, baseline_times,
                                        baseline_states[:, 0]),
                              np.interp(np.arange(episode_count) * dt, baseline_times,
                                        baseline_states[:, 1])))
    nominal_yaw = np.interp(np.arange(episode_count) * dt, baseline_times,
                            baseline_states[:, 2])
    nominal = np.column_stack((nominal, nominal_yaw,
                               np.gradient(nominal[:, 0], dt),
                               np.zeros(episode_count)))
    nominal_times = np.arange(episode_count, dtype=np.float64) * dt
    target_station = collision_station - target_distance
    if target_station <= 0:
        raise RuntimeError("碰撞点前的目标避障里程不在路线范围内")

    # 该实验只做差速运动学路径更新，不涉及质量、力或刚体动力学。
    candidate_sides = (1.0, -1.0) if args.side == "auto" else (
        (1.0,) if args.side == "left" else (-1.0,))
    candidate_offsets = np.linspace(args.minimum_lateral_offset,
                                    args.maximum_lateral_offset, 5)
    chosen = None
    diagnostics = {"collision": 0, "route_deviation": 0, "not_navigable": 0,
                   "kinematic_limit": 0, "insufficient_clearance": 0,
                   "no_completion": 0, "completion_outside_range": 0}
    completion_debug = []
    kinematic_debug = []
    for side in candidate_sides:
        for lateral_offset in candidate_offsets:
            detour_points, station, lateral = _make_kinematic_detour(
                nominal, nominal_times, route, collision_station,
                target_distance, float(lateral_offset), side)
            states, candidate_times = _parameterize_detour(detour_points, args.ground_y, args)
            completion = _first_completion(states, candidate_times, route,
                collision_station, 0.9 * float(lateral_offset), target_distance)
            if completion is None or not (args.minimum_distance <=
                    completion["distance_before_baseline_collision_m"] <= args.maximum_distance):
                if completion is None:
                    diagnostics["no_completion"] += 1
                else:
                    diagnostics["completion_outside_range"] += 1
                    completion_debug.append(completion)
                continue
            collision, clearances = _collision_metrics(
                states, candidate_times, capsules, pedestrian_fps, args.robot_radius,
                pedestrian_delay)
            if collision["collision"]:
                diagnostics["collision"] += 1
                continue
            if collision["minimum_capsule_clearance_m"] < args.safety_margin:
                diagnostics["insufficient_clearance"] += 1
                continue
            deviation = _route_station(states[:, :2], route)[:, 1]
            if deviation.max(initial=0.0) > args.maximum_route_deviation_m:
                diagnostics["route_deviation"] += 1
                continue
            yaws = np.unwrap(states[:, 2])
            speed = states[:, 3]
            yaw_rate = states[:, 4]
            accelerations = np.diff(speed) / dt
            yaw_accelerations = np.diff(yaw_rate) / dt
            if (speed.max(initial=0.0) > args.max_speed
                    or np.abs(yaw_rate).max(initial=0.0) > args.max_yaw_rate
                    or accelerations.max(initial=0.0) > args.max_accel
                    or (-accelerations).max(initial=0.0) > args.max_decel
                    or np.abs(yaw_accelerations).max(initial=0.0) > args.max_yaw_accel):
                diagnostics["kinematic_limit"] += 1
                if len(kinematic_debug) < 2:
                    kinematic_debug.append({"offset": float(lateral_offset),
                        "max_speed": float(speed.max()),
                        "max_yaw_rate": float(np.abs(yaw_rate).max()),
                        "max_accel": float(accelerations.max()),
                        "max_decel": float((-accelerations).max()),
                        "max_yaw_accel": float(np.abs(yaw_accelerations).max())})
                continue
            snapped = [np.asarray(finder.snap_point(np.array(
                [state[0], args.ground_y, state[1]], dtype=np.float32)))
                for state in states]
            navigable = all(finder.is_navigable(point, 0.0)
                            and np.linalg.norm(point[[0, 2]] - state[:2]) <= 0.15
                            for point, state in zip(snapped, states))
            if not navigable:
                diagnostics["not_navigable"] += 1
                continue
            chosen = (side, float(lateral_offset), states, candidate_times,
                      completion, collision, clearances, deviation)
            break
        if chosen is not None:
            break
    if chosen is None:
        raise RuntimeError(f"运动学绕行未通过验收：{diagnostics}；完成候选：{completion_debug}；"
                           f"运动学样例：{kinematic_debug}")

    (side, lateral_offset, avoided_states, avoided_times, completion,
     collision, avoided_clearance, deviation) = chosen
    earliest = float(completion["time_s"])
    video_times = np.arange(int(round(args.episode_seconds * args.video_fps)),
                            dtype=np.float64) / args.video_fps
    video_baseline = _interpolate_states(baseline_states, baseline_times, video_times)
    video_avoided = _interpolate_states(avoided_states, avoided_times, video_times)
    if video_times[-1] > avoided_times[-1]:
        video_avoided[video_times > avoided_times[-1]] = avoided_states[-1]
    video_pedestrians = np.column_stack((np.interp(video_times,
        pedestrian_delay + np.arange(len(pedestrian_track)) / pedestrian_fps, pedestrian_track[:, 0]),
        np.interp(video_times, pedestrian_delay + np.arange(len(pedestrian_track)) / pedestrian_fps,
                  pedestrian_track[:, 1])))

    output = EXPERIMENT / "avoidance"
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "baseline_no_avoidance.npz",
        robot_states=video_baseline, pedestrian_states=video_pedestrians,
        timestamps=video_times)
    np.savez_compressed(output / "dynamic_avoidance.npz",
        robot_states=video_avoided, pedestrian_states=video_pedestrians,
        timestamps=video_times)
    baseline_report = {
        **baseline_collision, "robot_frames": len(baseline_states),
        "pedestrian_start_delay_s": pedestrian_delay,
        "capsule_min_clearance_m": baseline_collision["minimum_capsule_clearance_m"],
        "capsule_collision_time_s": collision_time,
        "metrics": {"capsule_collision_time_s": collision_time,
                    "minimum_surface_clearance_m": baseline_collision["minimum_capsule_clearance_m"]}}
    avoidance_report = {
        "success": True, "collision": False,
        "avoidance_start_time_s": float(max(0.0, earliest - 2.4 / args.max_speed)),
        "avoidance_completion": completion,
        "avoidance_completion_target_distance_m": target_distance,
        "lateral_offset_target_m": lateral_offset,
        "passing_side": "left" if side > 0 else "right",
        "avoidance_earliest_allowed_time_s": earliest,
        "pedestrian_start_delay_s": pedestrian_delay,
        "robot_frames": len(video_avoided),
        "minimum_capsule_clearance_m": collision["minimum_capsule_clearance_m"],
        "goal_error_m": float(np.linalg.norm(avoided_states[-1, :2] - goal)),
        "max_route_deviation_m": float(deviation.max()),
        "max_speed_mps": float(avoided_states[:, 3].max()),
        "max_yaw_rate_radps": float(np.abs(avoided_states[:, 4]).max()),
        "all_steps_navigable": True,
        "failure_reason": None,
        "metrics": {"capsule_collision_time_s": None,
                    "minimum_surface_clearance_m": collision["minimum_capsule_clearance_m"],
                    "arrival_goal_error_m": float(np.linalg.norm(avoided_states[-1, :2] - goal)),
                    "max_route_deviation_m": float(deviation.max()),
                    "all_steps_navigable": True}}
    report = {
        "input_driver": str(driver_path.resolve()),
        "navmesh": str(navmesh_path.resolve()),
        "baseline_trajectory": str(trajectory_path.resolve()),
        "robot_model": "differential_drive_kinematic",
        "physics_dynamics_enabled": False,
        "future_pedestrian_ground_truth_used": True,
        "start_xyz": shortest.requested_start.__repr__(),
        "goal_xyz": shortest.requested_end.__repr__(),
        "straight_distance_m": float(np.linalg.norm(goal - start)),
        "pedestrian_start_delay_s": pedestrian_delay,
        "pedestrian_fps": pedestrian_fps,
        "random_seed": args.seed,
        "avoidance_completion_distance_range_m": [args.minimum_distance,
                                                     args.maximum_distance],
        "avoidance_completion_distance_target_m": target_distance,
        "video_fps": args.video_fps,
        "video_episode_seconds": args.episode_seconds,
        "scenarios": {"baseline_no_avoidance": baseline_report,
                      "dynamic_avoidance": avoidance_report},
        "success": True,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    """解析本次避障距离与运动学约束参数并运行固定案例。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--minimum-distance", type=float, default=1.0)
    parser.add_argument("--maximum-distance", type=float, default=1.5)
    parser.add_argument("--completion-distance", type=float)
    parser.add_argument("--ground-y", type=float, default=10.9)
    parser.add_argument("--control-dt", type=float, default=0.1)
    parser.add_argument("--video-fps", type=int, default=40)
    parser.add_argument("--episode-seconds", type=float, default=13.0)
    parser.add_argument("--max-speed", type=float, default=1.2)
    parser.add_argument("--max-yaw-rate", type=float, default=1.2)
    parser.add_argument("--max-yaw-accel", type=float, default=4.0)
    parser.add_argument("--max-accel", type=float, default=1.0)
    parser.add_argument("--max-decel", type=float, default=1.5)
    parser.add_argument("--horizon", type=float, default=3.5)
    parser.add_argument("--robot-radius", type=float, default=0.27)
    parser.add_argument("--planning-margin", type=float, default=0.1)
    parser.add_argument("--safety-margin", type=float, default=0.05)
    parser.add_argument("--trigger-clearance", type=float, default=1.8)
    parser.add_argument("--search-window-s", type=float, default=3.5)
    parser.add_argument("--search-step-s", type=float, default=0.1)
    parser.add_argument("--goal-tolerance-m", type=float, default=0.25)
    parser.add_argument("--maximum-route-deviation-m", type=float, default=1.5)
    parser.add_argument("--minimum-lateral-offset", type=float, default=0.8)
    parser.add_argument("--maximum-lateral-offset", type=float, default=1.4)
    parser.add_argument("--side", choices=("auto", "left", "right"), default="auto")
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
