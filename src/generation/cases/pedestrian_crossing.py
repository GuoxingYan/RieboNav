"""行人交会单案例的规划、渲染、重试与产物编排。"""

import copy
import json
import pickle
from pathlib import Path

import habitat_sim as hs
import numpy as np

from src.config import resolve_path
from src.navigation.planner import choose_route
from src.navigation.motion_primitives import time_parameterize_path
from src.navigation.route_geometry import project_route_stations
from src.navigation.pedestrian_detour import plan_avoidance, _candidate_corridor_navigable
from src.navigation.trajectory import _resample_frames
from src.obstacles.pedestrians.driver import _read_avatar_driver
from src.obstacles.orchestration.pedestrian_crossing import _driver_specs
from src.obstacles.pedestrians.crossing import sample_crossing_stations
from src.obstacles.pedestrians.collision import _validate_render_frames, _find_collision_timing
from src.recording.pedestrian_capture import _write_mcap
from src.simulation.avatars import _simulator, write_dataset, AVATARS


def _next_retry_args(args, route_seed, resample_index):
    """生成下一个整案尝试配置；达到重采样上限时返回空值。"""
    if resample_index >= args.maximum_case_resamples:
        return None
    retry_args = copy.copy(args)
    retry_args.seed = int(route_seed) + 1
    return retry_args


def _retry_case(index, config, args, output_root, sim_template, route_seed,
                resample_index, error):
    """保留当前失败尝试并按新种子重新执行完整案例。"""
    retry_args = _next_retry_args(args, route_seed, resample_index)
    if retry_args is None:
        raise RuntimeError(
            f"已重采样 {resample_index} 次仍未得到有效案例；最后失败：{error}") from error
    print(f"case_{index:04d}: {error}；保留诊断并重采样整案 "
          f"{resample_index + 1}/{args.maximum_case_resamples}", flush=True)
    return run_case(index, config, retry_args, output_root, sim_template,
                    resample_index + 1)




def _make_baseline(path, config):
    """按既有路线速度规划器将采样 NavMesh 折线生成差速基线运镜。"""
    baseline_config = copy.deepcopy(config)
    baseline_config["motion"]["model"] = "differential_drive"
    frames = time_parameterize_path(path.points, baseline_config)
    return frames



def run_case(index, config, args, output_root, sim_template, resample_index=0):
    """运行单个采样路线案例，失败时由外层记录并保留部分诊断。"""
    case_id = f"case_{index:04d}"
    attempt_root = (output_root if resample_index == 0 else
                    output_root / f"resample_{resample_index:02d}")
    case_dir = attempt_root / case_id
    case_dir.mkdir(parents=True, exist_ok=False)
    args = copy.copy(args)
    route_config = copy.deepcopy(config)
    route_seed = int(args.seed + index * (args.maximum_route_resamples + 1))
    camera_path = resolve_path(route_config["navigation"].get("camera_trajectory_file", ""))
    if not camera_path.is_file():
        normalized = Path(str(camera_path).replace("Wanda Plaza", "Wanda_Plaza"))
        if normalized.is_file():
            route_config["navigation"]["camera_trajectory_file"] = str(normalized)
    route_config["navigation"]["min_route_length_m"] = max(
        float(route_config["navigation"]["min_route_length_m"]),
        float(args.minimum_route_length_m))
    route_config["navigation"]["max_route_length_m"] = max(
        float(route_config["navigation"]["max_route_length_m"]),
        float(args.minimum_route_length_m) + 20.0)
    route_config["motion"]["generation_profile"] = "legacy"
    route_config["motion"]["model"] = "differential_drive"
    if args.robot_speed_mps is not None:
        route_config["motion"]["linear_speed_mps"] = float(args.robot_speed_mps)
    args.route_speed_mps = float(route_config["motion"]["linear_speed_mps"])
    args.route_yaw_rate_radps = float(route_config["motion"]["angular_speed_radps"])
    finder = hs.PathFinder()
    navmesh = resolve_path(route_config["scene"]["directory"]) / "wanda.navmesh"
    if not finder.load_nav_mesh(str(navmesh)):
        raise RuntimeError(f"無法读取 NavMesh: {navmesh}")
    for route_attempt in range(args.maximum_route_resamples + 1):
        route_config["navigation"]["seed"] = route_seed
        finder.seed(route_seed)
        path, island = choose_route(finder, route_config, navmesh_path=navmesh)
        candidate_xyz = np.asarray(path.points, dtype=np.float64)
        if np.linalg.norm((candidate_xyz[-1] - candidate_xyz[0])[[0, 2]]) < 10.0:
            route_seed += 1
            continue
        candidate_route = candidate_xyz[:, [0, 2]]
        candidate_length = float(np.linalg.norm(
            np.diff(candidate_route, axis=0), axis=1).sum())
        available_length = (candidate_length
                            - 2.0 * args.crossing_endpoint_margin_m)
        capacity = (1 + int(available_length // args.crossing_minimum_separation_m)
                    if args.crossing_minimum_separation_m > 0 else
                    args.maximum_pedestrians)
        feasible_maximum = min(args.maximum_pedestrians, capacity)
        if feasible_maximum < args.minimum_pedestrians:
            route_seed += 1
            continue
        crossing_count = int(np.random.default_rng(route_seed).integers(
            args.minimum_pedestrians, feasible_maximum + 1))
        try:
            candidate_crossings = sample_crossing_stations(
                candidate_route, crossing_count, route_seed,
                endpoint_margin_m=args.crossing_endpoint_margin_m,
                minimum_separation_m=args.crossing_minimum_separation_m)
        except RuntimeError:
            route_seed += 1
            continue
        candidate_frames = _make_baseline(path, route_config)
        candidate_states = np.asarray([
            [frame[0][0], frame[0][2], frame[1], 0.0, 0.0]
            for frame in candidate_frames], dtype=np.float64)
        candidate_times = np.asarray([frame[2] for frame in candidate_frames],
                                     dtype=np.float64)
        if _candidate_corridor_navigable(
                finder, candidate_states, candidate_times, candidate_route,
                candidate_crossings, float(np.median(candidate_xyz[:, 1])),
                args, route_seed):
            baseline_frames = candidate_frames
            break
        route_seed += 1
    else:
        return _retry_case(
            index, config, args, output_root, sim_template, route_seed,
            resample_index, RuntimeError(
                f"连续 {args.maximum_route_resamples + 1} 条路线均无完整 NavMesh 绕行通道"))
    start, goal = np.asarray(path.points[0]), np.asarray(path.points[-1])
    if np.linalg.norm((goal - start)[[0, 2]]) < 10.0:
        raise RuntimeError("抽样路线的起终点直线距离小于 10 米")
    baseline_states = np.asarray([[frame[0][0], frame[0][2], frame[1], 0.0, 0.0]
                                  for frame in baseline_frames], dtype=np.float64)
    baseline_times = np.asarray([frame[2] for frame in baseline_frames], dtype=np.float64)
    route_xyz = np.asarray(path.points, dtype=np.float64)
    route_xz = route_xyz[:, [0, 2]]
    crossing_count = len(candidate_crossings)
    crossings = candidate_crossings
    episode_end = float(baseline_times[-1])
    baseline_route_station = np.maximum.accumulate(
        project_route_stations(baseline_states[:, :2], route_xz))
    route_station = np.r_[0.0, np.cumsum(np.linalg.norm(
        np.diff(route_xyz[:, [0, 2]], axis=0), axis=1))]
    crossings = np.clip(crossings, 0.0, route_station[-1])
    robot_arrival = np.interp(crossings, baseline_route_station, baseline_times)
    driver_template = _read_avatar_driver(args.driver)
    driver_duration = ((len(driver_template["transl"]) - 1)
                       / float(driver_template["fps"]))
    source_navmesh_path = np.asarray(driver_template.get("navmesh_path"), dtype=np.float64)
    if source_navmesh_path.ndim != 2 or source_navmesh_path.shape[1] != 3:
        raise ValueError("driver.navmesh_path 必须是 N×3 XYZ 路径")
    pedestrian_root_lift = float(driver_template["transl"][0, 1] - source_navmesh_path[0, 1])
    if not np.isfinite(pedestrian_root_lift):
        raise ValueError("driver 根节点相对地面高度不是有限值")
    offsets = np.maximum(args.pedestrian_start_delay_s,
                         robot_arrival - driver_duration * 0.5)
    offsets = np.minimum(offsets, np.maximum(0.0, episode_end - driver_duration))
    pedestrian_dir = case_dir / "pedestrians"
    pedestrian_dir.mkdir(exist_ok=True)
    try:
        specs, tracks, pedestrian_reports = _driver_specs(
            pedestrian_dir, route_xyz, crossings, offsets, args, finder,
            pedestrian_root_lift)
    except RuntimeError as error:
        return _retry_case(index, config, args, output_root, sim_template,
                           route_seed, resample_index, error)
    collision_shift, baseline_collision_time = _find_collision_timing(
        baseline_states, baseline_times, tracks, args.robot_radius_m)
    if abs(collision_shift) > 1e-9:
        for spec, track, pedestrian in zip(specs, tracks, pedestrian_reports):
            data = _read_avatar_driver(spec["driver"])
            shifted_begin = float(track["time_begin_s"]) + collision_shift
            data["time_begin"] = shifted_begin
            spec["driver"].write_bytes(pickle.dumps(
                data, protocol=pickle.HIGHEST_PROTOCOL))
            track["time_begin_s"] = shifted_begin
            pedestrian["time_begin_s"] = shifted_begin
            pedestrian["timing_adjustment_s"] = collision_shift
            spec["driver"].with_suffix(".json").write_text(json.dumps({
                "frames": len(data["transl"]), "fps": float(data["fps"]),
                "time_begin_s": shifted_begin,
                "timing_adjustment_s": collision_shift,
                "crossing_station_m": pedestrian["crossing_station_m"],
                "half_width_m": pedestrian["half_width_m"],
                "start_xz": data["transl"][0, [0, 2]].tolist(),
                "end_xz": data["transl"][-1, [0, 2]].tolist(),
                "model": "SMPL-X GaussianAvatar",
                "physics_dynamics_enabled": False,
            }, indent=2), encoding="utf-8")
    try:
        detour = plan_avoidance(
            baseline_states, baseline_times, tracks, route_xz, finder,
            args.robot_radius_m, seed=route_seed,
            completion_range=(args.minimum_completion_distance_m,
                              args.maximum_completion_distance_m),
            lateral_offsets=tuple(np.linspace(args.minimum_lateral_offset_m,
                                              args.maximum_lateral_offset_m, 4)),
            episode_end_s=episode_end, control_dt=args.control_dt,
            max_speed_mps=float(route_config["motion"]["linear_speed_mps"]),
            max_yaw_rate_radps=float(route_config["motion"]["angular_speed_radps"]),
            maximum_route_deviation_m=args.maximum_route_deviation_m,
            ground_y=float(np.median(route_xyz[:, 1])))
    except RuntimeError as error:
        return _retry_case(index, config, args, output_root, sim_template,
                           route_seed, resample_index, error)
    baseline_y = np.asarray([frame[0][1] for frame in baseline_frames], dtype=np.float64)
    detour_frames = [(np.array([state[0], np.interp(timestamp, baseline_times, baseline_y),
                                state[1]], dtype=np.float64),
                      float(state[2]), float(timestamp))
                     for state, timestamp in zip(detour["states"], detour["timestamps"])]
    if len(detour_frames) < 2:
        raise RuntimeError("避障轨迹有效帧数不足")
    detour_frames = _resample_frames(detour_frames, float(route_config["motion"]["fps"]))
    render_clearance = _validate_render_frames(detour_frames, tracks, args.robot_radius_m)
    np.savez_compressed(case_dir / "trajectories.npz",
        baseline_states=baseline_states, baseline_times=baseline_times,
        avoidance_states=detour["states"], avoidance_times=detour["timestamps"])
    (case_dir / "pedestrians.json").write_text(
        json.dumps(pedestrian_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = case_dir / "report.json"
    report = {
        "case_id": case_id, "seed": int(route_seed),
        "start_xyz": start.tolist(), "goal_xyz": goal.tolist(),
        "straight_distance_m": float(np.linalg.norm((goal - start)[[0, 2]])),
        "navmesh_geodesic_distance_m": float(path.geodesic_distance),
        "island": int(island), "robot_model": "differential_drive_kinematic",
        "physics_dynamics_enabled": False, "future_pedestrian_ground_truth_used": True,
        "pedestrians": pedestrian_reports, "avoidance": {
            key: value for key, value in detour.items()
            if key not in ("states", "timestamps")},
        "baseline_collision_time_s": baseline_collision_time,
        "render_minimum_clearance_m": render_clearance,
        "baseline_timing_adjustment_s": collision_shift,
        "success": False,
        "status": "rendering",
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding="utf-8")

    if episode_end < 1.0:
        raise RuntimeError("路线运动时间过短，无法同步行人 Avatar 与 MCAP")
    scene_instance = write_dataset(specs[0]["driver"], specs, case_dir / "render",
                                   scene_dir=resolve_path(config["scene"]["directory"]),
                                   avatar_root=AVATARS)
    instance_data = json.loads(scene_instance.read_text(encoding="utf-8"))
    for avatar, pedestrian in zip(instance_data["gaussian_avatars"], pedestrian_reports):
        avatar["time_begin"] = float(pedestrian["time_begin_s"])
    scene_instance.write_text(json.dumps(instance_data, indent=2), encoding="utf-8")
    state0 = detour_frames[0]
    sim = _simulator(scene_instance,
                     [state0[0][0], state0[0][1], state0[0][2], state0[1]],
                     route_config, len(specs))
    try:
        metadata = {"case_id": case_id, "robot_model": "differential_drive_kinematic",
                    "physics_dynamics_enabled": False,
                    "future_pedestrian_ground_truth_used": True,
                    "pedestrian_count": len(specs),
                    "route_length_m": float(path.geodesic_distance),
                    **mcap_camera_options(route_config["camera"],
                                          route_config["motion"]["fps"])}
        _write_mcap(case_dir / f"{case_id}.mcap", case_id, detour_frames, sim,
                    route_config, metadata, ["dynamic_pedestrian_avoidance"])
    finally:
        sim.close()
    report["success"] = True
    report["status"] = "complete"
    report["mcap"] = str((case_dir / f"{case_id}.mcap").resolve())
    report["video"] = str((case_dir / f"{case_id}.mp4").resolve())
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    return case_dir
