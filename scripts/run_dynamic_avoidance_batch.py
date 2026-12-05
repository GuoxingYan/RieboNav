"""复用正式路线采样并批量执行真值行人避障、Gaussian传感器渲染及MCAP归档。"""

import argparse
import copy
import itertools
import json
import math
import os
import pickle
import sys
import traceback
from pathlib import Path

os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import habitat_sim as hs
import imageio.v2 as imageio
import magnum as mn
import numpy as np
from habitat_sim.utils.settings import default_sim_settings, make_cfg

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "outputs/dynamic-avoidance-batch"
sys.path.insert(0, str(ROOT))

from scripts.people.render_gamma_avatars import write_dataset  # noqa: E402
from src.dynamic_pedestrians import load_driver  # noqa: E402
from src.mcap_output import NavigationMcapWriter, mcap_camera_options, sanitize_depth  # noqa: E402
from src.motion_primitives import time_parameterize_path  # noqa: E402
from src.planning import (choose_route, load_config, quaternion_xyzw, resolve_path,
                          yaw_quaternion)  # noqa: E402
from src.dynamic_avoidance_batch_core import (apply_lateral_detours, project_route_stations,
                        remap_driver_to_crossing,
                        sample_crossing_stations)
from src.dynamic_avoidance_batch_planning import _make_lateral_detour, plan_avoidance
from src.dynamic_avoidance import _capsule_clearance_series

AVATARS = Path(os.environ.get("CLOUDROBO_AVATAR_ROOT", ROOT / "data/avatars"))


def _resample_frames(frames, fps):
    """按输出帧率重采样位置与连续朝向，使视频和 MCAP 共用时间轴。"""
    times = np.asarray([frame[2] for frame in frames], dtype=np.float64)
    if fps <= 0 or len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("帧率须为正，轨迹时间戳须严格递增且至少含两帧")
    query = times[0] + np.arange(int(np.ceil((times[-1] - times[0]) * fps - 1e-8)) + 1) / fps
    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    yaws = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    return [(np.array([np.interp(t, times, positions[:, axis]) for axis in range(3)]),
             float(np.interp(t, times, yaws)), float(t)) for t in query]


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


def _simulator(scene_instance, first_state, config, expected_avatars):
    """创建纯传感器 GaussianAvatar 仿真，不启用刚体或动力学。"""
    settings = dict(default_sim_settings)
    settings.update({
        "scene_dataset_config_file": str(scene_instance.parent.parent
                                         / "wanda.scene_dataset_config.json"),
        "scene": str(scene_instance), "enable_physics": False,
        "gaussian_auto_play": False, "gaussian_time": 0.0,
        "gaussian_time_loop": False, "width": config["camera"]["width"],
        "height": config["camera"]["height"], "hfov": config["camera"]["hfov_deg"],
        "depth_sensor": True, "semantic_sensor": False,
        "sensor_height": config["motion"]["camera_height_m"],
    })
    sim_config = make_cfg(settings)
    agent_config = sim_config.agents[0]
    sensors = []
    for uuid, sensor_type in (("color_sensor", hs.SensorType.COLOR),
                              ("depth_sensor", hs.SensorType.DEPTH)):
        sensor = hs.CameraSensorSpec()
        sensor.uuid = uuid
        sensor.sensor_type = sensor_type
        sensor.resolution = [config["camera"]["height"], config["camera"]["width"]]
        sensor.hfov = config["camera"]["hfov_deg"]
        sensor.position = mn.Vector3(0.0, config["motion"]["camera_height_m"], 0.0)
        sensor.near = config["camera"]["near_m"]
        sensor.far = config["camera"]["far_m"]
        sensors.append(sensor)
    agent_config.sensor_specifications = sensors
    sim = hs.Simulator(sim_config)
    agent = sim.get_agent(0)
    state = agent.get_state()
    state.position = mn.Vector3(float(first_state[0]), float(first_state[1]),
                                float(first_state[2]))
    state.rotation = yaw_quaternion(float(first_state[3]))
    agent.set_state(state, reset_sensors=True)
    ids = list(sim.get_gaussian_avatar_ids())
    if len(ids) != expected_avatars:
        sim.close()
        raise RuntimeError(f"期望 {expected_avatars} 个 Avatar，实际加载 {ids}")
    # 某些 Habitat-Sim 场景别名无法反查 scene-instance 文件，显式按本地已知路径加载配置。
    from habitat_sim.gaussian_avatar import GaussianAvatarManager, load_gaussian_avatars
    avatars = load_gaussian_avatars(sim, scene_instance_path=str(scene_instance))
    if len(avatars) != expected_avatars:
        sim.close()
        raise RuntimeError(f"Avatar 配置数与实例数不一致：{len(avatars)} != {expected_avatars}")
    sim._gaussian_avatar_manager = GaussianAvatarManager(avatars)
    sim._gaussian_avatar_automanaged = True
    sim._gaussian_avatar_update_failed = False
    return sim


def _write_mcap(path, case_id, frames, sim, config, metadata, tags):
    """将行人场景同步渲染为 RGB-D、位姿和语义标签 MCAP。"""
    camera = config["camera"]
    camera_info = {
        "width": camera["width"], "height": camera["height"],
        "fx": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
        "fy": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
        "cx": (camera["width"] - 1) / 2, "cy": (camera["height"] - 1) / 2,
    }
    writer = NavigationMcapWriter(path, case_id, camera_info,
                                  metadata={**copy.deepcopy(config["camera"]),
                                            **mcap_camera_options(camera,
                                                config["motion"]["fps"]),
                                            **metadata}, tags=tags)
    avatars = (sim._gaussian_avatar_manager.avatars
               if sim._gaussian_avatar_manager is not None else [])
    if len(avatars) != len(sim.get_gaussian_avatar_ids()):
        raise RuntimeError("SMPL-X GaussianAvatar 没有全部加载，拒绝写出空行人 MCAP")
    avatar_ids = list(sim.get_gaussian_avatar_ids())
    episode_end = float(frames[-1][2])
    writer_open = True
    try:
        with imageio.get_writer(str(path.with_suffix(".mp4")),
                                fps=config["motion"]["fps"], codec="libx264",
                                quality=None, macro_block_size=2,
                                output_params=["-crf", "20", "-preset", "fast"]) as video:
            for index, (position, yaw, timestamp) in enumerate(frames):
                state = hs.AgentState()
                state.position = mn.Vector3(*np.asarray(position, dtype=float).tolist())
                state.rotation = yaw_quaternion(yaw)
                sim.initialize_agent(0, state)
                sim.gaussian_time = float(timestamp)
                sim._update_gaussian_avatars()
                observations = sim.get_sensor_observations()
                rgb = np.asarray(observations["color_sensor"])[..., :3]
                depth = np.asarray(observations["depth_sensor"], dtype=np.float32)
                if depth.ndim == 3:
                    depth = depth[..., 0]
                if writer.depth_encoding == "32FC1":
                    depth = sanitize_depth(depth, camera["far_m"])
                camera_position = np.asarray(position) + [0.0, config["motion"]["camera_height_m"], 0.0]
                xyzw = quaternion_xyzw(state.rotation)
                writer.add_frame(writer.timestamp_ns(timestamp), rgb, depth,
                                 camera_position, xyzw, index)
                video.append_data(rgb)
                if index % 100 == 0:
                    print(f"{case_id}: 渲染 {index}/{len(frames)} t={timestamp:.2f}s",
                          flush=True)
        writer.finish()
        writer_open = False
    finally:
        if writer_open:
            writer.abort()


def _read_avatar_driver(path):
    """读取并验证用于复制生成多名行人的 SMPL-X 真值模板。"""
    data = load_driver(path)
    if "transl" not in data or "fps" not in data:
        raise ValueError(f"SMPL-X driver 缺少根轨迹或帧率：{path}")
    if not np.isclose(float(data["fps"]), 40.0):
        raise ValueError("当前 Habitat-GS GaussianAvatar 固定按 40 FPS 播放，driver 须为 40 FPS")
    return data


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


def _make_baseline(path, config):
    """按既有路线速度规划器将采样 NavMesh 折线生成差速基线运镜。"""
    baseline_config = copy.deepcopy(config)
    baseline_config["motion"]["model"] = "differential_drive"
    frames = time_parameterize_path(path.points, baseline_config)
    return frames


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


def _driver_specs(output_dir, route_xyz, crossings, offsets, args, pathfinder,
                  root_lift_m):
    """为每个交会点复制并变换 SMPL-X 真值，返回渲染配置及碰撞轨迹。"""
    driver_template = _read_avatar_driver(args.driver)
    specs, tracks, reports = [], [], []
    avatar_names = ["avatar1", "avatar2", "avatar3", "avatar4", "avatar6",
                    "avatar8"]
    if len(crossings) > len(avatar_names):
        raise ValueError(f"可用的不同 SMPL-X Avatar 资产只有 {len(avatar_names)} 个")
    for index, (station, begin) in enumerate(zip(crossings, offsets)):
        half_widths = [float(value) for value in np.linspace(
            args.pedestrian_half_width_m, args.minimum_pedestrian_half_width_m, 6)]
        transformed = None
        selected_width = None
        selected_station = float(station)
        route_station = np.r_[0.0, np.cumsum(np.linalg.norm(
            np.diff(route_xyz[:, [0, 2]], axis=0), axis=1))]
        maximum_station = float(route_station[-1])
        nearby_stations = np.arange(max(2.0, station - 5.0),
                                    min(maximum_station - 2.0, station + 5.0) + 0.01,
                                    0.5)
        nearby_stations = sorted(nearby_stations, key=lambda value: abs(value - station))
        for candidate_station in nearby_stations:
            route_y = float(np.interp(candidate_station, route_station, route_xyz[:, 1]))
            for half_width in half_widths:
                for side_sign in (1.0, -1.0):
                    candidate = remap_driver_to_crossing(
                        driver_template, route_xyz, candidate_station, half_width,
                        begin, side_sign)
                    height_delta = route_y + root_lift_m - float(candidate["transl"][0, 1])
                    candidate["transl"][:, 1] += height_delta
                    candidate["joint_mats"][:, :, 1, 3] += height_delta
                    candidate["proxy_capsules"][..., 1] += height_delta
                    candidate["proxy_capsules"][..., 4] += height_delta
                    sample_indices = np.unique(np.linspace(
                        0, len(candidate["transl"]) - 1,
                        min(65, len(candidate["transl"])), dtype=int))
                    islands = [int(pathfinder.get_island(
                        candidate["navmesh_path"][sample].astype(np.float32)))
                        for sample in sample_indices]
                    if (all(pathfinder.is_navigable(
                            candidate["navmesh_path"][sample].astype(np.float32), 0.08)
                            and np.linalg.norm(np.asarray(pathfinder.snap_point(
                                candidate["navmesh_path"][sample].astype(np.float32)))
                                [[0, 2]] - candidate["navmesh_path"][sample][[0, 2]]) <= 0.1
                            for sample in sample_indices)
                            and len(set(islands)) == 1 and islands[0] >= 0):
                        transformed = candidate
                        selected_width = half_width
                        selected_station = float(candidate_station)
                        break
                if transformed is not None:
                    break
            if transformed is not None:
                break
        if transformed is None:
            raise RuntimeError(f"第 {index} 位行人的候选横穿轨迹不在同一 NavMesh 连通区")
        filename = f"pedestrian_{index:02d}.driver.pkl"
        path = output_dir / filename
        path.write_bytes(pickle.dumps(transformed, protocol=pickle.HIGHEST_PROTOCOL))
        path.with_suffix(".json").write_text(json.dumps({
            "frames": len(transformed["transl"]), "fps": float(transformed["fps"]),
            "time_begin_s": float(begin), "crossing_station_m": selected_station,
            "half_width_m": float(selected_width),
            "start_xz": transformed["transl"][0, [0, 2]].tolist(),
            "end_xz": transformed["transl"][-1, [0, 2]].tolist(),
            "model": "SMPL-X GaussianAvatar", "physics_dynamics_enabled": False,
        }, indent=2), encoding="utf-8")
        specs.append({"name": avatar_names[index], "driver": path})
        tracks.append({"time_begin_s": float(begin), "fps": float(transformed["fps"]),
                       "capsules": np.asarray(transformed["proxy_capsules"], dtype=np.float32),
                       "root_xz": np.asarray(transformed["transl"], dtype=np.float64)[:, [0, 2]]})
        reports.append({"driver": str(path), "time_begin_s": float(begin),
                        "crossing_station_m": selected_station,
                        "half_width_m": float(selected_width),
                        "start_xz": transformed["transl"][0, [0, 2]].tolist(),
                        "end_xz": transformed["transl"][-1, [0, 2]].tolist()})
    return specs, tracks, reports


def run_case(index, config, args, output_root, sim_template, resample_index=0):
    """运行单个采样路线案例，失败时由外层记录并保留部分诊断。"""
    case_id = f"case_{index:04d}"
    attempt_root = (output_root if resample_index == 0 else
                    output_root / f"resample_{resample_index:02d}")
    case_dir = attempt_root / case_id
    case_dir.mkdir(parents=True, exist_ok=False)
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


def main():
    """批量抽样路线、构造挡路行人、执行避障并写出 MCAP 结果索引。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--output", type=Path, default=EXPERIMENT / "results")
    parser.add_argument("--driver", type=Path,
                        default=ROOT / "data/point-to-point/pedestrian.driver.pkl")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--minimum-pedestrians", type=int, default=1)
    parser.add_argument("--maximum-pedestrians", type=int, default=3)
    parser.add_argument("--crossing-endpoint-margin-m", type=float, default=5.0)
    parser.add_argument("--crossing-minimum-separation-m", type=float, default=7.0)
    parser.add_argument("--pedestrian-half-width-m", type=float, default=2.2)
    parser.add_argument("--minimum-pedestrian-half-width-m", type=float, default=0.8)
    parser.add_argument("--pedestrian-start-delay-s", type=float, default=0.0)
    parser.add_argument("--robot-radius-m", type=float, default=0.27)
    parser.add_argument("--minimum-completion-distance-m", type=float, default=1.0)
    parser.add_argument("--maximum-completion-distance-m", type=float, default=1.5)
    parser.add_argument("--minimum-lateral-offset-m", type=float, default=0.8)
    parser.add_argument("--maximum-lateral-offset-m", type=float, default=1.4)
    parser.add_argument("--maximum-route-deviation-m", type=float, default=2.0)
    parser.add_argument("--control-dt", type=float, default=0.1)
    parser.add_argument("--minimum-route-length-m", type=float, default=12.0)
    parser.add_argument("--maximum-route-resamples", type=int, default=20)
    parser.add_argument("--maximum-case-resamples", type=int, default=5)
    parser.add_argument("--robot-speed-mps", type=float, default=None)
    args = parser.parse_args()
    if args.count < 1 or not 1 <= args.minimum_pedestrians <= args.maximum_pedestrians <= 6:
        parser.error("count 必须为正数，且行人数范围须在 1 到 6")
    if args.robot_speed_mps is not None and args.robot_speed_mps <= 0:
        parser.error("robot-speed-mps 必须大于 0")
    if args.maximum_route_resamples < 0:
        parser.error("maximum-route-resamples 不可为负数")
    if args.maximum_case_resamples < 0:
        parser.error("maximum-case-resamples 不可为负数")
    config = load_config(args.config)
    config["motion"]["model"] = "differential_drive"
    config["scene"]["bake_navmesh"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "batch_manifest.json").exists():
        raise FileExistsError(f"批次索引已存在，拒绝覆盖：{args.output / 'batch_manifest.json'}")
    results, failures = [], []
    for index in range(args.count):
        case_dir = args.output / f"case_{index:04d}"
        if case_dir.exists():
            raise FileExistsError(f"输出已存在，拒绝覆盖既有结果: {case_dir}")
        try:
            completed = run_case(index, config, args, args.output, None)
            results.append({"case_id": completed.name, "success": True,
                            "mcap": str((completed / f"{completed.name}.mcap").resolve()),
                            "report": str((completed / "report.json").resolve())})
        except Exception as error:
            case_dir.mkdir(parents=True, exist_ok=True)
            failure = {"case_id": case_dir.name, "success": False,
                       "error": repr(error), "traceback": traceback.format_exc()}
            (case_dir / "failure.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
            failures.append(failure)
            print(f"{case_dir.name}: FAILED {error}", flush=True)
    (args.output / "batch_manifest.json").write_text(json.dumps({
        "seed": args.seed, "requested_count": args.count,
        "completed_count": len(results), "failed_count": len(failures),
        "cases": results, "failures": failures,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"{len(failures)} 个批次案例失败，详见 {args.output / 'batch_manifest.json'}")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
