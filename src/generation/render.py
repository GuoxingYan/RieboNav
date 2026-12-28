"""单路线渲染、楼梯外观选择、同步帧采集与写出的独立阶段。"""

from dataclasses import dataclass
import json
import math
import time
from pathlib import Path
from typing import Any

import habitat_sim as hs
import magnum as mn
import numpy as np
from PIL import Image
from habitat_sim.utils.common import quat_from_angle_axis

from src.navigation.planner import yaw_quaternion, quaternion_xyzw
from src.simulation.sensors import (build_navigation_sensors, resolve_navigation_rgb,
                                    stair_camera_pitches)
from src.simulation.session import SimulatorSession
from src.stairs.appearance import prepare_stair_visual
from src.simulation.obstacles import (add_render_navigation_obstacles,
                                      add_render_obstacle, add_render_stair,
                                      composite_obstacle_rgb)
from src.recording.mcap import mcap_camera_options, sanitize_depth
from src.recording.trajectory_recorder import TrajectoryRecorder


@dataclass
class RenderContext:
    """汇集一次渲染阶段使用的显式输入与待更新的诊断报告。"""

    args: Any
    config: dict
    scene_dir: Path
    navmesh_path: Path
    output_dir: Path
    frames: list
    obstacle: Any
    scenario_obstacles_data: list
    trajectory_height: float
    trajectory_tags: list
    path: Any
    motion_diagnostics: Any
    report: dict
    render_sim: Any = None
    stair_placement: Any = None


def _remove_render_obstacles(sim, render_obstacle, scenario_render_obstacles):
    """尽力删除本次渲染创建的障碍物及临时网格，允许重复清理。"""
    if sim is None:
        return
    manager = sim.get_rigid_object_manager()
    if render_obstacle is not None:
        obstacle_object, obstacle_mesh = render_obstacle
        try:
            manager.remove_object_by_id(obstacle_object.object_id)
        except Exception:
            pass
        try:
            Path(obstacle_mesh).unlink(missing_ok=True)
        except OSError:
            pass
    for scenario_object in scenario_render_obstacles or []:
        try:
            manager.remove_object_by_id(scenario_object.object_id)
        except Exception:
            pass

def _validate_rgb_quality(image_stds):
    """检查渲染 RGB 帧的中位标准差，避免输出静止或空白视频。"""
    values = np.asarray(image_stds, dtype=np.float64)
    median = float(np.median(values)) if values.size else float("nan")
    if not np.isfinite(median) or median <= 10:
        raise RuntimeError(f"RGB 帧变化不足：标准差中位数为 {median:.3f}，要求大于 10")


def _render_timing_summary(render_times, recording_loop_seconds):
    """拆分传感器采集时间与录制循环内的编码和写盘开销。"""
    sensor_seconds = float(np.sum(render_times))
    loop_seconds = float(recording_loop_seconds)
    return {
        "sensor_render_seconds": sensor_seconds,
        "recording_loop_seconds": loop_seconds,
        "recording_overhead_seconds": max(0.0, loop_seconds - sensor_seconds),
    }


def _set_camera_pose(sim, position, yaw, camera_position, pitch, sensor_ids=()):
    """车体只绕竖轴转动，变俯角时设置相机世界位姿，保证 RGB、深度和标注一致。"""
    state = hs.AgentState()
    state.rotation = yaw_quaternion(yaw)
    rotation = state.rotation * quat_from_angle_axis(pitch, np.array([1., 0., 0.]))
    if sensor_ids:
        state.position = np.asarray(position, dtype=np.float64)
        state.sensor_states = {
            key: hs.agent.SixDOFPose(camera_position, rotation) for key in sensor_ids}
        sim.get_agent(0).set_state(state, infer_sensor_states=False)
    else:
        state.position = mn.Vector3(*position.tolist())
        sim.initialize_agent(0, state)
    return rotation


def render_and_record(context: RenderContext):
    """选择本路线的渲染资产，按统一的输出内参写入视频、关键帧、MCAP 和报告。"""
    args = context.args
    config = context.config
    scene_dir = context.scene_dir
    navmesh_path = context.navmesh_path
    output_dir = context.output_dir
    frames = context.frames
    obstacle = context.obstacle
    scenario_obstacles_data = context.scenario_obstacles_data
    trajectory_height = context.trajectory_height
    trajectory_tags = context.trajectory_tags
    path = context.path
    motion_diagnostics = context.motion_diagnostics
    report = context.report

    if not args.bake_only:
        camera = config["camera"]
        simulator_cfg = hs.SimulatorConfiguration()
        simulator_cfg.scene_id = str(
            context.stair_placement.stage_config_path if context.stair_placement
            else scene_dir / ".stair_navmesh_cache" / "wanda.stage_config.json")
        simulator_cfg.enable_physics = False; simulator_cfg.load_semantic_mesh = False; simulator_cfg.gpu_device_id = 0
        stair_scenario = context.stair_placement is not None
        scenario_config = config.get("navigation_scenarios", {})
        visual_path = (prepare_stair_visual(context.stair_placement, scenario_config)
                       if stair_scenario else None)
        rgb_scale = (int(scenario_config.get("stair_rgb_supersampling", 2))
                     if visual_path is not None else 1)
        camera_height = (float(scenario_config.get("stair_camera_height_m",
                                                   config["motion"]["camera_height_m"]))
                         if stair_scenario
                         else float(config["motion"]["camera_height_m"]))
        camera_pitch = (math.radians(float(scenario_config.get(
            "stair_camera_pitch_deg", 0.0))) if stair_scenario else 0.0)
        sensors = build_navigation_sensors(
            config, hs, mn, include_depth=config["output"].get("mcap", False),
            anchor_height=trajectory_height, rgb_scale=rgb_scale,
            pitch_rad=camera_pitch,
            camera_height_m=camera_height if stair_scenario else None)
        pitches = None
        if stair_scenario and scenario_config.get("stair_descent_pitch_deg") is not None:
            pitches = stair_camera_pitches(
                len(frames), motion_diagnostics["motion_events"], config["motion"]["fps"],
                camera_pitch, math.radians(scenario_config["stair_descent_pitch_deg"]))
        sensor_ids = tuple(sensor.uuid for sensor in sensors) if pitches is not None else ()
        agent = hs.agent.AgentConfiguration()
        agent.sensor_specifications = sensors
        render_times, image_stds, frame_records = [], [], []
        video_path = output_dir / "navigation_rgb.mp4"
        session = SimulatorSession(
            external=context.render_sim,
            factory=lambda: hs.Simulator(hs.Configuration(simulator_cfg, [agent])))
        sim = session.simulator
        render_obstacle = None
        scenario_render_obstacles = []
        try:
            if not sim.pathfinder.load_nav_mesh(str(navmesh_path)):
                raise RuntimeError(f"渲染用 NavMesh 加载失败：{navmesh_path}")
            if not hs.cuda_enabled:
                raise RuntimeError("RGB/Depth 渲染需要启用 CUDA")
            render_obstacle = add_render_obstacle(sim, obstacle)
            scenario_render_obstacles = add_render_navigation_obstacles(
                sim, [item for item in scenario_obstacles_data
                      if item.get("active", True) and item.get("kind") != "stair"],
                config)
            if context.stair_placement is not None:
                scenario_render_obstacles.append(add_render_stair(
                    sim, context.stair_placement, visual_path=visual_path))
            keyframe_indices = {0, len(frames) // 2, len(frames) - 1}
            if context.stair_placement is not None and frames:
                keyframe_indices.update(int(round((len(frames) - 1) * fraction))
                                        for fraction in (0.25, 0.45, 0.55, 0.75))
            if obstacle and obstacle.get("triggered"):
                distances_to_obstacle = [float(np.linalg.norm(position[[0, 2]]
                    - np.asarray(obstacle["center"])[[0, 2]])) for position, _, _ in frames]
                closest_frame = int(np.argmin(distances_to_obstacle))
                keyframe_indices.add(closest_frame)
                obstacle["closest_approach_frame_index"] = closest_frame
            camera_info = {
                "width": int(camera["width"]), "height": int(camera["height"]),
                "fx": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
                "fy": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
                "cx": (camera["width"] - 1) / 2, "cy": (camera["height"] - 1) / 2,
            }
            recording_started = time.perf_counter()
            with TrajectoryRecorder(
                    output_dir, output_dir.name, config["output"], camera_info,
                    config["motion"]["fps"], metadata={
                        "route_length_m": float(path.geodesic_distance),
                        "camera_height_m": camera_height,
                        "linear_speed_mps": float(config["motion"]["linear_speed_mps"]),
                        "angular_speed_radps": float(config["motion"]["angular_speed_radps"]),
                        **mcap_camera_options(camera, config["motion"]["fps"]),
                    }, tags=trajectory_tags) as recorder:
                for index, (position, yaw, timestamp) in enumerate(frames):
                    camera_position = position + np.array([0, camera_height - trajectory_height, 0])
                    pitch = camera_pitch if pitches is None else float(pitches[index])
                    rotation = _set_camera_pose(sim, position, yaw, camera_position, pitch, sensor_ids)
                    render_start = time.perf_counter()
                    observations = sim.get_sensor_observations()
                    rgb = observations["rgb"][:, :, :3]
                    if visual_path is not None:
                        # 外部模拟器可能只有原始分辨率的传感器。按实际采样记录，不做上采样。
                        if (index == 0 and context.render_sim is not None
                                and rgb.shape[:2] == (camera["height"], camera["width"])):
                            rgb_scale = 1
                        rgb = resolve_navigation_rgb(rgb, camera, rgb_scale)
                    rgb = composite_obstacle_rgb(rgb, obstacle, camera_position, yaw, camera)
                    render_times.append(time.perf_counter() - render_start)
                    image_stds.append(float(rgb.std()))
                    if config["output"].get("rgb_keyframes", False) and index in keyframe_indices:
                        Image.fromarray(rgb).save(output_dir / f"rgb_{index:04d}.png")
                    frame_records.append({"frame_index": index, "timestamp_s": float(timestamp),
                                          "position": [float(x) for x in camera_position],
                                          "xyzw": quaternion_xyzw(rotation)})
                    depth = None
                    if config["output"].get("mcap", False):
                        depth = np.asarray(observations["depth"], dtype=np.float32)
                        if depth.ndim == 3:
                            depth = depth[..., 0]
                        # 以相机远裁剪距离填补空洞，并钳制远裁剪面外值。
                        if recorder.depth_encoding == "32FC1":
                            depth = sanitize_depth(depth, camera["far_m"])
                        if (config["output"].get("depth_keyframes", False)
                                and index == 0):
                            Image.fromarray(depth).save(output_dir / "depth_0000.tiff")
                    recorder.write_frame(
                        timestamp, rgb, depth, camera_position,
                        frame_records[-1]["xyzw"], index)
                    if index % 100 == 0:
                        print(f"Rendered {index}/{len(frames)} frames", flush=True)
            recording_loop_seconds = time.perf_counter() - recording_started
        finally:
            _remove_render_obstacles(sim, render_obstacle, scenario_render_obstacles)
            session.close()
        _validate_rgb_quality(image_stds)
        if stair_scenario:
            report["stair_render"] = {
                "mode": "lit" if visual_path is not None else "original",
                "visual_cache_key": visual_path.stem if visual_path is not None else None,
                "rgb_supersampling": rgb_scale,
            }
        report.update(rgb_frames=len(render_times), render_mean_seconds=float(np.mean(render_times)),
                      rgb_std_median=float(np.median(image_stds)),
                      camera={"model": "D435 RGB nominal pinhole", "width": camera["width"], "height": camera["height"],
                              "hfov_deg": camera["hfov_deg"],
                              "fx": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
                              "fy": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
                              "cx": (camera["width"] - 1) / 2, "cy": (camera["height"] - 1) / 2,
                              "height_m": camera_height,
                              "note": "标称 RGB FoV 的针孔近似，无畸变，不是逐机标定内参"})
        report.setdefault("performance", {}).update(
            _render_timing_summary(render_times, recording_loop_seconds))
        if config["output"].get("poses_json", True):
            pose_data = {
                "coordinate_frame": {
                    "name": "Y-up",
                    "position_unit": "m",
                    "orientation_format": "xyzw",
                },
                "tags": trajectory_tags,
                "route": {
                    "route_id": output_dir.name,
                    "seed": int(config["navigation"]["seed"]),
                    "start": {"position": frame_records[0]["position"],
                              "xyzw": frame_records[0]["xyzw"]},
                    "goal": {"position": frame_records[-1]["position"],
                             "xyzw": frame_records[-1]["xyzw"]},
                    "path_length": float((motion_diagnostics or {}).get(
                        "cumulative_distance_m", path.geodesic_distance)),
                },
                "camera": {
                    "model": "D435 RGB nominal pinhole",
                    "width": int(camera["width"]),
                    "height": int(camera["height"]),
                    "hfov_deg": float(camera["hfov_deg"]),
                },
                "frames": frame_records,
            }
            (output_dir / "navigation_poses.json").write_text(json.dumps(pose_data, ensure_ascii=False, indent=2), encoding="utf-8")
