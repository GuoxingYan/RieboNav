#!/usr/bin/env python3
# 本脚本从真实 Habitat NavMesh 生成一条丰富运动预览，并保存位姿、诊断和检查图。
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import habitat_sim as hs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.motion_primitives import classify_trajectory_tags
from src.planning import (build_rich_motion, load_config, load_camera_trajectory,
                          resolve_path, route_within_camera_buffer,
                          yaw_quaternion, quaternion_xyzw)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



def _wrapped_angles(values):
    """将相邻航向差归一到 [-pi, pi]，避免跨越角度边界时产生假峰值。"""
    return (np.diff(values) + math.pi) % (2.0 * math.pi) - math.pi


def _write_frames_csv(path, frames, camera_height_m):
    """保存每帧时间、相机位姿、线速度和角速度，方便表格工具复核。"""
    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    yaws = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    timestamps = np.asarray([frame[2] for frame in frames], dtype=np.float64)
    speed = np.zeros(len(frames), dtype=np.float64)
    angular_speed = np.zeros(len(frames), dtype=np.float64)
    if len(frames) > 1:
        dt = np.diff(timestamps)
        speed[1:] = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt
        angular_speed[1:] = np.abs(np.diff(yaws)) / dt

    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["frame_index", "timestamp_s", "camera_x_m", "camera_y_m", "camera_z_m",
                  "yaw_rad", "yaw_deg", "linear_speed_mps", "angular_speed_radps",
                  "qx", "qy", "qz", "qw"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, (position, yaw, timestamp) in enumerate(frames):
            rotation = quaternion_xyzw(yaw_quaternion(yaw))
            camera_position = position + np.array([0.0, camera_height_m, 0.0])
            writer.writerow({
                "frame_index": index,
                "timestamp_s": f"{timestamp:.6f}",
                "camera_x_m": f"{camera_position[0]:.6f}",
                "camera_y_m": f"{camera_position[1]:.6f}",
                "camera_z_m": f"{camera_position[2]:.6f}",
                "yaw_rad": f"{yaw:.8f}",
                "yaw_deg": f"{math.degrees(yaw):.5f}",
                "linear_speed_mps": f"{speed[index]:.6f}",
                "angular_speed_radps": f"{angular_speed[index]:.6f}",
                "qx": f"{rotation[0]:.8f}", "qy": f"{rotation[1]:.8f}",
                "qz": f"{rotation[2]:.8f}", "qw": f"{rotation[3]:.8f}",
            })
    return speed, angular_speed


def _write_trajectory_json(path, frames, config, diagnostics, tags):
    """以相机位姿 JSON 结构保存完整预览轨迹和生成诊断。"""
    camera_height = float(config["motion"]["camera_height_m"])
    records = []
    for index, (position, yaw, timestamp) in enumerate(frames):
        camera_position = position + np.array([0.0, camera_height, 0.0])
        records.append({
            "frame_index": index,
            "timestamp_s": float(timestamp),
            "position": [float(value) for value in camera_position],
            "xyzw": quaternion_xyzw(yaw_quaternion(yaw)),
        })
    payload = {
        "coordinate_frame": {"name": "Y-up", "position_unit": "m",
                             "orientation_format": "xyzw"},
        "route": {
            "route_id": "rich_motion_preview",
            "seed": int(config["navigation"]["seed"]),
            "tags": tags,
            "start": {"position": records[0]["position"], "xyzw": records[0]["xyzw"]},
            "goal": {"position": records[-1]["position"], "xyzw": records[-1]["xyzw"]},
            "path_length": float(diagnostics["cumulative_distance_m"]),
        },
        "motion_generation": diagnostics,
        "camera": {"height_m": camera_height,
                   "width": int(config["camera"]["width"]),
                   "height": int(config["camera"]["height"]),
                   "hfov_deg": float(config["camera"]["hfov_deg"])},
        "frames": records,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return payload


def _write_topdown(path, pathfinder, points, island, motion_events, frames):
    """绘制所选 NavMesh 岛的 XZ 俯视可行区、动作弧线和起终点。"""
    triangles = np.asarray(pathfinder.build_navmesh_vertices(island), dtype=np.float64)
    triangles = triangles.reshape(-1, 3, 3)
    figure, axis = plt.subplots(figsize=(11, 8), constrained_layout=True)
    axis.add_collection(PolyCollection(
        triangles[:, :, [0, 2]], facecolors="#d9e6df", edgecolors="none", alpha=0.78))
    axis.plot(points[:, 0], points[:, 2], color="#173d34", linewidth=1.5,
              label="Generated route", zorder=4)
    axis.scatter(points[0, 0], points[0, 2], color="#1674d1", s=60,
                 label="Start", zorder=5)
    axis.scatter(points[-1, 0], points[-1, 2], color="#d64537", marker="*", s=110,
                 label="Goal", zorder=5)

    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    cumulative = np.concatenate(([0.0], np.cumsum(
        np.linalg.norm(np.diff(positions[:, [0, 2]], axis=0), axis=1))))
    for event in motion_events:
        first = max(0, min(len(points) - 1, int(event["start_frame"])))
        last = max(first + 1, min(len(points) - 1, int(event["end_frame"])))
        if len(points) == len(frames):
            axis.plot(positions[first:last + 1, 0], positions[first:last + 1, 2],
                      color="#cc6748", linewidth=3.0,
                      label=event["type"].replace("_", " "), zorder=5)
    bounds = np.asarray(pathfinder.get_bounds(), dtype=np.float64)
    island_xz = triangles.reshape(-1, 3)[:, [0, 2]]
    axis.set_xlim(float(island_xz[:, 0].min()) - 2, float(island_xz[:, 0].max()) + 2)
    axis.set_ylim(float(island_xz[:, 1].min()) - 2, float(island_xz[:, 1].max()) + 2)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("World X (m)")
    axis.set_ylabel("World Z (m)")
    axis.set_title("U-turn preview on NavMesh")
    axis.grid(alpha=0.18)
    axis.legend(loc="best")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _write_motion_profile(path, frames, speed, angular_speed):
    """绘制逐帧线速度、角速度与路径曲率检查图。"""
    timestamps = np.asarray([frame[2] for frame in frames], dtype=np.float64)
    yaws = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    distance = np.concatenate(([0.0], np.cumsum(
        np.linalg.norm(np.diff(positions[:, [0, 2]], axis=0), axis=1))))
    curvature = np.zeros(len(frames), dtype=np.float64)
    if len(frames) > 1:
        ds = np.diff(distance)
        dyaw = _wrapped_angles(yaws)
        curvature[1:] = np.divide(dyaw, ds, out=np.zeros_like(dyaw), where=ds > 1e-8)
        curvature[0] = curvature[1]

    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                                constrained_layout=True)
    axes[0].plot(timestamps, speed, color="#2878a0", linewidth=1.1)
    axes[0].set_ylabel("Speed (m/s)")
    axes[1].plot(timestamps, angular_speed, color="#c15b40", linewidth=1.0)
    axes[1].set_ylabel("Yaw rate (rad/s)")
    axes[2].plot(timestamps, curvature, color="#347a5a", linewidth=1.0)
    axes[2].set_ylabel("Curvature (1/m)")
    axes[2].set_xlabel("Simulation time (s)")
    for axis in axes:
        axis.grid(alpha=0.22)
    figure.suptitle("Frame-by-frame motion profile")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def generate_preview(config_path, output_dir, batch_seed, action_attempts,
                     tangent_probability):
    """调用真实 NavMesh 规划器生成单动作 U 型掉头并保存可复核产物。"""
    config = load_config(Path(config_path))
    config["navigation"]["seed"] = 17
    config["generation"].update({
        "batch_seed": int(batch_seed),
        "batch_size": 1,
        "batch_index": 0,
        "composition_mode": "single",
        "action_attempts_per_scale": int(action_attempts),
    })
    config["motion"]["actions"]["route_extension_attempts"] = 40
    config["motion"]["actions"]["tangent_connector_probability"] = float(
        tangent_probability)
    scene_dir = resolve_path(config["scene"]["directory"])
    navmesh_path = scene_dir / "wanda.navmesh"
    if not navmesh_path.is_file():
        raise FileNotFoundError(f"未找到场景 NavMesh: {navmesh_path}")

    pathfinder = hs.PathFinder()
    if not pathfinder.load_nav_mesh(str(navmesh_path)):
        raise RuntimeError(f"无法读取 NavMesh: {navmesh_path}")
    pathfinder.seed(config["navigation"]["seed"])
    points, island, frames, diagnostics = build_rich_motion(pathfinder, config, 0, 1)
    camera_prior = load_camera_trajectory(config)
    positions = np.asarray([frame[0] for frame in frames], dtype=np.float64)
    timestamps = np.asarray([frame[2] for frame in frames], dtype=np.float64)
    yaws = np.unwrap(np.asarray([frame[1] for frame in frames], dtype=np.float64))
    interval_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    route_length = float(interval_lengths.sum())
    dt = np.diff(timestamps)
    speed = np.concatenate(([0.0], interval_lengths / dt))
    angular_speed = np.concatenate(([0.0], np.abs(_wrapped_angles(yaws)) / dt))
    max_speed = float(config["motion"]["linear_speed_mps"])
    max_yaw_rate = float(config["motion"]["angular_speed_radps"])
    navigable = all(pathfinder.is_navigable(point.astype(np.float32), 0.15)
                    for point in positions)
    buffer_ok = route_within_camera_buffer(
        positions, camera_prior,
        config["navigation"].get("camera_trajectory_buffer_m", 0.0),
        sample_spacing_m=0.25)
    tags = classify_trajectory_tags(frames, diagnostics.get("motion_events"))
    checks = {
        "distance_in_configured_range": (
            float(config["motion"]["min_generated_route_length_m"])
            <= route_length <= float(config["motion"]["max_generated_route_length_m"])),
        "all_frames_navigable": bool(navigable),
        "within_camera_trajectory_buffer": bool(buffer_ok),
        "linear_speed_limit": bool(float(speed.max()) <= max_speed + 1e-5),
        "angular_speed_limit": bool(float(angular_speed.max()) <= max_yaw_rate + 1e-5),
        "endpoint_matches_planned_goal": bool(
            np.linalg.norm(positions[-1] - np.asarray(points[-1])) <= 0.01),
    }
    if not all(checks.values()):
        raise RuntimeError(f"生成轨迹验证失败: {checks}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    speed, angular_speed = _write_frames_csv(
        output_dir / "trajectory.csv", frames,
        float(config["motion"]["camera_height_m"]))
    payload = _write_trajectory_json(
        output_dir / "trajectory.json", frames, config, diagnostics, tags)
    _write_topdown(output_dir / "trajectory_topdown.png", pathfinder,
                   np.asarray([frame[0] for frame in frames]), island,
                   diagnostics.get("motion_events", []), frames)
    _write_motion_profile(output_dir / "motion_profile.png", frames,
                          speed, angular_speed)

    report = {
        "status": "passed",
        "source_config": str(Path(config_path).resolve()),
        "navmesh": str(navmesh_path.resolve()),
        "seed": int(config["navigation"]["seed"]),
        "batch_seed": int(batch_seed),
        "action_types": diagnostics["action_types"],
        "action_scale": float(diagnostics["action_scale"]),
        "tangent_connector_count": int(diagnostics.get("tangent_connector_count", 0)),
        "attempts": int(diagnostics["attempts"]),
        "navmesh_island": int(island),
        "frame_count": len(frames),
        "duration_s": float(timestamps[-1]),
        "cumulative_distance_m": route_length,
        "max_linear_speed_mps": float(speed.max()),
        "max_angular_speed_radps": float(angular_speed.max()),
        "tags": tags,
        "checks": checks,
        "files": ["trajectory.csv", "trajectory.json", "trajectory_topdown.png",
                  "motion_profile.png", "navigation_rgb_preview.mp4"],
    }
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return payload


def main():
    """解析复现参数并运行轨迹预览生成流程。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fullres-5.yaml",
                        help="NavMesh 场景配置文件")
    parser.add_argument("--output", default="outputs/rich-motion-preview",
                        help="预览数据的本地输出目录")
    parser.add_argument("--batch-seed", type=int, default=1701,
                        help="批次动作采样随机种子")
    parser.add_argument("--action-attempts", type=int, default=20,
                        help="每个动作幅度等级的最大重采样次数")
    parser.add_argument("--tangent-probability", type=float, default=1.0,
                        help="预览中尝试切向连接的概率；生产配置保持独立")
    args = parser.parse_args()
    generate_preview(args.config, args.output, args.batch_seed, args.action_attempts,
                     args.tangent_probability)


if __name__ == "__main__":
    main()
