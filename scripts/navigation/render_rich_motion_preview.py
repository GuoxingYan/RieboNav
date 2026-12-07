#!/usr/bin/env python3
# 本脚本复用已落盘的丰富运动轨迹，使用 Habitat-GS 渲染对应的 RGB 预览视频。
"""将丰富运动预览轨迹渲染为可本地检查的 Habitat-GS RGB 视频。"""

import argparse
import csv
import sys
from pathlib import Path

import habitat_sim as hs
import imageio.v2 as imageio
import magnum as mn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.navigation.planner import yaw_quaternion


def _load_frames(path, camera_height_m):
    """读取 CSV 中的相机位姿，并还原为 Habitat agent 的地面位置。"""
    frames = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            camera_position = [
                float(row["camera_x_m"]),
                float(row["camera_y_m"]),
                float(row["camera_z_m"]),
            ]
            frames.append({
                "position": [camera_position[0], camera_position[1] - camera_height_m,
                             camera_position[2]],
                "yaw": float(row["yaw_rad"]),
                "timestamp": float(row["timestamp_s"]),
            })
    if len(frames) < 2:
        raise RuntimeError(f"轨迹帧数不足，无法生成视频: {path}")
    return frames


def render_video(config_path, trajectory_path, output_path):
    """按已验证轨迹逐帧渲染 RGB，并写入 H.264 MP4 文件。"""
    config = load_config(Path(config_path))
    camera = config["camera"]
    motion = config["motion"]
    scene_dir = resolve_path(config["scene"]["directory"])
    stage_path = scene_dir / "wanda.stage_config.json"
    frames = _load_frames(trajectory_path, float(motion["camera_height_m"]))

    simulator_config = hs.SimulatorConfiguration()
    simulator_config.scene_id = str(stage_path.resolve())
    simulator_config.enable_physics = False
    simulator_config.load_semantic_mesh = False
    simulator_config.gpu_device_id = 0

    sensor = hs.CameraSensorSpec()
    sensor.uuid = "rgb"
    sensor.sensor_type = hs.SensorType.COLOR
    sensor.resolution = [camera["height"], camera["width"]]
    sensor.hfov = camera["hfov_deg"]
    sensor.position = mn.Vector3(0, motion["camera_height_m"], 0)
    sensor.near = camera["near_m"]
    sensor.far = camera["far_m"]

    agent = hs.agent.AgentConfiguration()
    agent.sensor_specifications = [sensor]
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio.get_writer(
        str(output_path), fps=float(motion["fps"]), macro_block_size=2,
        codec="libx264", quality=8,
    )
    image_stds = []
    try:
        with hs.Simulator(hs.Configuration(simulator_config, [agent])) as simulator:
            if not simulator.pathfinder.load_nav_mesh(
                    str((scene_dir / "wanda.navmesh").resolve())):
                raise RuntimeError("无法读取预览轨迹对应的 NavMesh")
            for index, frame in enumerate(frames):
                state = hs.AgentState()
                state.position = mn.Vector3(*frame["position"])
                state.rotation = yaw_quaternion(frame["yaw"])
                simulator.initialize_agent(0, state)
                observations = simulator.get_sensor_observations()
                rgb = observations["rgb"][:, :, :3]
                writer.append_data(rgb)
                image_stds.append(float(rgb.std()))
                if index % 50 == 0 or index == len(frames) - 1:
                    print(f"Rendered {index + 1}/{len(frames)} frames", flush=True)
    finally:
        writer.close()

    if not image_stds or max(image_stds) <= 1.0:
        raise RuntimeError("视频帧几乎没有图像变化，疑似渲染失败")
    print(f"Video: {output_path}")
    print(f"Frames: {len(frames)}; duration_s: {frames[-1]['timestamp']:.3f}")
    print(f"median_rgb_std: {sorted(image_stds)[len(image_stds) // 2]:.3f}")


def main():
    """解析预览视频渲染参数并执行渲染。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fullres-5.yaml")
    parser.add_argument("--trajectory", default="outputs/rich-motion-preview/trajectory.csv")
    parser.add_argument("--output", default="outputs/rich-motion-preview/navigation_rgb_preview.mp4")
    args = parser.parse_args()
    render_video(args.config, args.trajectory, args.output)


if __name__ == "__main__":
    main()
