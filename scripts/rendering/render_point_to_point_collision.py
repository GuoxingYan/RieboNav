"""使用原生 SMPL-X GaussianAvatar 渲染机器人点到点行进与动态相撞视频。"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "outputs/point-to-point"
sys.path.insert(0, str(ROOT))
import imageio.v2 as imageio
import magnum as mn
import numpy as np
from scripts.obstacles.people.render_gamma_avatars import camera_pose, make_sim, write_dataset


def main():
    """逐帧跟随差速机器人位姿更新相机与 SMPL-X 时间并写出 MP4。"""
    trajectory = np.load(HERE / "robot_trajectory.npz")
    positions = trajectory["positions"]
    yaws = trajectory["yaw"]
    times = trajectory["times"]
    collision = json.loads((HERE / "collision_report.json").read_text())
    offset = float(collision["pedestrian_time_offset_s"])
    out_dir = HERE / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    driver = ROOT / "data/point-to-point/pedestrian.driver.pkl"
    scene = write_dataset(driver, "avatar1", out_dir)
    width, height, fps = 960, 540, 40
    # 机器人坐标为地面代理原点；相机略抬高并朝运动前方俯视。
    initial_target = positions[0] + np.array([-np.sin(yaws[0]) * 3.0, 1.1,
                                               -np.cos(yaws[0]) * 3.0])
    sim = make_sim(scene, [*positions[0]], initial_target.tolist(), width, height,
                   hfov=74, expected_avatars=1)
    manager = sim._gaussian_avatar_manager
    avatars = manager.avatars
    avatar_ids = list(sim.get_gaussian_avatar_ids())
    if len(avatars) != 1 or len(avatar_ids) != 1:
        raise RuntimeError(f"SMPL-X Avatar 初始化失败：{avatar_ids}")
    avatar = avatars[0]
    video_path = out_dir / "robot_pedestrian_collision.mp4"
    keyframes = {0, len(times) // 3, len(times) // 2, 200, 205, 300, len(times) - 1}
    camera_positions, changed = [], []
    with imageio.get_writer(str(video_path), fps=fps, codec="libx264", quality=None,
                            macro_block_size=None,
                            output_params=["-crf", "18", "-preset", "fast"]) as writer:
        for i, (position, yaw, timestamp) in enumerate(zip(positions, yaws, times)):
            # 固定机身前向相机，让机器人真正从 A 行驶到 B 并迎向行人。
            camera_position = position + np.array([0.0, 1.45, 0.0])
            target = position + np.array([-np.sin(yaw) * 3.0, 1.1, -np.cos(yaw) * 3.0])
            agent = sim.get_agent(0)
            state = agent.get_state()
            state.position = mn.Vector3(*camera_position.tolist())
            state.rotation = camera_pose(camera_position, target)
            agent.set_state(state, reset_sensors=True)
            sim.gaussian_time = min(max(0.0, float(timestamp) - offset),
                                    float(avatar.time_end) - 1.0 / fps)
            sim._update_gaussian_avatars()
            sim.set_gaussian_avatar_visible(avatar_ids[0],
                offset <= float(timestamp) <= offset + float(avatar.time_end) - 1.0 / fps)
            rgb = np.asarray(sim.get_sensor_observations()["color_sensor"])[..., :3]
            writer.append_data(rgb)
            camera_positions.append(camera_position.tolist())
            if i in keyframes:
                imageio.imwrite(out_dir / f"frame_{i:04d}.png", rgb)
            if i % fps == 0:
                print(f"视频帧 {i}/{len(times)} t={timestamp:.2f}s", flush=True)
    sim.close()
    result = {
        "video": str(video_path), "fps": fps, "width": width, "height": height,
        "frames": len(times), "duration_s": float(times[-1]),
        "camera": "机器人跟随式前向相机",
        "smplx_driver": str(driver),
        "collision_report": str(HERE / "collision_report.json"),
        "collision_frame_range": [
            min(item["robot_frame"] for item in collision["collisions"]),
            max(item["robot_frame"] for item in collision["collisions"]),
        ],
        "camera_start": camera_positions[0], "camera_end": camera_positions[-1],
    }
    (out_dir / "video.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
