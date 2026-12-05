"""沿纯运动学避障相机轨迹渲染固定时间轴的 SMPL-X 行人视频。"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MAGNUM_LOG", "quiet")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import imageio.v2 as imageio
import magnum as mn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "outputs/point-to-point"
sys.path.insert(0, str(ROOT))

from scripts.render_dynamic_avoidance_camera import _make_navigation_sim, _set_camera
from scripts.people.render_gamma_avatars import write_dataset


def render():
    """输出避障后 MP4，并用同帧背景差验证相遇附近 SMPL-X 可见性。"""
    input_root = EXPERIMENT / "avoidance"
    report = json.loads((input_root / "report.json").read_text(encoding="utf-8"))
    avoidance = report["scenarios"]["dynamic_avoidance"]
    pedestrian_delay = float(avoidance.get("pedestrian_start_delay_s", 0.0))
    if not avoidance["success"] or avoidance["collision"]:
        raise RuntimeError("避障轨迹未通过碰撞验收，拒绝渲染交付视频")
    data = np.load(input_root / "dynamic_avoidance.npz")
    states = np.asarray(data["robot_states"], dtype=np.float64)
    timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    if len(states) != len(timestamps):
        raise ValueError("避障状态和时间戳长度不匹配")

    driver = ROOT / "data/point-to-point/pedestrian.driver.pkl"
    output = EXPERIMENT / "avoidance" / "video"
    output.mkdir(parents=True, exist_ok=True)
    scene = write_dataset(driver, [{"name": "avatar1", "driver": driver}], output)
    width, height = 960, 540
    fps = int(report["video_fps"])
    ground_y, camera_height, look_ahead = 10.9, 1.5, 4.0
    initial = [states[0, 0], ground_y, states[0, 1], states[0, 2]]
    sim = _make_navigation_sim(scene, initial, width, height, 74.0,
                               camera_height, expected_avatars=1)
    avatar_ids = list(sim.get_gaussian_avatar_ids())
    manager = sim._gaussian_avatar_manager
    avatars = manager.avatars
    if len(avatar_ids) != 1 or len(avatars) != 1:
        sim.close()
        raise RuntimeError(f"期望一个 SMPL-X Avatar，实际 ID={avatar_ids}")

    crossing_time = float(report["scenarios"]["baseline_no_avoidance"][
        "first_collision_time_s"])
    visibility_window = (timestamps >= crossing_time - 1.0) & (timestamps <= crossing_time + 1.0)
    visible_frames = 0
    keyframe_indices = {0, len(states) // 4, len(states) // 2,
                        int(np.argmin(np.abs(timestamps - crossing_time))), len(states) - 1}
    video_path = output / "dynamic_avoidance.mp4"
    try:
        with imageio.get_writer(str(video_path), fps=fps, codec="libx264",
                quality=None, macro_block_size=2,
                output_params=["-crf", "18", "-preset", "fast"]) as writer:
            for index, (state, timestamp) in enumerate(zip(states, timestamps)):
                _set_camera(sim, state, ground_y, camera_height, look_ahead)
                sim.gaussian_time = min(max(0.0, float(timestamp) - pedestrian_delay),
                    min(avatar.time_end for avatar in avatars) - 1.0 / 40.0)
                sim._update_gaussian_avatars()
                sim.set_gaussian_avatar_visible(avatar_ids[0], False)
                background = np.asarray(sim.get_sensor_observations()["color_sensor"])[..., :3]
                sim.set_gaussian_avatar_visible(avatar_ids[0], True)
                sim._update_gaussian_avatars()
                active = (pedestrian_delay <= float(timestamp) <=
                          pedestrian_delay + min(avatar.time_end - 1.0 / 40.0 for avatar in avatars))
                sim.set_gaussian_avatar_visible(avatar_ids[0], active)
                rgb = np.asarray(sim.get_sensor_observations()["color_sensor"])[..., :3]
                if rgb.shape[:2] != (height, width):
                    raise RuntimeError(f"传感器图像尺寸错误：{rgb.shape}")
                writer.append_data(rgb)
                changed = np.max(np.abs(rgb.astype(np.int16)
                                        - background.astype(np.int16)), axis=-1) > 12
                if visibility_window[index] and int(changed.sum()) >= 100:
                    visible_frames += 1
                if index in keyframe_indices:
                    imageio.imwrite(output / f"frame_{index:04d}.png", rgb)
                if index % fps == 0:
                    print(f"避障视频 {index}/{len(states)} t={timestamp:.2f}s",
                          flush=True)
    finally:
        sim.close()

    expected = max(2, int(np.ceil(visibility_window.sum() * 0.6)))
    if visible_frames < expected:
        raise RuntimeError(f"行人可见帧不足：{visible_frames} < {expected}，不接受视频")
    result = {
        "video": str(video_path.resolve()), "codec": "H.264",
        "resolution": [width, height], "fps": fps,
        "frame_count": len(states), "duration_s": float(timestamps[-1] + 1 / fps),
        "camera": "差速机器人前向相机，纯运动学位姿回放",
        "physics_dynamics_enabled": False,
        "pedestrian_model": "SMPL-X GaussianAvatar",
        "pedestrian_time_axis_frozen": True,
        "visibility_window_s": [crossing_time - 1.0, crossing_time + 1.0],
        "visible_frames": visible_frames,
        "expected_visible_frames": expected,
        "collision_clearance_m": avoidance["minimum_capsule_clearance_m"],
        "avoidance_completion_distance_m": avoidance[
            "avoidance_completion"]["distance_before_baseline_collision_m"],
        "report": str((input_root / "report.json").resolve()),
    }
    (output / "video.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    """执行最终避障视频的 SMPL-X 可见性校验与渲染。"""
    render()


if __name__ == "__main__":
    main()
