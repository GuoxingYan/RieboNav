"""中文文件头：沿动态避障轨迹移动相机并渲染无避障/避障视频对照。"""

import argparse
import json
import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import magnum as mn
import numpy as np
import habitat_sim as hs
from habitat_sim.utils.settings import default_sim_settings, make_cfg

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts"
sys.path.insert(0, str(ROOT))

from src.simulation.avatars import write_dataset  # noqa: E402
from src.navigation.planner import yaw_quaternion  # noqa: E402


def _video_writer(path, fps):
    """创建统一编码参数的 H.264 视频写入器。"""
    return imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=None,
        macro_block_size=2, output_params=["-crf", "20", "-preset", "fast"],
    )


def _camera_pose(state, ground_y, camera_height, look_ahead):
    """复用正式导航的相机位姿：代理位置由 NavMesh 轨迹给出，传感器在代理上方。"""
    x, z, yaw = state[:3]
    position = np.array([x, ground_y + camera_height, z], dtype=np.float64)
    forward = np.array([-np.sin(yaw), -np.cos(yaw)], dtype=np.float64)
    target = np.array([x + forward[0] * look_ahead,
                       ground_y + 1.0,
                       z + forward[1] * look_ahead], dtype=np.float64)
    return position, target


def _avatar_local_time(timestamp, start_delay):
    """将 episode 绝对时间映射到 driver 时间，负延迟表示从 driver 中段开始。"""
    return max(0.0, float(timestamp) - float(start_delay))


def _camera_pose_for_path(state, ground_y, camera_height, look_ahead):
    """将差速状态直接转换为不含机器人模型的相机运镜位姿。"""
    return _camera_pose(state, ground_y, camera_height, look_ahead)


def _camera_agent_pose(state, ground_y):
    """返回与正式 pipeline 相同的地面代理位置和差速 yaw。"""
    x, z, yaw = np.asarray(state[:3], dtype=np.float64)
    return np.array([x, ground_y, z], dtype=np.float64), float(yaw)


def extend_camera_states(states, frame_count):
    """将短于固定 episode 时钟的相机轨迹延长为终点定格。"""
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] < 3 or len(states) < 1:
        raise ValueError("相机状态必须是非空 T×N 数组")
    if frame_count < len(states):
        raise ValueError("固定 episode 帧数不能短于状态轨迹")
    padding = np.repeat(states[-1:, :], frame_count - len(states), axis=0)
    return np.concatenate((states, padding), axis=0)


def resample_camera_states(states, timestamps, query_times):
    """按源时间戳插值相机状态，并在轨迹结束后停留终点。"""
    states = np.asarray(states, dtype=np.float64)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] < 3 or len(states) != len(timestamps) or not len(states):
        raise ValueError("相机状态和时间戳必须是一一对应的非空序列")
    if not np.all(np.isfinite(timestamps)) or not np.all(np.diff(timestamps) > 0):
        raise ValueError("相机轨迹时间戳必须有限且严格递增")
    states = states.copy()
    states[:, 2] = np.unwrap(states[:, 2])
    return np.column_stack([np.interp(query_times, timestamps, states[:, column])
                            for column in range(states.shape[1])])


def _set_camera(sim, state, ground_y, camera_height, look_ahead, focus_xz=None):
    """按正式 pipeline 直接设置导航位置和差速 yaw，不创建外置摄影机。"""
    position, yaw = _camera_agent_pose(state, ground_y)
    agent = sim.get_agent(0)
    current = agent.get_state()
    current.position = mn.Vector3(*position.tolist())
    current.rotation = yaw_quaternion(yaw)
    agent.set_state(current, reset_sensors=True)


def _make_navigation_sim(scene_instance, initial_state, width, height, hfov,
                         camera_height, expected_avatars):
    """按正式导航的传感器高度、FoV 和纯 yaw 相机配置创建 Habitat 仿真。"""
    settings = dict(default_sim_settings)
    settings.update({
        "scene_dataset_config_file": str(scene_instance.parent.parent
                                         / "wanda.scene_dataset_config.json"),
        "scene": str(scene_instance), "enable_physics": False,
        "gaussian_auto_play": False, "gaussian_time": 0.0,
        "gaussian_time_loop": False, "width": width, "height": height,
        "sensor_height": camera_height, "hfov": hfov,
        "depth_sensor": False, "semantic_sensor": False,
    })
    config = make_cfg(settings)
    agent_cfg = config.agents[0]
    sensor = hs.CameraSensorSpec()
    sensor.uuid = "color_sensor"
    sensor.sensor_type = hs.SensorType.COLOR
    sensor.resolution = [height, width]
    sensor.hfov = hfov
    sensor.position = mn.Vector3(0.0, camera_height, 0.0)
    agent_cfg.sensor_specifications = [sensor]
    sim = hs.Simulator(config)
    agent = sim.get_agent(0)
    state = agent.get_state()
    state.position = mn.Vector3(float(initial_state[0]), float(initial_state[1]),
                                float(initial_state[2]))
    state.rotation = yaw_quaternion(float(initial_state[3]))
    agent.set_state(state, reset_sensors=True)
    avatar_ids = list(sim.get_gaussian_avatar_ids())
    if len(avatar_ids) != expected_avatars:
        sim.close()
        raise RuntimeError(f"期望加载 {expected_avatars} 个行人 Avatar，实际为 {avatar_ids}")
    return sim


def _avatar_frame(sim, timestamp, start_delay):
    """按绝对时间播放固定行人 driver，并限制在 driver 有效时间内。"""
    manager = getattr(sim, "_gaussian_avatar_manager", None)
    avatars = manager.avatars if manager and manager.avatars else []
    if not avatars:
        return
    local_time = _avatar_local_time(timestamp, start_delay)
    end_time = min(avatar.time_end for avatar in avatars)
    sim.gaussian_time = min(local_time, end_time - 1.0 / 40.0)
    sim._update_gaussian_avatars()


def _render_variant(sim, states, start_delay, output_path, fps, ground_y,
                    camera_height, look_ahead, width, height, visibility_interval,
                    expected_visible_frames, focus_xz=None):
    """沿单条相机轨迹渲染一段行人动态视频。"""
    avatar_ids = list(sim.get_gaussian_avatar_ids())
    if avatar_ids and len(avatar_ids) != 1:
        raise RuntimeError(f"动态避障视频要求恰好一个行人 Avatar，实际为 {avatar_ids}")
    visible_frames = 0
    with _video_writer(output_path, fps) as writer:
        for index, state in enumerate(states):
            timestamp = index / float(fps)
            _set_camera(sim, state, ground_y, camera_height, look_ahead, focus_xz)
            _avatar_frame(sim, timestamp, start_delay)
            for current_id in avatar_ids:
                sim.set_gaussian_avatar_visible(current_id, False)
            background = np.asarray(sim.get_sensor_observations()["color_sensor"])[..., :3].copy()
            for current_id in avatar_ids:
                sim.set_gaussian_avatar_visible(current_id, True)
            sim._update_gaussian_avatars()
            active = (start_delay <= timestamp <=
                      start_delay + min(avatar.time_end - 1.0 / 40.0
                                        for avatar in sim._gaussian_avatar_manager.avatars)) if avatar_ids else False
            for current_id in avatar_ids:
                sim.set_gaussian_avatar_visible(current_id, active)
            observations = sim.get_sensor_observations()
            rgb = np.asarray(observations["color_sensor"])[..., :3]
            if rgb.shape[:2] != (height, width):
                raise RuntimeError(f"相机输出尺寸异常：{rgb.shape}")
            writer.append_data(rgb)
            changed = np.max(np.abs(rgb.astype(np.int16) - background.astype(np.int16)), axis=-1) > 12
            if index in visibility_interval and int(changed.sum()) >= 100:
                visible_frames += 1
    if avatar_ids and visible_frames < expected_visible_frames:
        raise RuntimeError(
            f"交会时间窗中行人可见帧数不足：{visible_frames} < {expected_visible_frames}；"
            "拒绝将不可见行人的视频作为碰撞校验")
    return {"frames": len(states), "visible_frames": visible_frames}


def _side_by_side(first, second, output_path, fps):
    """将两条等长 RGB 视频按帧拼接为左右对照视频。"""
    with imageio.get_reader(str(first)) as left, imageio.get_reader(str(second)) as right:
        left_iter, right_iter = iter(left), iter(right)
        left_frame = next(left_iter, None)
        right_frame = next(right_iter, None)
        if left_frame is None or right_frame is None:
            raise RuntimeError("左右视频至少各需要一帧")
        with _video_writer(output_path, fps) as writer:
            frame_count = 0
            while left_frame is not None and right_frame is not None:
                writer.append_data(np.concatenate((left_frame, right_frame), axis=1))
                frame_count += 1
                left_frame = next(left_iter, None)
                right_frame = next(right_iter, None)
            if left_frame is not None or right_frame is not None:
                raise RuntimeError("A/B 视频帧数不同，拒绝生成伪对照视频")
    return frame_count


def render(args):
    """加载 Gaussian 场景并录制差速相机轨迹视频。"""
    report_path = Path(args.report).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    result_root = report_path.parent
    driver = Path(report["input_driver"]).resolve()
    baseline = np.load(result_root / "baseline_no_avoidance.npz")
    dynamic = np.load(result_root / "dynamic_avoidance.npz")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    avatar_specs = None if args.no_avatar else [{"name": args.avatar, "driver": driver}]
    scene_instance = write_dataset(driver, avatar_specs, output)
    ground_y = float(args.ground_y)
    width, height, fps = args.width, args.height, args.fps
    videos = {}
    scenario_report = report["scenarios"]
    focus_xz = None
    pedestrian_delay = float(scenario_report["baseline_no_avoidance"]["pedestrian_start_delay_s"])
    if not np.array_equal(baseline["pedestrian_states"], dynamic["pedestrian_states"]):
        raise RuntimeError("A/B 对照的人物位置时间序列不一致")
    frame_count = int(np.ceil(float(args.episode_seconds) * fps))
    video_times = np.arange(frame_count, dtype=np.float64) / fps
    baseline_states = resample_camera_states(baseline["robot_states"], baseline["timestamps"], video_times)
    dynamic_states = resample_camera_states(dynamic["robot_states"], dynamic["timestamps"], video_times)
    crossing_time = float(scenario_report["baseline_no_avoidance"]["capsule_collision_time_s"])
    crossing_index = int(round(crossing_time * fps))
    window_frames = max(2, int(round(args.visibility_window_s * fps)))
    visibility_interval = range(max(0, crossing_index - window_frames // 2),
                                min(frame_count, crossing_index + window_frames // 2 + 1))
    expected_visible_frames = max(2, int(math.ceil(len(visibility_interval) * 0.6)))
    for name, data in (("baseline_no_avoidance", baseline), ("dynamic_avoidance", dynamic)):
        states = baseline_states if name == "baseline_no_avoidance" else dynamic_states
        avatar_time_begin = pedestrian_delay
        initial = [states[0, 0], ground_y, states[0, 1], states[0, 2]]
        sim = _make_navigation_sim(
            scene_instance, initial, width, height, args.hfov, args.camera_height,
            expected_avatars=0 if args.no_avatar else 1)
        try:
            output_path = output / f"{name}.mp4"
            render_result = _render_variant(
                sim, states, avatar_time_begin, output_path, fps, ground_y,
                args.camera_height, args.look_ahead, width, height,
                visibility_interval,
                expected_visible_frames, focus_xz)
            videos[name] = str(output_path)
        finally:
            sim.close()
    comparison = output / "camera_validation_comparison.mp4"
    comparison_frames = _side_by_side(Path(videos["baseline_no_avoidance"]),
                                      Path(videos["dynamic_avoidance"]), comparison, fps)
    result = {"videos": {**videos, "comparison": str(comparison)},
              "camera_only": True, "robot_model_rendered": False,
              "camera_height_m": args.camera_height, "fps": fps,
              "resolution": [width, height],
              "episode_seconds": args.episode_seconds,
              "crossing_time_s": crossing_time,
              "pedestrian_delay_s": pedestrian_delay,
              "camera_trajectory_is_robot_path": True,
              "camera_tracks_robot_model": False,
              "camera_focus_xz": focus_xz.tolist() if focus_xz is not None else None,
              "comparison_frames": comparison_frames,
              "visibility_window_frame_count": len(visibility_interval),
              "expected_visible_frames": expected_visible_frames,
              "A_B_pedestrian_timeline_identical": True,
              "visibility_window_s": args.visibility_window_s,
              "source_report": str(report_path)}
    (output / "render_camera_validation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    """解析视频渲染参数并生成动态避障相机运镜视频。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default="outputs/dynamic-avoidance/report.json")
    parser.add_argument("--output", default="outputs/dynamic-avoidance/video")
    parser.add_argument("--ground-y", type=float, default=10.9)
    parser.add_argument("--camera-height", type=float, default=1.5)
    parser.add_argument("--look-ahead", type=float, default=4.0)
    parser.add_argument("--hfov", type=float, default=55.0)
    parser.add_argument("--avatar", default="avatar1")
    parser.add_argument("--no-avatar", action="store_true",
                        help="只渲染差速相机轨迹，不加载行人 Avatar")
    parser.add_argument("--follow-robot-view", action="store_true",
                        help="相机按差速朝向前视，不锁定交会点")
    parser.add_argument("--episode-seconds", type=float, default=8.2)
    parser.add_argument("--visibility-window-s", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=10)
    render(parser.parse_args())


if __name__ == "__main__":
    main()
