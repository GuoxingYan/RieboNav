"""录制行人交会场景同步 RGB-D 视频与 MCAP 数据。"""

import copy
import math

import habitat_sim as hs
import magnum as mn
import numpy as np
import imageio.v2 as imageio

from src.navigation.planner import yaw_quaternion, quaternion_xyzw
from src.recording.mcap import mcap_camera_options, sanitize_depth
from src.recording.trajectory_recorder import TrajectoryRecorder


def _write_mcap(path, case_id, frames, sim, config, metadata, tags):
    """将行人场景同步渲染为 RGB-D、位姿和语义标签 MCAP。"""
    camera = config["camera"]
    camera_info = {
        "width": camera["width"], "height": camera["height"],
        "fx": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
        "fy": camera["width"] / (2 * math.tan(math.radians(camera["hfov_deg"]) / 2)),
        "cx": (camera["width"] - 1) / 2, "cy": (camera["height"] - 1) / 2,
    }
    avatars = (sim._gaussian_avatar_manager.avatars
               if sim._gaussian_avatar_manager is not None else [])
    if len(avatars) != len(sim.get_gaussian_avatar_ids()):
        raise RuntimeError("SMPL-X GaussianAvatar 没有全部加载，拒绝写出空行人 MCAP")
    def create_video(filename, fps):
        """使用既有 H.264 参数写入行人案例的视频。"""
        return imageio.get_writer(str(filename), fps=fps, codec="libx264",
                                  quality=None, macro_block_size=2,
                                  output_params=["-crf", "20", "-preset", "fast"])

    with TrajectoryRecorder(
            path.parent, case_id, {"video": True, "mcap": True}, camera_info,
            config["motion"]["fps"],
            metadata={**copy.deepcopy(camera),
                      **mcap_camera_options(camera, config["motion"]["fps"]),
                      **metadata},
            tags=tags, video_writer_factory=create_video,
            video_filename=path.with_suffix(".mp4").name,
            mcap_filename=path.name) as recorder:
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
            if recorder.depth_encoding == "32FC1":
                depth = sanitize_depth(depth, camera["far_m"])
            camera_position = np.asarray(position) + [
                0.0, config["motion"]["camera_height_m"], 0.0]
            recorder.write_frame(timestamp, rgb, depth, camera_position,
                                 quaternion_xyzw(state.rotation), index)
            if index % 100 == 0:
                print(f"{case_id}: 渲染 {index}/{len(frames)} t={timestamp:.2f}s",
                      flush=True)
