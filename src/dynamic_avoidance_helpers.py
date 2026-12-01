"""中文文件头：提供动态避障相机时钟、位姿和重试策略的轻量辅助函数。"""

import numpy as np


def avatar_local_time(timestamp, start_delay):
    """将 episode 绝对时间映射到 driver 时间，并截断到 driver 起点。"""
    return max(0.0, float(timestamp) - float(start_delay))


def camera_pose_for_path(state, ground_y, camera_height, look_ahead):
    """将差速状态转换为不含机器人模型的相机位置和注视点。"""
    x, z, yaw = np.asarray(state[:3], dtype=np.float64)
    position = np.array([x, ground_y + camera_height, z], dtype=np.float64)
    forward = np.array([-np.sin(yaw), -np.cos(yaw)], dtype=np.float64)
    target = np.array([x + forward[0] * look_ahead, ground_y + 1.0,
                       z + forward[1] * look_ahead], dtype=np.float64)
    return position, target


def camera_agent_pose(state, ground_y):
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


def next_retry_args(args, route_seed, resample_index):
    """生成下一个整案尝试配置，达到重采样上限时返回空值。"""
    if resample_index >= args.maximum_case_resamples:
        return None
    retry_args = type(args)(**vars(args))
    retry_args.seed = int(route_seed) + 1
    return retry_args
