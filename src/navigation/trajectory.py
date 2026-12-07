"""按固定输出帧率重采样导航轨迹及连续朝向。"""

import numpy as np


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
