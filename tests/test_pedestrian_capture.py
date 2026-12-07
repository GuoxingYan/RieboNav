"""验证行人案例的视频与 MCAP 共用录制器及同步时间戳。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.recording.pedestrian_capture import _write_mcap


class PedestrianCaptureTest(unittest.TestCase):
    """用仿真与录制替身检查案例输出接口。"""

    def test_case_records_synchronized_frame_and_legacy_names(self):
        """同一观察帧交给记录器，并保持案例原有文件名。"""
        calls = []

        class FakeRecorder:
            """记录结构化录制器调用。"""

            depth_encoding = "32FC1"

            def __init__(self, *args, **kwargs):
                """保存调用参数而不创建真实 writer。"""
                calls.append((args, kwargs))

            def __enter__(self):
                """返回替身记录器。"""
                return self

            def __exit__(self, exc_type, exc, tb):
                """保持异常传播。"""
                return False

            def write_frame(self, *args):
                """记录传入的同步帧。"""
                calls.append(args)

        class FakeSimulator:
            """返回单一 Avatar 和 RGB-D 观察。"""

            _gaussian_avatar_manager = type("Manager", (), {"avatars": [object()]})()

            def get_gaussian_avatar_ids(self):
                """声明实际 Avatar 数量。"""
                return [1]

            def initialize_agent(self, index, state):
                """保存仿真当前 AgentState。"""
                self.state = state

            def _update_gaussian_avatars(self):
                """模拟时间轴上的行人更新。"""

            def get_sensor_observations(self):
                """返回同一时刻的颜色和深度帧。"""
                return {"color_sensor": np.zeros((2, 2, 4), dtype=np.uint8),
                        "depth_sensor": np.ones((2, 2), dtype=np.float32)}

        config = {"camera": {"width": 2, "height": 2, "hfov_deg": 60,
                             "far_m": 10, "near_m": 0.1},
                  "motion": {"fps": 10, "camera_height_m": 1.5}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "case_0000.mcap"
            with patch("src.recording.pedestrian_capture.TrajectoryRecorder", FakeRecorder):
                _write_mcap(path, "case_0000",
                            [(np.array([0., 0., 0.]), 0., 0.)],
                            FakeSimulator(), config, {}, ["crossing"])
        self.assertEqual(calls[0][1]["video_filename"], "case_0000.mp4")
        self.assertEqual(calls[0][1]["mcap_filename"], "case_0000.mcap")
        self.assertEqual(calls[1][0], 0.)
        self.assertEqual(calls[1][-1], 0)


if __name__ == "__main__":
    unittest.main()
