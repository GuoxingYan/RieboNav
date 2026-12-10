# 中文说明：验证差速轨迹可在 NavMesh 起点原地旋转并按真实朝向变化分类。
"""覆盖可选原地旋转动作的帧生成与 Tag 判定。"""

import math
import unittest

import numpy as np

from src.navigation.motion_primitives import classify_trajectory_tags
from src.navigation.planner import prepend_scheduled_in_place_rotation


class InPlaceRotationTest(unittest.TestCase):
    """确认原地旋转发生在静止位置且保留后续行驶方向。"""

    def test_scheduled_major_rotation_is_stationary_and_tagged(self):
        """排程 120 度时应先原地转到路线方向，再沿原路线行驶。"""
        frames = [
            (np.asarray([1.0, 0.0, 2.0]), 0.0, 0.0),
            (np.asarray([1.0, 0.0, 3.0]), 0.0, 1.0),
        ]
        config = {
            "motion": {"model": "differential_drive", "fps": 10,
                       "angular_speed_radps": 1.2},
            "generation": {"batch_index": 0,
                           "in_place_rotation_angles_deg": [120.0]},
        }
        result = prepend_scheduled_in_place_rotation(frames, config)
        positions = np.asarray([frame[0] for frame in result])
        tags = classify_trajectory_tags(result)
        self.assertIn("in_place_rotation_major", tags)
        self.assertGreater(len(result), len(frames))
        self.assertTrue(np.allclose(positions[:len(result) - 1], [1.0, 0.0, 2.0]))
        np.testing.assert_allclose(result[-1][0], frames[-1][0])
        self.assertAlmostEqual(result[-1][1], frames[-1][1])
        self.assertGreaterEqual(result[-1][2], frames[-1][2])

    def test_empty_rotation_schedule_preserves_frames(self):
        """未配置旋转排程时应逐帧保持原输入。"""
        frames = [(np.zeros(3), math.pi / 4, 0.0),
                  (np.asarray([0.0, 0.0, 1.0]), math.pi / 4, 1.0)]
        result = prepend_scheduled_in_place_rotation(
            frames, {"motion": {"model": "differential_drive"},
                     "generation": {"in_place_rotation_angles_deg": []}})
        self.assertEqual(result, frames)

    def test_s_curve_uses_cumulative_turn_when_net_heading_cancels(self):
        """S 型首尾朝向抵消时，按两次转向的累计角度分类弧线标签。"""
        frames = [
            (np.asarray([0.0, 0.0, 0.0]), math.radians(0.0), 0.0),
            (np.asarray([1.0, 0.0, 0.0]), math.radians(55.0), 1.0),
            (np.asarray([2.0, 0.0, 0.0]), math.radians(0.0), 2.0),
        ]
        tags = classify_trajectory_tags(frames, [
            {"type": "s_curve", "start_frame": 0, "end_frame": 2}])
        self.assertIn("curved_trajectory_major", tags)

    def test_ackermann_rejects_scheduled_in_place_rotation(self):
        """Ackermann 底盘不能执行零半径原地转向。"""
        config = {"motion": {"model": "ackermann", "fps": 10,
                              "angular_speed_radps": 1.2},
                  "generation": {"in_place_rotation_angles_deg": [120.0]}}
        with self.assertRaisesRegex(ValueError, "差速"):
            prepend_scheduled_in_place_rotation([(np.zeros(3), 0.0, 0.0)], config)


if __name__ == "__main__":
    unittest.main()
