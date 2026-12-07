"""覆盖已知 SMPL-X 轨迹下的运动学绕行几何与距离验收。"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

from scripts.navigation.run_point_to_point_avoidance import _first_completion, _make_kinematic_detour


class AvoidancePlannerTest(unittest.TestCase):
    """验证绕行完成里程窗口和轨迹端点连续性。"""

    def test_completion_is_measured_from_baseline_collision_station(self):
        """只有在碰撞站位前 1.0 到 1.5 米且侧移完成后才通过距离门限。"""
        route = np.array([[0.0, 0.0], [0.0, 10.0]])
        times = np.array([0.0, 1.0, 2.0, 3.0])
        states = np.array([[0.0, 0.0, 0, 0, 0],
                           [1.0, 7.0, 0, 0, 0],
                           [1.2, 8.8, 0, 0, 0],
                           [1.2, 9.2, 0, 0, 0]])
        result = _first_completion(states, times, route, 10.0, 1.0, 1.25)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["distance_before_baseline_collision_m"], 1.2)
        self.assertGreaterEqual(result["lateral_offset_m"], 1.0)

    def test_completion_rejects_lateral_motion_outside_distance_window(self):
        """侧移虽已完成但距基线碰撞点过远时不得提前报完成。"""
        route = np.array([[0.0, 0.0], [0.0, 10.0]])
        states = np.array([[1.2, 7.0, 0, 0, 0], [1.2, 8.0, 0, 0, 0]])
        result = _first_completion(states, np.array([0.0, 1.0]), route,
                                   10.0, 1.0, 1.25)
        self.assertIsNone(result)

    def test_detour_returns_to_original_route_at_both_ends(self):
        """绕行在起点与终点回到原路线，侧移曲线保持有界。"""
        times = np.arange(0.0, 12.9, 0.1)
        baseline = np.column_stack((np.zeros(len(times)), times, np.zeros(len(times)),
                                    np.ones(len(times)), np.zeros(len(times))))
        route = np.array([[0.0, 0.0], [0.0, 12.8]])
        states, _, lateral = _make_kinematic_detour(
            baseline, times, route, 6.4, 1.25, 1.0, 1.0)
        np.testing.assert_allclose(states[[0, -1], :2], baseline[[0, -1], :2], atol=1e-8)
        self.assertAlmostEqual(float(lateral.max()), 1.0, places=6)
        self.assertTrue(np.isfinite(states).all())


if __name__ == "__main__":
    unittest.main()
