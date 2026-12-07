"""验证人体代理胶囊之间的最小距离检测。"""

import unittest

import numpy as np

from src.obstacles.pedestrians.collision import minimum_capsule_clearance


class CapsuleClearanceTest(unittest.TestCase):
    """覆盖相交、平行、端点、退化段和逐帧距离统计。"""

    def test_crossing_capsules_are_reported_as_collision(self):
        """轴线相交且半径和为正时，剩余净距应为负值。"""
        first = np.array([[[-1, 0, 0, 1, 0, 0, 0.2]]], dtype=np.float32)
        second = np.array([[[0, 0, -1, 0, 0, 1, 0.2]]], dtype=np.float32)
        self.assertLess(minimum_capsule_clearance(first, second), 0.0)

    def test_separated_capsules_preserve_expected_clearance(self):
        """两条平行线段间距减去两个半径后等于剩余净距。"""
        first = np.array([[[0, 0, 0, 1, 0, 0, 0.2]]], dtype=np.float32)
        second = np.array([[[0, 1, 0, 1, 1, 0, 0.3]]], dtype=np.float32)
        self.assertAlmostEqual(minimum_capsule_clearance(first, second), 0.5, places=5)

    def test_checks_every_synchronized_frame(self):
        """只在末帧相交时也必须报告碰撞。"""
        first = np.repeat(np.array([[[0, 0, 0, 1, 0, 0, 0.1]]], dtype=np.float32), 2, axis=0)
        second = np.array([
            [[0, 1, 0, 1, 1, 0, 0.1]],
            [[0, 0, -1, 0, 0, 1, 0.1]],
        ], dtype=np.float32)
        self.assertLess(minimum_capsule_clearance(first, second), 0.0)

    def test_endpoint_projection_finds_closest_points(self):
        """最近点落在线段端点时，必须正确计算点到线段的距离。"""
        first = np.array([[[0, 0, 0, 1, 0, 0, 0.1]]], dtype=np.float32)
        second = np.array([[[2, 0.5, 0, 3, 0.5, 0, 0.1]]], dtype=np.float32)
        self.assertAlmostEqual(minimum_capsule_clearance(first, second), np.sqrt(1.25) - 0.2, places=5)

    def test_zero_length_capsules_are_treated_as_spheres(self):
        """零長度膠囊應退化為球體，且不產生除零或錯誤距離。"""
        first = np.array([[[0, 0, 0, 0, 0, 0, 0.25]]], dtype=np.float32)
        second = np.array([[[0, 0, 1, 0, 0, 1, 0.25]]], dtype=np.float32)
        self.assertAlmostEqual(minimum_capsule_clearance(first, second), 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
