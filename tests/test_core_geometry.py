"""验证跨业务能力使用的水平轨迹净距计算。"""

import unittest

import numpy as np

from src.core.geometry import minimum_horizontal_distance


class CoreGeometryTest(unittest.TestCase):
    """保证高度不参与障碍物水平净距验收。"""

    def test_horizontal_distance_uses_xz_and_rejects_bad_positions(self):
        """选择最近的水平帧，并拒绝空轨迹及非有限坐标。"""
        positions = np.array([[0., 100., 0.], [3., 0., 4.]])
        self.assertAlmostEqual(minimum_horizontal_distance(
            positions, [3., -100., 0.]), 3.)
        with self.assertRaises(ValueError):
            minimum_horizontal_distance([], [0., 0., 0.])
        with self.assertRaises(ValueError):
            minimum_horizontal_distance([[float("nan"), 0., 0.]], [0., 0., 0.])


if __name__ == "__main__":
    unittest.main()
