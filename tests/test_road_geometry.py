"""用可控平面路网检查几何路口、相机先验和行进方向的判定。"""
import unittest

import numpy as np
from scipy.spatial import cKDTree

from src.vln.boundaries import align_junction, boundary_evidence, forward_clearance
from src.vln.roads import RoadGrid, Site, branch_name, find_sites
from src.vln.routes import junction_paths


def rectangle(x0, z0, x1, z1):
    """用两个三角形表达一块可通行面。"""
    points = np.array([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]])
    return points[[[0, 1, 2], [0, 2, 3]]]


def scan(triangles, cameras=None):
    """从人工路面自动找路口，不提供任何路口坐标或图像。"""
    if cameras is None:
        cameras = np.indices((41, 41)).reshape(2, -1).T - 20
    return find_sites(RoadGrid(np.vstack(triangles)), cKDTree(cameras), 1.5)


def tee_with_walls(degrees=0):
    """给出可任意旋转的开敞路口，初始左臂比真实墙线多偏向空地 30°。"""
    grid = RoadGrid(rectangle(-13, -13, 13, 13))
    z, x = np.indices(grid.distance.shape) * grid.resolution
    angle = np.deg2rad(degrees)
    sine, cosine = np.sin(angle), np.cos(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    x, z = np.moveaxis((np.stack([x, z], axis=-1) + grid.base) @ rotation, -1, 0)
    wall = ((x < -1.6) & (np.abs(z) >= 1.8)) | (x > 1.8)
    grid.attach_obstacles(wall)
    directions = np.array([[0., 1.], [-np.sqrt(.75), .5], [0., -1.]])
    site = Site(np.zeros(2), directions @ rotation.T, 6.5, 0.)
    cameras = cKDTree(np.indices((29, 29)).reshape(2, -1).T - 14)
    return grid, site, cameras


class RoadGeometryTests(unittest.TestCase):
    """验证分支必须来自持续分离的真实可通行区域。"""

    def test_tee_and_crossroads(self):
        """丁字路口应有三个方向，十字路口应多一个方向。"""
        for x0, count in [(0, 3), (-16, 4)]:
            with self.subTest(branches=count):
                sites = scan([rectangle(-1.6, -15, 1.6, 15), rectangle(x0, -1.6, 16, 1.6)])
                hub = sites['junction'][0]
                self.assertEqual(len(hub.directions), count)
                self.assertLess(np.linalg.norm(hub.center), 0.8)

    def test_no_phantom_junctions(self):
        """空地、只有两条腿的直角弯和短凹口不应误判为路口。"""
        for area in [[rectangle(-15, -15, 15, 15)],
                     [rectangle(-2, -15, 2, 2), rectangle(0, -2, 15, 2)],
                     [rectangle(-2, -15, 2, 15), rectangle(2, -1, 4, 1)]]:
            self.assertFalse(scan(area)['junction'])

    def test_corridor_and_camera_distance(self):
        """中心线在道路中间，远处的采集点不得让路线通过。"""
        road = [rectangle(-1.8, -12, 1.8, 12)]
        lane = scan(road)['corridor'][0]
        self.assertAlmostEqual(lane.center[0], 0, delta=0.15)
        self.assertLess(abs(lane.directions[0, 0]), 0.04)
        self.assertFalse(scan(road, [[9, 0]])['corridor'])

    def test_camera_trace_is_not_a_road(self):
        """在广场内采集的十字形轨迹不能制造出虚构的岔路。"""
        points = np.arange(-12, 13)
        line = np.column_stack((points, points * 0))
        self.assertFalse(scan([rectangle(-16, -16, 16, 16)],
                              np.vstack([line, line[:, ::-1]]))['junction'])

    def test_relative_left(self):
        """Habitat 在负 Z 方向行驶时，负 X 是左边，反向行驶需交换左右。"""
        self.assertEqual(branch_name([0, -1], [-1, 0]), 'left')
        self.assertEqual(branch_name([0, 1], [-1, 0]), 'right')
        self.assertEqual(branch_name([1, 0], [1, 0]), 'straight')
        self.assertIsNone(branch_name([1, 0], [-1, 0]))

    def test_direction_uses_measured_edges(self):
        """可通行扇区朝向空地时，转后应沿侧墙走，且边界方向能从实测点复算。"""
        grid, site, cameras = tee_with_walls()
        aligned = align_junction(grid, site, cameras, 1.5)
        self.assertGreater(np.dot(aligned.directions[1], [-1, 0]), np.cos(np.deg2rad(5)))
        paths = {t["choice"]: t for _, t in junction_paths(grid, aligned, 0)}
        evidence = boundary_evidence(grid, paths["left"])
        self.assertEqual(len(evidence), 3)
        for branch in evidence:
            edges = [edge for edge in branch["edges"] if edge["supports_axis"]]
            self.assertTrue(edges)
            for edge in edges:
                self.assertGreaterEqual(edge["span_m"], 1.75)
                self.assertLess(edge["angle_error_deg"], 5)
                self.assertAlmostEqual(edge["span_m"], (edge["samples"] - 1) * .25)

    def test_unsubstantiated_directions_are_rejected(self):
        """仅靠导航面和采集点推测的斜向出口或无边界的空地不能作为训练路口。"""
        grid, site, cameras = tee_with_walls()
        _, task = next(junction_paths(grid, site, 0))
        with self.assertRaises(ValueError):
            boundary_evidence(grid, task)
        grid.attach_obstacles(np.zeros_like(grid.distance, dtype=bool))
        with self.assertRaisesRegex(ValueError, "边界"):
            align_junction(grid, site, cameras, 1.5)

    def test_rotation_follows_the_scene(self):
        """把整个路口旋转后，校正方向应跟随障碍转动，不能吸附到世界坐标轴。"""
        grid, site, cameras = tee_with_walls(31)
        aligned = align_junction(grid, site, cameras, 1.5)
        a = np.deg2rad(31)
        expected = [-np.cos(a), -np.sin(a)]
        self.assertGreater(aligned.directions[1] @ expected, np.cos(np.deg2rad(5)))
        _, task = next(junction_paths(grid, aligned, 0))
        self.assertEqual(task["choice"], "left")
        self.assertEqual(len(boundary_evidence(grid, task)), 3)

    def test_gaps_do_not_add_up_to_a_wall(self):
        """两侧都由间隔障碍组成时，不能靠累加短段长度假定存在连续墙线。"""
        grid, site, _ = tee_with_walls()
        _, x = np.indices(grid.distance.shape) * grid.resolution
        x += grid.base[0]
        grid.attach_obstacles(grid.obstacles & ((x > -2) | (np.mod(x, 1.5) < 1.15)))
        aligned = Site(site.center, np.array([[0., 1.], [-1., 0.], [0., -1.]]), 6.5, 0.)
        _, task = next(junction_paths(grid, aligned, 0))
        with self.assertRaisesRegex(ValueError, "连续障碍段"):
            boundary_evidence(grid, task)

    def test_clearance_after_stopping(self):
        """停车位置在导航面内仍需排除贴墙死角，关闭前方延伸应使同一出口失效。"""
        grid, site, _ = tee_with_walls()
        straight = Site(site.center, np.array([[0., 1.], [-1., 0.], [0., -1.]]), 6.5, 0.)
        _, task = next(junction_paths(grid, straight, 0))
        self.assertEqual(len(boundary_evidence(grid, task)), 3)
        _, x = np.indices(grid.distance.shape) * grid.resolution
        grid.attach_obstacles(grid.obstacles | (x + grid.base[0] < -7.4))
        self.assertLess(forward_clearance(grid, [-6.5, 0], [-1., 0]), 1.5)
        with self.assertRaisesRegex(ValueError, "延伸"):
            boundary_evidence(grid, task)
