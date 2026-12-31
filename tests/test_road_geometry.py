"""用可控平面路网检查几何路口、相机先验和行进方向的判定。"""
import unittest

import numpy as np
from scipy.spatial import cKDTree

from src.vln.boundaries import align_junction, boundary_evidence, forward_clearance, front_barrier
from src.vln.roads import RoadGrid, Site, branch_name, find_sites
from src.vln.routes import Demonstration, junction_paths, plan_groups, valid_approaches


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


def oblique_tee(degrees):
    """用真实三角面拼接斜交丁字路，从碰撞边界独立校验侧路方向。"""
    radians = np.deg2rad(degrees)
    side = np.array([-np.sin(radians), -np.cos(radians)])
    normal = np.array([side[1], -side[0]])
    wing = rectangle(0, -1.35, 13, 1.35).astype(float)
    wing[:, :, [0, 2]] = wing[:, :, [0, 2]] @ np.stack([side, normal])
    grid = RoadGrid(np.vstack([rectangle(-1.35, -14, 1.35, 14), wing]))
    z, x = np.indices(grid.distance.shape) * grid.resolution
    points = np.stack([x, z], axis=-1) + grid.base
    opening = (points @ side >= 0) & (abs(points @ normal) < 1.85)
    grid.attach_obstacles((abs(points[:, :, 0]) > 1.85) & ~opening, .525)
    cameras = cKDTree(np.indices((31, 31)).reshape(2, -1).T - 15)
    return grid, cameras, side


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

    def test_nonorthogonal_intersection(self):
        """真实支路与主路斜交时，转向应沿支路侧墙，不能强行转成直角。"""
        for degrees in (65., 115.):
            with self.subTest(degrees=degrees):
                grid, cameras, direction = oblique_tee(degrees)
                initial = find_sites(grid, cameras, 1.5, kinds=["junction"])["junction"][0]
                aligned = align_junction(grid, initial, cameras, 1.5)
                self.assertGreater((aligned.directions @ direction).max(), np.cos(np.deg2rad(4)))
                index = int(aligned.directions[:, 1].argmax())
                paths = {t["choice"]: t for _, t in junction_paths(grid, aligned, index)}
                self.assertEqual(set(paths), {"left", "straight"})
                self.assertEqual(len(boundary_evidence(grid, paths["left"])), 3)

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

    def test_near_wall_only_permits_outbound_start(self):
        """短臂虽有 1.5 米余量，正前方整墙仍使它只能作为来向，保留左右对照。"""
        grid, site, _ = tee_with_walls()
        straight = Site(site.center, np.array([[0., 1.], [-1., 0.], [0., -1.]]), 6.5, 0.)
        z, x = np.indices(grid.distance.shape) * grid.resolution
        x, z = x + grid.base[0], z + grid.base[1]
        _, task = next(junction_paths(grid, straight, 0))
        self.assertEqual(valid_approaches(boundary_evidence(grid, task)), [0, 1, 2])
        grid.attach_obstacles(grid.obstacles | (np.abs(x + 8.8 + .1*z) < .095))
        evidence = boundary_evidence(grid, task)
        self.assertGreater(evidence[1]["extra_clear_m"], 1.5)
        barrier = evidence[1]["front_barrier"]
        self.assertAlmostEqual(barrier["distance_m"], 2.3, delta=.2)
        self.assertGreaterEqual(barrier["coverage"], .75)
        self.assertEqual(valid_approaches(evidence), [1])
        choices = {t["choice"] for _, t in junction_paths(grid, straight, 1)}
        self.assertEqual(choices, {"left", "right"})
        grid.attach_obstacles(grid.obstacles | (z > 8.8))
        self.assertEqual(valid_approaches(boundary_evidence(grid, task)), [])

    def test_front_barrier_ignores_side_walls_and_pillars(self):
        """两侧平行墙或可绕开的立柱都不能单独证明前方整条路封闭。"""
        grid = RoadGrid(rectangle(-6, -6, 6, 6))
        z, x = np.indices(grid.distance.shape) * grid.resolution
        x, z = x + grid.base[0], z + grid.base[1]
        for mask in (np.abs(x) > .85, (abs(x) < .5) & (abs(z - 2.5) < .25), z > 3.25):
            grid.attach_obstacles(mask)
            self.assertIsNone(front_barrier(grid, [0, 0], [0., 1.]))

    def test_shorter_pass_does_not_count_entrances_as_sites(self):
        """原始入口零被筛掉后，短路补查仍须保留该地点，且不重复规划同一路口。"""
        grid, site, cameras = tee_with_walls()
        prior = {"positions": grid.vertices, "tree": cameras}
        config = {"navigation": {"sample_attempts": 3},
                  "road_vln": {"junction_count": 2, "corridor_count": 0}}
        task = {"site_id": "junction_00", "type": "junction", "approach": 1, "center": [0, 0]}
        demo = Demonstration(np.empty((0, 3)), [], task, {}, np.empty(0))
        accepted, rejected = plan_groups(
            grid, {"junction": [site], "corridor": []}, None, 0, config, prior, previous=[[demo]])
        self.assertEqual(accepted, [[demo]])
        self.assertEqual(rejected, [])
