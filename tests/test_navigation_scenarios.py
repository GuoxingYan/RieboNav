# 中文说明：验证导航场景选择、窄路分类、门洞通行判断和障碍几何尺寸解析。
"""验证导航场景选择、门洞通行判断和 GLB 几何尺寸解析。"""

import json
import struct
import unittest
from unittest.mock import patch
import numpy as np
import tempfile
from pathlib import Path

from src.obstacles.scenarios import (choose_scenario, gate_is_passable,
                                     merge_scenario_tag, narrow_passage_result_tag)
from src.obstacles.asset_geometry import glb_vertical_bounds, scaled_asset_transform, obj_vertical_bounds
from src.navigation.avoidance import plan_around_obstacles
from src.navigation.edge_follow import _edge_candidates
from src.obstacles.orchestration import build_edge_follow_scenario
from src.obstacles.placement import (scenario_obstacles,
                                    vary_scenario_placement_candidate,
                                    _obj_material_libraries_exist)
from src.obstacles.orchestration.static_scenarios import build_obstacle_scenario
from src.navigation.planner import _polyline_clear_of_obstacles


class NavigationScenarioTest(unittest.TestCase):
    """覆盖新增场景配置中可独立验证的确定性逻辑。"""

    def test_weighted_scenario_choice_is_seed_reproducible(self):
        """相同种子与权重必须得到相同场景选择。"""
        options = {"obstacle_goal_bypass": 1, "narrow_passage_detour": 2,
                   "edge_follow": 3, "near_obstacle_avoid": 4}
        self.assertEqual(choose_scenario(options, 43), choose_scenario(options, 43))

    def test_scenario_tags_are_added_only_after_success(self):
        """失败或未触发的场景不加场景标签，成功标签顺序稳定。"""
        self.assertEqual(merge_scenario_tag(["straight_forward"],
                                            "near_obstacle_avoid", False),
                         ["straight_forward"])
        tags = merge_scenario_tag(["near_obstacle_avoid", "straight_forward"],
                                  "near_obstacle_avoid", True)
        self.assertEqual(tags, ["straight_forward", "near_obstacle_avoid"])
        self.assertEqual(merge_scenario_tag([], "stair_up_down", True),
                         ["stair_up_down"])
        bypass_tags = merge_scenario_tag(["straight_forward"],
                                         "narrow_passage_bypass", True)
        self.assertEqual(bypass_tags,
                         ["straight_forward", "narrow_passage_bypass"])

    def test_narrow_passage_detour_uses_bypass_result_tag(self):
        """规划期窄门绕行结果必须使用 narrow_passage_bypass 标签。"""
        self.assertEqual(narrow_passage_result_tag([
            {"passage_classification": "bypass"}]), "narrow_passage_bypass")
        self.assertEqual(narrow_passage_result_tag([
            {"passage_classification": "passable"}]), "narrow_passage_detour")

    def test_gate_requires_agent_width_and_clearance(self):
        """门洞只有宽于代理宽度与安全净距总和才可通行。"""
        self.assertTrue(gate_is_passable(1.2, 0.6, 0.2))
        self.assertFalse(gate_is_passable(0.99, 0.6, 0.2))
        self.assertFalse(gate_is_passable(-0.1, 0.6, 0.2))

    def test_glb_vertical_bounds_and_ground_alignment_scale(self):
        """GLB 顶点范围用于把资产缩放到最小高度并将底面置零。"""
        payload = {"asset": {"version": "2.0"}, "accessors": [
            {"componentType": 5126, "type": "VEC3", "count": 2,
             "min": [-1, -0.2, -1], "max": [1, 0.2, 1]}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}]}
        encoded = json.dumps(payload).encode("utf-8")
        encoded += b" " * ((4 - len(encoded) % 4) % 4)
        glb = (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(encoded))
               + struct.pack("<I4s", len(encoded), b"JSON") + encoded)
        low, high = glb_vertical_bounds(glb)
        self.assertAlmostEqual(low, -0.2)
        self.assertAlmostEqual(high, 0.2)
        transform = scaled_asset_transform(low, high, 0.41)
        self.assertAlmostEqual(transform["scale"], 1.025)
        self.assertAlmostEqual(transform["translation_y"], 0.205)

    def test_obj_vertical_bounds_convert_centimeters_to_meters(self):
        """OBJ 顶点按声明的厘米单位换算，保持 Y-up 的实际高度。"""
        bounds, minimum, maximum = obj_vertical_bounds(
            "v 0 0 0\nv 10 100 20\n", 0.01)
        self.assertEqual(bounds, (0.0, 1.0))
        np.testing.assert_allclose(minimum, [0., 0., 0.])
        np.testing.assert_allclose(maximum, [0.1, 1., 0.2])

    def test_obj_asset_sampling_uses_y_up_candidates_and_meter_units(self):
        """资产随机池只包含实际高度合格的 Y-up OBJ，并按厘米换算 footprint。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "short.obj").write_text("v 0 0 0\nv 1 20 1\n", encoding="utf-8")
            (root / "broken-material.obj").write_text(
                "mtllib absent.mtl\nv -50 0 -20\nv 50 100 20\n",
                encoding="utf-8")
            (root / "valid.obj").write_text("v -50 0 -20\nv 50 100 20\n",
                                            encoding="utf-8")
            config = {"navigation_scenarios": {
                "asset_directory": directory, "asset_format": "obj",
                "asset_units_to_meters": 0.01, "trigger_distance_m": 2.0,
            }}
            item = scenario_obstacles("obstacle_goal_bypass",
                [[0., 0., 0.], [0., 0., 10.]], config, 5)[0]
        self.assertTrue(item["asset_path"].endswith("valid.obj"))
        expected_scale = 0.35 / (np.sqrt(1.16) / 2.0)
        self.assertAlmostEqual(item["asset_transform"]["height_m"], expected_scale)
        self.assertAlmostEqual(item["radius_m"], 0.35)

    def test_narrow_passage_creates_two_lateral_obstacles(self):
        """窄通道场景沿路线两侧创建一对障碍代理。"""
        points = [[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]]
        obstacles = scenario_obstacles(
            "narrow_passage_detour", points,
            {"navmesh": {"agent_width_m": 0.75},
             "navigation_scenarios": {"passage_classification": "bypass",
                                      "trigger_distance_m": 2.0}}, 11)
        self.assertEqual(len(obstacles), 2)
        self.assertEqual(obstacles[0]["passage_classification"], "bypass")
        self.assertGreaterEqual(obstacles[0]["actual_passage_clear_width_m"], 0.45)
        self.assertLess(obstacles[0]["actual_passage_clear_width_m"], 1.25)
        self.assertTrue(all(item["triggered"] for item in obstacles))

    def test_narrow_passage_samples_passable_and_detour_width_bands(self):
        """窄路门洞按本体宽度分别采样通行和绕行区间。"""
        route = [[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]]
        base = {"navmesh": {"agent_width_m": 0.75},
                "navigation_scenarios": {"trigger_distance_m": 2.0,
                                          "passage_classification": "bypass"}}
        detour = scenario_obstacles("narrow_passage_detour", route, base, 3)
        base["navigation_scenarios"]["passage_classification"] = "passable"
        passable = scenario_obstacles("narrow_passage_detour", route, base, 3)
        self.assertEqual(detour[0]["passage_classification"], "bypass")
        self.assertEqual(passable[0]["passage_classification"], "passable")
        self.assertGreaterEqual(detour[0]["actual_passage_clear_width_m"], 0.45)
        self.assertLess(detour[0]["actual_passage_clear_width_m"], 1.25)
        self.assertGreaterEqual(passable[0]["actual_passage_clear_width_m"], 1.25)
        self.assertLess(passable[0]["actual_passage_clear_width_m"], 2.75)

    def test_placement_candidate_varies_route_position_deterministically(self):
        """障碍布局重试应改变路线里程位置且相同 seed 可复现。"""
        base = {"navigation_scenarios": {
            "placement_fraction": 0.55,
            "goal_obstacle_fraction": 0.85,
            "near_obstacle_fraction": 0.45,
            "near_obstacle_lateral_offset_m": 0.8,
        }}
        first = vary_scenario_placement_candidate(
            base, "narrow_passage_detour", 101)
        repeat = vary_scenario_placement_candidate(
            base, "narrow_passage_detour", 101)
        second = vary_scenario_placement_candidate(
            base, "narrow_passage_detour", 202)
        self.assertEqual(first, repeat)
        self.assertNotEqual(first["navigation_scenarios"]["placement_fraction"],
                            second["navigation_scenarios"]["placement_fraction"])
        for item in (first, second):
            self.assertGreaterEqual(
                item["navigation_scenarios"]["placement_fraction"], 0.25)
            self.assertLessEqual(
                item["navigation_scenarios"]["placement_fraction"], 0.75)

    def test_obj_with_missing_material_library_is_not_renderable(self):
        """资产目录中的 OBJ 引用不存在的 MTL 时应排除，避免渲染阶段断言。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.obj"
            path.write_text("mtllib absent.mtl\nv 0 0 0\n", encoding="utf-8")
            self.assertFalse(_obj_material_libraries_exist(path))

    def test_astar_failure_reports_all_corridor_width_attempts(self):
        """A* 无路时应记录每次走廊宽度和物理/平滑净距参数。"""
        route = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
        obstacles = [{"center": [0.0, 0.0, 5.0], "radius_m": 0.35,
                      "triggered": True}]
        config = {"navmesh": {"agent_width_m": 0.75},
                  "navigation_scenarios": {
                      "safety_margin_m": 0.25,
                      "trajectory_smoothing_margin_m": 0.0,
                      "grid_resolution_m": 0.15,
                      "corridor_width_m": 4.0,
                      "max_search_cells": 1000,
                  }}

        def no_route(*_args):
            """模拟所有走廊宽度下 A* 都无法连接的局部场景。"""
            return None

        with self.assertRaises(RuntimeError) as raised:
            build_obstacle_scenario(None, route, obstacles, config, no_route)
        details = raised.exception.diagnostics
        self.assertEqual(details["stage"], "astar")
        self.assertEqual([item["corridor_width_m"]
                          for item in details["corridor_attempts"]], [4.0, 6.0, 8.0])
        self.assertTrue(all(not item["route_found"]
                            for item in details["corridor_attempts"]))
        self.assertAlmostEqual(details["physical_clearance_m"], 0.625)
        self.assertEqual(details["smoothing_margin_m"], 0.0)

    def test_astar_uses_physical_clearance_without_inventing_smoothing_margin(self):
        """零曲线预留时 A* 仍须保留机器人半宽和障碍安全余量。"""
        route = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
        obstacle = {"center": [0.0, 0.0, 5.0], "radius_m": 0.35,
                    "triggered": True}
        config = {"navmesh": {"agent_width_m": 0.75},
                  "navigation_scenarios": {
                      "safety_margin_m": 0.25,
                      "trajectory_smoothing_margin_m": 0.0,
                      "grid_resolution_m": 0.15,
                      "corridor_width_m": 4.0,
                      "max_search_cells": 1000,
                  }}
        observed = {}

        def safe_route(_pathfinder, start, goal, obstacle_values,
                       blocked_radius, *_args):
            """记录 A* 实际硬净距参数并返回绕开代理的完整局部路线。"""
            observed["obstacle_values"] = obstacle_values
            observed["blocked_radius"] = blocked_radius
            return np.asarray([start, [1.2, 0.0, 5.0], goal], dtype=np.float32)

        result, _ = build_obstacle_scenario(
            None, route, [obstacle], config, safe_route)
        self.assertGreaterEqual(len(result), 3)
        self.assertAlmostEqual(observed["obstacle_values"][0][3], 0.35)
        self.assertAlmostEqual(observed["blocked_radius"], 0.625)

    def test_smoothing_safety_uses_segments_not_only_curve_samples(self):
        """曲线线段穿过障碍安全圆时应拒绝平滑候选。"""
        candidate = np.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        obstacle = [[0.0, 0.0, 0.0, 0.5]]
        self.assertFalse(_polyline_clear_of_obstacles(candidate, obstacle))
        self.assertTrue(_polyline_clear_of_obstacles(
            np.asarray([[-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), obstacle))

    def test_goal_obstacle_uses_cumulative_route_fraction(self):
        """目标前障碍按累计行程百分比布置而非端点直线插值。"""
        points = [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [2.0, 0.0, 2.0]]
        obstacle = scenario_obstacles(
            "obstacle_goal_bypass", points,
            {"navigation_scenarios": {"goal_obstacle_fraction": 0.75,
                                      "trigger_distance_m": 2.0}}, 2)[0]
        self.assertAlmostEqual(obstacle["center"][0], 1.0)
        self.assertAlmostEqual(obstacle["center"][2], 2.0)

    def test_near_obstacle_stays_off_route_inside_trigger_range(self):
        """近障碍场景把物体放在路线侧方且处于主动避让阈值内。"""
        points = [[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]]
        obstacle = scenario_obstacles(
            "near_obstacle_avoid", points,
            {"navigation_scenarios": {"near_obstacle_fraction": 0.5,
                                      "near_obstacle_lateral_offset_m": 0.8,
                                      "trigger_distance_m": 1.0}}, 5)[0]
        self.assertAlmostEqual(obstacle["route_distance_m"], 0.8)
        self.assertTrue(obstacle["triggered"])

    def test_wide_gate_does_not_trigger_detour(self):
        """间隙足以通过本体与两侧净距时不触发重规划。"""
        points = [[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]]
        config = {"navmesh": {"agent_width_m": 0.5},
                  "navigation_scenarios": {"passage_classification": "passable",
                      "safety_margin_m": 0.1}}
        from src.navigation.avoidance import plan_around_obstacles

        class NeverCalledPathfinder:
            """可证明可通过门洞不触发 A* 的测试替身。"""

            def fail(self, *args, **kwargs):
                raise AssertionError("宽门洞不应调用规划器")

            get_bounds = fail
            snap_point = fail
            is_navigable = fail

        obstacles = scenario_obstacles("narrow_passage_detour", points, config, 7)
        route, descriptors = plan_around_obstacles(
            NeverCalledPathfinder(), points, obstacles, config)
        self.assertEqual(route.shape, (2, 3))
        self.assertTrue(all(not item["triggered"] for item in descriptors))

    def test_single_obstacle_is_routed_around_with_clearance(self):
        """触发行进路线上的单物体时，局部规划绕行并保留远端路线。"""
        import numpy as np

        class FlatPathfinder:
            """提供无限平坦可通行地面的轻量 NavMesh 替身。"""

            def get_bounds(self):
                return np.array([[-5.0, 0.0, -5.0], [5.0, 0.0, 5.0]])

            def snap_point(self, point):
                return np.asarray(point, dtype=np.float32)

            def is_navigable(self, point, *args):
                return True

        points = np.array([[0.0, 0.0, -2.0], [0.0, 0.0, 2.0]])
        config = {"navmesh": {"agent_width_m": 0.4},
                  "navigation_scenarios": {"proxy_radius_m": 0.2,
                      "safety_margin_m": 0.1, "grid_resolution_m": 0.1,
                      "trajectory_smoothing_margin_m": 0.1,
                      "corridor_width_m": 2.0, "detour_approach_m": 0.7,
                      "max_search_cells": 10000}}
        obstacles = scenario_obstacles("obstacle_goal_bypass", points, config, 4)
        route, descriptors = plan_around_obstacles(
            FlatPathfinder(), points, obstacles, config)
        self.assertGreater(len(route), 2)
        center = np.asarray(descriptors[0]["center"])[[0, 2]]
        distance = np.linalg.norm(route[:, [0, 2]] - center, axis=1).min()
        self.assertGreaterEqual(distance, descriptors[0]["planning_clearance_radius_m"] - 0.02)

    def test_edge_selection_checks_both_directions_and_route_budget(self):
        """反向给出边界时仍按起终点选取子段，无法满足长度时拒绝候选。"""
        points = np.array([[0., 0., 0.], [10., 0., 0.]])
        boundary = np.array([[9., 0., 1.], [5., 0., 1.], [1., 0., 1.]])

        def direct(_finder, first, last):
            """合成平面中以直线作为测地连接。"""
            return np.stack((first, last))

        with patch("src.navigation.edge_follow._shortest_path", side_effect=direct):
            path = next(_edge_candidates(None, points, boundary, 10., 11.))
            np.testing.assert_allclose(path[[0, -1]], points)
            np.testing.assert_allclose(path[1:-1], boundary[::-1])
            self.assertFalse(list(_edge_candidates(None, points, boundary, 0., 9.)))

    def test_edge_follow_tracks_a_consistent_boundary_offset(self):
        """沿边路线持续保持配置距离，并沿同一侧边界前进。"""
        import numpy as np

        class BoundedPathfinder:
            """模拟宽四米、长十米的三角网格矩形可行走区域。"""

            def build_navmesh_vertices(self, island):
                first = np.array([-2.0, 0.0, 0.0])
                second = np.array([2.0, 0.0, 0.0])
                third = np.array([2.0, 0.0, 10.0])
                fourth = np.array([-2.0, 0.0, 10.0])
                return np.asarray([first, second, third, first, third, fourth])

            def get_island(self, point):
                return 0

            def snap_point(self, point):
                snapped = np.asarray(point, dtype=np.float32).copy()
                snapped[0] = np.clip(snapped[0], -2.0, 2.0)
                snapped[2] = np.clip(snapped[2], 0.0, 10.0)
                return snapped

            def is_navigable(self, point, *args):
                x, _, z = point
                return abs(float(x)) <= 2.0 and 0.0 <= float(z) <= 10.0

        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
        route = build_edge_follow_scenario(BoundedPathfinder(), points,
                                 {"navigation_scenarios": {
                                     "edge_distance_m": 0.6,
                                     "edge_sample_spacing_m": 0.5}})
        self.assertGreaterEqual(len(route), 5)
        distance_to_boundary = np.minimum.reduce([
            np.abs(route[:, 0] - -2.0), np.abs(route[:, 0] - 2.0),
            np.abs(route[:, 2]), np.abs(route[:, 2] - 10.0)])
        self.assertTrue(np.allclose(distance_to_boundary, 0.6, atol=0.15))


if __name__ == "__main__":
    unittest.main()
