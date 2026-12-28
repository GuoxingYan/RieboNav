"""曲线运动原语、运动学约束、批次动作排程与语义标签回归测试。"""
import math
import unittest
from unittest.mock import patch

import numpy as np

from src.navigation.motion_primitives import (ACTION_TYPES, assign_batch_actions,
                                   motion_smoothness, remap_motion_events,
                                   rich_action_fallbacks,
                                   classify_trajectory_tags, generate_curve_action,
                                   smooth_clothoid_polyline, time_parameterize_path)
from src.navigation.planner import (_build_operation_frames, _maximum_discrete_curvature,
                          _connect_segments, _merge_forward_operations,
                          _path_endpoint_tangent, _path_length, rich_action_scales,
                          _sample_action_segment, _try_tangent_connector, build_motion, build_rich_motion,
                          prepend_scheduled_in_place_rotation, smooth_obstacle_detour,
                          _polyline_clear_of_obstacles, _smooth_navmesh_connector)


class MotionPrimitivesTest(unittest.TestCase):
    """验证丰富运动生成器的几何连续性和输出约束。"""

    class OpenNavMesh:
        """提供可控的平面可行区，用于隔离测试切向连接几何。"""

        def snap_point(self, point):
            """在测试平面中将输入点原样视为 NavMesh 投影结果。"""
            return np.asarray(point, dtype=np.float64)

        def get_island(self, point):
            """将测试中的所有点视为同一连通岛。"""
            return 0

        def is_navigable(self, point, margin):
            """允许测试候选连接经过的所有点。"""
            return True

    def test_rich_action_scales_never_reduce_turn_radius_below_minimum(self):
        """rich 模板缩放不得把阿克曼曲线半径降到车辆最小转弯半径以下。"""
        scales = rich_action_scales({"minimum_turn_radius_m": 0.4,
                                     "actions": {"curve_radius_m": 1.2}})
        self.assertTrue(all(1.2 * scale >= 0.4 for scale in scales))
        self.assertAlmostEqual(scales[-1], 1.0 / 3.0)

    def test_junction_search_uses_configured_attempts_until_a_rolling_turn(self):
        """同一尺度前三条都需停车时继续尝试，找到连续候选即停止，不能超出配置预算。"""
        finder = self.OpenNavMesh()
        finder.num_islands = 1
        path = np.array([[0., 0., 0.], [0., 0., -1.]])
        config = {
            "navigation": {"seed": 17, "min_island_area_m2": 1.},
            "motion": {"min_generated_route_length_m": 0.5, "max_generated_route_length_m": 2.,
                       "linear_speed_mps": 1., "angular_speed_radps": 1.2, "fps": 10,
                       "max_acceleration_mps2": 1., "max_deceleration_mps2": 1.5,
                       "actions": {"curve_radius_m": 0.4}, "minimum_turn_radius_m": 0.3},
            "generation": {"composition_mode": "single"},
        }
        direct = time_parameterize_path(path, config)
        stopped = [(path[0], -0.01, 0.)] + [(p, yaw, t + 0.1) for p, yaw, t in direct]
        candidates = [(path, stopped, [])] * 3 + [(path, direct, [])]
        for budget, attempts, stops in ((2, 2, 1), (5, 4, 0)):
            config["generation"]["action_attempts_per_scale"] = budget
            with self.subTest(budget=budget), \
                    patch.object(finder, "island_area", create=True, return_value=10.), \
                    patch("src.navigation.planner._sample_action_segment",
                          return_value=[{"points": path, "reverse": False}]), \
                    patch("src.navigation.planner._build_operation_frames", side_effect=candidates):
                _, _, frames, diagnostics = build_rich_motion(finder, config)
                self.assertEqual(diagnostics["attempts"], attempts)
                self.assertEqual(motion_smoothness(frames, 10)["in_place_turn_count"], stops)

    def test_curve_cannot_collapse_onto_navmesh_boundary(self):
        """模拟曲线靠墙时中间点被吸到边缘，不能把压扁的折线当成可行弧线。"""
        finder = self.OpenNavMesh()
        cfg = {"motion": {"actions": {"curve_radius_m": 0.4}}, "navigation": {}}
        curve = np.array([[0., 0., 0.], [0.05, 0., 0.], [0.10, 0., 0.]])

        def project(point):
            """让三个点中的中点偏离原模板 8 cm。"""
            return point + [0., 0., 0.08] if np.isclose(point[0], 0.05) else point

        with patch("src.navigation.planner.generate_curve_action", return_value=curve), \
                patch.object(finder, "snap_point", side_effect=project), \
                patch.object(finder, "get_random_navigable_point", create=True,
                             return_value=np.zeros(3)):
            with self.assertRaisesRegex(RuntimeError, "NavMesh"):
                _sample_action_segment(finder, "s_curve", np.random.default_rng(4), 0,
                                       1., None, cfg)

    def test_near_boundary_reorients_whole_curve_without_bending_it(self):
        """小角度旋转能避让墙面时，保留采集起点、曲线长度及原始转弯半径。"""
        finder = self.OpenNavMesh()
        cfg = {"motion": {"actions": {"curve_radius_m": 0.4}}, "navigation": {}}
        arc = generate_curve_action(np.zeros(3), 0., "tangent_curve", 0.4, math.radians(70))
        wall = arc[:, 0].max() - 0.02

        def project(point):
            """模拟正 X 一侧墙壁对 NavMesh 猜测点的水平截断。"""
            return np.array([min(point[0], wall), point[1], point[2]])

        with patch.object(finder, "snap_point", side_effect=project), \
                patch.object(finder, "get_random_navigable_point", create=True,
                             return_value=np.zeros(3)), \
                patch("numpy.random.uniform", return_value=0.):
            segment, = _sample_action_segment(finder, "tangent_curve", np.random, 0,
                                              1., None, cfg)
        candidate = segment["points"]
        np.testing.assert_allclose(candidate[0], arc[0])
        self.assertLessEqual(candidate[:, 0].max(), wall + 1e-6)
        self.assertAlmostEqual(_path_length(candidate), _path_length(arc), places=5)
        self.assertLessEqual(_maximum_discrete_curvature(candidate), 1 / 0.4 + 0.01)

    def test_rich_action_fallbacks_keep_curved_motion_and_remove_dead_end(self):
        """场景缺少盲端时，fallback 保留原定曲线动作并尝试可行 rich 曲线。"""
        alternatives = rich_action_fallbacks(["tangent_curve", "dead_end_reverse"])
        self.assertTrue(alternatives)
        self.assertTrue(all("dead_end_reverse" not in plan for plan in alternatives))
        self.assertTrue(all(set(plan) & {"s_curve", "tangent_curve", "arc_u_turn"}
                            for plan in alternatives))
        self.assertNotIn(["tangent_curve", "dead_end_reverse"], alternatives)

    def test_batch_schedule_is_reproducible_and_balanced(self):
        """验证默认批次约七成复合样本且专题动作类别均衡。"""
        plans = [assign_batch_actions(17, 50, index) for index in range(50)]
        self.assertEqual(plans, [assign_batch_actions(17, 50, index) for index in range(50)])
        composite = sum(plan["composition"] == "composite" for plan in plans)
        self.assertEqual(composite, 35)
        singles = [plan["actions"][0] for plan in plans if plan["composition"] == "single"]
        self.assertEqual(set(singles), set(ACTION_TYPES))
        self.assertLessEqual(max(singles.count(action) for action in ACTION_TYPES)
                             - min(singles.count(action) for action in ACTION_TYPES), 1)

    def test_s_curve_returns_to_initial_heading_with_curvature_reversal(self):
        """验证 S 弯前后切向一致且曲率确实改变符号。"""
        points = generate_curve_action([0, 0, 0], 0.0, "s_curve", 4.0,
                                       math.radians(55), 0.025)
        course = np.unwrap(np.arctan2(np.diff(points[:, 2]), np.diff(points[:, 0])))
        course_change = np.diff(course)
        self.assertGreater(np.count_nonzero(course_change > 1e-5), 10)
        self.assertGreater(np.count_nonzero(course_change < -1e-5), 10)
        self.assertLess(abs(float(course[-1] - course[0])), math.radians(2.0))

    def test_u_turn_has_large_heading_change_and_finite_geometry(self):
        """验证弧线掉头形成有限轨迹并实现近 180 度航向变化。"""
        points = generate_curve_action([1, 2, 3], 0.3, "arc_u_turn", 3.0,
                                       math.pi, 0.025)
        course = np.unwrap(np.arctan2(np.diff(points[:, 2]), np.diff(points[:, 0])))
        self.assertTrue(np.isfinite(points).all())
        self.assertAlmostEqual(abs(float(course[-1] - course[0])), math.pi, delta=0.02)

    def test_clothoid_smoothing_respects_radius_and_heading_continuity(self):
        """验证直角折线路径被圆滑且离散曲率不超过指定上限。"""
        points = smooth_clothoid_polyline(
            [[0, 0, 0], [10, 0, 0], [10, 0, -10]], 2.0, 0.02)
        delta = np.diff(points[:, [0, 2]], axis=0)
        courses = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        ds = np.linalg.norm(delta, axis=1)
        curvature = np.abs(np.diff(courses)) / ((ds[:-1] + ds[1:]) / 2)
        self.assertGreater(len(points), 4)
        self.assertLessEqual(float(curvature.max()), 1.0 / 2.0 + 0.08)
        self.assertTrue(np.allclose(points[0], [0, 0, 0]))
        self.assertTrue(np.allclose(points[-1], [10, 0, -10]))

    def test_tangent_connector_matches_both_endpoints_and_radius(self):
        """验证可行 NavMesh 连接能匹配两端切线并满足最小转弯半径。"""
        start = np.array([0.0, 0.0, 0.0])
        end = np.array([10.0, 0.0, 10.0])
        start_stub = start + np.array([0.75, 0.0, 0.0])
        end_stub = end - np.array([0.0, 0.0, 0.75])
        config = {"motion": {"curve_sample_spacing_m": 0.05,
                             "minimum_turn_radius_m": 0.3},
                  "navigation": {"camera_trajectory_buffer_m": 0.0}}
        with patch("src.navigation.planner._shortest_path",
                   return_value=np.asarray([start_stub, end_stub])):
            connector = _try_tangent_connector(
                self.OpenNavMesh(), start, end, np.array([1.0, 0.0]),
                np.array([0.0, 1.0]), 0, None, config)

        self.assertIsNotNone(connector)
        start_tangent = _path_endpoint_tangent(connector, at_end=False)
        end_tangent = _path_endpoint_tangent(connector, at_end=True)
        self.assertGreater(float(np.dot(start_tangent, [1.0, 0.0])), 0.99)
        self.assertGreater(float(np.dot(end_tangent, [0.0, 1.0])), 0.99)
        self.assertLessEqual(_maximum_discrete_curvature(connector),
                             1.0 / 0.3 + 0.08)

    def test_merged_curve_and_tangent_extension_keep_moving_at_joint(self):
        """验证弧线接直线后共用速度规划，不在接口人为停车。"""
        curve = generate_curve_action([0, 0, 0], 0.0, "tangent_curve", 2.0,
                                      math.radians(50), 0.025)
        tangent = _path_endpoint_tangent(curve, at_end=True)
        extension = np.repeat(curve[-1][None, :], 21, axis=0)
        extension[:, 0] += np.linspace(0.0, tangent[0] * 5.0, len(extension))
        extension[:, 2] += np.linspace(0.0, tangent[1] * 5.0, len(extension))
        event_distance = _path_length(curve)
        operation = _merge_forward_operations(
            {"points": curve, "reverse": False,
             "events": [{"type": "tangent_curve", "start_distance_m": 0.0,
                         "end_distance_m": event_distance}]},
            extension)
        config = {"motion": {
            "model": "differential_drive", "minimum_turn_radius_m": 0.3,
            "linear_speed_mps": 3.0, "angular_speed_radps": 1.2,
            "max_lateral_acceleration_mps2": 1.0,
            "max_acceleration_mps2": 1.0, "max_deceleration_mps2": 1.5,
            "curve_sample_spacing_m": 0.05, "fps": 10,
        }}

        _, frames, events = _build_operation_frames([operation], config)
        self.assertEqual(len(events), 1)
        positions = np.asarray([frame[0] for frame in frames])
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 10.0
        event_end = events[0]["end_frame"]
        self.assertGreater(float(speeds[max(0, event_end - 1)]), 0.05)
        self.assertGreater(float(speeds[min(len(speeds) - 1, event_end)]), 0.05)

    def test_segment_connection_uses_tangent_merge_when_available(self):
        """验证规划器采纳可行切向连接并合并两侧动作事件。"""
        previous_points = np.asarray([[-5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        following_points = np.asarray([[10.0, 0.0, 10.0],
                                       [10.0, 0.0, 15.0]])
        start_stub = np.asarray([0.75, 0.0, 0.0])
        end_stub = np.asarray([10.0, 0.0, 9.25])
        config = {"motion": {
            "model": "differential_drive", "minimum_turn_radius_m": 0.3,
            "linear_speed_mps": 3.0, "angular_speed_radps": 1.2,
            "max_lateral_acceleration_mps2": 1.0,
            "max_acceleration_mps2": 1.0, "max_deceleration_mps2": 1.5,
            "curve_sample_spacing_m": 0.05, "fps": 10,
            "min_generated_route_length_m": 1.0,
            "max_generated_route_length_m": 100.0,
            "actions": {"tangent_connector_probability": 1.0,
                        "route_extension_attempts": 1}},
            "navigation": {"camera_trajectory_buffer_m": 0.0}}
        groups = [[{"points": previous_points, "reverse": False,
                    "events": [{"type": "first", "start_distance_m": 0.0,
                                "end_distance_m": 5.0}]}],
                  [{"points": following_points, "reverse": False,
                    "events": [{"type": "second", "start_distance_m": 0.0,
                                "end_distance_m": 5.0}]}]]
        with (patch("src.navigation.planner._shortest_path",
                    return_value=np.asarray([start_stub, end_stub])),
              patch("src.navigation.planner.load_camera_trajectory", return_value=None)):
            operations = _connect_segments(
                self.OpenNavMesh(), groups, np.random.default_rng(1), 0, config)

        self.assertEqual(len(operations), 1)
        self.assertEqual(operations[0]["tangent_connector_count"], 1)
        self.assertEqual([event["type"] for event in operations[0]["events"]],
                         ["first", "second"])
        _, frames, events = _build_operation_frames(operations, config)
        self.assertEqual([event["type"] for event in events], ["first", "second"])
        positions = np.asarray([frame[0] for frame in frames])
        speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) * 10.0
        first_end = events[0]["end_frame"]
        self.assertGreater(float(speeds[first_end]), 0.05)

    def test_tangent_connector_rejects_non_navigable_candidate(self):
        """验证 NavMesh 不可行时切向连接返回失败以供调用方回退。"""
        class BlockedNavMesh(self.OpenNavMesh):
            """拒绝所有候选点，模拟狭窄或被障碍截断的区域。"""

            def is_navigable(self, point, margin):
                """声明候选切线引导段不在可行区域内。"""
                return False

        result = _try_tangent_connector(
            BlockedNavMesh(), np.array([0.0, 0.0, 0.0]),
            np.array([4.0, 0.0, 4.0]), np.array([1.0, 0.0]),
            np.array([0.0, 1.0]), 0, None,
            {"motion": {"curve_sample_spacing_m": 0.05,
                        "minimum_turn_radius_m": 0.3},
             "navigation": {"camera_trajectory_buffer_m": 0.0}})
        self.assertIsNone(result)

    def test_ackermann_rejects_curve_tighter_than_minimum_radius(self):
        """验证 Ackermann 底盘拒绝小于配置最小转弯半径的轨迹。"""
        points = generate_curve_action([0, 0, 0], 0.0, "tangent_curve", 0.7,
                                       math.radians(50), 0.02)
        config = {"motion": {
            "model": "ackermann", "minimum_turn_radius_m": 1.0,
            "linear_speed_mps": 3.0, "angular_speed_radps": 1.2,
            "max_lateral_acceleration_mps2": 1.0,
            "max_acceleration_mps2": 1.0, "max_deceleration_mps2": 1.5,
            "curve_sample_spacing_m": 0.05, "fps": 10,
        }}
        with self.assertRaisesRegex(RuntimeError, "Ackermann"):
            time_parameterize_path(points, config)

    def test_time_parameterization_checks_discrete_angular_speed(self):
        """验证固定 FPS 输出帧的角速度不会因采样误差超过配置上限。"""
        points = generate_curve_action([0, 0, 0], 0.0, "tangent_curve", 0.3,
                                       math.radians(70), 0.02)
        config = {"motion": {
            "model": "differential_drive", "minimum_turn_radius_m": 0.3,
            "linear_speed_mps": 3.0, "angular_speed_radps": 1.2,
            "max_lateral_acceleration_mps2": 1.0,
            "max_acceleration_mps2": 1.0, "max_deceleration_mps2": 1.5,
            "curve_sample_spacing_m": 0.05, "fps": 10,
        }}
        frames = time_parameterize_path(points, config)
        yaws = np.unwrap(np.asarray([frame[1] for frame in frames]))
        speeds = np.linalg.norm(np.diff(
            np.asarray([frame[0] for frame in frames]), axis=0), axis=1) / 0.1
        self.assertLessEqual(float(np.abs(np.diff(yaws)).max() / 0.1), 1.2 + 1e-8)
        self.assertLessEqual(float(speeds.max()), 3.0 + 1e-8)

    def test_curve_speed_is_local_and_limits_include_start_and_stop(self):
        """短弯限速不拖慢远处直道，不同帧率下实际速度和加减速均受限。"""
        line = [[0., 0., 0.], [16., 0., 0.], [16., 0., -4.]]
        path = smooth_clothoid_polyline(line, 0.45, 0.02)
        for fps in (10, 30):
            with self.subTest(fps=fps):
                config = {"motion": {
                    "linear_speed_mps": 1.5, "angular_speed_radps": 1.2, "fps": fps,
                    "max_acceleration_mps2": 1., "max_deceleration_mps2": 1.5,
                    "max_angular_acceleration_radps2": 1.8}}
                frames = time_parameterize_path(path, config)
                stats = motion_smoothness(frames, fps)
                self.assertGreater(stats["peak_speed_mps"], 1.45)
                self.assertLessEqual(stats["peak_speed_mps"], 1.5 + 1e-7)
                self.assertLessEqual(stats["peak_acceleration_mps2"], 1. + 1e-7)
                self.assertLessEqual(stats["peak_deceleration_mps2"], 1.5 + 1e-7)
                self.assertLessEqual(stats["peak_angular_speed_radps"], 1.2 + 1e-7)
                self.assertLessEqual(stats["peak_angular_acceleration_radps2"], 1.8 + 1e-7)
                np.testing.assert_allclose(np.diff([f[2] for f in frames]), 1. / fps)
                np.testing.assert_allclose([frames[0][0], frames[-1][0]], path[[0, -1]])

    def test_cruise_softens_start_and_braking_without_slowing_the_whole_route(self):
        """用不同帧率实测起步和制动的冲击，直路仍应达到巡航速度。"""
        for fps in (10, 30):
            with self.subTest(fps=fps):
                config = {"motion": {
                    "linear_speed_mps": 1., "angular_speed_radps": 1.2, "fps": fps,
                    "max_acceleration_mps2": 1., "max_deceleration_mps2": 1.5}}
                frames = time_parameterize_path([[0., 0., 0.], [0., 0., -12.]], config)
                positions = np.array([frame[0] for frame in frames])
                speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) * fps
                jerk = np.diff(np.r_[0., speed, 0.], n=2) * fps**2
                self.assertLess(np.max(np.abs(jerk)), 2.1)
                self.assertGreater(np.max(speed), 0.99)
                self.assertLess(frames[-1][2], 15.)

    def test_half_turn_and_subcentimeter_motion_share_one_frame_clock(self):
        """半圈排程后角度不跳变，短于采样间隔的位移仍能精确到达终点。"""
        config = {"motion": {
            "linear_speed_mps": 1., "angular_speed_radps": 1.2, "fps": 10,
            "max_acceleration_mps2": 1., "max_deceleration_mps2": 1.5},
            "generation": {"in_place_rotation_angles_deg": [180.]}}
        frames = time_parameterize_path([[0, 0, 0], [0, 0, -0.003]], config)
        result = prepend_scheduled_in_place_rotation(frames, config)
        np.testing.assert_allclose(result[-1][0], [0, 0, -0.003])
        np.testing.assert_allclose(np.diff([f[2] for f in result]), 0.1)
        self.assertLessEqual(abs(np.diff([f[1] for f in result])).max(), 0.12 + 1e-8)
        self.assertAlmostEqual(abs(result[0][1] - result[-1][1]), math.pi)

    def test_replanned_return_keeps_one_pause_and_drives_backward(self):
        """绕障曲线逆序返回时只在尽头停留一次，事件要覆盖真实倒车区间。"""
        outbound = smooth_clothoid_polyline([[0, 0, 0], [4, 0, 0], [4, 0, -4]], 0.8, 0.04)
        points = np.vstack((outbound, outbound[-2::-1]))
        config = {"motion": {
            "linear_speed_mps": 1., "angular_speed_radps": 1.2, "fps": 10,
            "max_acceleration_mps2": 1., "max_deceleration_mps2": 1.5,
            "actions": {"dead_end_pause_s": 0.5}}}
        events = []
        frames = build_motion(self.OpenNavMesh(), points, config,
                              reverse_span=(len(outbound) - 1, len(points) - 1),
                              reverse_events=events)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "dead_end_reverse")
        self.assertEqual(events[0]["end_frame"], len(frames) - 1)
        start = events[0]["start_frame"]
        xz = np.asarray([f[0] for f in frames])[:, [0, 2]]
        yaw = np.asarray([f[1] for f in frames])
        v = np.diff(xz, axis=0)
        axis = -np.column_stack((np.sin(yaw[:-1]), np.cos(yaw[:-1])))
        signed = (v * axis).sum(axis=1)
        self.assertTrue((signed[:start - 5] > 0.).all())
        np.testing.assert_allclose(signed[start - 5:start], 0.)
        self.assertTrue((signed[start:] < 0.).all())
        np.testing.assert_allclose(xz[0], xz[-1])

    def test_detour_borrows_straight_distance_for_both_junctions(self):
        """原路的 5 cm 采样不能限制圆角长度，弯道仍须保持障碍净距。"""
        x = np.linspace(-6., 6., 241)
        line = np.column_stack((x, x * 0, x * 0))
        detour = np.vstack((line[:61], [-0.6, 0., 1.6], [0.6, 0., 1.6], line[-61:]))
        cfg = {"navigation": {}, "motion": {
            "generation_profile": "rich", "linear_speed_mps": 1., "fps": 10,
            "angular_speed_radps": 1.2, "minimum_turn_radius_m": 0.3,
            "max_acceleration_mps2": 1., "max_deceleration_mps2": 1.5}}
        wall = [[0., 0., 0., 1.3]]
        finder = self.OpenNavMesh()
        smooth = smooth_obstacle_detour(finder, line, detour, wall, cfg)
        frames = build_motion(finder, smooth, cfg)
        self.assertEqual(motion_smoothness(frames, 10)["in_place_turn_count"], 0)
        self.assertTrue(_polyline_clear_of_obstacles([frame[0] for frame in frames], wall))
        np.testing.assert_allclose(smooth[[0, -1]], line[[0, -1]])

    def test_adjacent_corners_share_the_short_middle_segment(self):
        """前一个大圆角不能挤掉第二个可行圆角，短公共段应分配给两处转向。"""
        points = np.array([[0., 0., 0.], [3., 0., 0.], [3., 0., 2.1], [6., 0., 2.1]])
        cfg = {"navigation": {}, "motion": {
            "linear_speed_mps": 1., "minimum_turn_radius_m": 0.3,
            "curve_sample_spacing_m": 0.05}}
        smooth = _smooth_navmesh_connector(self.OpenNavMesh(), points, cfg, simplify=False)
        segments = np.diff(smooth[:, [0, 2]], axis=0)
        course = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0]))
        self.assertLess(abs(np.diff(course)).max(), math.radians(12.))
        self.assertLess(_maximum_discrete_curvature(smooth), 1 / 0.3 + 0.05)
        np.testing.assert_allclose(smooth[[0, -1]], points[[0, -1]])

    def test_tight_junction_shortens_only_curvature_ramps(self):
        """27.5 cm 的短接缝可缩短缓和段，仍要保留设定半径、端点和转向连续性。"""
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1.27, 0., .05], [2.3, 0., 1.8]])
        cfg = {"navigation": {}, "motion": {
            "linear_speed_mps": 1., "minimum_turn_radius_m": 0.3,
            "curve_sample_spacing_m": 0.05}}
        smooth = _smooth_navmesh_connector(self.OpenNavMesh(), points, cfg, simplify=False)
        legs = np.diff(smooth[:, [0, 2]], axis=0)
        course = np.unwrap(np.arctan2(legs[:, 1], legs[:, 0]))
        self.assertLess(abs(np.diff(course)).max(), math.radians(12.))
        self.assertLess(_maximum_discrete_curvature(smooth), 1 / 0.3 + 0.05)
        np.testing.assert_allclose(smooth[[0, -1]], points[[0, -1]])

    def test_event_remap_checks_both_geometry_and_heading(self):
        """绕行多出的帧应平移尾段标签，改写的中段和相反朝向都不能复用标签。"""
        original = [(np.array([float(i), 0., 0.]), -math.pi / 2, i) for i in range(7)]
        events = [{"type": "tangent_curve", "start_frame": i, "end_frame": i + 2}
                  for i in (0, 2, 4)]
        detour = original[:3] + [(np.array([float(i), 0., 1.]), -math.pi / 2, i + 1)
                                 for i in range(2, 5)] + original[4:]
        updated = remap_motion_events(original, detour, events)
        self.assertEqual([(e["start_frame"], e["end_frame"]) for e in updated],
                         [(0, 2), (6, 8)])
        reversed_yaw = [(p, yaw + math.pi, t) for p, yaw, t in original]
        self.assertEqual(remap_motion_events(original, reversed_yaw, events), [])

    def test_trajectory_tags_follow_existing_angle_thresholds(self):
        """验证轨迹级弧线标签按事件累计转向角阈值归类。"""
        frames = [(np.array([float(index), 0.0, 0.0]),
                   math.radians(60.0) * index / 10.0, index * 0.1)
                  for index in range(11)]
        tags = classify_trajectory_tags(
            frames, [{"type": "tangent_curve", "start_frame": 0, "end_frame": 10}])
        self.assertEqual(tags, ["curved_trajectory_moderate"])
        s_curve = generate_curve_action([0, 0, 0], 0.0, "s_curve", 4.0,
                                        math.radians(55), 0.1)
        delta = np.diff(s_curve[:, [0, 2]], axis=0)
        course = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        s_yaws = np.arctan2(-np.cos(course), -np.sin(course))
        s_frames = [(point, float(yaw), index * 0.1)
                    for index, (point, yaw) in enumerate(zip(s_curve[:-1], s_yaws))]
        s_frames.append((s_curve[-1], float(s_yaws[-1]), len(s_frames) * 0.1))
        s_tags = classify_trajectory_tags(
            s_frames, [{"type": "s_curve", "start_frame": 0,
                        "end_frame": len(s_frames) - 1}])
        self.assertIn("curved_trajectory_major", s_tags)


if __name__ == "__main__":
    unittest.main()
