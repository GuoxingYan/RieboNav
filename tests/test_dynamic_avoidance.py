"""动态避障实验的连续碰撞与控制器行为测试。"""

import unittest

import numpy as np

from src.obstacles.pedestrians.experiment import fixed_episode_states
from src.obstacles.pedestrians.collision import (
    moving_circle_clearance, _capsule_clearance_series,
)
from src.navigation.controllers.dwa import (
    _lookahead_index, _predict, run_controller,
)
from scripts.rendering.render_dynamic_avoidance_camera import (_avatar_local_time, _camera_pose_for_path,
                                     _camera_agent_pose, extend_camera_states)


class DynamicAvoidanceTest(unittest.TestCase):
    """验证时间同步碰撞检测与差速局部控制行为。"""

    def test_swept_clearance_detects_crossing_between_samples(self):
        """验证两代理在单个采样区间内交叉时仍报告碰撞。"""
        clearance = moving_circle_clearance(
            np.array([[-1.0, 0.0], [1.0, 0.0]]),
            np.array([[0.0, -1.0], [0.0, 1.0]]),
            0.2,
            0.2,
        )
        self.assertLess(clearance, 0.0)

    def test_route_lookahead_uses_meters_instead_of_sample_count(self):
        """验证路线前视点按实际米制距离选择，不依赖路径采样密度。"""
        sparse = np.column_stack((np.zeros(11), np.arange(11, dtype=float)))
        dense = np.column_stack((np.zeros(101), np.arange(101, dtype=float) * 0.1))
        self.assertAlmostEqual(float(_lookahead_index(sparse, 0, 1.0)), 1.0)
        self.assertAlmostEqual(float(_lookahead_index(dense, 0, 1.0)), 10.0)

    def test_camera_cases_are_padded_to_the_same_fixed_episode_clock(self):
        """验证 A/B 相机视频共用固定总帧数，较短轨迹在终点保持。"""
        baseline = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        avoided = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0],
                            [1.0, 0.0, 0.0]])
        first = extend_camera_states(baseline, 5)
        second = extend_camera_states(avoided, 5)
        self.assertEqual(first.shape, second.shape)
        np.testing.assert_array_equal(first[-1], baseline[-1])
        np.testing.assert_array_equal(second[-1], avoided[-1])

    def test_ab_cases_share_exact_pedestrian_samples_and_episode_length(self):
        """验证 A/B 机器人长度一致且使用同一固定行人时间序列。"""
        track = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        robot_a = np.array([[0.0, 0.0, 0.0, 0.0, 0.0],
                            [0.5, 0.0, 0.0, 1.0, 0.0]])
        robot_b = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]])
        a = fixed_episode_states(robot_a, track, 1.0, -0.5, 0.5, 5)
        b = fixed_episode_states(robot_b, track, 1.0, -0.5, 0.5, 5)
        self.assertEqual(a["robot_states"].shape, b["robot_states"].shape)
        np.testing.assert_array_equal(a["pedestrian_states"], b["pedestrian_states"])
        np.testing.assert_array_equal(a["robot_states"][-1], robot_a[-1])
        np.testing.assert_array_equal(b["robot_states"][-1], robot_b[-1])

    def test_time_separated_crossing_does_not_trigger_detour(self):
        """验证只有空间轨迹相交但时间错开时，机器人保持原运动。"""
        result = run_controller(
            start=np.array([-3.0, 0.0]), goal=np.array([3.0, 0.0]),
            pedestrian_start=np.array([0.0, -3.0]),
            pedestrian_velocity=np.array([0.0, 0.8]),
            pedestrian_start_time=8.0,
            config={"dt": 0.1, "max_speed": 1.2, "max_yaw_rate": 1.2,
                    "max_yaw_accel": 1.0, "max_accel": 1.0, "max_decel": 1.5,
                    "horizon": 2.5,
                    "reaction_delay": 0.2, "robot_radius": 0.25,
                    "pedestrian_radius": 0.3, "safety_margin": 0.3,
                    "planning_robot_radius": 0.4, "trigger_clearance": 0.75,
                    "max_time": 12.0},
        )
        self.assertIsNone(result["avoidance_start_time_s"])
        self.assertFalse(result["collision"])

    def test_robot_state_respects_differential_speed_and_yaw_limits(self):
        """验证实际执行轨迹满足速度、角速度和加速度约束。"""
        result = run_controller(
            start=np.array([-3.0, 0.0]), goal=np.array([3.0, 0.0]),
            pedestrian_start=np.array([0.0, -3.0]),
            pedestrian_velocity=np.array([0.0, 0.8]),
            pedestrian_start_time=0.0,
            config={"dt": 0.1, "max_speed": 1.2, "max_yaw_rate": 1.2,
                    "max_yaw_accel": 1.0, "max_accel": 1.0, "max_decel": 1.5,
                    "horizon": 2.5,
                    "reaction_delay": 0.2, "robot_radius": 0.25,
                    "pedestrian_radius": 0.3, "safety_margin": 0.3,
                    "planning_robot_radius": 0.4, "trigger_clearance": 0.75,
                    "max_time": 12.0},
            avoid=False,
        )
        states = np.asarray(result["robot_states"])
        dt = 0.1
        speed = states[:, 3]
        yaw_rate = states[:, 4]
        self.assertLessEqual(np.max(np.abs(speed)), 1.2 + 1e-6)
        self.assertLessEqual(np.max(np.abs(yaw_rate)), 1.2 + 1e-6)
        self.assertLessEqual(np.max(np.diff(speed) / dt), 1.0 + 1e-6)
        self.assertGreaterEqual(np.min(np.diff(speed) / dt), -1.5 - 1e-6)
        self.assertLessEqual(np.max(np.diff(yaw_rate) / dt), 1.0 + 1e-6)
        self.assertGreaterEqual(np.min(np.diff(yaw_rate) / dt), -1.0 - 1e-6)

    def test_prediction_uses_the_same_differential_acceleration_limits(self):
        """验证 DWA 预测不会瞬间跳到候选速度或角速度。"""
        config = {"dt": 0.1, "horizon": 0.5, "reaction_delay": 0.2,
                  "max_speed": 1.2, "max_yaw_rate": 1.2,
                  "max_accel": 0.5, "max_decel": 1.5,
                  "max_yaw_accel": 2.0, "robot_radius": 0.25}
        states, _ = _predict(
            np.array([0.0, 0.0, 0.0, 0.0, 0.0]), (1.2, 1.2), config,
            np.array([10.0, 10.0]), np.zeros(2), 0.3)
        self.assertLessEqual(np.max(np.diff(states[:, 3]) / config["dt"]),
                             config["max_accel"] + 1e-6)
        self.assertLessEqual(np.max(np.diff(states[:, 4]) / config["dt"]),
                             config["max_yaw_accel"] + 1e-6)
        self.assertAlmostEqual(states[1, 3], 0.05, places=6)
        self.assertAlmostEqual(states[1, 4], 0.2, places=6)

    def test_negative_start_delay_maps_episode_zero_to_driver_future(self):
        """验证负起播延迟表示 episode 开始时已播放行人 driver 的后段。"""
        self.assertAlmostEqual(_avatar_local_time(0.0, -2.4), 2.4, places=6)
        self.assertAlmostEqual(_avatar_local_time(1.0, 0.5), 0.5, places=6)

    def test_camera_path_reuses_planned_robot_path_without_robot_model(self):
        """验证相机地面位置和朝向直接来自差速轨迹。"""
        state = np.array([-33.0, 5.2, 0.4, 0.8, 0.0])
        position, target = _camera_pose_for_path(
            state, ground_y=10.9, camera_height=1.5, look_ahead=4.0)
        np.testing.assert_array_equal(position, [-33.0, 12.4, 5.2])
        np.testing.assert_allclose(target, [-34.557673, 11.9, 1.515756], atol=1e-5)

    def test_camera_agent_pose_matches_pipeline_ground_pose_and_yaw(self):
        """验证渲染相机与正式导航使用同一地面代理位置及纯 yaw。"""
        state = np.array([-33.0, 5.2, 0.4, 0.8, 0.0])
        position, yaw = _camera_agent_pose(state, ground_y=10.9)
        np.testing.assert_array_equal(position, [-33.0, 10.9, 5.2])
        self.assertAlmostEqual(yaw, 0.4)

    def test_capsule_clearance_series_reports_first_collision_time(self):
        """验证逐帧胶囊净距序列和首次碰撞时刻保持同一绝对时钟。"""
        states = np.array([[0.0, 0.0, 0.0, 0.0, 0.0],
                           [1.0, 0.0, 0.0, 1.0, 0.0]])
        capsules = np.array([
            [[2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.1]],
            [[0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.1]],
        ])
        series, collision_time = _capsule_clearance_series(
            states, np.array([0.0, 1.0]), capsules, 1.0, 0.0, 0.2)
        self.assertAlmostEqual(collision_time, 0.75, places=6)
        self.assertLess(series[1], 0.0)

    def test_fixed_head_on_track_can_be_avoided_with_same_goal(self):
        """验证开阔直线上的固定迎面行人可被绕开并到达原终点。"""
        route = np.column_stack((np.zeros(81), np.linspace(0.0, 8.0, 81)))
        pedestrian = np.column_stack((np.zeros(161), np.linspace(8.0, 0.0, 161)))
        config = {"dt": 0.1, "max_speed": 1.2, "max_yaw_rate": 1.2,
                  "max_yaw_accel": 4.0, "max_accel": 1.0, "max_decel": 1.5,
                  "horizon": 3.5, "reaction_delay": 0.0,
                  "robot_radius": 0.25, "planning_robot_radius": 0.35,
                  "pedestrian_radius": 0.3, "safety_margin": 0.05,
                  "trigger_clearance": 0.5, "earliest_avoidance_time": 2.0,
                  "max_time": 20.0}
        result = run_controller(
            np.array([0.0, 0.0]), np.array([0.0, 8.0]), np.zeros(2), np.zeros(2),
            0.0, config, avoid=True, reference_path=route,
            pedestrian_track=pedestrian, pedestrian_fps=10.0)
        self.assertFalse(result["collision"])
        self.assertIsNotNone(result["avoidance_start_time_s"])
        self.assertLessEqual(np.linalg.norm(result["robot_states"][-1, :2]
                                            - np.array([0.0, 8.0])), 0.25)


if __name__ == "__main__":
    unittest.main()
