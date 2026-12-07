"""离线动态避障候选生成的回归测试。"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from src.obstacles.pedestrians.collision import _capsule_clearance_series  # noqa: E402
from src.navigation.pedestrian_detour import _candidate_states, _make_lateral_detour, plan_avoidance  # noqa: E402


class PlanningTests(unittest.TestCase):
    """用精确同步代理胶囊检测验证共享轨迹的多人避障。"""

    def test_single_head_on_driver_gets_collision_free_late_detour(self):
        """对一名反向行人，在基线碰撞前指定距离完成差速横向避让。"""
        times = np.arange(0.0, 16.0, 0.025)
        baseline = np.column_stack((times * 1.0, np.zeros(len(times)),
                                    np.zeros(len(times)), np.ones(len(times)),
                                    np.zeros(len(times))))
        capsules = np.zeros((401, 1, 7), dtype=np.float32)
        ped_times = np.arange(401, dtype=np.float64) * 0.04
        capsules[:, 0, 0] = 10.0 - ped_times
        capsules[:, 0, 2] = 0.0
        capsules[:, 0, 3] = capsules[:, 0, 0]
        capsules[:, 0, 5] = 0.0
        capsules[:, 0, 6] = 0.35
        capsules[:, 0, 1] = -0.3
        capsules[:, 0, 4] = 0.3
        tracks = [{"time_begin_s": 0.0, "fps": 25.0, "capsules": capsules,
                   "root_xz": np.column_stack((10.0 - ped_times,
                                                np.zeros(len(ped_times))))}]
        result = plan_avoidance(baseline, times, tracks, np.array([[0.0, 0.0],
                                  [16.0, 0.0]]), None, 0.27, seed=12,
                                  completion_range=(1.0, 1.5), lateral_offsets=(0.8, 1.2),
                                  episode_end_s=16.0, control_dt=0.1)
        baseline_series, base_hit = _capsule_clearance_series(
            baseline, times, capsules, 25.0, 0.0, 0.27)
        self.assertIsNotNone(base_hit)
        self.assertFalse(result["collision"])
        self.assertGreaterEqual(result["minimum_clearance_m"], 0.0)
        self.assertTrue(1.0 <= result["completion_distance_m"] <= 1.5)
        self.assertEqual(len(result["states"]), len(result["timestamps"]))

    def test_corner_detour_has_no_reverse_jump_or_yaw_spike(self):
        """急转角附近的横移绕行不得让候选轨迹突然反向或跳转。"""
        route = np.array([[0.0, 0.0], [8.0, 0.0], [8.0, 8.0]])
        times = np.arange(0.0, 16.0, 0.1)
        x = np.minimum(times, 8.0)
        z = np.maximum(times - 8.0, 0.0)
        yaw = np.where(times < 8.0, 0.0, np.pi / 2.0)
        baseline = np.column_stack((x, z, yaw, np.ones(len(times)),
                                    np.zeros(len(times))))
        states, _, _ = _candidate_states(
            baseline, times, route, [7.0], [1.0], 0.8, 16.0)
        displacement = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1)
        angular_rate = np.abs(np.diff(np.unwrap(states[:, 2]))) / 0.1
        self.assertLess(float(displacement.max()), 0.25)
        self.assertLessEqual(float(angular_rate.max()), 1.25)

    def test_lateral_detour_reaches_both_crossings_on_parameterized_clock(self):
        """多人偏移经差速参数化后仍按路线站位通过每个交会点。"""
        times = np.arange(0.0, 24.0, 0.1)
        baseline = np.column_stack((times, np.zeros(len(times)),
                                    np.full(len(times), -np.pi / 2), np.ones(len(times)),
                                    np.zeros(len(times))))
        route = np.array([[0.0, 0.0], [24.0, 0.0]])
        states, candidate_times, stations = _make_lateral_detour(
            baseline, times, route, [8.0, 17.0], [1.0, -1.0], 0.9,
            approach_m=4.5, clear_m=1.5, return_m=4.0,
            control_dt=0.1, max_speed_mps=1.2, max_yaw_rate_radps=1.2)
        self.assertAlmostEqual(candidate_times[0], 0.0)
        self.assertGreater(candidate_times[-1], 0.0)
        self.assertTrue(np.all(np.diff(candidate_times) > 0.0))
        complete_index = int(np.argmin(abs(stations - 8.0)))
        self.assertAlmostEqual(float(stations[complete_index]), 8.0, delta=0.15)
        self.assertGreaterEqual(float(np.linalg.norm(
            states[complete_index, :2] - baseline[np.argmin(abs(times - 8.0)), :2])), 0.8)
        self.assertTrue(np.isfinite(states).all())

    def test_lateral_detour_preserves_baseline_yaw_and_rate_limits(self):
        """直线路线的避障侧移保留基线朝向，离散角速度不超过差速上限。"""
        times = np.arange(0.0, 20.0, 0.1)
        baseline = np.column_stack((times, np.zeros(len(times)),
                                    np.full(len(times), -np.pi / 2), np.ones(len(times)),
                                    np.zeros(len(times))))
        states, candidate_times, _ = _make_lateral_detour(
            baseline, times, np.array([[0.0, 0.0], [20.0, 0.0]]),
            [10.0], [1.0], 0.8, approach_m=5.0, clear_m=2.0,
            return_m=5.0, control_dt=0.1, max_speed_mps=1.2,
            max_yaw_rate_radps=1.2)
        rates = np.abs(np.diff(np.unwrap(states[:, 2]))) / np.diff(candidate_times)
        self.assertLessEqual(float(rates.max(initial=0.0)), 1.25)
        self.assertAlmostEqual(float(states[0, 2]), -np.pi / 2, places=6)
        self.assertAlmostEqual(float(states[-1, 2]), -np.pi / 2, places=1)

    def test_lateral_detour_output_obeys_discrete_speed_and_yaw_rate_limits(self):
        """候选轨迹最终输出状态必须满足差速器逐帧速度和角速度上限。"""
        times = np.arange(0.0, 18.0, 0.1)
        baseline = np.column_stack((times, np.zeros(len(times)),
                                    np.full(len(times), -np.pi / 2),
                                    np.ones(len(times)), np.zeros(len(times))))
        states, output_times, _ = _make_lateral_detour(
            baseline, times, np.array([[0.0, 0.0], [18.0, 0.0]]),
            [9.0], [1.0], 1.4, approach_m=2.0, clear_m=2.0,
            return_m=2.0, control_dt=0.1, max_speed_mps=1.2,
            max_yaw_rate_radps=1.2)
        dt = np.diff(output_times)
        speed = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1) / dt
        yaw_rate = np.abs(np.diff(np.unwrap(states[:, 2]))) / dt
        self.assertLessEqual(float(speed.max()), 1.2 + 1e-6)
        self.assertLessEqual(float(yaw_rate.max()), 1.2 + 1e-6)

    def test_lateral_detour_keeps_final_yaw_stable_through_terminal_stop(self):
        """末端停车保持段不得因位置导数噪声产生 yaw 跳变。"""
        moving_times = np.arange(0.0, 10.0, 0.1)
        stop_times = np.arange(10.0, 12.0, 0.1)
        times = np.r_[moving_times, stop_times]
        x = np.r_[moving_times, np.full(len(stop_times), 9.9)]
        baseline = np.column_stack((x, np.zeros(len(times)),
                                    np.full(len(times), -np.pi / 2),
                                    np.r_[np.ones(len(moving_times)), np.zeros(len(stop_times))],
                                    np.zeros(len(times))))
        states, candidate_times, _ = _make_lateral_detour(
            baseline, times, np.array([[0.0, 0.0], [9.9, 0.0]]),
            [5.0], [1.0], 0.7, approach_m=3.0, clear_m=1.0,
            return_m=3.0, control_dt=0.1, max_speed_mps=1.2,
            max_yaw_rate_radps=1.2)
        yaw_rate = np.abs(np.diff(np.unwrap(states[:, 2])) / np.diff(candidate_times))
        self.assertLessEqual(float(yaw_rate.max()), 1.25)


if __name__ == "__main__":
    unittest.main()
