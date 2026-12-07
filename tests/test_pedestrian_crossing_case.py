"""验证行人交会案例失败时不修改调用方的批次参数。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.generation.cases.pedestrian_crossing import run_case


class PedestrianCrossingCaseTest(unittest.TestCase):
    """隔离 NavMesh 创建阶段验证单案例参数边界。"""

    def test_route_derived_speed_does_not_mutate_args(self):
        """重试所需派生速度只写入本次尝试的参数副本。"""
        config = {
            "navigation": {"min_route_length_m": 12.0, "max_route_length_m": 30.0},
            "scene": {"directory": "data/none"},
            "motion": {"linear_speed_mps": 0.8, "angular_speed_radps": 0.5},
        }
        args = SimpleNamespace(seed=4, maximum_route_resamples=0,
                               minimum_route_length_m=12.0, robot_speed_mps=None)
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.generation.cases.pedestrian_crossing.hs.PathFinder",
                       side_effect=RuntimeError("stop")):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    run_case(0, config, args, Path(directory), None)
        self.assertFalse(hasattr(args, "route_speed_mps"))
        self.assertFalse(hasattr(args, "route_yaw_rate_radps"))


if __name__ == "__main__":
    unittest.main()
