"""验证单路线规划中的试探参数不会污染原始生效配置。"""

import unittest

from src.generation.workflow import _copy_route_config


class PipelineConfigIsolationTest(unittest.TestCase):
    """覆盖路线级配置派生时的隔离约束。"""

    def test_scenario_margin_override_does_not_mutate_input_config(self):
        """绕障重试余量属于本路线临时状态，不应改写输入配置。"""
        config = {
            "navigation_scenarios": {
                "enabled": True,
                "trajectory_smoothing_margin_m": 0.25,
                "safety_margin_m": 0.3,
            },
            "navigation": {"seed": 41},
            "output": {"mcap": True},
        }

        derived_config = _copy_route_config(config)
        derived = derived_config["navigation_scenarios"]
        derived["trajectory_smoothing_margin_m"] = 1.25

        self.assertEqual(config["navigation_scenarios"][
            "trajectory_smoothing_margin_m"], 0.25)
        self.assertEqual(derived["trajectory_smoothing_margin_m"], 1.25)
        self.assertEqual(derived["safety_margin_m"], 0.3)
        derived_config["navigation"]["seed"] = 99
        self.assertEqual(config["navigation"]["seed"], 41)


if __name__ == "__main__":
    unittest.main()
