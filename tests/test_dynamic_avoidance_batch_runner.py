"""批量案例整案重采样策略的回归测试。"""

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.obstacles.run_pedestrian_crossing_batch import _next_retry_args  # noqa: E402


class RunnerRetryTests(unittest.TestCase):
    """验证失败案例重试时种子单调推进且遵守重试上限。"""

    def test_retry_args_advance_seed_and_attempt_until_limit(self):
        """重试配置递增种子，耗尽预算后停止而不启动新尝试。"""
        args = argparse.Namespace(seed=100, maximum_case_resamples=2, count=3)
        retry = _next_retry_args(args, route_seed=107, resample_index=1)
        self.assertEqual(retry.seed, 108)
        self.assertEqual(retry.count, 3)
        self.assertIsNone(_next_retry_args(args, route_seed=108, resample_index=2))


if __name__ == "__main__":
    unittest.main()
