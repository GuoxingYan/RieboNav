"""验证命令行入口从仓库外调用时可以解析参数。"""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CommandEntrypointsTest(unittest.TestCase):
    """检查正式脚本入口的帮助和非法参数返回码。"""

    def test_navigation_entrypoint_from_external_cwd(self):
        """导航脚本从仓库外启动时能显示帮助并拒绝未知参数。"""
        path = ROOT / "scripts/navigation/validate_navigation.py"
        for argument, expected in (("--help", 0), ("--unknown-option", 2)):
            result = subprocess.run([sys.executable, str(path), argument],
                                     cwd="/tmp", capture_output=True, text=True)
            self.assertEqual(result.returncode, expected, result.stderr)

    def test_pedestrian_batch_entrypoint_from_external_cwd(self):
        """行人批次脚本从仓库外启动时能显示帮助。"""
        path = ROOT / "scripts/obstacles/run_pedestrian_crossing_batch.py"
        result = subprocess.run([sys.executable, str(path), "--help"],
                                cwd="/tmp", capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
