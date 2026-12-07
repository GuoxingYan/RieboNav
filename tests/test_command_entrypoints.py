"""验证新旧命令行入口在仓库外的参数契约。"""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CommandEntrypointsTest(unittest.TestCase):
    """检查已迁移脚本的帮助与非法参数返回码。"""

    def test_navigation_entrypoints_from_external_cwd(self):
        """新旧导航脚本从仓库外启动时具有相同帮助和解析错误。"""
        paths = (ROOT / "scripts/navigation/validate_navigation.py",
                 ROOT / "scripts/validate_navigation.py")
        for argument, expected in (("--help", 0), ("--unknown-option", 2)):
            outputs = [subprocess.run([sys.executable, str(path), argument],
                                      cwd="/tmp", capture_output=True, text=True)
                       for path in paths]
            self.assertTrue(all(result.returncode == expected for result in outputs))
            self.assertEqual(outputs[0].stdout, outputs[1].stdout)

    def test_crossing_entrypoints_from_external_cwd(self):
        """行人交会新旧路径可从仓库外显示相同参数说明。"""
        paths = (ROOT / "scripts/obstacles/run_pedestrian_crossing_batch.py",
                 ROOT / "scripts/run_dynamic_avoidance_batch.py")
        outputs = [subprocess.run([sys.executable, str(path), "--help"],
                                  cwd="/tmp", capture_output=True, text=True)
                   for path in paths]
        self.assertTrue(all(result.returncode == 0 for result in outputs),
                        [result.stderr for result in outputs])
        self.assertEqual(outputs[0].stdout, outputs[1].stdout)


if __name__ == "__main__":
    unittest.main()
