"""检查规范能力包的导入方向与根目录兼容层边界。"""

import ast
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ArchitectureContractsTest(unittest.TestCase):
    """防止业务包反向引用脚本或根目录兼容实现。"""

    def test_business_modules_do_not_import_scripts(self):
        """正式业务实现不应从命令行脚本获取算法。"""
        for path in (ROOT / "src").rglob("*.py"):
            if path.parent == ROOT / "src":
                continue
            with self.subTest(path=path):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                imports = [node.module for node in ast.walk(tree)
                           if isinstance(node, ast.ImportFrom)]
                self.assertFalse(any(name == "scripts" or name.startswith("scripts.")
                                     for name in imports if name))

    def test_cli_import_does_not_load_simulator(self):
        """仅导入旧 CLI 时不应触发 Habitat 运行时。"""
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys; import src.cli; assert 'habitat_sim' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
