"""检查规范能力包的导入方向和分层边界。"""

import ast
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ArchitectureContractsTest(unittest.TestCase):
    """防止业务包反向引用脚本或兼容实现。"""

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

    def test_business_import_does_not_load_compatibility_modules(self):
        """导入规范业务入口不应加载兼容模块。"""
        result = subprocess.run(
            [sys.executable, "-c",
             "import src.generation.commands"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((ROOT / "src" / "compat").exists())


if __name__ == "__main__":
    unittest.main()
