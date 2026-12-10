"""验证续跑判断和配置快照的正式模块边界。"""

import subprocess
import sys
import unittest


class GenerationResumeBoundariesTest(unittest.TestCase):
    """覆盖纯业务模块的依赖边界和正式接口。"""

    def test_pure_modules_do_not_import_simulator(self):
        """独立导入续跑和配置快照时无需加载 Habitat 或 Magnum。"""
        code = (
            "import sys; import src.generation.resume; import src.config.snapshot; "
            "assert 'habitat_sim' not in sys.modules; "
            "assert 'magnum' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_canonical_resume_and_snapshot_interfaces(self):
        """续跑和配置快照能力通过各自正式模块直接提供。"""
        from src.config.snapshot import effective_config_text
        from src.generation import resume

        self.assertTrue(callable(resume.required_route_outputs))
        self.assertTrue(callable(resume.is_route_complete))
        self.assertTrue(callable(effective_config_text))


if __name__ == "__main__":
    unittest.main()
