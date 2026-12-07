"""验证续跑判断和配置快照的业务边界及旧入口兼容性。"""

import subprocess
import sys
import unittest


class GenerationResumeBoundariesTest(unittest.TestCase):
    """覆盖纯业务模块的依赖边界和兼容入口。"""

    def test_pure_modules_do_not_import_simulator(self):
        """独立导入续跑和配置快照时无需加载 Habitat 或 Magnum。"""
        code = (
            "import sys; import src.generation.resume; import src.config.snapshot; "
            "assert 'habitat_sim' not in sys.modules; "
            "assert 'magnum' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_legacy_batch_exports_same_functions(self):
        """旧批次入口和新业务模块应共享同一组函数。"""
        from src import batch
        from src.config import snapshot
        from src.generation import resume

        self.assertIs(batch.required_route_outputs, resume.required_route_outputs)
        self.assertIs(batch.is_route_complete, resume.is_route_complete)
        self.assertIs(batch.effective_config_text, snapshot.effective_config_text)

    def test_pedestrian_legacy_exports_share_canonical_functions(self):
        """旧行人模块和新障碍物能力应共享同一实现。"""
        from src import dynamic_pedestrian_collision, dynamic_pedestrians
        from src.obstacles.pedestrians import collision, driver

        self.assertIs(dynamic_pedestrians.load_driver, driver.load_driver)
        self.assertIs(dynamic_pedestrians.minimum_capsule_clearance,
                      collision.minimum_capsule_clearance)
        self.assertIs(dynamic_pedestrian_collision.minimum_capsule_clearance,
                      collision.minimum_capsule_clearance)


if __name__ == "__main__":
    unittest.main()
