"""验证 NavMesh 烘焙参数、缓存记录及旧规划入口保持一致。"""

import unittest

from src.navigation.planner import navmesh_agent_radius
from src.simulation.navmesh import (build_navmesh_settings,
                                    navmesh_cache_matches,
                                    navmesh_cache_settings)


class FakeNavMeshSettings:
    """记录 NavMesh 默认值与参数赋值，隔离 Habitat 原生对象。"""

    def __init__(self):
        """初始化与 Habitat 默认值相似的可检查属性。"""
        self.cell_size = 0.1
        self.cell_height = 0.2
        self.agent_radius = 0.3
        self.agent_height = 1.0
        self.agent_max_climb = 0.4
        self.agent_max_slope = 45.0
        self.edge_max_error = 0.7

    def set_defaults(self):
        """模拟 Habitat 的默认值初始化接口。"""


class FakeHabitatApi:
    """提供可注入的 NavMesh 设置构造器。"""

    NavMeshSettings = FakeNavMeshSettings


class NavmeshSettingsTest(unittest.TestCase):
    """检查 CLI 和单路线流程共用的 NavMesh 参数契约。"""

    def setUp(self):
        """准备一组覆盖所有烘焙字段的配置。"""
        self.config = {
            "cell_size_m": 0.05,
            "cell_height_m": 0.04,
            "agent_width_m": 0.8,
            "obstacle_clearance_m": 0.1,
            "agent_height_m": 1.4,
            "max_climb_m": 0.18,
            "max_slope_deg": 32.0,
            "edge_max_error_m": 0.03,
        }

    def test_cache_settings_preserve_existing_metadata_schema(self):
        """缓存记录仍保留原字段并使用机体半宽加净距计算半径。"""
        self.assertEqual(navmesh_cache_settings(self.config), {
            "cell_size_m": 0.05,
            "cell_height_m": 0.04,
            "agent_width_m": 0.8,
            "agent_height_m": 1.4,
            "agent_radius_m": 0.5,
            "obstacle_clearance_m": 0.1,
            "max_climb_m": 0.18,
            "max_slope_deg": 32.0,
            "edge_max_error_m": 0.03,
        })

    def test_cache_match_checks_all_fields_and_tolerates_roundoff(self):
        """缓存兼容判断比较全部字段并保留原有浮点容差。"""
        cached = navmesh_cache_settings(self.config)
        requested = dict(cached)
        requested["agent_radius_m"] += 5e-10
        self.assertTrue(navmesh_cache_matches(cached, requested))
        requested["max_slope_deg"] += 1e-6
        self.assertFalse(navmesh_cache_matches(cached, requested))
        del requested["cell_size_m"]
        self.assertFalse(navmesh_cache_matches(cached, requested))

    def test_settings_builder_applies_all_fields_and_keeps_default_edge_error(self):
        """烘焙设置完整映射配置且零 edge 误差仍使用 Habitat 默认值。"""
        self.config["edge_max_error_m"] = 0.0
        settings = build_navmesh_settings(self.config, FakeHabitatApi)
        self.assertEqual(settings.cell_size, 0.05)
        self.assertEqual(settings.cell_height, 0.04)
        self.assertEqual(settings.agent_radius, 0.5)
        self.assertEqual(settings.agent_height, 1.4)
        self.assertEqual(settings.agent_max_climb, 0.18)
        self.assertEqual(settings.agent_max_slope, 32.0)
        self.assertEqual(settings.edge_max_error, 0.7)

    def test_legacy_planning_radius_exports_same_validation(self):
        """规划旧入口继续导出相同的半径计算逻辑。"""
        self.assertEqual(navmesh_agent_radius(self.config), 0.5)
        with self.assertRaisesRegex(ValueError, "agent_width_m"):
            navmesh_agent_radius({**self.config, "agent_width_m": 0.0})


if __name__ == "__main__":
    unittest.main()
