"""集中管理 NavMesh 参数映射、缓存元数据和 Habitat 烘焙设置。"""

import json
import math
from pathlib import Path

from src.core.geometry import navmesh_agent_radius


_NAVMESH_CACHE_KEYS = (
    "cell_size_m",
    "cell_height_m",
    "agent_width_m",
    "agent_height_m",
    "agent_radius_m",
    "obstacle_clearance_m",
    "max_climb_m",
    "max_slope_deg",
    "edge_max_error_m",
)


def navmesh_cache_settings(nav_config):
    """构建可持久化、可比较的 NavMesh 烘焙参数记录。"""
    return {
        "cell_size_m": float(nav_config["cell_size_m"]),
        "cell_height_m": float(nav_config["cell_height_m"]),
        "agent_width_m": float(nav_config["agent_width_m"]),
        "agent_height_m": float(nav_config["agent_height_m"]),
        "agent_radius_m": float(navmesh_agent_radius(nav_config)),
        "obstacle_clearance_m": float(nav_config.get("obstacle_clearance_m", 0.0)),
        "max_climb_m": float(nav_config["max_climb_m"]),
        "max_slope_deg": float(nav_config["max_slope_deg"]),
        "edge_max_error_m": float(nav_config["edge_max_error_m"]),
    }


def navmesh_cache_matches(cached, requested):
    """比较缓存和请求的全部烘焙参数，避免复用代理尺寸不符的网格。"""
    return all(
        key in cached
        and key in requested
        and math.isclose(
            float(cached[key]), float(requested[key]), rel_tol=0.0, abs_tol=1e-9
        )
        for key in _NAVMESH_CACHE_KEYS
    )


def build_navmesh_settings(nav_config, habitat_api, include_static_objects=False):
    """把项目配置映射为 Habitat NavMeshSettings，零边缘误差保留默认值。"""
    requested = navmesh_cache_settings(nav_config)
    settings = habitat_api.NavMeshSettings()
    settings.set_defaults()
    settings.cell_size = nav_config["cell_size_m"]
    settings.cell_height = nav_config["cell_height_m"]
    settings.agent_radius = requested["agent_radius_m"]
    settings.agent_height = nav_config["agent_height_m"]
    settings.agent_max_climb = nav_config["max_climb_m"]
    settings.agent_max_slope = nav_config["max_slope_deg"]
    if nav_config["edge_max_error_m"] > 0:
        settings.edge_max_error = nav_config["edge_max_error_m"]
    settings.include_static_objects = bool(include_static_objects)
    return settings


def bake_scene_navmesh(scene_dir, nav_config, habitat_api=None):
    """按配置烘焙场景 NavMesh，并在成功后写入参数缓存记录。"""
    if habitat_api is None:
        import habitat_sim as habitat_api

    scene_dir = Path(scene_dir)
    from src.simulation.scene import prepare_scene
    scene = prepare_scene(scene_dir, {"scene": {"directory": str(scene_dir)}})
    collision_mesh = scene.collision_mesh
    requested = navmesh_cache_settings(nav_config)
    settings = build_navmesh_settings(nav_config, habitat_api)
    simulator_config = habitat_api.SimulatorConfiguration()
    simulator_config.scene_id = str(collision_mesh)
    simulator_config.create_renderer = False
    simulator_config.load_semantic_mesh = False
    navmesh_path = scene_dir / "wanda.navmesh"
    with habitat_api.Simulator(habitat_api.Configuration(
            simulator_config, [habitat_api.agent.AgentConfiguration()])) as simulator:
        if not simulator.recompute_navmesh(simulator.pathfinder, settings):
            raise RuntimeError(f"NavMesh 烘焙失败: {scene_dir}")
        simulator.pathfinder.save_nav_mesh(str(navmesh_path))
    (scene_dir / "wanda.navmesh.settings.json").write_text(
        json.dumps(requested, ensure_ascii=False, indent=2), encoding="utf-8")
    return navmesh_path


__all__ = [
    "build_navmesh_settings",
    "bake_scene_navmesh",
    "navmesh_agent_radius",
    "navmesh_cache_matches",
    "navmesh_cache_settings",
]
