"""兼容旧导航命令及批次辅助函数入口。"""

from src.config.snapshot import effective_config_text
from src.generation.resume import is_route_complete, required_route_outputs
from src.simulation.navmesh import bake_scene_navmesh, navmesh_cache_matches


def __getattr__(name):
    """按需提供旧批次函数身份，避免 CLI 导入时启动仿真依赖。"""
    if name == "run_batch":
        from src.generation.batch import run_batch
        return run_batch
    raise AttributeError(name)


def main(argv=None):
    """委托规范命令行入口，保持旧调用签名。"""
    from scripts.navigation.validate_navigation import main as execute_command
    return execute_command(argv)


if __name__ == '__main__':
    main()
