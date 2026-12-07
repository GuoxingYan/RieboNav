"""根据导航命令选择烘焙、可视化刷新或批次生成。"""

from src.config import resolve_path


def execute_navigation(command, config):
    """执行已解析的命令，延迟加载对应能力及可选运行时依赖。"""
    if command.visualize_only:
        from src.visualization.refresh import refresh_visualizations
        refresh_visualizations(command, config)
        return
    command.output.mkdir(parents=True, exist_ok=True)
    if command.bake_only:
        from src.simulation.navmesh import bake_scene_navmesh
        scene_dir = command.scene_dir or resolve_path(config['scene']['directory'])
        bake_scene_navmesh(scene_dir, config['navmesh'])
        return
    from src.generation.batch import run_batch
    run_batch(command, config)
