"""基于既有路线产物重新生成可视化输出。"""

import json

import yaml

from src.config import resolve_path


def refresh_visualizations(args, config):
    """基于已有路径数组或逐帧位姿 JSON 刷新高分辨率可视化。"""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import habitat_sim as hs
    import magnum as mn
    from PIL import Image
    from src.visualization import (topdown_plots, save_gaussian_navmesh_overlay,
                                project_navmesh_world_to_topdown_pixels,
                                render_ground_sliced_gaussian_topdown)

    scene_dir = args.scene_dir or resolve_path(config['scene']['directory'])
    stage = json.loads((scene_dir / 'wanda.stage_config.json').read_text(encoding='utf-8'))
    navmesh_path = scene_dir / 'wanda.navmesh'
    pathfinder = hs.PathFinder()
    if not pathfinder.load_nav_mesh(str(navmesh_path)):
        raise RuntimeError(f'无法载入 NavMesh: {navmesh_path}')
    scene_bounds = np.asarray(pathfinder.get_bounds(), dtype=np.float32)
    xmin, zmin = scene_bounds[0, 0], scene_bounds[0, 2]
    xmax, zmax = scene_bounds[1, 0], scene_bounds[1, 2]
    triangles_by_island = []
    for island_id in range(pathfinder.num_islands):
        triangles = np.asarray(pathfinder.build_navmesh_vertices(island_id)).reshape(-1, 3, 3)
        if len(triangles):
            triangles_by_island.append((island_id, triangles))

    output_dirs = sorted(args.output.glob('route_*'))
    if not output_dirs:
        raise RuntimeError(f'没有找到路线输出目录: {args.output}')

    for output_dir in output_dirs:
        if args.route and output_dir.name != args.route:
            continue
        path_file = output_dir / 'path.npy'
        trajectory_file = output_dir / 'trajectory.npy'
        if path_file.exists() and trajectory_file.exists():
            path = np.load(path_file)
            trajectory = np.load(trajectory_file)
            frames = [(point, 0.0, index / config['motion']['fps'])
                      for index, point in enumerate(trajectory)]
        else:
            poses_file = output_dir / 'navigation_poses.json'
            if not poses_file.is_file():
                continue
            pose_data = json.loads(poses_file.read_text(encoding='utf-8'))
            positions = np.asarray([frame['position'] for frame in pose_data['frames']],
                                   dtype=np.float64)
            if len(positions) < 2:
                continue
            path = positions
            frames = []
            for index, frame in enumerate(pose_data['frames']):
                x, y, z, w = frame['xyzw']
                yaw = float(np.arctan2(2 * (w * y + x * z),
                                       1 - 2 * (y * y + z * z)))
                frames.append((positions[index], yaw,
                               float(frame.get('timestamp_s', index / config['motion']['fps']))))
        route_config = config
        config_path = output_dir / 'effective_config.yaml'
        if config_path.exists():
            with config_path.open(encoding='utf-8') as stream:
                route_config = yaml.safe_load(stream)
            # 刷新模式由本次命令选择要生成的可视化项，不被历史运行快照中的关闭状态屏蔽。
            for key in ('trajectory_topdown', 'mesh_navmesh_overlay',
                        'gaussian_navmesh_overlay', 'mesh_topdown_base',
                        'mesh_coordinates_json', 'mesh_navmesh_details'):
                if config['output'].get(key, False):
                    route_config['output'][key] = True
            route_config['visualization'] = config.get('visualization',
                                                        route_config['visualization'])
        island = int(pathfinder.get_island(np.asarray(path[0], dtype=np.float32)))
        topdown_plots(pathfinder, path, frames, scene_dir, output_dir, route_config, island)

        if route_config['output'].get('gaussian_navmesh_overlay', False):
            visual = route_config['visualization']
            tile_size = float(visual.get('gaussian_topdown_tile_size_m', 64.0))
            tile_pixels = int(visual.get('gaussian_topdown_tile_resolution_px', 768))
            camera_height = float(visual.get('gaussian_topdown_camera_height_m', 8.0))
            above = float(visual.get('gaussian_topdown_height_above_walkable_m', 3.0))
            below = float(visual.get('gaussian_topdown_depth_below_walkable_m', 0.5))
            topdown = hs.CameraSensorSpec()
            topdown.uuid = 'topdown_rgb'
            topdown.sensor_type = hs.SensorType.COLOR
            topdown.sensor_subtype = hs.SensorSubType.PINHOLE
            topdown.resolution = [tile_pixels, tile_pixels]
            topdown.position = [0.0, 0.0, 0.0]
            topdown.orientation = [-float(np.pi / 2), 0.0, 0.0]
            topdown.hfov = float(np.degrees(2 * np.arctan(tile_size / (2 * camera_height))))
            topdown.near = max(0.01, camera_height - above)
            topdown.far = camera_height + below
            agent = hs.agent.AgentConfiguration()
            agent.sensor_specifications = [topdown]
            sim_cfg = hs.SimulatorConfiguration()
            sim_cfg.scene_id = str((scene_dir / 'wanda.stage_config.json').resolve())
            sim_cfg.enable_physics = False
            sim_cfg.load_semantic_mesh = False
            sim_cfg.gpu_device_id = 0
            with hs.Simulator(hs.Configuration(sim_cfg, [agent])) as sim:
                rgb, extent = render_ground_sliced_gaussian_topdown(
                    sim, triangles_by_island, route_config, scene_bounds)
            Image.fromarray(rgb).save(output_dir / 'gaussian_topdown_raw.png')
            width = int(visual['image_width_px'])
            height = int(visual['image_height_px'])
            projected = [(idx, project_navmesh_world_to_topdown_pixels(tri, extent, width, height))
                         for idx, tri in triangles_by_island]
            save_gaussian_navmesh_overlay(rgb, projected,
                                          (-0.5, width-0.5, -0.5, height-0.5),
                                          output_dir / 'gaussian_navmesh_topdown.png', route_config)
        print(f'Refreshed visualizations: {output_dir}', flush=True)
