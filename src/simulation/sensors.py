"""构造导航 RGB、Depth 和局部高斯俯视传感器规格。"""

import numpy as np


def build_navigation_sensors(config, habitat_api, vector_api, *, include_depth,
                             anchor_height, include_topdown=False, scene_dir=None,
                             pitch_rad=0.0, camera_height_m=None):
    """根据同一份相机配置生成传感器，并仅在请求俯视时读取 NavMesh。"""
    camera = config['camera']
    sensors = []
    for uuid, sensor_type in [('rgb', habitat_api.SensorType.COLOR),
                              *([('depth', habitat_api.SensorType.DEPTH)] if include_depth else [])]:
        sensor = habitat_api.CameraSensorSpec()
        sensor.uuid = uuid
        sensor.sensor_type = sensor_type
        sensor.resolution = [camera['height'], camera['width']]
        sensor.hfov = camera['hfov_deg']
        height = (float(camera_height_m) if camera_height_m is not None
                  else float(config['motion']['camera_height_m']))
        sensor.position = vector_api.Vector3(0, height - anchor_height, 0)
        sensor.orientation = [float(pitch_rad), 0.0, 0.0]
        sensor.near = camera['near_m']
        sensor.far = (camera.get('depth_far_m', camera['far_m'])
                      if uuid == 'depth' else camera['far_m'])
        sensors.append(sensor)
    if include_topdown:
        from pathlib import Path
        pathfinder = habitat_api.PathFinder()
        navmesh = Path(scene_dir) / 'wanda.navmesh'
        if not pathfinder.load_nav_mesh(str(navmesh)):
            raise RuntimeError(f'无法为俯视相机读取 NavMesh: {navmesh}')
        visual = config['visualization']
        tile_size = float(visual.get('gaussian_topdown_tile_size_m', 64.0))
        camera_height = float(visual.get('gaussian_topdown_camera_height_m', 8.0))
        above = float(visual.get('gaussian_topdown_height_above_walkable_m', 3.0))
        below = float(visual.get('gaussian_topdown_depth_below_walkable_m', 0.5))
        topdown = habitat_api.CameraSensorSpec()
        topdown.uuid = 'topdown_rgb'
        topdown.sensor_type = habitat_api.SensorType.COLOR
        topdown.sensor_subtype = habitat_api.SensorSubType.PINHOLE
        pixels = int(visual.get('gaussian_topdown_tile_resolution_px', 768))
        topdown.resolution = [pixels, pixels]
        topdown.position = [0.0, 0.0, 0.0]
        topdown.orientation = [-float(np.pi / 2), 0.0, 0.0]
        topdown.hfov = float(np.degrees(2 * np.arctan(tile_size / (2 * camera_height))))
        topdown.near = max(0.01, camera_height - above)
        topdown.far = camera_height + below
        sensors.append(topdown)
    return sensors
