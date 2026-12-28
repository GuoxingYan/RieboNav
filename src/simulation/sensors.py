"""构造导航 RGB、深度和局部高斯俯视传感器，处理楼梯相机俯仰与抗锯齿。"""

import numpy as np
from PIL import Image


def resolve_navigation_rgb(rgb, camera, scale):
    """在同一帧内把超采样颜色还原到记录分辨率，不对相邻时间帧混合。"""
    width, height = int(camera["width"]), int(camera["height"])
    if rgb.shape != (height * scale, width * scale, 3):
        raise ValueError(f"RGB 传感器分辨率与采样倍率不符：{rgb.shape}，倍率 {scale}")
    if scale == 1:
        return rgb
    return np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS))


def stair_camera_pitches(frame_count, events, fps, ascent_rad, descent_rad):
    """在顶部掉头期间平滑俯视下行踏面，抵达梯脚前恢复原俯角。"""
    turn = next((e for e in events if e["type"] == "stair_turnaround"), None)
    if turn is None or not 0 <= turn["start_frame"] < turn["end_frame"] < frame_count - 1:
        raise ValueError("楼梯俯仰过渡需要有效的顶部掉头帧区间")
    start, end = turn["start_frame"], turn["end_frame"]
    ticks = np.arange(frame_count, dtype=np.float64)
    # 抬头最多用两秒，短梯也应在下降的大部分时间内看见踏面。
    release = min(2.0 * fps, 0.5 * (frame_count - 1 - end))
    t = np.clip(np.minimum((ticks - start) / (end - start),
                           (frame_count - 1 - ticks) / release), 0., 1.)
    # 五次插值保证两段过渡的首尾角速度和角加速度为零。
    weight = t ** 3 * (10. - 15. * t + 6. * t ** 2)
    return ascent_rad + (descent_rad - ascent_rad) * weight


def build_navigation_sensors(config, habitat_api, vector_api, *, include_depth,
                             anchor_height, include_topdown=False, scene_dir=None,
                             pitch_rad=0.0, camera_height_m=None, rgb_scale=1):
    """仅提高 RGB 内部采样分辨率，深度及俯视相机沿用配置尺寸。"""
    camera = config['camera']
    sensors = []
    for uuid, sensor_type in [('rgb', habitat_api.SensorType.COLOR),
                              *([('depth', habitat_api.SensorType.DEPTH)] if include_depth else [])]:
        sensor = habitat_api.CameraSensorSpec()
        sensor.uuid = uuid
        sensor.sensor_type = sensor_type
        scale = rgb_scale if uuid == 'rgb' else 1
        sensor.resolution = [camera['height'] * scale, camera['width'] * scale]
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
