"""在 Habitat-GS 中创建障碍物、楼梯和楼梯专用灯光，并处理临时圆柱的投影。"""

import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.obstacles.asset_geometry import (glb_vertical_bounds, obj_vertical_bounds,
                                          scaled_asset_transform)


def add_render_obstacle(sim, obstacle):
    """在 Habitat 场景中显示与规划 footprint 对应的程序化圆柱。"""
    if not obstacle or not obstacle.get("triggered"):
        return None
    import habitat_sim

    sections = 24
    radius, height = float(obstacle["radius_m"]), float(obstacle["height_m"])
    vertices = []
    for y in (-height / 2.0, height / 2.0):
        vertices.extend((radius * math.cos(2 * math.pi * index / sections), y,
                         radius * math.sin(2 * math.pi * index / sections))
                        for index in range(sections))
    faces = []
    for index in range(sections):
        nxt = (index + 1) % sections
        lower_a, lower_b = index + 1, nxt + 1
        upper_a, upper_b = sections + index + 1, sections + nxt + 1
        faces.extend(((lower_a, lower_b, upper_b), (lower_a, upper_b, upper_a),
                      (1, lower_b, lower_a), (sections + 1, upper_a, upper_b)))
    temporary_mesh = tempfile.NamedTemporaryFile(prefix="wanda_nav_obstacle_",
                                                   suffix=".obj", delete=False)
    temporary_mesh.close()
    with open(temporary_mesh.name, "w", encoding="ascii") as stream:
        stream.write("o temporary_navigation_obstacle\n")
        for vertex in vertices:
            stream.write("v %.8f %.8f %.8f\n" % vertex)
        for face in faces:
            stream.write("f %d %d %d\n" % face)
    object_template = habitat_sim.attributes.ObjectAttributes()
    object_template.handle = "wanda_nav_temporary_obstacle"
    object_template.render_asset_handle = temporary_mesh.name
    object_template.collision_asset_handle = temporary_mesh.name
    object_template.scale = np.ones(3, dtype=np.float32)
    object_template.is_collidable = False
    object_template.is_visibile = True
    template_id = sim.get_object_template_manager().register_template(object_template)
    obj = sim.get_rigid_object_manager().add_object_by_template_id(template_id)
    center = np.asarray(obstacle["center"], dtype=np.float32)
    center[1] += height / 2.0
    obj.translation = center
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    return obj, temporary_mesh.name


def add_render_navigation_obstacles(sim, obstacles, config=None):
    """向 Habitat 添加场景 GLB/OBJ 障碍外观，并按 Y-up 尺寸缩放和落地。"""
    import habitat_sim

    objects = []
    if not obstacles:
        return objects
    manager = sim.get_object_template_manager()
    rigid_manager = sim.get_rigid_object_manager()
    for index, obstacle in enumerate(obstacles):
        asset = obstacle.get("asset_path")
        if not asset or not Path(asset).is_file():
            raise FileNotFoundError(f"导航障碍 GLB 不存在: {asset}")
        path = Path(asset)
        scenario_config = (config or {}).get("navigation_scenarios", {})
        units = float(scenario_config.get("asset_units_to_meters", 1.0))
        if path.suffix.lower() == ".obj":
            bounds, _, _ = obj_vertical_bounds(
                path.read_text(encoding="utf-8", errors="replace"), units)
            transform = obstacle.get("asset_transform") or {
                "scale": 1.0, "translation_y": -bounds[0],
                "height_m": bounds[1] - bounds[0]}
        elif path.suffix.lower() == ".glb":
            bounds = glb_vertical_bounds(path.read_bytes())
            units = 1.0
            transform = scaled_asset_transform(*bounds, 0.41)
        else:
            raise ValueError(f"不支持的障碍物资产格式: {path.suffix}")
        template = habitat_sim.attributes.ObjectAttributes()
        template.handle = f"navigation_obstacle_{index}_{path.stem}"
        template.render_asset_handle = str(path)
        template.collision_asset_handle = ""
        template.scale = np.full(3, transform["scale"], dtype=np.float32)
        template.is_collidable = False
        template.is_visibile = True
        template_id = manager.register_template(template)
        obj = rigid_manager.add_object_by_template_id(template_id)
        center = np.asarray(obstacle["center"], dtype=np.float32)
        center[1] += transform["translation_y"]
        obj.translation = center
        obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
        transform["units_to_meters"] = units
        obstacle["asset_transform"] = transform
        obstacle["asset_height_bounds_m"] = list(bounds)
        objects.append(obj)
    return objects


def _stair_lighting(sim, yaw, hs, mn):
    """按放置方向旋转主光和环境补光，使用独立灯组避免修改场景默认光照。"""
    from src.stairs.occlusion import KEY_DIRECTION

    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    # 方向从物体指向光源，Habitat 的 w=0 定向光使用反向的入射向量。
    rig = ((KEY_DIRECTION, (1.85, 1.80, 1.67)),
           ((-.86, .63, -.53), (.74, .81, .93)),
           ((-.24, .63, 1.), (.55, .61, .69)),
           ((.48, -.66, -1.), (.31, .285, .25)),
           ((-.68, -.51, .67), (.31, .285, .25)))
    lights = [hs.gfx.LightInfo(vector=mn.Vector4(*(-rotation @ direction), 0.),
                               color=mn.Color3(*color), model=hs.gfx.LightPositionModel.Global)
              for direction, color in rig]
    key = f"stair_daylight_{yaw.hex()}"
    sim.set_light_setup(lights, key)
    return key


def add_render_stair(sim, placement, *, visual_path=None):
    """在同一校准位姿加载原始或带光照的楼梯，碰撞继续使用独立的导航网格。"""
    import habitat_sim
    import magnum as mn

    asset = placement.asset
    mesh_path = Path(visual_path or asset.asset_path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"楼梯 GLB 不存在：{mesh_path}")
    template = habitat_sim.attributes.ObjectAttributes()
    template.handle = f"stair_render_{mesh_path.stem}"
    template.render_asset_handle = str(mesh_path)
    template.collision_asset_handle = ""
    template.scale = np.asarray(
        [1.0, 1.0 / float(asset.vertical_scale), 1.0], dtype=np.float32)
    template.compute_COM_from_shape = False
    template.com = np.zeros(3, dtype=np.float32)
    template.is_collidable = False
    template.is_visibile = True
    template_id = sim.get_object_template_manager().register_template(template)
    transform = placement.transform
    lighting = {}
    if visual_path is not None:
        lighting["light_setup_key"] = _stair_lighting(
            sim, float(transform["yaw_rad"]), habitat_sim, mn)
    obj = sim.get_rigid_object_manager().add_object_by_template_id(template_id, **lighting)
    obj.translation = np.asarray(transform["translation"], dtype=np.float32)
    half_yaw = float(transform["yaw_rad"]) * 0.5
    obj.rotation = mn.Quaternion(
        mn.Vector3(0.0, math.sin(half_yaw), 0.0), math.cos(half_yaw))
    obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
    return obj


def composite_obstacle_rgb(rgb, obstacle, camera_position, yaw, camera_config):
    """将临时圆柱按当前 D435 针孔位姿投影到 Gaussian RGB 帧。"""
    if not obstacle or not obstacle.get("active", obstacle.get("triggered")):
        return rgb
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(image)
    center = np.asarray(obstacle["center"], dtype=np.float64)
    camera = np.asarray(camera_position, dtype=np.float64)
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    up = np.array([0.0, 1.0, 0.0])
    forward = np.array([-math.sin(yaw), 0.0, -math.cos(yaw)])
    width, height = int(camera_config["width"]), int(camera_config["height"])
    focal = width / (2.0 * math.tan(math.radians(float(camera_config["hfov_deg"])) / 2.0))
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0

    def project(point):
        """将世界点投影到相机像素，并返回深度。"""
        delta = np.asarray(point, dtype=np.float64) - camera
        depth = float(np.dot(delta, forward))
        if depth <= 0.05:
            return None, depth
        px = cx + focal * float(np.dot(delta, right)) / depth
        py = cy - focal * float(np.dot(delta, up)) / depth
        return (int(round(px)), int(round(py))), depth

    radius, obstacle_height = float(obstacle["radius_m"]), float(obstacle["height_m"])
    asset_transform = obstacle.get("asset_transform")
    if asset_transform:
        radius = max(radius, 0.15 * float(asset_transform["scale"]))
        obstacle_height = float(asset_transform["height_m"])
    camera_to_center = camera[[0, 2]] - center[[0, 2]]
    if float(np.linalg.norm(camera_to_center)) < radius * 0.25:
        camera_to_center = np.array([1.0, 0.0])
    camera_to_center /= np.linalg.norm(camera_to_center)
    camera_angle = math.atan2(camera_to_center[1], camera_to_center[0])
    sections = 32
    faces = []
    for index in range(sections):
        angle = 2.0 * math.pi * (index + 0.5) / sections
        normal = np.array([math.cos(angle), math.sin(angle)])
        if np.dot(normal, camera_to_center) <= 0:
            continue
        a0, a1 = 2.0 * math.pi * index / sections, 2.0 * math.pi * (index + 1) / sections
        world = [
            center + np.array([radius * math.cos(a0), 0, radius * math.sin(a0)]),
            center + np.array([radius * math.cos(a1), 0, radius * math.sin(a1)]),
            center + np.array([radius * math.cos(a1), obstacle_height,
                               radius * math.sin(a1)]),
            center + np.array([radius * math.cos(a0), obstacle_height,
                               radius * math.sin(a0)]),
        ]
        projected = [project(point) for point in world]
        if any(pixel is None for pixel, _ in projected):
            continue
        shade = 0.72 + 0.28 * max(0.0, math.cos(angle - camera_angle))
        color = (int(220 * shade), int(48 * shade), int(34 * shade))
        mean_depth = sum(depth for _, depth in projected) / 4.0
        faces.append((mean_depth, [pixel for pixel, _ in projected], color))
    if not faces:
        return rgb
    for _, polygon, color in sorted(faces, reverse=True):
        draw.polygon(polygon, fill=color, outline=(76, 24, 20))
    top_ring = []
    for index in range(sections):
        angle = 2.0 * math.pi * index / sections
        pixel, _ = project(center + np.array([radius * math.cos(angle),
                                               obstacle_height,
                                               radius * math.sin(angle)]))
        if pixel is not None:
            top_ring.append(pixel)
    if len(top_ring) >= 3:
        draw.polygon(top_ring, fill=(244, 90, 57), outline=(76, 24, 20))
    return np.asarray(image)


__all__ = ["add_render_navigation_obstacles", "add_render_obstacle",
           "composite_obstacle_rgb"]
