"""中文文件说明：管理楼梯静态场景布局、NavMesh 缓存与可复现校验。"""

import hashlib
import json
import logging
import math
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.simulation.navmesh import (build_navmesh_settings,
                                    navmesh_cache_settings)
from src.stairs.assets import (_mesh_triangles, _read_glb, _world_matrices,
                               asset_to_habitat, stair_route_centers)


_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StairPlacement:
    """记录楼梯资产的场景位姿和对应的静态 NavMesh。"""

    asset: object
    translation: np.ndarray
    yaw_rad: float
    transform: dict
    navmesh_path: Path
    cache_key: str
    collision_mesh_path: Path
    stage_config_path: Path
    entry_point: np.ndarray


def stair_navmesh_cache_key(scene_fingerprint, asset, transform, nav_config):
    """以场景、楼梯字节、位姿和烘焙参数生成稳定缓存标识。"""
    asset_path = Path(asset.asset_path)
    digest = hashlib.sha256()
    with asset_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    value = {
        "scene": str(scene_fingerprint),
        "asset_id": str(asset.asset_id),
        "asset_sha256": digest.hexdigest(),
        "asset_calibration": {
            "up_axis": str(asset.up_axis),
            "vertical_scale": float(asset.vertical_scale),
            "width_m": float(asset.width_m),
            "tread_depth_m": float(asset.tread_depth_m),
            "step_rise_m": float(asset.step_rise_m),
            "tread_centers": np.asarray(asset.tread_centers).tolist(),
            "top_landing_center": np.asarray(
                asset.top_landing_center).tolist(),
            "source_bounds": np.asarray(asset.source_bounds).tolist(),
            "use_walkable_ramp_collision": bool(
                asset.use_walkable_ramp_collision),
        },
        "transform": transform,
        "navmesh": navmesh_cache_settings(nav_config),
        "include_static_objects": False,
        "stair_geometry_merged_into_stage": True,
        "stair_collision_proxy_version": 11,
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def transform_stair_points(points, translation, yaw_rad):
    """将楼梯局部 Y-up 坐标按水平偏航和场景平移映射到世界坐标。"""
    values = np.asarray(points, dtype=np.float64)
    if values.shape[-1] != 3:
        raise ValueError("楼梯点坐标最后一维必须是 3")
    cosine, sine = np.cos(float(yaw_rad)), np.sin(float(yaw_rad))
    rotation = np.asarray([[cosine, 0.0, sine], [0.0, 1.0, 0.0],
                           [-sine, 0.0, cosine]])
    return values @ rotation.T + np.asarray(translation, dtype=np.float64)


def _stair_translation_height(ground_height, asset_bottom_height):
    """将楼梯网格最低点对齐到采样地面高度。"""
    return float(ground_height) - float(asset_bottom_height)


def stair_ground_entry_local(asset):
    """返回最低踏面前缘外侧、与楼梯中心线对齐的地面入口坐标。"""
    outward = (asset.tread_centers[0, [0, 2]]
               - asset.tread_centers[1, [0, 2]])
    length = float(np.linalg.norm(outward))
    if length <= 1e-6:
        raise ValueError("最低两级踏面没有水平进深")
    outward /= length
    entry = asset.tread_centers[0].copy()
    clearance = (asset.tread_depth_m * 0.5
                 if asset.use_walkable_ramp_collision else 0.0)
    entry[[0, 2]] += outward * (asset.tread_depth_m * 0.5 + clearance)
    # 地面应接到第一级前方。以踏面高度对齐会把第一级埋入场景地面。
    entry[1] = asset.source_bounds[0, 1]
    return entry


def _write_transformed_mesh(asset, translation, yaw_rad, destination):
    """把 GLB 三角面校准到 Habitat 坐标并写为碰撞 OBJ。"""
    triangles = []
    if asset.use_walkable_ramp_collision:
        triangles.append(_stair_walkable_ramp_triangles(asset))
    else:
        document, binary = _read_glb(asset.asset_path)
        matrices = _world_matrices(document)
        for index, node in enumerate(document["nodes"]):
            if "mesh" not in node:
                continue
            for mesh_triangles in _mesh_triangles(
                    document, binary, node, matrices[index]):
                triangles.append(asset_to_habitat(
                    mesh_triangles.reshape(-1, 3), asset.up_axis,
                    asset.vertical_scale).reshape(-1, 3, 3))
    if not triangles:
        raise ValueError(f"楼梯资产没有三角面：{asset.asset_id}")
    vertices = transform_stair_points(
        np.concatenate(triangles).reshape(-1, 3), translation, yaw_rad)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="ascii") as stream:
        stream.write("o stair_static_collision\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.8f} {y:.8f} {z:.8f}\n")
        for face in range(0, len(vertices), 3):
            stream.write(f"f {face+1} {face+2} {face+3}\n")
    return vertices


def _stair_walkable_ramp_triangles(asset):
    """按踏面中心和阶高生成连续可走碰撞坡面，保留原 GLB 单独渲染。"""
    route = np.vstack((stair_ground_entry_local(asset),
                       stair_route_centers(asset),
                       asset.top_landing_center))
    points = []
    for point in route:
        if not points or np.linalg.norm(point - points[-1]) > 1e-6:
            points.append(point.copy())
    triangles = []
    for segment_index, (start, end) in enumerate(zip(points[:-1], points[1:])):
        direction = end[[0, 2]] - start[[0, 2]]
        length = float(np.linalg.norm(direction))
        if length <= 1e-6:
            continue
        direction /= length
        lateral = np.asarray([-direction[1], direction[0]])
        # 入口的斜坡只需与地面轻微重叠，避免在地面下产生额外可行层。
        start_extension = 0.02 if segment_index == 0 else 0.08
        end_extension = 0.08
        extended_start = start.copy()
        extended_end = end.copy()
        slope = (end[1] - start[1]) / length
        extended_start[[0, 2]] -= direction * start_extension
        extended_end[[0, 2]] += direction * end_extension
        extended_start[1] -= slope * start_extension
        extended_end[1] += slope * end_extension
        half_width = asset.width_m / 2.0
        corners = []
        for point, side in ((extended_start, -1), (extended_start, 1),
                            (extended_end, 1), (extended_end, -1)):
            corner = point.copy()
            corner[[0, 2]] += lateral * side * half_width
            corners.append(corner)
        quad = np.asarray(corners)
        triangles.extend((quad[[0, 1, 2]], quad[[0, 2, 3]]))
    if asset.turn_landing_center is not None:
        center = np.asarray(asset.turn_landing_center, dtype=np.float64)
        size = (np.asarray(asset.turn_landing_size_m, dtype=np.float64)
                if asset.turn_landing_size_m is not None else
                np.asarray([asset.width_m, asset.width_m]))
        half = size / 2.0 + 0.08
        corners = np.asarray([
            [center[0] - half[0], center[1], center[2] - half[1]],
            [center[0] + half[0], center[1], center[2] - half[1]],
            [center[0] + half[0], center[1], center[2] + half[1]],
            [center[0] - half[0], center[1], center[2] + half[1]],
        ])
        triangles.extend((corners[[0, 3, 2]], corners[[0, 2, 1]]))
    return np.asarray(triangles, dtype=np.float64)


def _append_triangles_to_collision_ply(source_path, stair_vertices, destination):
    """将楼梯三角面追加到场景二进制 PLY 副本，构成静态可行走几何。"""
    source_path, destination = Path(source_path), Path(destination)
    with source_path.open("rb") as source:
        header = bytearray()
        while not header.endswith(b"end_header\n"):
            byte = source.read(1)
            if not byte:
                raise ValueError("场景碰撞 PLY 缺少完整头部")
            header.extend(byte)
            if len(header) > 1024 * 1024:
                raise ValueError("场景碰撞 PLY 头部异常过长")
        lines = header.decode("ascii").splitlines()
        if "format binary_little_endian 1.0" not in lines:
            raise ValueError("楼梯合并目前要求 binary_little_endian PLY")
        vertex_line = next((i for i, line in enumerate(lines)
                            if line.startswith("element vertex ")), None)
        face_line = next((i for i, line in enumerate(lines)
                          if line.startswith("element face ")), None)
        vertex_properties = [
            "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green",
            "property uchar blue",
        ]
        face_properties = ["property list uchar int vertex_indices"]
        if (vertex_line is None or face_line is None
                or lines[vertex_line + 1:face_line] != vertex_properties
                or lines[face_line + 1:-1] != face_properties):
            raise ValueError("场景碰撞 PLY 顶点/三角面格式不受支持")
        vertex_count = int(lines[vertex_line].split()[-1])
        face_count = int(lines[face_line].split()[-1])
        stair_face_count = len(stair_vertices) // 3
        lines[vertex_line] = f"element vertex {vertex_count + len(stair_vertices)}"
        lines[face_line] = f"element face {face_count + stair_face_count}"
        body_start = source.tell()
        expected_body_size = vertex_count * 15 + face_count * 13
        source.seek(0, 2)
        if source.tell() - body_start != expected_body_size:
            raise ValueError("场景碰撞 PLY 不是固定 15 字节顶点和三角面记录")
        source.seek(body_start)
        first_face_offset = body_start + vertex_count * 15
        source.seek(first_face_offset)
        first_face = source.read(13)
        source.seek(body_start + vertex_count * 15 + (face_count - 1) * 13)
        last_face = source.read(13)
        if ((face_count and (first_face[0] != 3 or last_face[0] != 3))
                or len(first_face) != (13 if face_count else 0)):
            raise ValueError("场景碰撞 PLY 含非三角形面")
        source.seek(body_start)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as output:
            output.write(("\n".join(lines) + "\n").encode("ascii"))
            vertex_bytes = vertex_count * 15
            remaining = vertex_bytes
            while remaining:
                chunk = source.read(min(8 * 1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("场景碰撞 PLY 顶点数据提前结束")
                output.write(chunk)
                remaining -= len(chunk)
            vertex_record = struct.Struct("<fffBBB")
            for start in range(0, len(stair_vertices), 100_000):
                chunk = stair_vertices[start:start + 100_000]
                packed = bytearray(len(chunk) * vertex_record.size)
                for index, point in enumerate(chunk):
                    vertex_record.pack_into(packed, index * vertex_record.size,
                                            *map(float, point), 180, 180, 180)
                output.write(packed)
            source.seek(body_start + vertex_bytes)
            shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            face_record = struct.Struct("<Biii")
            for first in range(0, stair_face_count, 100_000):
                count = min(100_000, stair_face_count - first)
                packed = bytearray(count * face_record.size)
                for offset in range(count):
                    vertex = vertex_count + (first + offset) * 3
                    face_record.pack_into(packed, offset * face_record.size,
                                          3, vertex, vertex + 1, vertex + 2)
                output.write(packed)


def _cache_matches(navmesh_path, metadata_path, expected):
    """仅在 NavMesh 和完整布局元数据均存在且匹配时命中缓存。"""
    if not navmesh_path.is_file() or not metadata_path.is_file():
        return False
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8")) == expected
    except (OSError, json.JSONDecodeError):
        return False


def prepare_stair_placement(pathfinder, scene_dir, assets, nav_config,
                            seed, habitat_api=None, max_attempts=8,
                            fixed_placement=None):
    """确定性选择并放置楼梯，含楼梯静态对象时烘焙专属 NavMesh。"""
    if not assets:
        raise ValueError("没有可用于楼梯场景的解析资产")
    if habitat_api is None:
        import habitat_sim as habitat_api

    scene_dir = Path(scene_dir)
    stage_path = scene_dir / "wanda.stage_config.json"
    stage = json.loads(stage_path.read_text(encoding="utf-8"))
    collision_scene = Path(stage["collision_asset"])
    if not collision_scene.is_absolute():
        collision_scene = scene_dir / collision_scene
    if not collision_scene.is_file() and (scene_dir / collision_scene.name).is_file():
        collision_scene = scene_dir / collision_scene.name
    rng = np.random.default_rng(int(seed))
    if hasattr(pathfinder, "seed"):
        pathfinder.seed(int(seed))
    compatible_assets = [asset for asset in assets
                         if asset.step_rise_m <= float(nav_config["max_climb_m"]) + 1e-6]
    if not compatible_assets:
        raise ValueError("楼梯资产的阶高均超过当前 NavMesh 最大跨阶高度")
    asset_order = rng.permutation(len(compatible_assets))
    total_attempts = (1 if fixed_placement is not None
                       else max(1, int(max_attempts)))
    per_asset_attempts = max(
        1, math.ceil(total_attempts / min(len(compatible_assets), 4)))
    cache_dir = scene_dir / ".stair_navmesh_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    settings = build_navmesh_settings(nav_config, habitat_api)
    if any(asset.use_walkable_ramp_collision for asset in assets):
        settings.region_min_size = 5.0
        settings.detail_sample_dist = 1.0
    scene_digest = hashlib.sha256()
    with collision_scene.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            scene_digest.update(chunk)
    scene_fingerprint = scene_digest.hexdigest()
    base_stage_path = scene_dir / ".stair_navmesh_cache" / "wanda.stage_config.json"
    base_stage = json.loads(base_stage_path.read_text(encoding="utf-8"))
    failures = []

    attempt_count = 0
    for asset_index in asset_order:
        if attempt_count >= total_attempts:
            break
        asset = compatible_assets[int(asset_index)]
        for attempt in range(min(per_asset_attempts,
                                 total_attempts - attempt_count)):
            attempt_count += 1
            if fixed_placement is None:
                ground = np.asarray(pathfinder.get_random_navigable_point(),
                                    dtype=np.float64)
            else:
                ground = np.asarray(fixed_placement["entry_point"],
                                    dtype=np.float64)
                if ground.shape != (3,) or not np.isfinite(ground).all():
                    raise ValueError("固定楼梯入口必须是有限三维坐标")
            if not np.isfinite(ground).all():
                continue
            yaw = (float(rng.uniform(-math.pi, math.pi))
                   if fixed_placement is None
                   else float(fixed_placement["yaw_rad"]))
            entry_local = stair_ground_entry_local(asset)
            rotated_entry = transform_stair_points(entry_local, np.zeros(3), yaw)
            translation = np.asarray([
                ground[0] - rotated_entry[0], ground[1] - entry_local[1],
                ground[2] - rotated_entry[2]], dtype=np.float64)
            ground_probe = ground.copy()
            snapped_ground = np.asarray(
                pathfinder.snap_point(ground_probe.astype(np.float32)),
                dtype=np.float64)
            if (not np.isfinite(snapped_ground).all()
                    or np.linalg.norm(snapped_ground[[0, 2]]
                                      - ground_probe[[0, 2]]) > 0.10):
                continue
            translation[1] = _stair_translation_height(
                snapped_ground[1], entry_local[1])
            transform = {"translation": translation.tolist(), "yaw_rad": yaw}
            key = stair_navmesh_cache_key(
                scene_fingerprint, asset, transform, nav_config)
            navmesh_path = cache_dir / f"{key}.navmesh"
            metadata_path = cache_dir / f"{key}.json"
            collision_path = cache_dir / f"{key}.obj"
            combined_scene_path = cache_dir / f"{key}.ply"
            placement_stage_path = cache_dir / f"{key}.stage_config.json"
            metadata = {"cache_key": key, "asset_id": asset.asset_id,
                        "transform": transform,
                        "navmesh_settings": navmesh_cache_settings(nav_config),
                        "region_min_size": float(settings.region_min_size),
                        "detail_sample_dist": float(settings.detail_sample_dist),
                        "include_static_objects": False,
                        "stair_geometry_merged_into_stage": True}
            if (collision_path.is_file() and combined_scene_path.is_file()
                    and placement_stage_path.is_file()
                    and _cache_matches(navmesh_path, metadata_path, metadata)):
                entry_point = transform_stair_points(
                    entry_local, translation, yaw)
                stair_points = np.vstack((entry_point, transform_stair_points(
                    np.vstack((stair_route_centers(asset),
                               asset.top_landing_center)), translation, yaw)))
                finder = habitat_api.PathFinder()
                if finder.load_nav_mesh(str(navmesh_path)) and _stair_points_connected(
                        finder, stair_points):
                    return StairPlacement(asset, translation, yaw, transform,
                                          navmesh_path, key, collision_path,
                                          placement_stage_path, entry_point)

            try:
                stair_vertices = _write_transformed_mesh(
                    asset, translation, yaw, collision_path)
                _append_triangles_to_collision_ply(
                    collision_scene, stair_vertices, combined_scene_path)
                simulator_config = habitat_api.SimulatorConfiguration()
                simulator_config.scene_id = str(combined_scene_path)
                simulator_config.create_renderer = False
                simulator_config.load_semantic_mesh = False
                simulator_config.enable_physics = False
                with habitat_api.Simulator(habitat_api.Configuration(
                        simulator_config,
                        [habitat_api.agent.AgentConfiguration()])) as simulator:
                    if not simulator.recompute_navmesh(simulator.pathfinder,
                                                       settings):
                        raise RuntimeError("含楼梯静态几何的 NavMesh 烘焙失败")
                    entry_point = transform_stair_points(
                        entry_local, translation, yaw)
                    stair_points = np.vstack((entry_point, transform_stair_points(
                        np.vstack((stair_route_centers(asset),
                                   asset.top_landing_center)), translation, yaw)))
                    if not _stair_points_connected(simulator.pathfinder,
                                                  stair_points):
                        failures.append(
                            f"{asset.asset_id} 第 {attempt + 1} 次布局的踏面不连通")
                        continue
                    simulator.pathfinder.save_nav_mesh(str(navmesh_path))
                (metadata_path).write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2),
                    encoding="utf-8")
                placement_stage = {**base_stage,
                                   "collision_asset": str(combined_scene_path.resolve())}
                placement_stage_path.write_text(
                    json.dumps(placement_stage, ensure_ascii=False, indent=2),
                    encoding="utf-8")
                finder = habitat_api.PathFinder()
                if not finder.load_nav_mesh(str(navmesh_path)):
                    raise RuntimeError("新烘焙的楼梯 NavMesh 无法重新加载")
                stair_points = transform_stair_points(
                    np.vstack((stair_route_centers(asset),
                               asset.top_landing_center)), translation, yaw)
                entry_point = transform_stair_points(
                    entry_local, translation, yaw)
                stair_points = np.vstack((entry_point, stair_points))
                if _stair_points_connected(finder, stair_points):
                    return StairPlacement(asset, translation, yaw, transform,
                                          navmesh_path, key, collision_path,
                                          placement_stage_path, entry_point)
                failures.append(f"{asset.asset_id} 第 {attempt + 1} 次布局踏面不连通")
            except (OSError, RuntimeError, ValueError, TypeError) as error:
                failures.append(f"{asset.asset_id}：{error}")
                _LOGGER.warning("楼梯布局候选失败：%s", failures[-1])
    detail = "; ".join(failures[-8:])
    raise RuntimeError(f"无法找到可行楼梯布局（已尝试 {attempt_count} 个布局）：{detail}")


def _stair_points_connected(pathfinder, points):
    """确认每级踏面和顶部平台都可走且属于同一 NavMesh 连通岛。"""
    values = np.asarray(points, dtype=np.float64)
    islands, valid = [], True
    for index, point in enumerate(values):
        snapped = np.asarray(pathfinder.snap_point(point.astype(np.float32)),
                             dtype=np.float64)
        distance = (float(np.linalg.norm(snapped - point))
                    if np.isfinite(snapped).all() else float("inf"))
        # 与逐级轨迹的入口和踏面容差一致，避免选中下层地面后才在采样阶段失败。
        horizontal_error = float(np.linalg.norm((snapped - point)[[0, 2]]))
        vertical_limit = 0.20 if index == 0 else 0.12
        navigable = (np.isfinite(snapped).all()
                     and pathfinder.is_navigable(
                         snapped.astype(np.float32), 0.05))
        if (not navigable or horizontal_error > 0.01
                or abs(float(snapped[1] - point[1])) > vertical_limit):
            _LOGGER.warning(
                "楼梯导航点 %d 未落在 NavMesh 上：点位=%s，吸附点=%s，"
                "偏差=%.3f m，可导航=%s",
                index, np.round(point, 3).tolist(),
                np.round(snapped, 3).tolist(), distance, navigable)
            islands.append(-1)
            valid = False
            continue
        islands.append(int(pathfinder.get_island(snapped.astype(np.float32))))
    connected = valid and len(set(islands)) == 1 and islands[0] >= 0
    if not connected:
        _LOGGER.warning("楼梯导航点跨越多个 NavMesh 连通岛：%s", islands)
    return connected


__all__ = ["StairPlacement", "prepare_stair_placement",
           "stair_navmesh_cache_key", "transform_stair_points"]
