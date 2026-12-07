"""提供相机采集轨迹先验、NavMesh 吸附缓存及缓冲距离判定。"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from src.config.loader import resolve_path


# 兼容 src.planning 的可变缓存引用，旧入口和能力模块必须共用同一对象。
_SNAPPED_CANDIDATE_CACHE = {}


def load_camera_trajectory(config):
    """读取源 Z-up cameras.json 的相机中心并转换为 Habitat Y-up 坐标。"""
    nav = config["navigation"]
    if not nav.get("use_camera_trajectory_prior", False):
        return None
    path = resolve_path(nav["camera_trajectory_file"])
    path = path.resolve()
    stat = path.stat()
    # 将文件大小和修改时间纳入缓存键，避免用户替换 cameras.json 后继续使用旧轨迹。
    prior = _load_camera_trajectory_file(str(path), stat.st_size, stat.st_mtime_ns)
    prior["sampling_height_m"] = float(nav.get("camera_anchor_height_m", 0.45))
    prior["anchor_snap_distance_m"] = float(nav.get(
        "camera_anchor_snap_distance_m", 0.25))
    return prior


@lru_cache(maxsize=4)
def _load_camera_trajectory_file(path_string, file_size, file_mtime_ns):
    """批次中复用已解析的 JSON 与 KD-tree，避免每条路线重复读取大文件。"""
    import json
    from scipy.spatial import cKDTree

    path = Path(path_string)
    with path.open(encoding="utf-8") as stream:
        cameras = json.load(stream)
    if not isinstance(cameras, list) or not cameras:
        raise ValueError(f"相机轨迹文件为空或格式无效: {path}")
    source = np.asarray([camera["position"] for camera in cameras], dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or not np.isfinite(source).all():
        raise ValueError(f"cameras.json position 必须是有限的 N×3 数组: {path}")
    # prepare_scene.py 使用同一旋转：(x, y, z) -> (x, z, -y)。
    # 保留原始顺序供采集轨迹可视化使用；KD-tree 使用去重位置以减少查询开销。
    ordered_habitat = source[:, [0, 2, 1]].copy()
    ordered_habitat[:, 2] *= -1.0
    habitat = np.unique(np.round(ordered_habitat, decimals=3), axis=0)
    # 一个视频帧由多个方向相机组成；按 img_name 的“视频段_帧号_相机号”
    # 分组并合并相机中心，避免把不同朝向的同帧记录或不同视频段硬连成线。
    capture_groups = {}
    for camera, position in zip(cameras, ordered_habitat):
        name = str(camera.get("img_name", ""))
        parts = name.rsplit("_", 2)
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            sequence, frame_index = parts[0], int(parts[1])
            capture_groups.setdefault(sequence, {}).setdefault(frame_index, []).append(position)
    capture_segments = []
    for sequence in capture_groups.values():
        frames = [np.mean(positions, axis=0) for _, positions in sorted(sequence.items())]
        segment = np.asarray(frames, dtype=np.float64)
        if len(segment):
            capture_segments.append(segment)
    if not capture_segments:
        capture_segments = [ordered_habitat]
    return {"positions": ordered_habitat, "ordered_positions": ordered_habitat,
            "capture_segments": capture_segments,
            "tree": cKDTree(habitat[:, [0, 2]]),
            "source_file": str(path.resolve()), "source_count": len(cameras),
            "unique_count": len(habitat)}


def choose_weighted_camera_candidate(candidates, rng):
    """从保留重复位置的采集轨迹候选中按采集频次加权抽取一点。"""
    candidates = np.asarray(candidates, dtype=np.float64)
    unique, inverse, counts = np.unique(np.round(candidates[:, [0, 2]], decimals=3), axis=0,
                                        return_inverse=True, return_counts=True)
    y_values = np.asarray([np.median(candidates[inverse == index, 1])
                           for index in range(len(unique))], dtype=np.float64)
    unique_candidates = np.column_stack((unique[:, 0], y_values, unique[:, 1]))
    unique_weights = counts.astype(np.float64)
    unique_weights /= unique_weights.sum()
    return unique_candidates[int(rng.choice(len(unique), p=unique_weights))]


def route_within_camera_buffer(points, camera_prior, buffer_m, sample_spacing_m=0.5):
    """沿路径每隔固定距离检查 X/Z 到最近采集相机中心轨迹的距离。"""
    if camera_prior is None:
        return True
    points = np.asarray(points, dtype=np.float64)
    samples = []
    for start, end in zip(points[:-1], points[1:]):
        length = float(np.linalg.norm(end[[0, 2]] - start[[0, 2]]))
        count = max(1, int(np.ceil(length / sample_spacing_m)))
        samples.append(np.linspace(start, end, count + 1))
    if len(points) == 1:
        samples = [points]
    query = np.concatenate(samples, axis=0)[:, [0, 2]]
    distances, _ = camera_prior["tree"].query(query, k=1)
    return bool(np.all(distances <= buffer_m + 1e-6))


def max_camera_trajectory_distance(points, camera_prior, sample_spacing_m=0.5):
    """返回整条路径采样点到最近采集轨迹的最大水平距离。"""
    if camera_prior is None:
        return 0.0
    points = np.asarray(points, dtype=np.float64)
    samples = []
    for start, end in zip(points[:-1], points[1:]):
        length = float(np.linalg.norm(end[[0, 2]] - start[[0, 2]]))
        count = max(1, int(np.ceil(length / sample_spacing_m)))
        samples.append(np.linspace(start, end, count + 1))
    if len(points) == 1:
        samples = [points]
    query = np.concatenate(samples, axis=0)[:, [0, 2]]
    distances, _ = camera_prior["tree"].query(query, k=1)
    return float(np.max(distances))


def _snapped_camera_candidates(pathfinder, camera_prior, navmesh_path, snap_limit):
    """缓存相机轨迹吸附结果；NavMesh 或先验文件变化时自动换缓存键。"""
    nav_path = Path(navmesh_path).resolve()
    camera_path = Path(camera_prior["source_file"]).resolve()
    nav_stat, camera_stat = nav_path.stat(), camera_path.stat()
    key = (str(nav_path), nav_stat.st_size, nav_stat.st_mtime_ns,
           str(camera_path), camera_stat.st_size, camera_stat.st_mtime_ns,
           round(float(snap_limit), 6),
           round(float(camera_prior.get("sampling_height_m", 0.0)), 6),
           round(float(camera_prior.get("anchor_snap_distance_m", 0.25)), 6))
    cached = _SNAPPED_CANDIDATE_CACHE.get(key)
    if cached is not None:
        return cached[0].copy(), cached[1].copy()

    points = []
    for position in camera_prior["positions"]:
        ground = np.asarray(pathfinder.snap_point(position.astype(np.float32)), dtype=np.float64)
        point = np.asarray([position[0], ground[1], position[2]], dtype=np.float64)
        if (np.isfinite(point).all()
                and np.linalg.norm(point[[0, 2]] - ground[[0, 2]])
                <= min(snap_limit, float(camera_prior.get("anchor_snap_distance_m", 0.25)))
                and pathfinder.get_island(point.astype(np.float32)) >= 0
                and pathfinder.is_navigable(point.astype(np.float32), 0.15)):
            points.append(point)
    if not points:
        raise RuntimeError("cameras.json 轨迹点无法吸附到 NavMesh；请检查坐标变换/高度或关闭轨迹端点优先")
    points = np.asarray(points)
    islands = np.asarray([pathfinder.get_island(point.astype(np.float32))
                          for point in points], dtype=np.int64)
    if len(_SNAPPED_CANDIDATE_CACHE) >= 4:
        _SNAPPED_CANDIDATE_CACHE.pop(next(iter(_SNAPPED_CANDIDATE_CACHE)))
    _SNAPPED_CANDIDATE_CACHE[key] = (points, islands)
    return points.copy(), islands.copy()


def classify_camera_trajectory_islands(island_areas, candidate_islands,
                                       min_points=20,
                                       min_points_per_100m2=0.5):
    """根据采集轨迹覆盖量判断哪些连通岛可以参与导航。

    `candidate_islands` 来自已经吸附到 NavMesh 的相机位置，因此不会把
    NavMesh 外的道路点误计入统计。面积密度用“每 100 平方米的轨迹点数”
    表示，同时要求绝对点数达到阈值，避免一个很小的偶然岛屿被保留。
    返回布尔保留掩码、各岛点数和密度，供路线选择与可视化共用。
    """
    areas = np.asarray(island_areas, dtype=np.float64)
    islands = np.asarray(candidate_islands, dtype=np.int64)
    counts = np.bincount(islands[islands >= 0], minlength=len(areas)).astype(np.int64)
    density = np.divide(counts * 100.0, areas, out=np.zeros_like(areas), where=areas > 1e-9)
    keep = (counts >= int(min_points)) & (density >= float(min_points_per_100m2))
    return keep, counts, density


def camera_trajectory_island_stats(pathfinder, camera_prior, navmesh_path, config):
    """计算相机轨迹对每个 NavMesh 岛的覆盖统计，并给出过滤结果。"""
    nav = config["navigation"]
    areas = np.asarray([pathfinder.island_area(i) for i in range(pathfinder.num_islands)],
                       dtype=np.float64)
    points, islands = _snapped_camera_candidates(
        pathfinder, camera_prior, navmesh_path,
        max(float(nav.get("camera_trajectory_buffer_m", 0.0)), 1.0))
    keep, counts, density = classify_camera_trajectory_islands(
        areas, islands,
        nav.get("camera_trajectory_density_min_points", 20),
        nav.get("camera_trajectory_density_min_points_per_100m2", 0.5))
    return {
        "areas_m2": areas,
        "counts": counts,
        "density_per_100m2": density,
        "keep": keep,
        "candidate_points": points,
        "candidate_islands": islands,
        "min_points": int(nav.get("camera_trajectory_density_min_points", 20)),
        "min_points_per_100m2": float(nav.get("camera_trajectory_density_min_points_per_100m2", 0.5)),
    }
