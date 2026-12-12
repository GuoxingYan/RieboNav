"""中文文件说明：解析楼梯 GLB 踏面并恢复生成器记录的尺寸与坐标。"""

import csv
import json
import logging
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_LOGGER = logging.getLogger(__name__)
_TREAD_NODE = re.compile(r"(?:flight_\d+_tread_\d+|winder_fan_\d+)$")
_FLIGHT_NODE = re.compile(r"flight_(\d+)_tread_(\d+)$")
_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_COMPONENT_TYPES = {5121: ("B", 1), 5123: ("H", 2),
                    5125: ("I", 4), 5126: ("f", 4)}
_EXPECTED_RISE_RANGE_M = (0.12, 0.23)


@dataclass(frozen=True)
class StairAsset:
    """保存经校准的楼梯踏面中心、方向和尺寸。"""

    asset_id: str
    asset_path: Path
    kind: str
    up_axis: str
    width_m: float
    tread_depth_m: float
    step_rise_m: float
    tread_centers: np.ndarray
    tread_normals: np.ndarray
    tread_node_names: tuple[str, ...]
    top_landing_center: np.ndarray
    vertical_scale: float
    source_bounds: np.ndarray
    turn_landing_center: np.ndarray | None = None


def _read_glb(path):
    """读取 GLB 2.0 的 JSON 和内嵌二进制块。"""
    content = path.read_bytes()
    if len(content) < 20:
        raise ValueError("GLB 文件长度不足")
    magic, version, declared_length = struct.unpack_from("<4sII", content)
    if magic != b"glTF" or version != 2 or declared_length != len(content):
        raise ValueError("GLB 文件头或长度无效")
    offset = 12
    document, binary = None, None
    while offset + 8 <= len(content):
        length, chunk_type = struct.unpack_from("<I4s", content, offset)
        offset += 8
        chunk = content[offset:offset + length]
        if len(chunk) != length:
            raise ValueError("GLB chunk 长度不足")
        if chunk_type == b"JSON":
            document = json.loads(chunk.decode("utf-8").rstrip(" \t\r\n\0"))
        elif chunk_type == b"BIN\0":
            binary = chunk
        offset += length
    if document is None or binary is None:
        raise ValueError("GLB 缺少 JSON 或内嵌二进制块")
    return document, binary


def _accessor(document, binary, index):
    """按 accessor 和 bufferView 的步长读取数值数组。"""
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    fmt, component_size = _COMPONENT_TYPES[accessor["componentType"]]
    component_count = _COMPONENTS[accessor["type"]]
    element_size = component_size * component_count
    stride = int(view.get("byteStride", element_size))
    start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    if accessor.get("sparse") or stride < element_size:
        raise ValueError("不支持稀疏或步长无效的 GLB accessor")
    values = np.empty((int(accessor["count"]), component_count), dtype=np.float64)
    code = "<" + fmt * component_count
    for row in range(len(values)):
        values[row] = struct.unpack_from(code, binary, start + row * stride)
    return values


def _node_matrix(node):
    """将 glTF 节点矩阵或平移、旋转、缩放字段转换为 4×4 矩阵。"""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    translation = np.asarray(node.get("translation", (0, 0, 0)), dtype=np.float64)
    scale = np.asarray(node.get("scale", (1, 1, 1)), dtype=np.float64)
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    rotation = np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation @ np.diag(scale)
    result[:3, 3] = translation
    return result


def _world_matrices(document):
    """递归计算节点世界矩阵，检测重复父节点和循环引用。"""
    result = {}
    active = set()

    def visit(index, parent):
        """按父子层级计算单个节点的完整变换。"""
        if index in active:
            raise ValueError("GLB 节点层级存在循环")
        active.add(index)
        world = parent @ _node_matrix(document["nodes"][index])
        if index in result:
            raise ValueError("GLB 节点被多个父节点引用")
        result[index] = world
        for child in document["nodes"][index].get("children", ()):
            visit(int(child), world)
        active.remove(index)

    for scene_index in document.get("scene", 0),:
        for root in document["scenes"][scene_index].get("nodes", ()):
            visit(int(root), np.eye(4, dtype=np.float64))
    return result


def _mesh_triangles(document, binary, node, matrix):
    """展开节点下所有三角形 primitive 并应用完整世界矩阵。"""
    mesh = document["meshes"][int(node["mesh"])]
    for primitive in mesh.get("primitives", ()):
        if int(primitive.get("mode", 4)) != 4:
            continue
        positions = _accessor(document, binary,
                              int(primitive["attributes"]["POSITION"]))
        homogeneous = np.column_stack((positions, np.ones(len(positions))))
        world = (matrix @ homogeneous.T).T[:, :3]
        if "indices" in primitive:
            indices = _accessor(document, binary, int(primitive["indices"])).ravel()
            indices = indices.astype(np.int64)
        else:
            indices = np.arange(len(world), dtype=np.int64)
        if len(indices) % 3:
            raise ValueError("GLB 三角形索引数量不是 3 的倍数")
        yield world[indices.reshape(-1, 3)]


def _detect_up_axis(document, binary, matrices, expected_rise):
    """根据连续踏面的级间位移与清单阶高确定 GLB 内的竖直轴。"""
    groups = {}
    for index, node in enumerate(document["nodes"]):
        match = _FLIGHT_NODE.fullmatch(node.get("name", ""))
        if "mesh" not in node or match is None:
            continue
        triangles = np.concatenate(tuple(
            _mesh_triangles(document, binary, node, matrices[index])), axis=0)
        groups.setdefault(int(match.group(1)), []).append(
            (int(match.group(2)), triangles))
    if not groups:
        raise ValueError("GLB 没有可识别的普通踏面，无法判定竖直轴")
    axis_errors = []
    for axis_name in "XYZ":
        axis = "XYZ".index(axis_name)
        deltas = []
        for flight in groups.values():
            flight.sort(key=lambda item: item[0])
            centers = []
            for _, triangles in flight:
                center, _, _ = _surface_center(triangles, axis_name)
                centers.append(center)
            deltas.extend(np.abs(np.diff(np.asarray(centers)[:, axis]))
                          .tolist())
        values = np.asarray([value for value in deltas if value > 1e-4])
        if len(values):
            axis_errors.append((float(np.median(np.abs(values - expected_rise))),
                                axis_name))
    if not axis_errors:
        raise ValueError("踏面中心没有可用于判定竖直轴的级间位移")
    axis_errors.sort()
    error, up_axis = axis_errors[0]
    tolerance = max(0.012, float(expected_rise) * 0.08)
    if error > tolerance:
        raise ValueError("踏面级间位移与参数清单阶高不匹配")
    return up_axis


def asset_to_habitat(points, up_axis, vertical_scale):
    """先恢复输入上轴的垂直比例，再旋转到 Habitat Y-up。"""
    values = np.asarray(points, dtype=np.float64)
    if values.shape[-1] != 3:
        raise ValueError("楼梯坐标最后一维必须是 3")
    if not math.isfinite(float(vertical_scale)) or float(vertical_scale) <= 0:
        raise ValueError("垂直比例必须为有限正数")
    axes = {"X": 0, "Y": 1, "Z": 2}
    if up_axis not in axes:
        raise ValueError("GLB 上轴必须是 X、Y 或 Z")
    scaled = values.copy()
    scaled[..., axes[up_axis]] /= float(vertical_scale)
    if up_axis == "Y":
        return scaled
    if up_axis == "Z":
        return np.stack((scaled[..., 0], scaled[..., 2], -scaled[..., 1]), axis=-1)
    return np.stack((-scaled[..., 1], scaled[..., 0], scaled[..., 2]), axis=-1)


def _surface_center(triangles, up_axis):
    """用竖直朝上的顶面三角形面积加权求踏面中心和法线。"""
    axis = "XYZ".index(up_axis)
    vectors_a = triangles[:, 1] - triangles[:, 0]
    vectors_b = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(vectors_a, vectors_b)
    areas_twice = np.linalg.norm(cross, axis=1)
    valid = (areas_twice > 1e-10) & (np.abs(cross[:, axis]) / areas_twice > 0.999)
    if not valid.any():
        raise ValueError("踏面网格没有水平顶面三角形")
    top = float(triangles[valid, :, axis].mean(axis=1).max())
    top_mask = valid & (np.abs(triangles[:, :, axis].mean(axis=1) - top) < 1e-6)
    chosen = triangles[top_mask]
    areas = areas_twice[top_mask] / 2.0
    if not len(chosen) or float(areas.sum()) <= 1e-10:
        raise ValueError("踏面顶面面积无效")
    center = np.average(chosen.mean(axis=1), axis=0, weights=areas)
    normal = np.zeros(3, dtype=np.float64)
    normal[axis] = 1.0
    return center, normal, top_mask


def _parameter_rows(csv_path):
    """读取生成器参数清单并按资产 ID 建立稳定索引。"""
    if csv_path is None:
        return {}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        return {row["id"]: row for row in csv.DictReader(stream)}


def _parse_asset(path, row):
    """从一份 GLB 和匹配的生成记录构造校准后的楼梯资产。"""
    document, binary = _read_glb(path)
    matrices = _world_matrices(document)
    vertical_scale = float(row["height_scale"])
    if not math.isfinite(vertical_scale) or vertical_scale <= 0:
        raise ValueError("参数清单的 height_scale 无效")
    expected_rise_scaled = float(row["riser_mm"]) * vertical_scale / 1000.0
    up_axis = _detect_up_axis(document, binary, matrices,
                              expected_rise_scaled)
    centers, normals, names = [], [], []
    landing_centers = []
    turn_landing_centers = []
    tread_bounds = []
    asset_vertices = []
    for index, node in enumerate(document["nodes"]):
        if "mesh" not in node:
            continue
        triangles = np.concatenate(tuple(_mesh_triangles(
            document, binary, node, matrices[index])), axis=0)
        asset_vertices.append(triangles.reshape(-1, 3))
        name = node.get("name", "")
        if name == "top_landing":
            landing_center, _, _ = _surface_center(triangles, up_axis)
            landing_centers.append(landing_center)
        if name == "turn_landing":
            turn_center, _, _ = _surface_center(triangles, up_axis)
            turn_landing_centers.append(turn_center)
        if not _TREAD_NODE.fullmatch(name):
            continue
        center, normal, _ = _surface_center(triangles, up_axis)
        centers.append(center)
        normals.append(normal)
        names.append(name)
        tread_bounds.append((triangles.min(axis=(0, 1)),
                             triangles.max(axis=(0, 1))))
    if not centers:
        raise ValueError("GLB 没有可识别的楼梯踏面")
    if not landing_centers:
        raise ValueError("GLB 没有可识别的顶部平台")
    points = asset_to_habitat(np.asarray(centers), up_axis, vertical_scale)
    transformed_normals = asset_to_habitat(np.asarray(normals), up_axis, 1.0)
    transformed_normals /= np.linalg.norm(transformed_normals, axis=1, keepdims=True)
    order = np.argsort(points[:, 1], kind="stable")
    points, transformed_normals = points[order], transformed_normals[order]
    names = tuple(names[index] for index in order)
    rises = np.diff(points[:, 1])
    if not len(rises) or not np.isfinite(rises).all():
        raise ValueError("踏面高度序列无效")
    expected_rise = float(row["riser_mm"]) / 1000.0
    if len(centers) != int(row["riser_count"]):
        raise ValueError("GLB 可识别踏面数量与参数清单级数不匹配")
    if not _EXPECTED_RISE_RANGE_M[0] <= expected_rise <= _EXPECTED_RISE_RANGE_M[1]:
        raise ValueError("参数清单的原始踏步高度超出可走楼梯范围")
    if len(rises) and not np.allclose(rises, expected_rise, atol=0.012, rtol=0.08):
        raise ValueError("GLB 踏面高差与生成参数不匹配")
    if not np.allclose(transformed_normals[:, 1], 1.0, atol=1e-4):
        raise ValueError("踏面轴向转换后没有朝向 Habitat 上方")
    widths = [float(row["flight_width_mm"]) / 1000.0]
    depths = [float(row["tread_depth_mm"]) * float(row["resize_factor"]) / 1000.0]
    vertices = np.concatenate(asset_vertices, axis=0)
    canonical_vertices = asset_to_habitat(vertices, up_axis, vertical_scale)
    raw_bounds = np.asarray([canonical_vertices.min(axis=0),
                             canonical_vertices.max(axis=0)])
    if len(tread_bounds) != len(centers):
        raise ValueError("楼梯踏面边界解析数量不一致")
    return StairAsset(
        asset_id=row["id"], asset_path=path, kind=row["kind"], up_axis=up_axis,
        width_m=float(np.median(widths)), tread_depth_m=float(np.median(depths)),
        step_rise_m=float(np.median(rises)), tread_centers=points,
        tread_normals=transformed_normals, tread_node_names=names,
        top_landing_center=asset_to_habitat(
            landing_centers[0], up_axis, vertical_scale),
        vertical_scale=vertical_scale, source_bounds=raw_bounds,
        turn_landing_center=(asset_to_habitat(
            turn_landing_centers[0], up_axis, vertical_scale)
            if turn_landing_centers else None),
    )


def stair_route_centers(asset):
    """将转角平台中心插入首个梯段与后续踏面之间。"""
    centers = np.asarray(asset.tread_centers, dtype=np.float64)
    if asset.turn_landing_center is None:
        return centers.copy()
    first_flight_count = sum(
        name.startswith("flight_0_tread_")
        for name in asset.tread_node_names)
    if not 0 < first_flight_count < len(centers):
        raise ValueError("楼梯转角平台无法关联到两个普通梯段")
    return np.vstack((centers[:first_flight_count],
                      np.asarray(asset.turn_landing_center, dtype=np.float64),
                      centers[first_flight_count:]))


def load_stair_assets(directory, parameters_csv=None):
    """按文件名顺序加载匹配参数记录且踏步尺寸有效的 GLB 资产。"""
    directory = Path(directory)
    if parameters_csv is None:
        in_directory = directory / "parameters.csv"
        parameters_csv = (in_directory if in_directory.is_file()
                          else directory.parent / "parameters.csv")
    rows = _parameter_rows(parameters_csv)
    assets = []
    for path in sorted(directory.glob("stair_*.glb")):
        row = rows.get(path.stem)
        if row is None:
            _LOGGER.warning("跳过缺少匹配参数行的楼梯资产：%s", path.name)
            continue
        try:
            assets.append(_parse_asset(path, row))
        except (KeyError, OSError, ValueError, json.JSONDecodeError,
                struct.error, IndexError, TypeError) as error:
            _LOGGER.warning("跳过无法解析的楼梯资产 %s：%s", path.name, error)
    return assets


__all__ = ["StairAsset", "asset_to_habitat", "load_stair_assets",
           "stair_route_centers"]
