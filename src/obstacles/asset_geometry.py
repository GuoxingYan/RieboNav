"""解析障碍物资产几何范围，并计算其落地与缩放参数。"""

import json
import math
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np


def _glb_json(glb_bytes):
    """读取 GLB 容器中的 JSON chunk。"""
    if len(glb_bytes) < 20:
        raise ValueError("GLB 文件长度不足")
    magic, version, total_length = struct.unpack_from("<4sII", glb_bytes)
    if magic != b"glTF" or version != 2 or total_length > len(glb_bytes):
        raise ValueError("仅支持有效的 GLB 2.0 文件")
    chunk_length, chunk_type = struct.unpack_from("<I4s", glb_bytes, 12)
    if chunk_type != b"JSON" or 20 + chunk_length > total_length:
        raise ValueError("GLB 缺少有效 JSON chunk")
    return json.loads(glb_bytes[20:20 + chunk_length].decode("utf-8"))


def glb_vertical_bounds(glb_bytes):
    """从 GLB POSITION accessor 的边界元数据计算本地 Y 轴高度。"""
    payload = _glb_json(glb_bytes)
    accessor_indices = set()
    for mesh in payload.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            index = primitive.get("attributes", {}).get("POSITION")
            if index is not None:
                accessor_indices.add(int(index))
    accessors = payload.get("accessors", [])
    bounds = [accessors[index] for index in accessor_indices
              if 0 <= index < len(accessors)]
    bounds = [item for item in bounds if "min" in item and "max" in item]
    if not bounds:
        raise ValueError("GLB POSITION accessor 缺少 min/max，无法校准尺寸")
    low = min(float(item["min"][1]) for item in bounds)
    high = max(float(item["max"][1]) for item in bounds)
    if not math.isfinite(low) or not math.isfinite(high) or high <= low:
        raise ValueError("GLB 垂直范围无效")
    return low, high


def scaled_asset_transform(low_y, high_y, minimum_height_m=0.41):
    """将资产等比放大到指定最小高度，并把底面校准至世界 Y=0。"""
    low_y, high_y, minimum_height_m = map(float, (low_y, high_y, minimum_height_m))
    if not all(math.isfinite(value) for value in (low_y, high_y, minimum_height_m)):
        raise ValueError("资产变换参数必须为有限数")
    if high_y <= low_y or minimum_height_m <= 0.4:
        raise ValueError("资产高度必须有效，目标高度必须大于 0.4 米")
    scale = max(1.0, minimum_height_m / (high_y - low_y))
    return {"scale": scale, "translation_y": -low_y * scale,
            "height_m": (high_y - low_y) * scale}


def obj_vertical_bounds(text, units_to_meters=1.0):
    """解析 OBJ 顶点的 Y 轴包围范围并换算到米。"""
    scale = float(units_to_meters)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("OBJ 单位换算比例必须为有限正数")
    vertices = []
    for line in text.splitlines():
        fields = line.strip().split()
        if len(fields) >= 4 and fields[0] == "v":
            vertex = [float(value) for value in fields[1:4]]
            if not all(math.isfinite(value) for value in vertex):
                raise ValueError("OBJ 顶点包含非有限坐标")
            vertices.append(vertex)
    if not vertices:
        raise ValueError("OBJ 文件没有有效顶点")
    values = np.asarray(vertices, dtype=np.float64) * scale
    low, high = float(values[:, 1].min()), float(values[:, 1].max())
    if high <= low:
        raise ValueError("OBJ 垂直范围无效")
    return (low, high), values.min(axis=0), values.max(axis=0)


@lru_cache(maxsize=128)
def _obj_asset_bounds(path_string, file_size, file_mtime_ns, units_to_meters):
    """按文件状态缓存 OBJ 尺寸解析结果，批次采样不重复扫描网格文本。"""
    path = Path(path_string)
    return obj_vertical_bounds(path.read_text(encoding="utf-8", errors="replace"),
                               units_to_meters)


__all__ = [
    "_glb_json",
    "_obj_asset_bounds",
    "glb_vertical_bounds",
    "obj_vertical_bounds",
    "scaled_asset_transform",
]
