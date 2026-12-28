"""从未贴图的 CAD 楼梯生成独立渲染副本，保留用于规划的原始 GLB 和 NavMesh。"""

import hashlib
import json
import struct
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.stairs.assets import _accessor, _read_glb, _world_matrices


_MATERIAL_DIR = Path(__file__).resolve().parents[2] / "third_party" / "stair_materials"
_VISUAL_VERSION = b"cad-stair-appearance-v1"
# 漫反射贴图、色调系数、每次平铺的米数、木纹是否沿贴图纵轴。
_FINISHES = {
    "stairs-tread-walnut": ("walnut_veneer_02", (.69, .58, .51), .77, False),
    "stairs-tread-white-oak": ("oak_veneer_01", (1., 1., 1.), .91, True),
    "stairs-tread-red-oak": ("red_oak_veneer", (.86, .70, .55), 1.05, False),
    "stairs-tread-concrete": ("rough_concrete", (.75, .81, .985), 1.24, False),
}
_AUXILIARY = {"stairs-gypsum-soffit", "stairs-painted-riser", "stairs-stainless-316",
              "stairs-powder-coated-steel", "stairs-laminated-low-iron-glass"}


def _supports_finish(document):
    """仅处理已识别的静态素模，避免覆盖自带贴图、动画或顶点色的资产。"""
    if any(document.get(k) for k in ("textures", "images", "animations", "skins", "extensionsUsed")):
        return False
    materials = document.get("materials", [])
    names = {m.get("name") for m in materials}
    if not names.intersection(_FINISHES) or names.difference(_FINISHES, _AUXILIARY):
        return False
    for mesh in document.get("meshes", []):
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]
            if (primitive.get("mode", 4) != 4 or "targets" in primitive
                    or not 0 <= primitive.get("material", -1) < len(materials)
                    or not {"POSITION", "NORMAL"} <= attrs.keys()
                    or set(attrs).difference({"POSITION", "NORMAL", "TEXCOORD_0"})):
                return False
    return bool(document.get("meshes"))


def _inset_soffit(positions, normals):
    """将石膏底壳沿轴向内退 3 毫米，共点拆分顶点共用位移以封闭转角。"""
    _, ids = np.unique(positions.round(6), axis=0, return_inverse=True)
    ids = ids.ravel()
    result = positions.copy()
    for axis in range(3):
        component = normals[:, axis]
        sign = np.where(abs(component) > .999, np.sign(component), 0.)
        result[:, axis] -= .003 * np.sign(np.bincount(ids, weights=sign))[ids]
    return result


def _rounded_box(vertices, radius, spacing):
    """细分板材六面供受光插值，边缘投到圆角上，保留踏面高度及外包尺寸。"""
    low, high = vertices.min(0), vertices.max(0)
    center, half = (low + high) / 2, (high - low) / 2
    radius = min(radius, half.min() * .2)
    points, faces = [], []
    offset = 0
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        rows, cols = [
            np.r_[-h, np.linspace(-h + radius, h - radius, max(2, int(np.ceil(2 * h / spacing)) + 1)), h]
            for h in half[[a, b]]]
        grid = np.zeros((len(rows), len(cols), 3))
        grid[:, :, a] = rows[:, None]
        grid[:, :, b] = cols[None, :]
        width = len(cols)
        base = np.arange(len(rows) * width).reshape(len(rows), width)[:-1, :-1].ravel()
        indices = (base[:, None] + [0, width, 1, 1, width, width + 1]).reshape(-1, 3)
        for side in (-1, 1):
            grid[:, :, axis] = half[axis] * side
            points.append(grid.reshape(-1, 3).copy())
            faces.append(offset + indices[:, ::side])
            offset += len(rows) * width
    surface = np.vstack(points)
    inner = np.clip(surface, -half + radius, half - radius)
    normals = surface - inner
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return center + inner + radius * normals, normals, np.vstack(faces)


def _material_uv(points, normals, name, node_index):
    """按板材局部长轴排纹，同款板材错开取样，纹理位置与相机帧号无关。"""
    if name not in _FINISHES:
        return np.zeros((len(points), 2))
    _, _, span, vertical = _FINISHES[name]
    u, v, w = np.argsort(-np.ptp(points, axis=0))
    face = np.argmax(abs(normals), axis=1)
    uv = np.column_stack((np.where(face == u, points[:, v], points[:, u]),
                          np.where(face == w, points[:, v], points[:, w]))) / span
    uv += np.random.default_rng(node_index).random(2)
    return uv[:, ::-1] if vertical else uv


def _geometry(document, binary):
    """展开场景节点，并用原始低面数三角形投影，把细分开销限制在渲染面上。"""
    groups = defaultdict(list)
    occluders = []
    for index, transform in _world_matrices(document).items():
        node = document["nodes"][index]
        if "mesh" not in node:
            continue
        rotation = transform[:3, :3]
        translation = transform[:3, 3]
        for prim in document["meshes"][node["mesh"]]["primitives"]:
            material = prim["material"]
            name = document["materials"][material]["name"]
            attrs = prim["attributes"]
            vertices = _accessor(document, binary, attrs["POSITION"])
            normals = _accessor(document, binary, attrs["NORMAL"])
            indices = (_accessor(document, binary, prim["indices"]).astype(int)
                       if "indices" in prim else np.arange(len(vertices)))
            faces = indices.reshape(-1, 3)
            if name == "stairs-gypsum-soffit":
                vertices = _inset_soffit(vertices, normals)
            lo, hi = vertices.min(0), vertices.max(0)
            size = hi - lo
            box = (len(vertices) == 24 and len(faces) == 12 and np.all(size > 0)
                   and np.all((vertices == lo) | (vertices == hi)))
            # 木质和涂漆踢面延伸到相邻面板内，防止倒角后露出底壳亮缝。
            if (box and name.startswith(("stairs-tread-", "stairs-painted-riser"))
                    and size[0] > .75 and .1 < size[1] < .23 and .01 < size[2] < .026):
                vertices += np.sign(vertices - vertices.mean(0)) * [.002, .002, 0.]
            if name != "stairs-laminated-low-iron-glass":
                occluders.append((vertices @ rotation.T + translation)[faces])
            # 以米为单位的常规构件才做细分，避免毫米建模、节点缩放的板材耗尽内存。
            if box and name != "stairs-gypsum-soffit" and size.max() <= 12.:
                plate = np.sort(size)[1] > .11
                vertices, normals, faces = _rounded_box(
                    vertices, .002 if plate else .0009, .017 if plate else .085)
            uv = _material_uv(vertices, normals, name, index)
            normals = normals @ np.linalg.inv(rotation)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.e-10)
            groups[material].append((vertices @ rotation.T + translation, normals, uv, faces))
    # 同一材质合批，保留场景中多次实例化的栏杆与踏板，避免逐件提交绘制。
    merged = {}
    for key, parts in groups.items():
        positions, normals, uvs, faces = zip(*parts)
        offsets = np.cumsum([0] + [len(v) for v in positions[:-1]])
        merged[key] = (np.vstack(positions), np.vstack(normals), np.vstack(uvs),
                       np.vstack([f + offset for f, offset in zip(faces, offsets)]))
    return merged, np.vstack(occluders)


def _write_visual(stream, materials, groups, shade, images):
    """把分材质网格、遮蔽顶点色和本地贴图写为对齐的独立 GLB 2.0。"""
    result = dict(asset={"version": "2.0"}, meshes=[], nodes=[], scenes=[{"nodes": []}],
                  scene=0, materials=materials, images=[], textures=[], accessors=[], bufferViews=[])
    data = bytearray()

    def block(raw):
        """每块二进制按四字节对齐，视图长度不计填充。"""
        result["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(raw)))
        data.extend(raw)
        data.extend(b"\0" * (-len(data) % 4))
        return len(result["bufferViews"]) - 1

    def accessor(array, indices=False):
        """记录顶点、法向、颜色、UV 或三角形索引的格式及范围。"""
        array = np.ascontiguousarray(array, dtype="<u4" if indices else "<f4")
        if indices:
            array = array.reshape(-1, 1)
        entry = dict(bufferView=block(array.tobytes()), componentType=5125 if indices else 5126,
                     type="SCALAR" if indices else f"VEC{array.shape[1]}", count=len(array))
        if array.shape[1] == 3:
            entry.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        result["accessors"].append(entry)
        return len(result["accessors"]) - 1

    for name, raw in images.items():
        result["textures"].append(dict(source=len(result["images"])))
        result["images"].append(dict(bufferView=block(raw), mimeType="image/jpeg"))
    for material in materials:
        name = material["name"]
        props = material.setdefault("pbrMetallicRoughness", {})
        base = props.get("baseColorFactor", [1., 1., 1., 1.])
        # 本项目 Habitat-GS 的 PBR 默认直出，不会给线性底色再做显示伽马映射。
        color = [float(x) ** (1 / 2.2) for x in base[:3]]
        if name in _FINISHES:
            filename, color, _, _ = _FINISHES[name]
            props["baseColorTexture"] = {"index": list(images).index(filename)}
            props["roughnessFactor"] = max(.56, props.get("roughnessFactor", 1.))
        if name in ("stairs-powder-coated-steel", "stairs-stainless-316"):
            props["roughnessFactor"] = max(.5, props.get("roughnessFactor", 1.))
        props["baseColorFactor"] = [*color, base[-1]]
    offset = 0
    for material, (points, normals, uv, faces) in groups.items():
        colors = np.repeat(shade[offset:offset + len(points), None], 3, axis=1)
        offset += len(points)
        attrs = dict(POSITION=accessor(points), NORMAL=accessor(normals),
                     TEXCOORD_0=accessor(uv), COLOR_0=accessor(colors))
        prim = dict(mode=4, material=material, attributes=attrs, indices=accessor(faces, True))
        result["scenes"][0]["nodes"].append(len(result["nodes"]))
        result["nodes"].append(dict(mesh=len(result["meshes"])))
        result["meshes"].append(dict(primitives=[prim]))
    result["buffers"] = [dict(byteLength=len(data))]
    desc = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
    desc += b" " * (-len(desc) % 4)
    stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(desc), len(desc), b"JSON"))
    stream.write(desc)
    stream.write(struct.pack("<I4s", len(data), b"BIN\0"))
    stream.write(data)


def _build_visual(stream, document, binary, images):
    """仅首次生成缓存时引入遮蔽计算，普通导航及纯预检不启动编译。"""
    from src.stairs.occlusion import bake_stair_occlusion

    groups, triangles = _geometry(document, binary)
    shade = bake_stair_occlusion(triangles, np.vstack([g[0] for g in groups.values()]),
                                 np.vstack([g[1] for g in groups.values()]))
    _write_visual(stream, document["materials"], groups, shade, images)


def prepare_stair_visual(placement, scenarios):
    """按源资产及所用贴图缓存外观，原生模式或不适配的模型返回空以沿用原文件。"""
    if scenarios.get("stair_render_mode", "auto") == "original":
        return None
    path = Path(placement.asset.asset_path)
    document, binary = _read_glb(path)
    if not _supports_finish(document):
        return None
    names = {m["name"] for m in document["materials"]}
    images = {}
    digest = hashlib.sha256(_VISUAL_VERSION)
    digest.update(path.read_bytes())
    for name in sorted(names.intersection(_FINISHES)):
        filename = _FINISHES[name][0]
        raw = (_MATERIAL_DIR / f"{filename}_diff_1k.jpg").read_bytes()
        digest.update(raw)
        images[filename] = raw
    folder = Path(placement.navmesh_path).parent / "render"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{digest.hexdigest()}.glb"
    if target.is_file():
        size = target.stat().st_size
        with target.open("rb") as cached:
            if size > 28 and cached.read(12) == struct.pack("<4sII", b"glTF", 2, size):
                return target
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            _build_visual(stream, document, binary, images)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target
