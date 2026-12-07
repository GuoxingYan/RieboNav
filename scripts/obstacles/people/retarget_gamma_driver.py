"""把 Habitat-GS 发布的 SMPL-X 步态适配到万达 NavMesh，并重烘焙渲染与碰撞数据。"""

import argparse
import hashlib
import importlib
import json
import os
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from habitat_sim.nav import PathFinder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCENE = ROOT / "data/scene_fullres"
NAVMESH = SCENE / "wanda.navmesh"
AVATARS = Path(os.environ.get("CLOUDROBO_AVATAR_ROOT", ROOT / "data/avatars"))
REFERENCE = ROOT / "data/avatars/scene01.driver.pkl"
REFERENCE_HASH = "a614eea6fa73e5693106c25f5ab840ecd847ca8c499d3c7899ba07352e81125f"
WAYPOINTS = np.array([
    [-33.133129, 10.906756, 7.432314],
    [-32.668430, 10.905681, 1.150493],
    [-34.512264, 10.935548, -4.297000],
], dtype=np.float32)

def _load_upstream():
    """按可配置的 Habitat-GS 源码位置加载上游轨迹工具。"""
    habitat_root = Path(os.environ.get("CLOUDROBO_HABITAT_GS_ROOT", ROOT / "habitat-gs"))
    sys.path.insert(0, str(habitat_root / "tools_gs"))
    return importlib.import_module("generate_trajectory")


def load_reference():
    """只解包与官方发布记录中的 SHA-256 相符的参考文件。"""
    raw = REFERENCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_HASH:
        raise ValueError("参考步态与发布记录的 SHA-256 不一致")
    return pickle.loads(raw)


def load_navmesh():
    """打开与全质量裁剪高斯处于同一坐标系的万达 NavMesh。"""
    finder = PathFinder()
    if not finder.load_nav_mesh(str(NAVMESH)):
        raise RuntimeError(f"无法打开 NavMesh {NAVMESH}")
    return finder


def capsule_navmesh_clearance(finder, capsules):
    """遍历每个代理胶囊的轴线采样点，计算相对 NavMesh 边缘的最小剩余净距。"""
    clearance = float("inf")
    for frame in capsules:
        for capsule in frame:
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
                point = capsule[:3] + fraction * (capsule[3:6] - capsule[:3])
                distance = float(finder.distance_to_closest_obstacle(point, 2.0))
                clearance = min(clearance, distance - float(capsule[6]))
    return clearance


def check_path(finder, path):
    """密采样检查整条路线的净宽，避免人物中心贴着可行区边界。"""
    upstream = _load_upstream()
    samples, clearances = upstream._sample_path_clearances(finder, path, 0.15, 2.0)
    if float(clearances.min()) < 0.4:
        raise ValueError(f"路线最窄净距不足 0.4 m：{clearances.min():.3f} m")
    for point in samples:
        snapped = np.asarray(finder.snap_point(point))
        if not np.all(np.isfinite(snapped)) or np.linalg.norm(snapped - point) > 0.1:
            raise ValueError(f"路线采样点偏离 NavMesh：{point.tolist()}")
    return float(clearances.min())


def bake(reference, finder, path, output):
    """沿新路径保留参考步态的累计进度和局部姿势，重算 SMPL-X 与代理胶囊。"""
    import torch
    upstream = _load_upstream()
    clearance = check_path(finder, path)
    path = upstream._subdivide_path(path, 0.6)
    transl, tangents, raw_length, length, scale = upstream._fit_translations_to_path(
        reference["transl"], path, up_axis=1, heading_lookahead=0.85,
    )
    orient = upstream._rotvecs_from_path_tangents(tangents, up_axis=1)
    body = reference["body_pose"]
    left = reference["left_hand_pose"]
    right = reference["right_hand_pose"]
    gender = reference["gender"]
    betas = reference["betas"]
    fps = float(reference["fps"])
    model_dir = str(AVATARS / "smplx")
    proxy_model = upstream._build_proxy_model(model_dir, "smplx", gender)
    joints = upstream._load_proxy_rest_joints(proxy_model, "smplx", betas)
    joint_names = upstream._resolve_proxy_joint_names("smplx", len(joints))
    urdf = upstream._build_proxy_urdf(joints, proxy_model.parents.cpu().numpy(), joint_names)
    urdf_path = output.with_suffix(".urdf")
    ET.ElementTree(urdf).write(urdf_path, encoding="utf-8", xml_declaration=True)
    capsules = upstream._precompute_proxy_capsules(
        str(urdf_path), "smplx", joints[0], transl, orient, body, left, right,
    )
    # 把落地修正烘焙进所有位置，渲染和碰撞在同一个世界坐标系下消费数据。
    sole = (np.minimum(capsules[..., 1], capsules[..., 4]) - capsules[..., 6]).min(axis=1)
    lift = float(np.median(transl[:, 1] - sole) + 0.02)
    transl[:, 1] += lift
    capsules[..., (1, 4)] += lift
    mats = upstream._precompute_joint_mats(
        transl, orient, body, left, right, betas, gender, model_dir, "smplx",
        device=torch.device("cuda"), batch_size=64,
    )
    frames = len(transl)
    if mats.shape != (frames, 55, 4, 4) or capsules.shape != (frames, 54, 7):
        raise ValueError(f"驱动数据形状异常 {mats.shape} {capsules.shape}")
    if not (np.isfinite(mats).all() and np.isfinite(capsules).all() and (capsules[..., 6] > 0).all()):
        raise ValueError("驱动数据存在非有限值或非正半径")
    if not np.allclose(mats[..., 3, :], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("关节矩阵末行不是齐次变换格式")
    capsule_clearance = capsule_navmesh_clearance(finder, capsules)
    if capsule_clearance < 0.0:
        raise ValueError(f"人体代理胶囊越出 NavMesh，最小剩余净距 {capsule_clearance:.3f} m")
    data = dict(reference, transl=transl, global_orient=orient, navmesh_path=path,
                root_height_above_navmesh_m=float(transl[0, 1] - path[0, 1]),
                joint_mats=mats, proxy_capsules=capsules)
    output.write_bytes(pickle.dumps(data))
    report = {
        "source": "habitat-gs:scene01.driver.pkl-retarget",
        "frames": frames, "fps": fps, "path_length_m": length,
        "source_length_m": raw_length, "distance_scale": scale,
        "path_min_edge_clearance_m": clearance, "floor_lift_m": lift,
        "proxy_capsule_min_navmesh_clearance_m": capsule_clearance,
        "joint_mats_shape": list(mats.shape), "proxy_capsules_shape": list(capsules.shape),
        "path_start": path[0].tolist(), "path_end": path[-1].tolist(),
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return data


def main():
    """按指定起点、途经点和终点烘焙单人驱动文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/dynamic-pedestrians/single.driver.pkl")
    parser.add_argument("--waypoints", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    finder = load_navmesh()
    waypoints = WAYPOINTS
    if args.waypoints:
        waypoints = np.asarray(json.loads(args.waypoints.read_text(encoding="utf-8")), dtype=np.float32)
    if waypoints.ndim != 2 or waypoints.shape[1] != 3 or len(waypoints) < 2:
        raise ValueError("waypoints 必须是至少含两个三维点的数组")
    upstream = _load_upstream()
    path = upstream._build_navmesh_path(finder, waypoints[0], waypoints[1:-1], waypoints[-1])
    bake(load_reference(), finder, path, args.output)


if __name__ == "__main__":
    main()
