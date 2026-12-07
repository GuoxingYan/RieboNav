"""生成 A 到 B 的差速机器人轨迹，并搜索反向 SMPL-X 行人的碰撞时间偏移。"""
import json
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import habitat_sim as hs
import magnum as mn
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.obstacles.pedestrians.collision import minimum_capsule_clearance
from src.navigation.motion import trapezoidal_speed_profile
from src.navigation.planner import quaternion_xyzw, yaw_quaternion

HERE = ROOT / "scripts"
NAVMESH = ROOT / "data/scene_fullres/wanda.navmesh"
INPUTS = ROOT / "data/point-to-point"
OUTPUT = ROOT / "outputs/point-to-point"
DRIVER = INPUTS / "pedestrian.driver.pkl"


def build_robot(pathfinder, points, fps=40, speed=1.2, acceleration=1.0, deceleration=1.0):
    """将一条直线分段按差速停止转向及线速度约束离散为同步位姿。"""
    dt = 1.0 / fps
    path = np.asarray(points, dtype=np.float64)
    delta = path[-1] - path[0]
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-8:
        raise ValueError("机器人起点与终点不能重合")
    direction = delta / distance
    projected = np.outer((path - path[0]) @ direction, direction) + path[0]
    if np.max(np.linalg.norm(path - projected, axis=1)) > 0.02:
        raise RuntimeError("点到点碰撞生成器仅支持直线 NavMesh 路径")
    yaw = math.atan2(-delta[0], -delta[2])
    speeds = trapezoidal_speed_profile(distance, speed, acceleration, deceleration, dt)
    positions = [path[0].copy()]
    for frame_speed in speeds:
        wanted = positions[-1] + direction * min(frame_speed * dt, speed * dt)
        actual = np.asarray(pathfinder.try_step(positions[-1].astype(np.float32), wanted.astype(np.float32)), dtype=np.float64)
        if np.linalg.norm(actual - wanted) > 1e-4:
            raise RuntimeError("机器人直线路径被 NavMesh 阻挡")
        positions.append(actual)
    if np.linalg.norm(positions[-1] - path[-1]) > 1e-3:
        raise RuntimeError("机器人轨迹未到达终点")
    return np.asarray(positions), yaw, dt


def root_capsule(position, yaw, radius=0.27, half_height=0.34):
    """用包围行人躯干的竖直胶囊表示机器人代理，供同步碰撞核验。"""
    center = np.asarray(position, dtype=np.float32)
    return np.concatenate((center + [0, -half_height, 0],
                           center + [0, half_height, 0],
                           np.asarray([radius], dtype=np.float32)))[None, :]


def main():
    """规划机器人轨迹，按逐帧 54 胶囊检测搜索真实碰撞时刻并写报告。"""
    waypoints = json.loads((INPUTS / "waypoints-robot.json").read_text(encoding="utf-8"))
    finder = hs.nav.PathFinder()
    if not finder.load_nav_mesh(str(NAVMESH)):
        raise RuntimeError(f"NavMesh 加载失败：{NAVMESH}")
    requested = hs.nav.ShortestPath()
    requested.requested_start = mn.Vector3(*waypoints[0])
    requested.requested_end = mn.Vector3(*waypoints[-1])
    if not finder.find_path(requested):
        raise RuntimeError("机器人 A 到 B 不可达")
    route = np.asarray(requested.points, dtype=np.float64)
    straight = float(np.linalg.norm(route[-1][[0, 2]] - route[0][[0, 2]]))
    if straight <= 10.0:
        raise RuntimeError(f"A-B 直线距离不足 10 米：{straight:.3f}m")
    robot_positions, robot_yaw, dt = build_robot(finder, route)
    with DRIVER.open("rb") as stream:
        pedestrian = pickle.load(stream)
    ped_capsules = np.asarray(pedestrian["proxy_capsules"], dtype=np.float32)
    ped_positions = np.asarray(pedestrian["transl"], dtype=np.float32)
    ped_fps = float(pedestrian["fps"])
    times = np.arange(len(robot_positions), dtype=np.float64) * dt
    offsets = np.arange(0.0, 8.001, dt)
    best = (float("inf"), None, None)
    for offset in offsets:
        indices = np.rint((times - offset) * ped_fps).astype(int)
        valid = (indices >= 0) & (indices < len(ped_capsules))
        if not valid.any():
            continue
        robot_frames = np.flatnonzero(valid)
        capsules_a = np.stack([root_capsule(robot_positions[i], robot_yaw) for i in robot_frames])
        capsules_b = ped_capsules[indices[valid]]
        # 使用与项目内 SMPL-X 实验相同的全部人体代理胶囊检测器。
        clearance = minimum_capsule_clearance(capsules_a, capsules_b)
        if clearance < best[0]:
            best = (clearance, float(offset), (robot_frames, indices[valid], capsules_a, capsules_b))
        if clearance < -0.01:
            break
    if best[2] is None or best[0] >= 0:
        raise RuntimeError(f"未找到真实代理胶囊碰撞，最小净距={best[0]:.4f}m")
    robot_frames, ped_indices, robot_caps, ped_caps = best[2]
    per_frame = []
    for i, (r, p, rc, pc) in enumerate(zip(robot_frames, ped_indices, robot_caps, ped_caps)):
        # 单帧数组沿用同一精确胶囊距离算法。
        clearance = minimum_capsule_clearance(rc[None], pc[None])
        if clearance < 0:
            per_frame.append({"robot_frame": int(r), "time_s": float(times[r]),
                              "pedestrian_frame": int(p), "clearance_m": float(clearance)})
    result = {
        "coordinate_frame": "Habitat Y-up, meters",
        "robot_model": "differential_drive",
        "robot_speed_mps": 1.2,
        "fps": 40,
        "A": route[0].tolist(), "B": route[-1].tolist(),
        "straight_distance_m": straight,
        "navmesh_geodesic_distance_m": float(requested.geodesic_distance),
        "robot_frames": len(robot_positions), "robot_duration_s": float(times[-1]),
        "pedestrian_model": "SMPL-X GaussianAvatar with 54 proxy capsules",
        "pedestrian_path_start": ped_positions[0].tolist(),
        "pedestrian_path_end": ped_positions[-1].tolist(),
        "pedestrian_fps": ped_fps,
        "pedestrian_time_offset_s": best[1],
        "minimum_capsule_clearance_m": float(best[0]),
        "collision_frame_count": len(per_frame),
        "collisions": per_frame[:100],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT / "robot_trajectory.npz", positions=robot_positions,
                         yaw=np.full(len(robot_positions), robot_yaw), times=times)
    (OUTPUT / "collision_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
