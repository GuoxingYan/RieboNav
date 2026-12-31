"""从同一入口生成道路遵从示范，用最终本体轨迹检查出口、禁区和高斯采集覆盖。"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from src.navigation.motion_primitives import motion_smoothness, time_parameterize_path
from src.vln.boundaries import (EXTRA_M, align_junction, boundary_evidence, forward_clearance,
                                front_barrier)
from src.vln.roads import branch_name, left_of


@dataclass
class Demonstration:
    """保留原始贴地参考线、最终本体时间轴和独立可复核的任务条件。"""

    path: np.ndarray
    frames: list
    task: dict
    checks: dict
    capture: np.ndarray
    boundaries: list | None = None


def _zone(center, forward, start, end, lo, hi):
    """以相对于入口或出口的纵向和左向范围描述矩形区域。"""
    return {"origin": center.tolist(), "forward": forward.tolist(),
            "bounds": [[float(start), float(lo)], [float(end), float(hi)]]}


def in_zone(points, zone, radius=0.0):
    """逐段裁剪到按底盘半宽保守外扩的禁区，避免两帧之间穿越而漏报。"""
    forward = zone["forward"]
    coords = (np.asarray(points) - zone["origin"]) @ np.array([forward, left_of(forward)]).T
    lower, upper = np.asarray(zone["bounds"])
    lower, upper = lower - radius, upper + radius
    start, delta = coords[:-1], np.diff(coords, axis=0)
    parallel = np.abs(delta) < 1e-10
    outside = parallel & ((start < lower) | (start > upper))
    denom = np.where(parallel, 1, delta)
    a, b = (lower - start) / denom, (upper - start) / denom
    enter = np.where(parallel, 0, np.minimum(a, b)).max(axis=1)
    leave = np.where(parallel, 1, np.maximum(a, b)).min(axis=1)
    return bool(np.any(~outside.any(axis=1) & (np.maximum(enter, 0) <= np.minimum(leave, 1))))


def _crossing(points, gate):
    """要求从内向外穿过有限截面，给出刚通过后的观测帧号。"""
    forward = gate["forward"]
    axis = (points - gate["origin"]) @ np.array([forward, left_of(forward)]).T
    (station, lo), (_, hi) = gate["bounds"]
    s, side = axis.T
    crossings = np.flatnonzero((s[:-1] < station) & (s[1:] >= station))
    for i in crossings:
        ratio = (station - s[i]) / (s[i + 1] - s[i])
        if lo <= side[i] + ratio * (side[i+1] - side[i]) <= hi:
            return int(i + 1)
    raise ValueError("未按前进方向通过指定出口")


def check_task(points, task, radius):
    """检查禁区、目标出口、靠边持续性及终点，返回主步骤的观测分界帧。"""
    xz = np.asarray(points, dtype=float)
    if len(xz) < 3 or not np.isfinite(xz).all():
        raise ValueError("本体轨迹无效")
    for name, zone in task["forbidden"].items():
        if in_zone(xz, zone, radius):
            raise ValueError(f"轨迹进入禁区 {name}")
    if np.linalg.norm(xz[0] - task["start"]) > 0.05:
        raise ValueError("起点与任务不符")
    if task["type"] == "junction":
        at = _crossing(xz, task["entry"])
        passed = _crossing(xz, task["exit"])
        if passed <= at:
            raise ValueError("路口入口和出口顺序错误")
        if branch_name(task["entry"]["forward"], task["exit"]["forward"]) != task["choice"]:
            raise ValueError("路口方向与目标不符")
        # 通过截面后必须保持在出口轴线附近，避免只在截面上命中、随后斜穿空地。
        forward = task["exit"]["forward"]
        follow = xz[passed:] - task["center"]
        if (np.abs(follow @ left_of(forward)).max() > 0.20
                or np.any(np.diff(follow @ forward) < -1e-5)):
            raise ValueError("通过出口后偏离通道方向")
    else:
        forward = task["forward"]
        s, side = ((xz - task["start"]) @ np.array([forward, left_of(forward)]).T).T
        at = int(np.searchsorted(s, task["merge_m"]))
        if at >= len(xz) - 1 or np.any(np.diff(s) < -1e-5):
            raise ValueError("未沿道路前进")
        if np.abs(side[at:] - task["offset_m"]).max() > 0.16:
            raise ValueError("未持续保持指定路侧")
        passed = at
    if np.linalg.norm(xz[-1] - task["goal"]) > 0.30:
        raise ValueError("未在规定区域停车")
    return at, passed


def _exits(grid, site, approach):
    """以入口为基准枚举实际可选出口，含歧义的分支整体放弃。"""
    forward = -site.directions[approach]
    gates = {}
    for i, direction in enumerate(site.directions):
        if i == approach:
            continue
        name = branch_name(forward, direction)
        if not name or name in gates:
            return {}
        length = site.arm_length(i)
        station = max(3., length - 3.)
        right, left = grid.cross_section((site.center + direction * station)[None], direction)[0]
        gates[name] = _zone(site.center, direction, station, length + 1, -right, left)
    return gates


def _junction_geometry(site):
    """按路臂原始顺序保留出口与延伸段，使入口编号和独立复核证据一一对应。"""
    return {"type": "junction", "center": site.center.tolist(),
            "arms": [(site.center + d * (site.arm_length(i) + EXTRA_M)).tolist()
                     for i, d in enumerate(site.directions)]}


def valid_approaches(evidence):
    """近墙短臂只能出发，其他所有出口须同时成立，不能删掉一个选项制造单解。"""
    blocked = {i for i, arm in enumerate(evidence) if arm["front_barrier"] is not None}
    return [i for i in range(len(evidence)) if not blocked - {i}]


def junction_paths(grid, site, approach):
    """固定同一条接近段，平滑过渡至不同出口，所有未选出口均视为禁入。"""
    forward = -site.directions[approach]
    length = site.arm_length(approach)
    entry = _zone(site.center, forward, -min(3.5, length - 1), 0, -1.0, 1.0)
    gates = _exits(grid, site, approach)
    for name, gate in gates.items():
        direction = np.asarray(gate["forward"])
        reach = gate["bounds"][1][0] - 1
        s = np.linspace(-length, reach, round((length + reach) / 0.04) + 1)
        # 积分平滑的方向过渡，端部严格回到两条射线，二阶连续且无原地调头。
        blend = min(2.6, length * 0.45)
        u = np.clip((s + blend) / (2 * blend), 0, 1)
        out = 2 * blend * (u**3 - 0.5 * u**4) + np.maximum(s - blend, 0)
        path = site.center + (s - out)[:, None] * forward + out[:, None] * direction
        yield path, {**_junction_geometry(site),
                     "choice": name, "entry": entry, "exit": gate,
                     "forbidden": {k: v for k, v in gates.items() if k != name}}


def lane_paths(grid, site, approach):
    """在同一中线起点平滑驶向选定路侧，中央三分之一作为公共过渡带。"""
    forward = site.directions[approach]
    s = np.linspace(0, 2 * site.reach, int(50 * site.reach) + 1)
    center = site.center + (s - site.reach)[:, None] * forward
    margins = grid.cross_section(center, forward)
    offset = min(site.half_width * 0.61, 1.3, margins.min() - 0.21)
    merge = min(5.5, 1.05 * site.reach)
    u = np.clip((s - 0.7) / (merge - 0.7), 0, 1)
    ramp = u**3 * (10 + u * (-15 + 6*u))
    width = site.half_width
    for name, sign in (("left", 1), ("center", 0), ("right", -1)):
        forbidden = {}
        if sign:
            side = "right" if sign > 0 else "left"
            limits = sorted([-sign * width / 3, -sign * (margins.max() + 1)])
            forbidden[side] = _zone(center[0], forward, -1, s[-1] + 1, *limits)
        path = center + (sign * offset * ramp)[:, None] * left_of(forward)
        yield path, {"type": "corridor", "choice": name, "forward": forward.tolist(),
                     "center": site.center.tolist(), "half_width_m": float(width),
                     "merge_m": float(merge), "offset_m": float(sign * offset),
                     "forbidden": forbidden}


def _ground(pathfinder, island, heights, vertices, xz):
    """用同岛邻近顶点初始化高度，只从导航面取高程，不允许横向挪动路径。"""
    guess = vertices[heights.query(xz)[1], 1]
    xyz = np.column_stack((xz[:, 0], guess, xz[:, 1])).astype(np.float32)
    snapped = np.array([np.asarray(pathfinder.snap_point(p, island)) for p in xyz])
    if not np.isfinite(snapped).all() or np.linalg.norm(
            snapped[:, [0, 2]] - xz, axis=1).max() > 0.015:
        raise ValueError("候选偏离可通行区域")
    if np.abs(np.diff(snapped[:, 1])).max() > 0.12:
        raise ValueError("高度突变或出现投影重叠")
    y = gaussian_filter1d(snapped[:, 1].astype(float), 5, mode="nearest")
    return np.column_stack((xz[:, 0], y, xz[:, 1]))


def _demonstrate(path, task, pathfinder, config, prior, camera_xyz):
    """按项目底盘约束计时并在最终逐帧轨迹上复查通行、采集距离与语言条件。"""
    from src.navigation.planner import frames_within_navmesh

    frames = time_parameterize_path(path, config)
    if not frames_within_navmesh(pathfinder, frames):
        raise ValueError("最终轨迹超出 NavMesh")
    xyz = np.array([f[0] for f in frames])
    xz = xyz[:, [0, 2]]
    camera = xyz + [0, config["motion"]["camera_height_m"], 0]
    capture = prior["tree"].query(xz)[0]
    capture_xyz = camera_xyz.query(camera)[0]
    limit = config["navigation"]["camera_trajectory_buffer_m"]
    if capture.max() > limit or capture_xyz.max() > config["road_vln"]["max_camera_3d_m"]:
        raise ValueError("最终相机超出采集距离上限")
    task.update(start=path[0, [0, 2]].tolist(), goal=path[-1, [0, 2]].tolist())
    at, passed = check_task(xz, task, config["navmesh"]["agent_width_m"] / 2)
    heading = np.asarray(task["exit"]["forward"] if "exit" in task else task["forward"])
    yaw = frames[-1][1]
    if np.dot(heading, [-math.sin(yaw), -math.cos(yaw)]) < math.cos(math.radians(5)):
        raise ValueError("停车朝向偏离道路方向")
    task.update(decision_frame=at, completion_frame=passed)
    smooth = motion_smoothness(frames, config["motion"]["fps"])
    if smooth["in_place_turn_count"]:
        raise ValueError("道路路线不应原地转向")
    checks = {"all_steps_navigable": True, "forbidden_zone_hits": 0,
              "length_m": float(np.linalg.norm(np.diff(xz, axis=0), axis=1).sum()),
              "max_capture_xz_m": float(capture.max()),
              "mean_capture_xz_m": float(capture.mean()),
              "max_capture_3d_m": float(capture_xyz.max()), "motion": smooth}
    nav = config["navigation"]
    if not nav["min_route_length_m"] <= checks["length_m"] <= nav["max_route_length_m"]:
        raise ValueError("最终里程超出导航配置范围")
    return Demonstration(path, frames, task, checks, capture)


def plan_groups(grid, sites, pathfinder, island, config, prior, *, previous=()):
    """按地点成组接收所有选择，补查时复用之前的合格组和地点去重信息。"""
    heights = cKDTree(grid.vertices[:, [0, 2]])
    camera_xyz = cKDTree(prior["positions"])
    selected, rejected = [], []
    settings = config["road_vln"]
    for kind, builder in (("junction", junction_paths), ("corridor", lane_paths)):
        accepted = [group for group in previous if group[0].task["type"] == kind]
        selected.extend(accepted)
        # 某个地点可能只有非零编号的入口可用，补查仍按地点去重。
        centers = list({g[0].task["site_id"]: np.asarray(g[0].task["center"])
                        for g in accepted}.values())
        for site in sites[kind][:config["navigation"]["sample_attempts"]]:
            if len(centers) >= settings[kind + "_count"]:
                break
            if any(np.linalg.norm(site.center - c) < 1.6 * site.reach for c in centers):
                continue
            evidence = []
            approaches = range(len(site.directions))
            if kind == "junction":
                try:
                    site = align_junction(grid, site, prior["tree"],
                                          config["navigation"]["camera_trajectory_buffer_m"])
                    evidence = boundary_evidence(grid, _junction_geometry(site))
                except ValueError as exc:
                    rejected.append({"type": kind, "center": site.center.tolist(),
                                     "reason": str(exc)})
                    continue
                if any(np.linalg.norm(site.center - c) < 1.6 * site.reach for c in centers):
                    continue
                approaches = valid_approaches(evidence)
                for i in range(len(evidence)):
                    if i not in approaches:
                        rejected.append({"type": kind, "center": site.center.tolist(), "approach": i,
                                         "reason": "目标出口前方有横跨通道的近墙",
                                         "blocked_exits": {j: e["front_barrier"] for j, e in
                                                           enumerate(evidence) if j != i and e["front_barrier"]}})
                if not approaches:
                    continue
            groups = []
            for approach in approaches:
                group = []
                try:
                    for xz, task in builder(grid, site, approach):
                        if grid.sample(grid.wall_distance, xz).min() < grid.wall_margin:
                            raise ValueError("路线离碰撞网格的离地障碍过近")
                        heading = task["exit"]["forward"] if "exit" in task else task["forward"]
                        extra = forward_clearance(grid, xz[-1], heading)
                        if extra < EXTRA_M:
                            raise ValueError("停车点前方的道路延伸不足")
                        if kind == "corridor" and front_barrier(grid, xz[-1], heading):
                            raise ValueError("直路停车点前方有横跨通道的近墙")
                        # 末端延伸不写入训练轨迹，独立核对它确实位于同一连通岛。
                        extension = xz[-1] + np.linspace(0, EXTRA_M, 31)[:, None] * heading
                        _ground(pathfinder, island, heights, grid.vertices, extension)
                        path = _ground(pathfinder, island, heights, grid.vertices, xz)
                        demo = _demonstrate(path, task, pathfinder, config, prior, camera_xyz)
                        demo.boundaries = evidence
                        demo.checks["forward_clear_m"] = extra
                        group.append(demo)
                    if len(group) < 2:
                        raise ValueError("可区分的出口不足")
                    # 同一路口或直路的正反向、全部分支共用一个地点标识。
                    for demo in group:
                        demo.task.update(site_id=f"{kind}_{len(centers):02d}", approach=approach)
                    groups.append(group)
                except (ValueError, RuntimeError) as exc:
                    rejected.append({"type": kind, "center": site.center.tolist(),
                                     "approach": approach, "reason": str(exc)})
                    break
            if len(groups) == len(approaches):
                centers.append(site.center)
                selected.extend(groups)
    return selected, rejected
