"""从碰撞网格的离地障碍提取局部边缘，独立复核路口结构与转后延伸。"""
from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from src.vln.roads import left_of


# 方向需要由同一侧足够长、贴近出口且与出口平行的实测边缘支撑。
MIN_EDGE_M = 1.75
MIN_SUPPORT = 0.43
MAX_ANGLE_DEG = 12.
EXTRA_M = 1.5


def obstacle_mask(grid, mesh):
    """按最近导航面高程投影离地障碍，分块读取 PLY，避免装入全部面片。"""
    from plyfile import PlyData

    data = PlyData.read(str(mesh), mmap="r", known_list_len={"face": {"vertex_indices": 3}})
    vertices = data["vertex"].data
    reference = cKDTree(grid.vertices[:, [0, 2]])
    # 仅估计障碍栅格所需的局部地面高度，最终轨迹的高度仍由 PathFinder 给出。
    height = np.empty_like(grid.distance, dtype=np.float32)
    rows, cols = height.shape
    for start in range(0, rows, 100):
        z, x = np.mgrid[start:min(start + 100, rows), :cols]
        points = grid.base + np.stack([x, z], axis=-1) * grid.resolution
        ids = reference.query(points, k=3)[1]
        height[start:start+100] = grid.vertices[ids, 1].mean(axis=2)
    weight = np.zeros_like(grid.distance)
    for start in range(0, len(vertices), 500_000):
        block = vertices[start:start+500_000]
        xz = np.column_stack([block["x"], block["z"]])
        x, z = np.rint((xz - grid.base) / grid.resolution).astype(int).T
        valid = (x >= 0) & (x < cols) & (z >= 0) & (z < rows)
        x, z = x[valid], z[valid]
        above = block["y"][valid] - height[z, x]
        # 高过机身很多的稀疏树冠只作为弱证据，减小悬空结构的影响。
        keep = (above >= 0.17) & (above < 3)
        np.add.at(weight, (z[keep], x[keep]), np.where(above[keep] < 1.5, 1., 0.25))
    return gaussian_filter(weight, 0.85) > 0.65


def _axis(grid, site):
    """用四倍角合并垂直与平行的墙线，低一致性区域仍须逐臂通过实际障碍检查。"""
    x, z = np.rint((site.center - grid.base) / grid.resolution).astype(int)
    r = round(10 / grid.resolution)
    mask = grid.obstacles[max(0, z-r):z+r, max(0, x-r):x+r]
    dz, dx = np.gradient(gaussian_filter(mask.astype(float), 2))
    weight = dx**2 + dz**2
    if weight.sum() < 1e-6:
        raise ValueError("附近缺少可验证的障碍边界")
    axis = np.sum(weight * np.exp(4j * np.arctan2(dz, dx))) / weight.sum()
    angles = np.arctan2(site.directions[:, 1], site.directions[:, 0])
    base = np.angle(axis if abs(axis) >= 0.20 else np.exp(4j * angles).mean()) / 4
    bins = np.rint((angles - base) / (np.pi / 2))
    axes = base + bins * (np.pi / 2)
    if (len(np.unique(bins % 4)) != len(bins)
            or np.max(np.abs(axes - angles)) > np.deg2rad(40)):
        raise ValueError("分支与周边建筑或障碍的主方向不一致")
    return np.column_stack([np.cos(axes), np.sin(axes)])


def _continuous(flags):
    """测量两侧分别能连续跟随多长的平行边界，间断空洞不能累加。"""
    last = np.maximum.accumulate(np.where(flags, -1, np.arange(flags.shape[1])[None, :, None]),
                                 axis=1)
    count = (np.arange(flags.shape[1])[None, :, None] - last).max(axis=1)
    # N 个连续测点只覆盖 N-1 个采样间隔。
    return np.maximum(count - 1, 0) * 0.25


def _clear(grid, points):
    """同时保留导航面余量和碰撞网格约束，考虑重建噪声与底盘半径。"""
    return ((grid.clearance(points) > 0.15)
            & (grid.sample(grid.wall_distance, points) >= grid.wall_margin))


def forward_clearance(grid, goal, direction):
    """自停车点沿行驶方向每 5 厘米复查一次，返回连续通过的长度，最多探测 8 米。"""
    stations = np.arange(161) * 0.05
    points = np.asarray(goal) + stations[:, None] * direction
    count = np.logical_and.accumulate(_clear(grid, points)).sum()
    return float(stations[max(0, count - 1)])


def _sections(grid, centers, direction, reach):
    """沿射线每 25 厘米采样一次，两侧按 15 厘米间隔测量第一处离地障碍。"""
    stations = np.arange(0, reach + 5.01, 0.25)
    points = centers[:, None, :] + stations[:, None] * direction
    clear = _clear(grid, points)
    available = np.logical_and.accumulate(clear, axis=1)
    offsets = np.arange(0.30, 5.61, 0.15)
    normal = left_of(direction)
    across = np.array([-1, 1])[:, None, None] * normal * offsets[:, None]
    hits = grid.sample(grid.obstacles, points[:, :, None, None, :] + across)
    width = np.where(hits.any(axis=-1), offsets[hits.argmax(axis=-1)], np.nan)
    return stations, points, available, width


def _parallel_sections(stations, width, available, length):
    """将实测边缘分解为与车道平行的连续区间，保留左右侧各自的距离。"""
    valid = ((stations >= 2.5) & (stations <= length + 2.5) & available)
    sections = np.ma.masked_invalid(np.where(valid[:, :, None], width, np.nan))
    med = np.ma.median(sections, axis=1).filled(np.nan)
    match = valid[:, :, None] & (np.abs(width - med[:, None]) < 0.38)
    support = match.sum(axis=1) / np.maximum(valid.sum(axis=1)[:, None], 1)
    return med, match, support


def _fit_edges(stations, points, widths, direction, match, support, span):
    """对连续命中点做独立直线拟合，斜穿路口时不能靠一条人为平行线通过复核。"""
    edges = []
    for i, sign in enumerate((-1, 1)):
        changes = np.diff(np.r_[0, match[:, i], 0])
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            s = stations[start:end]
            length = float(s[-1] - s[0])
            if length < MIN_EDGE_M:
                continue
            offsets = widths[start:end, i]
            slope, intercept = np.polyfit(s, offsets, 1)
            error = float(np.rad2deg(np.arctan(abs(slope))))
            if error > MAX_ANGLE_DEG:
                continue
            # 只画拟合实际采样值的线，保留左右侧的相对距离供独立复算。
            ends = (s[[0, -1]] * slope + intercept)[:, None]
            line = points[[start, end-1]] + sign * ends * left_of(direction)
            near_stop = s[0] <= span + 1.25 and s[-1] >= span - 0.75
            edges.append({"side": "right" if i == 0 else "left", "line_xz": line.tolist(),
                          "samples": len(s), "span_m": length, "angle_error_deg": error,
                          "start_m": float(s[0]), "offsets_m": offsets.tolist(),
                          "supports_axis": bool(support[i] >= MIN_SUPPORT and near_stop)})
    return edges


def boundary_evidence(grid, task):
    """保存每条分支朝向及支撑它的真实障碍段，供回放和质检复查。"""
    if task["type"] != "junction":
        return []
    c = np.asarray(task["center"])
    result = []
    for arm in task["arms"]:
        delta = arm - c
        span = round(float(np.linalg.norm(delta) - EXTRA_M), 3)
        direction = delta / np.linalg.norm(delta)
        stations, points, available, widths = _sections(grid, c[None], direction, span)
        extra = forward_clearance(grid, c + span * direction, direction)
        if not available[0, round((span + EXTRA_M) * 4)] or extra < EXTRA_M:
            raise ValueError("出口前方延伸复查未通过")
        _, match, support = _parallel_sections(stations, widths, available, span)
        lengths = _continuous(match)[0]
        edges = _fit_edges(stations, points[0], widths[0], direction, match[0], support[0], span)
        if not any(e["supports_axis"] for e in edges):
            raise ValueError("未找到支撑分支方向的连续障碍段")
        result.append({"axis_end_xz": arm, "extra_clear_m": extra,
                       "parallel_m": lengths.tolist(), "support": support[0].tolist(),
                       "edges": edges})
    return result


def _measure_arm(grid, cameras, limit, centers, direction, reach):
    """沿同一方向测量多个候选，检查停车点前方余量、侧墙平行程度和居中偏差。"""
    stations, points, available, width = _sections(grid, centers, direction, reach)
    distances = cameras.query(points)[0]
    scores = np.full(len(centers), np.inf)
    lengths = np.zeros(len(centers))
    for length in np.arange(5.0, reach + 2.51, 0.5):
        # 允许单臂随局部通道长短变化，禁止选到沿当前方向再走 1.5 米即被阻断的出口。
        near = distances[:, stations <= length]
        ids = np.flatnonzero(available[:, round((length + EXTRA_M) * 4)] & (near.max(axis=1) < limit))
        if not len(ids):
            continue
        med, match, support = _parallel_sections(stations, width[ids], available[ids], length)
        runs = _continuous(match)
        near_end = match[:, (stations >= length-0.75) & (stations <= length+1.25)]
        # 同一侧必须既有连续边缘又有足够覆盖率，不能靠两边的孤立点拼成一条假路。
        supported = ((support >= MIN_SUPPORT) & (runs >= MIN_EDGE_M)
                     & near_end.any(axis=1)).any(axis=1)
        bias = np.abs(np.diff(np.nan_to_num(med, nan=4.0), axis=1)).ravel()
        cost = (0.5*bias + 0.5*near[ids].mean(axis=1) + 0.3*near[ids].max(axis=1)
                - support.sum(axis=1) - 0.1*runs.max(axis=1) + 0.18*abs(length-reach))
        better = supported & (cost < scores[ids])
        scores[ids[better]] = cost[better]
        lengths[ids[better]] = length
    return scores, lengths


def align_junction(grid, site, cameras, limit):
    """在实际障碍主方向附近独立拟合各臂，联合选取共用交点与有边界支持的出口。"""
    axes = _axis(grid, site)
    steps = np.arange(-2.5, 2.51, 0.25)
    centers = site.center + np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    centers = centers[grid.clearance(centers) > 0.75]
    if not len(centers):
        raise ValueError("交点附近净空不足")
    scores = 0.30 * np.linalg.norm(centers - site.center, axis=1)
    lengths, directions = [], []
    for axis in axes:
        cost = np.full(len(centers), np.inf)
        span = np.zeros(len(centers))
        heading = np.zeros_like(centers)
        for angle in np.deg2rad([0, -3, 3, -6, 6]):
            vec = axis * np.cos(angle) + left_of(axis) * np.sin(angle)
            loss, arm = _measure_arm(grid, cameras, limit, centers, vec, site.reach)
            loss += 4 * abs(angle)
            improve = loss < cost
            cost[improve] = loss[improve]
            span[improve] = arm[improve]
            heading[improve] = vec
        lengths.append(span)
        directions.append(heading)
        scores += cost
    if not np.isfinite(scores).any():
        raise ValueError("出口缺少连续平行边界或停车点前方被阻断")
    best = scores.argmin()
    return replace(site, center=centers[best], directions=np.asarray(directions)[:, best],
                   lengths=np.asarray(lengths)[:, best], score=float(scores[best]))
