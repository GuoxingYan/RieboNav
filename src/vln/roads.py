"""从单层 NavMesh 提名连续道路和真实分离的分支，相机轨迹仅用于覆盖筛选。"""
from dataclasses import dataclass
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class Site:
    """记录局部道路中心、各臂向外方向以及从中心到截面的探测距离。"""

    center: np.ndarray
    directions: np.ndarray
    reach: float
    score: float
    half_width: float = 0.0
    lengths: np.ndarray | None = None

    def arm_length(self, index):
        """返回由两侧障碍物验证的可用长度，粗筛时各臂等长。"""
        return self.reach if self.lengths is None else float(self.lengths[index])


class RoadGrid:
    """将选中连通岛的三角形投影到 XZ 平面，距离单位为米。"""

    def __init__(self, triangles, resolution=0.10):
        """保留完整边界和内部空洞，防止采集区域的裁切制造分叉。"""
        vertices = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
        if not len(vertices) or not np.isfinite(vertices).all() or resolution <= 0:
            raise ValueError("道路提取需要有效的导航三角形和正栅格分辨率")
        self.resolution = resolution
        self.vertices = vertices.reshape(-1, 3)
        xz = vertices[:, :, [0, 2]]
        self.base = xz.min((0, 1)) - 1
        pixels = np.rint((xz - self.base) / resolution).astype(int)
        size = pixels.max((0, 1)) + 1 + math.ceil(1 / resolution)
        if int(size[0]) * int(size[1]) > 25_000_000:
            raise ValueError("单岛投影范围过大，请分区生成")
        mask = Image.new("L", tuple(size))
        draw = ImageDraw.Draw(mask)
        for triangle in pixels:
            draw.polygon(triangle.ravel().tolist(), fill=1)
        self.mask = mask
        self.distance = distance_transform_edt(np.asarray(mask)) * resolution
        self.obstacles = None

    def attach_obstacles(self, mask, margin=0.5):
        """用底盘净空约束实测离地障碍，不改动原始导航面。"""
        if np.shape(mask) != self.distance.shape or not np.isfinite(margin) or margin <= 0:
            raise ValueError("障碍图尺寸必须匹配导航面，车体到障碍的距离要求必须为正")
        self.obstacles = np.asarray(mask, dtype=bool)
        self.wall_margin = margin
        self.wall_distance = distance_transform_edt(~self.obstacles) * self.resolution

    def clearance(self, xz):
        """返回到机器人中心可通行边界的近似距离，地图外取零。"""
        return self.sample(self.distance, xz)

    def sample(self, values, xz):
        """在与导航面同分辨率的栅格中采样世界坐标。"""
        i, j = np.moveaxis(np.rint((xz - self.base) / self.resolution).astype(int), -1, 0)
        h, w = self.distance.shape
        return values[j.clip(0, h - 1), i.clip(0, w - 1)]

    def cross_section(self, positions, direction):
        """沿法线找两侧最近边界，返回相对行进方向的右、左余宽。"""
        distances = np.arange(0.1, 6.1, 0.1)
        offsets = np.array([-1, 1])[:, None, None] * distances[:, None] * left_of(direction)
        outside = self.clearance(positions[:, None, None, :] + offsets) == 0
        return np.argmax(np.pad(outside, ((0, 0), (0, 0), (0, 1)),
                                constant_values=True), axis=2) * 0.1


def left_of(direction):
    """将行进方向变换到 Habitat 机器人水平左轴。"""
    return np.array([direction[1], -direction[0]])


def branch_name(forward, outgoing):
    """相对实际入口方向分类，舍弃折返和直行与转弯之间的模糊区。"""
    angle = math.degrees(math.atan2(np.dot(left_of(forward), outgoing),
                                    np.dot(forward, outgoing)))
    if abs(angle) <= 22:
        return "straight"
    if 53 <= abs(angle) <= 123:
        return "left" if angle > 0 else "right"
    return None


def _units(degrees):
    """把 XZ 中从正 X 朝正 Z 测量的角度转成方向向量。"""
    angle = np.deg2rad(degrees)
    return np.column_stack((np.cos(angle), np.sin(angle)))


def _sectors(flags):
    """合并跨零度的扇区，忽略小于四个连续采样方向的缝隙。"""
    starts = np.flatnonzero(flags & ~np.roll(flags, 1))
    ends = np.flatnonzero(~flags & np.roll(flags, 1))
    if not len(starts):
        return np.empty((0, 2))
    sizes = (np.roll(ends, -int(ends[0] < starts[0])) - starts) % len(flags)
    valid = sizes >= 4
    mids = (starts + (sizes - 1) / 2) % len(flags)
    return np.column_stack((mids, sizes))[valid] * (360 / len(flags))


def _junction(center, distances, reach, cameras, limit):
    """要求臂从中心贯通到外圈，且在远端仍分离，剔除树池阴影和短死角。"""
    sectors = _sectors(distances.min(axis=0) > 0.25)
    if len(sectors) not in (3, 4) or sectors[:, 1].max() > 75:
        return None
    angles, widths = sectors.T
    angles = np.sort(angles)
    gaps = np.diff(np.r_[angles, angles[0] + 360])
    if gaps.min() < 56 or gaps.max() > 200:
        return None
    far = _sectors(distances[-7:].min(axis=0) > 0.2)
    if len(far) != len(angles):
        return None
    difference = np.abs((angles[:, None] - far[:, 0] + 180) % 360 - 180)
    if difference.min(axis=1).max() > 12:
        return None
    directions = _units(angles)
    rays = center + np.linspace(0, reach, 30)[:, None, None] * directions
    offsets = cameras.query(rays)[0]
    if offsets.max() > limit:
        return None
    # 优先直通两臂接近共线、入口与其余臂接近正交且覆盖均匀的候选。
    ideal = [90, 90, 180] if len(gaps) == 3 else [90] * 4
    score = offsets.max() + offsets.mean() + np.abs(np.sort(gaps) - ideal).sum() / 55
    score += 0.01 * (widths.max() - widths.min())
    return Site(center, directions, reach, float(score))


def _corridor(grid, center, distances, reach, cameras, limit):
    """按一系列双边界截面拟合道路中线，宽度波动或中线偏差过大时放弃。"""
    arms = _sectors(distances.min(axis=0) > 0.3)
    if len(arms) != 2 or abs(abs(arms[1, 0] - arms[0, 0]) - 180) > 30:
        return None
    forward = _units(arms[:, 0].mean() - 90)[0]
    left = left_of(forward)
    s = np.linspace(-reach, reach, int(8 * reach) + 1)
    path = center + s[:, None] * forward
    bounds = grid.cross_section(path, forward)
    widths = bounds.sum(axis=1)
    if widths.min() < 2.2 or widths.max() > 6.5 or bounds.max() >= 5.9:
        return None
    mids = (bounds[:, 1] - bounds[:, 0]) / 2
    slope, intercept = np.polyfit(s, mids, 1)
    residual = mids - intercept - slope * s
    if np.abs(residual).max() > 0.55 or widths.std() > 0.62:
        return None
    center = center + intercept * left
    forward = forward + slope * left
    forward /= np.linalg.norm(forward)
    line = center + s[:, None] * forward
    margins = grid.cross_section(line, forward)
    half_width = float(np.median(margins))
    offset = min(half_width * 0.61, 1.3, margins.min() - 0.21)
    if offset < max(0.68, 0.40 * half_width):
        return None
    lanes = line + np.array([-offset, 0, offset])[:, None, None] * left_of(forward)
    offsets = cameras.query(lanes)[0]
    if offsets.max() > limit or grid.clearance(lanes).min() < 0.18:
        return None
    score = offsets.max() + offsets.mean() + residual.std() + widths.std()
    return Site(center, np.array([forward, -forward]), reach, float(score), half_width)


def find_sites(grid, cameras, limit, junction_reach=6.5, road_length=10.0, *, kinds=None):
    """分块扫描环形射线，补查短路段时只计算数量不足的类别。"""
    if not 5 <= junction_reach <= 12 or not 8 <= road_length <= 30 or not limit > 0:
        raise ValueError("路口探测半径需为 5–12 米，直路长度为 8–30 米，采集距离需为正")
    stride = max(1, round(0.5 / grid.resolution))
    sampled = grid.distance[::stride, ::stride]
    pixels = np.argwhere((sampled > 1.0) & (sampled < 4.5))
    centers = grid.base + pixels[:, ::-1] * (stride * grid.resolution)
    # 只跳过明显不可能入选的中心，保留探针经过的全部地图。
    centers = centers[cameras.query(centers)[0] <= limit + 1.0]
    radii = np.arange(0.5, max(junction_reach, road_length / 2) + 0.25, 0.25)
    probe = radii[:, None, None] * _units(np.arange(0, 360, 3))
    sites = {"junction": [], "corridor": []}
    for start in range(0, len(centers), 64):
        batch = centers[start:start+64]
        distances = grid.clearance(batch[:, None, None, :] + probe)
        for name, length, threshold, needed in (
                ("junction", junction_reach, .25, 3),
                ("corridor", road_length / 2, .30, 2)):
            if kinds is not None and name not in kinds:
                continue
            rays = distances[:, :np.searchsorted(radii, length, side="right")]
            # 统计连续扇区数的上界，只淘汰即使不去掉狭缝也无法成路的候选。
            open_rays = rays.min(axis=1) > threshold
            starts = open_rays & ~np.roll(open_rays, 1, axis=1)
            for i in np.flatnonzero(starts.sum(axis=1) >= needed):
                if name == "junction":
                    site = _junction(batch[i], rays[i], length, cameras, limit)
                else:
                    site = _corridor(grid, batch[i], rays[i], length, cameras, limit)
                if site:
                    sites[name].append(site)
    for items in sites.values():
        items.sort(key=lambda candidate: candidate.score)
    return sites
