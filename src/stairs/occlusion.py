"""按楼梯自身网格预计算柔和主光投影与环境遮蔽，不依赖相机或高斯背景。"""

import math

import numpy as np
from numba import njit


# 楼梯局部坐标系的主光方向。渲染时按放置偏航旋转同一方向。
KEY_DIRECTION = (.84, 1., -.55)


@njit(cache=True)
def _light_depth(triangles, size):
    """按行写入沿平行光方向的最近深度，避免遍历细长栏杆的整个外接矩形。"""
    depth = np.full((size, size), -1.e4, dtype=np.float32)
    for tri in triangles:
        a, b, c = tri[0], tri[1], tri[2]
        if a[1] > b[1]:
            a, b = b, a
        if b[1] > c[1]:
            b, c = c, b
        if a[1] > b[1]:
            a, b = b, a
        if c[1] - a[1] < 1.e-8:
            continue
        # 每行分别与长边及当前短边求交，半开区间排除了水平边。
        for y in range(max(0, math.ceil(a[1])), min(size, math.ceil(c[1]))):
            p, q = (a, b) if y < b[1] else (b, c)
            t = (y - a[1]) / (c[1] - a[1])
            u = (y - p[1]) / (q[1] - p[1])
            x0, z0 = a[0] + (c[0] - a[0]) * t, a[2] + (c[2] - a[2]) * t
            x1, z1 = p[0] + (q[0] - p[0]) * u, p[2] + (q[2] - p[2]) * u
            if x0 > x1:
                x0, x1, z0, z1 = x1, x0, z1, z0
            if x1 - x0 < 1.e-8:
                continue
            dz = (z1 - z0) / (x1 - x0)
            for x in range(max(0, math.ceil(x0)), min(size, math.ceil(x1))):
                depth[y, x] = max(depth[y, x], z0 + (x - x0) * dz)
    return depth


@njit(cache=True)
def _accumulate(depth, origin, projected, cosines, scale, total, ambient, direct, sky):
    """按入射余弦统计遮挡，远处物体对局部环境遮蔽的影响随距离衰减。"""
    for i, cosine in enumerate(cosines):
        if cosine <= .05:
            continue
        x = round((projected[i, 0] - origin[0]) * scale) + 1
        y = round((projected[i, 1] - origin[1]) * scale) + 1
        if sky:
            total[i] += cosine
        if 0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]:
            gap = depth[y, x] - projected[i, 2]
            if gap > .003:
                if sky:
                    ambient[i] += cosine * math.exp(-gap * 1.4)
                else:
                    direct[i] += cosine


def _unit(vector):
    """把光源方向归一化，使投影深度以米为单位。"""
    return vector / np.linalg.norm(vector)


def bake_stair_occlusion(triangles, positions, normals):
    """确定性采样环境球和主光盘，返回供原生 PBR 插值的局部受光比例。"""
    sky_count, sun_count, size = 64, 28, 1280
    vertices = triangles.reshape(-1, 3)
    front = _unit(np.asarray(KEY_DIRECTION))
    tangent = _unit(np.cross(front, [0, 1, 0]))
    side = np.cross(front, tangent)
    total, ambient, direct = np.zeros((3, len(positions)))
    # 对采样点做法线偏置，避免相邻投影像素在掠射角下产生自遮挡噪声。
    samples = positions + normals * .004
    for i in range(sky_count + sun_count):
        theta = i * math.pi * (3 - math.sqrt(5.))
        x, y = math.cos(theta), math.sin(theta)
        if i < sky_count:
            up = 2 * (i + .5) / sky_count - 1
            radius = math.sqrt(1 - up * up)
            direction = np.array([x * radius, up, y * radius])
        else:
            radius = .09 * math.sqrt((i - sky_count + .5) / sun_count)
            direction = _unit(front + radius * (x * tangent + y * side))
        right = _unit(np.cross(direction, [0, 1, 0]))
        basis = np.stack((right, np.cross(direction, right), direction), axis=1)
        projected = vertices @ basis
        xy = projected[:, :2]
        origin = xy.min(0)
        scale = (size - 4) / np.ptp(xy, axis=0).max()
        xy[:] = (xy - origin) * scale + 1
        depth = _light_depth(projected.reshape(-1, 3, 3), size)
        _accumulate(depth, origin, samples @ basis, normals @ direction, scale,
                    total, ambient, direct, i < sky_count)
    # 留下反弹光，防止楼梯转角和踏板下方变成纯黑。
    ao = ambient / np.maximum(1.e-6, total)
    return np.clip((1 - .83 * ao) * (1 - .57 * direct / sun_count), .34, 1.)
