"""为离线逐帧审阅生成入口朝上的道路图、采集点、禁区和第一视角投影参数。"""
from collections import defaultdict
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.vln.boundaries import EXTRA_M
from src.vln.roads import left_of


def _corners(zone):
    """将相对坐标的禁区范围还原为世界四角。"""
    (a, lo), (b, hi) = zone["bounds"]
    axes = np.array([zone["forward"], left_of(zone["forward"])])
    return zone["origin"] + np.array([[a, lo], [b, lo], [b, hi], [a, hi]]) @ axes


def local_view(grid, cameras, task, evidence=(), reference=None):
    """生成入口朝上的地图，并在出口处加粗用于验证方向的实际边界段。"""
    origin = np.array(task["center"])
    forward = np.array(task["entry"]["forward"] if task["type"] == "junction"
                       else task["forward"])
    matrix = -np.array([left_of(forward), forward]).T
    extent = max(np.linalg.norm(np.asarray(p)-origin)
                 for p in [task["start"], task["goal"], *task.get("arms", [])])
    scale = 300 / (extent + (1.3 if evidence else 1.8))

    def project(points):
        """将 XZ 映射至入口朝上的 600 像素方图。"""
        return (np.asarray(points) - origin) @ matrix * scale + 300

    y, x = np.mgrid[:600, :600]
    world = (np.stack([x, y], axis=-1) - 300) / scale @ matrix.T + origin
    valid = grid.clearance(world) > 0
    rgb = np.empty((600, 600, 3), dtype=np.uint8)
    rgb[:] = (220, 227, 225)
    rgb[valid] = (253, 253, 249)
    if grid.obstacles is not None:
        rgb[grid.sample(grid.obstacles, world)] = (94, 112, 114)
    mask = Image.new("1", (600, 600))
    zones = ImageDraw.Draw(mask)
    for zone in task["forbidden"].values():
        zones.polygon(project(_corners(zone)).ravel().tolist(), fill=1)
    prohibited = valid & np.asarray(mask)
    rgb[prohibited] = (255, 211, 199)
    rgb[prohibited & ((x + y) % 17 < 3)] = (236, 138, 118)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    for a, b in project(cameras).round().astype(int):
        if 0 <= a < 600 and 0 <= b < 600:
            draw.ellipse((a - 2, b - 2, a + 2, b + 2), fill="#90a9d6")
    if "exit" in task:
        for branch in evidence:
            end = project(branch["axis_end_xz"])
            for fraction in np.arange(0, 1, 0.08):
                start = 300 + (end - 300) * fraction
                finish = 300 + (end - 300) * (fraction + 0.045)
                draw.line([tuple(start), tuple(finish)], fill="#6f847e", width=3)
            for edge in branch["edges"]:
                line = project(edge["line_xz"])
                if edge is reference:
                    draw.line(line.ravel().tolist(), fill="#fff", width=14)
                    draw.line(line.ravel().tolist(), fill="#653297", width=9)
                    for u, v in line:
                        draw.ellipse((u-7, v-7, u+7, v+7), fill="#653297", outline="#fff", width=2)
                else:
                    draw.line(line.ravel().tolist(), fill="#926eb2", width=5)
        gate = task["exit"]
        center = origin + np.asarray(gate["forward"]) * gate["bounds"][0][0]
        half = min(1.6, -gate["bounds"][0][1], gate["bounds"][1][1])
        points = project(center + np.array([-half, half])[:, None] * left_of(gate["forward"]))
        draw.line(points.ravel().tolist(), fill="#60ad91", width=5)
    else:
        for row in range(0, 600, 21):
            draw.line((300, row, 300, row+11), fill="#859990", width=3)
    return canvas, project


def write_review(output, config, grid, prior, episodes):
    """将审阅元数据内嵌进独立页面，视频仍通过相对路径读取。"""
    def read(path):
        """读取导出阶段核验过的本地 JSON。"""
        return json.loads((output / path).read_text(encoding="utf-8"))

    texts = defaultdict(list)
    for line in (output / "instructions.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        texts[item["episode_id"]].append(item)
    records = []
    for episode in episodes:
        task = read(episode["task"])
        evidence = read(episode["boundaries"]) if "boundaries" in episode else []
        reference = None
        if evidence:
            direction = task["exit"]["forward"]
            goal = task["goal"] + np.asarray(direction) * EXTRA_M
            branch = min(evidence, key=lambda edge: np.linalg.norm(edge["axis_end_xz"] - goal))
            reference = max((edge for edge in branch["edges"] if edge["supports_axis"]),
                            key=lambda edge: edge["span_m"])
        canvas, project = local_view(grid, prior["positions"][:, [0, 2]], task, evidence, reference)
        png = BytesIO()
        canvas.save(png, format="PNG")
        with np.load(output / episode["motion"]) as motion:
            pos = motion["body_xyz"]
            xz = pos[:, [0, 2]]
            yaw = motion["yaw_rad"]
            forward = -np.column_stack([np.sin(yaw), np.cos(yaw)])
            points = project(xz)
            vectors = project(xz + forward) - points
            records.append({
                "video": episode["video"], "group": episode["group"], "route": episode["route"],
                "task": task, "fps": episode["fps"], "texts": texts[episode["episode_id"]],
                "edge": reference, "clear_m": episode["checks"]["forward_clear_m"],
                "start_wall": evidence[task["approach"]].get("front_barrier") if evidence else None,
                "map": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(),
                "points": points.round(2).tolist(), "vectors": vectors.round(2).tolist(),
                "xyz": pos.round(5).tolist(), "yaw": yaw.round(6).tolist(),
                "distance": motion["capture_xz_m"].round(3).tolist(),
                "progress": np.r_[0., np.cumsum(motion["ds_m"])].round(3).tolist(),
                "length": round(episode["checks"]["length_m"], 2)})
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    data = {"records": records, "height": config["motion"]["camera_height_m"],
            "camera": config["camera"], "dataset": read("dataset.json")}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    (output / "index.html").write_text(template.replace("__VLN_DATA__", payload), encoding="utf-8")
