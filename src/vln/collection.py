"""汇总任意数量的道路场景，保留逐场景索引和失败原因，支持异地同指令回放。"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from src.recording.manifest import write_json_atomic


def _same_mesh(path, other):
    """只对等长文件逐块核对，避免缓存将时间戳和长度相同的新文件误判为副本。"""
    if path == other:
        return True
    if not path.is_file() or not other.is_file() or path.stat().st_size != other.stat().st_size:
        return False
    with path.open("rb") as a, other.open("rb") as b:
        while block := a.read(1024 * 1024):
            if block != b.read(len(block)):
                return False
        return not b.read(1)


def check_split(seen, name, split, mesh, camera_xz):
    """按毫米去重采集点，核对网格实际路径和内容，避免复制或重排后跨集合。"""
    points = np.unique(np.rint(np.asarray(camera_xz) * 1000).astype("<i8"), axis=0)
    digest = hashlib.sha256(points.tobytes()).hexdigest()
    path = Path(mesh).resolve()
    for previous, (subset, other, positions) in seen.items():
        if subset == split:
            continue
        if digest == positions or _same_mesh(path, other):
            raise ValueError(f"场景 {name} 与 {previous} 共用网格或采集位置，禁止跨集合")
    seen[name] = split, path, digest


def _read(path):
    """读取本轮写出的 UTF-8 索引。"""
    return json.loads(path.read_text(encoding="utf-8"))


def _preview(directory):
    """在每类任务中选择第一条合格录像，保留同场景其他选择的导航链接。"""
    clips = {}
    text = {}
    for line in (directory / "instructions.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        text.setdefault(item["episode_id"], []).append(item["text"])
    distances = []
    for line in (directory / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        with np.load(directory / row["motion"]) as motion:
            distances.append(motion["capture_xz_m"])
        task = _read(directory / row["task"])
        key = task["type"] + "_" + task["choice"]
        clips.setdefault(key, {"video": row["video"], "route": row["route"],
                               "texts": text[row["episode_id"]]})
    return clips, np.concatenate(distances), {s for group in text.values() for s in group}


def write_collection(output, completed, failures, plan_only, *, validation=()):
    """只从本轮成功结果统计总量，预检不会覆盖正式数据集索引。"""
    output.mkdir(exist_ok=True, parents=True)
    report = {"scenes": {}, "failures": failures}
    cards, distances = [], []
    unique = set()
    for name in completed:
        directory = output / name
        plan = _read(directory / "plan.json")
        entry = {"sites": plan["sites"], "routes": len(plan["routes"]),
                 "split": "val" if name in validation else "train"}
        entry["task_counts"] = dict(Counter(
            row["task"]["type"] + "_" + row["task"]["choice"] for row in plan["routes"]))
        if not plan_only:
            dataset = _read(directory / "dataset.json")
            if dataset["split"] != entry["split"]:
                raise ValueError(f"批次和场景 {name} 的集合标记不一致")
            entry.update(dataset["summary"])
            clips, samples, texts = _preview(directory)
            unique.update(texts)
            distances.append(samples)
            cards.append({"name": name, "clips": clips, "stats": entry})
        report["scenes"][name] = entry
    if plan_only:
        write_json_atomic(output / "collection-plan.json", report)
        return
    summary = {key: sum(row[key] for row in report["scenes"].values())
               for key in ("routes", "groups", "frames", "instructions", "negative_instructions",
                           "windows", "stop_windows", "wrong_choices_rejected")}
    if distances:
        data = np.concatenate(distances)
        summary.update(mean_capture_xz_m=float(data.mean()), p95_capture_xz_m=float(
            np.percentile(data, 95)), max_capture_xz_m=float(data.max()))
    summary["distinct_texts"] = len(unique)
    report["splits"] = {
        split: {key: sum(v[key] for v in report["scenes"].values() if v["split"] == split)
                for key in ("routes", "instructions", "windows")}
        for split in ("train", "val")}
    for split, counts in report["splits"].items():
        tasks = Counter()
        for row in report["scenes"].values():
            if row["split"] == split:
                tasks.update(row["task_counts"])
        counts["task_counts"] = dict(tasks)
    report["summary"] = summary
    write_json_atomic(output / "collection.json", report)
    payload = json.dumps(dict(report, cards=cards), ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("collection.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(template.replace("__COLLECTION__", payload), encoding="utf-8")
    print(f"已汇总 {len(cards)} 个场景，{summary['routes']} 条路线，打开 {output / 'index.html'}")
