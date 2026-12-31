"""汇总任意数量的道路场景，保留逐场景索引和失败原因，支持异地同指令回放。"""
import json
from pathlib import Path

import numpy as np

from src.recording.manifest import write_json_atomic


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
    return clips, np.concatenate(distances)


def write_collection(output, completed, failures, plan_only):
    """只从本轮成功结果统计总量，预检不会覆盖正式数据集索引。"""
    output.mkdir(exist_ok=True, parents=True)
    report = {"scenes": {}, "failures": failures}
    cards, distances = [], []
    for name in completed:
        directory = output / name
        plan = _read(directory / "plan.json")
        entry = {"sites": plan["sites"], "routes": len(plan["routes"])}
        if not plan_only:
            dataset = _read(directory / "dataset.json")
            entry.update(dataset["summary"])
            clips, samples = _preview(directory)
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
    report["summary"] = summary
    write_json_atomic(output / "collection.json", report)
    payload = json.dumps(dict(report, cards=cards), ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("collection.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(template.replace("__COLLECTION__", payload), encoding="utf-8")
    print(f"已汇总 {len(cards)} 个场景，{summary['routes']} 条路线，打开 {output / 'index.html'}")
