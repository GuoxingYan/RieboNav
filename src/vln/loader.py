"""不依赖 Habitat 的训练样本读取器，仅向策略暴露指令和因果观测。"""
import itertools
import json
from pathlib import Path

import numpy as np


def policy_input(row, instruction, fps, get_frame):
    """只按历史索引取图，拒绝未来帧、乱序帧或错配的指令。"""
    if (row["instruction_id"] != instruction["instruction_id"]
            or row["episode_id"] != instruction["episode_id"]):
        raise ValueError("指令和训练窗口不匹配")
    history = np.asarray(row["history"])
    frame = row["frame"]
    if (history.shape != (13,) or history.dtype.kind not in "iu"
            or history[-1] != frame or frame < 0
            or np.any(history < -1) or np.any(np.diff(history) < 0)
            or np.any(np.diff(history[history >= 0]) <= 0)):
        raise ValueError("历史索引含未来、重复或无效帧")
    valid = history >= 0
    images = np.stack([get_frame(int(i)) for i in history[valid]])
    rgb = np.zeros((len(history), *images.shape[1:]), dtype=images.dtype)
    rgb[valid] = images
    return {"instruction_zh": instruction["text"], "rgb": rgb, "history_mask": valid,
            "relative_time_s": np.where(valid, (history - frame) / fps, 0).astype(np.float32)}


def iter_samples(directory, *, variant=None):
    """逐条视频顺序解码，复用最近十秒缓存，按帧返回输入与独立监督。"""
    import imageio.v2 as imageio

    directory = Path(directory)
    batch = directory / "collection.json"
    if batch.is_file():
        for scene in json.loads(batch.read_text(encoding="utf-8"))["scenes"]:
            if not scene or Path(scene).name != scene or scene in (".", ".."):
                raise ValueError("批次场景名无效")
            yield from iter_samples(directory / scene, variant=variant)
        return
    episodes = {e["episode_id"]: e for e in _items(directory / "episodes.jsonl")}
    texts = {v["instruction_id"]: v for v in _items(directory / "instructions.jsonl")}
    if variant not in (None, 0, 1):
        raise ValueError("指令版本只能为 0 或 1")
    index = _items(directory / "training/train.jsonl")
    for key, entries in itertools.groupby(index, key=lambda r: r["episode_id"]):
        episode = episodes[key]
        fps = episode["fps"]
        rows = sorted(entries, key=lambda row: row["frame"])
        ids = list(dict.fromkeys(row["instruction_id"] for row in rows))
        cache = {}
        with imageio.get_reader(directory / episode["video"], "ffmpeg") as reader:
            latest = -1
            for row in rows:
                if variant is not None and row["instruction_id"] != ids[variant]:
                    continue
                while latest < row["frame"]:
                    latest += 1
                    cache[latest] = reader.get_next_data()
                    cache.pop(latest - fps * 10 - 1, None)
                inputs = policy_input(row, texts[row["instruction_id"]], fps, cache.__getitem__)
                target = {name: np.asarray(value, dtype=bool if name in {"valid_mask", "stop_now"}
                                           else np.float32)
                          for name, value in row["target"].items()}
                yield inputs, target


def _items(path):
    """逐行读取独立索引，避免一次性加载整个数据集。"""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)
