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
    # 历史已验证按时间递增，缺失帧只在头部。直接写入返回数组，避免整段重复拷贝。
    images = [get_frame(int(i)) for i in history[valid]]
    rgb = np.empty((len(history), *images[0].shape), dtype=images[0].dtype)
    padding = len(history) - len(images)
    rgb[:padding] = 0
    np.stack(images, out=rgb[padding:])
    return {"instruction_zh": instruction["text"], "rgb": rgb, "history_mask": valid,
            "relative_time_s": np.where(valid, (history - frame) / fps, 0).astype(np.float32)}


def iter_samples(directory, *, variant=None, split="train"):
    """按场景过滤集合后顺序解码，默认只读训练数据，兼容原版全训练批次。"""
    import imageio.v2 as imageio

    directory = Path(directory)
    if split not in ("train", "val"):
        raise ValueError("集合必须为 train 或 val")
    if variant not in (None, 0, 1):
        raise ValueError("指令版本只能为 0 或 1")
    batch = directory / "collection.json"
    if batch.is_file():
        for scene, info in json.loads(batch.read_text(encoding="utf-8"))["scenes"].items():
            if not scene or Path(scene).name != scene or scene in (".", ".."):
                raise ValueError("批次场景名无效")
            if (info or {}).get("split", "train") == split:
                yield from iter_samples(directory / scene, variant=variant, split=split)
        return
    metadata = directory / "dataset.json"
    if metadata.is_file() and json.loads(metadata.read_text(encoding="utf-8"))["split"] != split:
        return
    episodes = {e["episode_id"]: e for e in _items(directory / "episodes.jsonl")}
    texts = {v["instruction_id"]: v for v in _items(directory / "instructions.jsonl")}
    index = _items(directory / "training" / f"{split}.jsonl")
    for key, entries in itertools.groupby(index, key=lambda r: r["episode_id"]):
        episode = episodes[key]
        if episode.get("split", split) != split:
            raise ValueError("当前路线不属于所选集合")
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
