"""读取并校验可信的行人 driver 数据。"""

import pickle
from pathlib import Path

import numpy as np


def load_driver(path):
    """读取可信 pickle driver，检查渲染矩阵与碰撞胶囊逐帧对齐。"""
    with Path(path).open("rb") as stream:
        data = pickle.load(stream)
    if not isinstance(data, dict):
        raise ValueError("driver 必须是字段映射")
    for field in ("transl", "joint_mats", "proxy_capsules", "fps"):
        if field not in data:
            raise ValueError(f"driver.{field} 缺失")
    translation = np.asarray(data["transl"])
    mats = np.asarray(data["joint_mats"])
    capsules = np.asarray(data["proxy_capsules"])
    if translation.ndim != 2 or translation.shape[1:] != (3,) or len(translation) < 2:
        raise ValueError(f"driver.transl 形状不符：{translation.shape}")
    if (capsules.ndim != 3 or capsules.shape != (len(translation), 54, 7)
            or mats.shape != (len(translation), 55, 4, 4)):
        raise ValueError(f"driver 形状不符：{mats.shape}, {capsules.shape}")
    if (not np.isfinite(translation).all() or not np.isfinite(mats).all()
            or not np.isfinite(capsules).all()):
        raise ValueError("driver 含非有限值")
    try:
        fps = float(data["fps"])
    except (TypeError, ValueError) as error:
        raise ValueError("driver.fps 必须为有限正数") from error
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("driver.fps 必须为有限正数")
    if np.any(capsules[..., 6] < 0):
        raise ValueError("driver.proxy_capsules 半径不能为负数")
    if not np.allclose(mats[..., 3, :], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("joint_mats 齐次矩阵格式异常")
    return data


def _read_avatar_driver(path):
    """读取并验证用于复制生成多名行人的 SMPL-X 真值模板。"""
    data = load_driver(path)
    if "transl" not in data or "fps" not in data:
        raise ValueError(f"SMPL-X driver 缺少根轨迹或帧率：{path}")
    if not np.isclose(float(data["fps"]), 40.0):
        raise ValueError("当前 Habitat-GS GaussianAvatar 固定按 40 FPS 播放，driver 须为 40 FPS")
    return data
