"""把本体轨迹转换为中文任务步骤、因果历史和未来两秒的局部监督。"""
import numpy as np

from src.vln.roads import branch_name


def instruction_variants(task, frame_count, length_m):
    """仅根据已核验的几何条件写中文指令，同时给出分句字符范围与帧区间。"""
    choice = task["choice"]
    decision, complete = task["decision_frame"], task["completion_frame"]
    end = frame_count - 1
    stop = "然后停下。"
    if task["type"] == "junction":
        if branch_name(task["entry"]["forward"], task["exit"]["forward"]) != choice:
            raise ValueError("选路指令与出口不符")
        action = {"left": "左转", "right": "右转", "straight": "直行"}[choice]
        avoid = {"left": "别进左边的岔路", "right": "别进右边的岔路", "straight": "不要直行"}
        excluded = "，".join(avoid[k] for k in task["forbidden"])
        other = "走另一条路" if len(task["forbidden"]) == 1 else action
        # 以出口截面为参照，左右转与直行共用距离描述，避免总里程提前泄露走向。
        remaining = round(np.dot(np.subtract(task["goal"], task["center"]),
                                 task["exit"]["forward"]) - task["exit"]["bounds"][0][0])
        after = f"出路口后沿这条通道再走约{remaining}米，"
        commands = [
            ("沿当前道路向前走，", f"到前方路口{action}。", after),
            ("沿路往前走，", f"到路口{excluded}，{other}。", after),
        ]
        spans = [("approach", 0, decision), (choice, decision, complete),
                 ("follow", complete, end)]
    else:
        commands = {
            "left": [("沿当前道路向左侧靠，", "保持靠左行驶。"),
                     ("不要走道路右侧，", "靠左一直往前走。")],
            "center": [("沿当前道路行驶，", "注意保持居中。"),
                       ("沿着这条路往前走，", "一直走在路中间。")],
            "right": [("沿当前道路向右侧靠，", "保持靠右行驶。"),
                      ("不要走道路左侧，", "靠右一直往前走。")],
        }[choice]
        stop = f"从出发算起，走约{round(length_m)}米就停下。"
        spans = [("align_" + choice, 0, decision), ("keep_" + choice, decision, end)]
    spans.append(("stop", end, end))
    variants = []
    for i, parts in enumerate(commands):
        text, steps = "", []
        for phrase, (kind, begin, finish) in zip((*parts, stop), spans, strict=True):
            steps.append({"type": kind, "obs_start": begin, "obs_end": finish,
                          "chars": [len(text), len(text) + len(phrase)]})
            text += phrase
        variants.append({"text": text, "steps": steps, "explicit_avoid": bool(i and task["forbidden"])})
    return variants


def frame_motion(positions, yaw, time_s, fps):
    """从原始时间轴计算逐帧有符号行程、展开航向及运动时长，禁止在残缺录像上补终点。"""
    xyz, time_s = np.asarray(positions), np.asarray(time_s)
    n = len(xyz)
    if (n < 2 or xyz.shape != (n, 3) or np.shape(yaw) != (n,) or time_s.shape != (n,)
            or not np.isfinite(xyz).all() or not np.isfinite(yaw).all()
            or fps not in (10, 30) or not np.allclose(time_s, np.arange(n) / fps, atol=1e-6, rtol=0)):
        raise ValueError("本体时间轴、帧率或姿态无效")
    yaw = np.unwrap(yaw)
    middle = (yaw[1:] + yaw[:-1]) / 2
    forward = -np.column_stack((np.sin(middle), np.cos(middle)))
    delta = np.diff(xyz[:, [0, 2]], axis=0)
    distances = np.linalg.norm(delta, axis=1) * np.sign((delta * forward).sum(axis=1))
    return {"body_xyz": xyz, "yaw_rad": yaw, "time_s": time_s, "ds_m": distances,
            "dyaw_rad": np.diff(yaw), "dt_s": np.diff(time_s)}


def windows(motion, fps):
    """每 0.2 秒取一个锚点，尾段保留短间隔，以掩码屏蔽历史不足和到站后的空白。"""
    yaw = motion["yaw_rad"]
    xz = motion["body_xyz"][:, [0, 2]]
    time_s = motion["time_s"]
    length = np.r_[0., np.cumsum(motion["ds_m"])]
    end, stride = len(yaw) - 1, fps // 5
    # 保留近两秒的五帧和更早的至多八帧，所有有效索引均不晚于当前时刻。
    history = np.r_[np.arange(-10, -2), np.linspace(-2, 0, 5)]
    for frame in [*range(0, end, stride), end]:
        prev = frame + np.rint(history * fps).astype(int)
        indices = np.minimum(frame + np.arange(11) * stride, end)
        valid = np.diff(indices) > 0
        future = indices[1:]
        fwd = np.array([-np.sin(yaw[frame]), -np.cos(yaw[frame])])
        axes = np.array([fwd, [fwd[1], -fwd[0]]])
        xy = (xz[future] - xz[frame]) @ axes.T
        targets = np.column_stack((xy, yaw[future] - yaw[frame])).astype(np.float32)
        targets[~valid] = 0
        actions = np.column_stack((np.diff(length[indices]), np.diff(yaw[indices]),
                                   np.diff(time_s[indices]))).astype(np.float32)
        restored = xz[frame] + targets[valid, :2] @ axes
        if (not np.allclose(restored, xz[future[valid]], atol=0.001, rtol=0)
                or not np.allclose(targets[valid, 2] + yaw[frame], yaw[future[valid]],
                                   atol=np.deg2rad(0.1), rtol=0)):
            raise ValueError("局部轨迹无法还原原始本体运动")
        yield {"frame": frame, "history": np.maximum(prev, -1).tolist(),
               "target": {"future_local": targets.tolist(), "actions": actions.tolist(),
                          "valid_mask": valid.tolist(), "stop_now": frame == end}}
