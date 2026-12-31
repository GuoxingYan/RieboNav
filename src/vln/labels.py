"""把本体轨迹转换为中文任务步骤、因果历史和未来两秒的局部监督。"""
import numpy as np

from src.vln.roads import branch_name


def _junction_commands(task, style):
    """同组共用接近和停车句式，只替换真实可选方向，三出口时明确指定去向。"""
    choice = task["choice"]
    if branch_name(task["entry"]["forward"], task["exit"]["forward"]) != choice:
        raise ValueError("选路指令与出口不符")
    action = {"left": "左转", "right": "右转", "straight": "直行"}[choice]
    alternatives = sorted(task["forbidden"])
    if not alternatives or choice in alternatives:
        raise ValueError("路口缺少可区分的其他出口")
    # 单一禁令只能在恰剩一个可选方向时独立使用。四岔口需再给出目标方向。
    excluded = alternatives[style % len(alternatives)]
    avoid = {"left": "别进左边的岔路", "right": "别进右边的岔路", "straight": "不要直行"}[excluded]
    other = "走另一条路" if len(alternatives) == 1 and style % 2 == 0 else action
    approach = ("沿当前道路向前走，", "沿路往前开，", "顺着这条路走，", "沿着当前道路行驶，")
    decision = (f"到前方路口{action}。", f"在前面的路口{action}。", f"到了路口就{action}。")
    remaining = round(float(np.dot(np.subtract(task["goal"], task["center"]),
                                   task["exit"]["forward"]) - task["exit"]["bounds"][0][0]), 1)
    if remaining <= 0:
        raise ValueError("路口出口与停车位置顺序不符")
    after = (f"出路口后沿路走约{remaining:g}米，", f"出了路口再往前开约{remaining:g}米，",
             f"过了路口继续走约{remaining:g}米，")
    end = style // len(approach)
    return [(approach[style % 4], decision[style % 3], after[end % 3]),
            (approach[(style + 1) % 4], f"到路口{avoid}，{other}。", after[(end + 1) % 3])], [excluded]


def _lane_commands(task, style):
    """用相对行驶方向描述路侧，只有真实存在的禁区才能写入负向指令。"""
    choice = task["choice"]
    if choice == "center":
        if task["forbidden"]:
            raise ValueError("居中任务不应带有单侧禁令")
        forms = [("沿当前道路行驶，", "注意保持居中。"), ("顺着这条路往前走，", "一直走在路中间。"),
                 ("沿路往前开，", "保持在道路中央。"), ("沿着路的中间走，", "保持这个方向。")]
        return [forms[style % 4], forms[(style + 1) % 4]], []
    side, avoid, banned = {"left": ("左", "右", "right"), "right": ("右", "左", "left")}[choice]
    if list(task["forbidden"]) != [banned]:
        raise ValueError("靠边指令与禁行侧不一致")
    direct = [("沿当前道路向前走，", f"保持靠{side}行驶。"),
              (f"往路的{side}边靠，", "沿这一侧往前开。"),
              (f"顺着这条路靠{side}走，", "一直保持在这一侧。"),
              (f"向{side}侧靠一点，", f"沿道路{side}侧继续走。")]
    alternate = [(f"不要走道路{avoid}侧，", f"靠{side}一直往前走。"),
                 (f"别往{avoid}边靠，", f"沿着这条路靠{side}行驶。"),
                 (f"避开路的{avoid}侧，", f"保持靠{side}往前开。"),
                 (f"不要走{avoid}边，", f"沿当前道路靠{side}走。")]
    return [direct[style % 4], alternate[style % 4]], [banned]


def instruction_variants(task, frame_count, length_m, *, style=0):
    """为每个朝向生成一对可执行指令，并把每句话对齐到实际运动时间轴。"""
    choice = task["choice"]
    decision, complete = task["decision_frame"], task["completion_frame"]
    end = frame_count - 1
    if not 0 < decision <= complete < end:
        raise ValueError("指令分句帧不在有效时间范围内")
    if task["type"] == "junction":
        commands, mentioned = _junction_commands(task, style)
        stop = ("然后停下。", "随后停车。", "就停下。")[style % 3]
        spans = [("approach", 0, decision), (choice, decision, complete),
                 ("follow", complete, end)]
    else:
        commands, mentioned = _lane_commands(task, style)
        distance = round(length_m)
        stop = (f"从出发算起，走约{distance}米就停下。", f"一共走约{distance}米后停车。",
                f"从起点往前约{distance}米就停下。")[style // 4 % 3]
        spans = [("align_" + choice, 0, decision), ("keep_" + choice, decision, end)]
    spans.append(("stop", end, end))
    variants = []
    for i, parts in enumerate(commands):
        text, steps = "", []
        for phrase, (kind, begin, finish) in zip((*parts, stop), spans, strict=True):
            steps.append({"type": kind, "obs_start": begin, "obs_end": finish,
                          "chars": [len(text), len(text) + len(phrase)]})
            text += phrase
        variants.append({"text": text, "steps": steps, "explicit_avoid": bool(i and mentioned),
                         "forbidden_mentions": mentioned if i else []})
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
