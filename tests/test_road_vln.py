"""验证道路指令、连续禁区、局部动作、停止与第一视角之间的对齐。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.vln.dataset import verify_timeline
from src.vln.collection import check_split, write_collection
from src.vln.generation import _resolve_asset, _stage, for_scene, read_config
from src.vln.labels import frame_motion, instruction_variants, windows
from src.vln.loader import iter_samples, policy_input
from src.vln.roads import RoadGrid, Site
from src.vln.routes import check_task, in_zone, junction_paths, lane_paths
from tests.test_road_geometry import rectangle


def motion_example(fps=10, n=24):
    """模拟沿负 Z 前进，尾段不足整两秒。"""
    t = np.arange(n) / fps
    return frame_motion(np.column_stack((0*t, 0*t, -t)), t*0, t, fps)


class RoadLabelsTests(unittest.TestCase):
    """验证标签只由已知可行的任务几何和帧序列派生。"""

    def test_negative_branch_and_step_spans(self):
        """对调左右路线后必须被拒绝，分句覆盖完整指令且无重复运动。"""
        grid = RoadGrid(np.vstack([rectangle(-1.6, 0, 1.6, 10), rectangle(-12, -2, 12, 2)]))
        site = Site(np.zeros(2), np.array([[0., 1.], [1., 0.], [-1., 0.]]), 6.5, 0)
        routes = list(junction_paths(grid, site, 0))
        self.assertEqual(len(routes), 2)
        for i, (xz, task) in enumerate(routes):
            task.update(start=xz[0], goal=xz[-1])
            at, exit_frame = check_task(xz, task, .375)
            self.assertTrue(0 < at < exit_frame < len(xz) - 1)
            task.update(decision_frame=at, completion_frame=exit_frame)
            with self.assertRaisesRegex(ValueError, "禁区"):
                check_task(routes[1-i][0], task, .375)
            positive, negative = instruction_variants(task, len(xz), 12.5)
            self.assertIn("右转" if i == 0 else "左转", positive["text"])
            self.assertIn("别进左边" if i == 0 else "别进右边", negative["text"])
            for desc in (positive, negative):
                self.assertEqual("".join(desc["text"][slice(*s["chars"])]
                                         for s in desc["steps"]), desc["text"])
                indices = [j for s in desc["steps"] for j in range(s["obs_start"], s["obs_end"])]
                self.assertEqual(indices, list(range(len(xz) - 1)))

    def test_segment_and_footprint(self):
        """离散帧均在禁区外时，帧间横穿和底盘擦碰仍须检出。"""
        area = {"origin": [0, 0], "forward": [0, -1], "bounds": [[1, -1], [2, 1]]}
        self.assertTrue(in_zone([[0, 0], [0, -3]], area))
        self.assertTrue(in_zone([[1.2, 0], [1.2, -3]], area, .375))
        self.assertFalse(in_zone([[1.5, 0], [1.5, -3]], area, .375))

    def test_after_turn_must_follow_the_exit(self):
        """端点和出口命中也不能让一条中途斜穿道路的演示通过。"""
        grid = RoadGrid(rectangle(-10, -10, 10, 10))
        site = Site(np.zeros(2), np.array([[0., 1.], [-1., 0.], [0., -1.]]), 6.5, 0.)
        path, task = next(junction_paths(grid, site, 0))
        task.update(start=path[0], goal=path[-1])
        _, passed = check_task(path, task, .375)
        path[passed+2:-1, 1] += .45
        with self.assertRaisesRegex(ValueError, "通道方向"):
            check_task(path, task, .375)

    def test_parallel_instruction_styles(self):
        """同一入口三条路线的句式一致，变体含真实禁行出口且始终指明唯一走法。"""
        grid = RoadGrid(rectangle(-12, -12, 12, 12))
        site = Site(np.zeros(2), np.array([[0., 1.], [-1., 0.], [0., -1.], [1., 0.]]), 6.5, 0.)
        variants = set()
        for style in range(12):
            starts = set()
            for path, task in junction_paths(grid, site, 0):
                task.update(start=path[0], goal=path[-1], decision_frame=12, completion_frame=53)
                pair = instruction_variants(task, 91, 11, style=style)
                self.assertEqual(pair, instruction_variants(task, 91, 11, style=style))
                self.assertFalse(pair[0]["forbidden_mentions"])
                self.assertTrue(pair[1]["forbidden_mentions"])
                self.assertTrue(set(pair[1]["forbidden_mentions"]) <= task["forbidden"].keys())
                starts.add(pair[0]["text"][slice(*pair[0]["steps"][0]["chars"])])
                for desc in pair:
                    variants.add(desc["text"])
                    self.assertIn({"left": "左转", "right": "右转", "straight": "直行"}[task["choice"]],
                                  desc["text"])
                    self.assertEqual("".join(desc["text"][slice(*s["chars"])]
                                             for s in desc["steps"]), desc["text"])
            self.assertEqual(len(starts), 1)
        self.assertGreater(len(variants), 25)

    def test_lane_avoidance_is_direction_relative(self):
        """同一路段换方向后，语言禁令仍应和车头的相对左右保持一致。"""
        grid = RoadGrid(rectangle(-2, -9, 2, 9))
        site = Site(np.zeros(2), np.array([[0., -1.], [0., 1.]]), 5., 0., 2.)
        for approach in (0, 1):
            for _, task in lane_paths(grid, site, approach):
                task.update(decision_frame=25, completion_frame=25)
                for style in range(12):
                    positive, other = instruction_variants(task, 86, 10., style=style)
                    self.assertNotEqual(positive["text"], other["text"])
                    self.assertIn("10米", positive["text"])
                    self.assertEqual(other["forbidden_mentions"], list(task["forbidden"]))
                    if task["choice"] == "center":
                        self.assertFalse(other["explicit_avoid"])
                    else:
                        banned = "右" if task["choice"] == "left" else "左"
                        self.assertIn(banned, other["text"])
                        self.assertIn("靠左" if banned == "右" else "靠右", other["text"])

    def test_lane_choice_and_reverse_direction(self):
        """同一走廊反向行走时禁止区域随之反转，误入或回中都不能冒充靠边。"""
        grid = RoadGrid(rectangle(-2, -8, 2, 8))
        site = Site(np.zeros(2), np.array([[0., -1.], [0., 1.]]), 5, 0, 2)
        for heading in (0, 1):
            (left, task), (mid, _), (right, _) = lane_paths(grid, site, heading)
            task.update(start=left[0], goal=left[-1])
            check_task(left, task, .375)
            self.assertGreater(left[-1, 0] * (-1 if heading == 0 else 1), 0)
            self.assertEqual(list(task["forbidden"]), ["right"])
            with self.assertRaisesRegex(ValueError, "禁区"):
                check_task(right, task, .375)
            with self.assertRaisesRegex(ValueError, "持续"):
                check_task(mid, task, .375)

    def test_stop_mask_and_frequency(self):
        """按真实时间抽样，尾端记录短间隔且停止只出现一次。"""
        for fps in [10, 30]:
            motion = motion_example(fps, 2 * fps + 2)
            samples = list(windows(motion, fps))
            first, penultimate, final = [x["target"] for x in (samples[0], samples[-2], samples[-1])]
            np.testing.assert_allclose(first["future_local"][-1], [2, 0, 0])
            self.assertEqual(sum(penultimate["valid_mask"]), 1)
            self.assertAlmostEqual(penultimate["actions"][0][-1], 1 / fps)
            self.assertFalse(any(final["valid_mask"]))
            self.assertTrue(final["stop_now"])
            self.assertEqual(sum(s["target"]["stop_now"] for s in samples), 1)

    def test_angle_wrap_and_left_axis(self):
        """跨过正负 π 时使用短角，面朝负 Z 时左移对应正横坐标。"""
        t = np.arange(4) / 10
        m = frame_motion(np.column_stack((-t, 0*t, -t)),
                         np.deg2rad([179, 180, -179, -178]), t, 10)
        np.testing.assert_allclose(m["dyaw_rad"], np.deg2rad(1))
        m = frame_motion(m["body_xyz"], np.zeros(4), t, 10)
        np.testing.assert_allclose(next(windows(m, 10))["target"]["future_local"][0], [.2, .2, 0])

    def test_causal_policy_input(self):
        """替换未来媒体和离线监督后，可见输入完全一致，伪造未来索引立即失败。"""
        row = list(windows(motion_example(), 10))[5]
        row.update(episode_id="e", instruction_id="i")
        desc = dict(episode_id="e", instruction_id="i", text="靠左走。")
        video = np.arange(24, dtype=np.uint8)[:, None, None, None]
        inputs = policy_input(row, desc, 10, video.__getitem__)
        self.assertEqual(set(inputs), {"instruction_zh", "rgb", "history_mask", "relative_time_s"})
        self.assertEqual(inputs["rgb"][-1].item(), 10)
        video[11:] = 0
        row.update(target={}, goal="改动目标")
        repeated = policy_input(row, desc, 10, video.__getitem__)
        for key in inputs:
            np.testing.assert_array_equal(inputs[key], repeated[key])
        row["history"][-2] = 13
        with self.assertRaises(ValueError):
            policy_input(row, desc, 10, video.__getitem__)

    def test_real_timestamps_and_quaternion_sign(self):
        """同一姿态正负四元数等价，缺帧、错帧、错角度均需拒收。"""
        m = motion_example()
        pts = m["time_s"]
        poses = [dict(frame_index=i, timestamp_s=t, xyzw=[0, 0, 0, (-1)**i],
                      position=[0, 1, -t]) for i, t in enumerate(pts)]
        self.assertEqual(verify_timeline(m, poses, pts, 1), 0)
        for broken in [pts[:-1], pts + .1, pts * np.nan]:
            with self.assertRaises(ValueError):
                verify_timeline(m, poses, broken, 1)
        poses[4]["xyzw"] = [0, 1, 0, 0]
        with self.assertRaises(ValueError):
            verify_timeline(m, poses, pts, 1)

    def test_example_uses_ground_robot(self):
        """智寓示例沿用地面底盘和采集轨迹约束。"""
        cfg = read_config(Path("configs/examples/road-vln.yaml"))
        self.assertEqual(cfg["navmesh"]["agent_width_m"], .75)
        self.assertEqual(cfg["navigation"]["camera_trajectory_buffer_m"], 1.5)
        self.assertTrue(cfg["navigation"]["use_camera_trajectory_prior"])


class RoadBatchTests(unittest.TestCase):
    """检查未知采集地点通过相同入口生成，且批次读取不混淆不同场景。"""

    def test_import_scene_without_zhiyu_defaults(self):
        """使用自定义场景名和坐标元数据指定的轨迹名，基准配置保持原状。"""
        cfg = read_config("configs/examples/road-vln.yaml")
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "任意园区"
            source.mkdir()
            (source / "coordinate_system.json").write_text(json.dumps(
                {"camera_file": "route.json", "habitat": "Y-up"}), encoding="utf-8")
            current = for_scene(cfg, source)
            self.assertEqual(current["road_vln"]["scene_group"], source.name)
            self.assertEqual(current["navigation"]["camera_trajectory_file"],
                             str(source / "route.json"))
            self.assertEqual(cfg["scene"]["directory"], "data/zhiyu")
            self.assertEqual(current["navmesh"], cfg["navmesh"])
            migrated = source.with_name(source.name + "_habitat")
            migrated.mkdir()
            (migrated / "converted.ply").touch()
            self.assertEqual(_resolve_asset(source, "/old/location/converted.ply"),
                             migrated / "converted.ply")
            with self.assertRaises(FileNotFoundError):
                _resolve_asset(source, "missing.ply")

    def test_unknown_axes_are_rejected_before_render(self):
        """不支持的舞台坐标必须在打开高斯和网格前明确失败。"""
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            current = for_scene(read_config("configs/examples/road-vln.yaml"), source)
            (source / "park.stage_config.json").write_text('{"up":[0,0,1]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Y-up"):
                _stage(current, source / ".stage")

    def test_batch_reader_isolates_scenes(self):
        """批次只加载本轮成功场景的因果窗口，同名相对视频也应正确分开。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["river", "garden"]
            (root / "collection.json").write_text(json.dumps({"scenes": dict.fromkeys(names)}))
            for name in names:
                directory = root / name
                (directory / "training").mkdir(parents=True)
                ref = dict(episode_id=name, instruction_id="instr")
                obs = dict(next(windows(motion_example(), 10)), **ref)
                (directory / "episodes.jsonl").write_text(json.dumps(
                    dict(episode_id=name, fps=10, video="clip.mp4")))
                (directory / "instructions.jsonl").write_text(json.dumps(dict(**ref, text=name)))
                (directory / "training" / "train.jsonl").write_text(json.dumps(obs))
            with patch("imageio.v2.get_reader") as reader:
                media = reader.return_value.__enter__.return_value
                media.get_next_data.return_value = np.ones((2, 2, 3), dtype=np.uint8)
                self.assertEqual([x["instruction_zh"] for x, _ in iter_samples(root)], names)
                self.assertEqual([v.args[0].parent.name for v in reader.call_args_list], names)
                # 旧版索引默认全是训练数据，新版验证场景在训练加载时连视频都不能打开。
                (root / "collection.json").write_text(json.dumps(
                    {"scenes": {"river": {"split": "train"}, "garden": {"split": "val"}}}))
                (root / "garden/training/train.jsonl").rename(root / "garden/training/val.jsonl")
                (root / "garden/dataset.json").write_text(json.dumps({"split": "val"}))
                reader.reset_mock()
                self.assertEqual([x["instruction_zh"] for x, _ in iter_samples(root)], ["river"])
                self.assertEqual(reader.call_count, 1)
                self.assertEqual([x["instruction_zh"] for x, _ in iter_samples(root, split="val")],
                                 ["garden"])
                self.assertFalse(list(iter_samples(root / "garden")))
                with self.assertRaises(ValueError):
                    list(iter_samples(root, split="both"))
            (root / "collection.json").write_text(json.dumps({"scenes": {"..": {}}}))
            with self.assertRaisesRegex(ValueError, "场景名"):
                list(iter_samples(root))

    def test_no_split_leakage_through_aliases(self):
        """目录改名或复制同一份采集位置，都不能让两份素材跨训练和验证集合。"""
        seen = {}
        first = np.array([[2., 1.], [5., 3.]])
        check_split(seen, "park", "train", Path("mesh-a.ply"), first)
        with self.assertRaisesRegex(ValueError, "跨集合"):
            check_split(seen, "river", "val", Path("mesh-a.ply"), first+2.)
        with self.assertRaisesRegex(ValueError, "跨集合"):
            check_split(seen, "renamed", "val", Path("mesh-b.ply"), first.copy())
        with self.assertRaisesRegex(ValueError, "跨集合"):
            check_split(seen, "reordered", "val", Path("mesh-c.ply"), first[[1, 0, 1]])
        check_split(seen, "garden", "val", Path("mesh-c.ply"), first+2.)

    def test_no_leakage_when_copying_mesh_and_changing_cameras(self):
        """同一碰撞文件即使改名且换了采集子集，也不能进两个集合。"""
        with TemporaryDirectory() as tmp:
            first, other = Path(tmp)/"a.ply", Path(tmp)/"b.ply"
            first.write_bytes(b"same-mesh")
            other.write_bytes(first.read_bytes())
            seen = {}
            check_split(seen, "a", "train", first, np.array([[0., 1.]]))
            with self.assertRaisesRegex(ValueError, "跨集合"):
                check_split(seen, "b", "val", other, np.array([[2., 3.]]))
            other.write_bytes(b"diff-mesh")
            check_split(seen, "b", "val", other, np.array([[2., 3.]]))

    def test_planning_does_not_overwrite_training_batch(self):
        """纯几何检查只写自己的报告，不得覆盖可用训练批次。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "collection.json").write_text("{}")
            write_collection(root, [], {"park": "没有连续边界"}, True)
            report = json.loads((root / "collection-plan.json").read_text())
            self.assertEqual(report["failures"], {"park": "没有连续边界"})
            self.assertEqual((root / "collection.json").read_text(), "{}")
