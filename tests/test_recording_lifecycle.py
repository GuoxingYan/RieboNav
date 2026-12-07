"""验证轨迹记录器在成功、异常和初始化失败时的资源所有权。"""

import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from src.recording.trajectory_recorder import TrajectoryRecorder


class _FakeVideoWriter:
    """记录视频 writer 的写入和关闭调用。"""

    def __init__(self):
        """初始化空的调用记录。"""
        self.appended = []
        self.close_count = 0

    def append_data(self, frame):
        """记录一帧视频数据。"""
        self.appended.append(frame)

    def close(self):
        """记录视频 writer 已关闭。"""
        self.close_count += 1


class _FakeMcapWriter:
    """记录 MCAP writer 的帧写入和结束调用。"""

    def __init__(self, fail_finish=False):
        """初始化可选的完成失败行为。"""
        self.depth_encoding = "32FC1"
        self.fail_finish = fail_finish
        self.frames = []
        self.finish_count = 0
        self.abort_count = 0

    def timestamp_ns(self, timestamp_s):
        """把测试时间转换为纳秒时间戳。"""
        return int(float(timestamp_s) * 1_000_000_000)

    def add_frame(self, timestamp_ns, rgb, depth, position, xyzw, index):
        """记录一帧 MCAP 数据。"""
        self.frames.append((timestamp_ns, rgb, depth, position, xyzw, index))

    def finish(self):
        """记录正常结束，按测试配置模拟失败。"""
        self.finish_count += 1
        if self.fail_finish:
            raise RuntimeError("finish failed")

    def abort(self):
        """记录异常中止。"""
        self.abort_count += 1


class RecordingLifecycleTest(unittest.TestCase):
    """检查记录资源由一个对象统一拥有并释放。"""

    def _config(self, video=True, mcap=True):
        """返回最小记录配置。"""
        return {"video": video, "mcap": mcap}

    def test_mcap_creation_failure_closes_video_writer(self):
        """MCAP 构造失败时，已创建的视频 writer 必须立即关闭。"""
        video = _FakeVideoWriter()

        def create_video(*args, **kwargs):
            """返回测试视频 writer。"""
            return video

        def create_mcap(*args, **kwargs):
            """模拟 MCAP 初始化失败。"""
            raise RuntimeError("mcap init failed")

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "mcap init failed"):
                TrajectoryRecorder(
                    Path(directory), "route_0000", self._config(),
                    {"width": 2, "height": 2}, 10,
                    video_writer_factory=create_video,
                    mcap_writer_factory=create_mcap,
                    require_files=False,
                )
        self.assertEqual(video.close_count, 1)

    def test_exception_aborts_mcap_and_closes_video(self):
        """帧处理异常离开上下文时不得调用完成，必须中止并清理。"""
        video = _FakeVideoWriter()
        mcap = _FakeMcapWriter()

        with tempfile.TemporaryDirectory() as directory:
            recorder = TrajectoryRecorder(
                Path(directory), "route_0000", self._config(),
                {"width": 2, "height": 2}, 10,
                video_writer_factory=lambda *args, **kwargs: video,
                mcap_writer_factory=lambda *args, **kwargs: mcap,
                require_files=False,
            )
            with self.assertRaisesRegex(RuntimeError, "frame failed"):
                with recorder:
                    raise RuntimeError("frame failed")

        self.assertEqual(video.close_count, 1)
        self.assertEqual(mcap.finish_count, 0)
        self.assertEqual(mcap.abort_count, 1)

    def test_normal_context_finishes_both_writers(self):
        """正常离开上下文时视频和 MCAP 都应完成且只完成一次。"""
        video = _FakeVideoWriter()
        mcap = _FakeMcapWriter()

        with tempfile.TemporaryDirectory() as directory:
            with TrajectoryRecorder(
                    Path(directory), "route_0000", self._config(),
                    {"width": 2, "height": 2}, 10,
                    video_writer_factory=lambda *args, **kwargs: video,
                    mcap_writer_factory=lambda *args, **kwargs: mcap,
                    require_files=False) as recorder:
                recorder.write_frame(0.0, b"rgb", b"depth", [0, 0, 0], [0, 0, 0, 1], 0)

        self.assertEqual(video.close_count, 1)
        self.assertEqual(mcap.finish_count, 1)
        self.assertEqual(mcap.abort_count, 0)
        self.assertEqual(len(mcap.frames), 1)

    def test_finish_failure_aborts_mcap(self):
        """完成阶段失败时也要执行中止，避免把半成品当成成功结果。"""
        video = _FakeVideoWriter()
        mcap = _FakeMcapWriter(fail_finish=True)

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "finish failed"):
                with TrajectoryRecorder(
                        Path(directory), "route_0000", self._config(),
                        {"width": 2, "height": 2}, 10,
                        video_writer_factory=lambda *args, **kwargs: video,
                        mcap_writer_factory=lambda *args, **kwargs: mcap,
                        require_files=False):
                    pass

        self.assertEqual(video.close_count, 1)
        self.assertEqual(mcap.finish_count, 1)
        self.assertEqual(mcap.abort_count, 1)

    def test_video_close_failure_leaves_no_published_files(self):
        """视频关闭失败不能把已完成 MCAP 或残留视频当成成功产物。"""
        class FileVideo(_FakeVideoWriter):
            """模拟已写入临时文件但关闭失败的视频 writer。"""

            def __init__(self, path):
                """记录写出位置。"""
                super().__init__()
                self.path = path
                path.write_bytes(b"partial-video")

            def close(self):
                """模拟 FFmpeg 封装失败。"""
                super().close()
                raise RuntimeError("video close failed")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mcap = _FakeMcapWriter()
            with self.assertRaisesRegex(RuntimeError, "video close failed"):
                with TrajectoryRecorder(
                        root, "route_0000", self._config(), {}, 10,
                        video_writer_factory=lambda path, **kwargs: FileVideo(path),
                        mcap_writer_factory=lambda *args, **kwargs: mcap):
                    pass
            self.assertEqual(mcap.abort_count, 1)
            self.assertFalse((root / "navigation_rgb.mp4").exists())
            self.assertFalse((root / "trajectory_route_0000.mcap").exists())
            self.assertFalse(list(root.glob(".recording-*")))

    def test_publish_failure_restores_previous_outputs(self):
        """发布第二个文件失败时恢复旧产物并清理本次临时文件。"""
        class FileVideo(_FakeVideoWriter):
            """在关闭时写出测试视频。"""

            def __init__(self, path):
                """保存待关闭的临时路径。"""
                super().__init__()
                self.path = path

            def close(self):
                """模拟封装完成后生成视频文件。"""
                super().close()
                self.path.write_bytes(b"new-video")

        class FileMcap(_FakeMcapWriter):
            """在完成时写出测试 MCAP。"""

            def __init__(self, path):
                """保存待完成的临时路径。"""
                super().__init__()
                self.path = path

            def finish(self):
                """模拟 MCAP 底层 writer 关闭并写出文件。"""
                super().finish()
                self.path.write_bytes(b"new-mcap")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "navigation_rgb.mp4"
            mcap = root / "trajectory_route_0000.mcap"
            video.write_bytes(b"old-video")
            mcap.write_bytes(b"old-mcap")
            replace = os.replace
            failed = False

            def fail_second(source, target):
                """仅让新 MCAP 发布失败一次，以允许回滚操作继续。"""
                nonlocal failed
                if Path(target) == mcap and not failed:
                    failed = True
                    raise OSError("publish failed")
                return replace(source, target)

            with patch("src.recording.trajectory_recorder.os.replace",
                       side_effect=fail_second):
                with self.assertRaisesRegex(OSError, "publish failed"):
                    with TrajectoryRecorder(
                            root, "route_0000", self._config(), {}, 10,
                            video_writer_factory=lambda path, **kwargs: FileVideo(path),
                            mcap_writer_factory=lambda path, *args, **kwargs: FileMcap(path)):
                        pass
            self.assertEqual(video.read_bytes(), b"old-video")
            self.assertEqual(mcap.read_bytes(), b"old-mcap")
            self.assertFalse(list(root.glob(".recording-*")))

    def test_completed_outputs_appear_only_after_both_writers_close(self):
        """录像中只有临时文件，正常完成后才出现可索引的正式文件。"""
        class FileVideo(_FakeVideoWriter):
            """写出真实占位文件的视频替身。"""

            def __init__(self, path):
                """记录暂存路径。"""
                super().__init__()
                self.path = path
                self.path.write_bytes(b"partial")

            def close(self):
                """将视频内容写至暂存文件。"""
                super().close()
                self.path.write_bytes(b"video")

        class FileMcap(_FakeMcapWriter):
            """写出真实占位文件的 MCAP 替身。"""

            def __init__(self, path):
                """记录暂存路径。"""
                super().__init__()
                self.path = path

            def finish(self):
                """将 MCAP 内容写至暂存文件。"""
                super().finish()
                self.path.write_bytes(b"mcap")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with TrajectoryRecorder(
                    root, "route_0000", self._config(), {}, 10,
                    video_writer_factory=lambda path, **kwargs: FileVideo(path),
                    mcap_writer_factory=lambda path, *args, **kwargs: FileMcap(path)):
                self.assertFalse((root / "navigation_rgb.mp4").exists())
                self.assertFalse((root / "trajectory_route_0000.mcap").exists())
            self.assertEqual((root / "navigation_rgb.mp4").read_bytes(), b"video")
            self.assertEqual((root / "trajectory_route_0000.mcap").read_bytes(), b"mcap")
            self.assertFalse(list(root.glob(".recording-*")))


if __name__ == "__main__":
    unittest.main()
