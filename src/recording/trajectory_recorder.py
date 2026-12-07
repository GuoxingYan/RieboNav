"""管理单条导航轨迹的视频与 MCAP 记录资源及其异常生命周期。"""

from pathlib import Path
import os
import shutil
import tempfile

from src.recording.mcap import NavigationMcapWriter


def _create_video_writer(path, fps):
    """创建默认的逐帧视频写入器，并延迟导入图像库。"""
    import imageio.v2 as imageio

    return imageio.get_writer(str(path), fps=fps, macro_block_size=2)


class TrajectoryRecorder:
    """统一拥有单条路线的视频 writer 与 MCAP writer。"""

    def __init__(self, output_dir, trajectory_id, output_config, camera_info, fps,
                 metadata=None, tags=None, video_writer_factory=None,
                 mcap_writer_factory=None, video_filename="navigation_rgb.mp4",
                 mcap_filename=None, require_files=True):
        """按输出开关创建资源，后续初始化失败时立即回收已创建资源。"""
        self.output_dir = Path(output_dir)
        self.trajectory_id = str(trajectory_id)
        self.output_config = output_config
        self.camera_info = camera_info
        self.fps = float(fps)
        self.metadata = metadata or {}
        self.tags = list(tags or [])
        self.video_path = self.output_dir / video_filename
        self.mcap_path = self.output_dir / (
            mcap_filename or f"trajectory_{self.trajectory_id}.mcap")
        if self.video_path.parent != self.output_dir or self.mcap_path.parent != self.output_dir:
            raise ValueError("录制文件名不能包含目录")
        self._staging_dir = None
        self._strict_files = require_files
        self.video_writer = None
        self.mcap_writer = None
        self._closed = False
        video_factory = video_writer_factory or _create_video_writer
        mcap_factory = mcap_writer_factory or NavigationMcapWriter
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._staging_dir = Path(tempfile.mkdtemp(
                prefix=".recording-", dir=self.output_dir))
            if output_config.get("video", False):
                self.video_writer = video_factory(
                    self._staging_dir / self.video_path.name, fps=self.fps)
            if output_config.get("mcap", False):
                self.mcap_writer = mcap_factory(
                    self._staging_dir / self.mcap_path.name, self.trajectory_id, camera_info,
                    metadata=self.metadata, tags=self.tags)
        except Exception:
            self._abort_resources()
            raise

    @property
    def depth_encoding(self):
        """返回 MCAP 深度编码；未启用 MCAP 时返回空值。"""
        return getattr(self.mcap_writer, "depth_encoding", None)

    def __enter__(self):
        """返回当前记录器，支持在帧循环外层使用上下文管理器。"""
        return self

    def __exit__(self, exception_type, exception, traceback):
        """正常退出完成写入，异常退出中止并回收所有资源。"""
        if exception_type is None:
            self.finish()
        else:
            self._abort_resources()
        return False

    def write_frame(self, timestamp_s, rgb, depth, position, xyzw, index):
        """把同一仿真时刻的 RGB 和可选深度写入已启用的输出。"""
        if self.video_writer is not None:
            self.video_writer.append_data(rgb)
        if self.mcap_writer is not None:
            if depth is None:
                raise ValueError("启用 MCAP 时每帧必须提供深度数据")
            timestamp_ns = self.mcap_writer.timestamp_ns(timestamp_s)
            self.mcap_writer.add_frame(
                timestamp_ns, rgb, depth, position, xyzw, index)

    def finish(self):
        """完成所有 writer 后才将同一路线的产物发布到正式目录。"""
        if self._closed:
            return
        try:
            self._close_video_writer()
            if self.mcap_writer is not None:
                self.mcap_writer.finish()
            self._publish()
        except Exception:
            self._abort_resources()
            raise
        self._closed = True
        self._remove_staging()

    def _publish(self):
        """先备份本次覆盖的旧文件，发布失败时仅回滚本次产物。"""
        paths = [path for enabled, path in (
            (self.output_config.get("video", False), self.video_path),
            (self.output_config.get("mcap", False), self.mcap_path))
            if enabled]
        backups, published = [], []
        try:
            for path in paths:
                staged = self._staging_dir / path.name
                if not staged.is_file():
                    if self._strict_files:
                        raise RuntimeError(f"记录产物缺失：{staged}")
                    continue
                if path.exists():
                    backup = self._staging_dir / f".previous-{path.name}"
                    shutil.copy2(path, backup)
                    backups.append((path, backup))
                os.replace(staged, path)
                published.append(path)
        except Exception:
            for path in published:
                path.unlink(missing_ok=True)
            for path, backup in backups:
                if backup.is_file():
                    os.replace(backup, path)
            raise

    def abort(self):
        """主动中止记录并尽力关闭全部底层资源。"""
        self._abort_resources()

    def _close_video_writer(self):
        """关闭视频 writer，并保证重复调用不会重复关闭同一对象。"""
        writer = self.video_writer
        self.video_writer = None
        if writer is not None:
            writer.close()

    def _abort_resources(self):
        """按尽力原则中止 MCAP 并关闭视频，避免清理异常遮蔽原始错误。"""
        if self._closed:
            return
        mcap_writer = self.mcap_writer
        self.mcap_writer = None
        if mcap_writer is not None:
            try:
                mcap_writer.abort()
            except Exception:
                pass
        try:
            self._close_video_writer()
        except Exception:
            pass
        self._closed = True
        self._remove_staging()

    def _remove_staging(self):
        """删除本次录制拥有的临时目录，不触碰其它产物。"""
        if self._staging_dir is not None:
            shutil.rmtree(self._staging_dir, ignore_errors=True)
            self._staging_dir = None


__all__ = ["TrajectoryRecorder"]
