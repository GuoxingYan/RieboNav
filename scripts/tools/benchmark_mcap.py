"""用已有 MCAP 传感器帧比较 RGB 和深度编码的大小、耗时与解码能力。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.reader import read_ros2_messages
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.recording.mcap import NavigationMcapWriter

DEFAULT_SOURCE = ROOT / "outputs/mcap-50/route_0003/trajectory_route_0003.mcap"
DEFAULT_RESULTS = ROOT / "outputs/mcap-benchmark"


def extract_frames(path):
    """从已有 ROS2 MCAP 读取 JPEG RGB 与 32FC1 深度帧并按时间同步。"""
    rgb_by_time, depth_by_time = {}, {}
    for item in read_ros2_messages(path, topics=["/camera/rgb", "/camera/depth"]):
        message = item.ros_msg
        if item.channel.topic == "/camera/rgb":
            if message.encoding != "rgb8":
                raise ValueError(f"基准输入 RGB 需为 rgb8，实际为 {message.encoding}")
            rgb_by_time[item.log_time] = np.frombuffer(message.data, dtype=np.uint8).reshape(
                message.height, message.step)[:, :message.width * 3].reshape(
                    message.height, message.width, 3).copy()
        else:
            if message.encoding != "32FC1":
                raise ValueError(f"基准输入深度需为 32FC1，实际为 {message.encoding}")
            depth_by_time[item.log_time] = np.frombuffer(message.data, dtype="<f4").reshape(
                message.height, message.step // 4)[:, :message.width].copy()
    common = sorted(rgb_by_time.keys() & depth_by_time.keys())
    if not common:
        raise ValueError("MCAP 中没有同步 RGB/Depth 帧")
    return [(timestamp, rgb_by_time[timestamp], depth_by_time[timestamp]) for timestamp in common]


def _image_fields(data):
    """解析小端 ROS2 Image CDR（也用于取出 rgb8 输入帧）。"""
    import struct
    offset = 4 + 8
    offset += (-(offset - 4)) % 4
    frame_len = struct.unpack_from("<I", data, offset)[0]
    frame_id = data[offset + 4:offset + 4 + frame_len - 1].decode("utf-8")
    offset += 4 + frame_len
    offset += (-(offset - 4)) % 4
    height, width = struct.unpack_from("<II", data, offset)
    offset += 8
    encoding_len = struct.unpack_from("<I", data, offset)[0]
    encoding = data[offset + 4:offset + 4 + encoding_len - 1].decode("ascii")
    offset += 4 + encoding_len
    offset += (-(offset - 4)) % 4
    offset += 1
    offset += (-(offset - 4)) % 4
    step = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    size = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    return frame_id, encoding, data[offset:offset + size], height, width, step


def run_case(frames, rgb_encoding, depth_encoding, results_dir,
             depth_compression=False):
    """写出一个编码组合的 MCAP 并测量编码、文件大小和解码。"""
    suffix = "-d32z" if depth_compression else ""
    output = results_dir / f"{rgb_encoding}-{depth_encoding}{suffix}.mcap"
    height, width = frames[0][1].shape[:2]
    options = {"rgb": {"encoding": rgb_encoding, "fps": 10, "crf": 23, "preset": "fast"},
               "depth": {"encoding": depth_encoding, "scale_m": 0.01},
               "depth_preview": {"enabled": False},
               "depth_compression": {"enabled": depth_compression},
               "depth_far_clip_m": 500}
    writer = NavigationMcapWriter(
        output, output.stem,
        {"width": width, "height": height, "fx": width / 2, "fy": width / 2,
         "cx": (width - 1) / 2, "cy": (height - 1) / 2},
        metadata=options)
    started = time.perf_counter()
    for index, (timestamp, rgb, depth) in enumerate(frames):
        normalized_time = index / 10
        stamp = writer.timestamp_ns(normalized_time)
        writer.add_frame(stamp, rgb, depth, [0, 0, 0], [0, 0, 0, 1], index)
    writer.finish()
    encode_seconds = time.perf_counter() - started

    decode_started = time.perf_counter()
    decoded_rgb = 0
    with output.open("rb") as stream:
        reader = make_reader(stream)
        h264_packets = []
        for _, channel, message in reader.iter_messages(topics=["/camera/rgb"]):
            if rgb_encoding == "jpeg":
                marker = message.data.index(b"jpeg\x00") + 5
                marker += (-marker) % 4
                size = int.from_bytes(message.data[marker:marker + 4], "little")
                with Image.open(__import__("io").BytesIO(message.data[marker + 4:marker + 4 + size])) as image:
                    image.load()
            else:
                h264_packets.append(_video_data(message.data))
            decoded_rgb += 1
    if rgb_encoding == "h264":
        with tempfile.NamedTemporaryFile(suffix=".h264") as encoded:
            encoded.write(b"".join(h264_packets))
            encoded.flush()
            decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", encoded.name,
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                                     check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if len(decoded.stdout) != len(frames) * height * width * 3:
                raise RuntimeError("H.264 全序列解码帧数与输入不一致")
    decode_seconds = time.perf_counter() - decode_started
    return {"rgb": rgb_encoding, "depth": depth_encoding,
            "depth_compression": depth_compression, "frames": len(frames),
            "file_bytes": output.stat().st_size, "encode_seconds": encode_seconds,
            "decode_seconds": decode_seconds, "decoded_rgb_frames": decoded_rgb}


def _video_data(data):
    """从 Foxglove CompressedVideo CDR 载荷提取 Annex-B 帧。"""
    import struct
    offset = 12
    frame_id_size = struct.unpack_from("<I", data, offset)[0]
    offset += 4 + frame_id_size
    offset += (-(offset - 4)) % 4
    size = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    payload = data[offset:offset + size]
    if b"h264\x00" not in data:
        raise ValueError("CompressedVideo format is not H.264")
    return payload


def main():
    """执行四种组合，并将可复现指标写入 JSON。"""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="包含同步 RGB 与 32FC1 深度的输入 MCAP")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS,
                        help="保存编码对照 MCAP 和 benchmark.json 的目录")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    results_dir = args.output_dir.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入 MCAP: {source}")
    results_dir.mkdir(parents=True, exist_ok=True)
    frames = extract_frames(source)
    results = [run_case(frames, rgb, depth, results_dir)
               for rgb in ("jpeg", "h264") for depth in ("32FC1", "16UC1")]
    results.extend(run_case(frames, rgb, "32FC1", results_dir,
                            depth_compression=True)
                   for rgb in ("jpeg", "h264"))
    report = {"source": str(source), "frames": len(frames),
              "input_resolution": list(frames[0][1].shape[:2]), "cases": results}
    (results_dir / "benchmark.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
