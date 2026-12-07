"""根据配置和已有产物判断路线是否可以续跑。"""

import json
from pathlib import Path

from src.recording.manifest import config_digest


def load_route_report(route_dir):
    """读取已有 validation.json，损坏或不完整时交给续跑逻辑重建。"""
    try:
        report = json.loads((Path(route_dir) / "validation.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return {}
    return report if isinstance(report, dict) else {}


def required_route_outputs(output_config, navigation_config=None):
    """根据本次启用的输出类型返回续跑时必须存在的文件。"""
    required = ["validation.json"] if output_config.get("validation_json", True) else []
    if output_config.get("poses_json", True):
        required.append("navigation_poses.json")
    if output_config.get("validation_json", True) and output_config.get("trajectory_topdown", True):
        required.append("trajectory_tags.json")
    if output_config.get("mcap", False):
        required.append("*.mcap")
    for enabled, filename in (
        ("video", "navigation_rgb.mp4"),
        ("poses_json", "navigation_poses.json"),
        ("trajectory_topdown", "trajectory_topdown.png"),
        ("mesh_navmesh_overlay", "mesh_navmesh_topdown.png"),
        ("gaussian_navmesh_overlay", "gaussian_topdown_raw.png"),
        ("gaussian_navmesh_overlay", "gaussian_navmesh_topdown.png"),
    ):
        if output_config.get(enabled, False):
            required.append(filename)
    if (output_config.get("camera_trajectory_density_comparison", False)
            and (navigation_config or {}).get("use_camera_trajectory_prior", True)):
        required.append("camera_trajectory_density_comparison.png")
    return required


def is_route_complete(route_dir, report, config):
    """判断路线是否可续跑跳过，避免关闭视频时仍要求 RGB 帧统计。"""
    route_dir = Path(route_dir)
    output_config = config["output"]
    if output_config.get("mcap", False):
        name = f"trajectory_{route_dir.name}.mcap"
        try:
            manifest = json.loads((route_dir / "manifest.json").read_text(encoding="utf-8"))
            size = (route_dir / name).stat().st_size
            if (manifest.get("schema_version") != 1 or manifest.get("mcap") != name
                    or manifest.get("config_sha256") != config_digest(config)
                    or size <= 0 or not any(item["path"] == name and item["size_bytes"] == size
                                           for item in manifest["artifacts"])):
                return False
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return False
    elif report.get("config") != config:
        return False
    elif (route_dir / "manifest.json").is_file():
        try:
            manifest = json.loads((route_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("config_sha256") != config_digest(config):
                return False
        except (OSError, ValueError, TypeError, AttributeError):
            return False
    if (output_config.get("validation_json", True)
            and output_config.get("video", True) and report.get("rgb_frames", 0) <= 0):
        return False
    if output_config.get("poses_json", True):
        try:
            pose_data = json.loads((route_dir / "navigation_poses.json").read_text(encoding="utf-8"))
            endpoints = (pose_data["route"]["start"], pose_data["route"]["goal"])
            if (any("agent_position" in endpoint or "camera_position" in endpoint
                    or set(endpoint) != {"position", "xyzw"}
                    or "position" not in endpoint or "xyzw" not in endpoint
                    for endpoint in endpoints)
                    or any("agent_position" in frame or "camera_position" in frame
                           or "motion" in pose_data
                           or "position" not in frame or "xyzw" not in frame
                           for frame in pose_data["frames"])):
                return False
        except (OSError, ValueError, KeyError, TypeError):
            return False
    required = required_route_outputs(output_config, config.get("navigation"))
    if output_config.get("mcap", False):
        required = [name for name in required if name != "*.mcap"]
        required.append(f"trajectory_{Path(route_dir).name}.mcap")
    if not all((Path(route_dir) / name).is_file() for name in required):
        return False
    if output_config.get("validation_json", True) and output_config.get("trajectory_topdown", True):
        if not isinstance(report.get("tags"), list) or not report["tags"]:
            return False
        try:
            tags = json.loads((route_dir / "trajectory_tags.json").read_text(encoding="utf-8"))
            if not isinstance(tags, list) or not tags:
                return False
        except (OSError, ValueError, TypeError):
            return False
    return True
