"""生成保留原始注释的路线生效配置快照。"""

from pathlib import Path
import re


def effective_config_text(config_path, config):
    """保留源 YAML 的逐项中文注释，只替换该路线实际使用的随机种子。"""
    text = Path(config_path).read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    in_navigation = False
    replaced = False
    for index, line in enumerate(lines):
        if line and not line[0].isspace() and not line.lstrip().startswith("#"):
            in_navigation = line.split(":", 1)[0].strip() == "navigation"
        if in_navigation and re.match(r"^  seed\s*:", line):
            prefix, remainder = line.split(":", 1)
            value, marker, comment = remainder.partition("#")
            suffix = f"#{comment}" if marker else ""
            newline = "\n" if line.endswith("\n") else ""
            spacing = " " if suffix else ""
            lines[index] = f"{prefix}: {config['navigation']['seed']}{spacing}{suffix}{newline}"
            replaced = True
            break
    if not replaced:
        raise ValueError(f"配置文件中未找到 navigation.seed: {config_path}")
    return "".join(lines)
