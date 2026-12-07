"""兼容 Habitat-GS 子模块获取脚本的旧路径。"""

from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.environment.fetch_submodules import main


if __name__ == "__main__":
    main()
