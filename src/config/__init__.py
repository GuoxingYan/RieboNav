"""提供不依赖 Habitat 的配置加载与路径解析入口。"""

from .loader import load_config, resolve_path

__all__ = ["load_config", "resolve_path"]
