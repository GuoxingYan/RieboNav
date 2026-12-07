#!/usr/bin/env bash
# 兼容原环境命令路径，具体实现见 environment/。
set -euo pipefail
SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_ROOT/environment/migrate_local_data.sh" "$@"
