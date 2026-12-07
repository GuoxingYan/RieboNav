"""组合单路线最终环境和准备阶段诊断字段。"""

import json


def build_final_report(report, config, preparation_file, habitat_version, cuda_enabled):
    """生成最终报告映射，不修改调用方的中间诊断数据。"""
    result = dict(report)
    result["environment"] = {"habitat_gs_version": habitat_version,
                             "cuda_enabled": bool(cuda_enabled)}
    result["config"] = config
    if preparation_file.exists():
        result["preparation"] = json.loads(preparation_file.read_text(encoding="utf-8"))
    return result
