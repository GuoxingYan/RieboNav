# 动态行人单向避障实验实施计划

目标：在 `.scratch/dynamic-avoidance/` 内完善一套独立、可复现的万达 Habitat-GS 固定行人 A/B 对照实验，并输出轨迹、碰撞指标、俯视图、速度/净距曲线和视频入口。

架构：复用现有 NavMesh 和历史 DWA 差速控制器；实验入口负责冻结同一条机器人基线路径、同一条行人绝对时间轨迹、A/B 机器人运行和统一指标评估。避障组只改变机器人局部控制，行人轨迹与绝对时间轴不变。

技术栈：Python、NumPy、Matplotlib、Habitat-Sim、现有动态行人 driver/胶囊检测与相机视频脚本。

## 任务

- [ ] 审核历史脚本的输入与时间轴，识别会造成验收误判的路径、速度和碰撞计算问题。
- [ ] 为历史实验入口补充固定行人路径生成/验证、精确交会延迟搜索、统一 A/B 采样和差速约束指标。
- [ ] 增加结果输出：JSON/CSV/NPZ、俯视对照图、净距/速度时间曲线，并保留现有相机视频复现入口。
- [ ] 更新实验 README，写清输入、命令、输出、假设和离线规划边界。
- [ ] 补充/修正 scratch 测试，并运行测试与可用环境下的实验冒烟/端到端验证。

## 文件边界

- 修改 `.scratch/dynamic-avoidance/dynamic_avoidance.py`：固定轨迹、实验执行、指标与图表。
- 修改 `.scratch/dynamic-avoidance/test_dynamic_avoidance.py`：时间轴、连续净距和差速约束回归测试。
- 修改 `.scratch/dynamic-avoidance/README.md`：复现说明与验收口径。
- 需要时只在 `.scratch/dynamic-avoidance/results/` 写实验产物，不修改默认 `configs/` 与正式批处理入口。
