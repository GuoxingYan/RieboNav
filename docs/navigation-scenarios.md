# 静态障碍导航场景

## 目标

为导航轨迹生成增加可复现的静态障碍挑战场景，使输出轨迹能够表达目标遮挡绕行、窄通道绕行、沿边行走和近距离主动避障。普通路线仍使用现有 NavMesh 与运动学验证；场景障碍是可见资产加配置化圆形规划代理，避免把任意渲染网格误当成准确碰撞模型。

## 设计

- `navigation_scenarios.enabled` 默认关闭；启用后可用固定类型或按权重随机抽样，随机数由路线 seed 决定。
- `obstacle_goal_bypass` 在目标前放置一个代理；`near_obstacle_avoid` 在路线近侧放置一个代理；`narrow_passage_detour` 是双障碍窄路场景类型。该场景的规划分类只有 `passable` 和 `bypass`：前者最终标签为 `narrow_passage_detour`，后者最终标签为 `narrow_passage_bypass`。
- 代理参与 NavMesh A* 重新规划。可见 OBJ/GLB 资产只负责渲染；OBJ 按配置的单位换算和 Y-up 轴解释，按模型包围盒校准缩放并落地。
- `edge_follow` 从当前 NavMesh 连通岛的边界提取路径并向内偏移指定距离，作为整条路线模式；无法构造合法边界路线时失败，不回退成普通路线。
- 场景 tag 只有在场景成功应用后才写入轨迹 tag。验证报告记录场景类型、资产、代理尺寸、净距和采样 seed。

## 配置和运行

默认配置中场景关闭。通过配置文件启用并固定一种场景，例如：

```yaml
navigation_scenarios:
  enabled: true
  mode: fixed
  fixed_type: obstacle_goal_bypass
  asset_directory: data/CloudRoboNavigationObstacles
  asset_format: obj
  asset_units_to_meters: 1.0
```

`asset_directory` 需指向用户本地障碍资产；资产本身不随代码提交。场景采样依赖可用的 NavMesh 和相机采集轨迹先验。输出报告中的 `all_steps_navigable`、`max_camera_trajectory_distance_m`、`navigation_scenario.tag_applied` 与代理净距用于验收；失败路线保留 `failure.json`，不能当成成功样本。

## 实现边界

规划代理为水平圆形 footprint，和任意网格的真实碰撞形状并不等价。障碍绕行会受周边 NavMesh 空间、轨迹缓冲区、运动曲率和 rich 路线长度限制；这些条件不兼容时应重采样或报告失败。Gaussian/mesh 叠加沿用既有场景渲染流程，障碍外观通过 Habitat 对象实例叠加显示。

核心实现位于 `src/obstacles/scenarios.py`、`src/obstacles/orchestration/`、
`src/navigation/avoidance.py`、`src/navigation/planner.py` 与
`src/generation/workflow.py`；旧根模块保留兼容导入。纯几何与场景规则测试
位于 `tests/test_navigation_scenarios.py`。
