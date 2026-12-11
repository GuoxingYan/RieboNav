# 静态障碍导航场景

## 目标

为导航轨迹生成增加可复现的静态障碍挑战场景，使输出轨迹能够表达目标遮挡绕行、窄通道绕行和近距离主动避障。普通路线仍使用现有 NavMesh 与运动学验证；场景障碍是可见资产加配置化圆形规划代理，避免把任意渲染网格误当成准确碰撞模型。

## 设计

- `navigation_scenarios.enabled` 默认关闭；启用后可用固定类型或按权重随机抽样，随机数由路线 seed 决定。
- `obstacle_goal_bypass` 在目标前放置一个代理；`near_obstacle_avoid` 在路线近侧放置一个代理；`narrow_passage_detour` 是双障碍窄路场景类型。该场景的规划分类只有 `passable` 和 `bypass`：前者最终标签为 `narrow_passage_detour`，后者最终标签为 `narrow_passage_bypass`。
- 代理参与 NavMesh A* 重新规划。可见 OBJ/GLB 资产只负责渲染；OBJ 按配置的单位换算和 Y-up 轴解释，按模型包围盒校准缩放并落地。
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
`src/generation/workflow.py`。纯几何与场景规则测试
位于 `tests/test_navigation_scenarios.py`。

## 楼梯逐级往返

固定场景类型设为 `stair_up_down` 后，生成器会按 seed 从
`stair_asset_directory` 中可解析的 `stair_*.glb` 抽取一座楼梯。可用
`stair_asset_id` 固定资产（例如验收配置中的 `stair_000`）；留空时随机选择。
`parameters.csv` 中的 `height_scale` 用于恢复生成器缩小过的竖直尺寸。GLB
的踏面法线和逐级位移用于识别输入上轴，最后统一变换到 Habitat Y-up。

楼梯被放到现有 NavMesh 地面后，会把校准后的三角面合并到场景碰撞网格副本，
再烘焙该布局的 NavMesh。楼梯是网格中的静态可行走面，不以障碍 footprint 参与
A* 绕行。缓存键包含场景网格、楼梯内容、位姿和完整 NavMesh 参数；同一布局可
直接加载缓存。位置或资产变化会生成新的布局缓存。这样比预先为每座楼梯离线烘焙
更合适，因为可行走连通性取决于楼梯在当前场景中的位置和方向。

轨迹从最低踏面前的地面入口开始，进深小于 `stair_tread_center_max_depth_m`
（默认 0.5 m）时依次经过每级踏面中心和顶层平台；进深达到阈值的楼梯沿 NavMesh
最短路径前进，不强制采样每级踏面中心。在平台原地转向 180 度，再沿上行路线
逆序返回地面入口。短踏面的中心点水平坐标严格
来自 GLB 顶面的面积加权中心；逐帧点沿相邻中心线插值，并按 NavMesh 高度投影，
不改变楼梯宽度方向中心。烘焙和轨迹两阶段都会检查入口、各级踏面、平台及逐帧
连通性。报告会记录楼梯资产、恢复尺寸、摆放变换、NavMesh 缓存键、踏面数量和
路线中心误差。

可用 `configs/examples/stair-up-down.yaml` 在 zhiyu 上固定选择 `stair_000`。
运行环境需提供 Habitat-Sim。当前 Habitat-Sim 无 Bullet，因此实现把楼梯三角面
并入静态碰撞网格副本后烘焙；渲染阶段再把同一世界坐标 OBJ 作为可见对象叠加到
Gaussian 场景。
