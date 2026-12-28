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

固定场景类型设为 `stair_up_down` 后，生成器按种子从 `stair_asset_directory` 选择可解析的楼梯。`stair_asset_id` 可以指定不含扩展名的文件名。两类输入分别有对应的示例。

- [stairs-glb.yaml](../configs/examples/stairs-glb.yaml) 使用 `data/stairs_glb/` 下的 Y-up 模型。从相连的水平面中提取踏面和转角平台，保留原始比例。固定摆放时用 `stair_placement_anchor.entry_point` 指定地面入口的世界坐标 XYZ，用 `yaw_rad` 指定绕 Y 轴的弧度角。改为随机放置时将 `stair_placement_anchor` 设为 `null`。
- [stair-up-down.yaml](../configs/examples/stair-up-down.yaml) 使用生成器批量导出的 `stair_000` 等模型。加载器利用生成参数表 `parameters.csv` 和踏面几何校准竖直尺度，最后统一到 Habitat Y-up。

生成器将楼梯入口对齐场景地面，把行走面并入碰撞网格副本，按布局烘焙 NavMesh。无参数薄踏面和悬挑楼梯采用连续斜面作为烘焙代理，渲染时加载同一位姿的实际 GLB。楼梯不参与静态障碍绕行。布局缓存键包含场景碰撞网格、楼梯文件、校准信息、位姿和导航参数。位置或朝向变化后，入口与原场景的连通性需要重新验证。

轨迹从最低踏面前的地面入口开始，进深小于 `stair_tread_center_max_depth_m`
（默认 0.5 m）时依次经过每级踏面中心和顶层平台。进深达到阈值的楼梯沿 NavMesh
最短路径前进，不强制采样每级踏面中心。在平台原地转向 180 度，再沿上行路线
逆序返回地面入口。短踏面按 GLB 水平中心确定落点，高度取自对应 NavMesh。梯段上使用连续加减速，精确落点对齐到整数帧。L 形和 U 形平台会尝试在运动中转向，保留平台中心和两侧梯段的必经点。连续弯道不满足可行域或速度约束时，保留中心线并停车转向。报告中的 `stair_centerline_max_error_m` 指上行和下行中每个必经踏面中心到最近轨迹帧的最大水平误差。

`motion_generation.motion_events` 依次记录 `stair_ascent`、`stair_turnaround` 和 `stair_descent`。首尾帧包含在内，两个相邻事件共享掉头起止帧。录制相机的高度和初始俯仰角分别由 `stair_camera_height_m` 与 `stair_camera_pitch_deg` 控制。

下楼时踏面可能落在视野下方。可在 `navigation_scenarios` 中指定 `stair_descent_pitch_deg`，负值表示向下看。示例在顶部掉头期间从 −15° 平滑调至 −50°，下楼的最后两秒逐渐恢复。短梯的恢复时间最多占下行时长的一半。省略该项或设为 `null` 时保持固定俯角。RGB 和深度使用同一视角，`navigation_poses.json` 按帧记录实际相机姿态。本体路线和踏面采样不受俯仰变化影响。

### 楼梯材质与抗锯齿

[![胡桃木 L 梯同一机位，左侧立板有明暗条纹，右侧显示木纹和柔和阴影](assets/stair-walnut.png)](assets/stair-walnut.mp4)

[查看 4 秒原速对照，左侧旧版有闪烁](assets/stair-walnut.mp4)。两边的本体轨迹、相机位姿和帧率相同。左侧立板与底壳重叠，视角轻微变化时两个表面会交替显示。右侧将渲染副本中的底壳内退 3 mm，保留踏面高度和导航面。

在完整上楼段追踪立板内侧的固定三维点，只比较相邻两帧都可见的点。按 0 至 255 灰度统计绝对差超过 25 的点对，胡桃木 L 梯从 7,446/16,929 降至 0/16,929，红橡木 U 梯从 4,637/15,314 降至 0/15,314。该结果仅覆盖上述立板采样点。

以下配置适用于 [GLB 楼梯示例](../configs/examples/stairs-glb.yaml)，放在现有的 `navigation_scenarios` 下。

```yaml
navigation_scenarios:
  stair_render_mode: auto
  stair_rgb_supersampling: 2
```

- `auto` 识别 `data/stairs_glb` 六款静态素模所用的踏面和辅材名称。为解决石膏底壳和立板同平面的深度冲突，在独立渲染副本中内退底壳，处理板边并加入[本地纹理](../third_party/stair_materials/README.md)。烘焙遮蔽和随放置朝向旋转的独立灯组只作用于楼梯。带贴图、顶点色、动画或未知材质的模型直接使用原文件。设为 `original` 可跳过全部外观处理。
- `stair_rgb_supersampling` 可选 1 或 2，仅增强副本启用。设为 2 时，640 × 360 的 RGB 先按 1280 × 720 渲染，再逐帧缩回。输出帧率、相机视野、位姿和深度尺寸不变。内部 RGB 像素数增加到四倍，显存紧张时可选 1。外部传入的模拟器若只提供原分辨率，实际采样倍率为 1。
- 贴图随项目提供，运行时无需下载。外观缓存位于场景的 `.stair_navmesh_cache/render/`，按源 GLB、所用贴图和处理版本区分，修改外观无需重烘焙 NavMesh。首次使用有一次性开销，纯预检跳过烘焙外观。完成录制后，查看 `validation.json` 中的 `stair_render.mode`、`visual_cache_key` 和 `rgb_supersampling`。重录请选择新输出目录，避免已完成的路线被跳过。

光照模拟常见日光和板材之间的遮挡，未测量场景真实光源。楼梯与周围高斯场景之间没有双向投影，原始高斯采集不足的高位背景仍可能模糊。
