# 视频轨迹数据标注与存储规范

**Video Trajectory Annotation & Data Storage Specification**

## 一、总体规范

本规范主要用于视频轨迹数据的采集、标注、存储及后续机器人学习任务。

整体采用以下技术方案：

**ROS 2 Standard Messages + Custom Tag Schema + MCAP**

数据分为三个层次：

|数据层级|英文名称|主要内容|
|---|---|---|
|观测数据|Observation|RGB 图像、Depth 深度图|
|状态数据|State|Position、Orientation、Trajectory|
|语义标注|Annotation|运动状态、轨迹特征、环境特征等 Tag|

以一段完整的视频轨迹为单位，生成一个 MCAP 文件，记录对应的 RGB、Depth、Pose 和 Tag 信息。

## 二、视频轨迹标注规则

### 2.1 基本标注规则

1. **标注单位**：以一条完整的视频轨迹（Video Trajectory）为单位进行标注，每条轨迹对应一个或多个 Tag。

2. **多状态标注**：如果同一条轨迹中存在多种运动状态或场景特征，使用英文逗号（`,`）分隔不同 Tag。

3. **标注时间范围**：Tag 无需记录对应状态的起始帧和终止帧，仅需标注该轨迹包含的状态。

4. **标签独立性**：不同类别的 Tag 可以同时出现在同一条轨迹中。

5. **标签命名**：统一采用英文 `snake_case` 命名格式，便于数据存储、检索和模型训练。


### 2.2 Tag 分类及判定标准

#### 1. 原地转向变化（In-place Rotation）

用于标注主体在基本保持当前位置不变的情况下，发生的朝向变化。

|朝向变化角度|中文描述|英文 Tag|
|---|---|---|
|小于 15°|不标注|None|
|15° 至小于 45°|轻微原地转向|`in_place_rotation_minor`|
|45° 至小于 90°|中度原地转向|`in_place_rotation_moderate`|
|大于等于 90°|剧烈原地转向|`in_place_rotation_major`|

#### 2. 轨迹弧线及朝向变化（Curved Trajectory）

用于标注主体运动轨迹呈弧线，且运动过程中伴随朝向变化的情况。

|朝向变化角度|中文描述|英文 Tag|
|---|---|---|
|小于 15°|不标注|None|
|15° 至小于 45°|轻微弧线转向|`curved_trajectory_minor`|
|45° 至小于 90°|中度弧线转向|`curved_trajectory_moderate`|
|大于等于 90°|剧烈弧线转向|`curved_trajectory_major`|

#### 3. 直线运动（Straight Movement）

用于标注主体沿基本固定的方向移动，整体运动轨迹呈直线的情况。

|中文描述|英文 Tag|判定标准|
|---|---|---|
|直线前进|`straight_forward`|连续前进距离至少 2 m，且该段朝向变化小于 5°|
|直线后退|`straight_backward`|连续后退距离至少 2 m，且该段朝向变化小于 5°|

说明：

- 直线前进和直线后退属于两种独立的运动状态。

- 后退仅包含直线后退这一种情况，不再单独设置其他后退类型。


#### 4. 高度变化（Elevation Change）

根据整条轨迹位姿的垂直坐标范围判断高度变化。垂直坐标最大值与最小值之差达到配置阈值时，添加 `elevation_change`；默认阈值为 `0.15 m`。该标签只表示轨迹存在高度变化，不判断变化来自台阶、斜坡或其他原因。

|中文描述|英文 Tag|判定标准|
|---|---|---|
|高度变化|`elevation_change`|轨迹位姿垂直坐标的最大值与最小值之差达到配置阈值|

### 2.3 Tag 汇总

目前汇总 14 个 Tag：

|序号|标注类别|英文 Tag|
|---|---|---|
|1|轻微原地转向|`in_place_rotation_minor`|
|2|中度原地转向|`in_place_rotation_moderate`|
|3|剧烈原地转向|`in_place_rotation_major`|
|4|轻微弧线转向|`curved_trajectory_minor`|
|5|中度弧线转向|`curved_trajectory_moderate`|
|6|剧烈弧线转向|`curved_trajectory_major`|
|7|直线前进|`straight_forward`|
|8|直线后退|`straight_backward`|
|9|高度变化|`elevation_change`|
|10|目标附近障碍物绕行|`obstacle_goal_bypass`|
|11|双障碍窄路通行|`narrow_passage_detour`|
|12|沿可通行区域边缘行进|`edge_follow`|
|13|双障碍窄路绕行|`narrow_passage_bypass`|
|14|路线附近障碍物绕行|`near_obstacle_avoid`|

窄路分类和最终标签的对应关系见[静态障碍导航场景](navigation-scenarios.md)。

## 三、数据格式与存储规范

### 3.1 整体存储方案

采用 MCAP 作为统一的数据容器，使用 ROS 2 标准消息记录观测数据和状态数据，使用自定义 Schema 记录轨迹语义标签。

一个视频轨迹对应一个 MCAP 文件。

建议文件命名格式：

`trajectory_{trajectory_id}.mcap`

例如：

`trajectory_000001.mcap`

### 3.2 MCAP Channel 组织方式

|Channel Topic|消息类型 / Schema|数据内容|写入方式|
|---|---|---|---|
|`/camera/rgb`|JPEG：`sensor_msgs/msg/CompressedImage`；H.264：`foxglove_msgs/msg/CompressedVideo`|RGB 图像|每帧一条消息，格式由配置选择|
|`/camera/depth`|`sensor_msgs/msg/Image`|米制 `32FC1` 或量化 `16UC1` 深度|每帧一条消息|
|`/camera/info`|`sensor_msgs/msg/CameraInfo`|相机内参|每条路线首帧写入一次|
|`/trajectory/pose`|`geometry_msgs/msg/PoseStamped`|主体位置和朝向|每帧一条消息，与图像共用时间戳|
|`/trajectory/tags`|自定义 Protobuf `wanda_nav.TrajectoryTags`|轨迹级语义标签|每条路线写入一次|
|`/trajectory/metadata`|JSON|轨迹编号、坐标、时间戳来源和编码配置|每条路线写入一次|
|`/camera/depth_preview`|`sensor_msgs/msg/Image`|用于查看的灰度深度预览|仅在预览开关开启时写入|
|`/camera/depth_compressed`|自定义 `D32Z` 二进制格式|zlib 压缩的浮点深度副本|仅在压缩开关开启时写入|

时间戳以生成开始时的 UTC 时间为基准，加上模拟时间。Pose 使用 `world` 坐标系，单位为米，坐标轴为 Habitat Y-up，四元数顺序为 `x,y,z,w`。编码和可选 Channel 的开关见相机配置；轨迹级详细结构见各自小节。


### 3.3 RGB 图像数据（Observation - RGB）

RGB Channel `/camera/rgb` 按配置使用以下一种消息格式：

|编码配置|消息类型|内容|
|---|---|---|
|`jpeg`|`sensor_msgs/msg/CompressedImage`|`format` 为 JPEG，`data` 为压缩帧字节|
|`h264`|`foxglove_msgs/msg/CompressedVideo`|`format` 为 `h264`，`data` 为单帧 Annex-B 数据|

每帧保留相机时间戳和 `camera_color_optical_frame` 坐标系标识。具体编码、画质或视频参数由相机配置确定。

### 3.4 Depth 深度图数据（Observation - Depth）

采用 ROS 2 标准消息：

`sensor_msgs/msg/Image`

当前支持的编码方式：

|Encoding|数据类型|深度单位|说明|
|---|---|---|---|
|`16UC1`|16-bit unsigned integer|由 `scale_m` 指定，默认每单位 `0.01 m`|量化深度，默认无效值为 `0`|
|`32FC1`|32-bit float|m|浮点深度|

`16UC1` 的深度值按配置的 `scale_m` 还原为米；无效值由 `invalid_value` 指定。每帧深度使用 `camera_depth_optical_frame` 坐标系标识。


### 3.5 Pose 位置与朝向数据（State - Pose）

采用 ROS 2 标准消息：

`geometry_msgs/msg/PoseStamped`

每条 Pose 记录一个时间点的主体位置和朝向。当前写入的 `frame_id` 为 `world`，位置采用 Habitat Y-up 世界坐标，单位为米；朝向四元数顺序为 `x,y,z,w`。

**Position（位置）**

|字段|含义|单位|
|---|---|---|
|position.x|X 轴位置|m|
|position.y|Y 轴位置|m|
|position.z|Z 轴位置|m|

**Orientation（朝向）**

使用 Quaternion（四元数）表示。

|字段|含义|
|---|---|
|orientation.x|四元数 X|
|orientation.y|四元数 Y|
|orientation.z|四元数 Z|
|orientation.w|四元数 W|

示例：

```
header:
  stamp:
    sec: 1730000000
    nanosec: 0
  frame_id: "world"

pose:
  position:
    x: 1.25
    y: 0.50
    z: 0.00

  orientation:
    x: 0.0
    y: 0.0
    z: 0.3827
    w: 0.9239
```

说明：

- Position 使用米（m）作为单位。

- Orientation 统一使用 Quaternion。

- 四元数排列顺序统一为 x、y、z、w。

- 所有 Pose 按时间顺序记录，形成完整的轨迹序列。


### 3.6 相机内参（Camera Intrinsics）

采用 ROS 2 标准消息：

`sensor_msgs/msg/CameraInfo`

当前 `CameraInfo` 消息在路线首帧写入，包含图像宽高、畸变模型、畸变参数、内参矩阵、校正矩阵、投影矩阵和相机坐标系。RGB 与 Depth 使用各自的 optical frame 标识。

### 3.7 轨迹语义标签（Annotation - Tags）

采用自定义 Protobuf Schema 记录。

Tag 是针对整条视频轨迹的整体描述，不需要在每一帧重复记录，也不需要记录起始帧和终止帧。

建议数据结构：

```
{
  "trajectory_id": "trajectory_000001",
  "tags": [
    "straight_forward",
    "elevation_change"
  ]
}
```
字段说明：

|字段|类型|含义|
|---|---|---|
|trajectory_id|string|轨迹唯一 ID|
|tags|repeated string|轨迹包含的语义标签|

注意：上述 JSON 仅用于说明字段结构，实际 MCAP 中建议使用正式定义的 Protobuf Schema，并通过 MCAP Schema 和 Channel 进行存储。

## 四、时间戳与数据同步规范

RGB、Depth、Pose 必须采用统一的时间基准，以保证不同类型的数据能够正确关联。

|数据|时间戳要求|
|---|---|
|RGB|每帧使用生成时间戳|
|Depth|每帧使用生成时间戳|
|Pose|每帧使用对应生成时间戳|
|CameraInfo|在路线首帧写入相机参数|
|Tags|与对应 trajectory_id 关联|

当前生成流程按同一模拟时间写入 RGB、Depth 和 Pose，并以生成开始时的 UTC 时间构造消息时间戳。MCAP 写入时间戳和消息中的时间戳一致；CameraInfo 与 Tags 是路线级消息，不要求与每帧数据具有相同频率。


## 五、数据组织与文件结构

每条路线单独写出一个 MCAP 文件。Protobuf Tag Schema 作为 MCAP Schema 内嵌，不会另行生成 `tag_schema.proto` 文件。

批次结果通常按路线目录组织，例如：

```
outputs/<batch>/
└── route_0000/
    ├── trajectory_route_0000.mcap
    ├── navigation_poses.json
    ├── validation.json
    └── manifest.json
```

`manifest.json` 索引路线产物，MCAP 内的 `trajectory_id` 用于关联该路线的帧数据与 Tags。

## 六、标注示例

**示例 1：直线前进**

```
{
  "trajectory_id": "trajectory_000001",
  "tags": [
    "straight_forward"
  ]
}
```

**示例 2：直线后退**

```
{
  "trajectory_id": "trajectory_000002",
  "tags": [
    "straight_backward"
  ]
}
```

**示例 3：中度原地转向，同时存在高度变化**

```
{
  "trajectory_id": "trajectory_000003",
  "tags": [
    "in_place_rotation_moderate",
    "elevation_change"
  ]
}
```

**示例 4：轻微弧线转向，同时存在高度变化**

```
{
  "trajectory_id": "trajectory_000004",
  "tags": [
    "curved_trajectory_minor",
    "elevation_change"
  ]
}
```
