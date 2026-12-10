# NavMesh Editor 使用说明

本文说明 Habitat-GS 附带的 NavMesh Editor 用途、启动方式和编辑流程。编辑器源码位于本机 `habitat-gs/web_tools/navmesh_editor/`，该 `habitat-gs/` 目录被 Git 忽略，不属于 RieboNav 仓库；使用前需要在本机准备 Habitat-GS 源码以及 Flask、NumPy 和 Habitat-Sim 运行环境。

## 先说明一个关键点

这个工具不是直接编辑 `.navmesh` 三角形的建模器，而是通过“编辑可行走区域后重新烘焙”的方式生成 NavMesh：

1. 读取已有 `.navmesh` 的边界轮廓。
2. 将边界轮廓加载成可编辑的蓝色 `drawn area`。
3. 修改蓝色可行走区域或添加障碍洞。
4. 点击 `Save navmesh`，使用 Recast 重新烘焙并覆盖场景目录中的 `.navmesh`。

因此，界面中只能编辑 `drawn area`、不能逐三角形直接编辑 `navmesh`，是当前工具的设计行为，不是启动异常。

工具内部会将已有 NavMesh 的 outline 转换成编辑多边形，再调用 `habitat_sim.recompute_navmesh()` 重新生成结果。它不支持移动、删除或手工修改已烘焙 NavMesh 中的单个三角形。

## 启动工具

从 RieboNav 本机的 Habitat-GS checkout 中启动：

```bash
cd /data/projects/RieboNav/habitat-gs
conda activate cloudrobo-habitat-gs
python web_tools/navmesh_editor/server.py \
  --port 8080 \
  --gs-dir /data/projects/RieboNav/data/ \
  --scene Wanda_Plaza_yup
```

服务端 Python 需要 Flask 和 NumPy；执行 NavMesh 烘焙的 worker 还需要 Habitat-Sim。若 Habitat-Sim 位于其他 Python 环境，可通过 `--habitat-python` 指定解释器。

如果希望加载已有 NavMesh 时，初始蓝色轮廓尽量贴近绿色 NavMesh，可以使用高保真参数：

```bash
python web_tools/navmesh_editor/server.py \
  --port 8080 \
  --gs-dir /你的场景目录 \
  --outline-max-verts 100000 \
  --outline-epsilon 0 \
  --outline-vertex-quantization 0.000001 \
  --outline-min-loop-area 0
```

然后在浏览器打开：

```text
http://localhost:8080
```

如果服务运行在远程机器上，可以在本机建立 SSH 端口转发：

```bash
ssh -L 8080:localhost:8080 user@remote-host
```

随后仍然访问本机的 `http://localhost:8080`。

`--gs-dir` 应指向包含场景目录的路径。工具会扫描其中的 `*.gs.ply` 文件，并查找同名的 `.navmesh` 文件。

### 初始蓝色轮廓参数

以下参数只影响“已有绿色 NavMesh 转换为初始蓝色可编辑轮廓”的过程，不影响点击 `Save navmesh` 时 Recast 的烘焙参数：

- `--outline-max-verts`：蓝色边界最多保留的顶点数，默认 `2000`。值越大越能保留绿色 NavMesh 的边界细节。建议高保真时使用 `100000`。
- `--outline-epsilon`：RDP 轮廓简化误差，单位为米，默认 `0.005`。值越小越接近绿色边界；设为 `0` 可关闭基于误差的简化。
- `--outline-vertex-quantization`：提取边界时合并近似相同顶点的量化步长，单位为米，默认 `0.001`。值越小越少合并；建议高保真时使用 `0.000001`。
- `--outline-min-loop-area`：过滤小边界环的面积阈值，单位为平方米，默认 `0.3`。设为 `0` 可保留所有边界环和小洞。

初始蓝色轮廓与绿色 NavMesh 的差异主要来自四项：边界顶点合并、轮廓简化、顶点数量上限和小面积边界环过滤。绿色是三角形网格，蓝色是可编辑多边形，因此默认参数只能尽量减少差异，不能在所有场景中保证严格相同。

若要让几何边界尽可能一致，应关闭这些近似操作：

```bash
--outline-max-verts 100000 \
--outline-epsilon 0 \
--outline-vertex-quantization 0.000001 \
--outline-min-loop-area 0
```

只有在边界能够正确闭合、所有连通区域和洞都被保留、没有触发顶点上限，并且没有发生数值合并或简化时，蓝色轮廓才可能与绿色 NavMesh 的 XZ 外边界完全一致。即使如此，蓝色仍然是边界轮廓，绿色仍然是三角形填充，显示上的细线和三角剖分差异属于正常现象。

## 界面操作

- `Draw area`：重新绘制可行走区域。
- `Modify`：移动、插入或删除蓝色轮廓顶点。
- `Obstacle`：绘制障碍洞，将区域从可行走范围中扣除。
- `Clear`：清空当前编辑区域。
- `Undo` / `Redo`：撤销或重做编辑。
- `Hide navmesh`：隐藏或显示绿色 NavMesh 结果，仅影响显示。
- `Hide drawn area`：隐藏或显示蓝色编辑轮廓，仅影响显示。
- `Save navmesh`：重新烘焙并保存 NavMesh。

快捷键和视角操作：

- `Enter`：结束当前区域或障碍洞的绘制。
- `B`：切换到绘制模式。
- `V`：切换到修改模式。
- `O`：切换到障碍洞绘制模式。
- `Ctrl+Z`：撤销。
- `Ctrl+Shift+Z` 或 `Ctrl+Y`：重做。
- 左键：编辑区域。
- Alt+左键：删除选中点
- 右键拖动：旋转视角。
- `WASD`：移动视角。
- `Z` / `X`：上下移动视角。
- 方向键：转动和俯仰视角。
- 滚轮：缩放。

## 修改已有 NavMesh

推荐按以下流程操作：

1. 在场景列表中选择带 `✓` 的场景，表示该场景已有 NavMesh。
2. 工具会将已有 NavMesh 的外轮廓加载为蓝色 `drawn area`。
3. 点击 `Modify`。
4. 拖动边界顶点，或插入、删除顶点来修改可行走范围。
5. 对障碍区域选择 `Obstacle`，绘制闭合洞。
6. 检查 `floor` 高度是否与场景地面一致。
7. 点击 `Save navmesh`。
8. 等待页面提示保存成功。

保存后，工具会将结果写回场景目录中的：

```text
<scene>/<scene>.navmesh
```

## 重新绘制全新区域

如果已有轮廓不适合作为编辑起点，可以直接使用 `Draw area`：

1. 点击 `Clear` 清空当前轮廓。
2. 点击 `Draw area`。
3. 在顶视图中依次点击可行走区域的边界点。
4. 按 `Enter` 闭合区域。
5. 如有障碍物，使用 `Obstacle` 绘制一个或多个洞。
6. 点击 `Save navmesh` 重新烘焙。

至少需要三个顶点才能生成有效的外轮廓。

## Advanced 参数

高级设置控制 Recast 烘焙行为：

- `radius`：代理半径。NavMesh 边缘会向内收缩，以避免机器人身体贴墙或穿过孔洞。设为 `0` 时，结果更接近绘制区域本身。
- `height`：代理高度。垂直净空不足的区域会被过滤。
- `climb`：最大可攀爬高度，用于处理台阶或低矮边缘。
- `slope`：最大可行走坡度，单位为度。
- `cell`：Recast 栅格尺寸。值越小，边界越精细，但烘焙更慢。

一般情况下可以先使用默认值。若希望机器人与墙体保持更大距离，应保留正的 `radius`，例如 `0.25` 或 `0.4`；若希望结果尽可能贴合手绘边界，可先将 `radius` 设为 `0`。

## 与 RieboNav 配合使用

修改完成后，运行 RieboNav 时应在使用的配置中关闭 NavMesh 重新烘焙：

```yaml
scene:
  bake_navmesh: false
```

这样程序会复用编辑器刚刚保存的 `.navmesh`。如果设置为 `true`，运行流程可能会从碰撞 Mesh 重新烘焙并覆盖编辑器的结果。

## 常见误解

- `Hide navmesh` 只是隐藏绿色显示，不会进入 NavMesh 编辑模式。
- `Hide drawn area` 只是隐藏蓝色编辑轮廓。
- `drawn area` 不是无关的辅助图层，而是重新生成 NavMesh 时使用的输入区域。
- 工具保存的是重新烘焙后的正式 `.navmesh`，不会额外保存一个可恢复的编辑工程文件。
- 如果需要逐三角形精细调整，当前工具不支持，需要修改输入几何、绘制区域或另行使用支持 NavMesh 多边形编辑的工具。

