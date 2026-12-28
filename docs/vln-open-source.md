# 中文路线跟随数据的开源方案调研

调研日期为 2026 年 12 月 26 日。[执行计划](vln-data-plan.md)给出本项目的接口、先后顺序和验收方式。本页把能在公开仓库找到的生成器、训练加载器、数据集和评测器分开。已核对下方 15 个仓库的目录和 39 个入口文件，包含许可证文件。核对方式为查看文档、阅读关键源码、比对固定版本的文件内容，未在本地运行第三方训练或生成模型。

**建议把 NavComposer 的分工、UrbanNav 的室外地标证据、RxR 与 FGR2R 的时序对齐结合起来。** 本项目自己生成轨迹和第一视角，已经知道每次转弯的方向与时间。让几何确定运动事实，让视觉识别可用地标，用受约束的中文改写把两者连起来。VTInstructor 适合做自动生成对照组。首版下游预测带停止信号的短时连续轨迹。

## 1. 哪些项目能生成指令

| 方案和核对版本 | 公开入口与方法 | 在 RieboNav 中的取舍 |
| --- | --- | --- |
| [NavComposer](https://github.com/RavenKiller/NavComposer) · `9faffb715a` | [生成器](https://github.com/RavenKiller/NavComposer/blob/9faffb715a43c10b439ed2ea4d0a9025d55684b9/speaker/navcomposer.py)可由有序图像和动作提取场景、物体、压缩后的动作，再组织语言。源码有读取已有动作的分支。[评估脚本](https://github.com/RavenKiller/NavComposer/blob/9faffb715a43c10b439ed2ea4d0a9025d55684b9/evaluation.sh)包含匹配、一致性和多样性检查。 | **主方案的组织方式。** 本地已知精确位姿，省掉视觉里程计。把压缩动作换成带时段和方向的路线步骤。匹配评估增加同起点岔路对照。原始语言提示和动作类别需要适配中文与连续转弯。 |
| [VTInstructor](https://github.com/TidalHarley/VTInstructor) · `4980c75dca` | 提供[轨迹提示绘制](https://github.com/TidalHarley/VTInstructor/blob/4980c75dcade624a460fff95db204d6794911558/visual_prompt/render_masks.py)、[批量生成入口](https://github.com/TidalHarley/VTInstructor/blob/4980c75dcade624a460fff95db204d6794911558/generate/generate_instructions.py)和[模型卡](https://huggingface.co/TidalYang/VTInstructor-8b)。支持动作与画面配对，推理可选轨迹提示，README 说明 EDTC 的 DPC 尚未提供。 | **自动生成对照。** 只给离线标注端使用方向箭头、路线带或终点提示，训练时只读原图。仓库的全景采集和英文模型不能直接证明对 69° 前视中文的效果，先做小样本比较。 |
| [SAGE-3D 官方管线](https://github.com/Galery23/SAGE-3D_Official) · `69e60c2123` | [轨迹与指令生成](https://github.com/Galery23/SAGE-3D_Official/blob/69e60c2123aca55ff2ad96d66a80a9bac5a7912d/Code/data_pipeline/trajectory_generation/vln_trajectory_generator.py)、[动作构造](https://github.com/Galery23/SAGE-3D_Official/blob/69e60c2123aca55ff2ad96d66a80a9bac5a7912d/Code/data_pipeline/training_data_construction/generate_actions.py)和[分组划分](https://github.com/Galery23/SAGE-3D_Official/blob/69e60c2123aca55ff2ad96d66a80a9bac5a7912d/Code/data_pipeline/data_split/trajectory_split_domain_aware.py)均有代码。文档以室内语义图、Isaac Sim 和模型服务为基础。 | 借鉴语义地图与物理可达性的交叉校验、划分方法。智寓没有可直接使用的对象语义图，先建稀疏地标表并用 NavMesh 验证，不迁移到 Isaac Sim。 |
| [C-Instructor](https://github.com/refkxh/C-Instructor) · `55756e5fb3` | 有地标抽取、[R2R 推理示例](https://github.com/refkxh/C-Instructor/blob/55756e5fb3771f8dbbac0f63f075142a41906e74/demo_r2r.py)和评估代码，支持控制指令描述。准备依赖 Matterport3D 的数据与模拟器体系。 | 借鉴显式给定地标和控制叙述细节。只在通过事实检查的地标中选择，口语改写不新增物体。 |
| [Speaker–Follower](https://github.com/ronghanghu/speaker_follower) · `e4dcdf923e` | [讲解模型训练](https://github.com/ronghanghu/speaker_follower/blob/e4dcdf923ecacf7893397bd9821377e71e32a75a/tasks/R2R/train_speaker.py)和路线跟随模型分工，支持用合成指令扩充 R2R。 | 复用双向检验思路。生成者看完整轨迹，另一人或独立跟随器只看指令和迄今可见画面。早期不训练新的讲解模型。 |

## 2. 哪些材料能解决地标、中文和时间对齐

| 资料 | 可核实的内容 | 本项目处理 |
| --- | --- | --- |
| [UrbanNav 论文](https://arxiv.org/html/2512.09607v1)与[代码](https://github.com/CASIA-IVA-Lab/UrbanNav) · `4ec7e3bccc` | 户外步行视频经视角和运动筛选，检测沿途地标并生成指令。[数据加载器](https://github.com/CASIA-IVA-Lab/UrbanNav/blob/4ec7e3bccc5b70d168b97d337fe9f2306d29c460/utils/urbannav_dataset.py)含历史观测和相对路径处理。公开步骤中[合并已有标注](https://github.com/CASIA-IVA-Lab/UrbanNav/blob/4ec7e3bccc5b70d168b97d337fe9f2306d29c460/scripts/merge_annotations.py)与论文中的自动标注是两件事。 | 采用可见、邻近、能区分的静态地标。直接用相机和本体真值，保留米制单位。把倒车、主动俯视与普通行走分层。 |
| [RxR](https://github.com/google-research-datasets/RxR) 与 [Marky-mT5](https://github.com/google-research-datasets/RxR/tree/d22df5940a0486a42b703cd445937210ce21e9f5/marky-mT5) · `d22df5940a` | RxR 有讲解者、跟随者、带时间的词和姿态轨迹。Marky-mT5 目录提供地标描述、合成指令数据和[地标渲染工具](https://github.com/google-research-datasets/RxR/blob/d22df5940a0486a42b703cd445937210ce21e9f5/marky-mT5/render_landmarks.py)。语言包括英语、印地语和泰卢固语。 | 保留“何时看得见、何时执行、何时完成”三种信息。文本路线没有录音，不能虚构词时间。该目录不提供可直接用于本项目的中文训练全流程。 |
| [FGR2R](https://github.com/YicongHong/Fine-Grained-R2R) · `305ed4cd21` | [分句脚本](https://github.com/YicongHong/Fine-Grained-R2R/blob/305ed4cd219d79306bc38650899edc14cfdcfb69/source/make_subinstr.py)使用英语分析工具，子路径对应关系经过人工标注。`chunk_view` 使用从 1 开始的视点序号。 | 先确定子路径再写中文，存从 0 开始的帧号。一句话可以覆盖多个动作，一个动作也可有提前出现的地标证据。 |
| [XL-R2R](https://github.com/zzxslp/XL-VLN) · `c283ff0d03` | 基于 R2R 的双语指令数据。仓库说明训练和两个验证集含中文，测试集仅英文。 | 可供中文表述和歧义审阅参考。首批直接按本地步行街场景写中文，保留“贴着右侧花坛”“从两个树池中间穿过”等真实描述，不默认引入外部数据。 |
| [ScaleVLN 论文](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_Scaling_Data_Generation_in_Vision-and-Language_Navigation_ICCV_2023_paper.pdf)与[仓库](https://github.com/wz0919/ScaleVLN) · `3bdff0da22` | 研究了多场景大规模合成数据。所核对仓库有 DUET 等训练和数据说明，图构建及讲解模型训练列在待办中。 | 扩容时优先增加不同岔路、场景和路线族。先测人审通过率再计算可用规模，不把换帧率或同义改写算成新路线。 |

## 3. 怎样输出成可训练的数据

| 方案和核对版本 | 具体可借鉴点 | 兼容性与边界 |
| --- | --- | --- |
| [InternNav](https://github.com/Sage-PhysicalAI/InternNav) · `7a5c62400a` | [NavDP 加载器](https://github.com/Sage-PhysicalAI/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/internnav/dataset/navdp_lerobot_dataset.py)涉及相对位姿和未来轨迹采样。[InternVLA-N1 加载器](https://github.com/Sage-PhysicalAI/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/internnav/dataset/internvla_n1_lerobot_dataset.py)与[转换工具](https://github.com/Sage-PhysicalAI/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/scripts/dataset_converters/vlnce2lerobot.py)展示了 LeRobot 组织和动作变换。 | **连续标签的参考。** 保留米、弧度、实际秒数和真实车头角。按下游需要再转坐标、增量或归一化。尤其不能从两点连线推断原地转向或倒车时的朝向。 |
| [StreamVLN](https://github.com/Sage-PhysicalAI/StreamVLN) · `e48f6ff7e9` | [采集代码](https://github.com/Sage-PhysicalAI/StreamVLN/blob/e48f6ff7e9201d93aae003e8f64b04c00cec13bc/streamvln/streamvln_trajectory_generation.py)先用占位符初始化动作列表，执行动作后加入观测和动作。 | 借鉴历史观测与动作的顺序检查。导入外部格式要说明每个动作属于“到达该帧”还是“从该帧出发”，不能仅靠数组等长判断。 |
| [SimpleVLN](https://github.com/simplevln/SimpleVLN/tree/0216a1aa2d78e5f093595265d28bd90b29e0c87e/DataProcess) · `0216a1aa2d` | [转换工具](https://github.com/simplevln/SimpleVLN/blob/0216a1aa2d78e5f093595265d28bd90b29e0c87e/DataProcess/tool/convert_vln.py)和说明提供历史图像、动作与终止校验。约定前进 25 cm、转向 15°，终止动作可复用末帧。 | 参考它的完整性检查。只有未来需要接入四动作基准时才额外重放离散专家，不能把平滑弯道直接取整再配原视频。 |
| [VLN-CE](https://github.com/jacobkrantz/VLN-CE) · `729d141b2e` | [专家数据采集](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/vlnce_baselines/common/recollection_dataset.py)区分先前动作和目标动作。[评测实现](https://github.com/jacobkrantz/VLN-CE/blob/729d141b2ee10628061ada74dd3a5b9f70faeba5/habitat_extensions/measures.py)包含 nDTW、sDTW。 | 使用路径跟随指标思想，另记决策点顺序和是否真正停住。官方基线使用 Habitat-Sim/Lab 0.1.7，不覆盖本项目 Habitat-GS 环境。 |
| [LAW-VLNCE](https://github.com/3dlg-hcvc/LAW-VLNCE) · `020fa33a31` | 按指令对应的中间点引导偏航恢复，并衡量子指令完成程度。可查[训练代码](https://github.com/3dlg-hcvc/LAW-VLNCE/blob/020fa33a313beaf91f73add0cd62089fe768c8cf/vlnce_baselines/daggerlaw_trainer.py)。 | 先验证下一处未完成的岔路或必经点。直接导航到终点可能跳过用户指定的路。楼梯往返必须验证顶部掉头。 |

另参考[路径匹配指标原论文](https://arxiv.org/abs/1907.05446)和[长路线跟随研究](https://arxiv.org/abs/1905.12255)。本项目有往返、掉头、经过某处再停车等任务，终点距离、路径相似度和事件完成顺序需要分别报告。

## 4. 首轮如何选择生成器

对同一批 30 条路线各做三种版本。固定相同的观测、候选路线和人审规则，记录模型版本、输入帧数、耗时、峰值显存与失败原因。所有方案每条路线保留第一次输出用于比较，纠错次数和人审时间另外统计。

| 对照 | 输入 | 用来回答的问题 |
| --- | --- | --- |
| A，确定性中文模板 | 几何动作、人工确认的地标与停点 | 事实是否足够明确，中文的最低可用质量如何 |
| B，图像顺序描述 | 同一批 RGB 关键帧和中文任务说明 | 只看画面会漏掉哪些路口、左右和停点 |
| C，推荐方案 | B 的画面加带编号的动作、地标证据、可选路径示意 | 约束事实后能否提高盲走成功率、减少修改时间 |

B 和 C 优先使用同一个本地视觉语言模型，先试 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)。第一轮 C 只加结构化信息，再在失败例上单独检验轨迹提示，避免多个变量一起变。若能适配 VTInstructor 的相机和提示格式，可作为独立第四组，单列跨模型成本，不能据此归因于箭头本身。评审随机化顺序，同一人避免先后看到同一路线不同组的答案。优先比较严重错误、盲走完成情况、人审分钟数，再看语言自然度和多样性。若 C 未超过模板，保留人工与模板流程，按错误类型改进视觉证据或路口判定。

## 5. 依赖和使用范围

- 现有 [运行环境](../requirements-runtime.lock.txt)含 NumPy、SciPy、Pillow、MCAP，足以做几何、时间和产物核验。优先用现有可见性投影和人工选框确定首批地标。若跨帧定位成为瓶颈，可独立比较 [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) 的文本框选与 [SAM 2](https://github.com/facebookresearch/sam2) 的视频跟踪。跟踪结果需要经过遮挡、跨帧一致性和人工复核。
- 视觉语言模型、检测器、训练库使用单独环境，输入为本地相对路径和白名单字段。机器为单张 24 GiB RTX 3090，建议先结束渲染进程再跑标注。模型能否满足显存、中文正确率、延迟目标需实测。未向外部模型发送场景。
- 已查看 [NavComposer](https://github.com/RavenKiller/NavComposer/blob/9faffb715a43c10b439ed2ea4d0a9025d55684b9/LICENSE)、[UrbanNav](https://github.com/CASIA-IVA-Lab/UrbanNav/blob/4ec7e3bccc5b70d168b97d337fe9f2306d29c460/LICENSE)、[InternNav](https://github.com/Sage-PhysicalAI/InternNav/blob/7a5c62400ac45b313d9b709c740b64191556a242/LICENSE) 的 MIT 许可文件和 [VTInstructor](https://github.com/TidalHarley/VTInstructor/blob/4980c75dcade624a460fff95db204d6794911558/LICENSE) 的 Apache-2.0 许可文件。[SimpleVLN 数据处理部分](https://github.com/simplevln/SimpleVLN/blob/0216a1aa2d78e5f093595265d28bd90b29e0c87e/DataProcess/LICENSE)另列了有非商业限制的来源组件。代码、数据、权重、场景与商用范围分别核对，公开仓库只作选型参考。本计划不合并第三方代码、训练集或模型权重。
