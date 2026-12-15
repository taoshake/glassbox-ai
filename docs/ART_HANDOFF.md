# GlassBox AI · 美术与二次开发交接

先打开完整包中的 `GlassBoxAI/GlassBoxAI.exe`，从「推理过程」点开第 1 层，再到「训练过程」运行一次副本训练。把三维部件、它连接的模块和点开后读到的真实值串起来，是这款应用的核心体验。

当前版本的[交互路径、实拍和三维公式](acceptance/spatial-math/README.md)涵盖观察者平移、从部件进入演算、坐标选择与运动控制。[美术方案和素材提示词](acceptance/spatial-math/design.md)说明各张图的来源、界面分工及继续修改时的检查方法。

## 三条最短的工作路径

| 要做的事 | 从哪里开始 |
| --- | --- |
| 看成品、给美术批注 | 完整解压 Windows 交接包，双击 EXE。系统条件、移动和退出方法见同目录的《使用说明》。 |
| 调整页面、材质、模型形状或插画 | 编辑 `Source/frontend/src`，使用下方的界面刷新命令。一次前端更新复用随包的后端与约 4.7 GB 的计算运行时。 |
| 扩展数据或重做发行版 | 在 `Source` 读 `AGENTS.md` 和最近两三条 `CHANGELOG.md`，对照 API 契约修改前后端，从新的输出目录构建。 |

### 只改美术，更新已解压的桌面版

在完整包中，`Source` 和 `GlassBoxAI` 是同级目录。安装 Node 24 和 npm 后，在 **Source 目录**打开 PowerShell。首次运行这一条以恢复版本锁定的前端依赖：

```powershell
npm.cmd --prefix frontend ci
```

例如，编辑 `frontend/src/components/macro/StructureParts.tsx` 中的材质，再关闭桌面窗口并执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\desktop\build.ps1 -RefreshFrontend -OutputDirectory ..\GlassBoxAI
```

重新双击同一个 EXE，即可看到更新。这个流程直接使用应用私有解释器。Windows 图标和原生启动页属于桌面壳；修改它们时使用完整构建。

### 前后端联调与重新出包

在可编辑源码根目录使用 Windows x64 Python 3.12 和 Node 24。随包的 `tools/requirements-win-dev.txt` 记录本次开发环境的具体版本，含 PyTorch CUDA 12.8 构建和测试依赖。首次安装工具和依赖时需要访问相应软件源。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r tools/requirements-win-dev.txt
npm.cmd --prefix frontend ci
.\start.bat
```

开发预览使用 `:5173` 和 `:8000`。桌面应用使用独立的本机临时端口。构建新版本时，从源码根目录指定一个新的应用输出目录：

```powershell
powershell -ExecutionPolicy Bypass -File .\desktop\build.ps1 -OutputDirectory .\release\GlassBoxAI-Handoff\GlassBoxAI
.\.venv\Scripts\python.exe -X utf8 .\tools\package_handoff.py
```

`release/` 下会得到解压目录、完整 Windows ZIP、精简源码 ZIP 和归档 SHA-256。可用 `--output` 切换另一处发行根目录；其下应用仍放在 `GlassBoxAI-Handoff/GlassBoxAI`。接收方如需额外做归档完整性检查，可在打包命令后加 `--verify`。

## 教学设计与视觉取舍

1. **先找位置，再读数字。** 首屏给完整模型。打开一层时仍能看到相邻层，点击模块再读解释。词元位置在网络中用圆点表示，一点对应整个向量；矩阵高亮同一行，点击该行才展开浮点值，继续点输出分量才显示公式。
2. **三维几何承担结构信息。** 透明层盒表示 Transformer 层。查询、键、值并行进入注意力；多个查询头可以共享一组键和值。残差旁路直接汇入加号。稠密前馈使用门控支路，MoE 使用路由器、专家阵列和合并器。整机外观不按权重大小伸缩，读者可以在不同模型及训练阶段保持空间方向感。
3. **同一台模型演示四个训练动作。** 前向阶段看词元如何变成各位置的词表分数；损失阶段让分数和正确的下一词元汇入同一个节点；回传阶段沿模型逆向看梯度；更新阶段看裁剪后的梯度形成一阶、二阶动量，再结合旧权重得到新权重。可切换参数检查更新流向，嵌入与词表投影共享权重时会关联多个位置。
4. **区分配置、作用和证据。** 配置决定“模型中有这些部件”。前向记录决定“这句话实际调用了哪些专家”。训练记录保存模块级前向值、梯度与参数更新。选中训练剖面的某个头时，界面指出读数所属模块；只有记录确实提供的张量才显示数值。比较训练效果时使用同一位置和同一概率口径。
5. **按学习问题分层。** 日常入口是推理与训练。二维图适合读依赖、逐格回放适合问一个数如何计算。参数手术、谱分析、可解释性、模型与权重中心放在探索工具里。随机权重用可见状态解释，四季接龙实验给初学者一个有正确目标的对照。

## 美术修改地图

以下路径从 `Source/` 算起。

| 美术目标 | 文件 / 可编辑对象 |
| --- | --- |
| 全局颜色、字级、表格、导航和移动端间距 | `frontend/src/index.css` 的 `--ink`、`--muted`、`--accent`、`--panel`、`--line`；`App.tsx` 负责页面外壳 |
| 三幅课程插画与品牌标识 | `frontend/src/assets/illustrations/` 保存新旧插画。入门封面在 `components/intro/FirstLesson*`，推理与训练图在 `components/common/LessonHero*`。网页图标为 `frontend/public/glassbox.svg`，原生启动器保留 `desktop/GlassBoxAI.ico`。 |
| 观察者手势与公式动画 | `frontend/src/components/common/CameraGestures.tsx` 管理鼠标和触摸映射。`components/spatial/` 内的 `lessons.ts` 归组运算，`readLesson.ts` 读取实测值，`vectorScene.ts` 和 `flowScene.ts` 编排画面，`SpatialCanvas.tsx` 绘制，`SpatialLesson.tsx` 连接选择与播放。 |
| 整机与材质 | `frontend/src/components/macro/opticalForms.ts` 定义部件轮廓，`StructureParts.tsx` 设置材质及层内实例，`OpticalCassette.tsx` 制作卷边玻璃罩、舱座和铰链，`OpticalStudio.tsx` 布置反射、投影与底座 |
| 点选、镜头和标注 | 同目录的 `StructureCanvas.tsx` 编排场景和标签，`StructureCamera.tsx`、`structureSpace.ts` 管理取景。`focusPaths.ts` 与 `StructureWires.tsx` 处理流向、选中关系与减弱动态，`SceneLabels.tsx` 与 `labelPlacement.ts` 处理投影和避让 |
| 训练三维阶段、损失和优化器部件、侧栏布局 | `frontend/src/components/backprop/TrainingMachine.tsx`、`TrainingMachine.module.css`、`trainingStructure.ts`。与推理共用结构画布；读取模块/损失/更新详情分别见 `TrainingReadouts.tsx` 与 `AdamWInspector.tsx` |
| 层内词元网络、矩阵定位和数字抽屉 | `components/micro/InferenceLayerNetwork*`、`components/backprop/TrainingLayerNetwork*`、`components/common/VectorMatrixMap*`、`components/micro/OperationStage*`（均在 `frontend/src/` 下） |
| 二维流程图、逐格三维演示、精确热图 | `frontend/src/components/common/LessonGraph*`、`components/micro/replay/`、`components/webgl/` |
| 桌面外框、启动状态、图标与发行资源 | `desktop/GlassBoxAI.cs`、`GlassBoxAI.ico`、`make-icon.ps1`、`desktop/README.md`。仓库中可编辑的三维模型是 Three.js 程序化几何。 |

第十四阶段的页面以浅灰蓝和白色为底。结构上用钴蓝与铜色区分注意力和前馈分支，蓝紫色箭头区分流入与流出。数值视图的默认发散色带用橙色表示负值，蓝色表示正值，接近白色表示零。负无穷掩码、实测零值、未执行专家和未开始训练各有自己的形状、纹理或文字提示。相机取景、触摸拾取与 DOM 投影标签要一起调整，保证点到的图形仍通向相同部件。

调整首页布局时，可对照 1440 × 960 下的[旧版](acceptance/workbench-redesign/before.png)与[新版](acceptance/workbench-redesign/inference.png)，并在 1366 × 768 下确认播放条可见。近景要让所选头和查询、键、值三个输入同时入镜。[注意力头](acceptance/workbench-redesign/attention.png) · [暗色近景](acceptance/workbench-redesign/night.png) · [逐项贡献](acceptance/workbench-redesign/contributions.png) · [词元轨迹](acceptance/workbench-redesign/trajectory.png) · [训练损失](acceptance/workbench-redesign/training.png) · [张量热图](acceptance/workbench-redesign/heatmap.png) · [手机布局](acceptance/workbench-redesign/phone.png)

本轮的建模以新手在小屏上能否分辨部件为尺度。查询透镜、键的梳齿、值的棱镜和注意力头在轮廓上可区分；训练损失与 AdamW 仍在同一台模型里。浅色为默认，在画布工具栏可切到深色。两种光照环境与反射均在本地生成，源码和桌面发行版使用同一套几何。接手时可从[原作与设计取舍](acceptance/optical-structure/SOURCES.md)入手，对照同目录里的实拍调整模型。

## 数据与程序边界

- `backend/app/tracer/minimind_tracer.py` 和 `ops_catalog.py` 生成真实前向磁带及教学说明，`vault.py` 保存张量，`provenance.py` 拆解选中标量。前端通过 `src/api/client.ts` 读取二进制切片，通过 `src/components/macro/modelStructure.ts` 把真实模块组织成结构。
- `backend/app/tracer/backward_tracer.py` 在一次训练调用中记录前向值、损失、梯度和 AdamW 更新；对应前端请求在 `src/api/extended.ts`。副本实验默认关闭写回。连续训练的独立优化器与检查点在 `backend/app/training/`；它与一次训练的磁带各有自己的 ID。
- 读数使用记录的 `trace_id` 或 `backward_id`、槽位、`tensor_id` 与原始坐标。教学层号从 1 起，代码路径和张量索引从 0 起。前向记录引用自身保存的权重版本。装饰图案、窗口抽样、播放速度只影响显示。
- 桌面壳负责窗口、单实例和自己的服务生命周期。`desktop/server.py` 将打包前端与 API 挂在同一回环地址；后端继续从相对路径查找 `reference/minimind`。随包版本见应用中的 `runtime/runtime-manifest.json`，前端依赖与字体声明见 `THIRD_PARTY_FRONTEND.txt`，桌面 SDK 声明见 `webview2/`。

## 下一位接手时可以照着走

- 从零打开应用，找到第一层中的注意力和残差连接，再定位「爱」的整行；仅点开需要的数值。
- 在模型副本上运行一步训练，对照正确词元、逆向梯度和参数更新，切换稠密 / MoE 与桌面 / 窄屏，观察标签、命中和手势。
- 改动接口查 [API 契约](API_CONTRACT.md)。功能演进与小步验收分别见 [架构](ARCHITECTURE.md)、[逐运算 3D](PHASE_09_SPEC.md)、[整机剖面](PHASE_10_SPEC.md)、[训练与桌面发行](PHASE_11_SPEC.md) 和 [协作日志](../CHANGELOG.md)。
- 交接时可直接对照实拍：[整机与开层](acceptance/model-structure/REPORT.md)、[逐格回放](acceptance/step-replay/REPORT.md)、[训练三维及较早桌面副本记录](acceptance/training-app/REPORT.md)。最终压缩包的验收由接收方安排。
