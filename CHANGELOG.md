# GlassBox AI — 多 AI 协同变更记录 (CHANGELOG)

> **多 AI 协作约定（必读）**
> 本项目由多个 AI 助手（Antigravity、Codex、GPT、Claude 等）交替协作开发。为避免互相覆盖、契约失步或误判旧服务状态：
> 1. **动手前**：先阅读本文件最新 2–3 条记录，了解近期前后端字段变更、UI 设计方向及本地服务状态。
> 2. **改完后（强制）**：每次完成一轮代码修改后，必须在下方 **「变更历史」最顶部** 按统一模板倒序追加一条新记录；若改动了后端接口或字段，需同步更新 [docs/API_CONTRACT.md](docs/API_CONTRACT.md)。
> 3. **运行提示**：前端 Vite (`:5173`) 会自动热更新；**后端 Uvicorn (`:8000`) 未开 `--reload`，只要修改了 `backend/` 下的 Python 代码，必须在记录中写明“已重启后端”或“需要重启后端”**。

### 记录模板（复制使用）

```markdown
## [YYYY-MM-DD HH:MM] <一句话标题>
- **执行 AI**：<AI 名称 / 模型，例如 Antigravity / Codex / GPT>
- **Git Commit**：`<commit hash 或 uncommitted>`
- **改动目的**：<本次要解决的核心问题>
- **核心变更**：
  - **后端**：<如有，注明新增/修改接口或字段；无则写“无”>
  - **前端**：<如有，注明涉及页面/组件与交互变化；无则写“无”>
  - **文档/测试**：<新增或更新的测试与文档>
- **关键文件**：<按模块列出主要修改文件>
- **验证结果**：<pytest / typecheck / vitest / vite build / 浏览器实测结果>
- **交接与运行注意**：<后端是否已重启、已知遗留项、下一位 AI 需注意事项>
```

---

## 变更历史（最新在最前）

## [2026-12-04 16:32] 开放 GlassBox AI 源码，补齐许可与首次运行说明
- **执行 AI**：Codex
- **Git Commit**：见本条变更所在提交。
- **改动目的**：让公众从 GitHub 克隆项目后，可以在自己的电脑上使用、学习和二次开发。
- **核心变更**：原创部分采用 Apache-2.0。随库保留 MiniMind 授权及归属、Microsoft WebView2 SDK 声明。README 提供 Windows CPU 安装步骤和首个注意力实验。新构建的桌面应用及源码交接包收集项目许可证与声明。
- **关键文件**：`LICENSE`、`NOTICE`、`reference/minimind/LICENSE`、`README.md`、`backend/app/models/minimind_ref.py`（镜像来源说明）、`desktop/stage_app.py`、`tools/package_handoff.py` 及 [阶段任务书](docs/PHASE_13_SPEC.md)。
- **验证结果**：MiniMind 三个参考文件与上游固定版本逐字节一致。已验证 README 的本地链接、源码打包清单及桌面暂存目录的声明文件。CPU 离线示例得到 3 个词元、87 步。后端 82 项和前端 169 项测试通过，前端类型检查及生产构建通过。
- **交接与运行注意**：开源仓库为 `taoshake/glassbox-ai`，主分支为 `master`。本次后端修改仅涉及文档字符串，API 和计算行为保持一致，本地 `:8000` 服务无需重启。

## [2026-12-04 16:12] 整机与训练层的光学部件重绘、方向聚焦和手机标注
- **执行 AI**：Codex
- **Git Commit**：`uncommitted`
- **改动目的**：延续 Antigravity 的玻璃插画方向，使新手能从整机轮廓辨出各层，打开后看清所选部件从哪里接收输入、往哪里送出结果。
- **核心变更**：
  - **前端**：推理和训练共用 28 种程序化造型变体。卷边透明层罩中可见头部镜群和门控或专家舱。新增本地反射、局部阴影、亮暗画布和可中断的相机过渡。点选部件时按已有接线突出上下游，减少动态时使用静态箭头。MoE 未调用专家保持静止，训练梯度和参数回写按其各自的方向接线。
  - **后端**：无变更。沿用当前记录与 API 契约。
  - **文档/测试**：阶段十二任务书、美术接手地图、教学参考来源及同视角实拍。增加六项接线测试和两项近景/小屏标注测试。
- **关键文件**：`StructureCanvas.tsx`、`StructureCamera.tsx`、`OpticalStudio.tsx`、`OpticalCassette.tsx`、`opticalForms.ts`、`StructureParts.tsx`、`focusPaths.ts`、`StructureWires.tsx`；相关文档见 [PHASE_12_SPEC](docs/PHASE_12_SPEC.md)、[设计参考和实拍](docs/acceptance/optical-structure/) 与 [ART_HANDOFF](docs/ART_HANDOFF.md)。
- **验证结果**：前端 typecheck、Vitest 19 个文件共 169 个用例、生产构建全部通过。Vite 保留大型共享分块的体积提示。浏览器实测稠密与 MoE、反向传播、网格拾取与按原坐标下钻，复核 390 像素窄屏、系统减少动态和 WebGL 降级。
- **交接与运行注意**：实测前启动原先空闲的 `:5173` 与 `:8000`。已将同一前端生产构建刷新到 `release/GlassBoxAI-Handoff/GlassBoxAI`。模型部件在 Three.js 本机生成，形态与材质可在源码中直接编辑。后端无需重启。

## [2026-12-02 20:26] 全站光学玻璃插画、分模块原理解读体系、3D 质感与界面精修（并同步刷新桌面版）
- **执行 AI**：Antigravity（全程独立完成，未调用 Codex）
- **Git Commit**：见本条提交记录（同步归档前序未提交的 Codex 阶段 9–11 源码与本轮美术/文案/界面升级）
- **改动目的**：按用户要求在 Codex 完成 3D 剖面整机与桌面应用的基础上，补齐拆分到每个部分的通俗原理解读文案与成套光学玻璃美术素材，优化全站及 3D 观感，并遵循 [docs/ART_HANDOFF.md](docs/ART_HANDOFF.md) 指令同步刷新桌面应用前端。
- **核心变更**：
  - **后端**：无变更（完全沿用既有 REST/Binary/WS 契约与计算逻辑）。
  - **美术素材**：
    - 新生成 6 幅与原封面完全同源的微距光学玻璃编辑插画（象牙白无接缝浅底 + `mix-blend-mode: multiply` 柔和羽化融合，零文字/无边框）：`structure-cutaway.jpg`、`tensor-microscope.jpg`、`weight-surgery.jpg`、`interp-prism.jpg`、`model-gallery.jpg`、`training-flow.jpg`，并完整登记在 [frontend/src/assets/illustrations/ARTWORK.md](frontend/src/assets/illustrations/ARTWORK.md)。
  - **原理教学文案与组件**：
    - 新建模块化中文原理库 [frontend/src/content/principleGuides.ts](frontend/src/content/principleGuides.ts)，为**推理整机与全部 22 类层内部件**（词嵌入、层结构、RMSNorm、Q/K/V、RoPE、多头注意力与 GQA、输出投影、两处残差旁路、SwiGLU 门控/上投影/逐项门控/下投影、MoE 路由/专家/合并、最终归一化、词表投影、采样）、**训练 4 阶段与损失/AdamW 优化器全套部件**（预测分数、目标词元、NLL、MoE 辅助损失、反向起点、`p−y` 梯度、梯度裁剪、一阶/二阶动量、旧/新权重）、**推理/训练子视图**以及**全部 5 大探索工具与 4 项可解释性实验**分别编写「一句话直觉 + 生活类比 + 为何需要 + 看图重点 + 公式直觉」。
    - 新建 [frontend/src/components/common/PrincipleCard.tsx](frontend/src/components/common/PrincipleCard.tsx)（含 3D 侧栏紧凑解读卡 `PrincipleCard` 与页面横幅导读条 `SectionPrincipleStrip`），分别接入 `StructureExplorer`、`TrainingMachine`、`StepperWorkbench`、`LiveTrainingPanel` 及全部 5 个探索工具工作台。
  - **界面与 3D 观感优化**：
    - 升级 `AdvancedHeading` 支持右侧光学插画与副标题展示，替换原有简易占位方块；同步更新 `LessonHero` 导语以贴合三维剖面整机。
    - 优化 `index.css`（毛玻璃吸顶顶栏、柔和径向浅底光晕、按钮渐变与过渡质感、卡片轻层次阴影）。
    - 按 `docs/ART_HANDOFF.md` 地图精修 `StructureCanvas`、`StructureParts` 与 `StructureCanvas.module.css`（增强透明玻璃顶盖 clearcoat 折射与高光层次、陶瓷质感底座与金属导轨、磨砂半透明 3D 投影标签、3D 视口与右侧解读栏等高内部滚动避免留白及规避 R3F `ResizeObserver` 高度反馈循环）。
  - **测试与桌面刷新**：
    - 新增 [frontend/src/__tests__/principleGuides.test.ts](frontend/src/__tests__/principleGuides.test.ts) 覆盖稠密/MoE 全部结构部件、训练四阶段及全部页面导读条。
    - 按 `docs/ART_HANDOFF.md` 执行 `powershell -ExecutionPolicy Bypass -File .\desktop\build.ps1 -RefreshFrontend -OutputDirectory .\release\GlassBoxAI-Handoff\GlassBoxAI` 刷新桌面应用界面。
- **关键文件**：
  - 文案与组件：`frontend/src/content/principleGuides.ts`、`frontend/src/components/common/{PrincipleCard.tsx,PrincipleCard.module.css,AdvancedHeading.tsx,AdvancedHeading.module.css,LessonHero.tsx}`
  - 插画素材：`frontend/src/assets/illustrations/{ARTWORK.md,structure-cutaway.jpg,tensor-microscope.jpg,weight-surgery.jpg,interp-prism.jpg,model-gallery.jpg,training-flow.jpg}`
  - 界面与 3D 接入：`frontend/src/index.css`、`frontend/src/components/macro/{StructureExplorer.tsx,StructureExplorer.module.css,StructureCanvas.tsx,StructureCanvas.module.css,StructureParts.tsx}`、`frontend/src/components/backprop/{TrainingMachine.tsx,TrainingMachine.module.css,LiveTrainingPanel.tsx}`、`frontend/src/workbenches/{Stepper,Macro3D,Tensor,Params,Interp,ModelHub}Workbench.tsx`
  - 新增测试：`frontend/src/__tests__/principleGuides.test.ts`
- **验证结果**：
  - `npm --prefix frontend run typecheck`：0 错误。
  - `npm --prefix frontend run test`：**18 个测试文件 / 161 项测试全部通过**。
  - `desktop/build.ps1 -RefreshFrontend`：Vite 生产构建成功（17.30s），桌面应用 `release/GlassBoxAI-Handoff/GlassBoxAI` 界面已刷新。
  - 浏览器实机验收（`http://127.0.0.1:5173/`，1280px）：推理 3D 剖面 + 展开原理卡、训练 3D AdamW 剖面 + 展开原理卡、连续训练导读条、5 大探索工具封面与原理卡全部实拍确认，3D 画布高度锁定 404.80px 无抖动、公式排版清晰、**0 控制台错误、0 HTTP 4xx/5xx 请求**。
- **交接与运行注意**：
  - 本轮仅修改前端与文档，未改动后端 Python 代码，本地 `:8000` 后端无需重启。
  - 已更新解压后的桌面应用 `release/GlassBoxAI-Handoff/GlassBoxAI/GlassBoxAI.exe`；若需重新分发最新压缩包（`Windows-x64.zip` / `Source.zip`），可再执行 `.venv\Scripts\python.exe -X utf8 .\tools\package_handoff.py`。

---

## [2026-12-02 19:26] 训练整机三维、Windows 桌面应用与美术交接包
- **执行 AI**：Codex
- **Git Commit**：`uncommitted`（交付使用当前工作树，包含之前尚未提交的阶段九、十源码）
- **改动目的**：让学习者沿同一台模型观察一次训练，让美术团队能双击演示并从可编辑源文件继续工作。
- **核心变更**：
  - **后端**：既有 REST/WS 契约与计算逻辑沿用。桌面启动入口以专用本地端口同时提供 FastAPI 与前端生产资源。
  - **前端**：训练页增加可剖开的三维整机，按前向预测、损失、梯度回传、AdamW 更新切换路径。模块级读数和参数明细绑定同一训练记录；二维与连续训练仍可访问。
  - **桌面与交付**：WinForms/WebView2 桌面壳、独立的 CPython/PyTorch 运行时、相对资源路径、中文启动说明与可复现构建。打包工具收集工作树源文件、依赖清单、阶段方案、素材及交接资料，提供完整包和源码包。
  - **文档/测试**：[阶段任务书](docs/PHASE_11_SPEC.md)、[美术接手指南](docs/ART_HANDOFF.md)、[开发过程实测记录](docs/acceptance/training-app/REPORT.md)及训练结构回归测试。
- **关键文件**：`frontend/src/components/backprop/{TrainingMachine.tsx,TrainingMachine.module.css,trainingStructure.ts}`、共享的 `components/macro/Structure*`、`desktop/`、`tools/package_handoff.py`、`tools/requirements-win-dev.txt`。
- **验证结果**：打包前的开发检查中 typecheck、17 个文件共 158 项前端测试及生产构建完成；较早的移动副本测试与开发版训练数值记录详见报告。依用户最终要求，本轮止于打包，最终 ZIP 的运行及解压验收留给接收方。
- **交接与运行注意**：运行 `release/GlassBoxAI-Handoff/GlassBoxAI/GlassBoxAI.exe`；编辑 `Source/` 后可用 `desktop/build.ps1 -RefreshFrontend` 更新应用界面。桌面后端随窗口管理，未因本轮修改重启原开发服务 `:8000`。

---

## [2026-12-02 18:53] 三维主视图改为可逐层剖开的模型结构
- **执行 AI**：Codex
- **Git Commit**：`uncommitted`
- **改动目的**：先学习整台模型由哪些模块组成，再拆开一层观察信息流，最后按需核对本次计算。
- **核心变更**：
  - **后端**：无接口或计算逻辑变动。
  - **前端**：「推理过程」和「探索工具 → 模型结构与计算图」默认进入同一台 R3F 模型。闭合时显示实际的层、头和前馈/专家阵列，开层后可点选内部模块、沿连接前后浏览，或跟随真实运算播放。已加载但尚未推理时依据配置展示结构；运行后绑定真实算子、张量、头坐标及专家执行情况。逐格数值回放与矩阵乘法扫掠提供独立的进阶入口。
  - **文档/测试**：新增[阶段任务书](docs/PHASE_10_SPEC.md)、[验收报告与两张实拍](docs/acceptance/model-structure/REPORT.md)、配置/实测拓扑及空间布局回归测试。
- **关键文件**：`frontend/src/components/macro/{modelStructure,structureTypes,structureSpace}.ts`、`StructureExplorer.tsx`、`StructureCanvas.tsx`、`StructureParts.tsx`、`StructureWires.tsx` 及样式；`frontend/src/workbenches/{StepperWorkbench,Macro3DWorkbench}.tsx`、`registry.ts`；`frontend/src/__tests__/{structureSpace,structureTopology}.test.ts`。
- **验证结果**：前端类型检查、16 个文件共 155 项测试、生产构建通过。真实浏览器验收稠密、MoE 和 8 层模型，含剖视实物拾取、头 3 准确下钻、配置模式、分屏联动、390px 手机及无 WebGL 导航。构建保留现有三维/布局依赖的大代码块提示。
- **交接与运行注意**：本轮验收中观察到原 `:8000` 已无监听，确认空闲后已启动项目当前后端并验证 health=ok。该进程为新的内存运行时；`:5173` Vite 和独立 `:5174` 预览服务未被替换。

---

## [2026-12-02 17:43] 逐运算单步执行机增加真实前向 3D 回放
- **执行 AI**：Codex
- **Git Commit**：`uncommitted`
- **改动目的**：在同一条前向记录中观察当前算子的输入、操作、输出及单格来源，连续核对注意力七步。
- **核心变更**：
  - **后端**：无。复用现有二进制切片、单值、标量溯源与追踪权重引用。
  - **前端**：步骤详情增加二维/3D 切换，顶层新增完整回放和注意力七步入口。按原始坐标实例化绘制正负柱、掩码、路由及采样数据；跨步保留视角，完整行与点积按真实记录核对。
  - **文档/测试**：新增阶段九任务书、逐项算子覆盖表、三张实拍、HTTP 复核脚本与三组回放回归测试。
- **关键文件**：`StepperWorkbench.tsx`、`OperationStage.tsx`、`frontend/src/components/micro/replay/`、[阶段任务书](docs/PHASE_09_SPEC.md)、[完整文件清单与验收数据](docs/acceptance/step-replay/REPORT.md)。
- **验证结果**：typecheck、148/148 个前端测试、生产构建通过。8 词元稠密 87 步/89 槽、MoE 131 步/135 槽均实测双向遍历。七步相机保持、真实射线拾取、完整概率行与 QK/PV 贡献、长窗口、手机触摸、网络失败重试与 WebGL 降级通过。
- **交接与运行注意**：基于包含 Antigravity 协作协议及接口同步的 `f259be8` 实现。`:8000` 后端沿用既有进程，无需重启，`:5173` 提供 Vite 预览。`start.bat` 实测发生在这两个端口已有服务的环境。当前前向目录 50 种类型均有专用场景；未来未知类型和标为 `surgery_modified` 的改写步骤进入通用视图。

---

## [2026-12-02 16:58] 建立多 AI 协同变更日志机制并同步最新接口契约
- **执行 AI**：Antigravity
- **Git Commit**：见本条提交记录
- **改动目的**：应用户要求建立跨 AI 协作的强制改动说明记录机制，防止多 AI 并行或交替修改时信息断层。
- **核心变更**：
  - **后端**：无代码逻辑变更。
  - **前端**：无代码逻辑变更。
  - **文档/规范**：
    - 新增根目录 [CHANGELOG.md](CHANGELOG.md)，补全自项目初始化至今的全部里程碑历史，并定义统一的多 AI 交接模板。
    - 更新 [AGENTS.md](AGENTS.md)，将“改前读 `CHANGELOG.md`、改后必须顶部追加记录、改后端须标明是否重启 `:8000`”写入强制工程铁律。
    - 更新 [docs/API_CONTRACT.md](docs/API_CONTRACT.md)，补全上轮新增的 `trained_corpus`、`contrast_token`、模型实例重名自动编号及训练暂停/停止幂等约定。
- **关键文件**：
  - `CHANGELOG.md`（新增）
  - `AGENTS.md`
  - `docs/API_CONTRACT.md`
- **验证结果**：文档与契约核对一致（未改动运行代码）。
- **交接与运行注意**：当前 `:8000` 后端已运行最新 `ed7d061` 代码，无需重启；后续任何 AI 修改代码后请在本文顶部追加记录。

---

## [2026-12-02 16:54] 第二轮深度体验审查与 10 项易懂性/Bug 修复（含 GPT 两轮亮色教学重设计一并归档）
- **执行 AI**：Antigravity（协调 + 后端 P1 + 全量验证） + Codex（前端 P2 推理/训练、前端 P3 探索工具）+ GPT（前置两轮亮色编辑风与教学流程图重构）
- **Git Commit**：`ed7d061`
- **改动目的**：
  1. 归档 GPT 两轮亮色教学风格重构（暖白主题 `#f8f7f4` + 靛蓝 `#5043bd`、顶栏聚焦「推理过程 / 训练过程 / 探索工具」、可下钻教学流程图 `LessonGraph`、侧边标量显微镜抽屉、亮色 3D 张量城、新手 3 步导览、权重来源与训练步数记录）。
  2. 基于人类视角实机走查发现的 10 个清晰度与交互问题，完成前后端全套修复与验证。
- **核心变更**：
  - **后端**：
    - `WeightState`（模型列表与前向追踪摘要）新增 `trained_corpus: str | None`，`ModelRegistry.record_update()` 记录训练语料名称，消除训练后仍误显“训练历史未记录”的问题。
    - `ModelRegistry.load()` 对重名实例自动追加 `#2/#3` 后缀；`TrainingSession` 自动创建的模型命名为 `<preset> · 训练（<语料名>）`。
    - `TrainingSession.control()` 对已 `completed`/`stopped` 会话的 `pause`/`stop` 请求改为幂等返回 HTTP 200，消除 GPU 训练瞬时完成后点击暂停触发 HTTP 422 的竞态报错。
    - `activation_patching()` 响应新增 `contrast_token`（含解码文本与 ID），与 `target_token` 结构对齐。
  - **前端**：
    - 推理页 `ModelLearningNote` 为已训练模型显示绿色横幅 `已在本程序训练 N 步（<语料>）`；步骤目录统一 1-based `#1..#87` 并为 `Δ L2` 增加通俗提示；`LookupMicroscope` 的 `精确嵌入值` 单行展示不换行；`MatmulMicroscope` 统一使用 `维度` 标签；`inferenceGraph.ts` 补强中间节点白话说明。
    - 训练页 `VectorValues` 点击坐标后改为右侧浮层抽屉展示 AdamW 详单（带 `×` 与 `Esc` 关闭，不挤压左侧矩阵），明确标注词嵌入词元行号；`AdamWInspector` 增加第 1 步偏差校正后 `ΔW ≈ ±lr` 的直觉解释；`LessonGraph` 底部补足留白避免 `更新前权重` 节点被裁切；`LiveTrainingPanel` 整理控件对齐、禁用样式与快照层数范围提示。
    - 探索工具：`MatrixHeatmapGL` 使用简洁数字刻度并防边缘截断；`ParamsWorkbench` 底部固定悬浮 `选中的权重` 栏，修复 `[0, 0]` 零值权重加入手术清单的边界 Bug 并增加确认条，`SurgeryStudioPanel` 跳转按钮更名为 `在推理过程中打开手术结果 →`；`ModelHubWorkbench` 展示 `#1/#2` 序号与训练状态徽章；`ActivationPatchingPanel` 显示解码后的干扰词元文本；`TensorCity3D` 拉开模块标签高度防重叠，`Macro3DWorkbench` 为层/模块选中补齐关联权重。
  - **文档/测试**：
    - 后端更新 `test_backprop_training.py`、`test_interp.py`、`test_minimind_parity.py`。
    - 前端新增/更新 `stepper.test.ts`、`backprop.test.ts`、`params_surgery.test.ts`、`interp.test.ts`、`macro3d.test.ts`、`lessonLayout.test.ts`、`seasonExperiment.test.ts`、`vectorMatrixMap.test.tsx`。
- **关键文件**：
  - 后端：`backend/app/schemas/common.py`、`backend/app/models/registry.py`、`backend/app/training/session.py`、`backend/app/tracer/interp.py`、`backend/app/api/trace_api.py`、`backend/app/tracer/backward_tracer.py`
  - 前端：`frontend/src/types/api.ts`、`frontend/src/types/extended.ts`、`frontend/src/components/common/ModelLearningNote.tsx`、`frontend/src/components/common/LessonGraph.module.css`、`frontend/src/components/micro/{LookupMicroscope,MatmulMicroscope}.tsx`、`frontend/src/components/micro/inferenceGraph.ts`、`frontend/src/components/backprop/{VectorValues,AdamWInspector,LiveTrainingPanel}.tsx`、`frontend/src/components/webgl/MatrixHeatmapGL.tsx`、`frontend/src/workbenches/{Stepper,Params,ModelHub,Tensor,Macro3D}Workbench.tsx`、`frontend/src/components/params/SurgeryStudioPanel.tsx`、`frontend/src/components/interp/ActivationPatchingPanel.tsx`、`frontend/src/components/macro/TensorCity3D.tsx`
- **验证结果**：
  - 后端 `pytest`：**82 / 82 passed**（CPU + RTX 5070 Ti CUDA）。
  - 前端：`tsc --noEmit` 0 错误、`vitest run` **11 files / 131 passed**、`vite build` 成功（15.86s）。
  - 浏览器实机验证（`http://127.0.0.1:5173/`）：10 项修复全绿，**0 控制台报错、0 HTTP 4xx/5xx 请求**。
- **交接与运行注意**：
  - 已重启本地 `127.0.0.1:8000` Uvicorn 进程加载最新后端（PID `202296`，使用 `.venv\Scripts\python.exe`）。
  - 特别提醒：Windows 沙盒下运行含 FastAPI `TestClient` 的 `pytest` 会卡在回环套接字，需在沙盒外运行 `pytest`。

---

## [2026-12-01 18:10] Wave 2 & Wave 3：全部 7 大交互工作台、3D 张量城、反向传播/训练与一键启动脚本
- **执行 AI**：Antigravity（架构验收） + 多路并行 Codex Workers
- **Git Commit**：`e5a59c8`
- **改动目的**：完成 GlassBox AI 全部 7 个前端工作台与一键启动脚本 `start.bat`。
- **核心变更**：
  - **前端**：实现 `Macro3DWorkbench`（2D ELK 流程图 + Three.js 3D 张量城）、`StepperWorkbench`（含 7 类标量显微镜 + `TrajectoryTracker`）、`ParamsWorkbench`（参数树、SVD 谱、嵌入近邻、非破坏性手术台）、`ModelHubWorkbench`、`BackpropWorkbench`（单步反向传播、AdamW 六元组、实时 GPU 训练曲线与快照回放）、`InterpWorkbench`（Logit Lens、DLA、因果激活修补、FP16/BF16/INT8 精度透镜）。
  - **启动脚本**：新增根目录 `start.bat`。
- **验证结果**：后端 `82/82` passed，前端 `93/93` passed，`tsc --noEmit` 0 错误，`vite build` 通过，RTX 5070 Ti 端到端链路验证通过。

---

## [2026-12-01 17:02] Wave 1：前端底座/WebGL2 热力图、后端参数手术/反向训练/可解释性引擎
- **执行 AI**：Antigravity + 3 路并行 Codex Workers
- **Git Commit**：`e365c07`（前置接口挂钩 `e46289f`）
- **改动目的**：并行完成前端 WebGL2 浮点热力图与张量浏览器，以及后端全部高阶分析引擎。
- **核心变更**：
  - **前端**：核心状态库、API/二进制客户端、WebGL2 `R32F` 矩阵热力图与 `TensorWorkbench`。
  - **后端**：`params_api`（SVD、嵌入近邻、参数使用映射）、`surgery_api`（非破坏性权重/激活手术）、`training_api`（单步反向传播、AdamW、WebSocket 实时训练与快照）、`interp_api`（Logit Lens、DLA、Activation Patching、Precision Compare）。
- **验证结果**：后端 `82/82` pytest passed（CPU + CUDA）。

---

## [2026-12-01 16:17] Phase 1：原子级微算子前向追踪引擎、TensorVault 与二进制切片 API
- **执行 AI**：Antigravity + Codex
- **Git Commit**：`69a7880`
- **改动目的**：实现 MiniMind 逐原子算子追踪（每层 30+ 算子）、高性能二进制张量仓库与 7 类标量溯源计算器。
- **核心变更**：`InstrumentedMiniMind`、`TensorVault`（`<f4` 二进制切片 + 有限值安全 JSON 统计 + LRU 缓存）、7 类标量溯源计算器与 FastAPI 核心路由。
- **验证结果**：`48/48` pytest passed（CPU + CUDA，与 `reference/minimind/model_minimind.py` 数值位级对齐）。

---

## [2026-12-01 15:44] Phase 0：项目独立建仓、环境搭建与架构契约初始化
- **执行 AI**：Antigravity
- **Git Commit**：`6938c71`
- **改动目的**：在独立目录 `c:\Users\tsk1\Desktop\ai项目\glassbox-ai` 初始化项目、安装 Python 3.12 + PyTorch 2.11+cu128（RTX 5070 Ti Blackwell）与 React 19 / Vite 6 前端脚手架，并确立架构文档与 API 契约。
- **关键文件**：`AGENTS.md`、`docs/ARCHITECTURE.md`、`docs/API_CONTRACT.md`、`docs/PHASE_01_SPEC.md`、`reference/minimind/`。
