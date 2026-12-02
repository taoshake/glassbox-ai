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
