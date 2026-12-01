# Wave 1A 规格书：前端基础工作台 + WebGL2 百万格热力图 + 虚拟化全数值表 (Phase 2)

> **并发边界声明**：本任务只允许读写 `frontend/` 目录！严禁修改 `backend/`、`docs/`、`reference/`。

## 1. 目标
构建 GlassBox AI 的核心前端科研 IDE 壳子与**工作台 3（全维度向量与张量显微镜）**，并打通与真实 Phase 1 FastAPI 后端的 REST + 二进制 `Float32Array` 通信，同时为 Wave 2 / Wave 3 其他工作台预留清晰的插件注册机制。

请先阅读：`AGENTS.md`、`docs/ARCHITECTURE.md`、`docs/API_CONTRACT.md` 以及 `backend/app/schemas/*.py`（确保字段名 100% 精确一致！）。

## 2. 必须交付的核心文件与功能

### A. 类型与二进制流客户端
- `frontend/src/types/api.ts`：严格对照 `backend/app/schemas/{common,model,trace,provenance}.py` 编写完整的 TypeScript 类型定义（`HealthInfo`, `ModelPreset`, `ModelSummary`, `ParameterInfo`, `TokenizeResult`, `TraceSummary`, `OpRecord`, `TensorRef`, `TensorStats`, `DeltaSummary`, `ProvenanceResult` 及其 7 个分支, `TrajectoryResult`, `SourceResponse`, `BinarySliceResult`）。
- `frontend/src/api/client.ts`：
  - 所有 Phase 1 REST 封装（默认相对路径 `/api`，经 Vite 代理到 `127.0.0.1:8000`）。
  - **`fetchTensorSlice(tensorId, opts)`**：拉取 `/api/tensors/{id}/slice?format=binary`，解析响应头 `X-Tensor-Shape`, `X-Slice-Shape`, `X-Slice-Offsets`, `X-Min-Finite`, `X-Max-Finite`，返回精确对齐的 `Float32Array`（内置 LRU 切片缓存，上限 64 条）。
  - 支持超大矩阵分块自动加载或降采样预览（`downsample`）。

### B. 全局状态与可插拔工作台注册表
- `frontend/src/store/useAppStore.ts`（Zustand）：
  - 管理：`health`, `presets`, `models`, `activeModelId`, `promptText`（默认 `"我爱数学"`）, `addBos`, `sampling`, `activeTrace`, `loadingTrace`, `error`, `activeWorkbench`（7 个工作台 ID: `'macro3d' | 'stepper' | 'tensor' | 'params' | 'backprop' | 'interp' | 'models'`，默认 `'tensor'`）。
  - 全局联动选中态：`selectedOpId`, `selectedTensorId`, `selectedCoord`（`number[] | null`）, `selectedParamName`, `pinnedDims`（`number[]`）。
  - 便捷动作：`bootstrap()`（拉取 health/presets/models，若无模型自动加载 `minimind-micro` 并运行 `"我爱数学"` 追踪！）、`loadModel(...)`、`runForwardTrace(...)`、`selectOp(opId)`、`inspectTensor(tensorId, coord?)`、`jumpToWorkbench(id)`。
- `frontend/src/workbenches/registry.ts`：
  - 定义 `WorkbenchDefinition` 接口和 7 个工作台的中文名称、图标、排序与组件映射。Wave 1A 实现 `tensor` 工作台，其余 6 个使用美观的占位卡片组件（展示该工作台即将提供的功能，且 Wave 2/3 可通过单文件替换接入）。

### C. 自研 WebGL2 百万格 `R32F` 浮点热力图引擎
- `frontend/src/components/webgl/MatrixHeatmapGL.tsx`：
  - 使用原生 **WebGL2**（带 `EXT_color_buffer_float` / `R32F` 浮点纹理，且若环境不支持 WebGL2 时优雅降级到 Canvas2D 保证 vitest/无头浏览器也能工作）。
  - 支持任意 1D/2D `Float32Array`（如 `6400×768` 或 `3×32` 或 `8×8`）：
    - **色带切换**：`RdBu`（发散：蓝负-暗灰零-红正，对称零点）、`Viridis`、`Magma`、`AbsLog`（对数幅值高亮异常值）。
    - **值域缩放**：`Auto (Min/Max)`、`Symmetric (±AbsMax)`、`P01-P99 抗离群`、`Custom`。
    - **特殊值染色**：`-Infinity`（因果掩码）显示为醒目深紫斜纹/专色，`+Infinity` 显示洋红，`NaN` 显示亮黄。
    - **丝滑交互**：滚轮以鼠标为中心缩放（1× ~ 80×）、拖拽平移、重置视图按钮。
    - **$O(1)$ 坐标反推悬停**：即时显示 `(row, col)`、精确数值（6 位小数/科学计数）及对应行列标签（如词元文本或维度号）。
    - **深度放大数字叠加层（Canvas2D Overlay）**：当单个格子屏幕宽高 ≥ 44×20px 时，自动在每个可见格子里清晰绘制精确浮点数，点击任意格触发 `onCellClick(row, col, value)` 并高亮十字准星！

### D. 虚拟化全数值电子表格 & 统计面板 & 通用组件
- `frontend/src/components/inspector/VirtualTensorGrid.tsx`：
  - 使用 `@tanstack/react-virtual` 实现**行列双向虚拟滚动**，支持查看任意维度（例如全 768 维、2432 维或 6400 词表）的无截断精确数值。
  - 工具栏：小数位数切换（3/5/7 位或科学计数）、按某行数值升/降序/绝对值降序排序、搜索维度索引或词元名、置顶追踪维度（Pin Dim）、高亮选中单元格、导出当前切片为 CSV。
- `frontend/src/components/inspector/TensorStatsPanel.tsx`：
  - 展示完整统计指标卡片（Shape, Axis Names, Numel, Min, Max, Mean, Std, L1/L2 Norm, Zero Ratio, `-inf/NaN` 计数, P01~P99 分位数）。
  - 使用 **ECharts** 渲染 64 桶精确分布直方图。
  - 展示 Top-10 正极值 & Top-10 负极值列表（点击直接定位热力图与表格到该坐标！）。
- `frontend/src/components/common/KatexFormula.tsx`：安全渲染 LaTeX 公式。
- `frontend/src/components/common/SourceCodeViewer.tsx`：从 `/api/source` 加载真实 `model_minimind.py` 并高亮指定行区间。
- `frontend/src/components/common/ScalarFormat.ts`：统一格式化浮点数与 `-inf/+inf/nan`。

### E. IDE 主壳子与工作台 3 (`TensorWorkbench.tsx`)
- `frontend/src/App.tsx`：
  - **顶部控制栏**：品牌标题、后端与 GPU 状态徽章（显示 `RTX 5070 Ti CUDA`）、当前模型切换下拉、输入提示词输入框 + 「运行前向追踪」按钮 + 快速示例词（`"我爱数学"`、`"春风吹又生"`、`"Hello AI!"`）、耗时与总微算子数徽章。
  - **左侧导航栏**：7 大工作台图标与中文名称导航。
  - **主视区 (`TensorWorkbench.tsx`)**：
    - 左侧树：按 `Embedding / Layer 0..L (InputLN / Attention / Residual / PostLN / MLP) / FinalLN / LM Head / Sampling` 列出本次追踪的全部张量（以及全部参数张量切换 Tab），支持搜索过滤。
    - 顶部轴选择器：对 3D 张量（如 `[H, T, Dh]` 或 `[H, T, T]`）提供直观的 Head / Axis 切片选择器。
    - 中央双视图切换 / 分屏：**WebGL2 热力图** 与 **虚拟化全数值电子表格**（支持分屏联动，点热力图格子表格自动滚动高亮，反之亦然！），并可一键点击「对比两个张量 Diff」调用 `/api/tensors/diff` 叠加差值热力图！
    - 右侧面板：`TensorStatsPanel` + 选中单元格精确详情（含行列向量快速预览）。

## 3. 验收要求
1. `npm --prefix frontend run typecheck` 零报错。
2. 在 `frontend/src/__tests__/` 编写 `vitest` 单元测试（覆盖二进制切片解析、特殊值格式化、WebGL 坐标映射数学、Zustand store 状态流转），运行 `npm --prefix frontend run test` 全部通过。
3. `npm --prefix frontend run build` 零报错。
