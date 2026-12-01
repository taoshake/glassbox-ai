# Wave 2A 规格书：逐运算单步执行机 & 全套 7 类标量级微算子显微镜 (Workbench 2)

> **并发边界声明**：本任务只允许新增/修改以下文件：
> - `frontend/src/workbenches/StepperWorkbench.tsx`
> - `frontend/src/components/micro/*`（新建目录与组件，可使用 `.module.css` 或 Tailwind 工具类）
> - `frontend/src/components/inspector/TrajectoryTracker.tsx`
> - `frontend/src/__tests__/stepper.test.ts`
>
> **严禁修改任何其他已有文件**（尤其是 `App.tsx`, `registry.ts`, `index.css`, `useAppStore.ts`, `api/*`, `types/*`, `MatrixHeatmapGL.tsx`, `VirtualTensorGrid.tsx`）。其他并行 Codex 正在同时开发工作台 1、4、7！

请先阅读：`AGENTS.md`、`frontend/src/types/api.ts`、`frontend/src/api/client.ts`、`frontend/src/store/useAppStore.ts`、`frontend/src/components/webgl/MatrixHeatmapGL.tsx`、`frontend/src/components/inspector/VirtualTensorGrid.tsx`、`frontend/src/components/common/KatexFormula.tsx`、`frontend/src/components/common/SourceCodeViewer.tsx`。

## 1. 核心设计目标（"每一次运算都可以单独看到变化"）
打造本程序的灵魂工作台——**逐运算单步执行机 (`StepperWorkbench.tsx`)**：

### A. 顶部与左侧：微操作执行磁带（Execution Tape）
- 展示 `activeTrace.ops` 全部原子步骤（如 `op_000` ~ `op_275`），按 `Embedding / Layer 0..L (InputLN / Attention / Residual / PostLN / MLP) / FinalLN / LM Head / Sampling` 分组折叠或平铺。
- 播放控制条：`上一步 (←)`、`下一步 (→)`、`自动播放/暂停`（可调速度 0.4s / 1s / 2s）、`跳到上一层/下一层`、算子类别筛选（全部 / MatMul / RMSNorm / RoPE / Attention / FFN / MoE / Residual / Sampling）、搜索框。
- 支持键盘左右方向键单步前进后退。
- 每个算子行显示：`op_index`、中文名、`layer_idx`、输出形状、`duration_ms`、以及 `delta.comparable` 时的 `L2 变化` 小徽章。

### B. 中央核心：四联实时对照舞台（Four-Pane Live Stage）
针对当前选中的 `op`（与全局 `selectedOpId` 同步）：
1. **输入张量面板 (Input)**：可切换 `op.inputs` 多个输入槽，使用 `MatrixHeatmapGL` + 可切换 `VirtualTensorGrid`，对 3D 张量提供 Head 切片选择器，一键跳转至张量显微镜。
2. **算子与公式/源码/权重中心卡片 (Operator Core)**：
   - 中文标题、算子类型徽章、通俗中文人话讲解 `op.zh_explain`
   - `KatexFormula` 渲染 `op.formula_latex`
   - 参数矩阵快捷卡（`op.params`）：显示权重名与形状，支持**一键跳转到「参数解剖室」查看该权重矩阵**（调用 `selectParam(param.param_name)`）
   - 内嵌可折叠的 `SourceCodeViewer`（自动加载并高亮 `op.source_ref` 对应 `model_minimind.py` 源码行！）
   - 算子属性标签（`op.attributes`，如 `eps`, `n_rep`, `top_k`, `sampled_token_text` 等）
3. **输出张量面板 (Output — 可点击任意单元格打开标量显微镜！)**：
   - 使用 `MatrixHeatmapGL` + 可切换 `VirtualTensorGrid`，清晰提示「**点击任意输出单元格，展开该数值的精确标量算式拆解**」。
   - 点击单元格 `(r, c)` 后，自动构造完整输出坐标（3D 时拼上当前 `head`），调用 `api.provenance(trace_id, op_id, { output_coord, top_k_contributors: 32 })` 并打开/刷新下方的 **标量微计算器显微镜**！
4. **前后变化透镜 (Delta Lens)**：
   - 当 `op.delta.comparable === true` 时：展示 `L2 差异`、`平均绝对差`、`最大绝对差`、`余弦相似度`、`范数伸缩比`、**变化最大的 Top-10 坐标对照表**（点击坐标同步定位输入与输出热力图！），并用 `MatrixHeatmapGL` 渲染真实的 `op.delta.delta_tensor_id`（`Y - X` 差值热力图）！
   - 当形状不同（不可直接逐元素相减）时，展示输入与输出的维度映射关系及 64 桶分布直方图叠加对比（ECharts）。

### C. 全套 7 类标量级微算子显微镜 (`frontend/src/components/micro/`)
根据 `ProvenanceResult.kind` 自动渲染专属精算视图（全部带真实数值代入的 KaTeX/等宽算式 + 误差校验徽章 `|重构值 - 真实值| = ...`）：
1. **`MatmulMicroscope.tsx` (`kind === 'matmul'`)**：
   - 展示 `output_value`、`reconstructed_sum`、`numerical_error`、`formula_substituted`。
   - **ECharts 正负贡献瀑布/双向条形图**：展示 `top_positive` 与 `top_negative` 哪些维度把结果拉高或拉低。
   - **ECharts 累加过程折线图 (`cumsum`)**：直观看到 $k=0 \to K-1$ 每一项相乘累加如何一步步逼近最终结果。
   - **完整逐项明细表**（可展开/滚动查看全部 $K$ 项 `k`, `a[k]`, `b[k]`, `a[k]×b[k]`, `cumsum[k]`）。
2. **`RmsNormMicroscope.tsx` (`kind === 'rmsnorm'`)**：
   - 完整 5 步卡片流水线：$x_i \to x_i^2 \to \text{mean}(x^2) \to \text{rms}=\sqrt{\text{mean}+\epsilon} \to \hat{x}_i = x_i/\text{rms} \to y_i = \hat{x}_i \cdot \gamma_i$，全部填入真实数值，并列出拉高均方根的 Top 维度 (`all_x_sq_top_contributors`)。
3. **`RopeMicroscope.tsx` (`kind === 'rope'`)**：
   - SVG **2D 旋转极坐标时钟**：把 `(x_a, x_b)`（旋转前向量）和 `(out_a, out_b)`（旋转后向量）画在 2D 坐标系上，标出旋转角度 `angle = m·θ_i`、`cos`、`sin` 以及精确的 `2×2` 旋转矩阵算式！
4. **`SoftmaxMicroscope.tsx` (`kind === 'softmax'`)**：
   - 展示 `raw_score` → 减行最大值 `row_max` 得 `shifted` → `exp(shifted)` → 除以 `sum_exp` 得 `prob`，并配 ECharts 柱状图展示该行 Top 候选分数与概率占比。
5. **`ElementwiseMicroscope.tsx` (`kind === 'elementwise'`)**：
   - 展示左右操作数、常量与输出值的逐元算式拆解卡片（如残差相加、SiLU 门控、因果掩码、缩放）。
6. **`LookupMicroscope.tsx` (`kind === 'lookup'`)**：
   - 展示词元文本、Token ID、查表行号、维度编号与精确嵌入值，带一键跳转查看该词嵌入行按钮。
7. **`MoeRouteMicroscope.tsx` (`kind === 'moe_route'`)**：
   - 展示所有专家的路由 Logit、Softmax 概率、被选中的 Top-K 专家权重、各专家在该维度的输出及最终加权求和公式。

### D. 跨层维度轨迹追踪器 (`frontend/src/components/inspector/TrajectoryTracker.tsx`)
- 可在 StepperWorkbench 底部或标签页展开：选择任意词元 `token_idx`、自动纳入全局 `pinnedDims`（若为空默认 `[0, 1, 2, 3]`，也允许手动增删维度），切换 `残差流检查点 (residual)` vs `全部隐藏层算子 (all_hidden)`，调用 `api.trajectory(...)` 用 ECharts 画出**各维度数值跨层演化曲线**与 **L2 范数变化曲线**，点击折线节点直接跳到对应 `op_id`！

## 2. 验收要求
1. 编写 `frontend/src/__tests__/stepper.test.ts` 测试执行磁带过滤/导航逻辑与 7 类溯源数据格式化辅助函数。
2. 运行：
   - `npm --prefix frontend run typecheck`
   - `npm --prefix frontend run test -- src/__tests__/stepper.test.ts`
   全部零报错通过！
