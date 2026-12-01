# Wave 2B 规格书：模型参数解剖室 & 手术台 + 多模型中心 (Workbench 4 & 7)

> **并发边界声明**：本任务只允许新增/修改以下文件：
> - `frontend/src/workbenches/ParamsWorkbench.tsx`
> - `frontend/src/workbenches/ModelHubWorkbench.tsx`
> - `frontend/src/components/params/*`（新建目录与组件，可使用 `.module.css` 或 Tailwind 工具类）
> - `frontend/src/__tests__/params_surgery.test.ts`
>
> **严禁修改任何其他已有文件**（尤其是 `App.tsx`, `registry.ts`, `index.css`, `useAppStore.ts`, `api/*`, `types/*`）。其他并行 Codex 正在同时开发工作台 1 和 2！

请先阅读：`AGENTS.md`、`frontend/src/types/api.ts`、`frontend/src/types/extended.ts`、`frontend/src/api/client.ts`、`frontend/src/api/extended.ts`、`frontend/src/store/useAppStore.ts`、`frontend/src/components/webgl/MatrixHeatmapGL.tsx`、`frontend/src/components/inspector/VirtualTensorGrid.tsx`、`frontend/src/components/inspector/TensorStatsPanel.tsx`。

## 1. 工作台 4：模型参数解剖室 & 手术台 (`ParamsWorkbench.tsx`)

### 左侧：完整 `state_dict` 参数树 (`ParamTree.tsx`)
- 拉取 `api.parameters(activeModelId)`，按 `Embedding / Layer 0..L (Norms / Attention / MLP / MoE) / Final Norm / LM Head` 分组展示全部权重张量，标注形状、参数量、`tied_to` 共享标记。
- 支持搜索过滤；与全局 `selectedParamName` 双向同步（从工作台 2 点击权重跳转过来时自动选中该参数！）。

### 中央与右侧：三大深度解剖标签页
1. **权重矩阵与全数值视图**：
   - 使用 `fetchPlane` + `MatrixHeatmapGL` 与 `VirtualTensorGrid` 展示选中权重矩阵（对大矩阵如 `6400×768` 默认开启安全降采样/分块切片并支持切换原始无损 1× 精度！），点击任意单元格可一键**「加入手术台编辑清单」**！
   - 联动 `TensorStatsPanel` 显示完整统计与直方图。
   - **参数 ↔ 运算双向跳转**：自动调用 `extendedApi.paramUsage(activeTrace.trace_id, paramName)`，列出当前前向中所有使用该权重的算子卡片，点击直接 `selectOp(op_id)` 并 `jumpToWorkbench('stepper')`！
2. **谱分析 (SVD) & 词嵌入邻域 (`SvdAndNeighborsPanel.tsx`)**：
   - 调用 `extendedApi.paramSvd(activeModelId, paramName)`：
     - 2D 权重：展示核心指标卡片（总秩、有效秩 `effective_rank`、谱范数、Frobenius 范数、条件数），用 **ECharts** 绘制「奇异值衰减曲线 + 累计能量占比双轴图」以及「行/列 L2 范数分布曲线」。
     - 1D 权重（RMSNorm）：展示 1D 数值折线与统计摘要。
   - **词嵌入近邻检索**（内置独立卡片或选中 `embed_tokens`/`lm_head` 时重点展示）：输入任意词（如 `"数学"`）或 `token_id`，调用 `extendedApi.embeddingNeighbors(...)`，展示 Top-20 余弦最相近词元表（含相似度进度条、L2 距离、向量范数）与最远 Top-5 词元。
3. **手术台实时干预与双轨 Diff (`SurgeryStudioPanel.tsx`)**：
   - **三类非破坏性手术编辑器**（支持自由增删组合多个编辑）：
     - **权重单格手术 (`weight_edits`)**：选 `param_name`、坐标 `[r, c]`、模式 `set / add / scale`、目标值（支持从热力图点击快速填入）。
     - **中间激活手术 (`activation_edits`)**：选 `op_type`、`layer_idx`、可选坐标 `[...]`（留空表示整张量）、模式 `set / add / scale`、值。
     - **结构消融开关 (`ablations`)**：可视化矩阵勾选任意 `(layer, head)` 注意力头、整层 `attn` / `mlp` / `layer`、或 MoE 的某个 `expert`。
   - 点击「**在 GPU 上运行手术对比**」调用 `extendedApi.runSurgery(...)`：
     - 展示双轨 Top-10 候选词概率并排对比柱状图（ECharts）与 **概率上升最多 / 下降最多词元 Diff 榜**（`logit_diff.top_increases` / `top_decreases`）。
     - 展示**逐层残差流差异演化图**（`layer_diffs` 的 `l2_diff` 与 `cosine_similarity`），点击任意检查点直接用 `MatrixHeatmapGL` 渲染其真实 `delta_tensor_id` 差值热力图！
     - 提供「**在单步执行机中打开手术版 Trace**」按钮（调用 `openTrace(result.edited_trace_id)` + `jumpToWorkbench('stepper')`）。

## 2. 工作台 7：多模型中心 & 自定义结构编辑器 (`ModelHubWorkbench.tsx`)
- **内置预设矩阵**：展示 `presets`（`minimind-micro`、`minimind-micro-moe`、`minimind-lab`、`minimind2-small`、`minimind-3`、`minimind-3-moe`）的参数量、激活参数量、显存估算与一键加载按钮。
- **自定义 MiniMind 结构生成器**：表单调节 `hidden_size`、`num_hidden_layers`、`num_attention_heads`、`num_key_value_heads`、`intermediate_size`、`use_moe`、`num_experts`、`num_experts_per_tok`、`rope_theta`、`inference_rope_scaling (YaRN)`、`tie_word_embeddings`、`seed`、`device (auto/cuda/cpu)` 以及可选本地 `checkpoint_path`（`.pth` / `.safetensors` 路径），实时校验 `hidden_size % heads === 0` 且 `heads % kv_heads === 0`，点击「创建并加载模型」调用 `loadModel(...)`。
- **已加载模型实例管理器**：展示所有已加载模型（含参数量拆解饼图/柱图 `param_count_breakdown`），支持一键切换当前激活模型并运行追踪。

## 3. 验收要求
1. 编写 `frontend/src/__tests__/params_surgery.test.ts` 测试参数树分组逻辑、结构超参合法性校验与手术请求构建逻辑。
2. 运行：
   - `npm --prefix frontend run typecheck`
   - `npm --prefix frontend run test -- src/__tests__/params_surgery.test.ts`
   全部零报错通过！
