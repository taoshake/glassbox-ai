# Wave 3B 规格书：机械可解释性 & 多精度误差透镜 (Workbench 6) + 一键启动器

> **并发边界声明**：本任务只允许新增/修改以下文件：
> - `frontend/src/workbenches/InterpWorkbench.tsx`
> - `frontend/src/components/interp/*`（新建目录与组件，可使用 `.module.css` 或 Tailwind 工具类）
> - `frontend/src/__tests__/interp.test.ts`
> - `start.bat`（项目根目录 Windows 一键启动器）
>
> **严禁修改任何其他已有文件**（尤其是 `App.tsx`, `registry.ts`, `index.css`, `useAppStore.ts`, `api/*`, `types/*`, `backend/`, `docs/`）。其他并行 Codex 正在同时开发工作台 1 和工作台 5！

请先阅读：`AGENTS.md`、`frontend/src/types/api.ts`、`frontend/src/types/extended.ts`、`frontend/src/api/client.ts`、`frontend/src/api/extended.ts`、`frontend/src/store/useAppStore.ts`。

## 1. 工作台 6：机械可解释性与精度透镜 (`InterpWorkbench.tsx`)
顶部提供四大专业实验室标签页，全部直连真实 Phase 7 后端 API：

### Tab 1：Logit Lens（逐层「心里想法」解码矩阵）(`LogitLensPanel.tsx`)
- 控制栏：文本输入（默认同步全局 `promptText`）、`top_k`（默认 5）、勾选「包含层内子阶段 (`include_sublayers`: post_attn + post_mlp)」+ 「运行 Logit Lens」按钮（调用 `extendedApi.logitLens(...)`）。
- **核心可视化：交互式 `Stage × Token` 热力矩阵**：
  - 纵轴为 `embedding` → `layer.0.post_attn` → `layer.0.post_mlp` → ... → 末层；横轴为每个输入词元。
  - 每个单元格直接显示该层该位置预测的 **Top-1 词元文本 + 概率百分比**，单元格背景色可切换按「最终预测词概率 (`final_top1_prob`)」或「分布熵 (`entropy`)」着色！
  - 点击任意单元格，右侧详情抽屉展示该层该位置的 **Top-K 候选词概率条形图** 与「该词元位置跨层熵值 & 目标词概率爬升曲线」（ECharts）。

### Tab 2：直接 Logit 归因（Direct Logit Attribution, DLA）(`DlaPanel.tsx`)
- 控制栏：文本输入、词元位置 `token_idx`（默认最后词元 `-1`）、可选指定 `target_token_id`（留空自动选 Top-1 预测词）+ 「计算精确归因」按钮（调用 `extendedApi.dla(...)`）。
- 顶部精确校验栏：显示目标词元、真实 Logit `actual_logit`、全部组件加和 `sum_of_components`、以及重构误差 `reconstruction_error`（证明可加性成立！）。
- **ECharts 双向归因瀑布/柱状图**：按贡献绝对值或按层顺序展示 `embedding` + 每层每个 `L{i}.H{h}` 注意力头 + 每层 `L{i}.MLP` 对目标词 Logit 的正负贡献值，并支持汇总矩阵（Layer × Head 贡献热力格）。

### Tab 3：因果激活修补（Causal Activation Patching）(`ActivationPatchingPanel.tsx`)
- 控制栏：**Clean 提示词**（如 `"我爱数学"`）与 **Corrupted 对照提示词**（如 `"我爱音乐"`，提示用户尽量保持词元数相同，后端不等时会给出清晰中文提示）、指标切换（`logit_diff` vs `logit`）+ 「运行 GPU 因果修补」按钮（调用 `extendedApi.activationPatching(...)`）。
- 展示基线对比卡片：`Clean 得分` vs `Corrupted 得分`、`目标词元`、`对比干扰词 ID`。
- **三大因果热力图视图**：
  1. **注意力头因果影响矩阵 (`head_effects` `[L, H]`)**：色块直接显示数值，高亮真正起关键因果作用的注意力头！
  2. **MLP 因果影响条形图 (`mlp_effects` `[L]`)**
  3. **残差流 `Layer × Token` 因果修补矩阵 (`residual_effects` `[L, T]`)**

### Tab 4：数值精度误差透镜（FP32 vs FP16 vs BF16 vs INT8）(`PrecisionLensPanel.tsx`)
- 控制栏：文本输入、多选精度复选框（`fp16`, `bf16`, `int8`）+ 「运行多精度对比」按钮（调用 `extendedApi.precisionCompare(...)`）。
- 顶部总览卡片（每种精度一张）：`Top-1 是否与 FP32 一致`徽章、`KL 散度`、`最终 Logits L2 误差`、`余弦相似度`、`SNR (dB)`。
- **ECharts 逐层误差累积曲线**：多系列叠加绘制各精度从 Layer 0 到 Layer L-1 的 `L2 误差`、`最大绝对误差`、`SNR (dB)` 演化曲线。
- **Top-10 预测概率对照表**：并排对比 `FP32 基线` 与 `FP16 / BF16 / INT8` 的候选词排名与概率偏移。

## 2. Windows 一键启动器 (`start.bat`)
在项目根目录 `c:\Users\tsk1\Desktop\ai项目\glassbox-ai\start.bat` 编写健壮美观的 Windows 批处理启动脚本：
- 设置 `chcp 65001 >nul` 支持中文提示；
- 自动检查 `.venv\Scripts\python.exe` 与 `frontend\node_modules` 是否存在；
- 在独立窗口启动 FastAPI 后端（`uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000`）；
- 在独立窗口启动 Vite 前端（`npm --prefix frontend run dev`）；
- 等待后端 `/api/health` 就绪（或延迟 3 秒）后自动用默认浏览器打开 `http://127.0.0.1:5173`。

## 3. 验收要求
1. 编写 `frontend/src/__tests__/interp.test.ts` 测试 Logit Lens 色阶、DLA 归因排序/求和校验、Patching 矩阵规整与精度误差格式化辅助函数。
2. 运行：
   - `npm --prefix frontend run typecheck`
   - `npm --prefix frontend run test -- src/__tests__/interp.test.ts`
   全部零报错通过！
