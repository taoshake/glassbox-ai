# Wave 3A 规格书：反向传播、AdamW 显微镜 & GPU 实时训练时间机器 (Workbench 5)

> **并发边界声明**：本任务只允许新增/修改以下文件：
> - `frontend/src/workbenches/BackpropWorkbench.tsx`
> - `frontend/src/components/backprop/*`（新建目录与组件，可使用 `.module.css` 或 Tailwind 工具类）
> - `frontend/src/__tests__/backprop.test.ts`
>
> **严禁修改任何其他已有文件**（尤其是 `App.tsx`, `registry.ts`, `index.css`, `useAppStore.ts`, `api/*`, `types/*`, `backend/`, `docs/`）。其他并行 Codex 正在同时开发工作台 1 和工作台 6！

请先阅读：`AGENTS.md`、`frontend/src/types/api.ts`、`frontend/src/types/extended.ts`、`frontend/src/api/client.ts`、`frontend/src/api/extended.ts`、`frontend/src/store/useAppStore.ts`、`frontend/src/components/webgl/MatrixHeatmapGL.tsx`、`frontend/src/components/inspector/VirtualTensorGrid.tsx`、`frontend/src/components/common/KatexFormula.tsx`。

## 1. 两大核心子模式切换（顶部 Tab）

### 模式 A：单步反向传播 & AdamW 六元组显微镜 (`BackwardMicroscopePanel.tsx`)
1. **顶部训练步配置条**：
   - 输入训练句子（默认 `"我爱数学，数学很有趣"`，支持同步全局 `promptText`）、学习率 `lr`（默认 `0.001`）、`weight_decay`（`0.01`）、`grad_clip`（`1.0`）、`beta1/beta2`、`step_num`、以及显眼的危险开关「实际写回权重 (`apply_update`)」（默认关闭预览模式！）。
   - 点击「运行一次反向传播追踪」调用 `extendedApi.runBackward(...)`。
2. **顶部损失与梯度总览**：
   - 展示 `CE Loss`、`Aux Loss`、`Total Loss`、裁剪前/后全局梯度范数与 `clip_coef`。
   - **逐词元预测损失条形图**（`per_token_loss`）：清晰展示句子中每个位置要预测哪个下一个词、模型给了多少概率、`NLL = -log(p)` 是多少！
3. **反向执行磁带（左侧列表，从 Loss 倒放回词嵌入）**：
   - 列出 `backward_ops`，点击任意反向算子在中央并排展示：
     - 中文说明 + `KatexFormula`（$\nabla_x L = J_f(x)^\top \nabla_y L$）
     - **上游回传梯度 $\partial L/\partial y$**（`grad_output_tensor_id` — 用 `fetchPlane` + `MatrixHeatmapGL` / `VirtualTensorGrid` 展示真实梯度矩阵！）
     - **传给上游的梯度 $\partial L/\partial x$**（`grad_input_tensor_id`）
     - **该模块关联参数梯度列表 (`param_grads`)**：点开任意参数即可查看其完整 $\partial L/\partial W$ 梯度热力图与精确数值！
4. **AdamW 参数更新六元组显微镜 (`AdamWInspector.tsx`)**：
   - 列出全部 `adamw_params`（按 `update_norm` 或原序排序，展示 `grad_norm`, `update_norm`, `update/weight` 比例）。
   - 选中任一参数后，可切换查看 6 个真实矩阵的热力图/表格：`W_old` | `grad (g)` | `一阶动量 m` | `二阶动量 v` | `真实步长 ΔW` | `W_new`。
   - **点击任意单元格 `(r, c)`**，调用 `extendedApi.adamwCell(backward_id, param_name, coord)`，展示精确的 **AdamW 六元组公式卡片**（$W_{\text{old}}$、$g$、$m$、$v$、$\hat{m}$、$\hat{v}$、权重衰减项、自适应步长项、$\Delta W$、$W_{\text{new}}$ 以及 `verification_error` 精确核对徽章！）。

### 模式 B：RTX 5070 Ti GPU 实时训练 & 检查点时间机器 (`LiveTrainingPanel.tsx`)
1. **训练配置面板**：
   - 启动时拉取 `extendedApi.corpora()` 展示 3 套内置中文语料（`seasons` 四季接龙、`poetry` 古典诗词、`ai_primer` 大模型原理）或用户粘贴自定义语料。
   - 配置：模型选择（复用当前已加载模型 或 新建 `minimind-micro` / `minimind-lab`）、`lr`、`batch_size`、`seq_len`、`total_steps`（默认 120）、`snapshot_interval`（默认 10）、`sample_prompt`（默认 `"春"`）、`snapshot_layer`。
   - 操作按钮：`创建训练会话`、`单步 (+1)`、`快进 (+10)`、`连续 GPU 训练 (Start)`、`暂停 (Pause)`、`停止 (Stop)`。
   - 连续训练时自动连接 `WebSocket(extendedApi.trainWsUrl(session_id))` 实时接收推流（若 WS 断开自动回退轮询 `getTrainingSession`），并实时刷新前端曲线与续写样例！
2. **实时指标曲线（ECharts）**：
   - Loss 曲线 + 学习率余弦退火曲线（`lr`）+ 梯度范数曲线（`grad_norm`）+ 实时吞吐率 `tokens/s` 与最新续写文本演化记录列表。
3. **检查点时间机器（Checkpoint Time-Machine）**：
   - 底部时间轴滑块覆盖所有已保存快照（如 `Step 10 → 20 → ... → 120`）+ 「自动播放演化」按钮！
   - 拖动滑块调用 `extendedApi.getTrainingSnapshot(session_id, step)`，在右侧并排使用 `MatrixHeatmapGL` 实时展示该步的 **核心权重矩阵热力图**（可选 `q_proj / k_proj / v_proj / o_proj / gate_proj / up_proj / down_proj`）与 **多头注意力矩阵热力图**（带 Head 选择器）——肉眼可见权重从随机噪声逐渐结晶出结构纹理！

## 2. 验收要求
1. 编写 `frontend/src/__tests__/backprop.test.ts` 测试反向磁带辅助工具、AdamW 格式化与时间机器快照索引逻辑。
2. 运行：
   - `npm --prefix frontend run typecheck`
   - `npm --prefix frontend run test -- src/__tests__/backprop.test.ts`
   全部零报错通过！
