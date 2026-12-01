# Wave 1C 规格书：后端反向传播/AdamW/GPU 实时训练 + 机械可解释性引擎 (Phase 6+7 Backend)

> **并发边界声明**：本任务只允许新增/编辑以下文件：
> - `backend/app/schemas/training.py`
> - `backend/app/schemas/interp.py`
> - `backend/app/tracer/backward_tracer.py`
> - `backend/app/tracer/interp.py`
> - `backend/app/training/__init__.py`
> - `backend/app/training/corpus.py`
> - `backend/app/training/session.py`
> - `backend/app/api/training_api.py`
> - `backend/app/api/interp_api.py`
> - `backend/tests/test_backprop_training.py`
> - `backend/tests/test_interp.py`
>
> **严禁修改任何其他已有文件**（`main.py` 已自动挂载 `training_api` 与 `interp_api`，`Runtime` 已提供 `publish_vault`, `get_vault`, `extension`, `parameters.invalidate_parameters`）。

请先阅读：`AGENTS.md`、`docs/API_CONTRACT.md`、`backend/app/main.py`、`backend/app/api/runtime.py`、`backend/app/models/minimind_ref.py`、`backend/app/tracer/minimind_tracer.py`、`backend/app/tracer/vault.py`。

---

## 模块一：反向传播原子梯度与 AdamW 六元组显微镜 (`backward_tracer.py` + `training_api.py`)

### 1. `POST /api/traces/backward`
请求体：
```json
{
  "model_id": "mdl_xxx",
  "text": "我爱数学，数学很有趣",
  "add_bos": false,
  "lr": 0.001,
  "beta1": 0.9,
  "beta2": 0.999,
  "eps": 1e-8,
  "weight_decay": 0.01,
  "step_num": 1,
  "grad_clip": 1.0,
  "apply_update": false
}
```
功能要求：
- 在真实 PyTorch 自动求导下执行一次完整前向 + 交叉熵损失（严格按 MiniMind 右移一位规则 `logits[:-1]` 预测 `ids[1:]` + MoE `aux_loss`）+ 反向传播（使用模型独立克隆执行，除非 `apply_update=true` 否则绝不污染原模型参数；若 `apply_update=true` 则真实执行一步 AdamW 并调用 `state.parameters.invalidate_parameters(f"{model_id}:")`）。
- 将所有捕获到的反向梯度张量与 AdamW 中间状态张量存入独立 `TensorVault` 并通过 `state.publish_vault(bwd_id, vault)` 注册，使前端可直接通过 `/api/tensors/{tid}/slice` 浏览任意梯度矩阵热力图与精确数值！
- 返回 `BackwardTraceSummary`：
  - `backward_id`, `model_id`, `text`, `tokens`, `ce_loss`, `aux_loss`, `total_loss`, `per_token_loss`（每个预测位置的 `target_token`, `target_prob`, `nll_loss`）
  - `grad_global_norm_before_clip`, `grad_global_norm_after_clip`, `clip_coef`
  - `backward_ops`: **按反向执行顺序**排列的反向节点列表（从 `loss.cross_entropy` → `lm_head` → `final_norm` → 逐层 `mlp` → `post_ln` → `self_attn` → `input_ln` → `embed_tokens`），每项含：
    - `op_index`, `op_id`, `name`, `layer_idx`, `block`, `formula_latex`, `zh_explain`
    - `grad_output_tensor_id`（$\partial L/\partial y$）, `grad_input_tensor_id`（$\partial L/\partial x$）, `param_grads`: `[{ param_name, grad_tensor_id, grad_l2_norm, grad_max_abs }]`
  - `adamw_params`: 每个可训练参数的 AdamW 更新摘要（`param_name`, `shape`, `w_old_tensor_id`, `grad_tensor_id`, `m_tensor_id`, `v_tensor_id`, `delta_w_tensor_id`, `w_new_tensor_id`, `grad_norm`, `update_norm`, `update_to_weight_ratio`）
  - `tensors`: `Record<tensor_id, TensorRef>`（元数据与统计）。

### 2. `POST /api/traces/backward/{backward_id}/adamw-cell`
- 请求体：`{ "param_name": "...", "coord": [0, 0] }`
- 返回该参数单元格精确的 **AdamW 更新六元组 + 带真值公式**：
  `w_old`, `grad`, `m`, `v`, `m_hat`, `v_hat`, `weight_decay_term`, `adam_step_term`, `delta_w`, `w_new`, `lr`, `beta1`, `beta2`, `eps`, `weight_decay`, `step_num`, `verification_error`（验证 `|(w_old + delta_w) - w_new| < 1e-6`！）。

---

## 模块二：RTX 5070 Ti GPU 实时训练实验室 & 检查点时间机器 (`training/session.py` + `training_api.py`)

1. 内置 3 套中文教学语料 (`training/corpus.py`)：`seasons`（四季接龙短句，极快过拟合）、`poetry`（古典诗词精选）、`ai_primer`（大模型原理中文短文），同时支持用户传入自定义文本。
2. **`GET /api/training/corpora`** — 返回内置语料清单。
3. **`POST /api/training/sessions`** — 创建训练会话（绑定已加载的 `model_id` 或快速新建 `minimind-micro`/`minimind-lab`，配置 `corpus_id` 或 `custom_text`, `lr`, `batch_size`, `seq_len`, `total_steps`, `weight_decay`, `grad_clip`, `snapshot_interval`, `sample_prompt`）。
4. **`POST /api/training/sessions/{session_id}/step`** — 同步执行 `n` 步训练（默认 `1`，上限 `200`，使用余弦退火 `get_lr` 严格对齐 MiniMind `lr*(0.1 + 0.45*(1 + cos(pi*step/total)))`），返回最新指标、续写样例与快照列表；每步后刷新 `state.parameters.invalidate_parameters(...)`。
5. **`POST /api/training/sessions/{session_id}/control`** — `action: "start" | "pause" | "stop"`（后台线程连续跑 GPU 训练，通过 WebSocket 推流）。
6. **`GET /api/training/sessions/{session_id}`** — 获取会话完整历史曲线（`steps`, `losses`, `lrs`, `grad_norms`, `samples`, `snapshots`）。
7. **`GET /api/training/sessions/{session_id}/snapshots`** 与 **`GET /api/training/sessions/{session_id}/snapshots/{snapshot_step}`** — 时间机器：每个快照保存指定层核心权重与代表性注意力矩阵到 `TensorVault`（通过 `publish_vault` 可直接被前端 WebGL2 热力图读取对比不同训练步数的权重结晶与注意力演化！）。
8. **`WS /api/ws/train/{session_id}`** — 实时推送每步/每批训练指标 JSON（`step`, `loss`, `lr`, `grad_norm`, `tokens_per_sec`, `sample_text`, `snapshot_saved`）。

---

## 模块三：机械可解释性 & 多精度误差对比引擎 (`interp.py` + `interp_api.py`)

1. **`POST /api/interp/logit-lens`**
   - 请求体：`{ "model_id": "...", "text": "我爱数学", "add_bos": false, "top_k": 5, "include_sublayers": true }`
   - 把 Embedding、每层 `post_attn`（可选）、每层 `post_mlp` 残差流分别经过 `model.norm` 与 `lm_head` 解码，返回：
     - `tokens`, `stages`（每层/子层名称列表）, `grid`（`stages × tokens` 矩阵，每格含 `top_tokens: [{id, display, prob, logit}]`, `entropy`, `final_top1_prob` — 追踪最终预测词在每一层概率如何攀升！）。

2. **`POST /api/interp/dla`**（直接 Logit 归因 Direct Logit Attribution）
   - 请求体：`{ "model_id": "...", "text": "我爱数学", "token_idx": -1, "target_token_id": null }`（`target_token_id` 为空时默认选模型最终 Top-1 预测词）
   - 精确分解 `final_logit[target]`：由于最终 `RMSNorm` 对给定末状态相当于逐维固定缩放系数 $s = \gamma / \text{rms}(h_{final})$，把残差流分解为 `embedding` + 每层每个 `attention head h`（通过拆解 `o_proj` 按头投影输出！）+ 每层 `mlp` 各自经过同一固定线性缩放 $s$ 和 `lm_head[target]` 点积，得到严格满足**精确线性可加性**的贡献项列表 `components`！
   - 必须返回 `target_token`, `actual_logit`, `sum_of_components`, `reconstruction_error`（测试强制校验 `< 1e-3`！）。

3. **`POST /api/interp/activation-patching`**
   - 请求体：`{ "model_id": "...", "clean_text": "我爱数学", "corrupted_text": "我爱音乐", "target_token_id": null, "metric": "logit_diff", "granularity": "head_and_mlp" }`
   - 在模型设备上运行 Clean 与 Corrupted 前向，逐 `(layer, component)` 将 Clean 激活修补到 Corrupted 路径中（长度不等时优雅报错或对齐末位），返回：
     - `clean_tokens`, `corrupted_tokens`, `target_token`, `baseline_clean_score`, `baseline_corrupted_score`
     - `head_effects`（`[L, H]` 因果影响矩阵）与 `mlp_effects`（`[L]` 因果影响向量）以及 `residual_effects`（`[L, T]` 矩阵）。

4. **`POST /api/interp/precision-compare`**
   - 请求体：`{ "model_id": "...", "text": "我爱数学", "precisions": ["fp16", "bf16", "int8"] }`
   - 以 `fp32` 为黄金基线，分别模拟/执行 `fp16`、`bf16`、`int8`（按输出通道对称量化 `scale = max(|W|)/127` 模拟权重量化）前向传播，返回：
     - 每种精度下逐层隐藏状态的 `l2_error`, `max_abs_error`, `cosine_similarity`, `snr_db`
     - 最终 logits 误差、KL 散度、Top-1 是否一致、Top-10 候选概率对比。

---

## 验收测试要求（全部通过）
1. **`backend/tests/test_backprop_training.py`**：
   - 验证 `/api/traces/backward` 生成的梯度与有限差分或原生 PyTorch `.backward()` 一致；`apply_update=false` 不污染模型；AdamW 六元组验证误差 `< 1e-6`；梯度张量可通过 `/api/tensors/{id}/slice` 二进制读取。
   - 验证训练会话在 CUDA/CPU 上跑 40 步小语料过拟合测试，Loss 明显下降，时间机器快照权重张量可切片读取。
2. **`backend/tests/test_interp.py`**：
   - 验证 Logit Lens 末层 Top-1 与真实前向完全一致；
   - 验证 DLA 全部贡献项之和与 `actual_logit` 误差 `< 1e-3`；
   - 验证 Activation Patching 当 Clean==Corrupted 时影响为 0，不同输入时返回正确维度矩阵；
   - 验证 Precision Compare 在 `fp16/bf16/int8` 下返回有限数值且误差结构合理。
