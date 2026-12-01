# Wave 1B 规格书：后端参数解剖室与手术台干预引擎 (Phase 4 Backend)

> **并发边界声明**：本任务只允许新增/编辑以下文件：
> - `backend/app/schemas/surgery.py`
> - `backend/app/tracer/param_analysis.py`
> - `backend/app/tracer/surgery.py`
> - `backend/app/api/params_api.py`
> - `backend/app/api/surgery_api.py`
> - `backend/tests/test_params_surgery.py`
>
> **严禁修改任何其他已有文件**（`main.py` 已通过 `OPTIONAL_ROUTERS` 自动挂载 `params_api` 与 `surgery_api`，`Runtime` 已提供 `publish_trace`/`publish_vault`/`vault_for`）。

请先阅读：`AGENTS.md`、`docs/API_CONTRACT.md`、`backend/app/main.py`、`backend/app/api/runtime.py`、`backend/app/models/registry.py`、`backend/app/tracer/minimind_tracer.py`、`backend/app/tracer/vault.py`。

## 1. 参数深度解剖 API (`params_api.py` + `param_analysis.py`)

1. **`GET /api/models/{model_id}/parameters/{param_name:path}/svd`**
   - 查询参数：`max_rank: int = 64`
   - 对 2D 权重矩阵计算奇异值分解（大矩阵用截断 SVD / `torch.linalg.svdvals` 在模型设备或 CPU float32 计算）：
   - 返回 JSON（全有限值安全）：
     - `param_name`, `shape`, `rank_total`（`min(M, N)`）, `singular_values`（前 `max_rank` 个降序）, `cumulative_energy`（累计能量占比 $\sum_{i \le k} \sigma_i^2 / \sum \sigma_j^2$）, `effective_rank`（Shannon 谱熵有效秩 $\exp(-\sum p_i \log p_i)$）, `spectral_norm`（$\sigma_1$）, `frobenius_norm`, `condition_number`（$\sigma_1 / \max(\sigma_{min}, 10^{-12})$）
     - `row_norms`（每行 L2 范数统计 + 最多前 512 项或均匀采样曲线）, `col_norms`（每列 L2 范数统计 + 曲线）。
   - 若参数为 1D（如 RMSNorm weight），优雅返回 `is_1d: true`、`values_preview` 及基本统计（不报错）。

2. **`GET /api/models/{model_id}/embeddings/neighbors`**
   - 查询参数：`token_id: int | None = None`, `text: str | None = None`, `top_k: int = Query(20, ge=1, le=100)`
   - 从 `model.embed_tokens.weight` 计算指定词元向量（若传 `text` 则取编码后的第一个词元）与整个词表的余弦相似度与欧氏距离，返回 Top-K 最相似词元及 Top-5 最不相似（最远）词元（每项含 `token_id`, `token`, `display`, `cosine_similarity`, `l2_distance`, `norm`）。

3. **`GET /api/traces/{trace_id}/param-usage/{param_name:path}`**
   - 反向查询在 `trace_id` 中所有使用该参数（或与之共享/tied 的参数）的 `OpRecord` 摘要列表（`op_id`, `op_index`, `op_type`, `display_name`, `layer_idx`, `block`, `output_tensor_id`）。

## 2. 手术台实时干预与双轨 Diff 引擎 (`surgery_api.py` + `surgery.py` + `schemas/surgery.py`)

- **`POST /api/surgery/run`**
  请求体 `SurgeryRequest`：
  ```json
  {
    "model_id": "mdl_xxx",
    "text": "我爱数学",
    "add_bos": false,
    "sampling": { "temperature": 0.85, "top_k": 50, "top_p": 0.85, "repetition_penalty": 1.0, "do_sample": false, "seed": 42 },
    "baseline_trace_id": null,
    "weight_edits": [
      { "param_name": "model.layers.0.self_attn.q_proj.weight", "coord": [0, 0], "mode": "set", "value": 0.5 }
    ],
    "activation_edits": [
      { "op_type": "residual.add_attn", "layer_idx": 0, "coord": [2, 5], "mode": "scale", "value": 0.0 }
    ],
    "ablations": [
      { "kind": "head", "layer_idx": 0, "head_idx": 1 },
      { "kind": "mlp", "layer_idx": 1 },
      { "kind": "attn", "layer_idx": 0 },
      { "kind": "layer", "layer_idx": 1 },
      { "kind": "expert", "layer_idx": 0, "expert_idx": 2 }
    ]
  }
  ```
  - **非破坏性保证**：严禁污染原 `model_id` 的真实权重！对 `weight_edits` 在局部临时副本（`copy.deepcopy` 或恢复上下文管理器，确保多线程安全）上运行；对 `activation_edits` 与 `ablations` 通过手术钩子/追踪器扩展实现（注意：若 `activation_edits` 的 `coord` 为 `null`，则作用于整个输出张量；`mode` 支持 `"set" | "add" | "scale"`）。
  - 运行基线前向追踪（若提供合法 `baseline_trace_id` 且同模型同文本可直接复用）与手术干预前向追踪，将两者都发布到 `Runtime`（前端可直接在任何工作台打开 `edited_trace_id` 检查任意张量！）。
  - 计算并返回 `SurgeryResult`：
    - `baseline_trace_id`, `edited_trace_id`, `applied_edits_summary`
    - `layer_diffs`: 按每个检查点（Embedding、每层 Attention 后、每层 MLP 后、Final Norm、LM Head）计算的 `DeltaSummary`（含 `delta_tensor_id`，已发布到 `Runtime` 可直接切片画热力图！）
    - `logit_diff`: 末词元 Logits 的 `DeltaSummary` + Top-15 概率上升最多和下降最多的词元对比（含 `token_id`, `display`, `baseline_prob`, `edited_prob`, `prob_delta`, `baseline_logit`, `edited_logit`, `logit_delta`）
    - `baseline_top_tokens` 与 `edited_top_tokens`（各 Top-10）。

## 3. 验收测试 (`backend/tests/test_params_surgery.py`)
使用 `.venv/Scripts/python.exe -m pytest backend/tests/test_params_surgery.py -v` 全部通过，覆盖：
1. 2D 权重 SVD 奇异值与 `np.linalg.svd` 严格一致；有效秩和累计能量在合法范围；1D RMSNorm 权重不报错。
2. 词嵌入近邻检索返回自身（余弦相似度 ≈ 1.0）及按相似度降序的合法词元。
3. 参数反向查询准确找到对应算子（含 tied `embed_tokens`/`lm_head`）。
4. 手术台非破坏性验证：修改单个权重运行手术后，原模型权重 100% 未改变；手术后 `edited_trace` 与 `baseline_trace` 在目标层及下游产生精确差值，而上游层差值为 0！
5. 覆盖 `head`、`attn`、`mlp`、`layer`、`expert`（MoE）消融以及 `activation_edits`（set/add/scale）与 `delta_tensor_id` 二进制切片可读取验证。
