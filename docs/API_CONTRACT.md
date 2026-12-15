# GlassBox AI — 前后端接口与二进制协议契约 (API_CONTRACT.md)

> 本文档定义后端 FastAPI 与前端 TypeScript 之间所有 API 路径、JSON 结构与二进制切片格式。Phase 1 实现核心端点，后续阶段按约定扩展。

## 1. 基础约定
- **默认后端地址**：`http://127.0.0.1:8000`
- **API 前缀**：`/api`
- **编码与数值安全**：
  - 所有 JSON 响应严禁包含非法 `NaN` / `Infinity` / `-Infinity` 字面量。
  - 若标量值非有限数，JSON 字段中数值记为 `null`，并附带 `"special": "-inf" | "+inf" | "nan"`（或在 `FormattedScalar` 对象中 `{ "value": number | null, "special": "-inf" | "+inf" | "nan" | null }`）。
  - 二进制端点返回原始小端 IEEE 754 `float32` 字节流（`<f4`），原生保留 `-Infinity` / `Infinity` / `NaN`。

---

## 2. 核心数据类型 (JSON Schema 约定)

### 2.1 `TensorStats`
```json
{
  "numel": 12288,
  "finite_count": 12288,
  "neg_inf_count": 0,
  "pos_inf_count": 0,
  "nan_count": 0,
  "min": -2.4132,
  "max": 2.8914,
  "mean": 0.0012,
  "std": 0.5123,
  "l1_norm": 4812.5,
  "l2_norm": 56.78,
  "abs_max": 2.8914,
  "zero_ratio": 0.0001,
  "quantiles": {
    "p01": -1.21,
    "p05": -0.84,
    "p25": -0.34,
    "p50": 0.00,
    "p75": 0.35,
    "p95": 0.85,
    "p99": 1.24
  },
  "histogram": {
    "bin_edges": [-2.41, "... 65 floats ..."],
    "counts": [1, "... 64 ints ..."]
  },
  "top_pos": [{ "index": [2, 41], "value": 2.8914 }],
  "top_neg": [{ "index": [0, 118], "value": -2.4132 }]
}
```

### 2.2 `TensorRef`（张量元数据引用）
```json
{
  "tensor_id": "tr_001:op_014:out",
  "name": "layer0.self_attn.q_proj.out",
  "role": "activation",
  "shape": [3, 64],
  "axis_names": ["token", "hidden"],
  "dtype": "float32",
  "stats": { "...TensorStats..." }
}
```
- `role` 取值：`"input" | "activation" | "parameter" | "buffer" | "mask" | "logits" | "probs" | "gradient"`
- 算子的 `params[].tensor_id` 引用本次追踪使用的权重，可按该 ID 读取训练写回前的历史数值。模型参数目录返回当前权重的独立 ID，后续读取可反映最新的训练更新。

### 2.3 `DeltaSummary`（算子前后变化摘要）
当算子存在同形状主输入与主输出（如 RMSNorm、RoPE、Residual Add、SiLU、SwiGLU Mul、Softmax 等）时自动计算：
```json
{
  "comparable": true,
  "input_tensor_id": "tr_001:op_002:out",
  "output_tensor_id": "tr_001:op_006:out",
  "delta_tensor_id": "tr_001:op_006:delta",
  "l2_diff": 4.213,
  "mean_abs_diff": 0.184,
  "max_abs_diff": 1.422,
  "cosine_similarity": 0.8732,
  "norm_ratio": 1.124,
  "top_changed": [
    { "index": [2, 17], "before": 0.123, "after": 1.545, "delta": 1.422 }
  ]
}
```
若输入与输出形状不同（如投影矩阵乘法 `[T, D] -> [T, D_ff]`），则 `"comparable": false`，其余统计字段为 `null`。

### 2.4 `OpRecord`（单个原子微算子记录）
```json
{
  "op_index": 12,
  "op_id": "op_012",
  "op_type": "attn.q_proj",
  "display_name": "查询投影 (Q Projection)",
  "category": "matmul",
  "layer_idx": 0,
  "block": "self_attn",
  "parent_group": "layer_0.self_attn",
  "formula_latex": "Q = X W_Q^\\top",
  "zh_explain": "将归一化后的词元向量乘以查询权重矩阵 W_Q，生成每个词元用来「发问找线索」的查询向量。",
  "source_ref": {
    "file": "reference/minimind/model_minimind.py",
    "start_line": 113,
    "end_line": 113
  },
  "inputs": [
    { "slot": "x", "tensor_id": "tr_001:op_006:out" }
  ],
  "params": [
    { "slot": "weight", "param_name": "model.layers.0.self_attn.q_proj.weight", "tensor_id": "model_xxx:param:model.layers.0.self_attn.q_proj.weight" }
  ],
  "outputs": [
    { "slot": "out", "tensor_id": "tr_001:op_012:out" }
  ],
  "attributes": {
    "in_features": 64,
    "out_features": 64
  },
  "delta": { "...DeltaSummary..." },
  "supports_provenance": true,
  "duration_ms": 0.18
}
```

---

教学字段 `formula_latex` 和 `zh_explain` 描述本条记录实际执行的分支。键值头一一对应时按恒等映射展示，专家合并权重取决于入选数量和归一化设置，贪心模式会跳过温度与候选筛选，重复惩罚仍按参数生效。旧记录可能只含通用形式。训练反传记录同样按模块提供公式和说明。客户端以 `op_type`、输入输出绑定和原始坐标识别运算，公式及文字仅用于讲解。

## 3. REST & Binary 端点规范 (Phase 1 必需实现)

### 3.1 健康检查与硬件信息
- **`GET /api/health`**
  返回：
  ```json
  {
    "status": "ok",
    "version": "0.1.0",
    "python_version": "3.12.10",
    "torch_version": "2.11.0+cu128",
    "cuda_available": true,
    "gpu_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
    "vram_total_mb": 12227,
    "active_models": 1,
    "cached_traces": 0
  }
  ```

### 3.2 模型管理与参数树
- **`GET /api/models/presets`**
  返回内置模型预设清单（含估算参数量、激活参数量、推荐用途）：
  - `minimind-micro` (`hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, intermediate_size=64, use_moe=false`)
  - `minimind-micro-moe` (`hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, intermediate_size=64, use_moe=true, num_experts=4, num_experts_per_tok=2`)
  - `minimind-lab` (`hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, use_moe=false`)
  - `minimind2-small` (`hidden_size=512, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2, intermediate_size=1408, use_moe=false`)
  - `minimind-3` (`hidden_size=768, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4, use_moe=false`)
  - `minimind-3-moe` (`hidden_size=768, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4, use_moe=true, num_experts=4, num_experts_per_tok=1`)

- **`GET /api/models`** — 列出当前已加载到内存/显存的模型实例。
  模型摘要另附 `weight_origin`（`random` 随机初始化或 `checkpoint` 载入权重）、`training_steps`（本实例在程序内实际写回的优化器步数）及 `trained_corpus`（最近一次连续训练使用的语料名称，未训练或仅单步更新时可为 `null`）。副本预览不计步；检查点载入前的训练历史未知。前向追踪在计算时冻结这些字段，读取历史追踪时返回当时的状态。旧记录可缺省或为 null。重名实例在加载时自动追加 `#2`、`#3` 区分，连续训练自动新建的模型命名为 `<preset> · 训练（<语料名>）`。
- **`POST /api/models/load`**
  请求体：
  ```json
  {
    "preset": "minimind-micro",
    "config_overrides": {},
    "seed": 42,
    "device": "auto",
    "checkpoint_path": null,
    "name": "MiniMind-Micro (seed=42)"
  }
  ```
  返回：`ModelSummary`（含 `model_id`, `name`, `device`, `config`, `total_params`, `active_params`, `param_count_breakdown`）。

- **`GET /api/models/{model_id}/parameters`**
  返回完整 `state_dict` 参数树列表，每项包含：
  `param_name`, `tensor_id`, `shape`, `axis_names`, `dtype`, `numel`, `layer_idx`, `module_group`, `tied_to`, `stats`（懒计算或快速计算统计）。

- **`GET /api/source`**
  查询参数：`file=reference/minimind/model_minimind.py&start_line=1&end_line=293`
  返回带行号的源码文本，供前端在每步算子卡片中联动高亮显示。

### 3.3 分词与完整前向微操作追踪
- **`POST /api/tokenize`**
  请求体：`{ "text": "我爱数学", "add_bos": false, "trace_merges": true }`
  返回：token 列表（`id`, `token`, `display`, `utf8_bytes`, `byte_length`）以及逐步 BPE 合并步骤。

- **`POST /api/traces/forward`**
  请求体：
  ```json
  {
    "model_id": "mdl_xxx",
    "text": "我爱数学",
    "add_bos": false,
    "sampling": {
      "temperature": 0.85,
      "top_k": 50,
      "top_p": 0.85,
      "repetition_penalty": 1.0,
      "do_sample": true,
      "seed": 42
    }
  }
  ```
  返回 `TraceSummary`：
  - `trace_id`, `model_id`, `text`, `tokens`（含 id、文本、字节）
  - `total_ops`, `ops`（完整 `OpRecord[]` 列表，按执行顺序编号 `0..N-1`）
  - `tensors`（`Record<tensor_id, TensorRef>` 轻量元数据索引，不含原始大数组）
  - `next_token`（采样预测的下一个 token、概率与 Top-20 候选列表）
  - `timing_ms`

- **`GET /api/traces/{trace_id}`** — 获取缓存的 `TraceSummary`。
- **`GET /api/traces/{trace_id}/trajectory`**
  查询参数：`token_idx=0&dims=0,1,2,3`（可选 `stage=residual` 或 `all_hidden`）
  返回指定词元在每一层、每一个残差流检查点的精确向量值轨迹与 L2 范数变化。

### 3.4 标量级单格溯源计算 (Cell Provenance Microscope)
- **`POST /api/traces/{trace_id}/ops/{op_id}/provenance`**
  请求体：
  ```json
  {
    "output_coord": [2, 15],
    "top_k_contributors": 32
  }
  ```
  按算子类型返回精确标量拆解对象 `ProvenanceResult`（确保前端可用真实数字渲染完整算式和贡献瀑布图）：
  - `kind: "matmul"`（适用于 `q/k/v/o_proj`, `gate/up/down_proj`, `moe.router_logits`, `lm_head.proj`, `attn.qk_matmul`, `attn.pv_matmul`）：
    - `output_coord`, `output_value`, `formula_substituted`
    - `k_len`, `a_label`, `b_label`, `a_values`（完整 K 维或按需切片）, `b_values`, `products`（`a[k]*b[k]`）, `cumsum`
    - `top_positive`（按正贡献降序）, `top_negative`（按负贡献降序）
    - `reconstructed_sum`, `numerical_error`（验证 `|reconstructed_sum - output_value| < 1e-4`）
  - `kind: "rmsnorm"`（适用于 `rmsnorm.*` 任意步骤，直接给出该 token 位置与维度 `d` 的全 5 步拆解）：
    - `token_idx`, `dim_idx`, `x_val`, `x_sq`, `mean_sq`, `eps`, `rms`, `rsqrt`, `x_norm`, `gamma`, `y_val`, `all_x_sq_top_contributors`
  - `kind: "rope"`（适用于 `attn.rope_q`, `attn.rope_k`）：
    - `head_idx`, `token_idx`, `pair_idx`, `dim_a`, `dim_b`, `x_a`, `x_b`, `theta`, `angle`, `cos`, `sin`, `out_a`, `out_b`
  - `kind: "softmax"`（适用于 `attn.softmax_prob`, `moe.router_softmax`, `sampling.final_probs`）：
    - `row_coord`, `col_idx`, `raw_score`, `row_max`, `shifted`, `exp_val`, `sum_exp`, `prob`, `row_top_entries`
  - `kind: "elementwise"`（适用于 `residual.add_*`, `ffn.sigmoid`, `ffn.silu`, `ffn.swiglu_mul`, `attn.qk_scale`, `attn.causal_mask`）：
    - `coord`, `lhs_value`, `rhs_value`, `scalar_const`, `output_value`, `formula_substituted`
  - `kind: "lookup"`（适用于 `embed_lookup`）：
    - `token_idx`, `token_id`, `token_text`, `dim_idx`, `weight_row_index`, `output_value`
  - `kind: "moe_route"`（适用于 `moe.topk_select`, `moe.weighted_combine`）：
    - `token_idx`, `dim_idx`, `expert_logits`, `expert_probs`, `selected_experts`, `selected_weights`, `expert_outputs_at_dim`, `combined_value`

### 3.5 高性能二进制张量切片与精确查询 API
- **`GET /api/tensors/{tensor_id}/meta`** — 获取 `TensorRef` 元数据。
- **`GET /api/tensors/{tensor_id}/slice`**
  查询参数：
  - `fixed_axes`: 可选，JSON 或逗号语法固定高维坐标，如 3D 张量 `[H, T, Dh]` 传 `fixed_axes=0` 固定 `head=0` 得到 2D `[T, Dh]`（高维张量可传多个固定轴，使剩余恰好 1D 或 2D）
  - `row_start=0&row_end=256&col_start=0&col_end=256`（省略则默认整块，安全上限由单次最大元素数如 `2_097_152` 保护，支持前端分块拼装）
  - `downsample=1`（可选，大矩阵缩略览图步长/块均值降采样，默认 `1` 表示 100% 原始无损）
  - `format=binary`（默认 `binary`，也可传 `json` 方便小切片调试）
  响应（`format=binary`）：
  - `Content-Type: application/octet-stream`
  - Body：连续小端 `float32` 字节流（行主序）
  - Headers：
    - `X-Tensor-Id`
    - `X-Tensor-Shape`: e.g. `6400,768`
    - `X-Slice-Shape`: e.g. `256,256`
    - `X-Slice-Offsets`: e.g. `0,0`
    - `X-Tensor-Dtype`: `float32`
    - `X-Min-Finite`, `X-Max-Finite`

- **`GET /api/tensors/{tensor_id}/value`**
  查询参数：`coord=0,2,15`
  快速单点查询精确浮点数（含 `special` 标记）。

- **`POST /api/tensors/diff`**
  请求体：`{ "tensor_a_id": "...", "tensor_b_id": "..." }`
  动态计算并缓存 `B - A` 差值张量，返回 `DeltaSummary` 与新 `delta_tensor_id`（可直接喂给热力图与数值表）。

---

## 4. 后续阶段预留契约概要（供架构对齐）
- **Phase 4 (`params_api` & `surgery_api`)**:
  - `GET /api/models/{model_id}/parameters/{param_name}/svd`
  - `GET /api/models/{model_id}/embeddings/neighbors?token_id=463&top_k=20`
  - `POST /api/surgery/run`（接受 `weight_edits[]`, `activation_edits[]`, `ablations[]`，返回 `baseline_trace_id`, `edited_trace_id`, `layer_diffs[]`, `logit_diff`）
- **Phase 6 (`training_api`)**:
  - `POST /api/traces/backward`（输入文本+目标，返回完整反向微算子梯度磁带 + AdamW 六元组预览）
    - `backward_ops[]` 可附带 `forward_input_tensor_id`、`forward_output_tensor_id`。两者分别引用同一次训练中该模块的主输入和主输出，在更新之前冻结。词嵌入的输入是离散词元编号，交叉熵节点的输入是完整 logits，输出是交叉熵标量。
    - `adamw_params[]` 的旧权重、裁剪后梯度、一阶矩、二阶矩、权重差值和新权重来自同一 `backward_id`。默认在模型副本上执行一步 AdamW，`apply_update=true` 将结果写回当前模型。
  - `POST /api/training/sessions/{session_id}/control`（`action: "start" | "pause" | "stop"`；对已 `completed`/`stopped` 会话执行 `pause`/`stop` 幂等返回当前摘要，避免训练极快完成时产生 422 竞态）
  - `WS /api/ws/train/{session_id}`（实时推送每步 loss/lr/grad_norm/续写样例/快照索引）
- **Phase 7 (`interp_api`)**:
  - `POST /api/interp/logit-lens`
  - `POST /api/interp/dla`
  - `POST /api/interp/activation-patching`（响应含 `target_token`、`contrast_token` 与 `contrast_token_id`，确保干扰词元同时提供解码文本与词元 ID）
  - `POST /api/interp/precision-compare`
