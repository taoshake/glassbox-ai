# Phase 1 规格书：后端核心 — 原子级微算子追踪引擎与二进制张量仓库

> **给实现者（Codex）的权威任务书**。请完整阅读 `AGENTS.md`、`docs/ARCHITECTURE.md`、`docs/API_CONTRACT.md` 和 `reference/minimind/model_minimind.py` 后开始实现。

## 1. 本阶段目标与边界
本阶段只构建 `backend/`（Python 3.12 + PyTorch + FastAPI）及其完整 `pytest` 测试套件。**不要修改 `docs/` 或 `reference/`，也不要改动 `frontend/`。**

完成本阶段后，系统必须具备：
1. **严格等价的 MiniMind PyTorch 模型库**（支持 Dense、GQA、q_norm/k_norm、RoPE 含 YaRN、SwiGLU、MoE top-k 含 straight-through 与 aux_loss、tie_word_embeddings、KV-Cache）。
2. **真实 MiniMind ByteLevel BPE 分词器封装**（基于 `reference/minimind/tokenizer.json` 与 `tokenizer_config.json`，支持 `encode/decode` 与逐步 BPE 合并过程 `trace_merges`；校验 `"我爱数学"` 编码为 `[463, 2043, 2977]`）。
3. **`InstrumentedMiniMind` 原子级微算子追踪器**：执行一次真实前向传播，完整捕获从词元嵌入到最终采样的每一个原子微算子（每层 30+ 步），输出严格对齐 `docs/API_CONTRACT.md` 的 `OpRecord` 列表与全部无损 `float32` 张量。
4. **`TensorVault` 张量仓库**：支持参数张量零冗余引用 + 中间激活张量 LRU 缓存、完整统计摘要（含 64 桶直方图、分位数、Top 极值、NaN/Inf 安全处理）、任意高维固定轴后的 1D/2D 原始二进制 `Float32Array` 切片与动态张量 Diff。
5. **按需标量级单格溯源引擎 (`provenance.py`)**：对 MatMul、RMSNorm、RoPE、Softmax、Elementwise、Embedding Lookup、MoE Route 任意输出坐标，实时精确还原逐项公式计算与贡献排序，重构求和误差 $< 10^{-4}$。
6. **完整 FastAPI 应用**：实现 `docs/API_CONTRACT.md` 第 3 节列出的全部 REST + Binary 端点。

## 2. 必须实现的微算子清单（每层严格按执行顺序）

### 全局前置
1. `embed_lookup` (`block="embedding"`, `category="lookup"`): `[T] -> [T, D]`，关联参数 `model.embed_tokens.weight`。

### 每层 `l = 0 .. L-1`
**A. `input_layernorm` (`block="input_layernorm"`)**
2. `rmsnorm.pow2`: $x^2$ `[T, D]`
3. `rmsnorm.mean`: $\text{mean}(x^2)$ `[T, 1]`
4. `rmsnorm.rsqrt`: $(\text{mean}(x^2) + \epsilon)^{-1/2}$ `[T, 1]`
5. `rmsnorm.normalize`: $\hat{x} = x \cdot \text{rsqrt}$ `[T, D]`
6. `rmsnorm.scale`: $y = \hat{x} \cdot \gamma$ `[T, D]`，关联参数 `model.layers.{l}.input_layernorm.weight`

**B. `self_attn` (`block="self_attn"`)**
7. `attn.q_proj`: `[T, D] @ [H*Dh, D]^T -> [T, H*Dh]`，参数 `q_proj.weight`
8. `attn.k_proj`: `[T, D] @ [Hkv*Dh, D]^T -> [T, Hkv*Dh]`，参数 `k_proj.weight`
9. `attn.v_proj`: `[T, D] @ [Hkv*Dh, D]^T -> [T, Hkv*Dh]`，参数 `v_proj.weight`
10. `attn.q_norm`: per-head RMSNorm `[H, T, Dh]`（输入为 reshape+transpose 后的 `[H, T, Dh]`，参数 `q_norm.weight`，attributes 记录 `eps`）
11. `attn.k_norm`: per-head RMSNorm `[Hkv, T, Dh]`（参数 `k_norm.weight`）
12. `attn.rope_freqs`: 位置编码 `cos` `[T, Dh]`（同时把 `sin` `[T, Dh]` 作为第二输出槽 `slot="sin"`！）
13. `attn.rope_q`: RoPE 旋转后的 Q `[H, T, Dh]`（严格对齐 `rotate_half` 前后半段配对）
14. `attn.rope_k`: RoPE 旋转后的 K `[Hkv, T, Dh]`
15. `attn.gqa_repeat_k`: GQA 键值头复制 `[H, T, Dh]`（`attributes.n_rep`）
16. `attn.gqa_repeat_v`: GQA 值头复制 `[H, T, Dh]`
17. `attn.qk_matmul`: 原始点积 $Q K^T$ `[H, T, T]`
18. `attn.qk_scale`: 缩放除以 $\sqrt{d_h}$ `[H, T, T]`
19. `attn.causal_mask`: 上三角加 $-\infty$ `[H, T, T]`
20. `attn.softmax_max`: 行最大值 `[H, T, 1]`
21. `attn.softmax_exp`: $\exp(S_{masked} - m)$ `[H, T, T]`
22. `attn.softmax_prob`: 归一化注意力权重 $P$ `[H, T, T]`
23. `attn.pv_matmul`: 加权求和 $P V$ `[H, T, Dh]`
24. `attn.concat_heads`: 合并多头 `[T, H*Dh]`
25. `attn.o_proj`: 输出投影 `[T, D]`，参数 `o_proj.weight`

**C. `residual_1` (`block="residual_1"`)**
26. `residual.add_attn`: $h_{mid} = h_{in} + O$ `[T, D]`

**D. `post_attention_layernorm` (`block="post_attention_layernorm"`)**
27–31. 同 `input_layernorm` 完整 5 步（`pow2`, `mean`, `rsqrt`, `normalize`, `scale`），参数 `post_attention_layernorm.weight`

**E. `mlp` (`use_moe=False`)**
32. `ffn.gate_proj`: `[T, D_ff]`，参数 `gate_proj.weight`
33. `ffn.sigmoid`: $\sigma(G)$ `[T, D_ff]`
34. `ffn.silu`: $G \cdot \sigma(G)$ `[T, D_ff]`
35. `ffn.up_proj`: `[T, D_ff]`，参数 `up_proj.weight`
36. `ffn.swiglu_mul`: $\text{SiLU}(G) \odot U$ `[T, D_ff]`
37. `ffn.down_proj`: `[T, D]`，参数 `down_proj.weight`

**E'. `mlp_moe` (`use_moe=True`)**
- `moe.router_logits`: `[T, E]`，参数 `mlp.gate.weight`
- `moe.router_softmax`: `[T, E]`
- `moe.topk_select`: 输出 `slot="weights"` `[T, K]` 与 `slot="indices"` `[T, K]`（float32 索引或同步记在 attributes，注意与 `model_minimind.py` 的 `norm_topk_prob` 及 `k=1` 权重恒 1.0 逻辑严格一致！）
- 对每个被激活的专家 `e`：依次记录该专家的 `moe.expert.gate_proj`, `moe.expert.sigmoid`, `moe.expert.silu`, `moe.expert.up_proj`, `moe.expert.swiglu_mul`, `moe.expert.down_proj`（`attributes.expert_idx = e`, `attributes.routed_tokens = [...]`）
- `moe.weighted_combine`: 合并输出 `[T, D]`（`attributes.aux_loss`）

**F. `residual_2` (`block="residual_2"`)**
38. `residual.add_mlp`: $h_{out} = h_{mid} + Y$ `[T, D]`

### 全局后置
- **Final RMSNorm** (`block="final_norm"`): 完整 5 步，参数 `model.norm.weight`
- **LM Head** (`block="lm_head"`): `lm_head.proj` `[T, V]`，参数 `lm_head.weight`
- **Sampling** (`block="sampling"`, 针对最后一个词元位置 `T-1`，严格遵循 `model_minimind.py` 第 273–283 行顺序 `temperature -> repetition_penalty -> top_k -> top_p -> softmax`!):
  - `sampling.raw_probs`: `[V]`
  - `sampling.temperature`: `[V]`
  - `sampling.repetition_penalty`: `[V]`
  - `sampling.top_k`: `[V]`
  - `sampling.top_p`: `[V]`
  - `sampling.final_probs`: `[V]`（attributes 记录 `sampled_token_id`, `sampled_token_text`, `sampled_prob`, `top_candidates`）

> 注意：追踪器必须始终走显式注意力数学路径（不使用融合 `F.scaled_dot_product_attention` 黑盒），同时确保数值结果与参考模型（`flash_attn=False` 与 `flash_attn=True`）严格一致！

## 3. 设备与性能细节
- 在 `config.py` 中禁用 TF32：`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`，避免 RTX 5070 Ti 上 TF32 造成 `1e-3` 级别舍入偏差导致单格点积核对不严密。
- `device="auto"` 时优先使用 `cuda`（若可用），否则回退 `cpu`。
- `TensorVault` 缓存张量统一转 `.detach().to("cpu", dtype=torch.float32).contiguous().numpy()`，并对单个参数张量直接从模型 `state_dict` 按需缓存 float32 numpy 视图，确保 64M 模型也能瞬时加载和切片。
- 所有 `OpRecord` 都必须填写通俗中文 `zh_explain`、标准 `formula_latex` 和准确指向 `reference/minimind/model_minimind.py` 的 `source_ref` 行号。

## 4. 验收测试要求（必须全部通过）
在 `backend/tests/` 下编写并运行通过以下 4 个测试文件：
1. **`test_minimind_parity.py`**：
   - 验证 Dense (`minimind-micro`, `minimind-lab`)、GQA (`kv_heads < heads`)、MoE (`k=1` 与 `k=2`, `norm_topk_prob=True/False`)、YaRN (`inference_rope_scaling=True`)、tie/untie embeddings 下，`InstrumentedMiniMind` 的最终 `logits` 与官方 `reference/minimind/model_minimind.py` 完全一致（`max_abs_diff < 1e-4`，CPU/CUDA 均测）。
   - 验证参数量计数与预设标称值一致（`minimind-3` 应精确等于 `63,912,192`，`minimind-3-moe` 应精确等于 `198,416,640` / 激活 `63,936,768`）。
   - 验证分词器：`"我爱数学"` 编码不含特殊 token 为 `[463, 2043, 2977]`；中英文/emoji/换行 `decode(encode(x)) == x`；`trace_merges` 最终结果与 `encode` 一致。
2. **`test_tracer_ops.py`**：
   - 验证 Dense 和 MoE 一次前向产生的全部微算子顺序、数量、张量形状、`axis_names`、非空中文说明与有效源码行号。
   - 验证含 `-inf` 的 `attn.causal_mask`、`sampling.top_k`、`sampling.top_p` 张量在 JSON 序列化时严格合法（`json.dumps(..., allow_nan=False)` 不抛错！）且 `neg_inf_count > 0`。
   - 验证 `DeltaSummary` 在同形状算子上正确计算 `l2_diff`、`cosine_similarity` 和 `delta_tensor_id`。
3. **`test_provenance.py`**：
   - 覆盖并校验全部 7 类溯源计算器：`matmul`（含 `q_proj`, `qk_matmul`, `pv_matmul`, `down_proj`, `lm_head.proj`）、`rmsnorm`、`rope`、`softmax`、`elementwise`、`lookup`、`moe_route`。
   - 对每一类，校验溯源重构出的值与真实张量中该坐标的值误差 $< 10^{-4}$！
4. **`test_api_binary.py`**：
   - 用 FastAPI `TestClient` 端到端测试 `/api/health`, `/api/models/presets`, `/api/models/load`, `/api/models/{id}/parameters`, `/api/tokenize`, `/api/traces/forward`, `/api/traces/{id}/trajectory`, `/api/traces/{id}/ops/{op_id}/provenance`, `/api/tensors/{id}/slice`（验证 `format=binary` 解码出的 `np.frombuffer(..., dtype='<f4')` 与后端原张量完全按位相等！含 2D 切片、3D `fixed_axes` 切片、含 `-inf` 切片）, `/api/tensors/diff`, `/api/source`。
