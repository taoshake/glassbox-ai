"""Record one uncached MiniMind inference, retaining the operands of every step."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from uuid import uuid4

import torch
import torch.nn.functional as F

from ..models.minimind_ref import precompute_freqs_cis
from ..models.registry import register_parameters
from ..models.tokenizer_wrap import Tokenizer
from .ops_catalog import recorded_operation
from .vault import TensorVault


@lru_cache(maxsize=1)
def _tokenizer():
    return Tokenizer()


def _candidate_token(tokenizer, token_id):
    if tokenizer.backend.id_to_token(token_id) is None:
        # A custom LM head may be wider than the bundled vocabulary.
        return {"id": token_id, "token": None, "display": f"分词表未收录的词元（{token_id}）",
                "utf8_bytes": None, "byte_length": None, "in_tokenizer_vocab": False}
    return tokenizer.describe(token_id)


@dataclass
class _Value:
    tensor_id: str
    data: torch.Tensor
    axes: tuple[str, ...]
    source_id: str | None = None


class _Recording:
    def __init__(self, model, vault, model_id):
        self.model = model
        self.model_id = model_id
        self.vault = vault
        self.trace_id = f"tr_{uuid4().hex}"
        self.layer = None
        self.block = "embedding"
        self.do_sample = True
        self.ops = []
        self.refs = {}
        self.started = self.step_started = perf_counter()

    @property
    def group(self):
        if self.layer is None:
            return self.block
        return f"layer_{self.layer}.{self.block}"

    def save(self, key, tensor, axes, role, name):
        tensor_id = f"{self.trace_id}:{key}"
        self.vault.add(tensor_id, tensor, name, axes, role)
        self.refs[tensor_id] = self.vault.meta(tensor_id)
        return _Value(tensor_id, tensor, tuple(axes))

    def view(self, source, data, axes, label):
        """Keep the actual reshaped or gathered operand and its upstream identity."""
        started = perf_counter()
        value = self.save(
            f"op_{len(self.ops):03d}:in_{label}", data, axes, "input", f"{self.group}.{label}",
        )
        self.step_started += perf_counter() - started
        value.source_id = source.tensor_id
        return value

    def emit(self, kind, inputs, outputs, axes, *, role="activation", weight=None, attrs=None):
        op_id = f"op_{len(self.ops):03d}"
        device = next(iter(outputs.values())).device
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        # End the measurement before transporting tensors or building CPU statistics.
        elapsed = (perf_counter() - self.step_started) * 1000
        values = {}
        for slot, tensor in outputs.items():
            values[slot] = self.save(
                f"{op_id}:{slot}", tensor, axes, role, f"{self.group}.{kind}.{slot}",
            )
        first_input = next(iter(inputs.values()), None)
        output_id = next(iter(values.values())).tensor_id
        delta = self.vault.delta(
            first_input.tensor_id if first_input else None, output_id, f"{self.trace_id}:{op_id}:delta",
        )
        if delta["comparable"]:
            delta_id = delta["delta_tensor_id"]
            self.refs[delta_id] = self.vault.meta(delta_id)
        params = []
        if weight:
            param_id = self.vault.bind_parameter_snapshot(
                f"{self.model_id}:param:{weight}", f"{self.trace_id}:param:{weight}",
            )
            self.refs[param_id] = self.vault.meta(param_id, include_stats=False)
            params.append({"slot": "weight", "param_name": weight, "tensor_id": param_id})
        slots = []
        for slot, value in inputs.items():
            ref = {"slot": slot, "tensor_id": value.tensor_id}
            if value.source_id:
                ref["source_tensor_id"] = value.source_id
            slots.append(ref)
        lesson = recorded_operation(kind, attrs, do_sample=self.do_sample, vocab_size=self.model.config.vocab_size)
        self.ops.append({
            "op_index": len(self.ops), "op_id": op_id, "op_type": kind,
            **lesson.metadata(), "layer_idx": self.layer, "block": self.block,
            "parent_group": self.group, "inputs": slots, "params": params,
            "outputs": [{"slot": slot, "tensor_id": value.tensor_id} for slot, value in values.items()],
            "attributes": attrs or {}, "delta": delta, "duration_ms": elapsed,
        })
        self.step_started = perf_counter()
        return values

    def op(self, kind, inputs, tensor, axes=None, **options):
        if axes is None:
            axes = next(iter(inputs.values())).axes
        return self.emit(kind, inputs, {"out": tensor}, axes, **options)["out"]

    def norm(self, x, mod, path):
        attrs = {"eps": mod.eps, "device": str(x.data.device)}
        square = self.op("rmsnorm.pow2", {"x": x}, x.data.float().pow(2), attrs=attrs)
        mean = self.op("rmsnorm.mean", {"x_sq": square}, square.data.mean(-1, keepdim=True),
                       ("token", "singleton"), attrs=attrs)
        inverse = self.op("rmsnorm.rsqrt", {"mean_sq": mean}, torch.rsqrt(mean.data + mod.eps), attrs=attrs)
        normed = self.op("rmsnorm.normalize", {"x": x, "rsqrt": inverse}, x.data * inverse.data, attrs=attrs)
        return self.op("rmsnorm.scale", {"x_norm": normed}, mod.weight * normed.data,
                       weight=f"{path}.weight", attrs=attrs)

    def project(self, kind, x, mod, path, feature_axis, attrs=None, role="activation"):
        details = {"in_features": mod.in_features, "out_features": mod.out_features, **(attrs or {})}
        return self.op(kind, {"x": x}, mod(x.data), (x.axes[0], feature_axis),
                       weight=f"{path}.weight", attrs=details, role=role)

    def attention(self, x, mod, path, cos, sin, rope_attrs):
        projections = {}
        for symbol, axis in (("q", "query_feature"), ("k", "key_feature"), ("v", "value_feature")):
            name = f"{symbol}_proj"
            projections[symbol] = self.project(
                f"attn.{name}", x, getattr(mod, name), f"{path}.{name}", axis,
            )
        length = x.data.shape[0]
        width = mod.head_dim
        heads = {}
        for symbol in ("q", "k", "v"):
            flat = projections[symbol]
            axes = ("head" if symbol == "q" else "kv_head", "token", "head_dim")
            split = flat.data.reshape(length, -1, width).transpose(0, 1)
            heads[symbol] = self.view(flat, split, axes, f"{symbol}_heads")
        for symbol in ("q", "k"):
            norm = getattr(mod, f"{symbol}_norm")
            head = heads[symbol]
            heads[symbol] = self.op(f"attn.{symbol}_norm", {"x": head}, norm(head.data),
                                    weight=f"{path}.{symbol}_norm.weight",
                                    attrs={"eps": norm.eps, "device": str(head.data.device)})
        freqs = self.emit("attn.rope_freqs", {}, {"cos": cos, "sin": sin},
                          ("token", "head_dim"), role="buffer", attrs=rope_attrs)
        for symbol in ("q", "k"):
            head = heads[symbol]
            first, second = head.data.chunk(2, dim=-1)
            rotated = head.data * cos + torch.cat((-second, first), dim=-1) * sin
            heads[symbol] = self.op(f"attn.rope_{symbol}", {"x": head, **freqs}, rotated, attrs=rope_attrs)
        for symbol in ("k", "v"):
            head = heads[symbol]
            heads[symbol] = self.op(f"attn.gqa_repeat_{symbol}", {"x": head},
                                    head.data.repeat_interleave(mod.n_rep, dim=0), heads["q"].axes,
                                    attrs={"n_rep": mod.n_rep})
        q, k, v = (heads[s] for s in ("q", "k", "v"))
        qk = self.op("attn.qk_matmul", {"q": q, "k": k}, q.data @ k.data.transpose(-1, -2),
                     ("head", "query_token", "key_token"))
        divisor = math.sqrt(width)
        scaled = self.op("attn.qk_scale", {"x": qk}, qk.data / divisor, attrs={"divisor": divisor})
        mask = torch.full((length, length), -torch.inf, device=x.data.device).triu(1)
        masked = self.op("attn.causal_mask", {"x": scaled}, scaled.data + mask, role="mask")
        maximum = self.op("attn.softmax_max", {"scores": masked}, masked.data.amax(-1, keepdim=True),
                          ("head", "query_token", "singleton"))
        exp = self.op("attn.softmax_exp", {"scores": masked, "row_max": maximum},
                      (masked.data - maximum.data).exp())
        # Keep the reference kernel's float32 reduction/rounding. The max and
        # exponentials above expose its mathematical decomposition for inspection.
        probs = self.op("attn.softmax_prob", {"scores": masked, "exp": exp},
                        F.softmax(masked.data, dim=-1), role="probs")
        pv = self.op("attn.pv_matmul", {"p": probs, "v": v}, probs.data @ v.data, q.axes)
        concat = self.op("attn.concat_heads", {"x": pv}, pv.data.transpose(0, 1).reshape(length, -1),
                         ("token", "attention_feature"))
        return self.project("attn.o_proj", concat, mod.o_proj, f"{path}.o_proj", "hidden")

    def feed_forward(self, x, mod, path, prefix, attrs=None):
        gate = self.project(f"{prefix}.gate_proj", x, mod.gate_proj, f"{path}.gate_proj", "intermediate", attrs)
        sigmoid = self.op(f"{prefix}.sigmoid", {"x": gate}, gate.data.sigmoid(), attrs=attrs)
        # The reference activation rounds once within SiLU. Multiplying the
        # exported, already-rounded sigmoid can differ by one float32 ULP.
        silu = self.op(f"{prefix}.silu", {"gate": gate, "sigmoid": sigmoid},
                       mod.act_fn(gate.data), attrs=attrs)
        up = self.project(f"{prefix}.up_proj", x, mod.up_proj, f"{path}.up_proj", "intermediate", attrs)
        gated = self.op(f"{prefix}.swiglu_mul", {"lhs": silu, "rhs": up}, silu.data * up.data, attrs=attrs)
        return self.project(f"{prefix}.down_proj", gated, mod.down_proj, f"{path}.down_proj", "hidden", attrs)

    def moe(self, x, mod, path):
        config = mod.config
        logits = self.project("moe.router_logits", x, mod.gate, f"{path}.gate", "expert", role="logits")
        probs = self.op("moe.router_softmax", {"scores": logits}, logits.data.softmax(-1), role="probs")
        weights, indices = probs.data.topk(config.num_experts_per_tok, dim=-1, sorted=False)
        if config.norm_topk_prob:
            if config.num_experts_per_tok == 1:
                weights = weights - weights.detach() + 1
            else:
                weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        selection = self.emit("moe.topk_select", {"probs": probs}, {"weights": weights, "indices": indices},
                              ("token", "selected_expert"), attrs={
                                  "num_experts_per_tok": config.num_experts_per_tok,
                                  "norm_topk_prob": config.norm_topk_prob, "device": str(probs.data.device),
                              })
        combined = torch.zeros_like(x.data)
        inputs = dict(selection)
        for i, expert in enumerate(mod.experts):
            mask = indices == i
            positions = mask.any(-1).nonzero().flatten()
            if positions.numel() == 0:
                continue
            expert_input = self.view(x, x.data[positions], ("routed_token", "hidden"), f"expert_{i}_input")
            out = self.feed_forward(expert_input, expert, f"{path}.experts.{i}", "moe.expert",
                                    {"expert_idx": i, "routed_tokens": positions.tolist()})
            inputs[f"expert_{i}"] = out
            combined.index_add_(0, positions, out.data * weights[mask].view(-1, 1))
        if mod.training and config.router_aux_loss_coef > 0:
            load = F.one_hot(indices, config.num_experts).float().mean(0)
            aux_loss = (load * probs.data.mean(0)).sum() * config.num_experts * config.router_aux_loss_coef
        else:
            aux_loss = probs.data.new_zeros(())
        return self.op("moe.weighted_combine", inputs, combined, x.axes, attrs={"aux_loss": aux_loss.item()})

    def sample(self, logits, ids, settings):
        do_sample = settings.get("do_sample", True)
        self.do_sample = do_sample
        temperature = settings.get("temperature", 0.85)
        penalty = settings.get("repetition_penalty", 1.0)
        k = settings.get("top_k", 50)
        p = settings.get("top_p", 0.85)
        seed = settings.get("seed", 42)
        if not math.isfinite(temperature) or (do_sample and temperature <= 0):
            raise ValueError("随机采样的温度必须是有限正数")
        if not 0 < penalty < math.inf or not 0 <= p <= 1 or k < 0:
            raise ValueError("重复惩罚或候选过滤参数超出有效范围")
        last = self.view(logits, logits.data[-1], ("vocab",), "last_logits")
        self.op("sampling.raw_probs", {"scores": last}, last.data.softmax(-1), role="probs")
        scaled = self.op("sampling.temperature", {"scores": last},
                         last.data / temperature if do_sample else last.data, role="logits",
                         attrs={"temperature": temperature, "do_sample": do_sample})
        penalized = scaled.data.clone()
        if penalty != 1:
            seen = torch.unique(ids.data)
            known = scaled.data[seen]
            penalized[seen] = torch.where(known > 0, known / penalty, known * penalty)
        adjusted = self.op("sampling.repetition_penalty", {"scores": scaled, "ids": ids},
                           penalized, role="logits", attrs={"repetition_penalty": penalty})
        scores = adjusted.data
        if do_sample and 0 < k < scores.numel():
            scores = scores.masked_fill(scores < scores.topk(k).values[-1], -torch.inf)
        filtered = self.op("sampling.top_k", {"scores": adjusted}, scores, role="logits", attrs={"top_k": k})
        if do_sample and p < 1:
            sorted_scores, order = scores.sort(descending=True)
            over = sorted_scores.softmax(-1).cumsum(-1) > p
            mask = torch.zeros_like(over).scatter_(0, order, F.pad(over[:-1], (1, 0)))
            scores = scores.masked_fill(mask, -torch.inf)
        nucleus = self.op("sampling.top_p", {"scores": filtered}, scores, role="logits", attrs={"top_p": p})
        probs = scores.softmax(-1)
        if not bool(torch.isfinite(probs).all()):
            raise ValueError("候选分数未产生有限的概率分布，无法选取下一个词元")
        if do_sample:
            generator = torch.Generator(device=probs.device).manual_seed(seed)
            selected = torch.multinomial(probs, 1, generator=generator).item()
        else:
            selected = scores.argmax().item()
        values, indices = probs.topk(min(20, probs.numel()))
        tokenizer = _tokenizer()
        candidates = [
            {**_candidate_token(tokenizer, i), "prob": probability}
            for i, probability in zip(indices.tolist(), values.tolist())
        ]
        token = _candidate_token(tokenizer, selected)
        attrs = {
            "sampled_token_id": selected, "sampled_token_text": token["display"],
            "sampled_prob": probs[selected].item(), "top_candidates": candidates,
        }
        self.op("sampling.final_probs", {"scores": nucleus}, probs, role="probs", attrs=attrs)
        return {**token, "prob": attrs["sampled_prob"], **attrs}

    def forward(self, input_ids, tokens, sampling, text):
        model = self.model
        config = model.config
        base = model.model
        length = len(input_ids)
        if not 0 < length <= config.max_position_embeddings:
            raise ValueError("输入词元序列必须非空，且长度不能超过模型的位置编码上限")
        if min(input_ids) < 0 or max(input_ids) >= config.vocab_size:
            raise ValueError("输入词元编号超出模型词表")
        if config.hidden_act != "silu":
            raise ValueError("第一阶段的门控激活追踪需要 SiLU")
        if model.training and config.dropout:
            raise ValueError("请先切换到推理模式，再追踪启用 Dropout 的模型")
        device = base.embed_tokens.weight.device
        ids = self.save("input:ids", torch.tensor(input_ids, dtype=torch.long, device=device),
                        ("token",), "input", "input_ids")
        self.step_started = perf_counter()
        hidden = self.op("embed_lookup", {"ids": ids}, base.embed_tokens(ids.data),
                         ("token", "hidden"), weight="model.embed_tokens.weight")
        if base.freqs_cos[0, 0].item() == 0:
            # Transformers meta-device initialization can discard nonpersistent buffers.
            cos, sin = precompute_freqs_cis(config.head_dim, config.max_position_embeddings,
                                            config.rope_theta, config.rope_scaling)
            cos, sin = cos[:length].to(device), sin[:length].to(device)
        else:
            cos, sin = base.freqs_cos[:length], base.freqs_sin[:length]
        rope_attrs = {
            "rope_theta": config.rope_theta, "rope_scaling": config.rope_scaling,
            "max_position_embeddings": config.max_position_embeddings,
            "inv_freqs": _inverse_frequencies(config),
        }
        for self.layer, layer in enumerate(base.layers):
            path = f"model.layers.{self.layer}"
            self.block = "input_layernorm"
            normed = self.norm(hidden, layer.input_layernorm, f"{path}.input_layernorm")
            self.block = "self_attn"
            attention = self.attention(normed, layer.self_attn, f"{path}.self_attn", cos, sin, rope_attrs)
            self.block = "residual_1"
            mid = self.op("residual.add_attn", {"lhs": hidden, "rhs": attention}, hidden.data + attention.data)
            self.block = "post_attention_layernorm"
            normed = self.norm(mid, layer.post_attention_layernorm, f"{path}.post_attention_layernorm")
            if config.use_moe:
                self.block = "mlp_moe"
                update = self.moe(normed, layer.mlp, f"{path}.mlp")
            else:
                self.block = "mlp"
                update = self.feed_forward(normed, layer.mlp, f"{path}.mlp", "ffn")
            self.block = "residual_2"
            hidden = self.op("residual.add_mlp", {"lhs": mid, "rhs": update}, mid.data + update.data)
        self.layer = None
        self.block = "final_norm"
        final = self.norm(hidden, base.norm, "model.norm")
        self.block = "lm_head"
        logits = self.project("lm_head.proj", final, model.lm_head, "lm_head", "vocab", role="logits")
        self.block = "sampling"
        next_token = self.sample(logits, ids, sampling)
        return {
            "trace_id": self.trace_id, "model_id": self.model_id, "text": text, "tokens": tokens,
            "total_ops": len(self.ops), "ops": self.ops, "tensors": self.refs,
            "next_token": next_token, "timing_ms": (perf_counter() - self.started) * 1000,
        }


def _inverse_frequencies(config):
    """Expose the unwrapped RoPE angle, including the reference YaRN ramp."""
    dimension = config.head_dim
    frequencies = 1 / (config.rope_theta ** (torch.arange(0, dimension, 2).float() / dimension))
    scaling = config.rope_scaling
    if scaling and config.max_position_embeddings > scaling["original_max_position_embeddings"]:
        def boundary(beta):
            turns = scaling["original_max_position_embeddings"] / (beta * 2 * math.pi)
            return dimension * math.log(turns) / (2 * math.log(config.rope_theta))

        low = max(0, math.floor(boundary(scaling["beta_fast"])))
        high = min(dimension // 2 - 1, math.ceil(boundary(scaling["beta_slow"])))
        ramp = ((torch.arange(dimension // 2).float() - low) / max(high - low, 0.001)).clamp(0, 1)
        frequencies = frequencies * (1 - ramp + ramp / scaling["factor"])
    return frequencies.tolist()


class InstrumentedMiniMind:
    def __init__(self, model, vault: TensorVault, model_id: str):
        self.model = model
        self.vault = vault
        self.model_id = model_id
        if f"{model_id}:param:model.embed_tokens.weight" not in vault:
            register_parameters(model, model_id, vault)

    @torch.inference_mode()
    def run(self, input_ids: list[int], tokens: list[dict], sampling: dict | None = None, text: str = ""):
        recording = _Recording(self.model, self.vault, self.model_id)
        return recording.forward(input_ids, tokens, sampling or {}, text)
