import json
from pathlib import Path

import numpy as np
import pytest
import torch

from app.models.minimind_presets import make_config
from app.models.minimind_ref import MiniMindForCausalLM
from app.models.tokenizer_wrap import Tokenizer
from app.tracer.minimind_tracer import InstrumentedMiniMind
from app.tracer.vault import TensorVault


ROOT = Path(__file__).resolve().parents[2]
RMS = ["rmsnorm." + name for name in ("pow2", "mean", "rsqrt", "normalize", "scale")]
ATTENTION = ["attn." + name for name in (
    "q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "rope_freqs", "rope_q", "rope_k",
    "gqa_repeat_k", "gqa_repeat_v", "qk_matmul", "qk_scale", "causal_mask", "softmax_max",
    "softmax_exp", "softmax_prob", "pv_matmul", "concat_heads", "o_proj",
)]
FFN = ["gate_proj", "sigmoid", "silu", "up_proj", "swiglu_mul", "down_proj"]
SAMPLING = ["sampling." + name for name in (
    "raw_probs", "temperature", "repetition_penalty", "top_k", "top_p", "final_probs",
)]


@pytest.fixture(scope="module", params=["minimind-micro", "minimind-micro-moe"])
def run(request):
    config = make_config(request.param, {"max_position_embeddings": 64})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(427)
        model = MiniMindForCausalLM(config).eval()
    tokens = Tokenizer().tokenize("我爱数学")["tokens"]
    vault = TensorVault()
    tracer = InstrumentedMiniMind(model, vault, "mdl_test")
    ids = [token["id"] for token in tokens]
    summary = tracer.run(ids, tokens, {"top_k": 11, "top_p": 0.6, "repetition_penalty": 1.2}, "我爱数学")
    return summary, vault, config


def _out(vault, op, slot=None):
    output = op["outputs"][0] if slot is None else next(s for s in op["outputs"] if s["slot"] == slot)
    return vault.array(output["tensor_id"])


def test_order_slots_and_sources(run):
    summary, vault, config = run
    ops = summary["ops"]
    expected = ["embed_lookup"]
    for layer in range(config.num_hidden_layers):
        expected.extend([*RMS, *ATTENTION, "residual.add_attn", *RMS])
        if config.use_moe:
            expected.extend(["moe.router_logits", "moe.router_softmax", "moe.topk_select"])
            select = next(o for o in ops if o["layer_idx"] == layer and o["op_type"] == "moe.topk_select")
            assert [s["slot"] for s in select["outputs"]] == ["weights", "indices"]
            indices = _out(vault, select, "indices")
            for expert in np.unique(indices):
                rows = np.flatnonzero((indices == expert).any(axis=1)).tolist()
                expert_ops = [op for op in ops if op["layer_idx"] == layer
                              and op["attributes"].get("expert_idx") == expert]
                assert all(o["attributes"]["routed_tokens"] == rows for o in expert_ops)
                expected.extend(["moe.expert." + kind for kind in FFN])
            expected.append("moe.weighted_combine")
        else:
            expected.extend(["ffn." + kind for kind in FFN])
        expected.append("residual.add_mlp")
    expected.extend([*RMS, "lm_head.proj", *SAMPLING])
    assert [op["op_type"] for op in ops] == expected
    assert len(ops) == summary["total_ops"]
    source = (ROOT / "reference/minimind/model_minimind.py").read_text(encoding="utf-8").splitlines()
    for i, op in enumerate(ops):
        assert op["op_index"] == i and op["op_id"] == f"op_{i:03d}"
        assert op["duration_ms"] >= 0
        assert op["display_name"] and op["category"] and op["formula_latex"]
        assert any("\u4e00" <= ch <= "\u9fff" for ch in op["zh_explain"])
        ref = op["source_ref"]
        assert ref["file"] == "reference/minimind/model_minimind.py"
        assert 1 <= ref["start_line"] <= ref["end_line"] <= len(source)
        assert source[ref["start_line"] - 1].strip()
        for binding in op["inputs"] + op["outputs"] + op["params"]:
            assert binding["tensor_id"] in summary["tensors"]
            assert binding["tensor_id"] in vault
        if op["op_type"] == "attn.rope_freqs":
            assert [s["slot"] for s in op["outputs"]] == ["cos", "sin"]


def test_all_output_shapes_and_axes(run):
    summary, vault, cfg = run
    t, d, h, kv, width = len(summary["tokens"]), cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    axis_lengths = {
        "token": t, "query_token": t, "key_token": t, "hidden": d,
        "query_feature": h * width, "key_feature": kv * width, "value_feature": kv * width,
        "attention_feature": h * width, "head": h, "kv_head": kv, "head_dim": width,
        "singleton": 1, "vocab": cfg.vocab_size, "expert": cfg.num_experts,
        "selected_expert": cfg.num_experts_per_tok, "intermediate": cfg.intermediate_size,
    }
    expected = {"embed_lookup": ("token", "hidden"), "lm_head.proj": ("token", "vocab")}
    for name in RMS:
        expected[name] = ("token", "singleton" if name in {"rmsnorm.mean", "rmsnorm.rsqrt"} else "hidden")
    for name in ("residual.add_attn", "residual.add_mlp", "attn.o_proj", "moe.weighted_combine"):
        expected[name] = ("token", "hidden")
    for name, axis in (("q_proj", "query_feature"), ("k_proj", "key_feature"),
                       ("v_proj", "value_feature"), ("rope_freqs", "head_dim"),
                       ("concat_heads", "attention_feature")):
        expected["attn." + name] = ("token", axis)
    for name in ("q_norm", "k_norm", "rope_q", "rope_k", "gqa_repeat_k", "gqa_repeat_v", "pv_matmul"):
        head = "kv_head" if name in {"k_norm", "rope_k"} else "head"
        expected["attn." + name] = (head, "token", "head_dim")
    for name in ("qk_matmul", "qk_scale", "causal_mask", "softmax_max", "softmax_exp", "softmax_prob"):
        expected["attn." + name] = ("head", "query_token", "singleton" if name == "softmax_max" else "key_token")
    for name in ("moe.router_logits", "moe.router_softmax", "moe.topk_select"):
        expected[name] = ("token", "selected_expert" if name == "moe.topk_select" else "expert")
    for name in FFN:
        dim = "hidden" if name == "down_proj" else "intermediate"
        expected["ffn." + name] = ("token", dim)
        expected["moe.expert." + name] = ("routed_token", dim)
    expected.update({kind: ("vocab",) for kind in SAMPLING})
    for op in summary["ops"]:
        axis_lengths["routed_token"] = len(op["attributes"].get("routed_tokens", []))
        axes = expected[op["op_type"]]
        shape = tuple(axis_lengths[a] for a in axes)
        for slot in op["outputs"]:
            tid = slot["tensor_id"]
            assert summary["tensors"][tid]["axis_names"] == list(axes)
            assert summary["tensors"][tid]["shape"] == list(shape)
            assert vault.array(tid).shape == shape
            assert vault.array(tid).dtype == np.float32


def test_mask_sampling_and_delta(run):
    summary, vault, _ = run
    json.dumps(summary, allow_nan=False)
    ops = {o["op_type"]: o for o in summary["ops"]}
    for name in ("attn.causal_mask", "sampling.top_k", "sampling.top_p"):
        tid = ops[name]["outputs"][0]["tensor_id"]
        values, stats = vault.array(tid), summary["tensors"][tid]["stats"]
        assert stats["neg_inf_count"] == np.isneginf(values).sum() > 0
        assert sum(stats["histogram"]["counts"]) == stats["finite_count"]
        assert len(stats["histogram"]["counts"]) == 64
        assert len(stats["histogram"]["bin_edges"]) == 65
    mask = np.isneginf(_out(vault, ops["attn.causal_mask"]))
    expected_mask = np.triu(np.ones(mask.shape[-2:], dtype=bool), k=1)
    np.testing.assert_array_equal(mask, np.broadcast_to(expected_mask, mask.shape))
    probs = _out(vault, ops["attn.softmax_prob"])
    assert np.all(probs[mask] == 0)
    np.testing.assert_allclose(probs.sum(-1), 1, atol=1e-6)
    masked_scores = torch.from_numpy(_out(vault, ops["attn.causal_mask"]).copy())
    np.testing.assert_array_equal(probs, masked_scores.softmax(-1).numpy())
    for op in summary["ops"]:
        if op["op_type"].endswith(".silu"):
            gate = torch.from_numpy(vault.array(op["inputs"][0]["tensor_id"]).copy())
            np.testing.assert_array_equal(_out(vault, op), torch.nn.functional.silu(gate).numpy())
    scores = torch.from_numpy(_out(vault, ops["lm_head.proj"])[-1].copy())
    torch.testing.assert_close(torch.from_numpy(_out(vault, ops["sampling.raw_probs"]).copy()), scores.softmax(-1))
    scaled = scores / 0.85
    np.testing.assert_array_equal(_out(vault, ops["sampling.temperature"]), scaled.numpy())
    seen = torch.tensor(list({t["id"] for t in summary["tokens"]}))
    scaled[seen] = torch.where(scaled[seen] > 0, scaled[seen] / 1.2, scaled[seen] * 1.2)
    np.testing.assert_array_equal(_out(vault, ops["sampling.repetition_penalty"]), scaled.numpy())
    selected = torch.topk(scaled, 11)
    partial = torch.full_like(scaled, -torch.inf)
    partial[selected.indices] = selected.values
    np.testing.assert_array_equal(_out(vault, ops["sampling.top_k"]), partial.numpy())
    outside = torch.cat((torch.tensor([False]), selected.values.softmax(-1).cumsum(-1)[:-1] > 0.6))
    partial[selected.indices[outside]] = -torch.inf
    np.testing.assert_array_equal(_out(vault, ops["sampling.top_p"]), partial.numpy())
    final = partial.softmax(-1)
    torch.testing.assert_close(torch.from_numpy(_out(vault, ops["sampling.final_probs"]).copy()), final)
    expected_id = torch.multinomial(final, 1, generator=torch.Generator().manual_seed(42)).item()
    assert summary["next_token"]["id"] == expected_id
    assert len(summary["next_token"]["top_candidates"]) == 20
    delta = ops["residual.add_mlp"]["delta"]
    before = vault.array(delta["input_tensor_id"])
    after = vault.array(delta["output_tensor_id"])
    diff = after - before
    np.testing.assert_array_equal(vault.array(delta["delta_tensor_id"]), diff)
    assert delta["l2_diff"] == pytest.approx(np.linalg.norm(diff))
    cosine = (after * before).sum() / (np.linalg.norm(after) * np.linalg.norm(before))
    assert delta["cosine_similarity"] == pytest.approx(cosine)
    unequal = ops["lm_head.proj"]["delta"]
    assert not unequal["comparable"] and all(v is None for k, v in unequal.items() if k != "comparable")


def test_greedy_sampling_with_extended_lm_head():
    tokenizer = Tokenizer()
    outside_id = tokenizer.backend.get_vocab_size()
    config = make_config("minimind-micro", {
        "vocab_size": outside_id + 1, "max_position_embeddings": 4,
        "num_hidden_layers": 1, "tie_word_embeddings": False,
    })
    model = MiniMindForCausalLM(config).eval()
    tokens = [tokenizer.describe(1)]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm.weight" in name:
                param.fill_(1)
            else:
                param.zero_()
        model.model.embed_tokens.weight[1].fill_(1)
        model.lm_head.weight[outside_id].fill_(1)
    vault = TensorVault()
    trace = InstrumentedMiniMind(model, vault, "mdl_custom").run(
        [1], tokens, {"do_sample": False, "temperature": 0, "top_k": 1, "top_p": 0},
    )
    assert trace["next_token"]["id"] == outside_id
    assert trace["next_token"]["in_tokenizer_vocab"] is False
    assert trace["next_token"]["token"] is None
    assert trace["next_token"]["utf8_bytes"] is None
    ops = {o["op_type"]: o for o in trace["ops"]}
    logits = _out(vault, ops["lm_head.proj"])[0]
    for name in ("sampling.temperature", "sampling.repetition_penalty", "sampling.top_k", "sampling.top_p"):
        np.testing.assert_array_equal(_out(vault, ops[name]), logits)
        assert ops[name]["formula_latex"] == "y=x"
    assert r"\arg\max" in ops["sampling.final_probs"]["formula_latex"]
    json.dumps(trace, allow_nan=False)


@pytest.mark.parametrize(("k", "normalize"), [(1, True), (2, True), (2, False)])
def test_routing_and_sampling_lessons_follow_the_record(k, normalize):
    cfg = make_config("minimind-micro-moe", {
        "num_hidden_layers": 1, "max_position_embeddings": 16,
        "num_key_value_heads": 4, "num_experts_per_tok": k, "norm_topk_prob": normalize,
    })
    tokenizer = Tokenizer()
    tokens = tokenizer.tokenize("我爱数学")["tokens"]
    ids = [token["id"] for token in tokens]
    vault = TensorVault()
    tracer = InstrumentedMiniMind(MiniMindForCausalLM(cfg).eval(), vault, "mdl_lessons")
    summary = tracer.run(ids, tokens, {"temperature": 1, "top_k": cfg.vocab_size, "top_p": 1})
    ops = {op["op_type"]: op for op in summary["ops"]}
    for name in ("sampling.temperature", "sampling.repetition_penalty", "sampling.top_k", "sampling.top_p"):
        assert ops[name]["formula_latex"] == "y=x"
        np.testing.assert_array_equal(_out(vault, ops[name]), vault.array(ops[name]["inputs"][0]["tensor_id"]))
    for name in ("attn.gqa_repeat_k", "attn.gqa_repeat_v"):
        assert "一一对应" in ops[name]["zh_explain"]
    select = ops["moe.topk_select"]
    weights = _out(vault, select, "weights")
    indices = _out(vault, select, "indices").astype(int)
    chosen = np.take_along_axis(_out(vault, ops["moe.router_softmax"]), indices, axis=1)
    if not normalize:
        expected, formula = chosen, "w_e=p_e"
    elif k == 1:
        expected, formula = np.ones_like(chosen), "w_e=1"
    else:
        expected, formula = chosen / (chosen.sum(1, keepdims=True) + 1e-20), r"\sum_{j\in I}"
    assert formula in select["formula_latex"]
    np.testing.assert_allclose(weights, expected, atol=1e-7)
    # A new request on this same tracer must not inherit the previous bypass.
    sampled = tracer.run(ids, tokens, {"top_k": 2, "top_p": .7, "repetition_penalty": 1.25})
    active = {op["op_type"]: op for op in sampled["ops"]}
    for name in ("sampling.temperature", "sampling.repetition_penalty", "sampling.top_k", "sampling.top_p"):
        assert active[name]["formula_latex"] != "y=x"
    assert r"\sim" in active["sampling.final_probs"]["formula_latex"]
