import json
import math

import numpy as np
import pytest
import torch

from app.models.registry import ModelRegistry
from app.models.tokenizer_wrap import Tokenizer
from app.tracer.minimind_tracer import InstrumentedMiniMind
from app.tracer.provenance import provenance
from app.tracer.vault import TensorVault


@pytest.fixture(scope="module", params=[
    ("minimind-micro", "cpu"),
    ("minimind-micro-moe", "cpu"),
    pytest.param(("minimind-micro-moe", "cuda"), marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="需要 CUDA 设备")),
], ids=["dense-cpu", "moe-cpu", "moe-cuda"])
def trace(request):
    registry = ModelRegistry()
    preset, device = request.param
    model_id = registry.load(preset, {"num_hidden_layers": 1, "inference_rope_scaling": True},
                             device=device)["model_id"]
    vault = TensorVault()
    registry.register_parameters(model_id, vault)
    tokenizer = Tokenizer()
    tokens = tokenizer.tokenize("我爱数学 我爱数学")["tokens"]
    tracer = InstrumentedMiniMind(registry.get(model_id), vault, model_id)
    return tracer.run([item["id"] for item in tokens], tokens, {}, text="我爱数学 我爱数学"), vault


def _check(summary, vault, op, coord, slot=None):
    selected = op["outputs"][0] if slot is None else next(i for i in op["outputs"] if i["slot"] == slot)
    expected = vault.array(selected["tensor_id"])[tuple(coord)]
    result = provenance(summary, vault, op["op_id"], coord, 4, output_slot=slot)
    json.dumps(result, allow_nan=False)
    assert result["output_value"] == float(expected)
    assert abs(result["reconstructed_sum"] - float(expected)) < 1e-4
    assert result["numerical_error"] == abs(result["reconstructed_sum"] - float(expected))
    assert result["formula_substituted"]
    return result


def test_all_supported_operations_reconstruct_their_scalar(trace):
    summary, vault = trace
    observed = set()
    for op in summary["ops"]:
        if not op["supports_provenance"]:
            continue
        shape = vault.array(op["outputs"][0]["tensor_id"]).shape
        # The last index exercises the back half of RoPE, the last routed expert
        # row, nonzero token offsets and head 1+ on attention operations.
        coord = [n - 1 for n in shape]
        r = _check(summary, vault, op, coord)
        observed.add(r["kind"])
        if r["kind"] == "matmul":
            np.testing.assert_array_equal(np.multiply(r["a_values"], r["b_values"]), r["products"])
            np.testing.assert_array_equal(np.cumsum(r["products"]), r["cumsum"])
            np.testing.assert_array_equal(r["cumsum"][-1], r["reconstructed_sum"])
            for positive in (True, False):
                key = "top_positive" if positive else "top_negative"
                ordered = [p for p in r["products"] if (p > 0 if positive else p < 0)]
                assert [i["product"] for i in r[key]] == sorted(ordered, reverse=positive)[:4]
        elif r["kind"] == "rmsnorm":
            assert r["x_sq"] == pytest.approx(r["x_val"] ** 2)
            assert r["rsqrt"] == pytest.approx(1 / math.sqrt(r["mean_sq"] + r["eps"]))
            assert r["y_val"] == pytest.approx(r["x_val"] * r["rsqrt"] * r["gamma"])
        elif r["kind"] == "rope":
            assert r["dim_b"] == coord[-1]
            assert r["out_b"] == pytest.approx(r["x_a"] * r["sin"] + r["x_b"] * r["cos"], abs=3e-7)
            assert r["cos"] == pytest.approx(math.cos(r["angle"]), abs=1e-6)
            front = _check(summary, vault, op, [*coord[:-1], r["dim_a"]])
            assert front["output_value"] == pytest.approx(r["out_a"], abs=1e-6)
        elif r["kind"] == "softmax":
            assert r["prob"] == r["exp_val"] / r["sum_exp"]
        elif r["kind"] == "lookup":
            assert r["weight_row_index"] == summary["tokens"][coord[0]]["id"]
            weight = vault.array(op["params"][0]["tensor_id"])
            assert r["output_value"] == weight[r["weight_row_index"], r["dim_idx"]]
        elif r["kind"] == "moe_route":
            selected = np.asarray(r["selected_experts"])
            scores = np.asarray(r["expert_probs"])
            np.testing.assert_allclose(r["selected_weights"], scores[selected] / scores[selected].sum(), atol=1e-7)
            combined = np.dot(r["selected_weights"], r["expert_outputs_at_dim"])
            assert r["combined_value"] == pytest.approx(combined)
            if op["op_type"] == "moe.topk_select":
                indices = _check(summary, vault, op, coord, slot="indices")
                assert indices["reconstructed_sum"] == r["selected_experts"][coord[-1]]
    kinds = {"matmul", "rmsnorm", "rope", "softmax", "lookup", "elementwise"}
    if any(op["op_type"] == "moe.topk_select" for op in summary["ops"]):
        kinds.add("moe_route")
    assert observed == kinds


def test_masked_attention_serializes_without_nonfinite_literals(trace):
    summary, vault = trace
    by_type = {op["op_type"]: op for op in summary["ops"]}
    masked = provenance(summary, vault, by_type["attn.causal_mask"]["op_id"], [0, 0, 1])
    json.dumps(masked, allow_nan=False)
    assert masked["output_value"] is None and masked["special"] == "-inf"
    assert masked["reconstructed_sum"] is None and masked["reconstructed_sum_special"] == "-inf"
    softmax = _check(summary, vault, by_type["attn.softmax_prob"], [0, 0, 1])
    assert softmax["raw_score"] is None and softmax["raw_score_special"] == "-inf"
    assert softmax["exp_val"] == softmax["prob"] == 0


def test_rejects_invalid_coordinate_and_unknown_operation(trace):
    summary, vault = trace
    for coord in [[-1, 0], [999999, 0], [0]]:
        with pytest.raises(ValueError):
            provenance(summary, vault, summary["ops"][0]["op_id"], coord)
    with pytest.raises(KeyError):
        provenance(summary, vault, "不存在", [0, 0])
