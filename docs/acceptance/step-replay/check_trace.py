"""Verify frozen forward traces against the running GlassBox HTTP service.

Run from the repository root with .venv/Scripts/python.exe. The default run
loads two dedicated teaching models; --dense-id and --moe-id reuse instances.
No optimizer updates are performed. --json writes compact evidence for a run.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import runpy
from urllib.parse import quote

import httpx
import numpy as np


ATTENTION = ["attn.qk_matmul", "attn.qk_scale", "attn.causal_mask",
             "attn.softmax_max", "attn.softmax_exp", "attn.softmax_prob", "attn.pv_matmul"]


def array(client, tid, fixed=(), **window):
    response = client.get(f"/api/tensors/{quote(tid, safe='')}/slice",
                          params=dict(fixed_axes=json.dumps(fixed), format="binary", **window))
    response.raise_for_status()
    assert response.headers["X-Tensor-Id"] == tid
    shape = tuple(map(int, response.headers["X-Slice-Shape"].split(",")))
    return np.frombuffer(response.content, dtype="<f4").reshape(shape)


def point(client, tid, coord):
    response = client.get(f"/api/tensors/{quote(tid, safe='')}/value",
                          params={"coord": ",".join(map(str, coord))})
    response.raise_for_status()
    record = response.json()
    assert record["coord"] == coord
    return unpack(record["value"], record["special"])


def unpack(value, special):
    if value is not None:
        assert special is None
        return value
    return {"-inf": -math.inf, "+inf": math.inf, "nan": math.nan}[special]


def provenance(client, trace, op, slot, coord):
    response = client.post(f"/api/traces/{trace['trace_id']}/ops/{op['op_id']}/provenance",
                           json=dict(output_slot=slot, output_coord=coord, top_k_contributors=32))
    response.raise_for_status()
    result = response.json()
    assert result["output_slot"] == slot and result["output_coord"] == coord
    return result


def verify_slots(client, trace):
    slots = supported = 0
    for index, op in enumerate(trace["ops"]):
        assert op["op_index"] == index
        for output in op["outputs"]:
            tid = output["tensor_id"]
            coord = [n - 1 for n in trace["tensors"][tid]["shape"]]
            raw = array(client, tid, coord[:-1], col_start=coord[-1], col_end=coord[-1] + 1).item()
            np.testing.assert_equal(point(client, tid, coord), raw)
            if op["supports_provenance"]:
                result = provenance(client, trace, op, output["slot"], coord)
                np.testing.assert_equal(unpack(result["output_value"], result["special"]), raw)
                if math.isfinite(raw):
                    assert abs(result["reconstructed_sum"] - raw) < 1e-4
                supported += 1
            slots += 1
    return slots, supported


def verify_attention(client, trace, layer, head):
    n = len(trace["tokens"])
    q, k, d = n // 2, max(0, n // 2 - 1), 2
    ops = [op for op in trace["ops"] if op["layer_idx"] == layer and op["op_type"] in ATTENTION]
    assert [op["op_type"] for op in ops] == ATTENTION
    assert [op["op_index"] for op in ops] == list(range(ops[0]["op_index"], ops[0]["op_index"] + 7))
    cubes = [array(client, op["outputs"][0]["tensor_id"], [head]) for op in ops]
    raw, scaled, mask, maximum, exp, probs, pv = cubes
    np.testing.assert_allclose(scaled, raw / ops[1]["attributes"]["divisor"], atol=1e-6, rtol=1e-6)
    future = np.triu(np.ones((n, n), dtype=bool), 1)
    assert np.all(np.isneginf(mask[future]))
    np.testing.assert_array_equal(mask[~future], scaled[~future])
    assert maximum.shape == (n, 1)
    np.testing.assert_array_equal(maximum, np.max(mask, axis=-1, keepdims=True))
    np.testing.assert_allclose(exp, np.exp(mask - maximum), rtol=1e-6, atol=1e-7)
    assert np.all(exp[future] == 0) and np.all(probs[future] == 0)
    row_error = np.abs(probs.sum(axis=-1, dtype=np.float64) - 1)
    assert np.max(row_error) <= 1e-6
    cells = []
    for op, coord in ((ops[0], [head, q, k]), (ops[-1], [head, q, d])):
        bindings = {item["slot"]: item["tensor_id"] for item in op["inputs"]}
        if op is ops[0]:
            left, right = array(client, bindings["q"], [head, q]), array(client, bindings["k"], [head, k])
            actual = float(raw[q, k])
        else:
            left, right = array(client, bindings["p"], [head, q]), array(client, bindings["v"], [head])[:, d]
            actual = float(pv[q, d])
        result = provenance(client, trace, op, op["outputs"][0]["slot"], coord)
        np.testing.assert_array_equal(result["a_values"], left)
        np.testing.assert_array_equal(result["b_values"], right)
        products = left.astype(np.float64) * right.astype(np.float64)
        np.testing.assert_array_equal(result["products"], products)
        np.testing.assert_array_equal(result["cumsum"], np.cumsum(products))
        assert result["k_len"] == len(products) and result["output_value"] == actual
        assert abs(result["cumsum"][-1] - actual) < 1e-4
        cells.append(dict(op=op["op_type"], coord=coord, count=len(products), actual=actual,
                          cumulative=result["cumsum"][-1], error=result["numerical_error"]))
    return dict(head=head, first_index=ops[0]["op_index"], last_index=ops[-1]["op_index"],
                max_row_error=float(row_error.max()), selected_row_sum=float(probs[q].sum(dtype=np.float64)),
                cells=cells)


def record(client, preset, model_id, prompt):
    if model_id is None:
        response = client.post("/api/models/load", json=dict(preset=preset, seed=42, name="3D 回放验收 · " + preset))
        response.raise_for_status()
        model_id = response.json()["model_id"]
    response = client.post("/api/traces/forward", json=dict(model_id=model_id, text=prompt))
    response.raise_for_status()
    trace = response.json()
    slots, supported = verify_slots(client, trace)
    probability = next(op for op in trace["ops"] if op["op_type"] == "attn.softmax_prob")
    heads = trace["tensors"][probability["outputs"][0]["tensor_id"]]["shape"][0]
    layers = sorted({op["layer_idx"] for op in trace["ops"] if op["layer_idx"] is not None})
    attention = [verify_attention(client, trace, layer, head) for layer in layers for head in range(heads)]
    return dict(model=preset, model_id=model_id, trace_id=trace["trace_id"], tokens=[t["display"] for t in trace["tokens"]],
                ops=trace["total_ops"], slots=slots, provenance_slots=supported, sampled=trace["next_token"]["display"],
                kinds=dict(sorted(Counter(op["op_type"] for op in trace["ops"]).items())),
                attention_cases=len(attention), max_row_error=max(a["max_row_error"] for a in attention),
                example=attention[min(1, heads - 1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", default="http://127.0.0.1:5173")
    parser.add_argument("--dense-id")
    parser.add_argument("--moe-id")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    with httpx.Client(base_url=args.origin, timeout=120, trust_env=False) as client:
        evidence = {}
        for name, instance in (("minimind-micro", args.dense_id), ("minimind-micro-moe", args.moe_id)):
            evidence[name] = record(client, name, instance, "春天来了，花会开")
        evidence["one_token"] = record(client, "minimind-micro", evidence["minimind-micro"]["model_id"], "春")
        assert len(evidence["one_token"]["tokens"]) == 1
        catalog = runpy.run_path(str(Path(__file__).resolve().parents[3] / "backend/app/tracer/ops_catalog.py"))["CATALOG"]
        covered = set(evidence["minimind-micro"]["kinds"]) | set(evidence["minimind-micro-moe"]["kinds"])
        assert covered == set(catalog), (set(catalog) - covered, covered - set(catalog))
    payload = json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(payload + "\n", encoding="utf-8")
    print(payload)
