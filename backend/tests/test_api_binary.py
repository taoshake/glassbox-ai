import json

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.config import MAX_SLICE_ELEMENTS, REFERENCE_DIR, SOURCE_FILE
from app.main import create_app


@pytest.fixture(scope="module")
def session():
    app = create_app()
    with TestClient(app) as client:
        model = ok(client.post("/api/models/load", json={"preset": "minimind-micro", "device": "cpu"}))
        summary = ok(client.post("/api/traces/forward", json={
            "model_id": model["model_id"], "text": "我爱数学",
            "sampling": {"top_k": 7, "top_p": 0.8, "seed": 131},
        }))
        yield client, app.state.runtime, model, summary


def ok(response):
    assert response.status_code == 200, response.text[:1000]
    return response.json()


def op_of(summary, name):
    return next(op for op in summary["ops"] if op["op_type"] == name)


def output(summary, name):
    return op_of(summary, name)["outputs"][0]["tensor_id"]


def check_binary(client, tid, expected, full_shape, offsets, **params):
    response = client.get(f"/api/tensors/{tid}/slice", params={"format": "binary", **params})
    assert response.status_code == 200, response.text[:100] if response.status_code != 200 else ""
    headers = response.headers
    assert headers["content-type"] == "application/octet-stream"
    assert headers["x-tensor-id"] == tid
    assert headers["x-tensor-dtype"] == "float32"
    for name, value in [("x-tensor-shape", full_shape), ("x-slice-shape", expected.shape),
                        ("x-slice-offsets", offsets)]:
        assert headers[name] == ",".join(map(str, value))
    finite = expected[np.isfinite(expected)]
    if finite.size:
        assert float(headers["x-min-finite"]) == finite.min()
        assert float(headers["x-max-finite"]) == finite.max()
    else:
        assert headers["x-min-finite"] == headers["x-max-finite"] == ""
    decoded = np.frombuffer(response.content, dtype="<f4").reshape(expected.shape)
    np.testing.assert_array_equal(decoded.view("<u4"), expected.astype("<f4", copy=False).view("<u4"))
    assert response.content == expected.astype("<f4", copy=False).tobytes(order="C")


def test_health_model_presets_parameter_tree_and_source(session):
    client, state, model, _ = session
    health = ok(client.get("/api/health"))
    assert health["status"] == "ok" and health["cuda_available"] == torch.cuda.is_available()
    assert health["active_models"] == health["cached_traces"] == 1
    presets = ok(client.get("/api/models/presets"))
    assert len(presets) == 6 and len({p["preset"] for p in presets}) == 6
    assert ok(client.get("/api/models")) == [model]
    rows = ok(client.get(f"/api/models/{model['model_id']}/parameters"))
    by_name = {p["param_name"]: p for p in rows}
    weights = state.models.get(model["model_id"]).state_dict()
    assert by_name.keys() == weights.keys()
    assert sum(row["numel"] for row in rows if row["tied_to"] is None) == model["total_params"]
    assert by_name["lm_head.weight"]["tied_to"] == "model.embed_tokens.weight"
    row = by_name["model.embed_tokens.weight"]
    table = weights[row["param_name"]].numpy()
    assert row["shape"] == list(table.shape) and row["axis_names"] == ["vocab", "hidden"]
    check_binary(client, row["tensor_id"], table[461:467, 1:8], table.shape, (461, 1),
                 row_start=461, row_end=467, col_start=1, col_end=8)
    source = ok(client.get("/api/source", params={"file": SOURCE_FILE, "start_line": 7, "end_line": 13}))
    lines = (REFERENCE_DIR / "model_minimind.py").read_text(encoding="utf-8").splitlines()
    assert source["lines"] == [{"line": n, "text": lines[n - 1]} for n in range(7, 14)]


def test_tokenization_summary_trajectory_and_provenance(session):
    client, state, _, summary = session
    result = ok(client.post("/api/tokenize", json={"text": "我爱数学", "trace_merges": True}))
    assert result["tokens"] == summary["tokens"]
    assert [t["id"] for t in result["tokens"]] == result["final_ids"] == [463, 2043, 2977]
    assert result["merges"]
    trace_url = f"/api/traces/{summary['trace_id']}"
    assert ok(client.get(trace_url)) == summary
    assert len(summary["next_token"]["top_candidates"]) == 20
    json.dumps(summary, allow_nan=False)
    checkpoints = ok(client.get(trace_url + "/trajectory", params={"token_idx": 1, "dims": "0,3,7"}))
    assert [p["op_type"] for p in checkpoints["points"]] == [
        "embed_lookup", "residual.add_attn", "residual.add_mlp", "residual.add_attn", "residual.add_mlp",
    ]
    all_hidden = ok(client.get(trace_url + "/trajectory", params={"stage": "all_hidden"}))
    assert len(all_hidden["points"]) > len(checkpoints["points"])
    for point in checkpoints["points"]:
        row = state.vault_for(point["tensor_id"]).array(point["tensor_id"])[1]
        assert point["values"] == row[[0, 3, 7]].tolist()
        assert point["l2_norm"] == pytest.approx(np.linalg.norm(row.astype("float64")))
    op = op_of(summary, "attn.q_proj")
    detail = ok(client.post(trace_url + f"/ops/{op['op_id']}/provenance", json={
        "output_coord": [1, 3], "top_k_contributors": 2,
    }))
    assert detail["kind"] == "matmul" and len(detail["top_positive"]) <= 2
    assert abs(sum(detail["products"]) - detail["output_value"]) < 1e-4


def test_activation_slices_and_masked_scalar(session):
    client, state, _, summary = session
    for name, axes in [("embed_lookup", {}), ("attn.rope_q", {"fixed_axes": "0"}),
                       ("attn.causal_mask", {"fixed_axes": '{"head": 0}'})]:
        tid = output(summary, name)
        original = state.vault_for(tid).array(tid)
        plane = original[0] if axes else original
        check_binary(client, tid, plane[0:3, 1:3], original.shape, (0, 1),
                     row_end=3, col_start=1, col_end=3, **axes)
    meta = ok(client.get(f"/api/tensors/{tid}/meta"))
    assert meta["stats"]["neg_inf_count"] == 12
    scalar = ok(client.get(f"/api/tensors/{tid}/value", params={"coord": "0,0,1"}))
    assert scalar["value"] is None and scalar["special"] == "-inf"
    debug = ok(client.get(f"/api/tensors/{tid}/slice", params={"fixed_axes": "[0]", "format": "json"}))
    assert debug["values"][0][1] == {"value": None, "special": "-inf"}
    op = op_of(summary, "attn.causal_mask")
    prov = ok(client.post(f"/api/traces/{summary['trace_id']}/ops/{op['op_id']}/provenance",
                          json={"output_coord": [0, 0, 1]}))
    assert prov["output_value"] is None and prov["special"] == "-inf"


def test_ieee_payloads_nonleading_axes_and_downsampling(session):
    client, state, _, _ = session
    bits = np.array([0x7fc01234, 0xff800000, 0x7f800000, 0x80000000, 0, 1, 0x3f800000, 0xbf800000],
                    dtype="<u4")
    array = bits.view("<f4").reshape(2, 2, 2, 1)
    tid = "test:edge_values"
    state.parameters.add(tid, torch.from_numpy(array), "IEEE 754", ["a", "b", "c", "d"])
    check_binary(client, tid, array[:, 0, :, 0], array.shape, (0, 0), fixed_axes='{"1":0,"3":0}')
    check_binary(client, tid, array[0, 0, :, 0], array.shape, (0,), fixed_axes='[0,0,null,0]')
    check_binary(client, tid, array[1, 1, 0:2:2, :], array.shape, (0, 0),
                 fixed_axes="1,1", downsample=2)
    stats = ok(client.get(f"/api/tensors/{tid}/meta"))["stats"]
    assert [stats[k] for k in ("finite_count", "neg_inf_count", "pos_inf_count", "nan_count")] == [5, 1, 1, 1]
    assert sum(stats["histogram"]["counts"]) == 5 and len(stats["histogram"]["bin_edges"]) == 65
    assert stats["mean"] == pytest.approx(array[np.isfinite(array)].astype("float64").mean())
    scalar = ok(client.get(f"/api/tensors/{tid}/value", params={"coord": "0,0,0,0"}))
    assert scalar["special"] == "nan" and scalar["value"] is None
    with np.errstate(invalid="ignore"):
        expected = array - array
    delta = ok(client.post("/api/tensors/diff", json={"tensor_a_id": tid, "tensor_b_id": tid}))
    check_binary(client, delta["delta_tensor_id"], expected[0, 1], array.shape, (0, 0), fixed_axes="0,1")
    nan = ok(client.get(f"/api/tensors/{delta['delta_tensor_id']}/meta"))["stats"]
    assert nan["nan_count"] == 3 and delta["l2_diff"] == 0


def test_diff_matches_tensor_subtraction(session):
    client, state, _, summary = session
    a = output(summary, "residual.add_attn")
    b = output(summary, "residual.add_mlp")
    result = ok(client.post("/api/tensors/diff", json={"tensor_a_id": a, "tensor_b_id": b}))
    expected = state.vault_for(b).array(b) - state.vault_for(a).array(a)
    assert result["comparable"] and result["l2_diff"] == pytest.approx(np.linalg.norm(expected))
    check_binary(client, result["delta_tensor_id"], expected, expected.shape, (0, 0))
    mismatch = ok(client.post("/api/tensors/diff", json={"tensor_a_id": a, "tensor_b_id": output(summary, "lm_head.proj")}))
    assert not mismatch["comparable"] and mismatch["delta_tensor_id"] is None


def test_invalid_coordinates_empty_inputs_and_oversize_requests(session):
    client, _, model, summary = session
    tid = output(summary, "attn.rope_q")
    path = f"/api/tensors/{tid}/slice"
    for params in [{}, {"fixed_axes": "7"}, {"fixed_axes": "0", "downsample": 0},
                   {"fixed_axes": "[false]"}, {"fixed_axes": "0", "row_start": 9}]:
        assert client.get(path, params=params).status_code == 422
    assert client.get(f"/api/tensors/{tid}/value", params={"coord": "0,1"}).status_code == 422
    assert client.get(f"/api/tensors/{output(summary, 'lm_head.proj')}/slice", params={"format": "json"}).status_code == 422
    assert client.get("/api/tensors/missing/meta").status_code == 404
    assert client.get("/api/source", params={"file": "backend/app/main.py"}).status_code == 404
    assert client.post("/api/traces/forward", json={"model_id": model["model_id"], "text": ""}).status_code == 422
    assert client.post("/api/traces/forward", json={"model_id": model["model_id"], "text": "a",
                                                    "sampling": {"temperature": 0}}).status_code == 422


def test_large_tensor_can_be_read_in_bounded_tiles(session):
    client, state, _, _ = session
    tid = "test:large_matrix"
    data = torch.arange(MAX_SLICE_ELEMENTS + 1024, dtype=torch.float32).reshape(-1, 1024)
    state.parameters.add(tid, data, "分页切片测试", ["row", "column"])
    assert client.get(f"/api/tensors/{tid}/slice").status_code == 422
    check_binary(client, tid, data[-3:, 13:21].numpy(), data.shape, (data.shape[0] - 3, 13),
                 row_start=data.shape[0] - 3, col_start=13, col_end=21)


def test_all_hidden_trajectory_uses_expert_local_rows():
    app = create_app()
    with TestClient(app) as client:
        model = ok(client.post("/api/models/load", json={
            "preset": "minimind-micro-moe", "device": "cpu", "config_overrides": {"num_hidden_layers": 1},
        }))
        trace = ok(client.post("/api/traces/forward", json={"text": "我爱数学", "model_id": model["model_id"]}))
        url = f"/api/traces/{trace['trace_id']}/trajectory"
        points = ok(client.get(url, params={"stage": "all_hidden", "token_idx": 2, "dims": "0,4"}))["points"]
        experts = [p for p in points if p["op_type"] == "moe.expert.down_proj"]
        assert len(experts) == 2
        for point in experts:
            op = next(op for op in trace["ops"] if op["op_id"] == point["op_id"])
            row = op["attributes"]["routed_tokens"].index(2)
            assert point["row_index"] == row
            tid = point["tensor_id"]
            assert point["values"] == app.state.runtime.vault_for(tid).array(tid)[row, [0, 4]].tolist()


def test_lru_refreshes_tensor_reads_and_releases_entire_trace():
    app = create_app(cache_capacity=2)
    with TestClient(app) as client:
        model = ok(client.post("/api/models/load", json={"device": "cpu", "config_overrides": {"num_hidden_layers": 1}}))
        def forward(text):
            return ok(client.post("/api/traces/forward", json={"text": text, "model_id": model["model_id"]}))
        first, second = forward("我"), forward("爱")
        a, b = (output(trace, "embed_lookup") for trace in (first, second))
        result = ok(client.post("/api/tensors/diff", json={"tensor_a_id": a, "tensor_b_id": b}))
        expected = app.state.runtime.vault_for(b).array(b) - app.state.runtime.vault_for(a).array(a)
        check_binary(client, result["delta_tensor_id"], expected, expected.shape, (0, 0))
        assert client.get(f"/api/tensors/{a}/meta").status_code == 200
        third = forward("数学")
        assert client.get(f"/api/traces/{second['trace_id']}").status_code == 404
        assert client.get(f"/api/tensors/{b}/meta").status_code == 404
        assert client.get(f"/api/traces/{third['trace_id']}").status_code == 200
        assert client.get(f"/api/tensors/{a}/meta").status_code == 200
        assert ok(client.get("/api/health"))["cached_traces"] == 2
