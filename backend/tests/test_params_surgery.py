import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import create_app
from app.tracer.param_analysis import neighbors, spectrum


def ok(response):
    assert response.status_code == 200, response.text[:500]
    return response.json()


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA 不可用"))])
def session(request):
    app = create_app()
    with TestClient(app) as client:
        state = app.state.runtime
        model = ok(client.post("/api/models/load", json={"device": request.param}))
        body = {"model_id": model["model_id"], "text": "我爱数学", "sampling": {"do_sample": False}}
        baseline = ok(client.post("/api/traces/forward", json=body))
        yield client, state, {**body, "baseline_trace_id": baseline["trace_id"]}


def record(summary, kind, layer=None):
    return next(op for op in summary["ops"] if (op["op_type"], op["layer_idx"]) == (kind, layer))


def output(entry, kind, layer=None):
    summary, vault = entry
    return vault.array(record(summary, kind, layer)["outputs"][0]["tensor_id"])


def test_spectrum(session):
    client, state, body = session
    model_id = body["model_id"]
    name = "model.layers.0.self_attn.q_proj.weight"
    prefix = f"/api/models/{model_id}/parameters"
    data = ok(client.get(f"{prefix}/{name}/svd?max_rank=5"))
    matrix = state.models.get(model_id).get_parameter(name).detach().cpu().double().numpy()
    singular = np.linalg.svd(matrix, compute_uv=False)
    probs = singular / singular.sum()
    np.testing.assert_allclose(data["singular_values"], singular[:5], rtol=1e-10)
    np.testing.assert_allclose(data["cumulative_energy"], np.cumsum(singular**2)[:5] / sum(singular**2))
    assert data["effective_rank"] == pytest.approx(np.exp(-sum(probs * np.log(probs))))
    assert data["condition_number"] == pytest.approx(singular[0] / singular[-1])
    np.testing.assert_allclose(data["row_norms"]["values"], np.linalg.norm(matrix, axis=1))
    vector = ok(client.get(f"{prefix}/model.norm.weight/svd"))
    assert vector["is_1d"] and vector["stats"]["numel"] == len(vector["values_preview"])


def test_neighbors_and_usage(session):
    client, state, body = session
    model_id = body["model_id"]
    url = f"/api/models/{model_id}/embeddings/neighbors"
    data = ok(client.get(url, params={"text": body["text"], "top_k": 7}))
    query = state.tokenizer.encode(body["text"])[0]
    assert data == ok(client.get(url, params={"token_id": query, "top_k": 7}))
    rows = data["neighbors"]
    assert len(rows) == 7 and rows[0]["token_id"] == query and rows[0]["l2_distance"] == 0
    assert rows[0]["cosine_similarity"] == pytest.approx(1.)
    assert rows == sorted(rows, key=lambda row: -row["cosine_similarity"])
    assert len(data["farthest"]) == 5 and data["farthest"][0]["cosine_similarity"] < 0
    prefix = f"/api/traces/{body['baseline_trace_id']}/param-usage"
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        assert [op["op_type"] for op in ok(client.get(f"{prefix}/{name}"))["ops"]] == ["embed_lookup", "lm_head.proj"]
    ops = ok(client.get(f"{prefix}/model.layers.1.self_attn.q_proj.weight"))["ops"]
    assert [(op["op_type"], op["layer_idx"]) for op in ops] == [("attn.q_proj", 1)]


def test_zero_spectrum_and_tied_neighbors(session):
    _, state, body = session
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.embed_tokens = torch.nn.Embedding.from_pretrained(
        torch.zeros(8, 4, device=state.models.get(body["model_id"]).device))
    data = spectrum(model, "model.embed_tokens.weight", 2)
    assert data["singular_values"] == data["cumulative_energy"] == [0., 0.]
    assert data["effective_rank"] == data["condition_number"] == 0.
    result = neighbors(model, state.tokenizer, 6, None, 1)["neighbors"]
    assert result[0]["token_id"] == 6 and result[0]["norm"] == result[0]["cosine_similarity"] == 0.


def test_weight_isolation_and_published_deltas(session):
    client, state, body = session
    model = state.models.get(body["model_id"])
    weights = {name: value.clone() for name, value in model.named_parameters()}
    name = "model.layers.1.self_attn.o_proj.weight"
    result = ok(client.post("/api/surgery/run", json={**body, "weight_edits": [
        {"param_name": name, "coord": [0, 0], "mode": "add", "value": 1.}]}))
    assert all(torch.equal(weights[name], value) for name, value in model.named_parameters())
    assert result["baseline_trace_id"] == body["baseline_trace_id"]
    edited = ok(client.get(f"/api/traces/{result['edited_trace_id']}"))
    param_id = record(edited, "attn.o_proj", 1)["params"][0]["tensor_id"]
    assert state.vault_for(param_id).array(param_id)[0, 0] == (weights[name][0, 0] + 1).item()
    diffs = result["layer_diffs"]
    assert len(diffs) == 7 and all(row["l2_diff"] == 0 for row in diffs[:3])
    assert all(row["l2_diff"] > 0 for row in diffs[3:])
    for row in [*diffs, result["logit_diff"]]:
        baseline_id, edited_id, delta_id = [row[key] for key in ("input_tensor_id", "output_tensor_id", "delta_tensor_id")]
        expected = state.vault_for(edited_id).array(edited_id) - state.vault_for(baseline_id).array(baseline_id)
        response = client.get(f"/api/tensors/{delta_id}/slice")
        assert response.status_code == 200 and response.content == expected.astype("<f4").tobytes()
    assert len(result["baseline_top_tokens"]) == len(result["edited_top_tokens"]) == 10
    for key, sign in (("top_increases", 1), ("top_decreases", -1)):
        rows = result["logit_diff"][key]
        assert len(rows) == 15 and all(sign * row["prob_delta"] > 0 for row in rows)
        assert rows == sorted(rows, key=lambda row: -sign * row["prob_delta"])


@pytest.mark.parametrize("kind", ["head", "attn", "mlp", "layer"])
def test_ablation(session, kind):
    client, state, body = session
    ablation = {"kind": kind, "layer_idx": 0, **({"head_idx": 1} if kind == "head" else {})}
    result = ok(client.post("/api/surgery/run", json={**body, "ablations": [ablation]}))
    edited = state.trace(result["edited_trace_id"])
    if kind == "head":
        heads = output(edited, "attn.pv_matmul", 0)
        assert not heads[1].any()
        np.testing.assert_array_equal(heads[0], output(state.trace(body["baseline_trace_id"]), "attn.pv_matmul", 0)[0])
    if kind in {"attn", "layer"}:
        np.testing.assert_array_equal(output(edited, "embed_lookup"), output(edited, "residual.add_attn", 0))
    if kind in {"mlp", "layer"}:
        np.testing.assert_array_equal(output(edited, "residual.add_attn", 0), output(edited, "residual.add_mlp", 0))
    assert result["logit_diff"]["l2_diff"] > 0


def test_expert_ablation(session):
    client, state, body = session
    device = state.models.get(body["model_id"]).device.type
    model = ok(client.post("/api/models/load", json={"device": device, "preset": "minimind-micro-moe"}))
    request = {"model_id": model["model_id"], "text": body["text"]}
    baseline = ok(client.post("/api/traces/forward", json=request))
    expert = record(baseline, "moe.expert.down_proj", 0)["attributes"]["expert_idx"]
    result = ok(client.post("/api/surgery/run", json={**request, "baseline_trace_id": baseline["trace_id"],
        "ablations": [{"kind": "expert", "layer_idx": 0, "expert_idx": expert}]}))
    assert not output(state.trace(result["edited_trace_id"]), "moe.expert.down_proj", 0).any()
    assert result["layer_diffs"][1]["l2_diff"] == 0 < result["layer_diffs"][2]["l2_diff"]


def test_activation_edits_and_validation(session):
    client, state, body = session
    target = {"op_type": "residual.add_attn", "layer_idx": 0}
    edits = [{**target, "mode": "set", "value": 2},
             {**target, "mode": "add", "value": 3, "coord": [0, 1]},
             {**target, "mode": "scale", "value": -1, "coord": [0, 1]}]
    result = ok(client.post("/api/surgery/run", json={**body, "baseline_trace_id": None, "activation_edits": edits}))
    actual = output(state.trace(result["edited_trace_id"]), "residual.add_attn", 0)
    expected = np.full_like(actual, 2)
    expected[0, 1] = -5
    np.testing.assert_array_equal(actual, expected)
    assert result["logit_diff"]["l2_diff"] > 0
    for invalid in ({"text": "其他文本"}, {"ablations": [{"kind": "head", "head_idx": 99, "layer_idx": 0}]},
                    {"activation_edits": [{**edits[0], "coord": [999]}]}):
        assert client.post("/api/surgery/run", json={**body, **invalid}).status_code == 422
