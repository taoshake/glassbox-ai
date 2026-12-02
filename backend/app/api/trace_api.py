from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, Query

from ..schemas.provenance import ProvenanceRequest, ProvenanceResult
from ..schemas.trace import ForwardRequest, TokenizeRequest, TraceSummary
from ..tracer.minimind_tracer import InstrumentedMiniMind
from ..tracer.backward_tracer import model_lock
from ..tracer.provenance import provenance
from ..tracer.vault import TensorVault, json_number
from .runtime import Runtime, runtime


router = APIRouter()


@router.post("/tokenize")
def tokenize(body: TokenizeRequest, state: Runtime = Depends(runtime)):
    return state.tokenizer.tokenize(body.text, body.add_bos, body.trace_merges)


@router.post("/traces/forward", response_model=TraceSummary)
def forward(body: ForwardRequest, state: Runtime = Depends(runtime)):
    model = state.models.get(body.model_id)
    tokens = state.tokenizer.tokenize(body.text, body.add_bos, False)["tokens"]
    ids = [t["id"] for t in tokens]
    if not ids:
        raise ValueError("输入至少需要一个词元，可填写文本或启用起始词元")
    if len(ids) > model.config.max_position_embeddings:
        raise ValueError("输入词元数量超过模型的位置编码长度")
    if max(ids) >= model.config.vocab_size:
        raise ValueError("输入词元编号超出模型词表范围")
    vault = TensorVault(parent=state.parameters)
    tracer = InstrumentedMiniMind(model, vault, body.model_id)
    with model_lock(state, body.model_id):
        summary = tracer.run(ids, tokens, body.sampling.model_dump(), text=body.text)
        summary.update(state.models.weight_state(body.model_id))
    state.publish_trace(summary, vault)
    return summary


@router.get("/traces/{trace_id}", response_model=TraceSummary)
def trace(trace_id: str, state: Runtime = Depends(runtime)):
    return state.trace(trace_id)[0]


@router.post("/traces/{trace_id}/ops/{op_id}/provenance", response_model=ProvenanceResult)
def explain(trace_id: str, op_id: str, body: ProvenanceRequest, state: Runtime = Depends(runtime)):
    summary, vault = state.trace(trace_id)
    return provenance(summary, vault, op_id, **body.model_dump(exclude_none=True))


@router.get("/traces/{trace_id}/trajectory")
def trajectory(
    trace_id: str,
    token_idx: int = Query(0, ge=0),
    dims: str = "0,1,2,3",
    stage: Literal["residual", "all_hidden"] = "residual",
    state: Runtime = Depends(runtime),
):
    summary, vault = state.trace(trace_id)
    try:
        dimensions = [int(part) for part in dims.split(",")]
    except ValueError as exc:
        raise ValueError("维度应为用逗号分隔的整数") from exc
    hidden_size = state.models.get(summary["model_id"]).config.hidden_size
    if min(dimensions) < 0 or max(dimensions) >= hidden_size or token_idx >= len(summary["tokens"]):
        raise ValueError("轨迹坐标超出张量范围")
    points = []
    previous = None
    for op in summary["ops"]:
        tid = op["outputs"][0]["tensor_id"]
        row_index = token_idx
        if stage == "residual":
            if op["op_type"] not in {"embed_lookup", "residual.add_attn", "residual.add_mlp"}:
                continue
        else:
            axes = summary["tensors"][tid]["axis_names"]
            if axes == ["routed_token", "hidden"]:
                routed = op["attributes"]["routed_tokens"]
                if token_idx not in routed:
                    continue
                row_index = routed.index(token_idx)
            elif axes != ["token", "hidden"]:
                continue
        row = vault.array(tid)[row_index]
        norm = float(np.linalg.norm(row.astype(np.float64)))
        points.append({
            "op_id": op["op_id"],
            "op_type": op["op_type"],
            "layer_idx": op["layer_idx"],
            "tensor_id": tid,
            "row_index": row_index,
            "values": [json_number(row[d]) for d in dimensions],
            "l2_norm": json_number(norm),
            "l2_change": None if previous is None else json_number(norm - previous),
        })
        previous = norm
    return {"trace_id": trace_id, "token_idx": token_idx, "dims": dimensions, "stage": stage, "points": points}
