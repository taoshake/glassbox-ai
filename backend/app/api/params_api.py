from fastapi import APIRouter, Depends, Query

from ..tracer.param_analysis import neighbors, parameter_usage, spectrum
from .runtime import Runtime, runtime


router = APIRouter()


@router.get("/models/{model_id}/parameters/{param_name:path}/svd")
def svd(model_id: str, param_name: str, max_rank: int = Query(64, ge=1), state: Runtime = Depends(runtime)):
    return spectrum(state.models.get(model_id), param_name, max_rank)


@router.get("/models/{model_id}/embeddings/neighbors")
def embedding_neighbors(model_id: str, token_id: int | None = None, text: str | None = None,
                        top_k: int = Query(20, ge=1, le=100), state: Runtime = Depends(runtime)):
    return neighbors(state.models.get(model_id), state.tokenizer, token_id, text, top_k)


@router.get("/traces/{trace_id}/param-usage/{param_name:path}")
def usage(trace_id: str, param_name: str, state: Runtime = Depends(runtime)):
    summary, _ = state.trace(trace_id)
    return parameter_usage(state.models.get(summary["model_id"]), summary, param_name)
