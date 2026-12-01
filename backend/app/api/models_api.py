from fastapi import APIRouter, Depends, HTTPException, Query

from ..config import PROJECT_ROOT, SOURCE_FILE
from ..models.minimind_presets import presets
from ..schemas.model import LoadRequest, ModelSummary, ParameterInfo
from .runtime import Runtime, runtime


router = APIRouter()


@router.get("/models/presets")
def list_presets():
    return presets()


@router.get("/models", response_model=list[ModelSummary])
def list_models(state: Runtime = Depends(runtime)):
    return state.models.list()


@router.post("/models/load", response_model=ModelSummary)
def load(body: LoadRequest, state: Runtime = Depends(runtime)):
    return state.models.load(**body.model_dump(), vault=state.parameters)


@router.get("/models/{model_id}/parameters", response_model=list[ParameterInfo])
def parameters(model_id: str, state: Runtime = Depends(runtime)):
    return state.models.parameters(model_id, state.parameters)


@router.get("/source")
def source(file: str = SOURCE_FILE, start_line: int = Query(1, ge=1), end_line: int | None = Query(None, ge=1)):
    if file != SOURCE_FILE:
        raise HTTPException(404, "找不到指定的参考源码")
    lines = (PROJECT_ROOT / SOURCE_FILE).read_text(encoding="utf-8").splitlines()
    last = min(end_line or len(lines), len(lines))
    if start_line > last:
        raise ValueError("源码行号范围无效")
    return {
        "file": file,
        "start_line": start_line,
        "end_line": last,
        "lines": [{"line": i, "text": lines[i - 1]} for i in range(start_line, last + 1)],
    }
