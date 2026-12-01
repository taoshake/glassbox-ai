import json
import re
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, Query, Response

from ..schemas.common import DeltaSummary, DiffRequest, FormattedScalar, TensorRef
from ..tracer.vault import formatted_scalar, json_number
from .runtime import Runtime, runtime


SLICE_HEADERS = (
    "X-Tensor-Id", "X-Tensor-Shape", "X-Slice-Shape", "X-Slice-Offsets",
    "X-Tensor-Dtype", "X-Min-Finite", "X-Max-Finite",
)
router = APIRouter()


def _integer(value):
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value).strip()):
        raise ValueError("坐标必须是非负整数")
    return int(value)


def _fixed_axes(raw, names):
    if raw is None or not raw.strip():
        return {}
    try:
        spec = json.loads(raw)
    except ValueError:
        spec = raw.split(",")
    if isinstance(spec, dict):
        result = {}
        for key, value in spec.items():
            axis = names.index(key) if key in names else _integer(key)
            if axis in result:
                raise ValueError("同一轴只能固定一次")
            result[axis] = _integer(value)
        return result
    if not isinstance(spec, list):
        spec = [spec]
    return {i: _integer(value) for i, value in enumerate(spec) if value is not None}


def _csv(values):
    return ",".join(map(str, values))


@router.get("/tensors/{tensor_id}/meta", response_model=TensorRef)
def meta(tensor_id: str, state: Runtime = Depends(runtime)):
    return state.vault_for(tensor_id).meta(tensor_id)


@router.get("/tensors/{tensor_id}/value", response_model=FormattedScalar)
def value(tensor_id: str, coord: str, state: Runtime = Depends(runtime)):
    array = state.vault_for(tensor_id).array(tensor_id)
    indices = tuple(_integer(x) for x in coord.split(","))
    if len(indices) != array.ndim or any(i >= n for i, n in zip(indices, array.shape)):
        raise ValueError("坐标的维数或索引超出张量范围")
    return {"tensor_id": tensor_id, "coord": indices, **formatted_scalar(array[indices])}


@router.get("/tensors/{tensor_id}/slice", responses={
    200: {
        "description": "小端 float32 切片，或用于调试的小块 JSON",
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        "headers": {name: {"schema": {"type": "string"}} for name in SLICE_HEADERS},
    },
})
def tensor_slice(
    tensor_id: str, fixed_axes: str | None = None,
    row_start: int | None = Query(None, ge=0), row_end: int | None = Query(None, ge=0),
    col_start: int | None = Query(None, ge=0), col_end: int | None = Query(None, ge=0),
    downsample: int = Query(1, ge=1), format: Literal["binary", "json"] = "binary",
    state: Runtime = Depends(runtime),
):
    vault = state.vault_for(tensor_id)
    ref = vault.meta(tensor_id, include_stats=False)
    axes = _fixed_axes(fixed_axes, ref["axis_names"])
    data, offsets = vault.slice(tensor_id, axes, row_start, row_end, col_start, col_end, downsample)
    if format == "json":
        if data.size > 256:
            raise ValueError("JSON 切片最多支持 256 个元素，大切片请使用二进制格式")
        values = ([json_number(x) for x in data] if data.ndim == 1
                  else [[json_number(x) for x in row] for row in data])
        return {"tensor_id": tensor_id, "shape": data.shape, "offsets": offsets, "values": values}
    finite = data[np.isfinite(data)]
    headers = {
        "X-Tensor-Id": tensor_id,
        "X-Tensor-Shape": _csv(ref["shape"]),
        "X-Slice-Shape": _csv(data.shape),
        "X-Slice-Offsets": _csv(offsets),
        "X-Tensor-Dtype": "float32",
        "X-Min-Finite": str(float(finite.min())) if finite.size else "",
        "X-Max-Finite": str(float(finite.max())) if finite.size else "",
    }
    return Response(data.tobytes(), media_type="application/octet-stream", headers=headers)


@router.post("/tensors/diff", response_model=DeltaSummary)
def diff(body: DiffRequest, state: Runtime = Depends(runtime)):
    return state.diff(body.tensor_a_id, body.tensor_b_id)
