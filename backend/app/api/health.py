import platform

import torch
from fastapi import APIRouter, Depends

from ..config import VERSION
from .runtime import Runtime, runtime


router = APIRouter()


@router.get("/health")
def health(state: Runtime = Depends(runtime)):
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "status": "ok",
        "version": VERSION,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "cuda_available": gpu is not None,
        "gpu_name": gpu.name if gpu else None,
        "vram_total_mb": gpu.total_memory // (1024**2) if gpu else 0,
        "active_models": len(state.models.list()),
        "cached_traces": state.trace_count,
    }
