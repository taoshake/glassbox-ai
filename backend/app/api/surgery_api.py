from fastapi import APIRouter, Depends

from ..schemas.surgery import SurgeryRequest, SurgeryResult
from ..tracer.surgery import run_surgery
from .runtime import Runtime, runtime


router = APIRouter()


@router.post("/surgery/run", response_model=SurgeryResult)
def run(body: SurgeryRequest, state: Runtime = Depends(runtime)):
    return run_surgery(state, body)
