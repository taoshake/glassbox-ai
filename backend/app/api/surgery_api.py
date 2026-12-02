from fastapi import APIRouter, Depends

from ..schemas.surgery import SurgeryRequest, SurgeryResult
from ..tracer.surgery import run_surgery
from ..tracer.backward_tracer import model_lock
from .runtime import Runtime, runtime


router = APIRouter()


@router.post("/surgery/run", response_model=SurgeryResult)
def run(body: SurgeryRequest, state: Runtime = Depends(runtime)):
    with model_lock(state, body.model_id):
        return run_surgery(state, body)
