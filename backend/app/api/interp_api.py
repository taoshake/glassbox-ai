from fastapi import APIRouter, Depends

from ..schemas.interp import DLARequest, LensRequest, PatchRequest, PrecisionRequest
from ..tracer import interp
from .runtime import Runtime, runtime


router = APIRouter(prefix='/interp')


@router.post('/logit-lens')
def lens(body: LensRequest, state: Runtime = Depends(runtime)):
    return interp.logit_lens(state, body)


@router.post('/dla')
def dla(body: DLARequest, state: Runtime = Depends(runtime)):
    return interp.dla(state, body)


@router.post('/activation-patching')
def patching(body: PatchRequest, state: Runtime = Depends(runtime)):
    return interp.activation_patching(state, body)


@router.post('/precision-compare')
def precision(body: PrecisionRequest, state: Runtime = Depends(runtime)):
    return interp.precision_compare(state, body)
