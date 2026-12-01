from typing import Literal

from pydantic import Field

from .common import Contract, RequestBody, TensorRef


class OptimizerOptions(RequestBody):
    lr: float = Field(0.001, gt=0)
    weight_decay: float = Field(0.01, ge=0)
    grad_clip: float = Field(1.0, gt=0)


class BackwardRequest(OptimizerOptions):
    model_id: str
    text: str = Field(min_length=1)
    add_bos: bool = False
    beta1: float = Field(0.9, ge=0, lt=1)
    beta2: float = Field(0.999, ge=0, lt=1)
    eps: float = Field(1e-8, gt=0)
    step_num: int = Field(1, ge=1, le=1000000)
    apply_update: bool = False


class BackwardTraceSummary(Contract):
    backward_id: str
    model_id: str
    text: str
    tokens: list[dict]
    ce_loss: float
    aux_loss: float
    total_loss: float
    per_token_loss: list[dict]
    grad_global_norm_before_clip: float
    grad_global_norm_after_clip: float
    clip_coef: float
    backward_ops: list[dict]
    adamw_params: list[dict]
    tensors: dict[str, TensorRef]


class CellRequest(RequestBody):
    param_name: str
    coord: list[int]


class SessionRequest(OptimizerOptions):
    model_id: str | None = None
    preset: Literal['minimind-micro', 'minimind-lab'] = 'minimind-micro'
    device: str = 'auto'
    corpus_id: str = 'seasons'
    custom_text: str | None = Field(None, min_length=1)
    batch_size: int = Field(2, ge=1, le=64)
    seq_len: int = Field(16, ge=2, le=512)
    total_steps: int = Field(100, ge=1, le=10000)
    snapshot_interval: int = Field(10, ge=1)
    sample_prompt: str = Field('春', min_length=1)
    snapshot_layer: int = Field(0, ge=0)


class StepRequest(RequestBody):
    n: int = Field(1, ge=1, le=200)


class ControlRequest(RequestBody):
    action: Literal['start', 'pause', 'stop']
