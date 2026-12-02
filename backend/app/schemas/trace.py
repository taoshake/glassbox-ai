from typing import Any

from pydantic import Field, model_validator

from .common import Contract, DeltaSummary, RequestBody, TensorRef, WeightState


class Sampling(RequestBody):
    temperature: float = 0.85
    top_k: int = Field(50, ge=0)
    top_p: float = Field(0.85, ge=0, le=1)
    repetition_penalty: float = Field(1.0, gt=0)
    do_sample: bool = True
    seed: int = Field(42, ge=-(2**63), le=2**64 - 1)

    @model_validator(mode="after")
    def check_temperature(self):
        if self.do_sample and self.temperature <= 0:
            raise ValueError("随机采样温度必须大于零")
        return self


class TokenizeRequest(RequestBody):
    text: str
    add_bos: bool = False
    trace_merges: bool = True


class ForwardRequest(RequestBody):
    model_id: str
    text: str
    add_bos: bool = False
    sampling: Sampling = Field(default_factory=Sampling)


class Token(Contract):
    id: int
    token: str
    display: str
    utf8_bytes: list[int]
    byte_length: int


class Slot(Contract):
    slot: str
    tensor_id: str


class ParameterSlot(Slot):
    param_name: str


class SourceRef(Contract):
    file: str
    start_line: int
    end_line: int


class OpRecord(Contract):
    op_index: int
    op_id: str
    op_type: str
    display_name: str
    category: str
    layer_idx: int | None
    block: str
    parent_group: str
    formula_latex: str
    zh_explain: str
    source_ref: SourceRef
    inputs: list[Slot]
    params: list[ParameterSlot]
    outputs: list[Slot]
    attributes: dict[str, Any]
    delta: DeltaSummary
    supports_provenance: bool
    duration_ms: float


class TraceSummary(WeightState):
    trace_id: str
    model_id: str
    text: str
    tokens: list[Token]
    total_ops: int
    ops: list[OpRecord]
    tensors: dict[str, TensorRef]
    next_token: dict[str, Any]
    timing_ms: float
