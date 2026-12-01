from typing import Literal

from pydantic import Field, NonNegativeInt, model_validator

from .common import Contract, DeltaSummary, RequestBody
from .trace import ForwardRequest


class Edit(RequestBody):
    mode: Literal["set", "add", "scale"]
    value: float = Field(ge=-3.4028234663852886e38, le=3.4028234663852886e38)


class WeightEdit(Edit):
    param_name: str
    coord: list[NonNegativeInt]


class ActivationEdit(Edit):
    op_type: str
    layer_idx: NonNegativeInt | None = None
    coord: list[NonNegativeInt] | None = None


class Ablation(RequestBody):
    kind: Literal["head", "attn", "mlp", "layer", "expert"]
    layer_idx: NonNegativeInt
    head_idx: NonNegativeInt | None = None
    expert_idx: NonNegativeInt | None = None

    @model_validator(mode="after")
    def check_indices(self):
        if ((self.kind == "head") != (self.head_idx is not None)
                or (self.kind == "expert") != (self.expert_idx is not None)):
            raise ValueError("消融类型与注意力头或专家编号不符")
        return self


class SurgeryRequest(ForwardRequest):
    baseline_trace_id: str | None = None
    weight_edits: list[WeightEdit] = Field(default_factory=list)
    activation_edits: list[ActivationEdit] = Field(default_factory=list)
    ablations: list[Ablation] = Field(default_factory=list)


class CheckpointDelta(DeltaSummary):
    op_type: str
    layer_idx: int | None
    block: str


class LogitDelta(DeltaSummary):
    top_increases: list[dict]
    top_decreases: list[dict]


class SurgeryResult(Contract):
    baseline_trace_id: str
    edited_trace_id: str
    applied_edits_summary: dict[str, int]
    layer_diffs: list[CheckpointDelta]
    logit_diff: LogitDelta
    baseline_top_tokens: list[dict]
    edited_top_tokens: list[dict]
