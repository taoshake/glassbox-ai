from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="allow")


class WeightState(Contract):
    weight_origin: Literal["random", "checkpoint"] | None = None
    training_steps: int | None = Field(default=None, ge=0)
    trained_corpus: str | None = None


class RequestBody(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", strict=True)


class FormattedScalar(Contract):
    value: float | None
    special: Literal["-inf", "+inf", "nan"] | None


class IndexedValue(Contract):
    index: list[int]
    value: float


class Histogram(Contract):
    bin_edges: list[float]
    counts: list[int]


class TensorStats(Contract):
    numel: int
    finite_count: int
    neg_inf_count: int
    pos_inf_count: int
    nan_count: int
    min: float | None
    max: float | None
    mean: float | None
    std: float | None
    l1_norm: float | None
    l2_norm: float | None
    abs_max: float | None
    zero_ratio: float | None
    quantiles: dict[str, float | None]
    histogram: Histogram
    top_pos: list[IndexedValue]
    top_neg: list[IndexedValue]


class TensorRef(Contract):
    tensor_id: str
    name: str
    role: Literal["input", "activation", "parameter", "buffer", "mask", "logits", "probs", "gradient"]
    shape: list[int]
    axis_names: list[str]
    dtype: Literal["float32"]
    stats: TensorStats | None


class DeltaSummary(Contract):
    comparable: bool
    input_tensor_id: str | None = None
    output_tensor_id: str | None = None
    delta_tensor_id: str | None = None
    l2_diff: float | None = None
    mean_abs_diff: float | None = None
    max_abs_diff: float | None = None
    cosine_similarity: float | None = None
    norm_ratio: float | None = None
    top_changed: list[dict] | None = None


class DiffRequest(RequestBody):
    tensor_a_id: str
    tensor_b_id: str
