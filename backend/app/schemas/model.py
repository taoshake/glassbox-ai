from typing import Any

from pydantic import Field

from .common import Contract, RequestBody, TensorStats, WeightState


class LoadRequest(RequestBody):
    preset: str = "minimind-micro"
    config_overrides: dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(default=42, ge=-(2**63), le=2**64 - 1)
    device: str = "auto"
    checkpoint_path: str | None = None
    name: str | None = None


class ModelSummary(WeightState):
    model_id: str
    name: str
    device: str
    config: dict[str, Any]
    total_params: int
    active_params: int
    param_count_breakdown: dict[str, int]


class ParameterInfo(Contract):
    param_name: str
    tensor_id: str
    shape: list[int]
    axis_names: list[str]
    dtype: str
    numel: int
    layer_idx: int | None
    module_group: str
    tied_to: str | None
    stats: TensorStats | None
