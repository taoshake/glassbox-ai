from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt

from .common import Contract, FormattedScalar, RequestBody


class ProvenanceRequest(RequestBody):
    output_coord: list[NonNegativeInt]
    top_k_contributors: int = Field(32, ge=0)
    output_slot: str | None = None


class CellResult(Contract):
    """非有限标量使用空值和对应的 *_special 字段，输出值另有 special 标记。"""

    output_coord: list[NonNegativeInt]
    output_slot: str
    output_value: float | None
    special: Literal["-inf", "+inf", "nan"] | None = None
    formula_substituted: str
    reconstructed_sum: float | None
    numerical_error: float | None


# 数组中的非有限分量使用独立的 FormattedScalar 对象保留其类别。
ScalarVector = list[float | FormattedScalar]


class ProductContribution(Contract):
    k: NonNegativeInt
    a: float | None
    b: float | None
    product: float | None


class MatmulResult(CellResult):
    kind: Literal["matmul"]
    k_len: NonNegativeInt
    a_label: str
    b_label: str
    a_values: ScalarVector
    b_values: ScalarVector
    products: ScalarVector
    cumsum: ScalarVector
    top_positive: list[ProductContribution]
    top_negative: list[ProductContribution]


class SquareContribution(Contract):
    dim_idx: NonNegativeInt
    x_sq: float | None


class RMSNormResult(CellResult):
    kind: Literal["rmsnorm"]
    token_idx: NonNegativeInt
    dim_idx: NonNegativeInt
    x_val: float | None
    x_sq: float | None
    mean_sq: float | None
    eps: float
    rms: float | None
    rsqrt: float | None
    x_norm: float | None
    gamma: float | None
    y_val: float | None
    all_x_sq_top_contributors: list[SquareContribution]


class RoPEResult(CellResult):
    kind: Literal["rope"]
    head_idx: NonNegativeInt
    token_idx: NonNegativeInt
    pair_idx: NonNegativeInt
    dim_a: NonNegativeInt
    dim_b: NonNegativeInt
    x_a: float | None
    x_b: float | None
    theta: float | None
    angle: float | None
    cos: float | None
    sin: float | None
    out_a: float | None
    out_b: float | None


class SoftmaxEntry(Contract):
    col_idx: NonNegativeInt
    score: float | None
    prob: float | None


class SoftmaxResult(CellResult):
    kind: Literal["softmax"]
    row_coord: list[NonNegativeInt]
    col_idx: NonNegativeInt
    raw_score: float | None
    row_max: float | None
    shifted: float | None
    exp_val: float | None
    sum_exp: float | None
    prob: float | None
    row_top_entries: list[SoftmaxEntry]


class ElementwiseResult(CellResult):
    kind: Literal["elementwise"]
    coord: list[NonNegativeInt]
    lhs_value: float | None
    rhs_value: float | None
    scalar_const: float | None


class LookupResult(CellResult):
    kind: Literal["lookup"]
    token_idx: NonNegativeInt
    token_id: NonNegativeInt
    token_text: str
    dim_idx: NonNegativeInt
    weight_row_index: NonNegativeInt


class MoERouteResult(CellResult):
    kind: Literal["moe_route"]
    token_idx: NonNegativeInt
    dim_idx: NonNegativeInt
    expert_logits: ScalarVector
    expert_probs: ScalarVector
    selected_experts: list[NonNegativeInt]
    selected_weights: ScalarVector
    expert_outputs_at_dim: ScalarVector
    combined_value: float | None


type ProvenanceResult = Annotated[
    MatmulResult | RMSNormResult | RoPEResult | SoftmaxResult | ElementwiseResult
    | LookupResult | MoERouteResult,
    Field(discriminator="kind"),
]
