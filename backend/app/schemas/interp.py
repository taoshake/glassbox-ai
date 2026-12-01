from typing import Literal

from pydantic import Field

from .common import RequestBody


class TextRequest(RequestBody):
    model_id: str
    text: str = Field(min_length=1)
    add_bos: bool = False


class LensRequest(TextRequest):
    top_k: int = Field(5, ge=1, le=100)
    include_sublayers: bool = True


class DLARequest(TextRequest):
    token_idx: int = -1
    target_token_id: int | None = Field(None, ge=0)


class PatchRequest(RequestBody):
    model_id: str
    clean_text: str = Field(min_length=1)
    corrupted_text: str = Field(min_length=1)
    target_token_id: int | None = Field(None, ge=0)
    metric: Literal['logit_diff', 'logit'] = 'logit_diff'
    granularity: Literal['head_and_mlp'] = 'head_and_mlp'
    add_bos: bool = False


class PrecisionRequest(TextRequest):
    precisions: list[Literal['fp16', 'bf16', 'int8']] = Field(default_factory=lambda: ['fp16', 'bf16', 'int8'], min_length=1, max_length=3)
