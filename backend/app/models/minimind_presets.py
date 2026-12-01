"""MiniMind architecture presets and parameter accounting."""

import math

from .minimind_ref import MiniMindConfig


_MICRO = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, intermediate_size=64)
_MINIMIND_3 = dict(hidden_size=768, num_hidden_layers=8, num_attention_heads=8,
                   num_key_value_heads=4)
_PRESETS = {
    "minimind-micro": (_MICRO, "逐格检查注意力与门控前馈运算"),
    "minimind-micro-moe": (
        {**_MICRO, "use_moe": True, "num_experts": 4, "num_experts_per_tok": 2},
        "检查双专家路由和加权合并"),
    "minimind-lab": (
        dict(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2),
        "观察四层残差流的演化"),
    "minimind2-small": (
        dict(hidden_size=512, num_hidden_layers=8, num_attention_heads=8,
             num_key_value_heads=2, intermediate_size=1408),
        "检查 MiniMind2-Small 的参数和激活"),
    "minimind-3": (_MINIMIND_3, "追踪完整 MiniMind 3 稠密模型"),
    "minimind-3-moe": (
        {**_MINIMIND_3, "use_moe": True, "num_experts": 4, "num_experts_per_tok": 1},
        "比较 MiniMind 3 各专家的参数与激活"),
}
_INTEGER_FIELDS = {
    "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "intermediate_size", "max_position_embeddings",
    "num_experts", "num_experts_per_tok", "moe_intermediate_size",
}
_BOOL_FIELDS = {"use_moe", "norm_topk_prob", "tie_word_embeddings",
                "inference_rope_scaling", "flash_attn"}
_REAL_FIELDS = {"rms_norm_eps", "rope_theta", "router_aux_loss_coef", "dropout"}
_FIELDS = _INTEGER_FIELDS | _BOOL_FIELDS | _REAL_FIELDS | {"bos_token_id", "eos_token_id", "hidden_act"}


def make_config(preset: str, overrides: dict | None = None) -> MiniMindConfig:
    if preset not in _PRESETS:
        raise ValueError(f"未知模型预设 {preset}")
    values = {**_PRESETS[preset][0], **(overrides or {})}
    unknown = sorted(values.keys() - _FIELDS)
    if unknown:
        raise ValueError(f"无法识别的 MiniMind 配置项 {', '.join(unknown)}")
    for key in values.keys() & _INTEGER_FIELDS:
        if key == "num_key_value_heads" and values[key] is None:
            continue  # The reference treats None as full multi-head attention.
        if type(values[key]) is not int or values[key] < 1:
            raise ValueError(f"{key} 必须是正整数")
    for key in values.keys() & _BOOL_FIELDS:
        if type(values[key]) is not bool:
            raise ValueError(f"{key} 必须是布尔值")
    for key in values.keys() & _REAL_FIELDS:
        if type(values[key]) not in (float, int) or not math.isfinite(values[key]):
            raise ValueError(f"{key} 必须是有限数值")
    for key in values.keys() & {"bos_token_id", "eos_token_id"}:
        if type(values[key]) is not int or not 0 <= values[key] < values.get("vocab_size", 6400):
            raise ValueError(f"{key} 超出词表范围")

    config = MiniMindConfig(**values)
    kv_heads = config.num_key_value_heads or config.num_attention_heads
    if config.num_attention_heads % kv_heads:
        raise ValueError("查询头数必须是键值头数的整数倍")
    if config.head_dim < 2 or config.head_dim % 2:
        raise ValueError("旋转位置编码要求每个注意力头的维度为正偶数")
    if config.use_moe and config.num_experts_per_tok > config.num_experts:
        raise ValueError("每个词元激活的专家数超过了专家总数")
    if config.hidden_act != "silu":
        raise ValueError("本阶段的微算子追踪支持 SiLU 激活函数")
    if config.rms_norm_eps <= 0 or config.rope_theta <= 0:
        raise ValueError("归一化常数和旋转位置编码基数必须大于零")
    if config.inference_rope_scaling and config.rope_theta == 1:
        raise ValueError("YaRN 的旋转位置编码基数不能等于一")
    if not 0 <= config.dropout <= 1 or config.router_aux_loss_coef < 0:
        raise ValueError("丢弃率必须在零到一之间，路由辅助损失系数必须非负")
    return config


def config_dict(config: MiniMindConfig) -> dict:
    """Expose the actual forward configuration, including derived widths and YaRN parameters."""
    return {**{key: getattr(config, key) for key in sorted(_FIELDS)},
            "rope_scaling": config.rope_scaling}


def parameter_counts(config: MiniMindConfig) -> dict:
    """Count unique weights and active weights per token (including the full router)."""
    d, layers, width = config.hidden_size, config.num_hidden_layers, config.head_dim
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads or heads
    experts = config.num_experts if config.use_moe else 1
    selected = config.num_experts_per_tok if config.use_moe else 1
    intermediate = config.moe_intermediate_size if config.use_moe else config.intermediate_size
    per_expert = layers * 3 * d * intermediate
    breakdown = {
        "embedding": config.vocab_size * d,
        "lm_head": 0 if config.tie_word_embeddings else config.vocab_size * d,
        "attention": layers * 2 * d * width * (heads + kv_heads),
        "normalization": d + layers * (2 * d + 2 * width),
        "router": layers * config.num_experts * d if config.use_moe else 0,
        "feed_forward": experts * per_expert,
    }
    total = sum(breakdown.values())
    return {"total_params": total, "active_params": total - (experts - selected) * per_expert,
            "param_count_breakdown": breakdown}


def presets() -> list[dict]:
    result = []
    for key, (_, purpose) in _PRESETS.items():
        config = make_config(key)
        result.append({"preset": key, "recommended_use": purpose,
                       "config": config_dict(config), **parameter_counts(config)})
    return result
