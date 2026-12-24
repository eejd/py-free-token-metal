"""Llama config parsing from a checkpoint's config.json.

Serves the dense SiLU decoder with bias-free projections and the default or Llama 3 rope.
"""

from __future__ import annotations

from ftmetal.layers.quantization.config import QuantConfig
from ftmetal.models.config import (
    FullAttentionGroupConfig,
    Llama3RopeScaling,
    ModelConfig,
    RotaryConfig,
)
from ftmetal.models.loader import (
    config_bool,
    config_dict,
    config_float,
    config_int,
    config_optional_float,
    config_optional_int,
    config_optional_str,
    config_str,
    config_str_list,
)


def llama3_rope_scaling(rope: dict[str, object]) -> Llama3RopeScaling | None:
    """The rope section's scaling; None for the unscaled rope."""
    rope_type = config_optional_str(rope, "rope_type") or config_optional_str(rope, "type")
    if rope_type in (None, "default"):
        return None
    elif rope_type != "llama3":
        raise ValueError(f"unsupported rope type {rope_type!r}")
    else:
        scaling = Llama3RopeScaling(
            factor=config_float(rope, "factor"),
            low_freq_factor=config_float(rope, "low_freq_factor"),
            high_freq_factor=config_float(rope, "high_freq_factor"),
            original_max_position_embeddings=config_int(rope, "original_max_position_embeddings"),
        )
        if not (
            scaling.factor >= 1.0
            and 0.0 < scaling.low_freq_factor < scaling.high_freq_factor
            and scaling.original_max_position_embeddings > 0
        ):
            raise ValueError(f"invalid llama3 rope scaling: {scaling}")
        else:
            return scaling


def parse_config(config: dict[str, object], quant: QuantConfig | None = None) -> ModelConfig:
    hidden_act = config_str(config, "hidden_act", "silu")
    if hidden_act != "silu":
        raise ValueError(f"Llama hidden_act {hidden_act!r} is not served")
    if config_bool(config, "attention_bias", False) or config_bool(config, "mlp_bias", False):
        raise ValueError("Llama attention_bias and mlp_bias are not served")
    if config_bool(config, "rope_traditional", False):
        raise ValueError("Llama rope_traditional (interleaved pairs) is not served")
    hidden_size = config_int(config, "hidden_size")
    num_heads = config_int(config, "num_attention_heads")
    num_kv_heads = config_int(config, "num_key_value_heads", num_heads)
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"{num_heads} query heads do not split over {num_kv_heads} KV heads")
    head_dim = config_optional_int(config, "head_dim")
    if head_dim is None:
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size {hidden_size} does not split over {num_heads} heads")
        head_dim = hidden_size // num_heads
    if head_dim % 2 != 0:
        raise ValueError(f"rope needs an even head_dim, got {head_dim}")
    # transformers 4 writes the rope section as rope_scaling, transformers 5 as rope_parameters.
    rope = config_dict(config, "rope_scaling") or config_dict(config, "rope_parameters") or {}
    rope_theta = config_optional_float(rope, "rope_theta")
    if rope_theta is None:
        rope_theta = config_float(config, "rope_theta", 10000.0)
    rotary = RotaryConfig(
        head_dim=head_dim,
        rotary_dim=head_dim,
        max_position=config_int(config, "max_position_embeddings"),
        base=rope_theta,
        llama3_scaling=llama3_rope_scaling(rope),
    )
    num_layers = config_int(config, "num_hidden_layers")
    full_group = FullAttentionGroupConfig(
        name="full",
        layer_ids=tuple(range(num_layers)),
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_config=rotary,
    )
    architectures = config_str_list(config, "architectures") or ["LlamaForCausalLM"]
    return ModelConfig(
        num_layers=num_layers,
        num_qo_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
        vocab_size=config_int(config, "vocab_size"),
        intermediate_size=config_int(config, "intermediate_size"),
        rms_norm_eps=config_float(config, "rms_norm_eps"),
        rotary_config=rotary,
        hidden_act=hidden_act,
        tie_word_embeddings=config_bool(config, "tie_word_embeddings", False),
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type=config_str(config, "model_type", "llama"),
        architectures=tuple(architectures),
        attention_groups=(full_group,),
        quant=quant,
    )


__all__ = ["llama3_rope_scaling", "parse_config"]
