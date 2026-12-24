"""Qwen3.5 / 3.6 family, MoE and dense: the registry reads the config parsers, weight_rules,
mlx_layout and the model classes."""

from ftmetal.models.qwen3_5_moe.config import parse_config, parse_dense_config
from ftmetal.models.qwen3_5_moe.model import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
from ftmetal.models.qwen3_5_moe.weight import mlx_layout, weight_rules

__all__ = [
    "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForCausalLM",
    "mlx_layout",
    "parse_config",
    "parse_dense_config",
    "weight_rules",
]
