"""Checkpoint -> model key rules for Llama checkpoints in the MLX layout, which keeps the
Hugging Face tensor names: only the q/k/v and gate/up projections fuse.
"""

from __future__ import annotations

from ftmetal.models.config import ModelConfig
from ftmetal.models.loader import FuseRule, WeightRules

# Checkpoint module names of the fused projections' parts.
QKV_PARTS = ("q_proj", "k_proj", "v_proj")
GATE_UP_PARTS = ("gate_proj", "up_proj")


def weight_rules(model_config: ModelConfig) -> WeightRules:
    return WeightRules(
        fuses=(FuseRule("qkv_proj", QKV_PARTS), FuseRule("gate_up_proj", GATE_UP_PARTS))
    )


__all__ = ["GATE_UP_PARTS", "QKV_PARTS", "weight_rules"]
