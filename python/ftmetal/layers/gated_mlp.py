"""SwiGLU feed-forward with fused gate/up projections: the shared expert of an MoE block and
the dense MLP of a layer without routed experts.

Port of the shared expert of FreeToken models/qwen3_5_moe/moe.py.
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.layers.activation import silu_and_mul
from ftmetal.layers.base import BaseOP
from ftmetal.layers.linear import Linear, LinearMerged
from ftmetal.layers.quantization.config import QuantScheme

# Checkpoint module paths of the fused gate_up projection's parts.
GATE_UP_PARTS = ("gate_proj", "up_proj")


class GatedMLP(BaseOP):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        gate_up_schemes: list[QuantScheme | None],
        down_scheme: QuantScheme | None,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.gate_up_proj = LinearMerged(
            hidden_size,
            [intermediate_size, intermediate_size],
            schemes=gate_up_schemes,
            part_names=GATE_UP_PARTS,
            dtype=dtype,
        )
        self.down_proj = Linear(intermediate_size, hidden_size, scheme=down_scheme, dtype=dtype)

    def forward(self, x: mx.array) -> mx.array:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x)))


__all__ = ["GATE_UP_PARTS", "GatedMLP"]
