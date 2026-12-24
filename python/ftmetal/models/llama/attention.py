"""Grouped-query full attention of Llama, its q and k roped without norms."""

from __future__ import annotations

import mlx.core as mx

from ftmetal.attention.full.common import FullAttnBackend
from ftmetal.attention.metadata import AttnType
from ftmetal.context import get_global_ctx
from ftmetal.core import Batch
from ftmetal.layers.base import BaseOP
from ftmetal.layers.linear import Linear, LinearMerged
from ftmetal.layers.quantization.config import QuantScheme
from ftmetal.layers.rotary import RotaryEmbedding
from ftmetal.models.config import ModelConfig
from ftmetal.models.llama.weight import QKV_PARTS


class LlamaAttention(BaseOP):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        *,
        freqs: mx.array | None,
        qkv_schemes: list[QuantScheme | None],
        o_scheme: QuantScheme | None,
        dtype: mx.Dtype,
    ) -> None:
        """freqs: the scaled rope's period table; None: the unscaled rope."""
        super().__init__()
        self.layer_id = layer_id
        self.num_q = config.num_qo_heads
        self.num_kv = config.num_kv_heads
        self.head_dim = config.head_dim
        q_dim = self.num_q * self.head_dim
        kv_dim = self.num_kv * self.head_dim
        self.qkv_proj = LinearMerged(
            config.hidden_size,
            [q_dim, kv_dim, kv_dim],
            schemes=qkv_schemes,
            part_names=QKV_PARTS,
            dtype=dtype,
        )
        rotary = config.rotary_config
        self.rotary = RotaryEmbedding(self.head_dim, rotary.rotary_dim, rotary.base, freqs=freqs)
        self.o_proj = Linear(q_dim, config.hidden_size, scheme=o_scheme, dtype=dtype)

    def forward(self, x: mx.array, batch: Batch) -> mx.array:
        num_tokens = x.shape[0]
        q, k, v = self.qkv_proj.forward_split(x)
        positions = batch.get_attn_positions()
        q = self.rotary.forward(positions, q.reshape(num_tokens, self.num_q, self.head_dim))
        k = self.rotary.forward(positions, k.reshape(num_tokens, self.num_kv, self.head_dim))
        v = v.reshape(num_tokens, self.num_kv, self.head_dim)
        backend = get_global_ctx().attn_backends[AttnType.FULL]
        assert isinstance(backend, FullAttnBackend)
        o = backend.forward(q, k, v, self.layer_id, batch)
        return self.o_proj.forward(o.reshape(num_tokens, self.num_q * self.head_dim))


__all__ = ["LlamaAttention"]
