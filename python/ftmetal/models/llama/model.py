"""Llama 3 decoder: pre-norm residual blocks of grouped-query attention and a SwiGLU MLP.

Each Linear takes its scheme from the checkpoint's quantization map at construction; a tied
LM head is the embedding's as_linear.
"""

from __future__ import annotations

import mlx.core as mx

from ftmetal.core import Batch
from ftmetal.layers.activation import silu_and_mul
from ftmetal.layers.base import BaseOP
from ftmetal.layers.embedding import Embedding
from ftmetal.layers.linear import Linear, LinearMerged
from ftmetal.layers.norm import RMSNorm
from ftmetal.layers.quantization.config import QuantScheme
from ftmetal.models.blocks import BaseLLMModel, embed_input_ids, select_last_rows
from ftmetal.models.config import ModelConfig, RotaryConfig, scheme_of, schemes_of
from ftmetal.models.llama.attention import LlamaAttention
from ftmetal.models.llama.weight import GATE_UP_PARTS, QKV_PARTS


def llama3_periods(rotary: RotaryConfig) -> mx.array | None:
    """The fp32 period (1 / inverse frequency) of each rope pair under Llama 3 scaling: pairs
    whose wavelength exceeds original context / low_freq_factor turn factor times slower,
    those shorter than original context / high_freq_factor turn as unscaled, and the inverse
    frequencies between interpolate. None: the rope is unscaled."""
    scaling = rotary.llama3_scaling
    if scaling is None:
        return None
    else:
        context = scaling.original_max_position_embeddings
        periods = rotary.base ** (
            mx.arange(0, rotary.rotary_dim, 2, dtype=mx.float32) / rotary.rotary_dim
        )
        wavelengths = 2 * mx.pi * periods
        longest = context / scaling.low_freq_factor
        shortest = context / scaling.high_freq_factor
        periods = mx.where(wavelengths > longest, periods * scaling.factor, periods)
        smoothness = (context / wavelengths - scaling.low_freq_factor) / (
            scaling.high_freq_factor - scaling.low_freq_factor
        )
        periods = mx.where(
            (wavelengths > shortest) & (wavelengths < longest),
            periods / ((1 - smoothness) / scaling.factor + smoothness),
            periods,
        )
        # A constant of every step, not a kernel a captured step would record.
        mx.eval(periods)
        return periods


class LlamaMLP(BaseOP):
    def __init__(
        self,
        config: ModelConfig,
        *,
        gate_up_schemes: list[QuantScheme | None],
        down_scheme: QuantScheme | None,
        dtype: mx.Dtype,
    ) -> None:
        super().__init__()
        self.gate_up_proj = LinearMerged(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            schemes=gate_up_schemes,
            part_names=GATE_UP_PARTS,
            dtype=dtype,
        )
        self.down_proj = Linear(
            config.intermediate_size, config.hidden_size, scheme=down_scheme, dtype=dtype
        )

    def forward(self, x: mx.array) -> mx.array:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x)))


class LlamaDecoderLayer(BaseOP):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        *,
        freqs: mx.array | None,
        prefix: str,
        dtype: mx.Dtype,
    ) -> None:
        """prefix: the layer's checkpoint module path."""
        super().__init__()
        self.self_attn = LlamaAttention(
            config,
            layer_id,
            freqs=freqs,
            qkv_schemes=schemes_of(config, f"{prefix}.self_attn", QKV_PARTS),
            o_scheme=scheme_of(config, f"{prefix}.self_attn.o_proj"),
            dtype=dtype,
        )
        self.mlp = LlamaMLP(
            config,
            gate_up_schemes=schemes_of(config, f"{prefix}.mlp", GATE_UP_PARTS),
            down_scheme=scheme_of(config, f"{prefix}.mlp.down_proj"),
            dtype=dtype,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )

    def forward(self, x: mx.array, batch: Batch) -> mx.array:
        h = x + self.self_attn.forward(self.input_layernorm.forward(x), batch)
        return h + self.mlp.forward(self.post_attention_layernorm.forward(h))


class LlamaModel(BaseOP):
    def __init__(self, config: ModelConfig, *, dtype: mx.Dtype) -> None:
        super().__init__()
        self.embed_tokens = Embedding(
            config.vocab_size,
            config.hidden_size,
            scheme=scheme_of(config, "model.embed_tokens"),
            dtype=dtype,
        )
        freqs = llama3_periods(config.rotary_config)
        self.layers = [
            LlamaDecoderLayer(
                config, layer_id, freqs=freqs, prefix=f"model.layers.{layer_id}", dtype=dtype
            )
            for layer_id in range(config.num_layers)
        ]
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)

    def forward(self, batch: Batch) -> mx.array:
        x = embed_input_ids(self.embed_tokens, batch)
        for layer in self.layers:
            x = layer.forward(x, batch)
        return self.norm.forward(x)


class LlamaForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig, *, dtype: mx.Dtype = mx.bfloat16) -> None:
        super().__init__()
        self.config = config
        self.model = LlamaModel(config, dtype=dtype)
        if not config.tie_word_embeddings:
            self.lm_head = Linear(
                config.hidden_size,
                config.vocab_size,
                scheme=scheme_of(config, "lm_head"),
                dtype=dtype,
            )

    def forward(self, batch: Batch) -> mx.array:
        hidden = select_last_rows(self.model.forward(batch), batch)
        if self.config.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(hidden)
        else:
            return self.lm_head.forward(hidden)


__all__ = ["LlamaForCausalLM", "llama3_periods"]
