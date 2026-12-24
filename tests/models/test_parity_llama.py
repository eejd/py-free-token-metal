"""Numeric parity of the paged engine against mlx-lm on a tiny Llama 3 model.

The reference (mlx-lm, contiguous cache) and ftmetal (paged KV, scheduler, overlap) run the same
bf16 tensors, four query heads to a KV head and the llama3 rope scaling of Llama 3.2: the rope
matches mlx-lm's at positions on both sides of the original context, prefill logits match and
greedy decode agrees token for token on both attention backends, replayed from command graphs or
eager.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import llama as reference
from mlx_lm.models.rope_utils import Llama3RoPE

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.layers.rotary import RotaryEmbedding
from ftmetal.models.llama.config import parse_config
from ftmetal.models.llama.model import llama3_periods
from ftmetal.scheduler.scheduler import Scheduler

EOS = 127

# Llama 3.2 1B's section; the tiny model shrinks the original context so that the scaling
# changes the rotation within a short prompt.
ROPE_SCALING = {
    "factor": 32.0,
    "high_freq_factor": 4.0,
    "low_freq_factor": 1.0,
    "original_max_position_embeddings": 8192,
    "rope_type": "llama3",
}

TINY_LLAMA_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 128,
    "intermediate_size": 192,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "rms_norm_eps": 1e-5,
    "vocab_size": 128,
    "max_position_embeddings": 131072,
    "rope_theta": 500000.0,
    "rope_scaling": ROPE_SCALING | {"original_max_position_embeddings": 32},
    "tie_word_embeddings": True,
    "attention_bias": False,
    "mlp_bias": False,
    "eos_token_id": [EOS],
}


# Random projections leave the residual small beside a tied embedding, so greedy decode would
# repeat the last prompt token whatever attention computes.
TIED_RESIDUAL_GAIN = 16


def build_reference(seed: int, is_tied: bool = True) -> reference.Model:
    mx.random.seed(seed)
    args = {
        key: value
        for key, value in TINY_LLAMA_CONFIG.items()
        if key not in ("architectures", "eos_token_id")
    }
    args["tie_word_embeddings"] = is_tied
    model = reference.Model(reference.ModelArgs(**args))
    # Random init leaves the norm weights at one; perturb them so the parity is not trivial.
    params: dict[str, mx.array] = {}
    for key, value in tree_flatten(model.parameters()):
        assert isinstance(value, mx.array)
        if key.endswith("norm.weight"):
            value = value + 0.05 * mx.random.normal(value.shape)
        elif is_tied and key.endswith(("o_proj.weight", "down_proj.weight")):
            value = value * TIED_RESIDUAL_GAIN
        params[key] = value
    model.load_weights(list(params.items()))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def save_checkpoint(weights: dict[str, mx.array], path: Path, is_tied: bool = True) -> None:
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    config = TINY_LLAMA_CONFIG | {"tie_word_embeddings": is_tied}
    (path / "config.json").write_text(json.dumps(config))


def reference_greedy(
    model: reference.Model, prompt: list[int], steps: int
) -> tuple[mx.array, list[int]]:
    cache = model.make_cache()
    logits = model(mx.array(prompt)[None], cache=cache)
    prefill_logits = logits[0, -1]
    tokens = [int(mx.argmax(logits[0, -1]))]
    for _ in range(steps - 1):
        logits = model(mx.array([[tokens[-1]]]), cache=cache)
        tokens.append(int(mx.argmax(logits[0, -1])))
    return prefill_logits, tokens


def make_scheduler(path: Path, attention_backend: str, command_graph: bool = True) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=mx.bfloat16,
        max_running_req=2,
        page_size=4,
        attention_backend=attention_backend,
        num_page_override=64,
        max_extend_tokens_override=16,
        command_graph=command_graph,
    )
    return Scheduler(config, eos_token_ids={EOS})


def random_prompt(seed: int, length: int) -> list[int]:
    return [int(token) for token in np.random.default_rng(seed).integers(1, EOS, size=length)]


def last_chunk_logits(scheduler: Scheduler, prompt: list[int]) -> mx.array:
    """Logits of the prompt's last prefill chunk; the scheduler runs the chunks before it."""
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    while True:
        forward_input = scheduler.schedule_next_batch()
        assert forward_input is not None
        if forward_input.batch.reqs[0].can_decode:
            return scheduler.engine.model.forward(forward_input.batch)[0]
        scheduler.process_last_data(scheduler.forward(forward_input))


def test_scaled_rope_matches_mlx_lm() -> None:
    rotary = parse_config(TINY_LLAMA_CONFIG | {"rope_scaling": ROPE_SCALING}).rotary_config
    periods = llama3_periods(rotary)
    # The frequency pairs fall in all three regimes of the scaling.
    wavelengths = 2 * np.pi * 500000.0 ** (np.arange(0, 64, 2) / 64)
    assert (wavelengths < 8192 / 4.0).any() and (wavelengths > 8192).any()
    assert ((wavelengths > 8192 / 4.0) & (wavelengths < 8192)).any()

    rope = RotaryEmbedding(64, 64, rotary.base, freqs=periods)
    expected_rope = Llama3RoPE(
        64, max_position_embeddings=131072, base=500000.0, scaling_config=ROPE_SCALING
    )
    positions = [3, 2047, 8191, 8192, 8193, 40000]
    x = mx.random.normal((len(positions), 2, 64), key=mx.random.key(0))
    rotated = rope.forward(mx.array(positions, dtype=mx.int32), x)
    for i, position in enumerate(positions):
        expected = expected_rope(x[i].reshape(2, 1, 64), offset=position)
        assert mx.allclose(rotated[i], expected.reshape(2, 64), atol=1e-5, rtol=1e-5)


# Seeds whose greedy decodes vary, every step's top two logits at least four bf16 steps apart.
@pytest.mark.parametrize(
    ("attention_backend", "is_tied", "seed"),
    [("mlx", True, 462), ("metal", True, 462), ("metal", False, 19)],
)
def test_greedy_decode_matches_mlx_lm(
    tmp_path: Path, attention_backend: str, is_tied: bool, seed: int
) -> None:
    model = build_reference(seed, is_tied)
    save_checkpoint(dict(tree_flatten(model.parameters())), tmp_path, is_tied)
    prompt = random_prompt(seed, 37)
    steps = 16
    _, expected = reference_greedy(model, prompt, steps)
    assert len(set(expected)) > 3

    scheduler = make_scheduler(tmp_path, attention_backend)
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    assert scheduler.generate(np.array(prompt, dtype=np.int32), params) == expected
    scheduler.cache_manager.check_integrity()


@pytest.mark.parametrize("attention_backend", ["mlx", "metal"])
def test_chunked_prefill_logits_match_mlx_lm(tmp_path: Path, attention_backend: str) -> None:
    model = build_reference(seed=1)
    save_checkpoint(dict(tree_flatten(model.parameters())), tmp_path)
    prompt = random_prompt(1, 45)
    expected, _ = reference_greedy(model, prompt, 1)

    logits = last_chunk_logits(make_scheduler(tmp_path, attention_backend), prompt)
    assert mx.allclose(logits.astype(mx.float32), expected.astype(mx.float32), atol=0.05, rtol=0.0)


def test_replayed_decode_matches_eager(tmp_path: Path) -> None:
    model = build_reference(seed=179)
    save_checkpoint(dict(tree_flatten(model.parameters())), tmp_path)
    prompt = np.array(random_prompt(179, 21), dtype=np.int32)
    params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    tokens: dict[bool, list[int]] = {}
    for command_graph in (True, False):
        scheduler = make_scheduler(tmp_path, "metal", command_graph)
        assert bool(scheduler.engine.graph_runner.graphs) is command_graph
        tokens[command_graph] = scheduler.generate(prompt, params)
    assert tokens[True] == tokens[False]
    assert len(set(tokens[True])) > 3


def test_missing_projection_is_refused(tmp_path: Path) -> None:
    weights = dict(tree_flatten(build_reference(seed=3).parameters()))
    weights.pop("model.layers.1.self_attn.k_proj.weight")
    save_checkpoint(weights, tmp_path)
    with pytest.raises(ValueError, match="incomplete fused weights.*layers.1.self_attn.qkv_proj"):
        make_scheduler(tmp_path, "mlx")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"attention_bias": True}, "attention_bias"),
        ({"mlp_bias": True}, "mlp_bias"),
        ({"rope_traditional": True}, "rope_traditional"),
        ({"num_key_value_heads": 3}, "KV heads"),
        ({"head_dim": None, "num_attention_heads": 6, "num_key_value_heads": 2}, "split"),
        ({"rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, "unsupported rope type"),
        ({"rope_scaling": ROPE_SCALING | {"factor": 0.5}}, "invalid llama3"),
        ({"rope_scaling": ROPE_SCALING | {"low_freq_factor": 8.0}}, "invalid llama3"),
    ],
)
def test_unserved_configs_are_refused(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_config(TINY_LLAMA_CONFIG | override)
