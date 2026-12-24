"""Numeric parity of the paged engine against mlx-lm on a tiny dense Qwen3.5 model.

The reference (mlx-lm, contiguous caches) and ftmetal (paged KV, GDN state pool, scheduler,
overlap) run the same MLX affine 4-bit group-64 weights, three GDN layers then a full one and a
tied head, stored as Qwen3.5's ForConditionalGeneration conversions: prefill logits match and
greedy decode agrees token for token, replayed from command graphs or eager. Tower and MTP
tensors and a redundant tied head are left unread, and the server refuses images.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3_5 as reference

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.mm.media import image_reject_reason
from ftmetal.models.qwen3_5_moe.config import parse_dense_config
from ftmetal.scheduler.scheduler import Scheduler
from ftmetal.server.args import ServerArgs
from tiny_model import hf_layout_weights, reference_greedy

# Every quantized linear and the embedding take inputs divisible by the group size.
TINY_DENSE_CONFIG = {
    "model_type": "qwen3_5_text",
    "hidden_size": 128,
    "intermediate_size": 192,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "max_position_embeddings": 4096,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [3, 3, 2],
        "mrope_interleaved": True,
    },
}
QUANTIZATION = {"group_size": 64, "bits": 4, "mode": "affine"}
# The section a checkpoint with a tower has: its mrope rows must not reach the dense model.
VISION_CONFIG = {"model_type": "qwen3_5", "hidden_size": 64}
UNREAD_TENSORS = (
    "vision_tower.patch_embed.proj.weight",
    "language_model.mtp.fc.weight",
    "mtp.fc.weight",
)


def build_reference(seed: int, is_tied: bool = True, is_quantized: bool = True) -> reference.Model:
    mx.random.seed(seed)
    model = reference.Model(
        reference.ModelArgs(
            model_type="qwen3_5",
            text_config=TINY_DENSE_CONFIG | {"tie_word_embeddings": is_tied},
        )
    )
    # Random init leaves the norm weights at one; perturb them so the parity is not trivial.
    params: dict[str, mx.array] = {}
    for key, value in tree_flatten(model.parameters()):
        assert isinstance(value, mx.array)
        if key.endswith("norm.weight"):
            value = value + 0.05 * mx.random.normal(value.shape)
        params[key] = value
    model.load_weights(list(params.items()))
    model.set_dtype(mx.float32)
    if is_quantized:
        nn.quantize(model, QUANTIZATION["group_size"], QUANTIZATION["bits"])
    mx.eval(model.parameters())
    return model


def save_checkpoint(
    model: reference.Model, path: Path, extra: tuple[str, ...] = (), is_tied: bool = True
) -> None:
    weights = dict(tree_flatten(model.parameters()))
    for key in extra:
        weights[key] = mx.zeros((4, 4))
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": TINY_DENSE_CONFIG | {"tie_word_embeddings": is_tied},
        "vision_config": VISION_CONFIG,
        "quantization": QUANTIZATION,
        "quantization_config": QUANTIZATION,
        "eos_token_id": [127],
    }
    (path / "config.json").write_text(json.dumps(config))


def make_scheduler(
    path: Path,
    max_extend_tokens: int,
    attention_backend: str = "metal",
    command_graph: bool = True,
) -> Scheduler:
    config = EngineConfig(
        model_path=str(path),
        dtype=mx.float32,
        max_running_req=2,
        page_size=4,
        attention_backend=attention_backend,
        num_page_override=64,
        max_extend_tokens_override=max_extend_tokens,
        command_graph=command_graph,
    )
    return Scheduler(config, eos_token_ids={127})


def random_prompt(seed: int, length: int) -> list[int]:
    return [int(token) for token in np.random.default_rng(seed).integers(1, 120, size=length)]


def last_chunk_logits(scheduler: Scheduler, prompt: list[int]) -> mx.array:
    """Logits of the prompt's last prefill chunk; the scheduler runs the chunks before it."""
    scheduler.add_request(0, np.array(prompt, dtype=np.int32), SamplingParams(max_tokens=1))
    while True:
        forward_input = scheduler.schedule_next_batch()
        assert forward_input is not None
        if forward_input.batch.reqs[0].can_decode:
            return scheduler.engine.model.forward(forward_input.batch)[0]
        scheduler.process_last_data(scheduler.forward(forward_input))


# Short chunks run the per-token GDN path, long ones the chunked path; both prompts span pages
# and chunks.
@pytest.mark.parametrize("attention_backend", ["mlx", "metal"])
@pytest.mark.parametrize(("prompt_len", "max_extend_tokens"), [(21, 8), (200, 160)])
def test_prefill_and_greedy_decode_match_mlx_lm(
    tmp_path: Path, attention_backend: str, prompt_len: int, max_extend_tokens: int
) -> None:
    model = build_reference(seed=prompt_len)
    save_checkpoint(model, tmp_path)
    prompt = random_prompt(prompt_len, prompt_len)
    steps = 16
    expected_logits, expected = reference_greedy(model, prompt, steps)

    logits = last_chunk_logits(
        make_scheduler(tmp_path, max_extend_tokens, attention_backend), prompt
    )
    assert mx.allclose(logits, expected_logits[-1], atol=1e-3, rtol=1e-3)
    scheduler = make_scheduler(tmp_path, max_extend_tokens, attention_backend)
    params = SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True)
    assert scheduler.generate(np.array(prompt, dtype=np.int32), params) == expected
    scheduler.cache_manager.check_integrity()


@pytest.mark.parametrize(
    ("extra", "is_tied"),
    [(UNREAD_TENSORS + ("language_model.lm_head.weight",), True), (UNREAD_TENSORS, False)],
)
def test_unread_tensors_are_dropped(tmp_path: Path, extra: tuple[str, ...], is_tied: bool) -> None:
    model = build_reference(seed=1, is_tied=is_tied)
    save_checkpoint(model, tmp_path, extra, is_tied)
    prompt = random_prompt(1, 30)
    expected_logits, expected = reference_greedy(model, prompt, 12)

    logits = last_chunk_logits(make_scheduler(tmp_path, 16), prompt)
    assert mx.allclose(logits, expected_logits[-1], atol=1e-3, rtol=1e-3)
    params = SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True)
    scheduler = make_scheduler(tmp_path, 16)
    assert scheduler.generate(np.array(prompt, dtype=np.int32), params) == expected


def test_hugging_face_layout_matches_mlx_lm(tmp_path: Path) -> None:
    """The bf16 release's layout: model.language_model. names, unshifted norms, an MTP head."""
    model = build_reference(seed=4, is_quantized=False)
    weights = hf_layout_weights(dict(tree_flatten(model.parameters())), "model.language_model.")
    weights["model.visual.patch_embed.proj.weight"] = mx.zeros((4, 4, 2, 2, 2))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": TINY_DENSE_CONFIG,
        "vision_config": VISION_CONFIG,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    prompt = random_prompt(4, 30)
    expected_logits, expected = reference_greedy(model, prompt, 12)

    logits = last_chunk_logits(make_scheduler(tmp_path, 16), prompt)
    # M5-class GPUs run these unquantized float32 matmuls in TF32, a few 1e-3 off.
    assert mx.allclose(logits, expected_logits[-1], atol=1e-2, rtol=0.0)
    params = SamplingParams(temperature=0.0, max_tokens=12, ignore_eos=True)
    scheduler = make_scheduler(tmp_path, 16)
    assert scheduler.generate(np.array(prompt, dtype=np.int32), params) == expected


def test_replayed_decode_matches_eager(tmp_path: Path) -> None:
    save_checkpoint(build_reference(seed=2), tmp_path)
    prompt = np.array(random_prompt(2, 21), dtype=np.int32)
    params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    tokens: dict[bool, list[int]] = {}
    for command_graph in (True, False):
        scheduler = make_scheduler(tmp_path, 64, command_graph=command_graph)
        assert bool(scheduler.engine.graph_runner.graphs) is command_graph
        tokens[command_graph] = scheduler.generate(prompt, params)
    assert tokens[True] == tokens[False]


def test_dense_model_serves_text_only(tmp_path: Path) -> None:
    save_checkpoint(build_reference(seed=3), tmp_path)
    config = ServerArgs(model_path=str(tmp_path))
    assert config.served_modalities == frozenset()
    assert image_reject_reason(config) == "the served model has no vision support"
    assert not config.model_config.is_mrope
    # A direct caller of the parser gets the 1-D rope too.
    raw = {"text_config": TINY_DENSE_CONFIG, "vision_config": VISION_CONFIG}
    assert not parse_dense_config(raw).is_mrope


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"num_experts": 4}, "routes no experts"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"intermediate_size": 0}, "intermediate_size"),
        ({"layer_types": ["linear_attention", "full_attention"]}, "layer_types"),
        ({"layer_types": ["linear_attention", "sliding_attention"] * 2}, "layer_types"),
    ],
)
def test_unserved_configs_are_refused(override: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_dense_config({"text_config": TINY_DENSE_CONFIG | override})
