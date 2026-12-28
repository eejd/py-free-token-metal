"""Forced tool calls under their grammar: a model that prefers to stop, to talk or to call a
tool not offered still writes the forced call, on its own and through the real scheduler."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.core import SamplingParams
from ftmetal.engine.config import EngineConfig
from ftmetal.message.tokenizer import TokenizeMsg
from ftmetal.scheduler.scheduler import Scheduler
from ftmetal.server.api_models import ChatCompletionRequest
from ftmetal.server.tool_constraints import (
    ForcedToolCall,
    ForcedToolCompiler,
    ToolChoiceRefusal,
    forced_tool_call,
    holds_forced_call,
)
from ftmetal.tokenizer import TokenizeManager, load_eos_token_ids
from tiny_model import TINY_TEXT_CONFIG, build_reference, reference_greedy, save_checkpoint

pytest.importorskip("xgrammar")

NO_ARGUMENTS = {"type": "object", "properties": {}}
TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": NO_ARGUMENTS}}
    for name in ("get_weather", "get_time")
]
NAMED_TIME = {"type": "function", "function": {"name": "get_time"}}
# What the adversarial model would write if it were free to.
CHEAT = "Sure. <tool_call>\n<function=delete_all>\n</function>\n</tool_call>"


def compile_forced(
    model_dir: Path,
    tool_choice: str | dict[str, object],
    *,
    thinking: bool = False,
    parallel: bool | None = None,
    tools: list[dict[str, object]] | None = None,
) -> ForcedToolCall:
    req = ChatCompletionRequest.model_validate(
        {
            "model": "tiny",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": TOOLS if tools is None else tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": parallel,
        }
    )
    forced = forced_tool_call(req)
    assert forced is not None
    msg = TokenizeMsg(
        uid=0,
        text=[{"role": "user", "content": "hi"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"enable_thinking": thinking},
    )
    manager = TokenizeManager(str(model_dir))
    ForcedToolCompiler().compile(forced, req, msg, manager, str(model_dir), "qwen3_coder")
    return forced


def adversarial_decode(forced: ForcedToolCall, model_dir: Path, cheat: str) -> str:
    """Greedy decode of a model that wants EOS most, then the next byte of cheat."""
    tokenizer = TokenizeManager(str(model_dir)).tokenizer
    [eos] = load_eos_token_ids(str(model_dir), tokenizer)
    wanted = tokenizer.encode(cheat, add_special_tokens=False).ids
    assert forced.grammar is not None
    row = forced.grammar.new_row()
    written: list[int] = []
    for step in range(200):
        logits = np.zeros(forced.grammar.vocab_size, dtype=np.float32)
        logits[wanted[step % len(wanted)]] = 50.0
        logits[eos] = 100.0
        token = int(mx.argmax(row.mask(mx.array(logits))).item())
        assert row.accept(token)
        if token == eos:
            assert row.completed and row.terminated
            return tokenizer.decode(written, skip_special_tokens=False)
        written.append(token)
    raise AssertionError("the forced call never completed")


@pytest.mark.parametrize(
    ("tool_choice", "thinking", "cheat", "offered"),
    [
        (NAMED_TIME, False, CHEAT, ["get_time"]),
        ("required", False, CHEAT, ["get_weather", "get_time"]),
        # A preference that reaches the second tool's name picks it.
        ("required", False, "<tool_call>\n<function=get_time>\n", ["get_time"]),
        (NAMED_TIME, True, "hmm</think>\n\n" + CHEAT, ["get_time"]),
    ],
)
def test_the_grammar_holds_an_adversarial_model_to_the_forced_call(
    tiny_model_dir: Path,
    tool_choice: str | dict[str, object],
    thinking: bool,
    cheat: str,
    offered: list[str],
) -> None:
    forced = compile_forced(tiny_model_dir, tool_choice, thinking=thinking)
    assert forced.thinking == thinking
    text = adversarial_decode(forced, tiny_model_dir, cheat)
    call = text.rpartition("</think>")[2]
    assert call.strip().startswith(tuple(f"<tool_call>\n<function={name}>\n" for name in offered))
    assert "delete_all" not in call
    assert holds_forced_call(call, forced, completed=True)
    assert not holds_forced_call(call, forced, completed=False)


@pytest.mark.parametrize(
    ("text", "parallel", "held"),
    [
        ("<tool_call>\n<function=get_time>\n</function>\n</tool_call>", None, True),
        ("<tool_call>\n<function=get_time>\n</function>\n</tool_call>" * 2, None, True),
        ("<tool_call>\n<function=get_time>\n</function>\n</tool_call>" * 2, False, False),
        ("<tool_call>\n<function=delete_all>\n</function>\n</tool_call>", None, False),
        ("<tool_call>\n<function=get_time>\n</function>\n", None, False),
        ("Sure.", None, False),
    ],
)
def test_only_whole_offered_calls_count(text: str, parallel: bool | None, held: bool) -> None:
    forced = ForcedToolCall(
        names=frozenset({"get_weather", "get_time"}), single=parallel is False
    )
    assert holds_forced_call(text, forced, completed=False) == held


def test_an_uncompilable_schema_is_refused_without_quoting_it(tiny_model_dir: Path) -> None:
    schema = {"type": "object", "properties": {"x": {"$ref": "#/$defs/secret_field"}}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": schema}}]
    with pytest.raises(ToolChoiceRefusal) as refused:
        compile_forced(tiny_model_dir, "required", tools=tools)
    assert (refused.value.code, refused.value.param) == ("unsupported_tool_choice", "tools")
    assert "secret_field" not in str(refused.value)


def test_a_forced_row_runs_beside_an_ordinary_one_in_the_scheduler(tiny_model_dir: Path) -> None:
    tokenizer = TokenizeManager(str(tiny_model_dir)).tokenizer
    model = build_reference(
        seed=15, text_config={**TINY_TEXT_CONFIG, "vocab_size": tokenizer.get_vocab_size()}
    )
    save_checkpoint(model, tiny_model_dir, quantization=None)
    forced = compile_forced(tiny_model_dir, NAMED_TIME)
    eos = load_eos_token_ids(str(tiny_model_dir), tokenizer)
    config = EngineConfig(
        model_path=str(tiny_model_dir),
        dtype=mx.float32,
        max_running_req=2,
        page_size=4,
        num_page_override=128,
        max_extend_tokens_override=32,
    )
    scheduler = Scheduler(config, eos_token_ids=eos)
    prompt = np.arange(1, 10, dtype=np.int32)
    ordinary = SamplingParams(max_tokens=8, ignore_eos=True)
    # ignore_eos does not keep a closed matcher running.
    constrained = SamplingParams(
        temperature=1.0, seed=1, max_tokens=200, ignore_eos=True, tool_grammar=forced.grammar
    )
    scheduler.add_request(0, prompt, ordinary)
    scheduler.add_request(1, prompt, constrained)
    events = scheduler.run_until_idle()

    plain = [event.token for event in events if event.uid == 0]
    assert plain == reference_greedy(model, prompt.tolist(), 8)[1]
    call = [event for event in events if event.uid == 1]
    assert call[-1].finished and call[-1].finish_reason == "stop" and call[-1].tool_completed
    assert call[-1].token in eos
    text = tokenizer.decode([event.token for event in call[:-1]], skip_special_tokens=False)
    assert holds_forced_call(text, forced, completed=True), text
    scheduler.cache_manager.check_integrity()
    assert scheduler.table_manager.available_size == 2
