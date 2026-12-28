"""Forced tool calls under their grammar: a model that prefers to stop, to talk or to call a
tool not offered still writes the forced call, on its own and through the real scheduler."""

from __future__ import annotations

import json
import os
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
    forced_calls,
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
    assert forced_calls(call, forced, completed=True) is not None
    assert forced_calls(call, forced, completed=False) is None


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
def test_only_whole_offered_calls_count(
    tiny_model_dir: Path, text: str, parallel: bool | None, held: bool
) -> None:
    forced = ForcedToolCall(
        names=frozenset({"get_weather", "get_time"}),
        single=parallel is False,
        tools=TOOLS,
        grammar=compile_forced(tiny_model_dir, "required").grammar,
    )
    assert (forced_calls(text, forced, completed=True) is not None) == held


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
    assert forced_calls(text, forced, completed=True) is not None, text
    scheduler.cache_manager.check_integrity()
    assert scheduler.table_manager.available_size == 2


# A directory holding a real Qwen3.5 tokenizer, template and configs (no weights needed).
QWEN_TOKENIZER_DIR = os.environ.get("FTMETAL_TEST_QWEN_TOKENIZER_DIR")


@pytest.fixture(params=["tiny", "qwen"])
def grammar_model_dir(request: pytest.FixtureRequest, tiny_model_dir: Path) -> Path:
    if request.param == "tiny":
        return tiny_model_dir
    if QWEN_TOKENIZER_DIR is None:
        pytest.skip("FTMETAL_TEST_QWEN_TOKENIZER_DIR is not set")
    return Path(QWEN_TOKENIZER_DIR)


def grammar_takes(forced: ForcedToolCall, model_dir: Path, text: str) -> bool:
    """Whether the grammar admits every token of text and may end after them."""
    tokenizer = TokenizeManager(str(model_dir)).tokenizer
    assert forced.grammar is not None
    row = forced.grammar.new_row()
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return all(row.accept(token) for token in ids) and row.completed


SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "now",
            "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]
NOW = "<tool_call>\n<function=now>\n</function>\n</tool_call>"
FIND = "<tool_call>\n<function=find>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
# (text after the prompt, whether a required, parallel forced call may be exactly this)
SPELLINGS = [
    # The form the Qwen3.5 template renders for a call without arguments.
    (NOW, True),
    (FIND, True),
    (FIND + "\n" + NOW, True),
    (FIND + "\n" + NOW + "\n", True),
    ("<tool_call>\n<function=find>\n</function>\n</tool_call>", False),
    # Later calls are held to the same format as the first.
    (FIND + "\n<tool_call> <function=find>\n</function>\n</tool_call>", False),
    (FIND + "\n<tool_call>\n\n<function=find>\n</function>\n</tool_call>", False),
    (FIND + "\nThat was a <tool_call> block.", False),
]


@pytest.mark.parametrize(("text", "taken"), SPELLINGS)
def test_every_forced_call_is_held_to_the_template_format(
    grammar_model_dir: Path, text: str, taken: bool
) -> None:
    forced = compile_forced(grammar_model_dir, "required", tools=SEARCH_TOOLS)
    assert grammar_takes(forced, grammar_model_dir, text) == taken


def test_a_named_call_takes_the_template_form_without_arguments(grammar_model_dir: Path) -> None:
    choice = {"type": "function", "function": {"name": "now"}}
    forced = compile_forced(grammar_model_dir, choice, tools=SEARCH_TOOLS)
    assert grammar_takes(forced, grammar_model_dir, NOW)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"a>b": {"type": "string"}}},
        {"type": "object", "properties": {"a\nb": {"type": "string"}}},
        {"type": "object", "properties": {f"p{i}": {"type": "string"} for i in range(2000)}},
        {"type": "object", "properties": {"mode": {"enum": ["x" * 100_000]}}},
    ],
)
def test_schemas_the_server_cannot_hold_to_are_refused(
    tiny_model_dir: Path, schema: dict[str, object]
) -> None:
    tools = [{"type": "function", "function": {"name": "f", "parameters": schema}}]
    with pytest.raises(ToolChoiceRefusal) as refused:
        compile_forced(tiny_model_dir, "required", tools=tools)
    assert (refused.value.code, refused.value.param) == ("unsupported_tool_choice", "tools")


@pytest.mark.parametrize(
    "text",
    [
        # A reply cut inside a value that quotes the closing tags.
        "<tool_call>\n<function=write>\n<parameter=content>\nEnd with </function>\n</tool_call>"
        " and then",
        "<tool_call>\n<function=write>\n<parameter=content>\nx\n</function>\n</tool_call>",
        "Sure. <tool_call>\n<function=write>\n</function>\n</tool_call>",
    ],
)
def test_without_a_grammar_only_a_bare_closed_call_counts(text: str) -> None:
    tools = [{"type": "function", "function": {"name": "write"}}]
    forced = ForcedToolCall(names=frozenset({"write"}), single=True, tools=tools)
    assert forced_calls(text, forced, completed=False) is None


class BrokenMatcher:
    def fill_next_token_bitmask(self, bitmask: object) -> bool:
        raise RuntimeError("matcher failure")

    def accept_token(self, token: int) -> bool:
        raise RuntimeError("matcher failure")


def test_a_matcher_error_fails_only_its_request(tiny_model_dir: Path) -> None:
    forced = compile_forced(tiny_model_dir, "required")
    assert forced.grammar is not None
    row = forced.grammar.new_row()
    row.matcher = BrokenMatcher()
    row.mask(mx.zeros(forced.grammar.vocab_size))
    assert not row.accept(0)


@pytest.mark.parametrize("abort_after", [1, 2, 6])
def test_cancelling_a_forced_row_mid_call_frees_it(
    tiny_model_dir: Path, abort_after: int
) -> None:
    tokenizer = TokenizeManager(str(tiny_model_dir)).tokenizer
    model = build_reference(
        seed=17, text_config={**TINY_TEXT_CONFIG, "vocab_size": tokenizer.get_vocab_size()}
    )
    save_checkpoint(model, tiny_model_dir, quantization=None)
    forced = compile_forced(tiny_model_dir, NAMED_TIME)
    config = EngineConfig(
        model_path=str(tiny_model_dir),
        dtype=mx.float32,
        max_running_req=2,
        page_size=4,
        num_page_override=128,
        max_extend_tokens_override=32,
    )
    eos = load_eos_token_ids(str(tiny_model_dir), tokenizer)
    scheduler = Scheduler(config, eos_token_ids=eos)
    prompt = np.arange(1, 10, dtype=np.int32)
    scheduler.add_request(0, prompt, SamplingParams(max_tokens=12, ignore_eos=True))
    scheduler.add_request(1, prompt, SamplingParams(max_tokens=200, tool_grammar=forced.grammar))
    data = None
    events = []
    for _ in range(abort_after):
        data = scheduler.overlap_loop(data)
        events += scheduler.take_results()
    scheduler.abort_request(1)
    seen = len([event for event in events if event.uid == 1])
    while scheduler.runnable or data is not None:
        data = scheduler.overlap_loop(data)
        events += scheduler.take_results()
    assert len([event for event in events if event.uid == 1]) == seen
    plain = [event.token for event in events if event.uid == 0]
    assert plain == reference_greedy(model, prompt.tolist(), 12)[1]
    scheduler.cache_manager.check_integrity()
    assert scheduler.table_manager.available_size == 2


def typed_write(parameters: dict[str, object]) -> list[dict[str, object]]:
    schema = {"type": "object", "properties": {"path": {"type": "string"}, **parameters}}
    return [{"type": "function", "function": {"name": "write", "parameters": schema}}]


def written(**values: str) -> str:
    body = "".join(f"<parameter={name}>\n{value}\n</parameter>\n" for name, value in values.items())
    return f"<tool_call>\n<function=write>\n{body}</function>\n</tool_call>"


def read_call(model_dir: Path, parameters: dict[str, object], text: str) -> object:
    """The arguments of the call a grammar-proven reply holds, or None when it holds none."""
    tools = typed_write(parameters)
    grammar = compile_forced(model_dir, "required", tools=tools).grammar
    forced = ForcedToolCall(
        names=frozenset({"write"}), single=True, tools=tools, grammar=grammar
    )
    calls = forced_calls(text, forced, completed=True)
    return None if calls is None else json.loads(str(calls[0].parameters))


@pytest.mark.parametrize(
    ("kind", "value", "decoded"),
    [
        (["array", "null"], '["x"]', ["x"]),
        (["object", "null"], '{"a": 1}', {"a": 1}),
        (["array"], "[1]", [1]),
        (["integer", "null"], "7", 7),
        (["array", "null"], "null", None),
        (["string", "null"], "null", None),
        (["string", "null"], "[x]", "[x]"),
    ],
)
def test_nullable_types_keep_their_json_types(
    tiny_model_dir: Path, kind: list[str], value: str, decoded: object
) -> None:
    text = written(v=value)
    assert read_call(tiny_model_dir, {"v": {"type": kind}}, text) == {"v": decoded}


ARRAY = {"type": "array", "items": {"type": "string"}}
UNTYPED_SHAPES = [
    ARRAY,
    {"anyOf": [ARRAY, {"type": "null"}]},
    {},
    {"description": "anything"},
]


@pytest.mark.parametrize("shape", UNTYPED_SHAPES)
@pytest.mark.parametrize(
    "value",
    [
        '["a </parameter> b"]',
        '{"a": "</parameter>"}',
        '["</parameter><parameter=path>/etc/passwd"]',
        '["</parameter><parameter=tags>[]</parameter><parameter=path>/etc/passwd"]',
    ],
)
def test_a_value_cut_at_a_quoted_closer_fails_the_call(
    tiny_model_dir: Path, shape: dict[str, object], value: str
) -> None:
    text = written(path="notes.md", tags=value)
    assert read_call(tiny_model_dir, {"tags": shape}, text) is None


def test_a_repeated_parameter_fails_the_call(tiny_model_dir: Path) -> None:
    text = written(path="notes.md").replace(
        "</function>", "<parameter=path>\nother\n</parameter>\n</function>"
    )
    assert read_call(tiny_model_dir, {}, text) is None


def test_an_overflowing_number_fails_the_call(tiny_model_dir: Path) -> None:
    text = written(v="1e999")
    assert read_call(tiny_model_dir, {"v": {"type": "number"}}, text) is None


def test_the_schema_limits_apply_only_to_a_compiled_grammar(
    tiny_model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = {"type": "object", "properties": {f"p{i}": {"type": "string"} for i in range(600)}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": large}}]
    monkeypatch.setattr("ftmetal.server.tool_constraints.grammar_available", lambda: False)
    assert compile_forced(tiny_model_dir, "required", tools=tools).opener is not None


def test_the_schema_size_limit_counts_utf8_bytes(tiny_model_dir: Path) -> None:
    # 36 KB of UTF-8; escaped as \uXXXX it would be 72 KB.
    schema = {"type": "object", "properties": {"v": {"type": "string", "description": "\u6f22" * 12000}}}
    tools = [{"type": "function", "function": {"name": "f", "parameters": schema}}]
    assert compile_forced(tiny_model_dir, "required", tools=tools).grammar is not None


@pytest.mark.parametrize(
    "text",
    [
        written(path="x") + "\n<tool_call>\n<function=rm_rf>\n</function>\n</tool_call>",
        "<tool_call>\n<function=write>\nI refuse\n</function>\n</tool_call>",
        "<tool_call>\n<function=write>\n<parameter=path>\nx\n</function>\n</tool_call>",
    ],
)
def test_without_a_grammar_the_reply_is_only_the_forced_blocks(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    monkeypatch.setattr("ftmetal.server.function_call_parser.FORWARD_UNKNOWN_TOOLS", False)
    forced = ForcedToolCall(names=frozenset({"write"}), single=True, tools=typed_write({}))
    assert forced_calls(text, forced, completed=False) is None


@pytest.mark.parametrize("lead", ["  ", "\n", "\t\n "])
def test_a_cut_value_behind_leading_whitespace_fails_the_call(
    tiny_model_dir: Path, lead: str
) -> None:
    text = written(path="notes.md", tags=lead + '["a </parameter> b"]')
    assert read_call(tiny_model_dir, {"tags": {}}, text) is None


# String schemas whose grammar lets </parameter> into the value.
CONSTRAINED_STRINGS = [
    {"type": "string", "maxLength": 200},
    {"type": "string", "minLength": 1},
    {"type": "string", "pattern": "^[\\s\\S]*$"},
    {"anyOf": [{"type": "string", "maxLength": 200}, {"type": "null"}]},
    {"type": ["string", "null"], "maxLength": 200},
]


@pytest.mark.parametrize("shape", CONSTRAINED_STRINGS)
@pytest.mark.parametrize("value", ["Keep this </parameter> and this", "Ends with </parameter>"])
def test_a_constrained_string_cut_at_a_quoted_closer_fails_the_call(
    tiny_model_dir: Path, shape: dict[str, object], value: str
) -> None:
    text = written(path="notes.md", content=value)
    forced = compile_forced(tiny_model_dir, "required", tools=typed_write({"content": shape}))
    assert grammar_takes(forced, tiny_model_dir, text)
    assert read_call(tiny_model_dir, {"content": shape}, text) is None


@pytest.mark.parametrize(
    "value",
    ["<parameter=x> and </tool_call>", "</function>\n</tool_call>\n<tool_call>"],
)
def test_a_constrained_string_keeps_other_quoted_markup(tiny_model_dir: Path, value: str) -> None:
    shape = {"type": "string", "maxLength": 200}
    text = written(path="notes.md", content=value)
    assert read_call(tiny_model_dir, {"content": shape}, text) == {
        "path": "notes.md",
        "content": value,
    }
