"""Forced tool_choice on Chat Completions: which calls a request accepts, how the model is
made to write one, and the check of what it wrote.

With the grammar extra (xgrammar), a grammar over the qwen3_coder format constrains the
sampled tokens, after the template's <think> block when thinking is on. Without the extra
one case stays: a single tool, thinking off, the prompt ending with the call's opener. Any
other forced choice is refused; none is served as an ordinary answer.
"""

from __future__ import annotations

import importlib.util
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue
from tokenizers import Tokenizer

from ftmetal.core import TOOL_ERROR_CODE, ToolGrammar
from ftmetal.message.tokenizer import TokenizeMsg
from ftmetal.server.api_models import ChatCompletionRequest, ToolChoiceObject
from ftmetal.tokenizer import (
    MODEL_CONFIG_FILE,
    TokenizeManager,
    load_eos_token_ids,
    read_json_object,
)

# The tool format the grammar and the opener are written for.
FORCEABLE_PARSER = "qwen3_coder"
UNSUPPORTED_CODE = "unsupported_tool_choice"
INVALID_CODE = "invalid_tool_choice"
INCOMPLETE_CODE = "incomplete_tool_choice"
GENERATION_CODE = TOOL_ERROR_CODE

CALL_OPENING = "<tool_call>"
CALL_BLOCK = re.compile(
    r"<tool_call>\s*<function=([^<>\n]+)>.*?</function>\s*</tool_call>", re.DOTALL
)


class ToolChoiceRefusal(ValueError):
    """A forced tool_choice the server will not serve: an HTTP 400."""

    def __init__(self, message: str, code: str, param: str = "tool_choice") -> None:
        super().__init__(message)
        self.code = code
        self.param = param


class GrammarSource(Protocol):
    """xgrammar_constraints.XGrammarCompiler, named without importing the optional extra."""

    def compile(
        self,
        tools: list[dict[str, JsonValue]],
        tool_choice: str | dict[str, JsonValue],
        *,
        thinking: bool,
        parallel: bool,
    ) -> ToolGrammar | None: ...


@dataclass(kw_only=True)
class ForcedToolCall:
    """The calls a forced tool_choice accepts, and how the model is held to them."""

    names: frozenset[str]
    # Exactly one call: a named choice, or parallel_tool_calls false.
    single: bool
    # The prompt opens a <think> block, so reasoning precedes the call.
    thinking: bool = False
    grammar: ToolGrammar | None = None
    # Without a grammar: the text the prompt ends with, inside the call.
    opener: str | None = None


def forced_tool_call(req: ChatCompletionRequest) -> ForcedToolCall | None:
    """The calls req's tool_choice forces, or None when it forces none."""
    choice = req.tool_choice
    if choice is None or choice == "auto" or choice == "none":
        return None
    offered = [tool.function.name for tool in req.tools or []]
    if not offered:
        raise ToolChoiceRefusal("tool_choice needs a non-empty tools list", INVALID_CODE, "tools")
    if len(set(offered)) != len(offered):
        raise ToolChoiceRefusal("tools names a function twice", INVALID_CODE, "tools")
    for name in offered:
        # The name is written between <function= and >, so it must not carry a tag
        # delimiter, a newline, or padding the parser would strip.
        if not name or name != name.strip() or any(c in name for c in "<>\n"):
            raise ToolChoiceRefusal(
                f"tool name {name!r} cannot be forced: it must be non-empty, with no '<', '>', "
                "newline or surrounding whitespace",
                INVALID_CODE,
                "tools",
            )
    if isinstance(choice, ToolChoiceObject):
        if choice.function.name not in offered:
            raise ToolChoiceRefusal(
                f"tool_choice names {choice.function.name!r}, which is not in tools", INVALID_CODE
            )
        return ForcedToolCall(names=frozenset({choice.function.name}), single=True)
    return ForcedToolCall(names=frozenset(offered), single=req.parallel_tool_calls is False)


def grammar_available() -> bool:
    return importlib.util.find_spec("xgrammar") is not None


def thinking_mode(prompt: str) -> bool | None:
    """Whether the rendered prompt leaves a <think> block open; None for an ending the
    forced-call formats do not cover."""
    tail = prompt.rstrip()
    if tail.endswith("<think>"):
        return True
    if tail.endswith(("</think>", "<|im_start|>assistant")):
        return False
    return None


def model_vocab_size(model_path: str) -> int:
    """The width of the model's logits, from its config.json (text_config's on a nested one)."""
    config = read_json_object(Path(model_path) / MODEL_CONFIG_FILE)
    text_config = config.get("text_config")
    nested = text_config if isinstance(text_config, dict) else config
    vocab_size = nested.get("vocab_size")
    assert isinstance(vocab_size, int), f"{model_path}: {MODEL_CONFIG_FILE} has no vocab_size"
    return vocab_size


def build_grammar_source(model_path: str, tokenizer: Tokenizer) -> GrammarSource:
    from ftmetal.server.xgrammar_constraints import XGrammarCompiler

    return XGrammarCompiler(
        tokenizer,
        model_vocab_size(model_path),
        sorted(load_eos_token_ids(model_path, tokenizer)),
    )


class ForcedToolCompiler:
    """One loaded model's forced tool calls; the grammar compiler is built on first use."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.grammars: GrammarSource | None = None

    def compile(
        self,
        forced: ForcedToolCall,
        req: ChatCompletionRequest,
        msg: TokenizeMsg,
        manager: TokenizeManager,
        model_path: str,
        tool_call_parser: str,
    ) -> None:
        """Fill in forced's thinking mode and its grammar or opener. Blocking."""
        if tool_call_parser != FORCEABLE_PARSER:
            raise ToolChoiceRefusal(
                f"tool_choice forcing is not supported for tool_call_parser {tool_call_parser!r}",
                UNSUPPORTED_CODE,
            )
        prompt = manager.render_prompt(msg)
        thinking = thinking_mode(prompt)
        if thinking is None:
            raise ToolChoiceRefusal(
                "tool_choice forcing is not supported for this chat template's generation prompt",
                UNSUPPORTED_CODE,
            )
        forced.thinking = thinking
        if not grammar_available():
            if len(forced.names) != 1 or not prompt.rstrip().endswith("</think>"):
                raise ToolChoiceRefusal(
                    "this tool_choice needs the grammar extra (ftmetal[grammar], xgrammar); "
                    "without it only one tool can be forced, with thinking disabled "
                    "(enable_thinking=false)",
                    UNSUPPORTED_CODE,
                )
            (name,) = forced.names
            forced.opener = f"<tool_call>\n<function={name}>\n"
            return
        with self.lock:
            if self.grammars is None:
                self.grammars = build_grammar_source(model_path, manager.tokenizer)
        choice = req.tool_choice
        forced.grammar = self.grammars.compile(
            [tool.model_dump(exclude_none=True) for tool in req.tools or []],
            choice.model_dump() if isinstance(choice, ToolChoiceObject) else "required",
            thinking=thinking,
            parallel=not forced.single,
        )
        if forced.grammar is None:
            raise ToolChoiceRefusal(
                "a tool's parameter schema is not supported by the grammar compiler",
                UNSUPPORTED_CODE,
                "tools",
            )


def holds_forced_call(text: str, forced: ForcedToolCall, completed: bool) -> bool:
    """Whether text holds the forced call whole: every call closed, offered and counted, and
    with a grammar proven complete by its matcher."""
    if forced.grammar is not None and not completed:
        return False
    names = CALL_BLOCK.findall(text)
    if not names or not set(names) <= forced.names or (forced.single and len(names) != 1):
        return False
    return CALL_OPENING not in CALL_BLOCK.sub("", text)
