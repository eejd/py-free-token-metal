"""The xgrammar side of forced tool calls: grammar compilation and per-request matchers.

Imports the optional grammar extra (xgrammar and the transformers it requires), so only
tool_constraints imports this module, and only after it has found xgrammar installed.
"""

from __future__ import annotations

import threading

import mlx.core as mx
import numpy as np
import xgrammar as xgr
from pydantic import JsonValue
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from xgrammar.kernels.apply_token_bitmask_mlx import apply_token_bitmask_mlx
from xgrammar.structural_tag import (
    ConstStringFormat,
    Format,
    OptionalFormat,
    OrFormat,
    SequenceFormat,
    TagFormat,
    TagsWithSeparatorFormat,
    TriggeredTagsFormat,
)

# The template closes a call without arguments right after the function line.
CALL_END = "</function>\n</tool_call>"
# The compiled grammars of past requests' schemas, kept for the model's life.
CACHE_LIMIT_BYTES = 256 * 1024 * 1024


def template_calls(calls: Format, parallel: bool) -> Format:
    """xgrammar's qwen3 call format held to the template's: every call, not only the first,
    in exact markup, one newline between calls and nothing else."""
    if isinstance(calls, TagFormat):
        return calls.model_copy(update={"end": CALL_END})
    # required: xgrammar leaves everything but its trigger free after the first call.
    assert isinstance(calls, TriggeredTagsFormat)
    tags = [tag.model_copy(update={"end": CALL_END}) for tag in calls.tags]
    if not parallel:
        return OrFormat(elements=list(tags))
    return SequenceFormat(
        elements=[
            TagsWithSeparatorFormat(tags=tags, separator="\n", at_least_one=True),
            OptionalFormat(content=ConstStringFormat(value="\n")),
        ]
    )


class XGrammarRow:
    """A matcher over one request's sampled tokens (core.ToolRow). A matcher error fails the
    row, so accept refuses the next token and only this request ends."""

    def __init__(self, compiled: xgr.CompiledGrammar, vocab_size: int) -> None:
        self.matcher = xgr.GrammarMatcher(compiled)
        self.vocab_size = vocab_size
        self.bitmask = xgr.allocate_token_bitmask(1, vocab_size)
        self.failed = False

    @property
    def completed(self) -> bool:
        return not self.failed and self.matcher.is_completed()

    @property
    def terminated(self) -> bool:
        return not self.failed and self.matcher.is_terminated()

    def mask(self, logits: mx.array) -> mx.array:
        try:
            self.bitmask.fill_(-1)
            self.matcher.fill_next_token_bitmask(self.bitmask)
            allowed = self.bitmask.numpy()
            if not self.matcher.is_completed():
                # No stop token before the call is complete, whatever the matcher left set.
                words = allowed[0].view(np.uint32)
                for token in self.matcher.stop_token_ids:
                    words[token >> 5] &= ~np.uint32(1 << (token & 31))
        except RuntimeError:
            self.failed = True
            return logits
        return apply_token_bitmask_mlx(mx.array(allowed), logits[None], self.vocab_size)[0]

    def accept(self, token: int) -> bool:
        if self.failed:
            return False
        try:
            return self.matcher.accept_token(token)
        except RuntimeError:
            self.failed = True
            return False


class XGrammarGrammar:
    """A compiled forced-call grammar (core.ToolGrammar)."""

    def __init__(self, compiled: xgr.CompiledGrammar, vocab_size: int) -> None:
        self.compiled = compiled
        self.vocab_size = vocab_size

    def new_row(self) -> XGrammarRow:
        return XGrammarRow(self.compiled, self.vocab_size)


class XGrammarCompiler:
    """One loaded model's grammar compiler: its tokenizer info and compiled-grammar cache,
    never a matcher."""

    def __init__(self, tokenizer: Tokenizer, vocab_size: int, stop_token_ids: list[int]) -> None:
        info = xgr.TokenizerInfo.from_huggingface(
            PreTrainedTokenizerFast(tokenizer_object=tokenizer),
            vocab_size=vocab_size,
            stop_token_ids=stop_token_ids,
        )
        self.vocab_size = vocab_size
        self.compiler = xgr.GrammarCompiler(info, cache_limit_bytes=CACHE_LIMIT_BYTES)
        self.lock = threading.Lock()

    def compile(
        self,
        tools: list[dict[str, JsonValue]],
        tool_choice: str | dict[str, JsonValue],
        *,
        thinking: bool,
        parallel: bool,
    ) -> XGrammarGrammar | None:
        """The grammar of a forced qwen3_coder call, or None when a tool's schema cannot be
        compiled. xgrammar's error quotes the client's schema, so it is dropped here."""
        try:
            tag = xgr.get_model_structural_tag(
                "qwen_3_coder",
                tools=tools,
                tool_choice=tool_choice,
                reasoning="enabled" if thinking else "disabled",
                parallel_tool_calls=parallel,
            )
            # The calls follow the reasoning block, when the prompt opened one.
            if thinking:
                assert isinstance(tag.format, SequenceFormat)
                tag.format.elements[-1] = template_calls(tag.format.elements[-1], parallel)
            else:
                tag.format = template_calls(tag.format, parallel)
            with self.lock:
                compiled = self.compiler.compile_structural_tag(tag)
        except (RuntimeError, ValueError):
            return None
        return XGrammarGrammar(compiled, self.vocab_size)
