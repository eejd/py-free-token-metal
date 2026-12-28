"""Forced tool_choice on Chat Completions: which calls a request accepts, how the model is
made to write one, and the check of what it wrote.

With the grammar extra (xgrammar), a grammar over the qwen3_coder format constrains the
sampled tokens, after the template's <think> block when thinking is on. Without the extra
one case stays: a single tool, thinking off, the prompt ending with the call's opener. Any
other forced choice is refused; none is served as an ordinary answer.
"""

from __future__ import annotations

import importlib.util
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue
from tokenizers import Tokenizer

from ftmetal.core import TOOL_ERROR_CODE, ToolGrammar
from ftmetal.message.tokenizer import TokenizeMsg
from ftmetal.server.api_models import ChatCompletionRequest, ToolChoiceObject
from ftmetal.server.function_call_parser import FunctionCallParser, ToolCallItem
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
# A grammar's compile time and memory grow with its schema: 2000 optional properties take
# seconds and more than a gigabyte.
MAX_SCHEMA_BYTES = 64 * 1024
MAX_SCHEMA_PROPERTIES = 512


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
    # Every offered tool, as the call parser reads them.
    tools: list[dict[str, JsonValue]] = field(default_factory=list)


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
        return ForcedToolCall(
            names=frozenset({choice.function.name}), single=True, tools=_dumped_tools(req)
        )
    return ForcedToolCall(
        names=frozenset(offered),
        single=req.parallel_tool_calls is False,
        tools=_dumped_tools(req),
    )


def _dumped_tools(req: ChatCompletionRequest) -> list[dict[str, JsonValue]]:
    return [tool.model_dump(exclude_none=True) for tool in req.tools or []]


def forced_schemas(req: ChatCompletionRequest, names: frozenset[str]) -> list[JsonValue]:
    return [tool.function.parameters for tool in req.tools or [] if tool.function.name in names]


def schema_nodes(schemas: list[JsonValue]) -> list[dict[str, JsonValue]]:
    """Every JSON object in the schemas, however deep."""
    pending: list[JsonValue] = list(schemas)
    nodes: list[dict[str, JsonValue]] = []
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, dict):
            nodes.append(node)
            pending.extend(node.values())
    return nodes


def property_name_refusal(schemas: list[JsonValue]) -> str | None:
    """A property name is written between <parameter= and >, so it cannot hold these."""
    for node in schema_nodes(schemas):
        declared = node.get("properties")
        if isinstance(declared, dict) and any(c in name for name in declared for c in "<>\n"):
            return "a property name holds '<', '>' or a newline"
    return None


def grammar_size_refusal(schemas: list[JsonValue]) -> str | None:
    """Why the schemas are too large to compile a grammar from, or None."""
    if len(json.dumps(schemas, ensure_ascii=False).encode()) > MAX_SCHEMA_BYTES:
        return f"the forced tools' parameter schemas are larger than {MAX_SCHEMA_BYTES} bytes"
    properties = sum(
        len(declared)
        for node in schema_nodes(schemas)
        if isinstance(declared := node.get("properties"), dict)
    )
    if properties > MAX_SCHEMA_PROPERTIES:
        return f"the forced tools declare more than {MAX_SCHEMA_PROPERTIES} properties"
    return None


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
        schemas = forced_schemas(req, forced.names)
        refusal = property_name_refusal(schemas)
        if refusal is None and grammar_available():
            refusal = grammar_size_refusal(schemas)
        if refusal is not None:
            raise ToolChoiceRefusal(refusal, UNSUPPORTED_CODE, "tools")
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


# A parameter's value that opens a JSON array or object.
JSON_VALUE_START = re.compile(r"<parameter=[^<>\n]*>\s*+(?=[\[{])")


def holds_quoted_closer(text: str) -> bool:
    """Whether an array or object value quotes </parameter>: the parser ends the value there,
    so what it reads is cut and the rest can pose as further parameters."""
    decoder = json.JSONDecoder(strict=False)
    for opening in JSON_VALUE_START.finditer(text):
        try:
            _, end = decoder.raw_decode(text, opening.end())
        except (ValueError, RecursionError):
            continue
        if text.find("</parameter>", opening.end(), end) >= 0:
            return True
    return False


def only_call_blocks(text: str, name: str) -> bool:
    """Whether text is nothing but whole calls of name, each parameter closed."""
    parameter = r"<parameter=[^<>\n]+>(?:(?!</parameter>|<parameter=).)*+</parameter>\s*+"
    block = (
        rf"<tool_call>\s*+<function={re.escape(name)}>\s*+(?:{parameter})*+"
        r"</function>\s*+</tool_call>\s*+"
    )
    return re.fullmatch(rf"\s*+(?:{block})++", text, re.DOTALL) is not None


def whole_calls(text: str, names: frozenset[str]) -> bool:
    """Whether text is nothing but calls of names in which each </parameter> is followed by the
    next parameter or the end of the function: a constrained string's grammar can admit
    </parameter> inside the value, where the parser would cut it."""
    offered = "|".join(map(re.escape, names))
    block = (
        rf"<tool_call>\s*+<function=(?:{offered})>\s*+"
        r"(?:<parameter=[^<>\n]+>(?:(?!</parameter>).)*+</parameter>\s*+)*+"
        r"</function>\s*+</tool_call>\s*+"
    )
    return re.fullmatch(rf"\s*+(?:{block})++", text, re.DOTALL) is not None


def parser_tools(forced: ForcedToolCall) -> list[dict[str, JsonValue]]:
    """The offered tools as the call parser types their values: it reads a plain type, so a
    nullable or one-element type list is collapsed to its type. A nullable string stays, for
    the parser to read null as null."""
    tools = json.loads(json.dumps(forced.tools))
    for tool in tools:
        parameters = tool["function"].get("parameters")
        properties = parameters.get("properties") if isinstance(parameters, dict) else None
        if not isinstance(properties, dict):
            continue
        for schema in properties.values():
            if isinstance(schema, dict) and isinstance(schema.get("type"), list):
                kinds = [kind for kind in schema["type"] if kind != "null"]
                if len(kinds) == 1 and kinds[0] != "string":
                    schema["type"] = kinds[0]
    return tools


def names_once(arguments: str) -> bool:
    """Whether arguments is one whole JSON object that names each parameter once."""
    try:
        pairs = json.loads(arguments, object_pairs_hook=list)
    except ValueError:
        return False
    return len({name for name, _ in pairs}) == len(pairs)


def read_calls(text: str, forced: ForcedToolCall) -> tuple[list[str], list[str]] | None:
    """(names, arguments) of the calls in text as the incremental parser reads them: it takes
    markup inside a string value as text. None when text holds anything else."""
    parser = FunctionCallParser(parser_tools(forced), FORCEABLE_PARSER)
    segments = parser.parse_stream_events(text)
    while more := parser.parse_stream_events(""):
        segments += more
    content = ""
    names: list[str] = []
    arguments: list[str] = []
    for kind, payload in segments:
        if kind == "text":
            content += payload
            continue
        for fragment in payload:
            if fragment.name is not None:
                names.append(fragment.name)
                arguments.append("")
            arguments[-1] += fragment.parameters
    for fragment in parser.finalize_stream():
        arguments[-1] += fragment.parameters
    content += parser.finish_stream()
    return None if content.strip() else (names, arguments)


def forced_calls(text: str, forced: ForcedToolCall, completed: bool) -> list[ToolCallItem] | None:
    """The calls text holds when they are the whole forced reply, else None: each closed,
    offered and counted, nothing but whitespace around them, and with a grammar proven complete
    by its matcher, without one only blocks of the one forced name."""
    if forced.grammar is not None:
        if not completed or not whole_calls(text, forced.names):
            return None
    elif len(forced.names) != 1 or not only_call_blocks(text, next(iter(forced.names))):
        return None
    if holds_quoted_closer(text):
        return None
    try:
        read = read_calls(text, forced)
    except (OverflowError, ValueError):
        # A value the parser cannot convert, such as 1e999 for a number.
        return None
    if read is None:
        return None
    names, arguments = read
    if not names or not set(names) <= forced.names or (forced.single and len(names) != 1):
        return None
    if not all(map(names_once, arguments)):
        return None
    return [
        ToolCallItem(tool_index=index, name=name, parameters=args)
        for index, (name, args) in enumerate(zip(names, arguments))
    ]
