"""Chat-template rendering and encoding, incremental detokenization and stop strings; a
conversation's reasoning_effort is quantized onto the vocabulary probed from its template.

Port of FreeToken tokenizer/tokenize.py and tokenizer/detokenize.py. Divergences: the
tokenizers library and a jinja2 environment that mirrors apply_chat_template replace
transformers; stop strings are matched here over the decoded text (the scheduler knows
only EOS and max_tokens), so a match finishes the reply and the caller aborts the
request; a request's decode state is created when its prompt is tokenized, so tokens
that arrive after a stop, an abort or an error are dropped; text ending in a partial
UTF-8 character is held back whole, and flushed as is when the request finishes; a
conversation's reusable prefix ends where its rendering without the generation prompt
does, when that encoding is a prefix of the prompt's (FreeToken has no such boundary),
moved past the expansion of the image placeholders it holds, so each image is processed
once; resolve_thinking_mode is FreeToken's, for the reasoning parser's force_reasoning;
a conversation's later system messages are preserved or folded per its inline system policy,
the auto mode probed from the template once per (tools, kwargs), as FreeToken does.

A raw prompt gets the special tokens tokenizer.json's post-processor adds, which is what
transformers 5 adds for FreeToken: none for Qwen3.6, and none for Gemma4 either (its
post-processor has no <bos>), so a raw Gemma4 prompt starts with BOS only when the
client writes <bos> into it.
"""

from __future__ import annotations

import codecs
import json
import logging
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NoReturn

import numpy as np
from jinja2 import TemplateError, nodes
from jinja2.ext import Extension, loopcontrols
from jinja2.parser import Parser
from jinja2.sandbox import ImmutableSandboxedEnvironment
from pydantic import JsonValue
from tokenizers import Tokenizer

from ftmetal.core import SamplingParams, TokenScore
from ftmetal.effort import (
    THINKING_OFF_KWARGS,
    EffortProfile,
    ThinkingProfile,
    effective_efforts,
    is_disable_effort,
    probe_effort_profile,
    probe_thinking_profile,
    quantize_effort,
    thinking_off_kwargs,
)
from ftmetal.inline_system import (
    has_inline_system,
    normalize_inline_system,
    probe_inline_system,
)
from ftmetal.message.backend import UserMsg
from ftmetal.message.frontend import ScoredToken, UserReply
from ftmetal.message.tokenizer import DetokenizeMsg, TokenizeMsg
from ftmetal.mm.processor import MMProcessor, find_all

logger = logging.getLogger(__name__)

TOKENIZER_FILE = "tokenizer.json"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
CHAT_TEMPLATE_FILE = "chat_template.jinja"
GENERATION_CONFIG_FILE = "generation_config.json"
MODEL_CONFIG_FILE = "config.json"
# The tokenizer_config.json entries apply_chat_template hands the template (Gemma's opens
# with bos_token).
TEMPLATE_SPECIAL_TOKENS = ("bos_token", "eos_token", "pad_token", "unk_token")
# What a byte-level decode yields for a UTF-8 sequence the last token left incomplete.
REPLACEMENT_CHARACTER = "�"
# The (tools, kwargs) combinations whose probed inline system mode is kept.
MAX_INLINE_SYSTEM_MODES = 128
# The conversation the reasoning-effort and thinking probes render.
EFFORT_PROBE_MESSAGES: list[dict[str, JsonValue]] = [{"role": "user", "content": "ping"}]


def read_json_object(path: Path) -> dict[str, object]:
    """A checkpoint's JSON config file; an empty object when the file is absent."""
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def load_eos_token_ids(model_path: str, tokenizer: Tokenizer) -> set[int]:
    """generation_config.json's eos_token_id (an id or a list) plus the tokenizer's eos token.

    A checkpoint without generation_config.json can still list its stop ids in config.json.
    """
    eos_token_ids: set[int] = set()
    model_dir = Path(model_path)
    if (model_dir / GENERATION_CONFIG_FILE).is_file():
        stop_ids_file = model_dir / GENERATION_CONFIG_FILE
    else:
        stop_ids_file = model_dir / MODEL_CONFIG_FILE
    checkpoint_eos = read_json_object(stop_ids_file).get("eos_token_id")
    if isinstance(checkpoint_eos, int):
        eos_token_ids.add(checkpoint_eos)
    elif isinstance(checkpoint_eos, list):
        eos_token_ids.update(token for token in checkpoint_eos if isinstance(token, int))
    eos_token = read_json_object(model_dir / TOKENIZER_CONFIG_FILE).get("eos_token")
    eos_token_id = tokenizer.token_to_id(eos_token) if isinstance(eos_token, str) else None
    if eos_token_id is not None:
        eos_token_ids.add(eos_token_id)
    if not eos_token_ids:
        raise ValueError(f"{model_path} names no EOS token")
    return eos_token_ids


def load_sampling_defaults(model_path: str) -> SamplingParams:
    """The checkpoint's recommended temperature, top_k and top_p; greedy when do_sample is off."""
    config = read_json_object(Path(model_path) / GENERATION_CONFIG_FILE)
    framework = SamplingParams()
    temperature = config.get("temperature")
    top_k = config.get("top_k")
    top_p = config.get("top_p")
    if config.get("do_sample") is False:
        return framework
    else:
        return SamplingParams(
            temperature=(
                float(temperature)
                if isinstance(temperature, int | float)
                else framework.temperature
            ),
            top_k=top_k if isinstance(top_k, int) else framework.top_k,
            top_p=float(top_p) if isinstance(top_p, int | float) else framework.top_p,
        )


def resolve_thinking_mode(
    chat_template_kwargs: dict[str, JsonValue] | None, tools: list[dict[str, JsonValue]] | None
) -> Literal["thinking", "chat"]:
    """Whether a chat request thinks: when tools are offered or chat_template_kwargs asks."""
    ctk = chat_template_kwargs or {}
    if tools or ctk.get("enable_thinking") or ctk.get("thinking"):
        return "thinking"
    elif ctk.get("thinking_mode") == "thinking":
        return "thinking"
    else:
        return "chat"


class GenerationBlocks(Extension):
    """transformers' {% generation %} ... {% endgeneration %}, which marks the assistant's
    tokens for training masks: rendered as what it encloses, as apply_chat_template renders it."""

    tags = {"generation"}

    def parse(self, parser: Parser) -> list[nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def raise_exception(message: str) -> NoReturn:
    raise TemplateError(message)


def tojson(
    value: JsonValue,
    ensure_ascii: bool = False,
    indent: int | None = None,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    # jinja's own tojson escapes <, > and & for HTML; chat templates expect plain JSON.
    return json.dumps(
        value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


class TokenizeManager:
    def __init__(self, model_path: str, mm_processor: MMProcessor | None = None) -> None:
        path = Path(model_path)
        self.tokenizer = Tokenizer.from_file(str(path / TOKENIZER_FILE))
        # None: the model takes no images.
        self.mm_processor = mm_processor
        # The environment apply_chat_template renders with.
        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, GenerationBlocks]
        )
        environment.filters["tojson"] = tojson
        environment.globals["raise_exception"] = raise_exception
        tokenizer_config = read_json_object(path / TOKENIZER_CONFIG_FILE)
        # As transformers: chat_template.jinja, else tokenizer_config.json's chat_template (the
        # Llama 3 conversions store it there).
        template_path = path / CHAT_TEMPLATE_FILE
        if template_path.is_file():
            template = template_path.read_text()
        else:
            template = tokenizer_config.get("chat_template")
            if not isinstance(template, str):
                raise ValueError(
                    f"{model_path}: no {CHAT_TEMPLATE_FILE} and no chat_template string in "
                    f"{TOKENIZER_CONFIG_FILE}"
                )
        self.chat_template = environment.from_string(template)
        self.special_tokens: dict[str, str] = {}
        for name in TEMPLATE_SPECIAL_TOKENS:
            token = tokenizer_config.get(name)
            if isinstance(token, str):
                self.special_tokens[name] = token
        self.has_warned_unstable_template = False
        # The template's effort and thinking controls, probed on first use.
        self.probed_effort_profile: EffortProfile | None = None
        self.probed_thinking_profile: ThinkingProfile | None = None
        self.probed_byte_level: bool | None = None
        self.effort_lock = threading.Lock()
        # (requested effort, the gear it was served as) pairs already logged.
        self.logged_effort_maps: set[tuple[str, str | None]] = set()
        # The probed inline system mode per JSON (tools, kwargs), oldest first.
        self.inline_system_lock = threading.Lock()
        self.inline_system_modes: dict[str, str] = {}

    def byte_level(self) -> bool:
        """is_byte_level of this tokenizer, probed once: it serializes the whole tokenizer,
        so call it off the event loop."""
        if self.probed_byte_level is None:
            self.probed_byte_level = is_byte_level(self.tokenizer)
        return self.probed_byte_level

    def render_prompt(self, msg: TokenizeMsg, add_generation_prompt: bool = True) -> str:
        """The prompt text. A conversation's reasoning_effort is quantized first: every render
        path (worker, frontend check, count_tokens) must agree."""
        if isinstance(msg.text, str):
            return msg.text
        kwargs = self.sanitize_effort(msg.chat_template_kwargs)
        if kwargs.get("enable_thinking") is False:
            kwargs = thinking_off_kwargs(kwargs, self.thinking_profile())
        messages = msg.text
        policy = msg.inline_system_policy
        if policy is not None and policy not in ("auto", "preserve", "fold"):
            raise ValueError(f"invalid inline system policy: {policy}")
        elif policy is not None and has_inline_system(messages):
            mode = self.inline_system_mode(msg.tools, kwargs) if policy == "auto" else policy
            messages = normalize_inline_system(messages, mode)
        text = self.render_template(messages, msg.tools, kwargs, add_generation_prompt)
        if add_generation_prompt and msg.tool_opener:
            return text + msg.tool_opener
        return text

    def inline_system_mode(
        self, tools: list[dict[str, JsonValue]] | None, kwargs: dict[str, JsonValue]
    ) -> str:
        """Whether the template keeps a late system message as its own turn without changing
        the tokens around it (preserve) or not (fold), probed once per (tools, kwargs)."""
        key = json.dumps([tools, kwargs], sort_keys=True)
        with self.inline_system_lock:
            if key not in self.inline_system_modes:
                mode, reason = probe_inline_system(
                    lambda messages: self.render_template(
                        messages, deepcopy(tools), deepcopy(kwargs)
                    ),
                    self.tokenizer,
                )
                if len(self.inline_system_modes) >= MAX_INLINE_SYSTEM_MODES:
                    self.inline_system_modes.pop(next(iter(self.inline_system_modes)))
                self.inline_system_modes[key] = mode
                logger.info(f"Anthropic inline system policy: {mode} ({reason})")
            return self.inline_system_modes[key]

    def render_template(
        self,
        messages: list[dict[str, JsonValue]],
        tools: list[dict[str, JsonValue]] | None,
        chat_template_kwargs: dict[str, JsonValue],
        add_generation_prompt: bool = True,
    ) -> str:
        """Raw render, no effort sanitation: the probes need unsupported values to reach the
        template so that a rejection is observable."""
        if "reasoning_effort" in chat_template_kwargs:
            # Broadcast in every spelling templates read (muse-glimmer grades
            # reasoning_strength); one the caller spelled out wins.
            chat_template_kwargs = {
                "reasoning_strength": chat_template_kwargs["reasoning_effort"],
                **chat_template_kwargs,
            }
        return self.chat_template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            **self.special_tokens,
            **chat_template_kwargs,
        )

    def effort_profile(self) -> EffortProfile:
        """The template's reasoning-effort vocabulary, probed once and cached."""
        with self.effort_lock:
            if self.probed_effort_profile is None:
                profile = probe_effort_profile(self.probe_render)
                supported = sorted(profile.supported) or "(none)"
                logger.info(
                    f"reasoning-effort profile: supported={supported} default={profile.default}"
                )
                self.probed_effort_profile = profile
            return self.probed_effort_profile

    def thinking_profile(self) -> ThinkingProfile:
        """The template's thinking toggles and effort vocabulary, probed once and cached."""
        efforts = self.effort_profile()
        with self.effort_lock:
            if self.probed_thinking_profile is None:
                self.probed_thinking_profile = probe_thinking_profile(self.probe_render, efforts)
            return self.probed_thinking_profile

    def probe_render(
        self, chat_template_kwargs: dict[str, JsonValue], tools: list[dict[str, JsonValue]] | None
    ) -> str:
        """The probe conversation rendered with one probe's kwargs and tools."""
        return self.render_template(EFFORT_PROBE_MESSAGES, tools, chat_template_kwargs)

    def sanitize_effort(self, chat_template_kwargs: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """chat_template_kwargs as the template is rendered with them: reasoning_effort quantized
        onto the template's vocabulary, or dropped when nothing in it is close enough. On a
        template with a thinking toggle, a thinking-off toggle wins over an effort, and a
        disabling effort the template has no gear for (none, off) turns the toggle off unless
        the request set it."""
        if "reasoning_effort" not in chat_template_kwargs:
            return chat_template_kwargs
        raw = chat_template_kwargs["reasoning_effort"]
        profile = self.effort_profile()
        is_toggleable = self.thinking_profile().toggleable
        toggle = chat_template_kwargs.get("enable_thinking")
        without_effort = {
            name: value
            for name, value in chat_template_kwargs.items()
            if name != "reasoning_effort"
        }
        has_gear = isinstance(raw, str) and raw in effective_efforts(profile)
        if is_toggleable and toggle is False:
            return without_effort
        elif is_toggleable and is_disable_effort(raw) and not has_gear and toggle is None:
            return {**THINKING_OFF_KWARGS, **without_effort, "enable_thinking": False}
        elif is_toggleable and is_disable_effort(raw) and not has_gear:
            return without_effort
        else:
            mapped = quantize_effort(raw, profile)
            if mapped == raw:
                return chat_template_kwargs
            # raw is client-controlled and may be unhashable (a JSON list or object).
            key = (raw if isinstance(raw, str) else repr(raw), mapped)
            if key not in self.logged_effort_maps:
                self.logged_effort_maps.add(key)
                served = mapped if mapped is not None else "the template default"
                logger.info(
                    f"reasoning_effort {raw!r} is not supported by this checkpoint; using {served}"
                )
            if mapped is None:
                return without_effort
            else:
                return {**chat_template_kwargs, "reasoning_effort": mapped}

    def tokenize(self, msg: TokenizeMsg) -> UserMsg:
        if isinstance(msg.text, str):
            # Only a raw prompt's encoding adds special tokens: the template renders its own.
            input_ids = self.tokenizer.encode(msg.text, add_special_tokens=True).ids
            reuse_len = len(input_ids)
        else:
            # A next turn re-renders this conversation and goes on past it: what it shares
            # ends before the generation suffix.
            prompt_encoding, history_encoding = self.tokenizer.encode_batch(
                [self.render_prompt(msg), self.render_prompt(msg, add_generation_prompt=False)],
                add_special_tokens=False,
            )
            input_ids = prompt_encoding.ids
            history_ids = history_encoding.ids
            if input_ids[: len(history_ids)] == history_ids:
                reuse_len = len(history_ids)
            else:
                if not self.has_warned_unstable_template:
                    logger.warning(
                        "the chat template's generation suffix does not extend the "
                        "conversation's encoding: GDN snapshots track up to the prompt end"
                    )
                    self.has_warned_unstable_template = True
                reuse_len = len(input_ids)
        if not msg.images:
            return UserMsg(
                uid=msg.uid,
                input_ids=np.array(input_ids, dtype=np.int32),
                sampling_params=msg.sampling_params,
                reuse_len=reuse_len,
            )
        elif self.mm_processor is None:
            raise ValueError("image input is not supported for this model")
        else:
            processor = self.mm_processor
            mm = processor.apply(np.array(input_ids, dtype=np.int32), msg.images)
            # The reusable prefix holds the prompt's first images, whose placeholders expand
            # alike: it grows by their expansion.
            prefix_images = len(find_all(input_ids[:reuse_len], processor.placeholder))
            expansion = sum(
                len(processor.prompt_replacement(item).full) - len(processor.placeholder)
                for item in mm.mm_items[:prefix_images]
            )
            return UserMsg(
                uid=msg.uid,
                input_ids=mm.input_ids,
                sampling_params=msg.sampling_params,
                reuse_len=reuse_len + expansion,
                mm_items=mm.mm_items,
                mrope_positions=mm.mrope_positions,
                mrope_delta=mm.mrope_delta,
            )


@dataclass
class DecodeStatus:
    stop_strs: list[str]
    decoded_ids: list[int] = field(default_factory=list)
    # decoded_ids[:read_offset] are decoded; decoded_ids[surr_offset:read_offset] is the
    # context the next tokens are decoded against.
    read_offset: int = 0
    surr_offset: int = 0
    # Decoded text not sent yet: a suffix that may still grow into a stop string.
    unsent_str: str = ""
    # Scored tokens whose characters are not all sent yet. Their bytes are decoded as the
    # output is, so a token's span counts the same characters as the text, invalid UTF-8 (one
    # replacement character per broken sequence) included.
    unsent_tokens: list[ScoredToken] = field(default_factory=list)
    utf8: codecs.IncrementalDecoder = field(
        default_factory=lambda: codecs.getincrementaldecoder("utf-8")("replace")
    )
    decoded_chars: int = 0
    sent_chars: int = 0


def byte_level_alphabet() -> dict[str, int]:
    """A byte-level BPE vocabulary's characters -> the bytes they stand for (GPT-2's map)."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [byte for byte in range(256) if byte not in printable]
    alphabet = {chr(byte): byte for byte in printable}
    alphabet.update({chr(256 + index): byte for index, byte in enumerate(others)})
    return alphabet


def is_byte_level(tokenizer: Tokenizer) -> bool:
    """Whether a token's bytes can be read off the vocabulary, as logprobs need."""
    decoder = json.loads(tokenizer.to_str())["decoder"]
    return decoder is not None and decoder["type"] == "ByteLevel"


def stop_prefix_holdback(text: str, stop_strs: list[str]) -> int:
    """Length of the longest suffix of text that is a proper prefix of a stop string."""
    holdback = 0
    for stop in stop_strs:
        for length in range(min(len(stop) - 1, len(text)), holdback, -1):
            if text.endswith(stop[:length]):
                holdback = length
                break
    return holdback


class DetokenizeManager:
    def __init__(self, tokenizer: Tokenizer, eos_token_ids: set[int]) -> None:
        self.tokenizer = tokenizer
        self.eos_token_ids = eos_token_ids
        self.decode_map: dict[int, DecodeStatus] = {}
        self.alphabet = byte_level_alphabet()
        self.added_tokens = {
            token_id: token.content.encode()
            for token_id, token in tokenizer.get_added_tokens_decoder().items()
        }

    def token_bytes(self, token_id: int) -> bytes:
        added = self.added_tokens.get(token_id)
        if added is not None:
            return added
        piece = self.tokenizer.id_to_token(token_id)
        # A logit past the vocabulary stands for no bytes.
        return b"" if piece is None else bytes(self.alphabet[char] for char in piece)

    def scored_token(self, token_id: int, status: DecodeStatus, score: TokenScore) -> ScoredToken:
        token = self.token_bytes(token_id)
        start = status.decoded_chars
        was_pending = bool(status.utf8.getstate()[0])
        decoded = status.utf8.decode(token)
        status.decoded_chars += len(decoded)
        # A token that cannot continue an earlier one's partial character breaks it: the
        # replacement character is the earlier token's, not this one's.
        if was_pending and decoded.startswith(REPLACEMENT_CHARACTER) and token[0] & 0xC0 != 0x80:
            start += 1
        return ScoredToken(
            start=start,
            end=status.decoded_chars + bool(status.utf8.getstate()[0]),
            token=token,
            logprob=score.logprob,
            top=[(self.token_bytes(other), logprob) for other, logprob in score.top],
        )

    def add_request(self, uid: int, stop_strs: list[str]) -> None:
        self.decode_map[uid] = DecodeStatus(stop_strs=stop_strs)

    def discard(self, uid: int) -> None:
        self.decode_map.pop(uid, None)

    def detokenize(self, msg: DetokenizeMsg) -> UserReply | None:
        """The reply for one sampled token; None once the request stopped or was dropped."""
        status = self.decode_map.get(msg.uid)
        if status is None:
            return None
        if not (msg.finished and msg.next_token in self.eos_token_ids):
            status.decoded_ids.append(msg.next_token)
            if msg.score is not None:
                status.unsent_tokens.append(
                    self.scored_token(msg.next_token, status, msg.score)
                )
        surr_text = self.tokenizer.decode(
            status.decoded_ids[status.surr_offset : status.read_offset], skip_special_tokens=False
        )
        read_text = self.tokenizer.decode(
            status.decoded_ids[status.surr_offset :], skip_special_tokens=False
        )
        new_text = read_text[len(surr_text) :]
        if msg.finished or (new_text and not new_text.endswith(REPLACEMENT_CHARACTER)):
            status.unsent_str += new_text
            status.surr_offset = status.read_offset
            status.read_offset = len(status.decoded_ids)

        # Sent text held no stop string and no unsent prefix of one, so a match can only
        # start in the unsent text.
        text = status.unsent_str
        found = [(text.find(stop), stop) for stop in status.stop_strs]
        matches = [(position, stop) for position, stop in found if position >= 0]
        finished = msg.finished or bool(matches)
        if matches:
            emit_end, matched_stop = min(matches, key=lambda match: match[0])
            finish_reason = "stop"
        elif msg.finished:
            emit_end, matched_stop, finish_reason = len(text), None, msg.finish_reason
        else:
            emit_end = len(text) - stop_prefix_holdback(text, status.stop_strs)
            matched_stop, finish_reason = None, None
        status.unsent_str = text[emit_end:]
        # A token a stop string cuts is never completed, so it is never scored.
        status.sent_chars += emit_end
        sent = 0
        for scored in status.unsent_tokens:
            if scored.end > status.sent_chars:
                break
            sent += 1
        scored_tokens, status.unsent_tokens = (
            status.unsent_tokens[:sent],
            status.unsent_tokens[sent:],
        )
        if finished:
            self.decode_map.pop(msg.uid)
        return UserReply(
            uid=msg.uid,
            incremental_output=text[:emit_end],
            finished=finished,
            completion_tokens_delta=1,
            finish_reason=finish_reason,
            matched_stop=matched_stop,
            kv_used_pages=msg.kv_used_pages,
            kv_total_pages=msg.kv_total_pages,
            mamba_used_slots=msg.mamba_used_slots,
            mamba_total_slots=msg.mamba_total_slots,
            swa_used_tokens=msg.swa_used_tokens,
            swa_total_tokens=msg.swa_total_tokens,
            timings=msg.timings,
            tool_completed=msg.tool_completed,
            scored_tokens=scored_tokens,
        )


__all__ = [
    "EFFORT_PROBE_MESSAGES",
    "TEMPLATE_SPECIAL_TOKENS",
    "DecodeStatus",
    "DetokenizeManager",
    "TokenizeManager",
    "load_eos_token_ids",
    "load_sampling_defaults",
    "raise_exception",
    "read_json_object",
    "resolve_thinking_mode",
    "stop_prefix_holdback",
    "tojson",
]
