"""Token sampling on device: greedy, or temperature with top-k / top-p.

Port of FreeToken engine/sample.py. Divergences: sampling runs on the Metal kernels of
kernel/sample/sample_tokens.py (FreeToken's semantics, boundary ties kept) with the draw's uniform
from MLX's key sequence instead of flashinfer. FTMETAL_SAMPLE_KERNEL=0, or a device without Metal,
selects the MLX-op composition (sorted-probability masks and mx.random.categorical), which
differs from FreeToken only at boundary ties: its top-k keeps exactly k tokens by rank and
its top-p stops at the first sorted token that crosses p. Presence and frequency penalties
subtract from the logits of a row whose request has one, by the request's counts of its
sampled tokens (an int32 [vocab] mx.array on the Req, updated after every draw).

A request with a seed draws from its own key sequence on its Req, split once per step
dispatched, so its draws do not depend on the other rows of its batches. The kernels take the
first word of the step's key as the row's random bits; the MLX-op path passes the key to
mx.random.categorical.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

from ftmetal.core import Batch, Req, TokenScore, ToolRow, host_floats
from ftmetal.env import read_env
from ftmetal.kernel.sample.sample_tokens import sample_tokens

MIN_TEMPERATURE = 1e-6
MIN_TOP_P = 1e-6
# mx.random.key takes an unsigned 64-bit value; a signed seed keeps its two's-complement bits.
SEED_MASK = (1 << 64) - 1


@dataclass
class BatchSamplingArgs:
    temperatures: mx.array | None
    top_k: mx.array | None = None
    top_p: mx.array | None = None
    # (row, request) of every sampled row whose request has a presence or frequency penalty.
    penalized_rows: list[tuple[int, Req]] = field(default_factory=list)
    # (row, step key) of every sampled row whose request has a seed and temperature sampling.
    seeded_rows: list[tuple[int, mx.array]] = field(default_factory=list)
    # Set only beside seeded_rows: the int32 rows that keep drawing from MLX's global sequence,
    # and the greedy rows, which take the exact argmax.
    global_rows: mx.array | None = None
    greedy_rows: mx.array | None = None
    # (row, matcher) of every sampled row whose request forces a tool call.
    constrained_rows: list[tuple[int, ToolRow]] = field(default_factory=list)
    # (row, alternatives) of every sampled row whose request asks for log probabilities.
    scored_rows: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class RowScores:
    """The scores of a step's scored rows, on the device: [k] chosen log probabilities and
    [k, width] most likely ids and log probabilities."""

    rows: list[tuple[int, int]]
    chosen: mx.array
    top_ids: mx.array | None = None
    top_values: mx.array | None = None

    def arrays(self) -> list[mx.array]:
        if self.top_ids is None or self.top_values is None:
            return [self.chosen]
        return [self.chosen, self.top_ids, self.top_values]

    def by_row(self) -> dict[int, TokenScore]:
        """Batch row -> its score, on the host."""
        chosen = host_floats(self.chosen)
        # Read whole: a slice would be a new op, queued behind the step already dispatched.
        ids = [] if self.top_ids is None else self.top_ids.tolist()
        values = [] if self.top_values is None else self.top_values.tolist()
        scores: dict[int, TokenScore] = {}
        for index, (row, top_n) in enumerate(self.rows):
            top: list[tuple[int, float]] = []
            if top_n:
                top = list(zip(ids[index][:top_n], values[index][:top_n], strict=True))
            scores[row] = TokenScore(logprob=chosen[index], top=top)
        return scores


def apply_top_k(logits: mx.array, top_k: mx.array) -> mx.array:
    """Mask every logit below the row's top_k-th largest; top_k is int32 [rows]."""
    ranks = mx.argsort(mx.argsort(-logits, axis=-1), axis=-1)
    return mx.where(ranks < top_k[:, None], logits, -mx.inf)


def apply_top_p(logits: mx.array, top_p: mx.array) -> mx.array:
    """Keep the smallest prefix of descending probabilities whose mass reaches top_p."""
    order = mx.argsort(-logits, axis=-1)
    sorted_probs = mx.softmax(mx.take_along_axis(logits, order, axis=-1), axis=-1)
    cumulative = mx.cumsum(sorted_probs, axis=-1)
    keep_sorted = (cumulative - sorted_probs) < top_p[:, None]
    keep = mx.put_along_axis(mx.zeros_like(keep_sorted), order, keep_sorted, axis=-1)
    return mx.where(keep, logits, -mx.inf)


def filtered_logits(logits: mx.array, args: BatchSamplingArgs) -> mx.array:
    """The MLX-op path's categorical logits: tempered, then top-k and top-p masked."""
    assert args.temperatures is not None
    scaled = logits.astype(mx.float32) / args.temperatures[:, None]
    if args.top_k is not None:
        scaled = apply_top_k(scaled, args.top_k)
    if args.top_p is not None:
        scaled = apply_top_p(scaled, args.top_p)
    return scaled


def sample_kernel_enabled() -> bool:
    """The Metal kernels sample unless the device has no Metal or FTMETAL_SAMPLE_KERNEL=0."""
    on_gpu = mx.default_device() == mx.gpu and mx.metal.is_available()
    return on_gpu and read_env("SAMPLE_KERNEL") != "0"


@dataclass
class Sampler:
    vocab_size: int
    use_kernel: bool = field(default_factory=sample_kernel_enabled)

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        args = self.sampling_args(batch)
        args.scored_rows = [
            (row, min(req.sampling_params.logprob_top_n, self.vocab_size))
            for row, req in enumerate(batch.reqs)
            if req.sampling_params.logprob_top_n is not None and req.can_decode
        ]
        return args

    def log_distribution(self, logits: mx.array, args: BatchSamplingArgs) -> mx.array | None:
        """FP32 log-softmax of the scored rows' logits; taken before sample, which edits them."""
        if not args.scored_rows:
            return None
        rows = logits[mx.array([row for row, _ in args.scored_rows])].astype(mx.float32)
        return rows - mx.logsumexp(rows, axis=-1, keepdims=True)

    def row_scores(
        self, logprobs: mx.array, args: BatchSamplingArgs, tokens: mx.array
    ) -> RowScores:
        sampled = tokens[mx.array([row for row, _ in args.scored_rows])]
        chosen = mx.take_along_axis(logprobs, sampled[:, None], axis=-1)[:, 0]
        scores = RowScores(args.scored_rows, chosen)
        width = max(top_n for _, top_n in args.scored_rows)
        if width:
            ids = mx.argpartition(-logprobs, kth=width - 1, axis=-1)[:, :width]
            values = mx.take_along_axis(logprobs, ids, axis=-1)
            order = mx.argsort(-values, axis=-1)
            scores.top_ids = mx.take_along_axis(ids, order, axis=-1)
            scores.top_values = mx.take_along_axis(values, order, axis=-1)
        return scores

    def sampling_args(self, batch: Batch) -> BatchSamplingArgs:
        params = [req.sampling_params for req in batch.reqs]
        penalized_rows: list[tuple[int, Req]] = []
        for row, req in enumerate(batch.reqs):
            penalty = req.sampling_params
            if (penalty.presence_penalty or penalty.frequency_penalty) and req.can_decode:
                if req.output_token_counts is None:
                    req.output_token_counts = mx.zeros(self.vocab_size, dtype=mx.int32)
                penalized_rows.append((row, req))
        constrained_rows = self.matcher_rows(batch)
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(
                temperatures=None,
                penalized_rows=penalized_rows,
                constrained_rows=constrained_rows,
            )
        temperatures = [max(0.0 if p.is_greedy else p.temperature, MIN_TEMPERATURE) for p in params]
        top_ks = [
            min(p.top_k, self.vocab_size) if p.top_k >= 1 else self.vocab_size for p in params
        ]
        top_ps = [min(max(p.top_p, MIN_TOP_P), 1.0) for p in params]
        args = BatchSamplingArgs(
            temperatures=mx.array(temperatures, dtype=mx.float32),
            penalized_rows=penalized_rows,
            constrained_rows=constrained_rows,
        )
        if any(k != self.vocab_size for k in top_ks):
            args.top_k = mx.array(top_ks, dtype=mx.int32)
        if any(p < 1.0 for p in top_ps):
            args.top_p = mx.array(top_ps, dtype=mx.float32)
        args.seeded_rows = self.split_step_keys(batch)
        if args.seeded_rows:
            global_rows = [
                row for row, p in enumerate(params) if p.seed is None and not p.is_greedy
            ]
            if global_rows:
                args.global_rows = mx.array(global_rows, dtype=mx.int32)
            greedy_rows = [row for row, p in enumerate(params) if p.is_greedy]
            if greedy_rows:
                args.greedy_rows = mx.array(greedy_rows, dtype=mx.int32)
        return args

    def matcher_rows(self, batch: Batch) -> list[tuple[int, ToolRow]]:
        """The matcher of every constrained row this step samples, made at its first one. The
        scheduler has accepted the request's earlier tokens: it never overlaps these rows."""
        rows: list[tuple[int, ToolRow]] = []
        for row, req in enumerate(batch.reqs):
            grammar = req.sampling_params.tool_grammar
            if grammar is None or not req.can_decode:
                continue
            if req.tool_row is None:
                req.tool_row = grammar.new_row()
            rows.append((row, req.tool_row))
        return rows

    def split_step_keys(self, batch: Batch) -> list[tuple[int, mx.array]]:
        """Advance the key of every seeded row this step samples, in dispatch order; a chunk
        row that yields no token and a greedy row keep theirs."""
        seeded_rows: list[tuple[int, mx.array]] = []
        for row, req in enumerate(batch.reqs):
            params = req.sampling_params
            if params.seed is None or params.is_greedy or not req.can_decode:
                continue
            if req.sampling_key is None:
                req.sampling_key = mx.random.key(params.seed & SEED_MASK)
            keys = mx.random.split(req.sampling_key)
            req.sampling_key = keys[0]
            seeded_rows.append((row, keys[1]))
        return seeded_rows

    def sample(self, logits: mx.array, args: BatchSamplingArgs) -> mx.array:
        """logits [rows, vocab] -> int32 [rows]."""
        if args.penalized_rows or args.constrained_rows:
            logits = logits.astype(mx.float32)
            for row, tool_row in args.constrained_rows:
                logits[row] = tool_row.mask(logits[row])
            for row, req in args.penalized_rows:
                counts = req.output_token_counts
                assert counts is not None
                penalty = req.sampling_params
                logits[row] = logits[row] - (
                    penalty.frequency_penalty * counts + penalty.presence_penalty * (counts > 0)
                )
        if args.temperatures is None:
            tokens = mx.argmax(logits, axis=-1).astype(mx.int32)
        elif args.seeded_rows:
            tokens = self.sample_seeded(logits, args)
        elif self.use_kernel:
            tokens = sample_tokens(logits, args.temperatures, args.top_k, args.top_p)
        else:
            scaled = filtered_logits(logits, args)
            tokens = mx.random.categorical(scaled, axis=-1).astype(mx.int32)
        # Counted on the device: the next step is prepared before this token reaches the host.
        for row, req in args.penalized_rows:
            assert req.output_token_counts is not None
            req.output_token_counts = req.output_token_counts.at[tokens[row]].add(1)
        return tokens

    def sample_seeded(self, logits: mx.array, args: BatchSamplingArgs) -> mx.array:
        """The draws of a step with seeded rows: each from its request's key, unseeded rows
        from MLX's global sequence, greedy rows the argmax. A seeded chunk row has no key this
        step, and its token is discarded."""
        assert args.temperatures is not None
        rows = logits.shape[0]
        if self.use_kernel:
            bits = mx.zeros(rows, dtype=mx.uint32)
            if args.global_rows is not None:
                uniform = mx.random.uniform(shape=(args.global_rows.size,))
                # The kernels read a row's uniform as (bits >> 8) / 2**24.
                bits[args.global_rows] = mx.floor(uniform * 2**24).astype(mx.uint32) << 8
            for row, key in args.seeded_rows:
                bits[row] = key[0]
            tokens = sample_tokens(logits, args.temperatures, args.top_k, args.top_p, bits)
        else:
            scaled = filtered_logits(logits, args)
            tokens = mx.zeros(rows, dtype=mx.int32)
            if args.global_rows is not None:
                drawn = mx.random.categorical(scaled[args.global_rows], axis=-1)
                tokens[args.global_rows] = drawn.astype(mx.int32)
            for row, key in args.seeded_rows:
                tokens[row] = mx.random.categorical(scaled[row], key=key).astype(mx.int32)
        if args.greedy_rows is not None:
            greedy = mx.argmax(logits[args.greedy_rows], axis=-1)
            tokens[args.greedy_rows] = greedy.astype(mx.int32)
        return tokens


__all__ = [
    "BatchSamplingArgs",
    "RowScores",
    "Sampler",
    "apply_top_k",
    "apply_top_p",
    "filtered_logits",
    "sample_kernel_enabled",
]
