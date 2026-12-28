"""Sampler contract: greedy argmax, top-k / top-p masks, per-row temperatures, both paths."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from ftmetal.core import Batch, Req, SamplingParams
from ftmetal.engine.sample import RowScores, Sampler, apply_top_k, apply_top_p
from ftmetal.scheduler.prefill import ChunkedReq


def batch_of(params: list[SamplingParams]) -> Batch:
    reqs = [
        Req(np.array([1, 2, 3], dtype=np.int32), i, 0, p.max_tokens, i, p)
        for i, p in enumerate(params)
    ]
    return Batch(reqs=reqs, phase="decode")


def test_greedy_is_argmax() -> None:
    sampler = Sampler(vocab_size=8)
    logits = mx.random.normal((3, 8))
    args = sampler.prepare(batch_of([SamplingParams()] * 3))
    assert args.temperatures is None
    assert mx.array_equal(sampler.sample(logits, args), mx.argmax(logits, axis=-1))


def test_temperature_zero_is_greedy_whatever_top_p_and_top_k() -> None:
    params = [
        SamplingParams(temperature=0.0, top_k=20, top_p=0.95),
        SamplingParams(temperature=0.7, top_k=1, top_p=0.5),
    ]
    assert all(p.is_greedy for p in params)
    assert Sampler(vocab_size=8).prepare(batch_of(params)).temperatures is None


def test_top_k_keeps_exactly_k_candidates() -> None:
    logits = mx.array([[1.0, 5.0, 3.0, 4.0, 2.0], [0.0, 0.0, 9.0, 1.0, 2.0]])
    masked = apply_top_k(logits, mx.array([2, 1], dtype=mx.int32))
    kept = (masked > -mx.inf).tolist()
    assert kept == [[False, True, False, True, False], [False, False, True, False, False]]


def test_top_p_keeps_smallest_prefix_reaching_p() -> None:
    logits = mx.log(mx.array([[0.5, 0.3, 0.15, 0.05]]))
    masked = apply_top_p(logits, mx.array([0.6], dtype=mx.float32))
    assert (masked > -mx.inf).tolist() == [[True, True, False, False]]
    masked = apply_top_p(logits, mx.array([0.9], dtype=mx.float32))
    assert (masked > -mx.inf).tolist() == [[True, True, True, False]]


@pytest.mark.parametrize("use_kernel", [True, False])
def test_mixed_batch_samples_only_from_allowed_tokens(use_kernel: bool) -> None:
    sampler = Sampler(vocab_size=6, use_kernel=use_kernel)
    params = [
        SamplingParams(temperature=1.0, top_k=1),
        SamplingParams(temperature=0.7, top_p=0.5),
        SamplingParams(),
    ]
    args = sampler.prepare(batch_of(params))
    logits = mx.array([[0.0, 8.0, 0.0, 0.0, 0.0, 0.0]] * 3)
    for _ in range(5):
        assert sampler.sample(logits, args).tolist() == [1, 1, 1]


@pytest.mark.parametrize("use_kernel", [True, False])
def test_top_k_past_the_vocabulary_keeps_every_token(use_kernel: bool) -> None:
    mx.random.seed(0)
    sampler = Sampler(vocab_size=4, use_kernel=use_kernel)
    args = sampler.prepare(batch_of([SamplingParams(temperature=1.0, top_k=2**40)] * 64))
    tokens = sampler.sample(mx.zeros((64, 4)), args).tolist()
    assert isinstance(tokens, list) and set(tokens) == {0, 1, 2, 3}


def test_env_selects_the_mlx_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FTMETAL_SAMPLE_KERNEL", raising=False)
    assert Sampler(vocab_size=6).use_kernel
    monkeypatch.setenv("FTMETAL_SAMPLE_KERNEL", "0")
    assert not Sampler(vocab_size=6).use_kernel


# (presence and frequency penalties, greedy or nucleus, tokens over four steps of the same
# logits [4, 3, 0, 0, 0, 0])
PENALTY_CASES: list[tuple[float, float, bool, list[int]]] = [
    (0.0, 0.0, True, [0, 0, 0, 0]),
    # Every repeat costs 1.5 more, so the two leaders alternate.
    (0.0, 1.5, True, [0, 1, 0, 1]),
    # One flat cost per token seen: once both leaders paid it, the first leads again.
    (3.0, 0.0, True, [0, 1, 0, 0]),
    # A negative penalty rewards repeats.
    (0.0, -2.0, True, [0, 0, 0, 0]),
    (0.0, 1.5, False, [0, 1, 0, 1]),
]


@pytest.mark.parametrize("use_kernel", [True, False])
@pytest.mark.parametrize(("presence", "frequency", "greedy", "expected"), PENALTY_CASES)
def test_penalties_count_the_tokens_sampled_so_far(
    use_kernel: bool, presence: float, frequency: float, greedy: bool, expected: list[int]
) -> None:
    params = SamplingParams(
        temperature=0.0 if greedy else 1.0,
        top_p=1.0 if greedy else 0.01,
        presence_penalty=presence,
        frequency_penalty=frequency,
    )
    batch = batch_of([params])
    sampler = Sampler(vocab_size=6, use_kernel=use_kernel)
    logits = mx.array([[4.0, 3.0, 0.0, 0.0, 0.0, 0.0]])
    tokens = [sampler.sample(logits, sampler.prepare(batch)).item() for _ in expected]
    assert tokens == expected
    counts = batch.reqs[0].output_token_counts
    assert (counts is None) == (presence == frequency == 0.0)
    if counts is not None:
        assert counts.tolist() == np.bincount(expected, minlength=6).tolist()


def seeded_draws(params: list[SamplingParams], use_kernel: bool, steps: int) -> list[list[int]]:
    """Each row's tokens over the steps of one batch whose logits are flat over 16 tokens."""
    sampler = Sampler(vocab_size=16, use_kernel=use_kernel)
    batch = batch_of(params)
    logits = mx.zeros((len(params), 16))
    columns = [sampler.sample(logits, sampler.prepare(batch)).tolist() for _ in range(steps)]
    return [list(row) for row in zip(*columns, strict=True)]


@pytest.mark.parametrize("use_kernel", [True, False])
def test_a_seed_repeats_its_draws_in_any_batch(use_kernel: bool) -> None:
    seeded = SamplingParams(temperature=1.0, seed=7)
    [alone] = seeded_draws([seeded], use_kernel, 12)
    mx.random.uniform(shape=(64,))
    mixed = seeded_draws(
        [
            SamplingParams(temperature=1.0),
            SamplingParams(),
            seeded,
            SamplingParams(temperature=0.9, seed=9),
        ],
        use_kernel,
        12,
    )
    assert mixed[2] == alone
    assert mixed[1] == [0] * 12
    assert mixed[3] != alone and len(set(alone)) > 1


@pytest.mark.parametrize("use_kernel", [True, False])
@pytest.mark.parametrize(
    ("first", "second"),
    [(0, 1), (-(2**63), 2**63 - 1), (1, 1 + 2**32), (-1, 2**32 - 1)],
)
def test_different_seeds_draw_differently(use_kernel: bool, first: int, second: int) -> None:
    draws = [
        seeded_draws([SamplingParams(temperature=1.0, seed=seed)], use_kernel, 16)
        for seed in (first, second, first)
    ]
    assert draws[0] != draws[1]
    assert draws[0] == draws[2]


@pytest.mark.parametrize("use_kernel", [True, False])
def test_seeded_rows_leave_the_global_sequence_alone(use_kernel: bool) -> None:
    mx.random.seed(3)
    expected = mx.random.uniform(shape=(4,)).tolist()
    mx.random.seed(3)
    seeded_draws([SamplingParams(temperature=1.0, seed=1)], use_kernel, 4)
    assert mx.random.uniform(shape=(4,)).tolist() == expected


def test_only_sampled_temperature_rows_advance_their_key() -> None:
    params = SamplingParams(temperature=1.0, seed=4)
    greedy = Req(np.array([1, 2, 3], dtype=np.int32), 0, 0, 8, 0, SamplingParams(seed=4))
    chunk = ChunkedReq(np.array([1, 2, 3], dtype=np.int32), 1, 0, 8, 1, params)
    sampled = Req(np.array([1, 2, 3], dtype=np.int32), 2, 0, 8, 2, params)
    args = Sampler(vocab_size=8).prepare(Batch(reqs=[greedy, chunk, sampled], phase="prefill"))
    assert [row for row, _ in args.seeded_rows] == [2]
    assert greedy.sampling_key is None and chunk.sampling_key is None
    assert sampled.sampling_key is not None


@pytest.mark.parametrize("top_n", [0, 5])
def test_scores_are_the_models_log_softmax_of_the_opted_in_rows(top_n: int) -> None:
    sampler = Sampler(vocab_size=8)
    scored = SamplingParams(logprob_top_n=top_n, presence_penalty=2.0)
    batch = batch_of([SamplingParams(), scored])
    logits = mx.random.normal((2, 8), key=mx.random.key(1)).astype(mx.float16)
    expected = logits[1].astype(mx.float32)
    expected = expected - mx.logsumexp(expected)
    args = sampler.prepare(batch)
    logprobs = sampler.log_distribution(logits, args)
    assert logprobs is not None
    tokens = sampler.sample(logits, args)
    [(row, score)] = sampler.row_scores(logprobs, args, tokens).by_row().items()
    assert row == 1
    assert score.logprob == pytest.approx(expected[tokens[1]].item())
    ranked = mx.argsort(-expected).tolist()[:top_n]
    assert [token for token, _ in score.top] == ranked
    assert [value for _, value in score.top] == pytest.approx(
        [expected[token].item() for token in ranked]
    )
    assert sampler.log_distribution(logits, sampler.prepare(batch_of([SamplingParams()]))) is None


class EvaluatedOnly:
    """An array the host may only read whole: slicing it would queue behind the next step."""

    def __init__(self, array: mx.array) -> None:
        self.array = array

    def tolist(self) -> object:
        return self.array.tolist()


def test_reading_scores_builds_no_new_array_ops() -> None:
    scores = RowScores(
        rows=[(0, 2)],
        chosen=mx.array([-0.5]),
        top_ids=EvaluatedOnly(mx.array([[3, 1, 2]], dtype=mx.uint32)),
        top_values=EvaluatedOnly(mx.array([[-0.5, -1.0, -2.0]])),
    )
    assert scores.by_row()[0].top == [(3, -0.5), (1, -1.0)]
