# Upstream tracking

Primary upstream: https://github.com/FlashML-org/FreeToken-metal (`main` mirrors it).
`local` = release v0.0.2 plus the branches below, each cut from that tag. Upstream releases
are merged in (`git merge --no-ff <tag>`); `local` is never rebased. Tags: `v<base>-local<NN>`.

**Ahead of a release:** since 2026-12-26 `local` also contains upstream `main` up to `b7769b7`, three commits after
v0.0.2, for Inkling 2 Mini (#12). The owner approved this as an exception to "releases only"; the next upstream release
merges normally.

| Branch | What | Source | Upstream status |
|---|---|---|---|
| `topic/simdgroup-flash-prefill` | default flash prefill to simdgroup GEMMs (mpp gives wrong attention on M5 Pro, M6) | FlashML-org/FreeToken-metal@905f4a6a385153ec75a807e88e2be5562583e1a7 (RaunakGengiti2725, PR #38) | open: #38, issue #30; #37 is an alternative fix |
| `topic/mlx-headers-fallback` | find MLX headers of a system MLX | ours | not submitted |
| `topic/macports-system-deps` | MLX 0.32.5, Python 3.14, relaxed pins | ours | packaging only, not for upstream |
| `topic/llama-3.2-reference` | serve `LlamaForCausalLM` (llama3 rope); read a `tokenizer_config.json` chat template | ours | not submitted |
| `topic/qwen3.5-dense-reference` | serve dense Qwen3.5 as text; `SharedExpert` is `layers/gated_mlp.py:GatedMLP` | ours | not submitted |
| `topic/forced-tool-choice` | force a `qwen3_coder` tool call via `tool_choice` (grammar extra: `required` or named, thinking on or off; without it an opener for one tool, thinking off); non-stream `</function>` inside a parameter value | ours | not submitted |
| `topic/chat-logprobs` | chat `logprobs`/`top_logprobs` for the answer's tokens; HTTP 400 where a token cannot be attributed (tools, some reasoning parsers) | ours | not submitted |

## MLX 0.32.5 (upstream pins 0.32.3)

Verified on an M5 Pro, macOS 27.3: build, command_graph tests and a Gemma 4 26B-A4B smoke run.
The full test suite has about 200 failures there with upstream's own pins too: run it with
`MLX_ENABLE_TF32=0` on M5 GPUs (upstream PR #40). That leaves mainly the `-mpp` flash prefill
cases, plus three `qwen3_5_vl` cases and intermittent `export_serves_in_bf16` cases.
Not done from `docs/dev/mlx-internals.md`: the kernels adapted from MLX 0.32.3 (notably
`affine_slot_qmv.h`, and `fp_gather_qmm_sorted.metal`, which Inkling uses under MoE offload) were not
re-diffed against 0.32.5, and their comments still name 0.32.3.

Runtime needs `tokenizers` 0.23.x; the 1.0 API is not supported.
