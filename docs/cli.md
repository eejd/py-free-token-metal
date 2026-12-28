# CLI reference

| Command | |
|---|---|
| `ftm serve --model DIR` | Serve a model |
| `ftm shell` | Chat with a running server |
| `ftm launch <agent>` | Start a coding agent against a running server |
| `ftm pack --model DIR` | Pack a MoE checkpoint's experts for offload |

Every command takes `--help` for its full options.

## ftm serve

| Flag | Default | |
|---|---|---|
| `--model` | required | Checkpoint directory |
| `--host`, `--port` | 127.0.0.1, 1919 | Bind address |
| `--served-model-name` | directory name | Model id in the API |
| `--api-key` | off | Require this key on every request |
| `--max-running-requests` | 1 | Requests served at once |
| `--num-token` | what memory holds | KV cache capacity in tokens |
| `--memory-ratio` | automatic | Fraction of GPU memory to use |
| `--moe-strategy` | auto | `fused` keeps experts in memory, `offload` reads them from the SSD |

### API

- OpenAI: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`
- Anthropic: `/v1/messages`, `/v1/messages/count_tokens`
- Status: `/health`, `/v1/stats`

Turn a model's thinking off with `reasoning_effort: "none"` or
`chat_template_kwargs: {"enable_thinking": false}`.

Chat completions take a signed 64-bit `seed`: the same seed and request repeat the sampled
draws, on the same build and hardware.

#### Token log probabilities

`logprobs: true` on `/v1/chat/completions` scores each token of `content`, with up to
`top_logprobs` (0 to 20) alternatives. Values come from the model's distribution before
penalties, grammar and sampling filters. Reasoning, end-of-turn tokens and a token a stop string
cuts are not scored. With tools, a reasoning parser other than `qwen3` or `glm`, or a tokenizer
without byte-level decoding, the request is HTTP 400 `unsupported_logprobs`.
`/v1/completions` does not serve logprobs.

#### Forced tool choice

`tool_choice: "required"` or a named function on `/v1/chat/completions` needs the
`qwen3_coder` tool parser. With the `grammar` extra (`pip install 'ftmetal[grammar]'`) a
grammar constrains the call, thinking on or off, and `parallel_tool_calls` is honored.
Without it only a single tool can be forced, with thinking disabled. Anything else is HTTP 400
with `code` `unsupported_tool_choice` or `invalid_tool_choice`. A forced reply is sent once the
call is whole: a stop string before that is `incomplete_tool_choice` (400), a reply without the
call is `tool_choice_generation_error` (500), and a reply `max_tokens` cuts before the call is
complete finishes with `length` and no tool call. With the grammar, tool schemas over 64 KiB or
512 properties are refused; property names holding `<`, `>` or a newline always are. On a stream
these arrive as an error chunk. `/v1/responses` and `/v1/messages` do not force calls.

A forced call whose value the call format cannot carry, such as one quoting `</parameter>`, is
`tool_choice_generation_error`. One case is not detected: a string with `minLength`, `maxLength`
or `pattern` whose value quotes `</parameter>` followed by a `<parameter=name>` opener is read as
ending there, with the rest as the parameter `name`.

## ftm shell

`ftm shell [--server URL]` chats with a running server. `/think` toggles thinking, `/reset`
clears the conversation, `/exit` quits.

## ftm launch

`ftm launch <agent>` with `claude`, `codex`, `opencode`, `openclaw`, `hermes`, `pi` or `dsh`
configures the agent for the running server, offers to install it if missing, and starts it. Changed
files are backed up. `--dry-run` shows what it would do; arguments after `--` go to the agent.

## Environment

| Variable | |
|---|---|
| `FTMETAL_HOST` | Server URL for `ftm shell` and `ftm launch` |
| `FTMETAL_API_KEY` | Default of `--api-key` |
