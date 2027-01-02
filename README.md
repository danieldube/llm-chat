# llm-chat

A Python CLI for local roleplay chat sessions powered by `llama.cpp` and OpenAI-compatible chat completions.

See the [domain language glossary](docs/domain-language.md) for the terms used
in interactive chat and token budgeting.

## Features

- Structured roleplay prompt and character profile loading
- Automatic `llama-server` startup and readiness checks
- Console chat loop with reset and quit commands
- Clear error messages with actionable hints
- On-demand recall within the active saved chat
- Verbose debug mode for troubleshooting
- Project configured with modern `src/` layout and quality tooling defaults

## Requirements

- Python `3.12` through `3.14`
- A local `llama.cpp` checkout with `llama-server` built at:
  - `build/bin/llama-server`

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
llm-chat --help
```

## Usage

```bash
llm-chat \
  --llama-cpp-path ~/projects/llama.cpp \
  --model bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:Q4_K_M
```

Assets are loaded from the `roleplay/` directory by default.
See [Writing roleplay prompts](docs/writing-roleplay-prompts.md) for a step-by-step guide.

If you are upgrading, change `llm-chat chat <options>` to `llm-chat <options>`.
The legacy `chat_cli.py` wrapper also takes options directly. This release removes
the `chat` prefix, the `story` command, and all story-only options.
Use `llm-chat --help` to see the current options. The old `chat --help` and
`story --help` invocations still exit successfully and show the same top-level help.
See [ADR 0019](docs/adrs/0019-retire-story-mode.md) for the retirement decision.

### Verbose Mode

Enable startup progress logging to debug initialization issues:

```bash
llm-chat --verbose --llama-cpp-path ~/llama.cpp --model my-model
```

Shows:
- `[*] Loading system prompt from ...`
- `[*] Loading generation settings from ...`
- `[*] Configuring server: host:port with model`
- `[*] Starting llama-server (logging to ...)`

## Conversation recall

Interactive chat can search older turns in the active saved chat. The standard
installation includes recall dependencies. During startup, before the first
`You>` prompt, FastEmbed loads the English BGE model from its cache or downloads
the model files. Embedding inference runs locally on CPU.

For offline use, pre-cache the model and keep the same cache directory when
launching chat.

```bash
export FASTEMBED_CACHE_PATH="$PWD/generated/embedding-models"
.venv/bin/python -c 'from fastembed import TextEmbedding; TextEmbedding(model_name="BAAI/bge-small-en-v1.5")'
HF_HUB_OFFLINE=1 .venv/bin/llm-chat --llama-cpp-path ~/projects/llama.cpp --model <hf-model-ref>
```

If model setup fails, chat starts with recall unavailable for that session.
Turns stay queued for indexing on the next launch. Indexing failures also
leave turns queued for retry.
With `--verbose`, each turn writes a Markdown summary in the main generated
directory, for example `generated/recall-2.md`. The report shows whether the recall
instruction was sent, the model's commands, the retrieved excerpts, and the
recall included in each answer prompt. Reusing a turn number, including when
regenerating a reply or changing chats, replaces that numbered report. A
custom `--chat-debug-log-file` places the reports beside that log. The startup
banner prints their directory.
The `context-window-*.md` files show the messages actually sent for each reply
completion, including recall instructions, selection requests, and kept
excerpts.
When indexed earlier turns are available, chat offers recall in the first
private strategy request. With private thinking disabled, it offers recall in
the initial visible reply request. The final answer uses the ordinary reply
system message and a single block of kept excerpts. The model and template
need to follow the leading recall command and support mid-conversation system
messages.

Recall combines semantic similarity with exact-word matches. The model can
request up to three searches per reply and selects which excerpts to keep in
the current prompt. Searches exclude complete turns already in that prompt.
During follow-up selection, the model can withdraw a previously kept turn
using the `drop` list. The archive backfills complete turns still present in
saved chats. `/` updates the latest archived reply. `/reset` immediately scopes
future searches to a new archive generation. LanceDB versions may still retain
older data on disk.

To evaluate recall, compare the same saved-chat prompts under summary-only
replies, automatic inclusion of search results, and model-selected recall.
Include paraphrases, exact names, later corrections, and turns that need no
search. Record accuracy, search frequency, time to first visible text, and
prompt tokens reprocessed.

```mermaid
flowchart TD
    A["User message"] --> B["First strategy or reply request"]
    B -->|Recall command| C["Search the saved chat's turn archive"]
    C --> D["Select which excerpts to keep"]
    D -->|Another query| C
    D -->|Evidence ready| E["Finish planning if enabled, then answer"]
    B -->|No recall needed| E
    E --> F["Archive the completed turn"]
```

## Troubleshooting

Error messages include suggestions and log file locations. Common issues:

### Completion stream ended before completion

If a completion stream ends before the server signals completion, the CLI
reports an error and exits if it cannot produce a complete reply. Any partial
text already displayed is left out of the saved chat. Check the server logs,
then reopen the chat and resend your message.

### Context Reduction And Summaries

The [token budgeting state diagrams](docs/token-budgeting.md) show how chat
checks context, summarizes older messages, and sizes each reply.

- The required conversation context includes the system prompt, character profile, rolling summary, and configured recent messages. At startup it must leave at least one token of output room.
- Context reduction uses the prior rolling summary and every message outside the configured recent messages. Chat only applies the reduction once the proposed context leaves output room.
- After you submit a user message, chat measures the rendered base prompt and checks whether context reduction is due. The `/summarize` command requests reduction independently of the threshold.
- After a length cutoff, if the continuation cannot fit, chat tries to summarize eligible older messages and continue the same reply. If it still cannot fit, chat can save an already displayed partial reply.
- If the eighth continuation returns text and hits the output token limit, chat warns, saves the displayed partial reply, and returns to input.
- Admission uses the rendered prompt token count directly. Cached recent-message selection runs only for diagnostics.
- If the rolling summary request cannot fit, the server reports a length cutoff, or the proposed conversation context leaves no output room, chat rejects the reduction and keeps the previous rolling summary and retained messages. This also applies to `/summarize` and reply regeneration (`/`).
- If the request fails or the response is empty or malformed without a length cutoff, chat builds a local summary. It can shorten individual messages. If the resulting context fits, this summary replaces the older verbatim messages.
- With `--verbose`, inspect `generated/context-reduction-*.md`, `generated/context-window-*.md`, and `generated/count-tokens-*.md`.

Context reduction controls:

```bash
llm-chat --context-max-tokens 3000                # Configured chat context limit
llm-chat --context-keep-recent-messages 8         # Recent messages to preserve
llm-chat --context-reduction-threshold-ratio 0.85 # Check for reduction before the context limit
```

- If `--ctx-size` is omitted, `llm-chat` discovers the live server per-slot context window (`n_ctx` from `/props`) for both local and remote endpoints. The discovered value also configures private-thinking requests when a compatible server is reused.
- Local mode still starts `llama-server` when needed; after readiness checks, context-window discovery follows the same path as remote mode.
- If `--context-max-tokens` is omitted, it is derived from `--ctx-size` when supplied or the detected context window otherwise.
- The chat context limit is the lower of `--context-max-tokens` and the server's per-slot context window. The rendered prompt and generated output share that limit, so the output grant is capped by output room.
- Use `--ctx-size` to set the context window for a local server launch or the basis for the default chat context limit. On a reused server, the reported per-slot window caps chat in both modes and sets the private thinking window. With `--ctx-size` set, the discovery timeout is capped at five seconds. If discovery fails, the explicit `--ctx-size` supplies the per-slot window.
- If the server does not expose usable `/props` context metadata and `--ctx-size` is omitted, startup fails with an actionable configuration error.
- `--context-reduction-threshold-ratio` is applied to the effective context limit after applying the per-slot context window. Chat compares the threshold with the exact prompt count from the server's active chat template.
- Example: `3000 * 0.85 = 2550`; reduction starts once prompt context exceeds 2550 tokens.
- With a ratio of `1.0`, chat triggers reduction during turn preparation only when the base prompt reaches the context limit.

### "Required file not found"
Create the file or use custom paths:
```bash
llm-chat \
  --system-prompt /path/to/system.txt \
  --character-profile /path/to/character.txt
```

### "Invalid JSON in generation_params.json"
Validate your JSON:
```bash
python3 -m json.tool roleplay/generation_params.json
```

### "llama-server executable not found"
Build llama.cpp:
```bash
git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp
cd ~/llama.cpp && make
```

### "Timed out waiting for llama-server"
Model may still be downloading (first run). Either:
- Wait longer: `llm-chat --startup-timeout 300 --model ...`
- Check logs: `tail -f generated/llama-server.log`
- Verify resources: `free -h` (RAM), `nvidia-smi` (VRAM)

### "Cannot reach llama-server"
Check if server is running:
```bash
lsof -i :8080              # Check port
cat generated/llama-server.log | tail -30  # View errors
```

## Development

## Private thinking

Chat mode reviews two private strategies after each user message. The long-term
strategy is an objective the character chooses from its motives and the established
conversation. The short-term strategy is a next step that serves that objective.
The planner can keep, change, or clear either strategy and uses both to guide the
reply when relevant. An unrelated turn can leave the long-term objective in place.

An accepted guided reply saves the strategy pair with the chat. Older saves start
with an empty pair. Reopening or switching restores the pair, `/reset` clears it,
and reply regeneration starts with the pair from before the original reply. A
failed review or guided reply falls back to a direct reply.

Private thinking is on by default and requires two available llama.cpp slots.
Use `--legacy-thinking` to select the previous candidate/comparison/condensation
planner or `--disable-thinking` for direct replies. The planner uses the server's
per-slot context window. Configure its shared instructions with `--thinking-prompt`
and its attempt cap with `--thinking-max-tokens`.
When `--verbose` is enabled, rejected guided replies and repairs are recorded in
`generated/guided-reply-*.md`; private planner artifacts use `generated/thinking-*.md`.
In legacy mode, strategy-memory reduction can run while input remains editable.
Chat prepares rolling summary updates after a user message is submitted or when a command requests one.

Private thinking uses its own stage budgets, independent of visible reply settings.
The [private thinking state diagram](docs/token-budgeting.md#private-thinking)
shows how each request spends that allowance.

| Stage | Request target | Initial minimum | Default attempt cap |
|---|---:|---:|---:|
| Strategy review | 256 | 128 | 768 |
| Candidate generation | 256 | 128 | 768 |
| Comparison | 256 | 128 | 768 |
| Strategy condensation | 96 | 48 | 288 |
| Strategy-memory reduction | 256 | 128 | 768 |

Each attempt includes the initial request and up to two continuations. The optional
`--thinking-max-tokens` flag can lower each stage's cumulative cap. Chat with private
thinking enabled rejects values below 128 before probing or starting the server.
Chat with thinking disabled ignores the override.
The output grant is limited by the request target, the remaining attempt allowance,
and output room. Continuations need at least one token of output room.

These are the request grants with ample context if every preceding response ends with
`finish_reason="length"`. A confirmed `stop` with usable text ends the attempt
immediately, including on the last grant.

| Override | Strategy review, candidate generation, comparison, or memory reduction (each) | Strategy condensation |
|---|---|---|
| Unset | 256 + 256 + 256 | 96 + 96 + 96 |
| 128 | 128 | 96 + 32 |
| 256 | 256 | 96 + 96 + 64 |
| 300 | 256 + 44 | 96 + 96 + 96 |
| 512 | 256 + 256 | 96 + 96 + 96 |
| 1024 | 256 + 256 + 256 | 96 + 96 + 96 |

On a cutoff, the full granted output limit is charged even when reported usage is
lower or absent. With a 128-token cap, a cutoff on the first candidate request exhausts
the attempt. With a 300-token cap and a first grant reduced to 200 by context, a cutoff
leaves up to 100 for the next request, subject to a fresh context check. A cutoff
fails the attempt if either limit is exhausted or the segment contains no usable text.

The attempt cap resets for every stage attempt, including each strategy-memory
summarization and format repair. A foreground
plan has one shared format repair for completed invalid output. It retries only the
failed stage and keeps accepted upstream results. Memory maintenance has no format
repair. Private non-streaming requests require `finish_reason="stop"` or `"length"`.
A blank stop is invalid even after usable partial text. Malformed or unconfirmed
responses trigger a direct reply in foreground chat and skip the update in background
maintenance. See [ADR 0018](docs/adrs/0018-bound-private-planning-and-fall-back-to-direct-replies.md)
for the completion and repair rules.

The prompt ceiling is 55% of the discovered per-slot context, rounded down. The planner
also reserves the applicable minimum output before posting each request. In legacy mode, the initial
condensation projection reserves one request allowance each for candidates and comparison.
This preserves useful history on ordinary turns. Longer generated text, repair feedback,
and partial answers can make the actual prompt larger, so the planner measures again and
drops oldest optional planning history as needed. Each stage and repair starts with
the projected history. Continuations can only shorten that attempt's retained history.
The latest user message and any leading rolling summary supplied by chat remain in the
foreground prompt.

Legacy foreground planning and background maintenance use the same rendered strategy-memory
ceiling of 15% of the slot, rounded down. Strategy-memory preparation summarizes older strategy ledger
entries with the prior strategy summary and retains the newest entries. If that exceeds the ceiling,
it compresses the whole result once more and verifies the size. Each summarization can remove
optional conversation messages to make room for strategy-memory reduction.

With `--verbose`, `generated/thinking-*.md` records the projected base, actual history
retained per stage and segment, measured prompt counts, attempt cap, remaining allowance
before the request, granted output, and failed admissions. The next turn tries private
thinking again after a direct fallback.

With private thinking enabled, the planner can request recall before it
returns its review. Kept evidence appears in the strategy context and final
answer prompt. A review returned on the first request can be used immediately.
Legacy mode offers recall during candidate generation. Verbose
`thinking-*.md` files show any kept recalls in the projected base context.

The planner receives the character settings and behavioral constraints, but not the
visible reply's `Action`/`Response` template. This prevents the private task from
competing with the visible output format. Legacy candidate selection explicitly rejects invented
user presence, actions, motives, goals, or unstated situations. Guided replies are
buffered until their required `Action`/`Response` structure is checked. The check accepts
ordinary blank-line variation, but rejects repeated labels and rule/format commentary. A failed
repair uses a direct reply without private guidance. Each legacy planner comparison must state a
concrete benefit and trade-off for every candidate before selecting one, so it cannot merely
restate the options.

Interactive chat uses one status bar below the input prompt for reply generation, context
reduction, and private-thinking stages. Concurrent work is aggregated on that line so
background updates do not interrupt typed text. If Enter is pressed before maintenance
finishes, the status remains visible while chat waits briefly at the start of the next turn. Redirected/non-TTY output omits transient status and ANSI control sequences. A
`continuing planning response` status means the model reached the stage output limit and
the CLI is automatically requesting the next segment; it is not an application error. If the
planner still cannot finish after its continuation attempts, the status clears and the visible
reply is generated directly.

Install with dev extras:

```bash
pip install -e .[dev]
```

Run quality checks:

```bash
make test          # Run tests
make lint          # Style check
make typecheck      # Type checking
```

Or run all checks manually:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
ruff check .
mypy src
```

### Contributing

Each increment must include an [ADR](docs/adrs/README.md#when-an-adr-is-required)
for every decision you would explain to its reviewer or justify in a code comment.
Follow the [ADR workflow](docs/adrs/README.md) and use the
[domain language glossary](docs/domain-language.md) when documenting behavior.

- Use code comments only to explain why. For decisions, reference the ADR by
  number and keep the rationale in the ADR.
- Never use a comment to explain what the code does. If the behavior is
  unclear, improve the names or simplify the code until it is clear.

- Keep changes focused and documented
- Add or update tests for behavioral changes
- Ensure all quality checks pass before requesting review
- See `AGENTS.md` for error handling patterns and architecture

## Project Layout

- `src/llm_chat/`: package source code
- `tests/`: automated tests
- `roleplay/`: runtime roleplay assets
  - `system_prompt.txt`: system prompt
  - `character_profile.txt`: character description
  - `generation_params.json`: model generation settings
- `generated/`: runtime output
  - `llama-server.log`: server logs

## License

MIT
