# llm-chat

A Python CLI for local roleplay chat sessions powered by `llama.cpp` and OpenAI-compatible chat completions.

## Features

- Structured roleplay prompt and character profile loading
- Automatic `llama-server` startup and readiness checks
- Console chat loop with reset and quit commands
- **Character long-term memory (opt-in)**: Store facts in `roleplay/memories.md`, retrieved contextually per turn when enabled
- Clear error messages with actionable hints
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

### Story Mode

Generate one complete standalone story from `story/setting.md`, `story/facts.md`, and
`story/system_prompt.txt`:

```bash
llm-chat story \
  --llama-cpp-path ~/projects/llama.cpp \
  --model bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:Q4_K_M
```

Story mode streams the generated story to the terminal. It does not create
`generated/story.md`. If you want to save a copy, redirect stdout with your shell:

```bash
llm-chat story --llama-cpp-path ~/projects/llama.cpp --model my-model > story.md
```

Story length and context-usage controls:

```bash
llm-chat story --story-max-tokens 3000          # Optional hard cap for story output
llm-chat story --story-min-usage-ratio 0.8      # Warn if final output uses less than 80%
llm-chat story --story-max-continuations 2       # Cap follow-up continuation passes
```

- By default, story mode continues automatically when the model stops early.
- Default continuation behavior is unlimited (`--story-max-continuations` unset).
- If output still underuses the budget after continuations, a warning suggests re-running.

See how story mode budgets its first request and follow-ups in the
[story mode state diagram](docs/token-budgeting.md#story-mode).

### Memory (Character Long-Term Facts)

Add persistent character facts to `roleplay/memories.md`:

```markdown
# Background
- Born in Berlin
- Grew up in a coastal town
- Loves reading mystery novels

Her family moved to the city when she was 12.
She has two younger siblings.

# Career
- Studied psychology at university
- Works as a therapist
```

Memories are loaded only when enabled, indexed in `generated/memories.db`, and injected contextually into chat turns:

```bash
llm-chat --enable-memory

You> Where are you from?
Character: A coastal town originally, actually...
```

**Configuration**:
```bash
llm-chat --enable-memory                         # Turn memory on (default: off)
llm-chat --memories /custom/path.md              # File location
llm-chat --memory-top-k 10                       # Retrieve more facts (default: 5)
llm-chat --memory-max-tokens 1200                # Token budget (default: 800)
llm-chat --memory-db-path /tmp/memories.db       # Database location
```

Memory is optional and disabled by default. If enabled and `roleplay/memories.md` is missing, chat still works normally.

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

## Troubleshooting

Error messages include suggestions and log file locations. Common issues:

### Context Reduction And Summaries

The [token budgeting state diagrams](docs/token-budgeting.md) show how chat
checks context, summarizes older messages, and sizes each reply.

- When context trimming is active, a rolling summary is always included in the request window.
- The required state must fit together: system prompt, character profile, rolling summary, and recent turns.
- Reduction uses explicit history slicing: summarize `messages[:-keep_recent]`, keep `messages[-keep_recent:]` in the live request window.
- Summary updates always use the prior rolling summary plus all reducible turns (not a smaller tail sample).
- After you submit a turn, chat counts the fully templated request with that turn included and summarizes eligible older turns if the request crosses the configured reduction threshold. You can also request a summary with `/summarize`. Typing alone does not trigger a conversation summary.
- When a reply reaches its output limit and the continuation prompt cannot fit, chat tries to summarize eligible older turns and continue the same reply. If it still cannot fit, chat marks an already displayed reply as incomplete and saves the partial text in the transcript.
- Admission uses the rendered prompt token count directly. Cached recent-window selection runs only for diagnostics.
- At startup, a preflight checks that the required state fits and exits with a configuration error if it does not.
- During chat, if a new turn makes the required state too large or a needed summary fails, chat rejects the turn and returns to the input prompt with the transcript intact. The same context failures during `/summarize` or reply regeneration (`/`) leave the existing transcript and rolling summary intact and return to the prompt.
- With `--verbose`, inspect `generated/context-reduction-*.md`, `generated/context-window-*.md`, and `generated/count-tokens-*.md`.

Context reduction controls:

```bash
llm-chat --context-max-tokens 3000                # Hard context window budget
llm-chat --context-keep-recent-messages 8         # Required recent turns to preserve
llm-chat --context-reduction-threshold-ratio 0.85 # Start reducing before hard limit
```

- If `--ctx-size` is omitted, `llm-chat` discovers the live server per-slot context window (`n_ctx` from `/props`) for both local and remote endpoints. The discovered value also configures private-thinking requests when a compatible server is reused.
- Local mode still starts `llama-server` when needed; after readiness checks, context-window discovery follows the same path as remote mode.
- If `--context-max-tokens` is omitted, it is derived from the detected context window.
- Each chat completion uses the lower of `--context-max-tokens` and the server's per-slot window. Its rendered prompt and requested output share that budget, so the client caps output at the remaining space.
- Use `--ctx-size` to override the visible context setting explicitly. On a reused server, private thinking uses the reported per-slot window when available and falls back to the explicit setting if discovery fails.
- If the server does not expose usable `/props` context metadata and `--ctx-size` is omitted, startup fails with an actionable configuration error.
- `--context-reduction-threshold-ratio` is applied to the effective hard limit after the per-slot cap. Chat compares the threshold with the exact prompt count from the server's active chat template.
- Example: `3000 * 0.85 = 2550`; reduction starts once prompt context exceeds 2550 tokens.
- With a ratio of `1.0`, chat triggers reduction during turn preparation only when the base prompt reaches the hard limit.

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
python3 -m json.tool story/generation_params.json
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

### Memory Not Retrieved in Chat
1. Check file exists: `ls -la roleplay/memories.md`
2. Verify DB was created: `sqlite3 generated/memories.db ".tables"`
3. Run with `--verbose` to see memory loading
4. Try specific queries (e.g., "Where are you from?" vs "Tell me about yourself")

### Troubleshooting Memory Database
```bash
# Reset database (re-parses roleplay/memories.md when memory is enabled)
rm generated/memories.db
llm-chat --enable-memory
```

## Development

## Private thinking

Chat mode privately plans each reply by generating three immediate strategies, comparing
them, and sending only a short selected instruction to the visible reply request. Chat
displays the visible reply, and chat history stores only compact strategy memory from
the planner. Private thinking is on by
default for chat and requires two available llama.cpp slots; use `--disable-thinking` to
restore direct replies. Configure it with `--thinking-prompt`,
`--thinking-keep-recent-messages`, and `--thinking-max-tokens`. It automatically uses the
server's per-slot context window. If private planning is malformed or runs out of room, that
turn falls back to a direct reply instead of ending the chat. The same fallback applies if a
thinking-guided visible reply remains malformed after one clean, lower-variance repair attempt.
When `--verbose` is enabled, rejected guided replies and repairs are recorded in
`generated/guided-reply-*.md`; private planner artifacts use `generated/thinking-*.md`.
Strategy memory can be reduced on the private slot while input remains editable.
Conversation summaries are prepared after a turn is submitted or when a command requests one.

Private thinking uses its own stage budgets, independent of visible reply settings.
The [private thinking state diagram](docs/token-budgeting.md#private-thinking)
shows how each request spends that allowance.

| Stage | Request target | Initial minimum | Default attempt cap |
|---|---:|---:|---:|
| Candidate generation | 256 | 128 | 768 |
| Comparison | 256 | 128 | 768 |
| Strategy condensation | 96 | 48 | 288 |
| Strategy-memory reduction | 256 | 128 | 768 |

Each attempt includes the initial request and up to two continuations. The optional
`--thinking-max-tokens` flag can lower each stage's cumulative cap. Chat with private
thinking enabled rejects values below 128 before probing or starting the server.
Story mode and chat with thinking disabled ignore the override.
Each request is limited by the target, the remaining allowance, and the available
context. Continuations need at least one token of output room.

These are the request grants with ample context if every preceding response ends with
`finish_reason="length"`. A confirmed `stop` with usable text ends the attempt
immediately, including on the last grant.

| Override | Candidate generation, comparison, or memory reduction (each) | Strategy condensation |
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

The cap resets for every stage, memory summarization, and format repair. A foreground
plan has one shared format repair for completed invalid output. It retries only the
failed stage and keeps accepted upstream results. Memory maintenance has no format
repair. Private non-streaming requests require `finish_reason="stop"` or `"length"`.
A blank stop is invalid even after usable partial text. Malformed or unconfirmed
responses trigger a direct reply in foreground chat and skip the update in background
maintenance. See [ADR 0018](docs/adrs/0018-bound-private-planning-and-fall-back-to-direct-replies.md)
for the completion and repair rules.

The prompt ceiling is 55% of the discovered per-slot context, rounded down. The planner
also reserves the applicable minimum output before posting each request. The initial
condensation projection reserves one request allowance each for candidates and comparison.
This preserves useful history on ordinary turns. Longer generated text, repair feedback,
and partial answers can make the actual prompt larger, so the planner measures again and
drops oldest optional planning history as needed. Each stage and repair starts with
the projected history. Continuations can only shorten that attempt's retained history.
The latest turn and any leading conversation summary supplied by chat remain in the
foreground prompt.

Foreground planning and background maintenance use the same rendered strategy-memory
ceiling of 15% of the slot, rounded down. Memory preparation summarizes older ledger
entries with the prior summary and retains the newest entries. If that exceeds the ceiling,
it compresses the whole result once more and verifies the size. Each summarization can remove
optional conversation history to make room for its memory task.

With `--verbose`, `generated/thinking-*.md` records the projected base, actual history
retained per stage and segment, measured prompt counts, attempt cap, remaining allowance
before the request, granted output, and failed admissions. The next turn tries private
thinking again after a direct fallback.

The planner receives the character settings and behavioral constraints, but not the
visible reply's `Action`/`Response` template. This prevents the private task from
competing with the visible output format. Candidate selection explicitly rejects invented
user presence, actions, motives, goals, or unstated situations. Thinking-guided replies are
buffered until their required `Action`/`Response` structure is checked. The check accepts
ordinary blank-line variation, but rejects repeated labels and rule/format commentary. A failed
repair uses a direct reply without private guidance. Each planner comparison must state a
concrete benefit and trade-off for every candidate before selecting one, so it cannot merely
restate the options.

Interactive chat uses one status bar below the input prompt for reply generation, context
compression, and private-thinking stages. Concurrent work is aggregated on that line so
background updates do not interrupt typed text. If Enter is pressed before maintenance
finishes, the status remains visible while chat waits briefly at the next-turn consistency
barrier. Redirected/non-TTY output omits transient status and ANSI control sequences. A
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

Follow the [ADR workflow](docs/adrs/README.md) for architectural decisions.

- Keep changes focused and documented
- Add or update tests for behavioral changes
- Ensure all quality checks pass before requesting review
- See `AGENTS.md` for error handling patterns and architecture
- Memory feature architecture:
  - Core: `src/llm_chat/chat.py` for chat-memory/context orchestration and `src/llm_chat/cli.py` for composition
  - Tests: `tests/test_cli.py` and `tests/test_chat.py` cover CLI wiring, chat orchestration, and memory flow
  - Future phases: semantic retrieval, reranking, auto-summarization, contradiction detection
  - Can be extended without modifying existing chat logic

## Project Layout

- `src/llm_chat/`: package source code
- `tests/`: automated tests
- `roleplay/`: runtime roleplay assets
  - `system_prompt.txt`: system prompt
  - `character_profile.txt`: character description
  - `generation_params.json`: model generation settings
  - `memories.md` (optional): character facts for long-term memory
- `story/`: runtime one-shot story generation assets
  - `system_prompt.txt`: story-writing system prompt
  - `setting.md`: story setting used by `llm-chat story`
  - `facts.md`: required facts/canon used by `llm-chat story`
  - `generation_params.json`: story model generation settings
- `generated/`: runtime output
  - `llama-server.log`: server logs
  - `story-debug.log`: story verbose/debug trace when `llm-chat story --verbose` is used
  - `story-context-window-*.md`: story request context snapshots in verbose mode
  - `story-token-budget-*.md`: story context-window budget diagnostics in verbose mode
  - `memories.db` (auto-created): memory database with FTS5 index

## License

MIT
