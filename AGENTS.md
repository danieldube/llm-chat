# AGENTS Guide for `llm-chat`

## Project snapshot
- Single-package Python CLI. `src/llm_chat/cli.py` composes the runtime and the context reduction strategy for the interactive chat loop.
- No web app or service split: process management, HTTP client, prompt assembly, and terminal UX are intentionally kept cohesive in the package.
- Runtime assets are file-driven from `roleplay/` (`system_prompt.txt`, `character_profile.txt`, `generation_params.json`, and optional memory and private thinking assets).
- Generated runtime output goes to `generated/` (notably `generated/llama-server.log`).

## Core architecture and data flow
- Entry points: `llm-chat` console script (`pyproject.toml`) and legacy wrapper `chat_cli.py` both call `llm_chat.cli:entrypoint`.
- `run()` wires the app in this order: parse args -> load roleplay assets -> load generation settings -> start the chat workflow. For an interactive session, the workflow builds the runtime and starts `ChatSession`.
- `LlamaServerProcess.start()` launches `build/bin/llama-server` from `--llama-cpp-path`, streams stdout/stderr to log file, then polls `/health` until `{"status":"ok"}`.
- `ChatSession` keeps the saved transcript separate from the retained messages used for OpenAI-style payloads to `/v1/chat/completions` with a combined system message (`system_prompt + character profile`).
- All domain failures surface as `ChatCliError`; `entrypoint()` is the only place that prints `error: ...` and returns exit code `1`.

## Important project conventions
- Keep changes in `src/llm_chat/cli.py` cohesive: this repo intentionally centralizes behavior instead of splitting many modules.
- Preserve dataclass contracts (`RoleplayAssets`, `GenerationSettings`, `ServerOptions`); downstream code assumes these exact fields.
- Generation config is strict: `GenerationSettings.from_json_file()` requires all seven keys and `max_tokens > 0`.
- Character naming depends on parsing `^Name:` from profile text (`RoleplayAssets.character_name`); keep this format if editing roleplay files.
- Terminal clearing only happens when both stdin/stdout are TTY (`clear_terminal()`), so non-interactive runs should avoid escape-noise.
- Context reduction must preserve required conversation context. The CLI requires a positive integer for `--context-keep-recent-messages`. The default model-driven strategy may summarize a prefix of older complete turns while preserving at least those recent messages and the active turn. Validate rendered savings and output room before applying its proposals.
- The fixed-window strategy enabled by `--legacy-context-reduction` uses `split = max(0, len(messages) - keep_recent)`. Update the rolling summary from the prior summary and `messages[:split]`, then retain `messages[split:]` in the prompt. With zero retention in the internal fixed-window reducer, all messages are eligible and none remain verbatim in the prompt.
- Save the original transcript and prompt state together. Raise `ChatCliError` with actionable hints when the required conversation context cannot fit.

## Developer workflows
- Use the [domain language glossary](docs/domain-language.md) in documentation and behavior discussions.
- Follow the mandatory [ADR workflow](docs/adrs/README.md) for every increment. Include an ADR in the same increment for each decision you would explain to a reviewer or justify in a code comment.
- Use code comments only to explain why. For decisions, reference the ADR by number and keep the rationale in the ADR.
- Never comment on what the code does. If its behavior is unclear, improve the names or structure until the code speaks for itself.
- Aim for 30 lines per ADR, including headings, metadata, and blank lines. Use precise wording and short bullets. Go longer only when necessary.
- Setup (from `README.md`):
  - `python3 -m venv .venv && source .venv/bin/activate`
  - `pip install -e .[dev]`
- Shell commands may start without `.venv` active. Use the project's virtual environment explicitly for Python commands and development checks.
  - Run Python directly with `.venv/bin/python`.
  - Prepend `.venv/bin` to `PATH` when invoking Make targets, for example `PATH="$PWD/.venv/bin:$PATH" make test` from the repository root.
- Run CLI:
  - `llm-chat --llama-cpp-path ~/projects/llama.cpp --model <hf-model-ref>`
- Test command used by maintainers (`Makefile`):
  - `make test` (executes `PYTHONPATH=src python3 -m unittest discover -s tests -v`)
- Quality checks:
  - `make lint` (`ruff check .`)
  - `make typecheck` (`mypy src` with strict mode)
  - `make format` (`ruff format .`)

## Testing and change patterns to follow
- Existing tests use `unittest`, as shown in `tests/test_cli.py`.
- Current coverage focuses on validation/parsing boundaries: arg validation, required JSON keys, required text file non-emptiness, character name extraction.
- For new behavior, mirror this style: small `unittest.TestCase` classes and temp files via `tempfile.TemporaryDirectory()`.
- If startup/chat behavior changes, verify failure messages still point users to `generated/llama-server.log` where relevant.

## External integration points
- Hard dependency: local `llama.cpp` checkout containing `build/bin/llama-server`.
- HTTP endpoints expected from server:
  - `GET /health` -> readiness JSON with `status == "ok"`
  - `POST /v1/chat/completions` -> OpenAI-compatible `choices[0].message.content`
- Network stack uses stdlib `urllib` (`HttpJsonClient`), not `requests`; keep error handling aligned with `HTTPError`/`URLError` mapping to `ChatCliError`.

## Error handling and debugging
- **Error Architecture**: `ChatCliError` is the single exception class for all user-facing failures. It supports three enhancement levels:
  1. `message` (required): What went wrong
  2. `hints` (optional): List of actionable next steps for users (e.g., "Try X", "Check Y")
  3. `log_path` (optional): Reference to relevant log file (e.g., `generated/llama-server.log`)

- **Error Message Writing Guidelines**:
  - Be specific: "max_tokens must be a positive integer, got 0" (not "invalid value")
  - Include context: Show what was found if relevant (e.g., JSON error with line number)
  - Provide 2-3 actionable hints per error (not just 1)
  - Reference log files when subprocess/network operations are involved
  - Avoid jargon; explain terms users might not know

- **Example Error Pattern**:
  ```python
  raise ChatCliError(
      f"llama-server executable not found: {executable_path}",
      hints=[
          "Verify llama.cpp is cloned and built: git clone https://...",
          f"Build with: make -C {path}",
          f"Or use --llama-cpp-path to specify the correct location",
          f"Expected path: {executable_path}",
      ],
  )
  ```

- **Verbose Mode**: `--verbose` flag threads through `run()` to enable startup progress logging ("Loading assets...", "Starting server..."). Useful for diagnosing which step fails or hangs.
- **Context Budget Failures**: If the required conversation context cannot fit within the context limit, fail fast with a clear configuration error. Error text should report what must be increased/reduced (for example: raise `--context-max-tokens`, lower `--context-keep-recent-messages`, shorten roleplay assets).
- **Startup Preflight**: Validate that the required conversation context leaves output room before accepting the first user message so misconfigured budgets fail immediately rather than after user input.

- **entrypoint() Behavior**:
  - Formats `ChatCliError` messages, hints, and log references for user readability
  - Catches `KeyboardInterrupt` gracefully
  - Shows full traceback only for non-`ChatCliError` exceptions (true bugs)
  - Always returns exit code 1 on any failure

- **Testing Error Paths**: Use `tempfile.TemporaryDirectory()` to simulate file I/O errors. Test both the error message text and the presence of hints. See `tests/test_cli.py` for examples (`ChatCliErrorTests`, `GenerationSettingsErrorTests`, `ReadRequiredTextTests`).

- **Log File Structure**: All subprocess stdout/stderr is redirected to `generated/llama-server.log` (created if missing). Error messages reference this path so users can inspect raw server output when errors occur.

