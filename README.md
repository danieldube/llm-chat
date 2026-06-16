# llm-chat

A Python CLI for local roleplay chat sessions powered by `llama.cpp` and OpenAI-compatible chat completions.

## Features

- Structured roleplay prompt and character profile loading
- Automatic `llama-server` startup and readiness checks
- Console chat loop with reset and quit commands
- Clear error messages with actionable hints
- Verbose debug mode for troubleshooting
- Project configured with modern `src/` layout and quality tooling defaults

## Requirements

- Python `3.12`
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

- Keep changes focused and documented
- Add or update tests for behavioral changes
- Ensure all quality checks pass before requesting review
- See `AGENTS.md` for error handling patterns and architecture

## Project Layout

- `src/llm_chat/`: package source code
- `tests/`: automated tests
- `roleplay/`: runtime roleplay assets (system prompt, character profile, generation settings)
- `generated/`: runtime logs (`llama-server.log`)

## License

MIT



