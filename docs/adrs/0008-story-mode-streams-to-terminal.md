# Story Mode Streams Generated Text To The Terminal

* Status: accepted

## Context and Problem Statement

Story mode is a one-shot workflow: the user provides setting and facts, then receives one complete story. The previous CLI default wrote that story to `generated/story.md` through a `--story-output` path.

That behavior made story mode less consistent with the rest of the terminal-first CLI experience. Users running `llm-chat story` could not immediately read the result in their terminal, and scripting required remembering an application-specific output flag/path instead of using standard shell redirection.

## Considered Options

* Stream to stdout.
* Keep `--story-output` as an optional override: rejected because story mode would still have two competing output contracts.
* Print to both stdout and `generated/story.md`: rejected because it preserves unnecessary default file artifacts and can surprise users with stale generated files.
* Add a new `--save-story` flag: deferred until there is a clear need for application-managed story persistence beyond standard shell redirection.

## Decision Outcome

Story mode streams generated story text to stdout as it is produced. It no longer creates `generated/story.md`, and the CLI no longer exposes `--story-output`.

Users who want a file should use shell redirection:

```bash
llm-chat story --llama-cpp-path ~/projects/llama.cpp --model my-model > story.md
```

Verbose diagnostics remain file-based when requested with `--verbose`:

- `generated/story-debug.log`
- `generated/story-context-window-*.md`
- `generated/story-token-budget-*.md`

### Positive Consequences

- `llm-chat story` immediately displays the generated story in the terminal.
- File persistence follows standard shell conventions instead of a CLI-specific output path.
- Story mode has fewer runtime artifacts by default.
- The streaming behavior is easier to observe and test directly.

### Negative Consequences

- Existing scripts that relied on `--story-output` or `generated/story.md` must switch to shell redirection.
- In verbose mode, startup/status lines still share stdout with the generated story; users should omit `--verbose` when redirecting only story text.

## Links

* The original date and deciders were lost.
