# Local Default Model Follows Running Server

* Status: accepted
* Date: 2026-06-27

## Context and Problem Statement

`llm-chat` can run in local mode against a shared `llama-server` on `--host`/`--port`.

When `--model` was omitted, startup used a built-in default model reference. If a compatible server was already running with a different model, startup failed with a model-mismatch error and required manual `--model` alignment.

This made the default behavior surprising in shared local environments where the running server model is already the source of truth.

## Considered Options

* Discover the running local model when unspecified.
* Use the built-in model when unspecified.

## Decision Outcome

For local mode (non-URL `--host`), when `--model` is not provided, `llm-chat` now:

1. Attempts to detect the currently loaded model from the running server.
2. Uses that detected model as the configured model for startup/reuse checks.
3. Falls back to the built-in default model only when detection is unavailable.

Remote mode behavior is unchanged:

- If `--host` is a URL and `--model` is omitted, model selection still uses remote default discovery via `/v1/models`.

### Positive Consequences

- Local default startup now aligns with the model already loaded by a running local server.
- Fewer false mismatch failures occur when users omit `--model` in local shared-server workflows.
- Existing explicit behavior is preserved: passing `--model` always overrides auto-selection.
- Local startup still has a deterministic fallback when no running model can be detected.

## Links

* The original deciders were lost.
