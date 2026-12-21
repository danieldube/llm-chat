# Context Window Auto-Discovery After Server Readiness

* Status: accepted
* Date: 2026-06-27

## Context and Problem Statement

`llm-chat` auto-derives `--context-max-tokens` from context window size when users do not pass `--context-max-tokens`.

Before this change, context window auto-discovery ran only for URL-based remote hosts. In local mode, omitted `--ctx-size` defaulted to `4096` for budget derivation, even if the running server exposed a larger `n_ctx`.

This created inconsistent behavior between local and remote endpoints, and made tunnel-based or reused local endpoints appear capped at the default budget.

## Considered Options

* Discover context after readiness for all hosts.
* Discover context only for URL hosts.

## Decision Outcome

When `--ctx-size` is omitted, `llm-chat` now discovers context window size from the live server `/props` endpoint for both local and remote modes.

The startup sequence is:

1. Configure startup options (using default `ctx_size` only as an initial startup fallback).
2. Ensure server availability with `SharedLlamaServerGuard`.
   - Local mode may start a local `llama-server` if needed.
   - Remote mode validates an existing endpoint.
3. Query `/props` for `n_ctx` and treat that value as source of truth.
4. If `--context-max-tokens` is omitted, derive it from detected `n_ctx`.

Local and remote context discovery logic is intentionally identical after readiness checks. The only behavioral difference is process lifecycle ownership (local may start/restart a process; remote never does).

### Positive Consequences

- Context budget derivation now reflects the live server's per-slot context window in both local and remote modes.
- Local runs against already-running servers no longer default to `ctx_size=4096` for budget derivation when a larger `n_ctx` is available.
- When `/props` does not provide usable context metadata and `--ctx-size` is omitted, startup fails with an actionable `ChatCliError` instead of silently assuming a potentially incorrect budget.
- Restart behavior keeps using the detected `ctx_size` by updating server options after discovery.

## Links

* The original deciders were lost.
