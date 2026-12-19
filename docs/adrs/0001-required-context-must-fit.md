# Required Context Must Fit

* Status: accepted
* Date: 2026-06-23

## Context and Problem Statement

`llm-chat` now performs exact token counting with the active `llama.cpp` server and model. During context reduction, the application must preserve conversation continuity and character consistency.

A degraded behavior where required context was dropped or truncated made responses inconsistent and hard to debug.

## Considered Options

* Require the complete state to fit.
* Drop or truncate required state.

## Decision Outcome

When context reduction is active, the required request state is:

1. Combined system message (system prompt + character profile)
2. Rolling conversation summary
3. Configured recent turns (`--context-keep-recent-messages`)

This required state must fit inside `--context-max-tokens`.

The reduction algorithm is fixed and explicit:

- Summary input is built from the previous rolling summary plus all reducible turns (`messages[:-keep_recent]`).
- Active request turns are the kept recent tail (`messages[-keep_recent:]`).
- The next request context is assembled as: combined system message, character settings (inside combined system message), new rolling summary, kept recent turns.

If the required state does not fit, the program terminates with `ChatCliError` and actionable hints.

The program must not silently:

- omit the summary,
- drop configured recent turns,
- or truncate required state to force a request through.

### Positive Consequences

- Fail-fast behavior replaces silent degradation.
- Startup performs a preflight budget check before the first turn.
- Rolling summaries are preserved as generated; they are not truncated to satisfy a separate summary token cap.
- Users get explicit remediation steps (`--context-max-tokens`, `--context-keep-recent-messages`, roleplay asset size).
- Verbose logs and debug artifacts (`generated/context-reduction-*.md`, `generated/context-window-*.md`, `generated/count-tokens-*.md`) remain the primary diagnostics path.

## Links

* The original deciders were lost.
