# Summary Generation Is Not Token-Capped

* Status: accepted
* Date: 2026-06-24

## Context and Problem Statement

Context reduction relies on an LLM-generated rolling summary to preserve older conversation state.

Previously, the CLI exposed `--summary-max-tokens`, which forced a hard cap on summary generation output length. In practice, this made summaries more likely to be incomplete or overly terse, and added another tuning axis for users.

## Considered Options

* Use the general generation settings and preserve the returned summary.
* Apply a separate summary token cap.

## Decision Outcome

The application no longer exposes `--summary-max-tokens`.

When generating the rolling summary, `llm-chat` uses the full summary returned by the model response instead of applying a separate max-token cap for summary generation.

Summary requests still inherit the general generation options from `generation_params.json`,
including its `max_tokens` value. The decision is specifically that summary generation has
no second, summary-only cap and that returned summary text is not truncated afterward.

If the required conversation context does not fit in `--context-max-tokens`, the existing fail-fast behavior remains in effect.

### Positive Consequences

- The CLI is simpler: one fewer context-reduction tuning flag.
- Summary quality is no longer constrained by a small explicit summary generation cap.
- Summary source scope is not tail-window capped; reduction summarizes all eligible older messages.
- Fit of the required conversation context is still enforced by `--context-max-tokens` and `--context-keep-recent-messages`.
- Future additional compression behavior (if needed) should be introduced as an explicit strategy, not by silently truncating summary output.

## Links

* The original deciders were lost.
