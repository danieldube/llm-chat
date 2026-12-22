# Default to model-driven context reduction

* Status: proposed

## Context

* A fixed retention window can summarize material that still matters to the current roleplay.

## Considered Options

* Keep fixed-window reduction as the default. Rejected because it would leave existing
  invocations on the old retention policy.
* Replace fixed-window reduction entirely. Rejected because users need a compatible fallback
  and comparison mode.

## Decision Outcome

* Select model-driven context reduction by default. Keep the existing strategy available for
  compatibility.

## Consequences

* Replay the same conversations with both strategies. Compare continuity, exact recall,
  corrections, and visible-reply latency.

## Links

* [CLI composition](../../src/llm_chat/cli.py)
