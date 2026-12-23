# Revise private strategy after recall

* Status: proposed

## Context

* Private strategy is chosen before the visible reply can request recall.

## Considered Options

* Move recall before planning for every turn. Needs a separate decision
  completion even when the model would answer directly.
* Rerun the entire plan after recall. Repeats candidate generation and comparison.
* Revise the current strategy once after recall. Preserves the existing fast path.

## Decision Outcome

* Run one bounded revision on the private slot with the evidence admitted
  to the final answer. Keep that evidence and the latest user message in
  required context. Generate fresh guidance to avoid repeating the provisional strategy.
* Replace the current strategy only when revision succeeds and the same
  evidence still fits in the final answer prompt.

## Consequences

* Turns with kept recall can incur one extra private stage.

## Links

* Builds on [ADR 0018](0018-bound-private-planning-and-fall-back-to-direct-replies.md).
