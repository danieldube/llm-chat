# Bound fallback for model-driven reduction

* Status: proposed

## Context

* A model can return an invalid cut, a truncated proposal, or a no-op under context pressure.

## Considered Options

* Retry model proposals until one succeeds. Rejected because repeated inference delays the
  reply and gives no progress bound.
* Evict older messages without a summary if both methods fail. Rejected because the rolling
  summary is part of required conversation context.

## Decision Outcome

* Accept a valid no-op if the original request fits. For invalid or unavailable output, or a
  no-op when the request cannot fit, try the fixed-window reducer once with an eligible
  complete-turn boundary.

## Consequences

* Fallback must pass the model-driven protection and fit checks. If reduction cannot help,
  report the existing fit error or preserve an admitted request.

## Links

* [Fallback strategy](../../src/llm_chat/context.py)
