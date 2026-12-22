# Preserve direct session construction compatibility

* Status: proposed

## Context

* Existing direct callers of the chat session provide assets, a client, and optional retained
  chat state.

## Considered Options

* Require a strategy at every ChatSession call site immediately. Rejected because existing
  direct callers rely on fixed-window behavior.
* Default direct construction to model-driven reduction. Rejected because a direct caller may
  not have supplied compatible runtime dependencies.

## Decision Outcome

* Accept a saved state and an injected strategy in addition to the direct caller inputs.
* For direct construction that omits a strategy, use the fixed-window reducer.

## Consequences

* CLI bootstrap always supplies its selected strategy. Direct callers can opt in by passing the
  new strategy explicitly.

## Links

* [Chat session constructor](../../src/llm_chat/chat.py)
