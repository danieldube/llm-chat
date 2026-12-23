# Snapshot the final reply request

* Status: proposed

## Context

* The base context snapshot omitted recall instructions and excerpts added
  later, so it disagreed with the request sent to the model.

## Considered Options

* Keep the base snapshot. Easy to read but omits prompt changes.
* Write recall information separately. Requires reconstructing the sent prompt.
* Snapshot each admitted reply completion. Shows exactly what the request used.

## Decision Outcome

* Write context and token-count snapshots from the admitted reply payload
  at dispatch. Label the completion stage and reuse its admission token count.

## Consequences

* A turn with recall or continuations can produce several context snapshots.

## Links

* [Reply dispatch](../../src/llm_chat/chat.py).
