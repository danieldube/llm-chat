# Persist completed turns and accepted partial replies

* Status: proposed

## Context

* Chat can reject an input during preparation or save a reply that was partially displayed
  before a continuation failed.

## Considered Options

* Persist every submitted input immediately. Rejected because rejected turns would change the
  existing transcript semantics.
* Discard all incomplete replies. Rejected because chat can already display and accept partial
  replies.

## Decision Outcome

* Stage a turn and its proposed context changes together. Persist a completed or accepted
  partial reply and restore the prior state on rejection.

## Consequences

* The transcript excludes rejected inputs and preserves accepted partial replies.

## Links

* [Interactive turn lifecycle](../../src/llm_chat/chat.py)
