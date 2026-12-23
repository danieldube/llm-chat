# Admit recall against the rendered prompt budget

* Status: proposed

## Context

* Recall competes with required conversation context and reply output room.

## Considered Options

* Fixed recall envelope. Simple but insensitive to remaining output room.
* Dynamic admission. Counts the rendered prompt before admitting text.
* Model condensation. Fits more content but can lose exact details.

## Decision Outcome

* Admit candidates and kept excerpts using the existing completion admission
  policy. Reserve reply capacity and drop lower-priority recalls first on continuation.

## Consequences

* Changes to the prompt can require extra token-count requests.

## Links

* [Implementation](../../src/llm_chat/chat.py).
