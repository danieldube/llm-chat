# Check answer continuations after recall selection

* Status: proposed

## Context

* An answer after recall selection can reach a length cutoff before any retry.
* Its continuation can emit a recall command even when the answer starts with prose.

## Decision Outcome

* Apply a fresh command gate to each continuation of the answer after selection,
  even if prompt admission drops the recalled evidence.
* Use the existing failure handling for a rejected continuation. For a streamed
  reply, reject the turn and return to input. A buffered guided reply can use the
  existing direct fallback, which also gates every segment if it carries recall.

## Consequences

* A rejected continuation stays out of terminal output, the saved chat, and the turn archive.
* Prose already streamed before the rejection remains visible.

## Links

* Extends [ADR 0058](0058-check-each-ordinary-retry-segment.md).
* [Chat reply orchestration](../../src/llm_chat/chat.py).
