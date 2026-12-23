# Check each ordinary retry segment for recall commands

* Status: proposed

## Context

* The ordinary retry after a recall command can reach a length cutoff.
* The continuation is a new completion and can start with another command.

## Decision Outcome

* Apply a fresh command gate to each continuation of the ordinary retry.
  Checking each segment before rendering keeps commands out of streamed text.
* Use the existing turn rejection when a continuation starts with a command.
  The reply cannot complete and is excluded from the saved chat and turn archive.

## Consequences

* Ordinary continuation text still streams after the gate recognizes prose.
* Text already streamed before a rejected continuation remains visible.

## Links

* Refines [ADR 0055](0055-retry-a-recall-command-once.md).
* [Chat reply orchestration](../../src/llm_chat/chat.py).
