# Share the context reduction proposal path

* Status: proposed

## Context

* Turn preparation, reply continuation, and `/summarize` can all need context reduction.

## Considered Options

* Use separate proposal logic for each caller. Rejected because protection and validation could
  diverge.
* Share the entire calling workflow. Rejected because commands and continuations have different
  triggers and failure behavior.

## Decision Outcome

* Route all three through the same proposal path. Keep command handling and continuation
  admission with their callers.

## Consequences

* Manual reduction can bypass the threshold, and a continuation counts its rendered suffix.

## Links

* [Chat session](../../src/llm_chat/chat.py)
