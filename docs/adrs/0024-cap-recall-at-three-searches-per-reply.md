# Cap recall at three searches per reply

* Status: proposed

## Context

* The model may need a second search after discovering a more useful term.

## Considered Options

* One search. Predictable but cannot follow a clue.
* Fixed round cap. Allows refinement with a predictable request limit.
* Time and token allowance. Adapts to load but is harder to reproduce.

## Decision Outcome

* Allow up to three sequential searches and stop on repeated normalized
  queries or unavailable results. Continue with the evidence admitted so far.

## Consequences

* A turn can exhaust its searches before it finds sufficient evidence.

## Links

* [Implementation](../../src/llm_chat/chat.py).
