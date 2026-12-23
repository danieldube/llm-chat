# Explain corrections in recalled turns

* Status: proposed

## Context

* An archived correction can mention both the previous and current values. A live answer used the previous value even though selection supplied the relevant correction.

## Decision Outcome

* Tell the model that higher turn IDs are more recent and that an explicit correction takes precedence over the superseded value when asked for the current fact.

## Consequences

* The same evidence block carries the guidance for ordinary and guided replies.
* The model still decides how to use the evidence.

## Links

* [Recall evidence block](../../src/llm_chat/recall.py)
