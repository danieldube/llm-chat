# Bound the context reduction control request

* Status: proposed

## Context

* A proposal request can itself exceed the server slot's context window.

## Considered Options

* Send the whole eligible prefix to the control completion. Rejected because the prompt can run
  out of output room.
* Use an approximate text length as the only limit. Rejected because chat templates and
  tokenization affect actual capacity.

## Decision Outcome

* Offer up to 32 source messages at complete-turn boundaries. Shrink the slice until it leaves
  up to 64 tokens of minimum output room, capped by the generation limit.

## Consequences

* Each attempt dispatches at most one control completion. Existing completion admission
  determines the actual output grant.

## Links

* [Control request admission](../../src/llm_chat/context.py)
