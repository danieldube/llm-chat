# Admit context reduction by rendered token count

* Status: proposed

## Context

* A shorter source excerpt may still yield a larger rendered prompt.

## Considered Options

* Measure reduction by characters or source message count. Rejected because neither measures
  rendered token savings.
* Admit only against the base prompt. Rejected because continuation text can exhaust the
  remaining output room.

## Decision Outcome

* For model-driven reduction and its fallback, require rendered token savings and output room.
  Count the continuation suffix when recovering a reply.

## Consequences

* Protected context that cannot fit still produces an actionable error.

## Links

* [Completion admission](../../src/llm_chat/completion.py)
