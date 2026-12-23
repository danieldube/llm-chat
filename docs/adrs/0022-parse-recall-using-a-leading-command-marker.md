# Parse recall using a leading command marker

* Status: proposed

## Context

* A model must request recall without delaying ordinary streamed replies.

## Considered Options

* Leading marker. Buffer only enough output to classify the reply.
* Separate decision completion. Easy to parse, with another request every turn.
* Structured envelope. Uniform responses, with more complex streaming.

## Decision Outcome

* Use a leading `RECALL` marker with a JSON query. After ordinary text starts,
  treat the rest as the reply. Recover a malformed command by requesting an answer.

## Consequences

* The model and template must reliably emit the marker before reply text.

## Links

* [Implementation](../../src/llm_chat/chat.py).
