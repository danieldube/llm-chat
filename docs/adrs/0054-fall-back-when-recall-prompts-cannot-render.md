# Fall back when recall prompts cannot render

* Status: proposed

## Context

* A chat template can render the ordinary reply prompt and reject the message layout used to select or include candidate recall.

## Decision Outcome

* Treat a rendering error during recall admission as a failed optional step. Discard recall when selection or evidence cannot render and use the conversation prompt to generate the reply.

## Consequences

* The chat can complete the turn when its template rejects recall. The debug log records the cause and required prompt errors continue through normal error handling.

## Links

* [Implementation](../../src/llm_chat/chat.py)
