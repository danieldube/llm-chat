# Retry a recall command once after selection

* Status: proposed

## Context

* A model can emit a recall command after selection, when the CLI requires a reply.
* Repeating the lookup can prolong a turn indefinitely and command output cannot serve as a reply.

## Decision Outcome

* Gate the answer stream. If it starts with a recall command, request one ordinary reply without recalled evidence or private guidance.
* Use the same gate for the retry. If the retry also returns a command, reject that turn and return to input. On regeneration, retain the previous reply.

## Consequences

* Repeated commands stay out of chat history and the turn archive.
* An ordinary retry may lack details that the recalled turns supplied.

## Links

* [Chat reply orchestration](../../src/llm_chat/chat.py)
