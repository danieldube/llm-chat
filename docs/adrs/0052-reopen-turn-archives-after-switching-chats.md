# Reopen turn archives after switching chats

* Status: proposed

## Context

* LanceDB can retain a cached table version after a session releases its saved chat lock. Another process can regenerate a reply or reset the chat before the first session returns.

## Decision Outcome

* Invalidate the cached table after switching to an existing saved chat, before flushing pending turns. Open the table on the next archive operation under the new lock.

## Consequences

* Recall sees changes from the previous lock holder on its first lookup. Repeated searches within the active chat can reuse the table.

## Links

* [Implementation](../../src/llm_chat/chat.py)
