# Load recall dependencies during preparation

* Status: proposed

## Context

* A recall dependency import can fail while loading a native library. Chat startup must still allow ordinary replies and preserve pending archive operations.

## Decision Outcome

* Load recall dependencies in the archive's startup preparation step, under the existing recall warning boundary.
* Keep the unprepared archive attached to the session. Saved chats continue recording pending turns until a later startup can index them.

## Links

* [Recall archive](../../src/llm_chat/recall.py)
