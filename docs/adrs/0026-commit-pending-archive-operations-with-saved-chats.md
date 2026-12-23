# Commit pending archive operations with saved chats

* Status: proposed

## Context

* A turn and its archive entry can be written at different times.

## Considered Options

* Dual writes. Simple but partial failure can lose an archive update.
* Pending operations. Replay after saving the transcript atomically.
* Canonical NoSQL storage. Unifies ownership at the cost of a broad migration.

## Decision Outcome

* Save pending archive operations in the atomic saved-chat snapshot and replay
  by generation and turn ID until the archive acknowledges the update.

## Consequences

* Unacknowledged turns remain in the saved-chat file until indexing succeeds.

## Links

* [Implementation](../../src/llm_chat/history.py).
