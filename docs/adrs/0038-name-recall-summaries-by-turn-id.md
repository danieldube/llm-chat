# Name recall summaries by turn ID

* Status: proposed

## Context

* Random filename suffixes make summaries hard to match to archived turns.
* Turn IDs can repeat across saved chats and archive generations.

## Considered Options

* Timestamp and random suffix. Keeps all attempts but obscures turn identity.
* Flat turn-ID filenames. Simple names that collide across chats and resets.
* Scoped folders with turn-ID filenames. Keeps the basename equal to the turn ID.

## Decision Outcome

* Write `<turn-id>.txt` under `recall/<character>/<chat-id>/<generation>/`.
* Regeneration and retry update the same report for that turn.

## Consequences

* A new session continues using archived turn IDs. Archive resets get a
  separate folder even when their turn IDs start again at one.

## Links

* Supersedes [ADR 0037](0037-write-one-recall-summary-file-per-reply-attempt.md).
