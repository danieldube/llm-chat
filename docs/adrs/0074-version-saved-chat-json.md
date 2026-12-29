# Version saved-chat JSON

* Status: proposed

## Context

* Existing files contain retained messages and may contain a summary whose originals are
  unavailable.

## Considered Options

* Rewrite every saved chat at startup. Rejected because unused chats need no migration and old
  summaries lack their original sources.
* Begin with a SQLite archive. Rejected because the JSON repository can commit the required
  transcript and projection in one file.

## Decision Outcome

* Write an explicit schema version. Load existing files using the messages they contain and
  mark preexisting summary provenance as unknown.

## Consequences

* Opening a legacy file preserves available data. Both reduction strategies read the new
  format.

## Links

* [Saved chat reader](../../src/llm_chat/history.py)
