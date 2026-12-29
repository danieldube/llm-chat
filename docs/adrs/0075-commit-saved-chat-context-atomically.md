# Commit transcript and context together

* Status: proposed

## Context

* Updating a transcript separately from its prompt state can leave a saved chat inconsistent
  after interruption.

## Considered Options

* Write the transcript and prompt state to separate files. Rejected because interruption could
  leave them at different revisions.
* Write directly into the saved file. Rejected because readers could see a partial write.

## Decision Outcome

* Use the existing saved-chat lock and atomic file replacement for both views. Restore the
  in-memory state when a save fails.

## Consequences

* Each reopen observes one saved state.

## Links

* [Saved chat writer](../../src/llm_chat/history.py)
