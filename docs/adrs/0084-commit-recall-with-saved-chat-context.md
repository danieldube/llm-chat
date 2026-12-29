# Commit recall with saved chat context

* Status: proposed

## Context

* Context reduction moves messages out of the prompt while preserving the transcript.
* The turn archive tracks pending updates in the saved chat and can retry them.

## Decision Outcome

* Backfill missing recall state from the full transcript, including messages moved out
  of the prompt by context reduction.
* Commit recall state in the same JSON write as the transcript and prompt state.
  Restore all three if that write fails.
* Index only after the JSON commit. Keep pending updates until the follow-up save
  records that indexing succeeded so a failed save can be retried.

## Links

* Extends [ADR 0026](0026-commit-pending-archive-operations-with-saved-chats.md)
  and [ADR 0075](0075-commit-saved-chat-context-atomically.md).
