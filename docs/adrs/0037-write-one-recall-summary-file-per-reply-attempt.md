# Write one recall summary file per reply attempt

* Status: proposed

## Context

* The verbose chat debug log interleaves recall summaries with other diagnostics.
* Each summary should be easy to open on its own.

## Considered Options

* Keep appending to the debug log. Requires finding each turn among other entries.
* Write one summary file per session. Separates recall but groups multiple turns.
* Write a distinct file per reply attempt. Lets each summary be opened directly.

## Decision Outcome

* In verbose mode, write a uniquely named recall summary beside the chat debug
  log after each reply attempt.

## Consequences

* Summaries remain separate across turns and sessions.
* Verbose mode produces one additional file per reply attempt.

## Links

* Supersedes the output destination in [ADR 0035](0035-report-recall-per-turn-in-verbose-mode.md).
* [Recall summary](../../src/llm_chat/recall.py).
