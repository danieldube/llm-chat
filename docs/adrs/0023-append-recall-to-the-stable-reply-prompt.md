# Append recall to the stable reply prompt

* Status: proposed

## Context

* Candidate and kept excerpts change across completions within a turn.

## Considered Options

* Append recall. Preserve the conversation prefix on the reply slot.
* Reinsert recalled turns chronologically. Invalidates an earlier prefix.
* Use another slot for selection. Requires a slot and repeats some prefill.

## Decision Outcome

* Freeze the base prompt and append candidates or kept recall on the reply slot.
  Keep accepted excerpts in admission order and display their original turn IDs.

## Consequences

* Changing the candidate suffix can still require partial prefill.

## Links

* [Implementation](../../src/llm_chat/chat.py).
