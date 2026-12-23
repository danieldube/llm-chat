# Use one evidence block in the final answer prompt

* Status: proposed

## Context

* Final answer requests still declared the recall command and represented
  kept excerpts as separate system messages.
* Recall execution ends before the answer is requested.

## Considered Options

* Keep the command declaration and append instructions to stop searching.
* Remove the declaration and retain one message per excerpt.
* Remove command instructions and group kept excerpts in one block.

## Decision Outcome

* Use the ordinary reply system message for the final answer.
* Include one block of kept excerpts when there is evidence. Use the same
  block format for admission, continuation, and direct fallback.

## Consequences

* The answer can reuse less of the search request's cached prefix.
* Continuations can still drop individual excerpts when context is tight.

## Links

* Supersedes [ADR 0040](0040-retry-an-answer-without-the-search-instruction.md).
