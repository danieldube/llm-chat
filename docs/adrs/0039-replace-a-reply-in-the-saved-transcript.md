# Replace a regenerated reply in place

* Status: proposed

## Context

* Reply regeneration replaces the last reply in the user's visible transcript.

## Considered Options

* Append regenerated replies as separate turns. Rejected because it would change the terminal
  command's replacement semantics.
* Start regeneration without restoring a user message cut by legacy reduction. Rejected because
  it can leave an empty response prompt.

## Decision Outcome

* Keep the reply position when regeneration succeeds. Restore its preceding user message from
  the archive if a legacy split had summarized it, and restore the prior state on failure.

## Consequences

* The new reply keeps the original reply's logical sequence ID.

## Links

* [Reply regeneration](../../src/llm_chat/chat.py)
