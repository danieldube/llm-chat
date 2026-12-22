# Limit summary sources to the selected prefix

* Status: proposed

## Context

* A control response can choose an early cut but summarize facts from later messages that were
  included as possible sources.

## Considered Options

* Trust the proposed summary for every cut. Rejected because instructions alone did not prevent
  it from using messages outside the selected prefix.
* Always run a separate summary completion. Rejected because a cut at the end of the offered
  slice already sees exactly the selected source range.

## Decision Outcome

* Use the proposal's summary when the cut covers the whole offered slice.
* For an earlier cut, discard the draft and request a summary using only the selected source
  messages and the prior rolling summary.

## Consequences

* Early cuts can incur a second, separately budgeted completion. Both paths record the selected
  prefix as the summary source.

## Links

* [Selected-prefix summary](../../src/llm_chat/context.py)
