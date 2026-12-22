# Reference saved messages by sequence

* Status: proposed

## Context

* A prefix summary needs stable references to the original messages it covers.

## Considered Options

* Generate opaque IDs for all messages. Rejected because a contiguous prefix and a stable reply
  position can use sequence references directly.
* Use a single boundary for both summary provenance and retained messages. Rejected because
  regeneration can restore a user message that the old summary already covered.

## Decision Outcome

* Use one-based transcript positions as message IDs. Persist the summary source boundary and
  the first retained ID separately.

## Consequences

* Sources resolve to an original prefix. A message restored for reply regeneration can
  temporarily overlap the summary sources.

## Links

* [Saved chat format](../../src/llm_chat/history.py)
