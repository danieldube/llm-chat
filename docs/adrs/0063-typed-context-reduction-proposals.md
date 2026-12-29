# Provide a typed context reduction proposal

* Status: proposed

## Context

* Generated text can suggest an edit, while the session owns the authoritative conversation
  state.

## Considered Options

* Pass untyped dictionaries across the strategy interface. Rejected because required fields and
  no-op behavior would be unclear.
* Let strategies return a replacement transcript. Rejected because the session already owns the
  authoritative message roles and contents.

## Decision Outcome

* Use a structural protocol with immutable request and proposal values. Express an edit as its
  last source ID and updated summary.

## Consequences

* The session derives retained messages from its own snapshot.

## Links

* [Strategy protocol](../../src/llm_chat/context.py)
