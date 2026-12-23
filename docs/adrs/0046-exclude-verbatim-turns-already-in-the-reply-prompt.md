# Exclude verbatim turns already in the reply prompt

* Status: proposed

## Context

* Archive search can return a turn that the current reply already includes,
  using candidate slots and prompt capacity for duplicate text.

## Considered Options

* Ask the model to reject duplicates. Still spends search slots on them.
* Exclude matching full turns before ranking. Keeps the candidate slots free.
* Exclude by summary mention or semantic similarity. Can suppress missing facts.

## Decision Outcome

* Exclude identical user-and-assistant pairs present in the actual reply
  history before ranking archive passages.
* Keep turns eligible if only one message or a rolling summary is present.

## Consequences

* Archive search can still recover details lost by context reduction.
