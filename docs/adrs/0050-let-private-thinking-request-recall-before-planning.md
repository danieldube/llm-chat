# Let private thinking request recall before planning

* Status: proposed

## Context

* Planning first and revising after recall repeats strategy work.

## Considered Options

* Revise the strategy after recall. Adds a planning phase after evidence arrives.
* Run a separate recall decision before planning. Adds a request on every eligible turn.
* Offer recall in the candidate request. Reuse candidates when no lookup is requested.

## Decision Outcome

* Allow the first private candidate response to request recall instead of
  proposing strategies. Resolve the lookup before generating candidates.
* Keep admitted evidence in the required planning context and the visible reply.
* With private thinking disabled, let the initial visible reply request recall.

## Consequences

* Turns with no search use the existing candidate, comparison, and
  condensation sequence. Recall turns add the lookup before candidate generation.

## Links

* Supersedes [ADR 0049](0049-revise-private-strategy-after-recall.md).
