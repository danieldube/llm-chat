# Keep existing context reduction triggers and generation settings

* Status: proposed

## Context

* Changing thresholds alongside the strategy would obscure the effect of model-driven
  selection.

## Considered Options

* Adopt the paper's sample thresholds. Rejected because the values were not tuned for this CLI.
* Run planning inference on every turn. Rejected because ordinary append-only turns would pay
  extra latency.

## Decision Outcome

* Keep the existing threshold, manual trigger, generation settings, and startup preflight. Ask
  for a proposal when reduction is due.

## Consequences

* Ordinary turns below the threshold skip control inference.

## Links

* [Token budgeting](../token-budgeting.md)
