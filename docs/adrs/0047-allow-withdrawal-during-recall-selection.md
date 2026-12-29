# Allow withdrawal during recall selection

* Status: proposed

## Context

* The model could keep candidate recalls, but a follow-up search could not
  revise an earlier keep decision during the same reply.

## Considered Options

* Keep every accepted excerpt for the rest of the reply.
* Require the model to repeat the complete selection after each search.
* Add explicit withdrawal for previously kept turn IDs.

## Decision Outcome

* A follow-up selection may include a `drop` list for previously kept IDs.
* Apply withdrawals before admitting new candidates. Report accepted
  withdrawals in the verbose recall summary.

## Consequences

* The model can revise evidence as it learns more without another request
  solely to confirm the final selection.
