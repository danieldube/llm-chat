# Favor cuts that leave room for subsequent turns

* Status: proposed

## Context

* In a local replay, choosing a short eligible prefix left the prompt above the
  configured threshold and triggered another reduction on the next turn.

## Considered Options

* Let the model choose without a preference. Rejected because small cuts can
  incur repeated foreground inference while saving little room.
* Always take the longest eligible prefix. Rejected because the model would
  lose the ability to preserve valuable exact wording.

## Decision Outcome

* Tell the model to favor the last offered cut and choose an earlier one when
  retaining exact wording matters to an unfinished task or the current scene.

## Consequences

* The model keeps its retention decision. Exact fit and savings checks still
  determine whether chat applies it.

## Links

* [Selection prompt](../../src/llm_chat/context.py)
