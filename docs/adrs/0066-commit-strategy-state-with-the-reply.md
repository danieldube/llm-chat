# Commit strategy state with the reply

* Status: proposed

## Context

* Strategy influences future replies and must track the accepted conversation
  through fallbacks, regeneration, and chat changes.

## Considered Options

* Save every successful plan, including plans for replies the user never sees.
* Commit strategy changes with the guided reply that used them.

## Decision Outcome

* Save the active strategy pair and its pre-turn snapshot in the existing
  atomic saved-chat write. Older saves start with an empty pair.
* Preserve the active pair on a direct fallback. Regeneration starts from
  the pre-turn pair and restores the original state if replacement fails.
* Restore the pair on reopen or switch and clear it on reset or new chat.
* Keep the pair outside the rolling summary and legacy strategy memory.

## Consequences

* A single bounded checkpoint supports regeneration across restarts.
* A failed planning turn leaves the next review to reconcile the old goals
  with the latest exchange.

See the [strategy lifecycle](../strategy-lifecycle.md).
