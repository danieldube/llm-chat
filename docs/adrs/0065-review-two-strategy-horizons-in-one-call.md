# Review two strategy horizons in one call

* Status: proposed

## Context

* A ledger of prior guidance leaves the character's active objective implicit.
* The existing private planner uses three foreground requests on ordinary turns.

## Considered Options

* Extend the three-stage planner with explicit objectives.
* Review both objectives together on the private slot.
* Generate the strategy update and visible reply in a single completion.

## Decision Outcome

* Review the long-term objective and short-term strategy together on the
  existing private slot. Keep recall in the initial request and allow one
  bounded format repair. Accept JSON with or without a single Markdown fence.
* Store explicit decisions to keep, set, or clear each strategy. Changing
  the long-term objective requires an explicit short-term decision.
* Pass the accepted pair and brief turn guidance to the visible reply.
  Preserve required conversation context and the visible output reserve.
* Keep the three-stage planner available through `--legacy-thinking`
  for paired evaluation and rollback.

## Consequences

* Ordinary turns use one private review. More ambiguous turns may benefit
  from the candidate comparison that the legacy planner provides.
