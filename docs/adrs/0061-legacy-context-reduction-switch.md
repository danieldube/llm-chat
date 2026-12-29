# Select legacy reduction with a CLI switch

* Status: proposed

## Context

* Users need to reopen the same saved chat and compare strategies or return to fixed-window
  reduction.

## Considered Options

* Save the choice per chat. Rejected because an invocation should be able to compare policies
  on the same saved state.
* Expose a general strategy registry. Rejected because two supported choices need only one
  compatibility switch.

## Decision Outcome

* Use `--legacy-context-reduction` for the process. Strategy selection is invocation
  configuration.

## Consequences

* The saved-chat format works with either strategy.

## Links

* [CLI options](../../src/llm_chat/cli.py)
