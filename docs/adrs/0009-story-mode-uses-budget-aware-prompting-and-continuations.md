# Story Mode Uses Budget-Aware Prompting and Continuations

* Status: accepted

## Context and Problem Statement

Story mode already computes the available generation budget from the live context window (ADR 0007), but some models still stop early before using most of that budget.

In practice this causes short outputs and frequent warnings like:

```text
warning: story generation ended before using most of the available context window
```

Asking users to manually re-run is unreliable and adds friction.

## Considered Options

* Guide story length and continue after eligible early stops.
* Keep manual retry only: rejected because repeated retries are noisy and inconsistent.
* Raise warning threshold without continuations: rejected because it does not improve output length.
* Enforce fixed max continuation count by default: rejected in favor of unlimited default so long as stop conditions are met and budget remains.

## Decision Outcome

Story mode now applies three coordinated policies to improve context usage:

1. Budget-aware length contract in the prompt:
   - Build a provisional story budget.
   - Rebuild the user prompt with explicit minimum length guidance derived from that budget.

2. Automatic continuation passes when the model stops early:
   - If output remains below the story usage target and `finish_reason` indicates a normal stop (`stop`, `eos`, `eos_token`), issue continuation requests.
   - Continuation prompts include the generated draft and require direct continuation without recap/restart.
   - Each continuation recomputes prompt cost and uses only the output room that remains within the story budget.

3. Underuse warning after continuation attempts:
   - If output still underuses target budget and did not end due to token limit (`length`), print a warning and re-run hint.

Configuration changes:

- `--story-min-usage-ratio` controls expected budget usage before warning (default `0.8`).
- `--story-max-continuations` optionally caps continuation passes.
- Default continuation cap is unlimited when `--story-max-continuations` is not set.

### Positive Consequences

- Story mode more often uses available context without user retries.
- Early normal stops are handled automatically in-process.
- Users can tune aggressiveness with `--story-min-usage-ratio` and `--story-max-continuations`.

### Negative Consequences

- Continuations increase total request count and latency.
- Continuation prompts can introduce stylistic drift for some models.
- Unlimited default continuation requires careful continuation stop checks to avoid runaway loops.

## Links

* The original date and deciders were lost.
