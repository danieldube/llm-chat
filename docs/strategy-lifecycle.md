# Strategy lifecycle

On each user turn, the default private planner reviews the saved long-term
goal and short-term step together. The chart shows the order of the decisions
within that review. The proposed pair guides the reply when relevant.

```mermaid
stateDiagram-v2
    direction TB
    state "Saved goal and next step" as Saved
    state "Review the long-term goal" as Goal
    state "Review the existing next step" as Step
    state "Choose a step for the new goal" as Replace
    state "Strategy pair ready for the reply" as Proposed
    state "Direct reply" as Direct

    [*] --> Saved
    Saved --> Goal: New user message
    Goal --> Step: Keep the goal
    Goal --> Replace: Set or revise the goal
    Goal --> Proposed: Withdraw the goal and clear the step
    Step --> Proposed: Keep, revise, or withdraw the step
    Replace --> Proposed: Set a fresh step or clear it
    Proposed --> Saved: Accept the guided reply and save the proposed pair
    Goal --> Direct: Review fails
    Proposed --> Direct: Guided reply fails
    Direct --> Saved: Keep the previous pair
```

The saved chat holds the active pair and the pair from before the latest
reply. Regeneration starts from that earlier pair. Reopening or switching
restores the selected chat's state, and reset clears both snapshots.

See [ADR 0065](adrs/0065-review-two-strategy-horizons-in-one-call.md) for the
planner design and [ADR 0066](adrs/0066-commit-strategy-state-with-the-reply.md)
for persistence.
