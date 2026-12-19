# Private Thinking Preserves a Quality Reserve

* Status: superseded by [ADR 0018](0018-bound-private-planning-and-fall-back-to-direct-replies.md)
* Date: 2026-08-13

## Context and Problem Statement

ADR 0015 reserved a minimum completion for each private-planning stage. Large prompts could
still leave too little free capacity for reliable strategy generation. The private planner
has its own transient context, so it can trim optional history while the visible reply
preserves its required context.

## Considered Options

* Reserve prompt and output capacity for private stages.
* Retain all planning history until hard context exhaustion: rejected because it protects against
  overflow but not degraded planning quality.
* Keep a fixed number of recent planner messages: rejected because message length varies too much
  for a count-only policy to reserve reliable capacity.
* Apply the planner trim to visible reply context: rejected because the visible reply must retain
  the chat required-context contract.

## Decision Outcome

The private planner caps rendered prompts at 55% of the per-slot context window. Before
projecting the foreground plan, it prepares strategy memory. It summarizes older strategy ledger
entries with the prior strategy summary and keeps the newest entries. If the rendered strategy memory still exceeds
15% of the slot, it compresses the whole result once and verifies the new size. Each memory
request fits its own prompt and can trim optional conversation history to make room.

The planner then projects the condensation prompt using the prepared memory, all three stage
tasks, and one first-request allowance each for candidate generation and comparison. It drops
the oldest optional history as needed. Each actual request is measured with the active chat
template and can trim history again to meet both the prompt ceiling and its minimum output
reservation. The foreground plan keeps the latest message, the leading conversation summary
when supplied, and the stage inputs required for the request.

Each stage attempt and each memory summarization has its own cumulative output cap and can
make up to three requests. The default cap is three times the per-request target, which is 256
tokens for candidates, comparison, and memory, and 96 for condensation. An explicit
`--thinking-max-tokens` lowers the cap when it is below the default. The first request reserves
128 tokens for candidates, comparison, or memory, and 48 for condensation. Continuations
reserve at least one token. The grant for any request is bounded by the stage target, the
remaining allowance, and the available context. On a length cutoff, the full grant counts
toward the cap. A confirmed stop with usable output ends the attempt.

A foreground plan shares one format repair for completed invalid output. The repair retries
only the failed stage with a fresh cap and keeps accepted upstream answers. Memory
summarization has no format repair.

If foreground planning fails, chat makes a direct visible reply and preserves the visible
history, rolling conversation summary, and required-context contract from ADR 0001.
Failed background strategy-memory maintenance skips the update.

### Positive Consequences

- Strategy stages have substantial answer capacity even when chat history is long.
- The final stage is budgeted before earlier private requests consume its capacity.
- Strategy-memory growth cannot gradually crowd out current-turn planning.
- Capacity failures remain isolated to optional private thinking.

### Negative Consequences

- The planner can see less history than the visible reply, so it may lose older, non-summarized
  nuance on a turn.
- The 55% and 15% values are policy constants; changing them requires a code and ADR update.
- Pathological prompts can still bypass planning rather than risking a low-quality request.

## Links

* Supplements [ADR 0011](0011-chat-replies-use-private-strategy-planning.md) and
  [ADR 0012](0012-private-thinking-uses-a-dedicated-llama-slot.md).
* Supersedes [ADR 0015](0015-private-thinking-reserves-stage-output-capacity.md).
* The original deciders were lost.
