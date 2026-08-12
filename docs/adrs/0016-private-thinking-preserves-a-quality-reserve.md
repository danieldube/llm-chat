# ADR 0016: Private Thinking Preserves a Quality Reserve

- Status: Accepted
- Date: 2026-08-13
- Supersedes: [ADR 0015](0015-private-thinking-reserves-stage-output-capacity.md)
- Supplements: [ADR 0011](0011-chat-replies-use-private-strategy-planning.md) and
  [ADR 0012](0012-private-thinking-uses-a-dedicated-llama-slot.md)

## Context

ADR 0015 reserved a useful minimum completion for each private-planning stage. That prevents
hard context-window overflow but still permits large prompts to leave too little free capacity
for reliable strategy generation. Its prohibition on planner-side history trimming also conflicts
with the fact that planning is optional: the visible reply and its required context are separate
from the planner's transient working context.

## Decision

The private planner may use at most 55% of its per-slot context window for a prompt, preserving
at least 45% as a quality reserve for reasoning and completion. Before candidate generation, it
projects the largest append-only request: base planner context, the final condensation task, and
the candidate and comparison output targets. It removes oldest planning-history messages until
that projection fits, always retaining the latest message.

Private strategy memory is limited to 15% of the same slot. When it exceeds that limit, the
planner re-condenses it to unresolved constraints and anti-repetition guidance. Within a planning
transaction, strategy-memory reduction first uses the planning-sized history, then the resulting
context is projected again.

ADR 0015's stage-specific targets and minimum completion reservations remain in force. Every
actual request, including strategy-memory maintenance and continuations, is counted with the
active chat template and checked against the 55% prompt ceiling as well as its hard output
reservation.

If a request cannot meet these limits, private thinking is skipped for that turn and chat makes a
direct visible reply. It does not alter the visible chat history, rolling conversation summary, or
the required-context contract from ADR 0001.

## Consequences

Positive:

- Strategy stages have substantial answer capacity even when chat history is long.
- The final stage is budgeted before earlier private requests consume its capacity.
- Strategy-memory growth cannot gradually crowd out current-turn planning.
- Capacity failures remain isolated to optional private thinking.

Negative:

- The planner can see less history than the visible reply, so it may lose older, non-summarized
  nuance on a turn.
- The 55% and 15% values are policy constants; changing them requires a code and ADR update.
- Pathological prompts can still bypass planning rather than risking a low-quality request.

## Alternatives Considered

- Retain all planning history until hard context exhaustion: rejected because it protects against
  overflow but not degraded planning quality.
- Keep a fixed number of recent planner messages: rejected because message length varies too much
  for a count-only policy to reserve reliable capacity.
- Apply the planner trim to visible reply context: rejected because the visible reply must retain
  the chat required-context contract.
