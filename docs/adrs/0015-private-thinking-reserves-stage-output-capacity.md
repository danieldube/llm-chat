# Private Thinking Reserves Stage Output Capacity

* Status: superseded by [ADR 0016](0016-private-thinking-preserves-a-quality-reserve.md)
* Date: 2026-08-12

## Context and Problem Statement

Private thinking makes append-only candidate, comparison, and condensation requests on a
dedicated llama.cpp slot. Earlier versions used the visible reply's `max_tokens` value as
the requested output limit for every private stage and accepted any request whose prompt
was smaller than the slot context window.

That policy could consume all capacity before the condensation request. A late stage then
either had no response capacity or was silently reduced to a token count too small to
produce the structured result that the next stage requires. The most common contributor is
the conversation history, not `--thinking-keep-recent-messages`, which controls only the
private strategy ledger.

## Considered Options

* Reserve a minimum output for each private stage.
* Continue using one output limit for all stages: rejected because it wastes capacity on
  structured intermediate outputs and makes the final stage the most likely to fail.
* Permit one-token responses whenever the prompt fits: rejected because a technically valid
  request is not a usable planning response.
* Silently drop conversation messages or strategy memory at the planner boundary: rejected
  because it violates the required-context contract and hides continuity loss.

## Decision Outcome

Each private-thinking stage has a compact output target and a minimum useful output
reservation:

- candidate generation: target 256, minimum 128 tokens;
- comparison: target 256, minimum 128 tokens;
- strategy condensation: target 96, minimum 48 tokens;
- strategy-memory reduction: target 256, minimum 128 tokens.

`--thinking-max-tokens` remains a global ceiling, so it can lower a stage target only when it
still satisfies that stage's useful minimum; it cannot make a stage request larger. Before
sending each request, the planner counts the exact
rendered prompt and requires room for that stage's minimum output. It may reduce the target
to the measured remaining capacity only when the minimum remains available; otherwise it
does not make an unusable request. The planner always uses the detected per-slot server
context window; there is no separate private-thinking context-budget setting.

The diagnostic names the failing stage and distinguishes chat-history reduction from
strategy-ledger reduction. Verbose thinking artifacts record configured, target, minimum,
and effective output limits for every request.

### Positive Consequences

- The condensation stage always has enough room for a useful private instruction.
- Later append-only stages no longer reserve the full visible-reply output allowance.
- Verbose diagnostics record an actionable capacity requirement instead of a late zero-token
  error.
- The planner remains compatible with smaller context windows by reducing a stage only to
  its documented useful minimum.
- A private planning failure is isolated to the planner: the visible reply for that turn falls
  back to direct generation, and the following turn can try private planning again.

### Negative Consequences

- Private planning is intentionally capped below a large `--thinking-max-tokens` setting;
  that option is now an upper bound rather than a per-stage target.
- A pathological combination of roleplay assets, retained chat messages, and strategy memory may
  skip private planning for a turn. The diagnostic artifact identifies the stage and capacity;
  chat context is never silently dropped at the planner boundary.

## Links

* Supplements [ADR 0011](0011-chat-replies-use-private-strategy-planning.md) and
  [ADR 0012](0012-private-thinking-uses-a-dedicated-llama-slot.md).
* The original deciders were lost.
