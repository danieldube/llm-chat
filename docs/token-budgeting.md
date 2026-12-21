# Token budgeting

See the [domain language glossary](domain-language.md) for definitions used in
these workflow rules.

Every model request shares a context window between its prompt and its output.
The client counts the prompt as rendered by the server's active chat template,
including message formatting. Calculate output room and the output grant as follows.

```text
output room  = context limit − rendered prompt tokens − output reserve
output grant = max(0, min(requested output, output room))
```

Each workflow decides how much output it needs to start, what to do when a
prompt is too large, and whether to continue after a response.

## Interactive chat

The context limit is the smaller of the resolved `--context-max-tokens` and the
server's per-slot context window. The client calculates the reduction threshold by
multiplying that limit by `--context-reduction-threshold-ratio`, rounding down,
and using a minimum of one token.

Before accepting input, chat counts the rendered prompt for the required
conversation context. It includes the system prompt, character profile, rolling
summary, and configured recent messages. Startup fails with a configuration
error if the required context leaves less than one token of output room.

```mermaid
stateDiagram-v2
    state "Count the base prompt" as Count
    state "Summarize older messages" as Reduce
    state "Check conversation context" as Check
    state "Compute the output grant" as Admit
    state "Generate reply" as Generate
    state "Reject turn and return to input" as Reject
    state "Stop with a generation error" as ReplyError

    [*] --> Count: Message submitted
    Count --> Check: Use current messages
    Count --> Reduce: Reduction due and older messages available
    Reduce --> Reject: Summary request cannot fit or hits length cutoff
    Reduce --> Check: Model summary and recent messages
    Reduce --> Fallback: Request error or unusable response without cutoff
    Fallback --> Check: Local summary and recent messages
    Check --> Reject: No output room
    Check --> Admit: Output room available
    Admit --> Admit: Guided prompt too large, try a direct reply
    Admit --> Generate: Grant at least one token
    Admit --> ReplyError: Direct request cannot fit
```

- The base prompt includes the current conversation messages, including the
  newly submitted user message, the rolling summary, and the system message
  with any selected character facts.
- Chat triggers reduction when the base prompt exceeds the reduction threshold or
  reaches the context limit. If reduction is unnecessary or there are no older
  messages to summarize, chat checks the current messages as-is.
- The CLI requires a positive integer for `--context-keep-recent-messages`.
  Reduction preserves that many recent messages and combines the older messages
  with the prior rolling summary.
- The rolling summary request needs at least one token of output room. Its output
  grant is the general `max_tokens` capped by the summary prompt's remaining
  output room. For example, with 100 tokens left and `max_tokens=512`, the
  request can generate up to 100 tokens. If the server reports
  `finish_reason="length"`, chat rejects the summary even if it contains text.
- A request error, a parsing error, or empty content without a length cutoff
  triggers a local fallback summary. Chat combines the prior rolling summary
  with potentially shortened excerpts of older messages. Either kind of summary
  replaces those older messages if the resulting conversation prompt fits.
- If the summary request cannot be admitted, the summary hits a length cutoff,
  or the conversation prompt leaves no output room, chat rejects the turn and
  preserves the prior retained messages and rolling summary. The `/summarize`
  command bypasses the threshold and follows the same fallback and fit rules.
- The final check includes any private guidance. If the guided prompt has no
  output room, chat retries with a direct prompt. Each request can generate
  up to `max_tokens` from `generation_params.json`, capped by output room.

For example, with a 3,000-token context limit and a ratio of 0.85, a base prompt
of 2,600 tokens triggers reduction if there are eligible older messages.
If there are none, and the final prompt also counts 2,600 tokens, the request
can still generate up to 400 tokens. At 3,000 prompt tokens, no output room
remains.

### When a chat reply runs out of output tokens

```mermaid
stateDiagram-v2
    state "Check how the reply segment ended" as Segment
    state "Budget a continuation" as Count
    state "Try summarizing older messages" as Reduce
    state "Generate next segment" as Continue
    state "Return assembled reply" as Done
    state "Save partial reply or fall back to a direct reply" as NoRoom
    state "Raise a cutoff error" as Cutoff

    [*] --> Segment
    Segment --> Count: Length cutoff, can try again
    Segment --> Done: No length cutoff
    Segment --> Cutoff: Length cutoff, cannot try again
    Count --> Reduce: No output room
    Count --> Continue: Output room available
    Reduce --> Continue: Recount confirms room
    Reduce --> NoRoom: Reduction unavailable or insufficient
    Continue --> Segment: Append any text
```

Chat can make up to eight continuations after `finish_reason="length"`.
A length cutoff after the last allowed continuation, or an empty continuation
segment with a length cutoff, raises a cutoff error. The continuation prompt
includes the reply so far, and recovery uses the context limit regardless of the
reduction threshold. If recovery cannot fit the continuation, chat marks an
already displayed reply as incomplete and saves it. A buffered guided reply
can fall back to a direct reply on failure. Completed guided replies go
through format validation before they are shown or saved.

The rules for required conversation context come from
[ADR 0001](adrs/0001-required-context-must-fit.md) and [ADR 0002](adrs/0002-summary-not-token-capped.md). ADR 0001 describes a
fatal fit error. The current CLI exits on a startup fit error and returns to
input after rejecting a turn during context preparation. Exact rendered
counts drive admission. The recent-message estimates described in
[ADR 0003](adrs/0003-cached-token-estimates-for-recent-window.md) serve diagnostics
in the current code. Context discovery follows
[ADR 0005](adrs/0005-context-window-auto-discovery-after-server-ready.md).

The current implementation schedules strategy-memory reduction
while waiting for input and prepares rolling summary updates after the user
submits a message.
[ADR 0014](adrs/0014-background-maintenance-and-chat-status-bar.md) also describes
speculative conversation summarization. Guided reply format fallback follows
[ADR 0017](adrs/0017-guided-reply-format-failures-fall-back-to-direct-generation.md).

## Story mode

The initial prompt includes the full setting and story facts. Story mode
computes output room by subtracting the rendered prompt's token count and the
output reserve (`--story-reserved-tokens`) from its context limit.
The first count supplies length guidance for the prompt. A second count with
that guidance sets the story budget.

```mermaid
stateDiagram-v2
    state "Budget the initial prompt" as Budget
    state "Report a context error" as Error
    state "Stream a story segment" as Stream
    state "Check whether to continue" as Usage
    state "Budget a continuation" as Recount
    state "Finish with streamed text" as Finish

    [*] --> Budget
    Budget --> Stream: Initial output grant meets the minimum
    Budget --> Error: Initial output grant is too small
    Stream --> Usage
    Usage --> Finish: Continuation criteria unmet
    Usage --> Recount: Normal stop below usage target and another continuation allowed
    Recount --> Stream: Output room remains
    Recount --> Finish: No output room remains
```

Both initial counts require one token of output room by default. With
`--story-max-tokens`, the full requested amount must fit. A normal stop
(`stop`, `eos`, or `eos_token`) can trigger a continuation when the story is below
the usage target from `--story-min-usage-ratio`. `--story-max-continuations` can
limit the number of continuations. Each continuation subtracts the story's token
count so far from the initial story budget and caps the result at the new
request's output room. Story mode warns if it finishes below the usage target
without a length cutoff. [ADR 0007](adrs/0007-one-shot-story-generation-uses-remaining-context.md)
and [ADR 0009](adrs/0009-story-mode-uses-budget-aware-prompting-and-continuations.md).

## Private thinking

Each stage attempt uses the dedicated slot's context window and has its own
attempt cap. The output grant is the smallest of the stage's request target,
the remaining attempt allowance, and output room. The prompt ceiling is 55%
of the slot's context window, rounded down.

```mermaid
stateDiagram-v2
    state "Fit prompt and compute grant" as Fit
    state "Request one segment" as Request
    state "Charge the full grant" as Charge
    state "Return completed output" as Done
    state "Fail attempt or reject output" as Failed

    [*] --> Fit: Start with full stage allowance
    Fit --> Request: Prompt and minimum output fit
    Fit --> Failed: Budget check fails
    Request --> Done: Nonblank stop
    Request --> Failed: Blank stop or request failure
    Request --> Charge: Length cutoff
    Charge --> Fit: Text added and both limits allow another segment
    Charge --> Failed: Empty segment or limit exhausted
```

Before the first foreground stage, the planner projects the final stage's
prompt to check capacity and drops optional history as needed. Each request
can trim optional history again. The strategy-memory ceiling is 15% of the slot's
context window, rounded down. Strategy-memory reduction uses the same bounded attempt rules. The initial
minimum depends on the stage. A continuation needs one output token and includes
the partial stage output in its prompt. Each attempt can make one initial
request and up to two continuations. On a length cutoff, both the cumulative
allowance and the segment limit must allow another request. A nonblank
`stop` completes the attempt even on the last segment. A blank stop
invalidates earlier partial output. A foreground plan can repair completed
invalid output once with a fresh allowance for the failed stage. Budget
and request failures bypass repair. See the
[stage limits](../README.md#private-thinking) and the current policy in
[ADR 0018](adrs/0018-bound-private-planning-and-fall-back-to-direct-replies.md).
