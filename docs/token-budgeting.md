# Token budgeting

Every model request shares a context window between its prompt and its output.
The client counts the prompt as rendered by the server's active chat template,
including message formatting. The basic calculation is:

```text
available output = context limit − rendered prompt tokens − reserved tokens
granted output   = max(0, min(requested output, available output))
```

Each workflow decides how much output it needs to start, what to do when a
prompt is too large, and whether to continue after a response.

## Interactive chat

The hard limit is the smaller of the resolved `--context-max-tokens` and the
server's per-slot window. The client calculates the reduction threshold by
multiplying that limit by `--context-reduction-threshold-ratio`, rounding down,
and using a minimum of one token.

Before accepting input, chat counts the system prompt, character profile,
rolling summary, and configured number of recent messages. Startup stops
with a configuration error if this leaves zero output tokens.

```mermaid
stateDiagram-v2
    state "Count the base prompt" as Count
    state "Summarize older messages" as Reduce
    state "Check selected history" as Check
    state "Budget the final request" as Admit
    state "Generate reply" as Generate
    state "Reject turn and return to input" as Reject
    state "Stop with a generation error" as ReplyError

    [*] --> Count: Message submitted
    Count --> Check: Use current history
    Count --> Reduce: Reduction due and older messages available
    Reduce --> Check: Use proposed summary and recent messages
    Reduce --> Reject: Summary fails
    Check --> Reject: No output room
    Check --> Admit: Output room available
    Admit --> Admit: Guided prompt too large, retry direct
    Admit --> Generate: Grant at least one token
    Admit --> ReplyError: Direct request cannot fit
```

- The base prompt includes the live history with the newly submitted message,
  the rolling summary, and any retrieved memories added to the system message.
- Chat triggers reduction when the base prompt exceeds the threshold or
  reaches the hard limit. If reduction is unnecessary or every live message
  is in the keep window, chat checks the current history as-is.
- Reduction combines the prior rolling summary with all messages outside the
  most recent `--context-keep-recent-messages` messages. With a keep count of
  zero, all live messages are eligible. The summary request uses the general
  `max_tokens` and must fit its own prompt and output. Some model failures,
  such as an empty summary response, use a local fallback summary. Chat
  adopts the full summary only if the resulting prompt leaves room for output.
- An invalid summary or a selected prompt with no output room rejects the new
  turn and leaves the prior transcript intact. The `/summarize` command
  requests reduction independently of the threshold.
- The final check includes any private guidance. If the guided prompt has no
  output room, chat retries with a direct prompt. Each request can generate
  up to `max_tokens` from `generation_params.json`, capped at the remaining
  context space.

For example, with a 3,000-token hard limit and a ratio of 0.85, a base prompt
of 2,600 tokens triggers reduction if there are eligible older messages.
If there are none, and the final prompt also counts 2,600 tokens, the request
can still generate up to 400 tokens. At 3,000 prompt tokens, there is no room
for output.

### When a chat reply runs out of output tokens

```mermaid
stateDiagram-v2
    state "Check how the reply segment ended" as Segment
    state "Budget a continuation" as Count
    state "Try reducing older history" as Reduce
    state "Generate next segment" as Continue
    state "Return assembled reply" as Done
    state "Save partial reply or fall back to direct generation" as NoRoom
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
includes the reply so far, and recovery uses the hard limit regardless of the
reduction threshold. If recovery cannot fit the continuation, chat marks an
already displayed reply as incomplete and saves it. A buffered guided reply
can fall back to a direct reply on failure. Completed guided replies go
through format validation before they are shown or saved.

The required-state rules come from [ADR 0001](adrs/0001-required-context-must-fit.md)
and [ADR 0002](adrs/0002-summary-not-token-capped.md). ADR 0001 describes a
fatal fit error. The current CLI exits on a startup fit error and returns to
input after rejecting a turn during context preparation. Exact rendered
counts drive admission. The recent-window estimates described in
[ADR 0003](adrs/0003-cached-token-estimates-for-recent-window.md) serve diagnostics
in the current code. Context discovery follows
[ADR 0005](adrs/0005-context-window-auto-discovery-after-server-ready.md).

The current implementation schedules private strategy-memory maintenance
while waiting for input and prepares conversation summaries after submission.
[ADR 0014](adrs/0014-background-maintenance-and-chat-status-bar.md) also describes
speculative conversation summarization. Guided reply format fallback follows
[ADR 0017](adrs/0017-guided-reply-format-failures-fall-back-to-direct-generation.md).

## Story mode

The initial prompt includes the full setting and facts. Story mode uses its
context window minus `--story-reserved-tokens` and the rendered prompt.
The first count supplies length guidance for the prompt. A second count with
that guidance sets the generation budget.

```mermaid
stateDiagram-v2
    state "Budget the initial prompt" as Budget
    state "Report a context error" as Error
    state "Stream a story segment" as Stream
    state "Check whether to continue" as Usage
    state "Budget a continuation" as Recount
    state "Finish with streamed text" as Finish

    [*] --> Budget
    Budget --> Stream: Initial output budget fits
    Budget --> Error: Initial output budget cannot fit
    Stream --> Usage
    Usage --> Finish: Continuation criteria unmet
    Usage --> Recount: Early normal stop and another pass allowed
    Recount --> Stream: Output room remains
    Recount --> Finish: No output room remains
```

Both initial counts require one token of output room by default. With
`--story-max-tokens`, the full requested amount must fit. An early normal
stop means `stop`, `eos`, or `eos_token` below the usage target from
`--story-min-usage-ratio`. `--story-max-continuations` can limit the number
of passes. Continuations subtract the token count of the story so far from
the initial generation budget and cap the result at the space left after
the continuation prompt and reserve. Story mode warns if it finishes below
target without a length cutoff. [ADR 0007](adrs/0007-one-shot-story-generation-uses-remaining-context.md)
and [ADR 0009](adrs/0009-story-mode-uses-budget-aware-prompting-and-continuations.md).

## Private thinking

Each private stage attempt uses the dedicated slot's context window and its
own cumulative output cap. The request grant is the smallest of the stage's
per-request target, its remaining allowance, and the space left in context.
The rendered prompt can use at most 55% of the slot, rounded down.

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
can trim optional history again. Strategy memory has its own 15% slot ceiling
and uses the same bounded attempt rules when summarized. The initial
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
