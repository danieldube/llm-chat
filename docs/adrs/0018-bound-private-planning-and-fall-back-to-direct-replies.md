# Bound Private Planning and Fall Back to Direct Replies

* Status: accepted

## Context and Problem Statement

Private planning improves strategy selection but can fail on capacity or response
format. ADR 0011 says planning failure ends the turn, while ADR 0016 specifies
direct fallback and leaves some continuation and repair behavior implicit.

## Considered Options

* Bound private planning and fall back to a direct reply.
* Fail the turn when private planning cannot finish.

## Decision Outcome

Bound private planning and fall back to a direct reply so chat remains usable when
an optional plan fails. By default, chat generates three candidates, compares them,
and condenses the selected strategy into private guidance. Chat saves only
compact strategy memory. `--disable-thinking` uses direct replies on every turn.

**Budget.** Each stage attempt, including each strategy-memory summarization, has one initial
request and up to two continuations. Candidates, comparison, and memory use
256-token targets and 128-token initial minima. Condensation uses 96 and 48.
The cap defaults to three times the target. Optional `--thinking-max-tokens` can
only lower it. Chat with planning enabled rejects a supplied value below 128
before probing or launching the server. Each grant is bounded by the stage target,
remaining attempt allowance, and output room. Continuations need at least one token.
Direct planner calls apply the individual stage minimum. Visible reply settings
do not affect private budgets.

**Completion.** Private non-streaming requests check the first choice's finish reason.
A `length` cutoff charges the full grant regardless of usage. Exhausting either
limit fails the attempt immediately and reports both if applicable. With capacity
left, a cutoff with no usable text still fails. Otherwise the next request includes
the assembled partial answer and one continuation instruction. A nonblank `stop`
completes the answer even on the last grant. Assembly preserves line breaks and
adds a space only when neither boundary has whitespace. A blank stop invalidates
the answer, including any earlier partial text. Malformed envelopes, missing or
non-string stop content, and missing, null, or unsupported finish reasons fail the attempt.
Errors include stage and segment details.

**Repair.** A foreground plan shares one repair for completed invalid output.
It retries only the failed stage with a fresh cap and no prior continuation state.
Candidate repair regenerates the candidates. Comparison repair keeps accepted
candidates and adds rejection feedback and any rejected comparison text.
Condensation repair keeps both accepted answers and omits feedback. A second invalid
result ends planning. Budget, context, transport, token-count, and malformed-response
failures bypass repair. Memory summarization has no repair.

**Prompt fit.** Rendered prompts must fit within 55% of per-slot context, rounded
down, and leave the applicable output minimum. Before candidates are requested,
project the condensation prompt with empty answer placeholders and one first-request
allowance each for candidates and comparison. Measure every actual prompt with the
active template and the same flags used for submission, with template thinking disabled.
The projection does not spend the attempt budget. Equality at the limit fits. Drop
oldest optional planning history as needed while preserving
instructions, character context, memory, the latest message, any leading conversation
summary supplied by chat, and required stage inputs. Keep the latest message and any
supplied summary exactly once. Each stage and repair starts with projected history.
Continuations can only shorten the retained history. Template counts can be nonmonotonic,
so keep a measured fit without promising the longest possible suffix. If the required
prompt cannot fit, fail before sending it and report the measured and allowed counts.

**Strategy memory.** Foreground and background share preparation. Summarize older
strategy ledger entries with the prior strategy summary and retain the newest entries. Count nonempty
memory as one rendered system message, including labels and template overhead,
without a generation prompt. If it exceeds 15% of per-slot context, rounded down,
compress the whole result once into a summary with an empty ledger and verify the
fit. Fail if it remains oversized. Count an empty memory placeholder only in the full
prompt. Background scheduling uses ledger length, and the token ceiling is enforced
whenever preparation runs. Each summarization can drop all conversation history while
keeping its planner prefix, memory task, and prior strategy data.

### Positive Consequences

* A failed plan uses direct generation with the original visible context. Failed
  maintenance leaves strategy memory intact, and successful results still require a matching snapshot.

### Negative Consequences

* Optional planning history may shrink, and servers without a supported finish
  reason fall back to direct replies or skip background strategy-memory updates.

## Links

* Supersedes [ADR 0011](0011-chat-replies-use-private-strategy-planning.md) and
  [ADR 0016](0016-private-thinking-preserves-a-quality-reserve.md).
* Builds on [ADR 0001](0001-required-context-must-fit.md),
  [ADR 0012](0012-private-thinking-uses-a-dedicated-llama-slot.md), and
  [ADR 0014](0014-background-maintenance-and-chat-status-bar.md).
