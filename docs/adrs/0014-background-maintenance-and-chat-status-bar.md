# Background Maintenance And A Single Chat Status Bar

* Status: accepted

## Context and Problem Statement

Conversation reduction currently runs while assembling the next visible reply, and
strategy-memory reduction runs at the start of private planning. Both operations add
latency after the user presses Enter even though the llama.cpp slots are idle while the
user is composing the next message. Their progress is also split between transient spinners
and direct `print()` calls, which can interfere with the input prompt.

Chat mode already reserves two distinct llama.cpp slots when private thinking is enabled:
the visible-reply slot and the private-thinking slot. This permits the two maintenance
requests to run concurrently without sending overlapping work to one slot.

## Considered Options

* Prepare maintenance during input and aggregate its status.
* Prepare maintenance synchronously during reply generation.

## Decision Outcome

`ChatSession` owns a two-worker maintenance executor for the lifetime of the interactive
session. Immediately before each input wait it may submit:

- a speculative conversation-summary job pinned to the visible-reply slot; and
- a strategy-memory reduction job pinned to the private-thinking slot.

Jobs receive copies of the retained messages, rolling summary, strategy ledger, and other prompt state.
They return immutable results and never mutate live session state. The main chat thread is
the only state owner. After input returns, it waits only for unfinished work, validates the
result against the captured snapshot, and commits applicable results before reply planning.

Conversation reduction is speculative because the next user text is not known yet. It
prepares the exact summary for the next-turn keep window by retaining `keep_recent - 1`
current messages. After the user message is appended, the prepared result plus that new message
equals the existing strict `messages[-keep_recent:]` contract. The result is committed only
when the real token-budget policy requests reduction; otherwise it is discarded. A
synchronous reduction remains as a correctness fallback when no matching prepared result
exists (including `keep_recent == 0`).

Strategy-memory reduction does not depend on the next user message and is committed at the same
main-thread barrier. `ThinkingPlanner` retains its synchronous reduction path as a fallback.

A session-scoped `ChatStatusBar` is the only sink for transient chat status. It aggregates
independent activities (for example context reduction and strategy-memory reduction), uses a
reserved line below an active TTY prompt, and serializes escape-sequence writes with a lock.
Non-TTY output remains free of transient status text. Visible conversation output and
errors continue to use their existing output paths.

State-changing commands (`/reset`, `/newchat`, `/switch`, `/summarize`, and regeneration)
discard snapshot work before mutation. Session shutdown waits for running jobs before slot
reservations are released.

The design was reviewed against the following failure modes:

- **Lost or duplicated messages:** snapshot validation and a single commit owner prevent stale
  results from replacing newer history.
- **Incorrect keep window:** speculative conversation reduction retains one fewer existing
  message so the submitted user message restores exactly the configured keep count.
- **Slot contention:** the two concurrent request types use distinct reserved slot IDs; the
  next visible reply starts only after the maintenance barrier.
- **Partial failure:** worker exceptions are observed on the main thread. Existing
  `ChatCliError` diagnostics are preserved, and synchronous fallback remains available when
  no background result was prepared.
- **Unsafe command races:** commands that replace or reinterpret history drain and discard
  pending work before changing state.
- **Terminal corruption:** only `ChatStatusBar` emits transient status, and it owns prompt
  lifecycle plus synchronized redraws.
- **Resource leakage:** executor shutdown is in the session's `finally` path and completes
  before workflow-level slot release.

The main trade-off is speculative conversation-summary work that can be discarded when the
next request remains below the reduction threshold. This spends otherwise idle local-model
capacity to remove user-visible latency without weakening the token-budget policy.

### Positive Consequences

Users can type while context reduction and strategy-memory reduction run and see one coherent status line.
Completed work is reused, and redirected sessions have no transient ANSI status.

### Negative Consequences

Fast typists may briefly wait at the maintenance barrier.

## Links

* The original date and deciders were lost.
