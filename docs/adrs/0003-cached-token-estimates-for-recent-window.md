# Cached Token Estimates For Recent-Window Selection

* Status: accepted
* Date: 2026-06-27

## Context and Problem Statement

`llm-chat` performs exact prompt token counting by calling llama.cpp tokenization endpoints.

Recent-window selection previously re-counted progressively larger prompt variants while walking backward through history. This was correct but slow in long chats, especially against remote servers, because each selection pass repeated expensive tokenization work.

## Considered Options

* Cache estimates and reconcile with exact counts.
* Count each successive candidate prompt exactly.

## Decision Outcome

Recent-window selection now uses a two-phase approach:

1. Fast estimate phase using a local per-message token estimate cache.
2. Exact reconciliation phase that validates and adjusts the chosen boundary with exact prompt counts.

The cache stores per-message token estimates keyed by message role/content and is scoped to the active chat session.

Correctness guarantees remain unchanged:

- Final selected history is validated with exact prompt token counts.
- Fit of the required conversation context is unchanged (`system prompt + character profile + rolling summary + configured recent messages`).
- The program still fails fast with actionable errors when required context does not fit.

### Positive Consequences

- Context-assembly latency no longer grows as quickly with long histories.
- Repeated selection passes in the same session avoid re-counting unchanged messages.

### Negative Consequences

- A small in-memory cache is maintained per session.
- Near the budget boundary, exact validation still performs additional token counts to preserve correctness.

## Links

* The original deciders were lost.
