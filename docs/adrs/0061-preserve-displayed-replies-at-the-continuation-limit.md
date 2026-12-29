# Preserve displayed replies at the continuation limit

* Status: proposed

## Context

A confirmed length cutoff on the eighth continuation can end a chat
and discard the turn after the user has seen the reply.

## Considered Options

* Keep the cutoff error, which loses the displayed turn.
* Raise the limit, which delays the same failure and adds requests.
* Warn and preserve the displayed text when the limit is reached.

## Decision Outcome

* Keep the eight-continuation limit. When the last segment contains text
  and confirms a length cutoff, warn and return the displayed partial reply
  through the normal turn-saving path.
* Keep cutoff handling for buffered guided replies and empty length-limited
  continuations. Keep stream completion validation at the HTTP boundary.

## Consequences

* The saved partial reply is available to later prompts and can be regenerated.
  The warning appears in the terminal. The saved chat format stays the same.

## Links

* [Issue #5](https://github.com/danieldube/llm-chat/issues/5)
