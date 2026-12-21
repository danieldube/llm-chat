# Guided Reply Format Failures Fall Back To Direct Generation

* Status: accepted

## Context and Problem Statement

Private thinking is an optional quality enhancement. After a successful plan, the visible
reply is buffered and checked for the roleplay `Action`/`Response` structure. Previously, a
second malformed visible reply raised a terminal error. This made an optional planner path
less reliable than direct chat and contradicted ADR 0016's isolation of private-thinking
failures from the visible conversation.

The former regular-expression check was also sensitive to a single blank-line layout while
allowing repeated labels and much of the commentary it was intended to prevent.

## Considered Options

* Validate structure, repair once, and fall back to direct generation.
* Keep the earlier format check and fail after the second malformed reply.

## Decision Outcome

Guided replies use a structural check: one non-empty, single-line `Action:` field followed by
one non-empty `Response:` field, with one or more line breaks permitted between them. Repeated
`Action:` or `Response:` labels and explicit rule/format commentary are rejected. The check
does not try to infer prose quality or rigidly count sentences; those remain character-prompt
responsibilities.

The first malformed guided reply receives one repair request built from the clean conversation
context, without the rejected assistant text. Its temperature is capped at 0.2 to favor format
compliance. If that response is still malformed, chat discards the private strategy for this
turn and performs ordinary direct generation using the original visible context. The malformed
text and private guidance are never rendered or persisted in retained messages or the strategy ledger.
When verbose diagnostics are enabled, rejected initial and repair outputs are recorded together
in a `guided-reply-*.md` artifact.

### Positive Consequences

Chat remains available when a local model does not follow the guided format. Small harmless
whitespace variations no longer cause a retry, while obvious duplicated structure and
meta-commentary remain blocked.

### Negative Consequences

Direct fallback may be less strategically polished for that
turn, but it respects the optional nature of private thinking and leaves subsequent turns free
to attempt planning again.

## Links

* The original date and deciders were lost.
