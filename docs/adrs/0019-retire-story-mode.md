# Retire Story Mode

* Status: accepted

## Context

Story mode is no longer a product direction. It adds a CLI path, assets, and
generation policies that interactive chat does not use.

## Decision Outcome

* Start interactive chat directly. Remove the `chat` prefix because there is
  only one workflow.
* Remove the story command, options, source, assets, and active documentation.
* Keep the runtime and completion helpers used by chat. Reuse the completion
  engine's stop-sequence filter in the chat streaming loop.

## Consequences

* The former `chat` and `story` invocations are no longer supported. Scripts
  that start interactive chat must drop the `chat` prefix.
* The superseded records retain the former story budgeting and streaming policies.

## Links

* Supersedes [ADR 0007](0007-one-shot-story-generation-uses-remaining-context.md),
  [ADR 0008](0008-story-mode-streams-to-terminal.md), and
  [ADR 0009](0009-story-mode-uses-budget-aware-prompting-and-continuations.md).
* Supersedes the story-specific parts of [ADR 0006](0006-shared-runtime-and-completion-engine.md)
  and [ADR 0010](0010-chat-orchestration-remains-cohesive.md).
