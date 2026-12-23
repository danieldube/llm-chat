# Enable recall for every interactive chat

* Status: proposed

## Context

* Interactive chat should provide conversation recall as standard behavior.

## Considered Options

* Opt-in flag. Requires launch-time setup for every session.
* Default with an opt-out flag. Retains a CLI switch for recall.
* Default for every interactive chat. Removes the recall switch.

## Decision Outcome

* Construct the recall archive for every interactive chat.
* Install recall dependencies as part of the standard package.
* Remove the recall CLI option.

## Consequences

* Opening a saved chat can backfill complete retained turns automatically.

## Links

* Supersedes [ADR 0028](0028-keep-recall-opt-in-pending-paired-evaluation.md).
* [Workflow](../../src/llm_chat/workflows.py).
