# Protect complete turns during model-driven reduction

* Status: proposed

## Context

* A cut between a user message and reply can change the meaning of the retained conversation.

## Considered Options

* Cut purely by message count in both modes. Rejected because the new strategy could split a
  user message from its reply.
* Replace the recent-message setting with a turn-count setting. Rejected because that would
  change existing configurations.

## Decision Outcome

* Cut before the next user message after a reply. Preserve at least the configured recent
  messages and the active turn.

## Consequences

* The fixed-window strategy retains its message-based rule. Internal fixed-window reduction can
  retain zero messages.

## Links

* [Eligible cut points](../../src/llm_chat/context.py)
