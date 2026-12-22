# Compose context reduction at startup

* Status: proposed

## Context

* The runtime provides a client, a slot, and a token counter after startup.

## Considered Options

* Construct the strategy in ChatSession. Rejected because it would put CLI selection and
  concrete dependency wiring in the interactive loop.
* Construct it before runtime discovery. Rejected because slot and token-counter dependencies
  would be unavailable.

## Decision Outcome

* Select a factory in the CLI and invoke it after runtime discovery. Inject the strategy into
  the chat session.

## Consequences

* The interactive loop uses the injected strategy.

## Links

* [Workflow composition](../../src/llm_chat/workflows.py)
