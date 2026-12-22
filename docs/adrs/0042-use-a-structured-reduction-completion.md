# Use a structured reduction completion on the chat slot

* Status: proposed

## Context

* The model needs to select a cut point and supply a summary through the existing llama.cpp
  integration.

## Considered Options

* Use native tool calls. Rejected because they would require template-specific tool support and
  a tool loop.
* Use unconstrained prose with a delimiter. Rejected because parsing and validating free-form
  control output would be less reliable.

## Decision Outcome

* Use a schema-constrained JSON completion on the chat slot.
* Validate the returned fields and allowed source ID in the client.

## Consequences

* Context reduction works without a foreground tool loop or a separate slot.
* A server or model that cannot produce a valid proposal can use the fixed-window fallback.

## Links

* [Structured control completion](../../src/llm_chat/context.py)
