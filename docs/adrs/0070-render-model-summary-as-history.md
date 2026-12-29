# Render model-driven summaries as historical data

* Status: proposed

## Context

* The rolling summary describes earlier messages and may reproduce user wording.

## Considered Options

* Inject the new summary as a system message. Rejected because historical wording would have
  the same role as current instructions.
* Use a dedicated memory role. Rejected because it would require new chat-template support.

## Decision Outcome

* Let each strategy render the rolling summary with its retained messages. In model-driven
  reduction, label and quote the summary as historical data in a user message. Merge it with
  the first retained user message when possible.

## Consequences

* The system prompt and character profile keep their existing authority. The legacy strategy
  retains its summary representation.

## Links

* [Prompt history rendering](../../src/llm_chat/context.py)
