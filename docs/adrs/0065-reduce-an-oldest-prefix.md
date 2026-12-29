# Reduce an oldest prefix into one rolling summary

* Status: proposed

## Context

* The current prompt builder and saved chats represent older history with one rolling summary.

## Considered Options

* Allow arbitrary interior ranges. Rejected because that would require ordered segments and a
  different prompt projection.
* Always replace the entire eligible prefix. Rejected because the model could not retain older
  messages verbatim.

## Decision Outcome

* Let the model choose where an eligible oldest prefix ends. Include the prior rolling summary
  in the replacement.

## Consequences

* The retained messages remain contiguous and the saved transcript stays in order.

## Links

* [Reduction strategies](../../src/llm_chat/context.py)
