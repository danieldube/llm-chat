# Instruct the model to search for missing past details

* Status: proposed

## Context

* The model can answer from a guess when an earlier detail is missing.
* Roleplay instructions can require a reply format on every completion.

## Considered Options

* Leave recall discretionary with a short command description.
* Automatically look up earlier details on detected reminder requests.
* Give the model an explicit rule for reminder requests and command formatting.

## Decision Outcome

* Tell the model to search before answering an explicit reminder when the
  detail is absent and to emit the command before applying the reply format.

## Consequences

* The model still decides whether it already has enough information.
* The verbose summary reports whether the instruction was sent.

## Links

* [Recall prompt](../../src/llm_chat/recall.py).
