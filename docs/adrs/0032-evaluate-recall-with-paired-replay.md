# Evaluate recall with paired replay

* Status: proposed

## Context

* Retrieval accuracy alone cannot establish that model-selected recall improves replies.

## Considered Options

* Retrieval benchmark. Measures candidate quality without model behavior.
* Paired replay. Holds the saved-chat prompts constant across variants.
* Live opt-in trial. Captures usage with less control over comparisons.

## Decision Outcome

* Compare summary only, automatic inclusion, and model selection on the same
  cases. Track accuracy, unnecessary calls, latency, and prompt token reuse.

## Consequences

* A replay set needs representative chats and an answer rubric.

## Links

* [Implementation](../../src/llm_chat/chat.py).
