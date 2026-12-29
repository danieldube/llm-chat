# Compute recall embeddings with FastEmbed

* Status: proposed

## Context

* Search vectors must be independent of the model generating chat replies.

## Considered Options

* FastEmbed on CPU. Uses a separately provisioned local ONNX model.
* Chat-server embeddings. Ties embedding availability to the server setup.
* Sentence Transformers. Supports local models with a larger runtime stack.

## Decision Outcome

* Pin the English BGE-small model in FastEmbed. Cache its files during setup
  and record the embedding version alongside the original turn text.

## Consequences

* The initial embedding model is tuned for English.

## Links

* [Implementation](../../src/llm_chat/recall.py).
