# Isolate embedding model load failures

* Status: proposed

## Context

* FastEmbed can propagate errors from its runtime and cache. ONNX Runtime raises InvalidProtobuf for a corrupt cached model.

## Decision Outcome

* Translate exceptions raised by the embedding model constructor into a ChatCliError. The startup workflow already warns and continues when the model cannot be prepared.

## Consequences

* The saved chat keeps pending turns for indexing on a later startup. The warning retains the underlying error and includes cache recovery guidance.

## Links

* [Implementation](../../src/llm_chat/recall.py)
