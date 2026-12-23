# Rank recall with local semantic and lexical matching

* Status: proposed

## Context

* Search must find both paraphrases and exact terms in the active saved chat.

## Considered Options

* Dense only. Good at paraphrases but can miss unusual names.
* Hybrid. Adds exact terms from passages and tags to local similarity.
* Tag-first. Depends on the right tag being present on the turn.

## Decision Outcome

* Combine passage similarity, lexical overlap, and tag overlap in one score.

## Consequences

* An exact scan suits the initial per-chat workload. Measure before adding indexes.

## Links

* [Implementation](../../src/llm_chat/recall.py).
