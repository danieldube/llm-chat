# Provision the embedding model on first use

* Status: proposed

## Context

* Recall runs by default, including on installations with an empty model cache.

## Considered Options

* Manual cache provisioning. Requires a separate step before recall works.
* Bundle the model files. Adds model weight files to every installation.
* Load from cache or download when needed. Keeps the package small.

## Decision Outcome

* Let FastEmbed use its cache or download the pinned embedding model when needed.
* Preserve FastEmbed's offline mode for pre-provisioned deployments.

## Consequences

* The first indexing operation may need network access for model files.
* Failed model setup leaves archive operations queued and retries on relaunch.

## Links

* Refines provisioning in [ADR 0030](0030-compute-recall-embeddings-with-fastembed.md).
* [Embedding setup](../../src/llm_chat/recall.py).
