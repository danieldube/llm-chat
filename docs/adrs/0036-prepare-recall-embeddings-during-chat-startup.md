# Prepare recall embeddings during chat startup

* Status: proposed

## Context

* Downloading embedding weights during a turn can interleave progress
  output with the reply and the input prompt.

## Considered Options

* Prepare on first use and suppress progress. Still delays a turn.
* Require manual provisioning. Adds a setup step for a standard feature.
* Prepare during interactive startup. Completes downloads before the prompt.

## Decision Outcome

* Load or download the embedding model while bootstrapping interactive chat.
* Use the prepared encoder for the session. If preparation fails, keep
  completed turns queued and retry on the next launch.

## Consequences

* A cold cache can delay the first prompt. Listing saved chats does not
  initialize embeddings.

## Links

* Supersedes [ADR 0034](0034-provision-the-embedding-model-on-first-use.md).
* [Interactive startup](../../src/llm_chat/workflows.py).
