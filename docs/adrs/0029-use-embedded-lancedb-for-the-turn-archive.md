# Use embedded LanceDB for the turn archive

* Status: proposed

## Context

* Recall needs a local NoSQL store with text, metadata, and vectors.

## Considered Options

* LanceDB Embedded. Stores typed turn documents in-process on local disk.
* Qdrant server. Offers indexing and filters with another process to operate.
* File-backed documents. Simple writes but requires custom querying and indexing.

## Decision Outcome

* Use one embedded LanceDB archive per saved chat under its existing lock.

## Consequences

* The archive requires optional native dependencies.

## Links

* [Implementation](../../src/llm_chat/recall.py).
