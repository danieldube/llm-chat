# Scope recall reset to an archive generation

* Status: proposed

## Context

* A reset must take effect even if archive cleanup fails or is deferred.

## Considered Options

* Delete first. Reset depends on the archive being available.
* Advance a generation. Excludes old turns immediately and allows cleanup later.
* Write individual tombstones. Requires listing old turns before filtering.

## Decision Outcome

* Advance the generation in the saved-chat snapshot and queue removal of
  old records. Filter every search by the current generation.

## Consequences

* Physical storage can retain old LanceDB versions after logical deletion.

## Links

* [Implementation](../../src/llm_chat/recall.py).
