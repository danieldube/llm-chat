# Cap chat context by the reused server slot

* Status: proposed

## Context

* A reused server may have a smaller per-slot context window than `--ctx-size`.
* Direct chat with an explicit size could budget more tokens than that slot holds.

## Considered Options

* Trust the explicit size and rely on the server to handle oversized requests.
* Discover the per-slot window and use the existing chat context limit.

## Decision Outcome

* Query `/props` after readiness on reused servers in both chat modes.
* Cap the configured chat context limit at the reported per-slot window.
* Fall back to the explicit `--ctx-size` when discovery fails, preserving compatibility
  with servers that lack usable metadata.

## Consequences

* The rendered prompt and output grant share a limit bounded by the reported capacity.
* With the fallback, the user supplies a size that fits the server slot.

## Links

* Extends [ADR 0005](0005-context-window-auto-discovery-after-server-ready.md).
