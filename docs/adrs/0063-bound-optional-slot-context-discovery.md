# Bound optional slot context discovery during startup

* Status: proposed

## Context

* A reused server may report a smaller per-slot context window than `--ctx-size`.
* With `--ctx-size` set, chat can start using that value if `/props` is unavailable.
* Reusing the generation request timeout can delay this fallback for ten minutes.

## Decision Outcome

* Use a separate HTTP client for the optional `/props` probe on a reused server.
* Cap its request timeout at five seconds, matching the existing startup probes.
  Honor a shorter `--request-timeout` when supplied.
* Keep the explicit `--ctx-size` fallback in both chat modes when the probe fails.

## Consequences

* A stalled optional probe times out promptly even with a long generation timeout.
* A server that responds after the probe times out cannot supply its slot window.

## Links

* Builds on [ADR 0062](0062-cap-chat-context-by-the-reused-server-slot.md).
* [Startup implementation](../../src/llm_chat/cli.py)
