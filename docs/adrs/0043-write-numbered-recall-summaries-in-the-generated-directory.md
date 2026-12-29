# Write numbered recall summaries in the generated directory

* Status: proposed

## Context

* Nested recall folders made verbose summaries hard to find beside other
  generated artifacts.

## Considered Options

* Keep the nested archive scope. Avoids collisions with more navigation.
* Use composite names in the main folder. Requires more than the turn ID.
* Use turn-ID names in the main folder. Keeps reports next to context snapshots.

## Decision Outcome

* Write `recall-<turn-id>.md` directly beside the chat debug log.
* Show that directory in the verbose startup banner.

## Consequences

* Reusing a turn number replaces that numbered report. Each report identifies
  its saved chat and archive generation.

## Links

* Supersedes the directory layout in [ADR 0038](0038-name-recall-summaries-by-turn-id.md).
