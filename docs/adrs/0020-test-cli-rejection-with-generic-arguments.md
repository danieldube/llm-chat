# Test CLI Rejection with Generic Arguments

* Status: proposed

## Context

* Retiring story mode leaves interactive chat as the sole workflow.
* Invalid commands and options should fail before chat starts.

## Decision Outcome

* Use a made-up command and option in the [CLI tests](../../tests/test_cli.py).
  Assert the usage error and verify that the chat workflow never starts.
* Include the former `chat` prefix to catch restoration of its special handling.

## Consequences

* Test cases stay relevant as supported commands and options change.
* The [usage guide](../../README.md#usage) records the CLI upgrade impact.

## Links

* [ADR 0019](0019-retire-story-mode.md) defines the CLI changes.
