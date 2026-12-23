# Keep recall opt-in pending paired evaluation

* Status: proposed

## Context

* Model-generated commands and evidence selection can add latency or hurt replies.

## Considered Options

* Enable by default. Broad exposure before model compatibility is measured.
* Opt-in flag. Makes recall available for explicit evaluation.
* Keep it internal. Limits evaluation to developers.

## Decision Outcome

* Ship behind `--recall` while the reply quality and latency trade-off is evaluated.

## Consequences

* Model and template compatibility and quality require measurement.

## Links

* [Implementation](../../src/llm_chat/cli.py).
