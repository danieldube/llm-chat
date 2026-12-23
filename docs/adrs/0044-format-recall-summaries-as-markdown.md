# Format recall summaries as Markdown

* Status: proposed

## Context

* Python string representations in reports show escaped line breaks and
  mix control commands with discarded dialogue.

## Considered Options

* Retain a raw transcript. Useful for byte-level debugging but hard to scan.
* Write structured JSON. Easy to process but preserves escaped strings.
* Use Markdown sections and verbatim text blocks. Keeps the report readable.

## Decision Outcome

* Use separate Markdown sections for the model's commands, retrieved excerpts,
  and excerpts in each answer prompt. Preserve original line breaks.
* Show the leading search command without discarded prose.

## Consequences

* Reports document recall activity without duplicating unrelated model output.

## Links

* [Recall summary](../../src/llm_chat/recall.py).
