# Escape template delimiters in recall excerpts

* Status: proposed

## Context

* Archived turns can contain text resembling chat template markers.

## Considered Options

* Pass ordinary JSON string literals through to the template.
* Remove marker-like text from recalled excerpts.
* Escape common marker openings in JSON and retain the original archive text.

## Decision Outcome

* Encode angle and square bracket openings as JSON Unicode escapes in
  recall prompts. Keep the original text available for search and reports.

## Consequences

* Recalled excerpts retain their quoted content through JSON decoding.

## Links

* [Recall excerpt rendering](../../src/llm_chat/recall.py).
