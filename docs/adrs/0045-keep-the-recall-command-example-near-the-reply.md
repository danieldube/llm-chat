# Keep the recall command example near the reply

* Status: proposed

## Context

* The recall offer was verbose. The local smoke-test model skipped recall
  when the entire instruction moved to the leading system message.

## Considered Options

* Keep the full instruction after conversation state. Preserves recall but repeats prose.
* Put the complete command contract in the leading system message. Too easy for the test model to miss.
* Declare recall in the leading system message and keep a short example in the offer.

## Decision Outcome

* Declare availability in the leading system message of recall-eligible replies.
* Keep the command example and its trigger in the first request's suffix.
* Use the roleplay system message for requests that cannot execute recall.

## Consequences

* Eligible turns share the declaration in their cached prefix.
* The command remains independent of the character's roleplay assets.

## Links

* Refines [ADR 0023](0023-append-recall-to-the-stable-reply-prompt.md) and
  [ADR 0039](0039-instruct-the-model-to-search-for-missing-past-details.md).
