# Retry an answer without the search instruction

* Status: proposed

## Context

* A live test returned another recall command after selection had finished.

## Considered Options

* Reject the reply attempt. Preserves the protocol but leaves no answer.
* Always remove the search instruction before answering. Shortens the shared prefix.
* Retry once without the search instruction when the model emits another command.

## Decision Outcome

* Preserve the prepared prefix on the first answer attempt. If the model
  emits another command, retry once with the search instruction removed.
* Keep admitted excerpts on the retry when the rendered prompt fits.

## Consequences

* A noncompliant answer adds at most one recovery completion.

## Links

* [Recall reply generation](../../src/llm_chat/chat.py).
