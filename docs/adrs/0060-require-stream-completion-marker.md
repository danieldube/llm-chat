# Require a server completion marker for streamed replies

* Status: proposed

## Context

An HTTP response can end mid-reply after displaying text. Saving that
exchange as a turn also makes the partial reply available to later prompts.

## Considered Options

* Accept EOF as completion, which can silently save interrupted replies.
* Require `[DONE]` alone, which excludes servers that end with a finish reason.
* Accept either OpenAI-compatible completion marker at the HTTP boundary.

## Decision Outcome

* End the stream on a nonempty `finish_reason` or `[DONE]`. Pass any final
  text delta through and retain the finish reason for continuation handling.
* Keep reading after filtering a stop sequence so the server can confirm
  completion. Treat premature EOF and broken reads as completion errors.
* Treat a confirmed stream with a local stop sequence and a server length
  cutoff as a normal stop so the chat never continues past the sequence.
* Reuse the chat's completion error path before the turn is saved. Keep the
  existing non-streaming fallback for servers that respond with plain JSON.

## Consequences

* A server that sends event-stream data must signal completion. Previously
  saved turns remain available after an interrupted reply.

## Links

* [Issue #3](https://github.com/danieldube/llm-chat/issues/3)
