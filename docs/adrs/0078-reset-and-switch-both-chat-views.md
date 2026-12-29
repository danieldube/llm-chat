# Reset and switch both chat views

* Status: proposed

## Context

* Archives and retained messages can otherwise survive a reset or leak into a different saved
  chat.

## Considered Options

* Reset only the prompt projection. Rejected because the old transcript would still be shown
  after reset.
* Keep the old archive in memory through a chat switch. Rejected because its source IDs and
  messages belong to the previous chat.

## Decision Outcome

* Reset both views together. Load both from the destination saved chat when switching, under
  its existing lock.

## Consequences

* The chosen reduction strategy stays with the invocation.

## Links

* [Chat commands](../../src/llm_chat/chat.py)
