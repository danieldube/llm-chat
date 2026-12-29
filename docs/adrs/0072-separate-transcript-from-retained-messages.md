# Separate the transcript from retained messages

* Status: proposed

## Context

* A saved chat needs its original messages for display after the prompt has been reduced.

## Considered Options

* Keep using retained messages as the transcript. Rejected because reductions would remove
  originals from the terminal and disk.
* Store separate copies of every retained message on disk. Rejected because references can
  recover the prompt view from the same transcript.

## Decision Outcome

* Keep the summarized prefix separately from retained messages. Render both for the transcript
  and use only retained messages and the rolling summary for prompting.

## Consequences

* Both strategies preserve the same transcript and use the same storage rules.

## Links

* [Saved transcript repository](../../src/llm_chat/history.py)
