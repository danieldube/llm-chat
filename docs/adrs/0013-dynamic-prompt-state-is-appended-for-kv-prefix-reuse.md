# Dynamic Prompt State Is Appended For KV Prefix Reuse

## Context and Problem Statement

llama.cpp can reuse cached prompt prefixes when their rendered content stays stable.

## Considered Options

* Keep stable prompt content first and append changing state.
* Other options considered were lost.

## Decision Outcome

Chat keeps system prompt, character profile, and retrieved character facts first, then reduced conversation and latest
user input, with private guidance directly after that user input. Thinking puts strategy
summary and ledger after conversation context. Earlier guidance is deliberately excluded
from visible history. This llama.cpp KV-prefix ordering is distinct from ADR 0003's
token-estimate cache; retrieved character facts remain in its established system placement.

## Links

* The original status, date, and deciders were lost.
