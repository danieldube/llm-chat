# Chat Orchestration Remains Cohesive

* Status: accepted
* Date: 2026-07-23

## Context and Problem Statement

ADR 0006 introduced shared runtime and completion layers so chat and story workflows could
reuse llama.cpp integration without sharing workflow-specific state. Its first chat
orchestration implementation also extracted persistence and conversation services from
`ChatSession`.

That extraction did not establish independent ownership. The services retained a reference
to `ChatSession` and directly read or mutated its private assets, messages, summary, locks,
repositories, counters, and completion helpers. Meanwhile, equivalent implementations
remained in `chat.py` to preserve existing behavior and tests. The result was two copies of
chat logic, extensive cross-object access to private state, and a high risk that fixes would
be applied to only one implementation.

## Considered Options

* Keep interactive orchestration in ChatSession.
* Keep the extracted services and expose all required session state publicly: rejected
  because it would expand the production API without creating independent ownership.
* Keep both implementations during a gradual migration: rejected because duplicated logic
  can diverge and makes it unclear which path defines behavior.
* Introduce a large mutable shared-state data object immediately: rejected because it would
  relocate the same coupling without demonstrating a useful domain boundary.

## Decision Outcome

`llm_chat.chat.ChatSession` is the sole owner of interactive chat orchestration, including:

- rendering retained messages and persisting saved chats;
- chat creation, switching, and lock lifecycle;
- character fact retrieval and prompt augmentation;
- rolling summaries and context reduction;
- interactive streaming, continuation handling, and diagnostics.

The duplicate `llm_chat.chat_services` module is removed. Chat behavior remains cohesive in
`ChatSession` unless a future extraction can transfer complete state ownership behind a
small, explicit interface rather than reaching back into session internals.

This does not supersede the shared layers from ADR 0006:

- `LlmRuntime` remains the runtime bundle shared by chat and story workflows.
- `CompletionEngine` remains the shared completion/payload and stop-sequence abstraction.
- `ChatModeWorkflow` and `StoryModeWorkflow` remain separate application workflows.

### Positive Consequences

- There is one implementation of each interactive chat behavior.
- Lock, message, summary, and persistence state have one clear owner.
- Chat changes no longer require synchronized edits across a service and its session.
- Story mode remains isolated from chat-only state through the workflow and runtime layers.

### Negative Consequences

- `ChatSession` is a large façade with many private helpers and related state fields.
- Some complexity and size lint rules require documented suppressions where forced
  fragmentation would reduce readability.
- A future split requires a real ownership boundary or explicit state object; moving methods
  while retaining unrestricted access to `ChatSession` internals is not sufficient.

## Links

* Supersedes the chat-orchestration ownership split in
  [ADR 0006](0006-shared-runtime-and-completion-engine.md).
* The original deciders were lost.
