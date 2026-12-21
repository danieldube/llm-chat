# Shared Runtime and Completion Engine for Multiple Workflows

* Status: accepted

## Context and Problem Statement

`llm-chat` originally had one primary workflow: an interactive character chat. Startup orchestration, llama.cpp server reuse, HTTP client creation, token counting, slot reservation, prompt assembly, streaming output, and chat history behavior were tightly connected through the CLI and `ChatSession`.

The application now supports a second workflow: non-interactive one-shot story generation. Story generation needs the same llama.cpp runtime integration as chat, but it must not inherit chat-specific behavior such as saved chats, chat locks, rolling summaries, slash commands, or context reduction.

## Considered Options

* Share runtime and completion layers across separate workflows.
* Other options considered were lost.

## Decision Outcome

Introduce shared runtime and completion layers while keeping chat and story behavior separate:

- `llm_chat.runtime.LlmRuntime` is the shared bundle produced after server startup/discovery. It contains server options, server status, managed client, token counter, slot reservation, selected slot id, detected per-slot context window, and resolved chat context limit.
- `llm_chat.completion.CompletionEngine` centralizes OpenAI-compatible chat-completion payload options, stop-sequence filtering, non-stream fallback parsing, and completion metadata.
- `llm_chat.chat.ChatSession` coordinates interactive character chat, while `llm_chat.chat_services.ChatPersistenceService` handles history/rendering and `llm_chat.chat_services.ChatConversationService` handles character fact retrieval, rolling summaries, context reduction, and reply generation. ADR 0010 later supersedes this ownership split.
- `llm_chat.story.StoryGenerator` is responsible for one-shot story generation: complete prompt assembly, full-context generation budget calculation, generation, and output writing.
- `llm_chat.cli.run()` dispatches between the default chat mode and story mode. The existing no-subcommand invocation remains chat mode for compatibility; `llm-chat story ...` runs one-shot generation.

### Positive Consequences

- Story mode reuses the same server lifecycle, client, token counting, slot reservation, and error architecture as chat.
- Chat-only state cannot leak into story generation by default.
- Completion behavior such as stop-sequence filtering is implemented once and reused by both workflows.
- New workflows can be added later without forcing them through `ChatSession`.

### Negative Consequences

- The CLI has more orchestration paths.
- `ChatSession` now acts as a thin coordinator, but chat-specific streaming UI still lives alongside the session wiring for terminal behavior stability.

This negative consequence describes the original implementation. ADR 0010 later
consolidates chat orchestration back into `ChatSession`; the shared `LlmRuntime` and
`CompletionEngine` decisions remain in force.

Existing tests cover:

- existing interactive chat behavior and context reduction;
- story asset loading;
- one-shot story prompt construction without character fact retrieval or retained chat messages;
- full-context story budget calculation;
- artificial end-to-end story CLI generation using fake server/client/token-counter dependencies.

## Links

* Chat orchestration ownership superseded by [ADR 0010](0010-chat-orchestration-remains-cohesive.md).
* The original date and deciders were lost.
