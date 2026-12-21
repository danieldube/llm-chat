# One-Shot Story Generation Uses Remaining Context Window

* Status: accepted

## Context and Problem Statement

Interactive chat and one-shot story generation have different context-management requirements.

Interactive chat has unbounded user turns over time. It therefore uses a strict required conversation context contract: system prompt, character profile, rolling summary, and the configured recent messages must fit. Older messages may be summarized through `ContextReducer`.

Story generation is different. The user provides a setting and facts, then asks `llm-chat` to generate one complete story. It is not intended to continue an already-written story through later prompts. The setting and facts are required source material and must not be silently truncated, summarized, or omitted.

## Considered Options

* Use the remaining context for the initial story request.
* Reuse chat context reduction: rejected because the full story facts are required input and should not be summarized without explicit user intent.
* Apply `generation_params.json:max_tokens` as the default story length: rejected because it conflicts with the requirement that story mode use the full context window.
* Continue automatically with follow-up prompts: deferred by this decision because continuation requests complicate the one-shot contract and can introduce repetition or drift. ADR 0009 subsequently adopts budget-aware continuations for eligible early normal stops, with explicit stop conditions and optional limits.

## Decision Outcome

Story mode builds its initial request with explicit full-context budgeting:

```text
available story tokens = ctx_size - prompt_tokens - story_reserved_tokens
```

Where:

- `ctx_size` is the configured or discovered llama.cpp context window;
- `prompt_tokens` is counted with the same token counter used for chat-completion prompts, including the generation prompt;
- `story_reserved_tokens` is a small safety margin, configurable with `--story-reserved-tokens`;
- `--story-max-tokens` can cap the generated length, but if omitted story mode uses all available generation tokens.

If the complete story prompt plus reserve cannot leave at least one generation token, story mode raises `ChatCliError` with actionable hints. It does not summarize, truncate, or omit setting/facts automatically.

ADR 0009 later permits controlled continuation requests after the initial response. Each
continuation recomputes prompt cost and remaining generation room; it does not change the
required-source-material or initial-budget decisions in this ADR.

### Positive Consequences

- Story generation honors the user's complete setting and facts.
- Failure is explicit and actionable when the prompt is too large.
- The generated story uses the available context window by default instead of being capped by chat-oriented defaults from `generation_params.json`.
- The policy is simple to reason about and easy to test.

### Negative Consequences

- Very large setting/facts files fail instead of producing a partial story.
- A large context window can produce long responses and slow generation unless the user provides `--story-max-tokens`.

## Links

* Continuation policy amended by [ADR 0009](0009-story-mode-uses-budget-aware-prompting-and-continuations.md).
* The original date and deciders were lost.
