# Architecture Decision Records

Use the [domain language glossary](../domain-language.md) for shared terminology.

Use the repository's [MADR template](template.md) for every new ADR. Use the next
numbered filename, list it here, and mark the approved decision accepted before
merging it to `main`.

After this format migration, ADRs accepted on `main` are immutable, including their
status and formatting.
To replace it, add an ADR that links to it under **Links** as **Supersedes**.
Update this index when the replacement is accepted. If historical information
was lost, state that in the replacement.

* [0001 - Required Context Must Fit](0001-required-context-must-fit.md)
* [0002 - Summary Generation Is Not Token-Capped](0002-summary-not-token-capped.md)
* [0003 - Cached Token Estimates for Recent-Window Selection](0003-cached-token-estimates-for-recent-window.md)
* [0004 - Local Default Model Follows Running Server](0004-local-default-model-follows-running-server.md)
* [0005 - Context Window Auto-Discovery After Server Readiness](0005-context-window-auto-discovery-after-server-ready.md)
* [0006 - Shared Runtime and Completion Engine for Multiple Workflows](0006-shared-runtime-and-completion-engine.md)
* [0007 - One-Shot Story Generation Uses Remaining Context Window](0007-one-shot-story-generation-uses-remaining-context.md)
* [0008 - Story Mode Streams Generated Text to the Terminal](0008-story-mode-streams-to-terminal.md)
* [0009 - Story Mode Uses Budget-Aware Prompting and Continuations](0009-story-mode-uses-budget-aware-prompting-and-continuations.md)
* [0010 - Chat Orchestration Remains Cohesive](0010-chat-orchestration-remains-cohesive.md)
* [0011 - Chat Replies Use Private Strategy Planning](0011-chat-replies-use-private-strategy-planning.md) (superseded by 0018)
* [0012 - Private Thinking Uses a Dedicated llama.cpp Slot](0012-private-thinking-uses-a-dedicated-llama-slot.md)
* [0013 - Dynamic Prompt State Is Appended for KV Prefix Reuse](0013-dynamic-prompt-state-is-appended-for-kv-prefix-reuse.md)
* [0014 - Background Maintenance and a Single Chat Status Bar](0014-background-maintenance-and-chat-status-bar.md)
* [0015 - Private Thinking Reserves Stage Output Capacity](0015-private-thinking-reserves-stage-output-capacity.md) (superseded by 0016)
* [0016 - Private Thinking Preserves a Quality Reserve](0016-private-thinking-preserves-a-quality-reserve.md) (superseded by 0018)
* [0017 - Guided Reply Format Failures Fall Back to Direct Generation](0017-guided-reply-format-failures-fall-back-to-direct-generation.md)
* [0018 - Bound Private Planning and Fall Back to Direct Replies](0018-bound-private-planning-and-fall-back-to-direct-replies.md) (supersedes 0011 and 0016)
