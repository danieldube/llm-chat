# Architecture Decision Records

## When an ADR is required

Each increment must include an ADR for every decision made in that increment
if you answer yes to either question.

* Would you explain the decision to the reviewer of this increment?
* Would you add a code comment to explain why you made the decision?

Use code comments only to explain why. For a decision, put the rationale in
the ADR and reference it by number in the comment, for example `# See ADR 0019`.

Never use a comment to explain what the code does. Rename or restructure
the code until its behavior is clear.

## Writing a new ADR

ADRs 0001–0018 predate these guidelines and do not consistently follow them.
Use the [MADR template](template.md) as your writing example instead.

* Aim for one page (30 lines). Count every Markdown line, including headings,
  metadata, and blank lines.
* Go longer only if cutting more would obscure the decision, its rationale,
  or an important trade-off.
* Use precise, concise wording and the [domain glossary](../domain-language.md).
* Prefer short bullets to paragraphs. Make each point once.
* Link to implementation details. Omit unused sections and template comments.

## Review and acceptance

* Before requesting review, verify that the increment includes every required
  ADR and that relevant code comments reference the correct ADR numbers.
* Use the template for every new ADR. Choose the next numbered filename and
  add it to the index below.
* Before merging to `main`, check the line count, cut unnecessary wording,
  and mark the approved decision as accepted.
* Never edit an accepted ADR on `main`, including its status or formatting.
* To replace a decision, link to it under **Links** as **Supersedes** in the
  new ADR. Note any lost historical information in the replacement.
  Update the index when the replacement is accepted.

## Index

* [0001 - Required Context Must Fit](0001-required-context-must-fit.md)
* [0002 - Summary Generation Is Not Token-Capped](0002-summary-not-token-capped.md)
* [0003 - Cached Token Estimates for Recent-Window Selection](0003-cached-token-estimates-for-recent-window.md)
* [0004 - Local Default Model Follows Running Server](0004-local-default-model-follows-running-server.md)
* [0005 - Context Window Auto-Discovery After Server Readiness](0005-context-window-auto-discovery-after-server-ready.md)
* [0006 - Shared Runtime and Completion Engine for Multiple Workflows](0006-shared-runtime-and-completion-engine.md) (story-specific parts superseded by 0019, character fact retrieval parts by 0021)
* [0007 - One-Shot Story Generation Uses Remaining Context Window](0007-one-shot-story-generation-uses-remaining-context.md) (superseded by 0019)
* [0008 - Story Mode Streams Generated Text to the Terminal](0008-story-mode-streams-to-terminal.md) (superseded by 0019)
* [0009 - Story Mode Uses Budget-Aware Prompting and Continuations](0009-story-mode-uses-budget-aware-prompting-and-continuations.md) (superseded by 0019)
* [0010 - Chat Orchestration Remains Cohesive](0010-chat-orchestration-remains-cohesive.md) (story-specific parts superseded by 0019, character fact retrieval parts by 0021)
* [0011 - Chat Replies Use Private Strategy Planning](0011-chat-replies-use-private-strategy-planning.md) (superseded by 0018)
* [0012 - Private Thinking Uses a Dedicated llama.cpp Slot](0012-private-thinking-uses-a-dedicated-llama-slot.md)
* [0013 - Dynamic Prompt State Is Appended for KV Prefix Reuse](0013-dynamic-prompt-state-is-appended-for-kv-prefix-reuse.md) (character fact retrieval parts superseded by 0021)
* [0014 - Background Maintenance and a Single Chat Status Bar](0014-background-maintenance-and-chat-status-bar.md)
* [0015 - Private Thinking Reserves Stage Output Capacity](0015-private-thinking-reserves-stage-output-capacity.md) (superseded by 0016)
* [0016 - Private Thinking Preserves a Quality Reserve](0016-private-thinking-preserves-a-quality-reserve.md) (superseded by 0018)
* [0017 - Guided Reply Format Failures Fall Back to Direct Generation](0017-guided-reply-format-failures-fall-back-to-direct-generation.md)
* [0018 - Bound Private Planning and Fall Back to Direct Replies](0018-bound-private-planning-and-fall-back-to-direct-replies.md) (supersedes 0011 and 0016)
* [0019 - Retire Story Mode](0019-retire-story-mode.md) (supersedes 0007–0009 and the story-specific parts of 0006 and 0010)
* [0020 - Test CLI Rejection with Generic Arguments](0020-test-cli-rejection-with-generic-arguments.md)
* [0021 - Remove Optional Character Fact Retrieval](0021-remove-optional-character-fact-retrieval.md) (supersedes the character fact retrieval parts of 0006, 0010, and 0013)
