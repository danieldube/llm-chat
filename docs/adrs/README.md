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
* [0022 - Default to model-driven context reduction](0022-default-model-driven-context-reduction.md)
* [0023 - Select legacy reduction with a CLI switch](0023-legacy-context-reduction-switch.md)
* [0024 - Compose context reduction at startup](0024-compose-context-reduction-at-startup.md)
* [0025 - Provide a typed context reduction proposal](0025-typed-context-reduction-proposals.md)
* [0026 - Share the context reduction proposal path](0026-share-context-reduction-proposals.md)
* [0027 - Reduce an oldest prefix into one rolling summary](0027-reduce-an-oldest-prefix.md)
* [0028 - Protect complete turns during model-driven reduction](0028-protect-complete-turns-during-model-reduction.md)
* [0029 - Keep existing context reduction triggers and generation settings](0029-keep-context-reduction-triggers.md)
* [0030 - Bound the context reduction control request](0030-bound-the-reduction-control-request.md)
* [0031 - Admit context reduction by rendered token count](0031-admit-rendered-context-reduction.md)
* [0032 - Render model-driven summaries as historical data](0032-render-model-summary-as-history.md)
* [0033 - Bound fallback for model-driven reduction](0033-fallback-for-model-context-reduction.md)
* [0034 - Separate the transcript from retained messages](0034-separate-transcript-from-retained-messages.md)
* [0035 - Reference saved messages by sequence](0035-reference-saved-messages-by-sequence.md)
* [0036 - Version saved-chat JSON](0036-version-saved-chat-json.md)
* [0037 - Commit transcript and context together](0037-commit-saved-chat-context-atomically.md)
* [0038 - Persist completed turns and accepted partial replies](0038-persist-completed-turns-and-partial-replies.md)
* [0039 - Replace a regenerated reply in place](0039-replace-a-reply-in-the-saved-transcript.md)
* [0040 - Reset and switch both chat views](0040-reset-and-switch-both-chat-views.md)
* [0041 - Remove temporary saved-chat files after a failed write](0041-clean-up-failed-saved-chat-writes.md)
* [0042 - Use a structured reduction completion on the chat slot](0042-use-a-structured-reduction-completion.md)
* [0043 - Preserve direct session construction compatibility](0043-preserve-direct-session-construction.md)
* [0044 - Limit summary sources to the selected prefix](0044-limit-summary-sources-to-selected-prefix.md)
* [0045 - Favor cuts that leave room for subsequent turns](0045-favor-cuts-with-meaningful-savings.md)
