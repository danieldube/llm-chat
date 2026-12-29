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
* [0022 - Parse recall using a leading command marker](0022-parse-recall-using-a-leading-command-marker.md)
* [0023 - Append recall to the stable reply prompt](0023-append-recall-to-the-stable-reply-prompt.md)
* [0024 - Cap recall at three searches per reply](0024-cap-recall-at-three-searches-per-reply.md)
* [0025 - Admit recall against the rendered prompt budget](0025-admit-recall-against-the-rendered-prompt-budget.md)
* [0026 - Commit pending archive operations with saved chats](0026-commit-pending-archive-operations-with-saved-chats.md)
* [0027 - Rank recall with local semantic and lexical matching](0027-rank-recall-with-local-semantic-and-lexical-matching.md)
* [0028 - Keep recall opt-in pending paired evaluation](0028-keep-recall-opt-in-pending-paired-evaluation.md)
* [0029 - Use embedded LanceDB for the turn archive](0029-use-embedded-lancedb-for-the-turn-archive.md)
* [0030 - Compute recall embeddings with FastEmbed](0030-compute-recall-embeddings-with-fastembed.md)
* [0031 - Scope recall reset to an archive generation](0031-scope-recall-reset-to-an-archive-generation.md)
* [0032 - Evaluate recall with paired replay](0032-evaluate-recall-with-paired-replay.md)
* [0033 - Enable recall for every interactive chat](0033-enable-recall-for-every-interactive-chat.md) (supersedes 0028)
* [0034 - Provision the embedding model on first use](0034-provision-the-embedding-model-on-first-use.md) (refines 0030)
* [0035 - Report recall per turn in verbose mode](0035-report-recall-per-turn-in-verbose-mode.md)
* [0036 - Prepare recall embeddings during chat startup](0036-prepare-recall-embeddings-during-chat-startup.md) (supersedes 0034)
* [0037 - Write one recall summary file per reply attempt](0037-write-one-recall-summary-file-per-reply-attempt.md) (supersedes the output destination in 0035)
* [0038 - Name recall summaries by turn ID](0038-name-recall-summaries-by-turn-id.md) (supersedes 0037)
* [0039 - Instruct the model to search for missing past details](0039-instruct-the-model-to-search-for-missing-past-details.md)
* [0040 - Retry an answer without the search instruction](0040-retry-an-answer-without-the-search-instruction.md)
* [0041 - Snapshot the final reply request](0041-snapshot-the-final-reply-request.md)
* [0042 - Parse only the leading recall command line](0042-parse-only-the-leading-recall-command-line.md) (refines 0022)
* [0043 - Write numbered recall summaries in the generated directory](0043-write-numbered-recall-summaries-in-the-generated-directory.md) (supersedes the directory layout in 0038)
* [0044 - Format recall summaries as Markdown](0044-format-recall-summaries-as-markdown.md)
* [0045 - Keep the recall command example near the reply](0045-keep-the-recall-command-example-near-the-reply.md) (refines 0023 and 0039)
* [0046 - Exclude verbatim turns already in the reply prompt](0046-exclude-verbatim-turns-already-in-the-reply-prompt.md)
* [0047 - Allow withdrawal during recall selection](0047-allow-withdrawal-during-recall-selection.md)
* [0048 - Use one evidence block in the final answer prompt](0048-use-one-evidence-block-in-the-final-answer-prompt.md) (supersedes 0040)
* [0049 - Revise private strategy after recall](0049-revise-private-strategy-after-recall.md)
* [0050 - Let private thinking request recall before planning](0050-let-private-thinking-request-recall-before-planning.md) (supersedes 0049)
* [0051 - Escape template delimiters in recall excerpts](0051-escape-template-delimiters-in-recall-excerpts.md)
* [0052 - Reopen turn archives after switching chats](0052-reopen-turn-archives-after-switching-chats.md)
* [0053 - Isolate embedding model load failures](0053-isolate-embedding-model-load-failures.md)
* [0054 - Fall back when recall prompts cannot render](0054-fall-back-when-recall-prompts-cannot-render.md)
* [0055 - Retry a recall command once after selection](0055-retry-a-recall-command-once.md)
* [0056 - Load recall dependencies during preparation](0056-load-recall-dependencies-during-preparation.md)
* [0057 - Explain corrections in recalled turns](0057-explain-corrections-in-recalled-turns.md)
* [0058 - Check each ordinary retry segment for recall commands](0058-check-each-ordinary-retry-segment.md)
* [0059 - Check answer continuations after recall selection](0059-check-answer-continuations-after-recall-selection.md)
* [0060 - Default to model-driven context reduction](0060-default-model-driven-context-reduction.md)
* [0061 - Select legacy reduction with a CLI switch](0061-legacy-context-reduction-switch.md)
* [0062 - Compose context reduction at startup](0062-compose-context-reduction-at-startup.md)
* [0063 - Provide a typed context reduction proposal](0063-typed-context-reduction-proposals.md)
* [0064 - Share the context reduction proposal path](0064-share-context-reduction-proposals.md)
* [0065 - Reduce an oldest prefix into one rolling summary](0065-reduce-an-oldest-prefix.md)
* [0066 - Protect complete turns during model-driven reduction](0066-protect-complete-turns-during-model-reduction.md)
* [0067 - Keep existing context reduction triggers and generation settings](0067-keep-context-reduction-triggers.md)
* [0068 - Bound the context reduction control request](0068-bound-the-reduction-control-request.md)
* [0069 - Admit context reduction by rendered token count](0069-admit-rendered-context-reduction.md)
* [0070 - Render model-driven summaries as historical data](0070-render-model-summary-as-history.md)
* [0071 - Bound fallback for model-driven reduction](0071-fallback-for-model-context-reduction.md)
* [0072 - Separate the transcript from retained messages](0072-separate-transcript-from-retained-messages.md)
* [0073 - Reference saved messages by sequence](0073-reference-saved-messages-by-sequence.md)
* [0074 - Version saved-chat JSON](0074-version-saved-chat-json.md)
* [0075 - Commit transcript and context together](0075-commit-saved-chat-context-atomically.md)
* [0076 - Persist completed turns and accepted partial replies](0076-persist-completed-turns-and-partial-replies.md)
* [0077 - Replace a regenerated reply in place](0077-replace-a-reply-in-the-saved-transcript.md)
* [0078 - Reset and switch both chat views](0078-reset-and-switch-both-chat-views.md)
* [0079 - Remove temporary saved-chat files after a failed write](0079-clean-up-failed-saved-chat-writes.md)
* [0080 - Use a structured reduction completion on the chat slot](0080-use-a-structured-reduction-completion.md)
* [0081 - Preserve direct session construction compatibility](0081-preserve-direct-session-construction.md)
* [0082 - Limit summary sources to the selected prefix](0082-limit-summary-sources-to-selected-prefix.md)
* [0083 - Favor cuts that leave room for subsequent turns](0083-favor-cuts-with-meaningful-savings.md)
* [0084 - Commit recall with saved chat context](0084-commit-recall-with-saved-chat-context.md)
