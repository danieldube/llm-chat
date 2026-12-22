# Remove optional character fact retrieval

* Status: accepted

## Context

* Optional character fact retrieval added a separate Markdown asset, SQLite
  index, and prompt budget for a feature we no longer intend to develop.

## Decision Outcome

* Remove retrieval, indexing, the bundled asset, and the CLI options. Let the
  argument parser report obsolete options as unrecognized arguments.
* Drop the pytest development dependency and configuration. The maintained
  test command and CI use the standard library's `unittest` runner.
* Use the combined system prompt and character profile for every chat request.
  Keep the existing prompt ordering for the rolling summary, messages, and
  private guidance.
* Leave existing local fact files and indexes on disk so users can keep their
  data. Saved chats require no migration because they never stored the index.

## Links

* Supersedes only the character fact retrieval portions of
  [ADR 0006](0006-shared-runtime-and-completion-engine.md),
  [ADR 0010](0010-chat-orchestration-remains-cohesive.md), and
  [ADR 0013](0013-dynamic-prompt-state-is-appended-for-kv-prefix-reuse.md).
* [CLI composition](../../src/llm_chat/cli.py) and
  [chat prompt assembly](../../src/llm_chat/chat.py).
