"""Context reduction helpers for long-running chats."""

from __future__ import annotations

from typing import Any

from llm_chat.memory import estimate_tokens

DEFAULT_REDUCTION_PROMPT = """Summarize the conversation history for future context.

Keep only information that may matter later:
- user preferences
- character relationship changes
- decisions
- facts introduced
- unresolved topics
- emotional tone
- promises or commitments
- important events

Do not include irrelevant small talk.
Do not invent facts.
Preserve names, relationships, and concrete details.

Existing summary:
{old_summary}

New conversation turns:
{old_turns}

Return an updated summary in this format:

# Conversation Summary
- ...

# Open Threads
- ...

# Stable Facts
- ...
"""


class ContextReducer:
    """Reduce chat context to a bounded recent window plus rolling summary."""

    def __init__(
        self,
        turns_to_keep: int,
        reduction_prompt: str = DEFAULT_REDUCTION_PROMPT,
        summary_source_window_messages: int | None = None,
    ) -> None:
        if turns_to_keep < 0:
            raise ValueError(f"turns_to_keep must be >= 0, got {turns_to_keep}")
        if summary_source_window_messages is not None and summary_source_window_messages <= 0:
            raise ValueError(
                "summary_source_window_messages must be > 0 when provided, "
                f"got {summary_source_window_messages}"
            )
        self._turns_to_keep = turns_to_keep
        self._reduction_prompt = reduction_prompt
        self._summary_source_window_messages = summary_source_window_messages

    def reduce(
        self,
        system_prompt: str,
        character_profile: str,
        conversation_summary: str,
        chat_history: list[dict[str, str]],
        llm_context: Any,
    ) -> tuple[str, list[dict[str, str]]]:
        """Return updated summary and reduced history when context overflows."""
        history = list(chat_history)
        if len(history) <= self._turns_to_keep:
            return conversation_summary, history

        if isinstance(llm_context, int) and llm_context > 0:
            token_cost = self._estimate_context_tokens(
                system_prompt=system_prompt,
                character_profile=character_profile,
                conversation_summary=conversation_summary,
                chat_history=history,
            )
            if token_cost <= llm_context:
                return conversation_summary, history

        older_turns, recent_turns = self._split_history(history)
        summary_source_turns = self._select_summary_source_turns(older_turns)
        prompt = self._assemble_reduction_prompt(conversation_summary, summary_source_turns)

        summarized = self._summarize_with_context(prompt, llm_context)
        if not summarized:
            summarized = self._fallback_summary(conversation_summary, summary_source_turns)

        return summarized.strip(), recent_turns

    def _split_history(
        self, history: list[dict[str, str]]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        if self._turns_to_keep <= 0:
            return history, []
        return history[: -self._turns_to_keep], history[-self._turns_to_keep :]

    def _select_summary_source_turns(
        self, older_turns: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Limit summarization source to a bounded tail window when configured."""
        if self._summary_source_window_messages is None:
            return older_turns
        return older_turns[-self._summary_source_window_messages :]

    def _estimate_context_tokens(
        self,
        *,
        system_prompt: str,
        character_profile: str,
        conversation_summary: str,
        chat_history: list[dict[str, str]],
    ) -> int:
        base = estimate_tokens(system_prompt) + estimate_tokens(character_profile)
        summary_tokens = estimate_tokens(conversation_summary)
        message_tokens = sum(
            estimate_tokens(message.get("role", ""))
            + estimate_tokens(message.get("content", ""))
            + 4
            for message in chat_history
        )
        return base + summary_tokens + message_tokens

    def _assemble_reduction_prompt(self, old_summary: str, old_turns: list[dict[str, str]]) -> str:
        rendered_turns = self._render_turns(old_turns)
        return self._reduction_prompt.format(
            old_summary=old_summary.strip() or "(none)",
            old_turns=rendered_turns or "(none)",
        )

    def _render_turns(self, turns: list[dict[str, str]]) -> str:
        lines: list[str] = []
        for message in turns:
            role = message.get("role", "unknown")
            speaker = (
                "User" if role == "user" else "Assistant" if role == "assistant" else role.title()
            )
            content = " ".join(message.get("content", "").split())
            if not content:
                continue
            lines.append(f"- {speaker}: {content}")
        return "\n".join(lines)

    def _summarize_with_context(self, prompt: str, llm_context: Any) -> str:
        summarizer = (
            llm_context if callable(llm_context) else getattr(llm_context, "summarize", None)
        )
        if not callable(summarizer):
            return ""
        result = summarizer(prompt)
        return str(result).strip() if result is not None else ""

    def _fallback_summary(self, old_summary: str, old_turns: list[dict[str, str]]) -> str:
        lines = ["# Conversation Summary"]
        if old_summary.strip():
            lines.append(f"- Previous summary: {' '.join(old_summary.split())}")
        for turn in old_turns:
            role = turn.get("role", "unknown")
            speaker = (
                "User" if role == "user" else "Assistant" if role == "assistant" else role.title()
            )
            content = self._truncate_text(turn.get("content", "").strip(), 40)
            if content:
                lines.append(f"- {speaker}: {content}")

        lines.extend(
            [
                "",
                "# Open Threads",
                "- (none explicitly tracked)",
                "",
                "# Stable Facts",
                "- (none explicitly tracked)",
            ]
        )
        return "\n".join(lines)

    def _truncate_text(self, text: str, token_budget: int) -> str:
        if not text:
            return ""
        if estimate_tokens(text) <= token_budget:
            return text

        words = text.split()
        kept_words: list[str] = []
        for word in words:
            candidate = " ".join([*kept_words, word])
            if estimate_tokens(candidate) > token_budget:
                break
            kept_words.append(word)
        if kept_words:
            return f"{' '.join(kept_words)} ..."
        return text[: max(1, token_budget * 4)]
