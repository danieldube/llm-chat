"""Context reduction helpers for long-running chats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm_chat.token_counter import TokenCounter

DEFAULT_REDUCTION_PROMPT = """Summarize the conversation history for future context.

Keep only information that may matter later:
- user preferences
- characters emotional state at the end of the history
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

# Characters Emotional State
- ...

# Stable Facts
- ...
"""


@dataclass(frozen=True, slots=True)
class TokenBudgetSnapshot:
    """Measured token state used by budget policy decisions."""

    context_max_tokens: int
    system_and_character_tokens: int
    summary_tokens: int
    history_tokens: int

    def __post_init__(self) -> None:
        if self.context_max_tokens <= 0:
            raise ValueError(
                f"context_max_tokens must be a positive integer, got {self.context_max_tokens}"
            )
        for field_name, value in (
            ("system_and_character_tokens", self.system_and_character_tokens),
            ("summary_tokens", self.summary_tokens),
            ("history_tokens", self.history_tokens),
        ):
            if value < 0:
                raise ValueError(f"{field_name} must be >= 0, got {value}")

    @property
    def total_tokens(self) -> int:
        """Return total prompt-context tokens represented by this snapshot."""
        return self.system_and_character_tokens + self.summary_tokens + self.history_tokens

    @property
    def usage_ratio(self) -> float:
        """Return usage against the model context window (0.0+)."""
        return self.total_tokens / self.context_max_tokens


@dataclass(frozen=True, slots=True)
class TokenBudgetDecision:
    """Result of evaluating a token budget snapshot against policy settings."""

    requires_reduction: bool
    reduction_threshold_ratio: float
    context_max_tokens: int
    threshold_tokens: int
    total_tokens: int
    headroom_tokens: int
    overflow_tokens: int

    @property
    def usage_ratio(self) -> float:
        """Return usage against the configured maximum context window."""
        return self.total_tokens / self.context_max_tokens


class TokenBudgetPolicy:
    """Pure decision policy for context-reduction triggering."""

    def __init__(self, reduction_threshold_ratio: float = 1.0) -> None:
        if reduction_threshold_ratio <= 0 or reduction_threshold_ratio > 1:
            raise ValueError(
                "reduction_threshold_ratio must be > 0 and <= 1, "
                f"got {reduction_threshold_ratio}"
            )
        self._reduction_threshold_ratio = reduction_threshold_ratio

    @property
    def reduction_threshold_ratio(self) -> float:
        """Return configured threshold ratio used for reduction decisions."""
        return self._reduction_threshold_ratio

    def requires_reduction(self, snapshot: TokenBudgetSnapshot) -> bool:
        """Return True when snapshot usage exceeds configured threshold."""
        return self.evaluate(snapshot).requires_reduction

    def evaluate(self, snapshot: TokenBudgetSnapshot) -> TokenBudgetDecision:
        """Evaluate snapshot and return detailed decision diagnostics."""
        threshold_tokens = max(
            1,
            int(snapshot.context_max_tokens * self._reduction_threshold_ratio),
        )
        total_tokens = snapshot.total_tokens
        requires_reduction = total_tokens > threshold_tokens
        overflow_tokens = max(0, total_tokens - threshold_tokens)
        headroom_tokens = max(0, threshold_tokens - total_tokens)
        return TokenBudgetDecision(
            requires_reduction=requires_reduction,
            reduction_threshold_ratio=self._reduction_threshold_ratio,
            context_max_tokens=snapshot.context_max_tokens,
            threshold_tokens=threshold_tokens,
            total_tokens=total_tokens,
            headroom_tokens=headroom_tokens,
            overflow_tokens=overflow_tokens,
        )


class ContextReducer:
    """Reduce chat context to a bounded recent window plus rolling summary."""

    def __init__(
        self,
        turns_to_keep: int,
        reduction_prompt: str = DEFAULT_REDUCTION_PROMPT,
        summary_source_window_messages: int | None = None,
        token_counter: TokenCounter | None = None,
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
        self._token_counter = token_counter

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
            token_cost = self._context_tokens(
                system_prompt=system_prompt,
                character_profile=character_profile,
                conversation_summary=conversation_summary,
                chat_history=history,
            )
            if token_cost is not None and token_cost <= llm_context:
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

    def _context_tokens(
        self,
        *,
        system_prompt: str,
        character_profile: str,
        conversation_summary: str,
        chat_history: list[dict[str, str]],
    ) -> int | None:
        if self._token_counter is None:
            return None

        messages = [
            {
                "role": "system",
                "content": ("Character profile:\n" f"{character_profile.strip() or '(none)'}"),
            },
            {
                "role": "system",
                "content": (
                    "Conversation summary (earlier turns):\n"
                    f"{conversation_summary.strip() or '(none)'}"
                ),
            },
            *chat_history,
        ]
        return self._token_counter.count_message_tokens(
            [{"role": "system", "content": system_prompt}, *messages],
            add_generation_prompt=False,
        )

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
        if self._token_counter is None:
            words = text.split()
            if len(words) <= token_budget:
                return text
            if words:
                return f"{' '.join(words[:token_budget])} ..."
            return text

        if self._token_counter.count_text_tokens(text) <= token_budget:
            return text

        words = text.split()
        kept_words: list[str] = []
        for word in words:
            candidate = " ".join([*kept_words, word])
            if self._token_counter.count_text_tokens(candidate) > token_budget:
                break
            kept_words.append(word)
        if kept_words:
            return f"{' '.join(kept_words)} ..."
        return words[0] if words else text
