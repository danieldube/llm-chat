"""Context reduction helpers for long-running chats."""

# Budget snapshots deliberately expose named token categories, while reduction methods
# keep each fit calculation together. Artificial grouping would hide the budget equation.
# pylint: disable=too-complex,too-few-public-methods,too-many-arguments,too-many-branches
# pylint: disable=too-many-instance-attributes,too-many-locals,too-many-positional-arguments
# pylint: disable=too-many-return-statements

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm_chat.assets import RoleplayAssets
from llm_chat.token_counter import CompletionPrompt, TokenCounter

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
Keep details which likely influence the future conversation turns.
Do not invent facts.
Preserve names, relationships, and concrete details.
Never use "Assistant" in summaries. Use the active character name or "the character".

Existing summary:
{prior_summary}

New conversation turns:
{summarizable_turns}

Return an updated summary in this format:

# Conversation Summary (max. 3 bullet points)
- ...
...

# Open Threads (max. 3 bullet points)
- ...
...

# Characters Emotional State (max. 3 bullet points)
- ...
...

# Stable Facts (max. 3 bullet points)
- ...
...
"""


@dataclass(frozen=True, slots=True)
class TokenBudgetSnapshot:
    """Measured token state used by budget policy decisions."""

    context_max_tokens: int
    system_and_character_tokens: int
    summary_tokens: int
    history_tokens: int
    prompt_tokens: int | None = None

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
        if self.prompt_tokens is not None and self.prompt_tokens < 0:
            raise ValueError(f"prompt_tokens must be >= 0, got {self.prompt_tokens}")

    @property
    def total_tokens(self) -> int:
        """Return exact prompt tokens when available, otherwise category total."""
        if self.prompt_tokens is not None:
            return self.prompt_tokens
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
                f"reduction_threshold_ratio must be > 0 and <= 1, got {reduction_threshold_ratio}"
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
        requires_reduction = (
            total_tokens > threshold_tokens or total_tokens >= snapshot.context_max_tokens
        )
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
        keep_recent_messages: int,
        reduction_prompt: str = DEFAULT_REDUCTION_PROMPT,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if keep_recent_messages < 0:
            raise ValueError(f"keep_recent_messages must be >= 0, got {keep_recent_messages}")
        self._keep_recent_messages = keep_recent_messages
        self._reduction_prompt = reduction_prompt
        self._token_counter = token_counter

    def reduce(
        self,
        system_prompt: str,
        character_profile: str,
        prior_conversation_summary: str,
        chat_history: list[dict[str, str]],
        summarizer_or_context_limit: Any,
    ) -> tuple[str, list[dict[str, str]]]:
        """Return the rolling summary and retained messages after context reduction."""
        history = list(chat_history)
        if len(history) <= self._keep_recent_messages:
            return prior_conversation_summary, history

        if isinstance(summarizer_or_context_limit, int) and summarizer_or_context_limit > 0:
            token_cost = self._context_tokens(
                system_prompt=system_prompt,
                character_profile=character_profile,
                conversation_summary=prior_conversation_summary,
                chat_history=history,
            )
            if token_cost is not None and token_cost < summarizer_or_context_limit:
                return prior_conversation_summary, history

        older_messages, recent_messages = self._split_history(history)
        prompt = self._assemble_reduction_prompt(prior_conversation_summary, older_messages)

        summarized = self._summarize_with_context(prompt, summarizer_or_context_limit)
        if not summarized:
            summarized = self._fallback_summary(prior_conversation_summary, older_messages)

        return summarized.strip(), recent_messages

    def _split_history(
        self, history: list[dict[str, str]]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        if self._keep_recent_messages <= 0:
            return history, []
        return history[: -self._keep_recent_messages], history[-self._keep_recent_messages :]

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

        summary_body = conversation_summary.strip() or (
            "No older summary is available in this context window."
        )

        assets = RoleplayAssets(system_prompt=system_prompt, character_profile=character_profile)
        messages = [
            {
                "role": "system",
                "content": assets.combined_system_message,
            },
            {
                "role": "system",
                "content": f"CONVERSATION MEMORY:\n{summary_body}",
            },
            *chat_history,
        ]
        return self._token_counter.count_completion_tokens(
            CompletionPrompt.from_messages(messages, enable_thinking=False)
        )

    def _assemble_reduction_prompt(
        self,
        prior_summary: str,
        eligible_messages: list[dict[str, str]],
    ) -> str:
        rendered_messages = self._render_messages(eligible_messages)
        return self._reduction_prompt.format(
            prior_summary=prior_summary.strip() or "(none)",
            summarizable_turns=rendered_messages or "(none)",
        )

    @staticmethod
    def _render_messages(messages: list[dict[str, str]]) -> str:
        lines: list[str] = []
        for message in messages:
            role = message.get("role", "unknown")
            speaker = (
                "User" if role == "user" else "Assistant" if role == "assistant" else role.title()
            )
            content = " ".join(message.get("content", "").split())
            if not content:
                continue
            lines.append(f"- {speaker}: {content}")
        return "\n".join(lines)

    @staticmethod
    def _summarize_with_context(prompt: str, summarizer_or_context_limit: Any) -> str:
        summarizer_callable = (
            summarizer_or_context_limit
            if callable(summarizer_or_context_limit)
            else getattr(summarizer_or_context_limit, "summarize", None)
        )
        if not callable(summarizer_callable):
            return ""
        result = summarizer_callable(prompt)
        return str(result).strip() if result is not None else ""

    def _fallback_summary(self, prior_summary: str, eligible_messages: list[dict[str, str]]) -> str:
        lines = ["# Conversation Summary"]
        if prior_summary.strip():
            lines.append(f"- Previous summary: {' '.join(prior_summary.split())}")
        for message in eligible_messages:
            role = message.get("role", "unknown")
            speaker = (
                "User" if role == "user" else "Assistant" if role == "assistant" else role.title()
            )
            content = self._truncate_text(message.get("content", "").strip(), 40)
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
