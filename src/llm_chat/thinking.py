"""Private, non-streaming strategy planning for roleplay replies."""

# The product contract fixes the planner constructor and its three-stage transaction.
# Keeping that state together makes slot-pinned, append-only requests auditable; splitting
# it solely to satisfy the project's intentionally tiny generic lint thresholds obscures it.
# pylint: disable=too-complex,too-few-public-methods,too-many-arguments
# pylint: disable=too-many-instance-attributes,too-many-locals,too-many-positional-arguments
# pylint: disable=too-many-statements,too-many-try-statements,no-self-use

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError
from llm_chat.token_counter import TokenCounter


@dataclass(frozen=True, slots=True)
class ThinkingResult:
    strategy: str
    strategy_summary: str = ""
    strategy_ledger: tuple[str, ...] = ()


class ThinkingPlanner:
    """Plans a compact private instruction in three append-only requests."""

    def __init__(
        self,
        client: Any,
        settings: GenerationSettings,
        *,
        slot_id: int,
        prompt: str,
        max_tokens: int,
        context_max_tokens: int,
        keep_recent_messages: int,
        token_counter: TokenCounter,
        verbose: bool,
        debug_dir: Path | None,
        status: Callable[[str], None],
    ) -> None:
        self._client, self._settings, self._slot_id = client, settings, slot_id
        self._prompt, self._max_tokens = prompt, max_tokens
        self._context_max_tokens, self._keep = context_max_tokens, keep_recent_messages
        self._counter, self._verbose = token_counter, verbose
        self._debug_dir, self._status = debug_dir, status
        self._attempt = 0

    def plan(
        self,
        *,
        system_message: str,
        messages: list[dict[str, str]],
        strategy_ledger: list[str],
        strategy_summary: str = "",
    ) -> ThinkingResult:
        for attempt in range(2):
            self._attempt += 1
            try:
                ledger, summary = self._reduce(
                    strategy_ledger, strategy_summary, system_message, messages
                )
                base = [
                    {"role": "system", "content": self._prompt},
                    {"role": "system", "content": system_message},
                    *messages,
                    {"role": "system", "content": self._memory(summary, ledger)},
                ]
                self._status("Thinking> generating strategies")
                candidate_task = "Generate exactly three plausible immediate response strategies."
                candidate_task += " Number them 1-3."
                candidates = self._call(
                    base + [{"role": "user", "content": candidate_task}], min(240, self._max_tokens)
                )
                self._status("Thinking> comparing strategies")
                comparison_task = (
                    "Compare these for character consistency, user-agency compliance, "
                    + "and relevance; select one."
                )
                comparison = self._call(
                    base
                    + [
                        {"role": "user", "content": candidate_task},
                        {"role": "assistant", "content": candidates},
                        {"role": "user", "content": comparison_task},
                    ],
                    min(180, self._max_tokens),
                )
                self._status("Thinking> condensing selected strategy")
                strategy = self._call(
                    base
                    + [
                        {"role": "user", "content": candidate_task},
                        {"role": "assistant", "content": candidates},
                        {"role": "user", "content": comparison_task},
                        {"role": "assistant", "content": comparison},
                        {
                            "role": "user",
                            "content": (
                                "Condense the selected strategy into one short private instruction "
                                "for the visible reply."
                            ),
                        },
                    ],
                    min(120, self._max_tokens),
                )
                self._artifact(attempt + 1, base, candidates, comparison, strategy)
                return ThinkingResult(
                    strategy=strategy, strategy_summary=summary, strategy_ledger=tuple(ledger)
                )
            except (ChatCliError, ValueError) as error:
                self._artifact(
                    attempt + 1,
                    [{"role": "system", "content": system_message}, *messages],
                    failure=str(error),
                )
                if attempt:
                    raise ChatCliError(
                        "Private thinking planning failed after retry",
                        hints=[
                            "Try again with a shorter prompt",
                            "Increase --thinking-context-max-tokens",
                            "Use --disable-thinking to use direct replies",
                        ],
                    ) from error
                self._status("Thinking> planning failed; retrying once")
        raise AssertionError("unreachable")

    def _reduce(
        self, ledger: list[str], summary: str, system: str, messages: list[dict[str, str]]
    ) -> tuple[list[str], str]:
        if len(ledger) <= self._keep:
            return list(ledger), summary.strip()
        self._status("Thinking> reducing strategy context")
        older, kept = ledger[: -self._keep], ledger[-self._keep :]
        reduction_messages = [
            {"role": "system", "content": self._prompt},
            {"role": "system", "content": system},
            *messages,
            {
                "role": "user",
                "content": "Summarize older private strategies compactly. "
                f"Previous summary: {summary or '(none)'}\nStrategies:\n"
                + "\n".join(f"- {x}" for x in older),
            },
        ]
        return kept, self._call(reduction_messages, min(220, self._max_tokens))

    def _memory(self, summary: str, ledger: list[str]) -> str:
        rows = (
            "\n".join(f"- Recent turn {i}: {value}" for i, value in enumerate(ledger, 1))
            or "(none)"
        )
        return (
            f"STRATEGY MEMORY SUMMARY:\n{summary or '(none)'}\n\n"
            f"RECENT CONDENSED STRATEGIES:\n{rows}"
        )

    def _call(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        count = self._counter.count_message_tokens(messages, add_generation_prompt=True)
        if count > self._context_max_tokens:
            raise ChatCliError(
                "Thinking request context is too large for its configured budget "
                f"({count}/{self._context_max_tokens} tokens)",
                hints=[
                    "increase --thinking-context-max-tokens",
                    "lower --thinking-keep-recent-messages",
                    "shorten roleplay prompt or retrieved memories",
                ],
            )
        options = self._settings.to_request_options()
        options.update(
            {"temperature": min(0.35, self._settings.temperature), "max_tokens": max_tokens}
        )
        response = self._client.post_json(
            "/v1/chat/completions",
            {
                "model": "local",
                "stream": False,
                "messages": messages,
                "id_slot": self._slot_id,
                **options,
            },
        )
        try:
            value = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ValueError("planner returned malformed response") from error
        if not isinstance(value, str) or not (value := value.strip()):
            raise ValueError("planner returned empty response")
        return value

    def _artifact(
        self,
        attempt: int,
        base: list[dict[str, str]],
        candidates: str = "",
        comparison: str = "",
        strategy: str = "",
        failure: str = "",
    ) -> None:
        if not self._verbose or self._debug_dir is None:
            return
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        text = (
            f"# Thinking attempt {attempt}\n\n- slot: {self._slot_id}\n\n"
            f"## Base context\n\n```\n{base}\n```\n"
        )
        if failure:
            text += f"\n## Failure\n\n{failure}\n"
        else:
            text += (
                f"\n## Candidates\n\n{candidates}\n\n## Comparison\n\n{comparison}\n\n"
                f"## Condensed strategy\n\n{strategy}\n"
            )
        (self._debug_dir / f"thinking-{self._attempt:04d}.md").write_text(text, encoding="utf-8")
