"""Private, non-streaming strategy planning for roleplay replies."""

# The product contract fixes the planner constructor and its three-stage transaction.
# Keeping that state together makes slot-pinned, append-only requests auditable; splitting
# it solely to satisfy the project's intentionally tiny generic lint thresholds obscures it.
# pylint: disable=too-complex,too-many-arguments
# pylint: disable=too-many-branches,too-many-nested-blocks
# pylint: disable=too-many-instance-attributes,too-many-locals,too-many-positional-arguments
# pylint: disable=too-many-statements,too-many-try-statements,no-self-use

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError
from llm_chat.token_counter import TokenCounter

# Each planning stage is deliberately small, but models can still reach its output
# limit.  Keep enough room for a few continuations and reject an unfinished plan
# rather than feeding a partial strategy into the visible-reply prompt.
MAX_THINKING_CONTINUATION_SEGMENTS = 3

# Private stages have deliberately different products.  Sharing the visible-reply
# limit (usually hundreds of tokens) makes the later append-only stages consume the
# whole slot even though a candidate list, comparison, and final instruction should
# all be compact.  These are targets, not promises: the configured CLI limit remains
# an upper bound and the measured slot capacity can lower a target, but never below
# the useful minimum for that stage.
_THINKING_STAGE_OUTPUT_TARGETS = {
    "candidate generation": 256,
    "comparison": 256,
    "strategy condensation": 96,
    "strategy-memory reduction": 256,
}
_THINKING_STAGE_MINIMUM_OUTPUTS = {
    "candidate generation": 128,
    "comparison": 128,
    "strategy condensation": 48,
    "strategy-memory reduction": 128,
}

# Private planning performs better with substantial unused attention capacity.  This
# is a prompt ceiling, separate from the hard context limit and the per-stage
# completion reservation below.  It deliberately applies to every private request,
# including continuations and strategy-memory maintenance.
THINKING_PROMPT_MAX_RATIO = 0.55
THINKING_MEMORY_MAX_RATIO = 0.15

# The private planner needs the character settings and the agency/turn boundaries,
# but not the full final-reply contract.  Reusing that contract made the planner's
# later system message say "Reply only as this character", which competed with its
# structured planning task and encouraged prose instead of planner output.
_CHARACTER_PROFILE_MARKER = "\n\nCharacter profile:\n"
_PLANNER_ROLEPLAY_CONTEXT = """PRIVATE ROLEPLAY PLANNING CONTEXT

Choose an immediate strategy for the latest user message; do not draft the reply.
Use CHARACTER SETTINGS for identity, voice, knowledge, motives, and scene facts.
Do not invent the user's presence, actions, thoughts, feelings, motives, goals, or
unstated situation. Keep the strategy to the character's immediate reaction; do not
advance time, resolve the scene, or choose the user's next action."""


@dataclass(frozen=True, slots=True)
class ThinkingResult:
    strategy: str
    strategy_summary: str = ""
    strategy_ledger: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ThinkingMemory:
    """Immutable compacted private-strategy state safe to cross a worker boundary."""

    strategy_summary: str
    strategy_ledger: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ThinkingRequestBudget:
    """Measured capacity for one planner request."""

    prompt_tokens: int
    configured_max_tokens: int
    stage_target_tokens: int
    minimum_output_tokens: int
    effective_max_tokens: int
    context_max_tokens: int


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
        self._request_diagnostics: list[str] = []

    def plan(
        self,
        *,
        system_message: str,
        messages: list[dict[str, str]],
        strategy_ledger: list[str],
        strategy_summary: str = "",
    ) -> ThinkingResult:
        self._request_diagnostics = []
        planner_context = self._planner_context(system_message)
        candidate_task = (
            "Generate exactly three plausible immediate response strategies. "
            "Each strategy must use only facts established by the latest user message "
            "and existing conversation. Do not infer the user's physical presence, "
            "location, actions, intentions, motives, or emotional state. A generic "
            "message is evidence only of the information it explicitly provides. "
            "Use exactly this format with no introduction or conclusion:\n"
            "1. <strategy, at most three non-empty lines>\n"
            "2. <strategy, at most three non-empty lines>\n"
            "3. <strategy, at most three non-empty lines>"
        )
        comparison_task = (
            "Compare these for character consistency, user-agency compliance, "
            "relevance, and whether they avoid unsupported assumptions about the user. "
            "Reject any strategy that invents the user's presence, actions, motives, "
            "goals, or unstated situation. Use exactly this compact format:\n"
            "Strategy 1: Benefit: <specific advantage>; Trade-off: <specific weakness>\n"
            "Strategy 2: Benefit: <specific advantage>; Trade-off: <specific weakness>\n"
            "Strategy 3: Benefit: <specific advantage>; Trade-off: <specific weakness>\n"
            "Selected strategy: <1, 2, or 3>"
        )
        condensation_task = (
            "Condense the selected strategy into one short private instruction "
            "for the visible reply. Use only the selected strategy; do not add "
            "new premises, explanations, or commentary about the strategy."
        )
        candidates = ""
        previous_comparison = ""
        comparison_feedback = ""
        for attempt in range(2):
            self._attempt += 1
            comparison = ""
            strategy = ""
            base: list[dict[str, str]] = []
            stage = "context reduction"
            try:
                # First make room for the strategy-memory reduction itself.  Reducing
                # the ledger against the full visible-chat request would defeat the
                # planner quality reserve before candidate generation starts.
                planning_messages = self._compact_planning_messages(
                    planner_context,
                    messages,
                    strategy_summary,
                    strategy_ledger,
                    candidate_task,
                    comparison_task,
                    condensation_task,
                )
                ledger, summary = self._reduce(
                    strategy_ledger, strategy_summary, planner_context, planning_messages
                )
                # The newly condensed strategy summary can be a different size from
                # the ledger it replaces, so budget the final planning transaction
                # again before sending its first request.
                planning_messages = self._compact_planning_messages(
                    planner_context,
                    messages,
                    summary,
                    ledger,
                    candidate_task,
                    comparison_task,
                    condensation_task,
                )
                ledger, summary = self._bound_strategy_memory(
                    ledger, summary, planner_context, planning_messages
                )
                base = [
                    {"role": "system", "content": self._prompt},
                    {"role": "system", "content": planner_context},
                    *planning_messages,
                    {"role": "system", "content": self._memory(summary, ledger)},
                ]
                if not candidates:
                    stage = "candidate generation"
                    self._status("Thinking> generating strategies")
                    candidates = self._call(
                        base + [{"role": "user", "content": candidate_task}],
                        self._max_tokens,
                        stage="candidate generation",
                    )
                    self._require_complete_candidates(candidates)

                stage = "comparison"
                self._status("Thinking> comparing strategies")
                comparison_messages = base + [
                    {"role": "user", "content": candidate_task},
                    {"role": "assistant", "content": candidates},
                    {"role": "user", "content": comparison_task},
                ]
                if previous_comparison:
                    comparison_messages.extend(
                        [
                            {"role": "assistant", "content": previous_comparison},
                            {
                                "role": "user",
                                "content": (
                                    "The previous comparison was rejected because: "
                                    f"{comparison_feedback}. Rewrite only the comparison in "
                                    "the exact requested format."
                                ),
                            },
                        ]
                    )
                comparison = self._call(
                    comparison_messages,
                    self._max_tokens,
                    stage="comparison",
                )
                self._require_complete_comparison(comparison)

                stage = "strategy condensation"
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
                            "content": condensation_task,
                        },
                    ],
                    self._max_tokens,
                    stage="strategy condensation",
                )
                self._artifact(attempt + 1, base, candidates, comparison, strategy)
                return ThinkingResult(
                    strategy=strategy, strategy_summary=summary, strategy_ledger=tuple(ledger)
                )
            except ChatCliError as error:
                self._artifact(
                    attempt + 1,
                    base or [{"role": "system", "content": planner_context}, *messages],
                    candidates=candidates,
                    comparison=comparison,
                    strategy=strategy,
                    failure=str(error),
                )
                # A context-budget or continuation failure will be identical on
                # an unchanged retry.  Preserve its actionable diagnostics rather
                # than masking it with the generic retry error.
                raise
            except ValueError as error:
                artifact_path = self._artifact(
                    attempt + 1,
                    base or [{"role": "system", "content": planner_context}, *messages],
                    candidates=candidates,
                    comparison=comparison,
                    strategy=strategy,
                    failure=str(error),
                )
                if stage == "candidate generation":
                    candidates = ""
                elif stage == "comparison":
                    previous_comparison = comparison
                    comparison_feedback = str(error)
                if attempt:
                    raise ChatCliError(
                        f"Private thinking {stage} failed after retry: {error}",
                        hints=[
                            "Try a model that reliably follows the requested numbered format",
                            "Inspect the thinking artifact for the rejected planner output",
                            "Use --disable-thinking to use direct replies",
                        ],
                        log_path=artifact_path,
                    ) from error
                if stage == "comparison":
                    self._status(
                        "Thinking> comparison format was invalid; retrying comparison once"
                    )
                else:
                    self._status(f"Thinking> {stage} output was invalid; retrying once")
        raise AssertionError("unreachable")

    def _compact_planning_messages(
        self,
        planner_context: str,
        messages: list[dict[str, str]],
        summary: str,
        ledger: list[str],
        candidate_task: str,
        comparison_task: str,
        condensation_task: str,
    ) -> list[dict[str, str]]:
        """Keep the newest useful history while reserving room for every plan stage."""
        selected = list(messages)
        projected_tail = [
            {"role": "user", "content": candidate_task},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": comparison_task},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": condensation_task},
        ]
        base = [
            {"role": "system", "content": self._prompt},
            {"role": "system", "content": planner_context},
            {"role": "system", "content": self._memory(summary, ledger)},
        ]
        output_allowance = self._stage_target("candidate generation") + self._stage_target(
            "comparison"
        )
        ceiling = int(self._context_max_tokens * THINKING_PROMPT_MAX_RATIO)
        while (
            len(selected) > 1
            and self._counter.count_message_tokens(
                [*base, *selected, *projected_tail], add_generation_prompt=True
            )
            + output_allowance
            > ceiling
        ):
            selected.pop(0)
        projected_tokens = (
            self._counter.count_message_tokens(
                [*base, *selected, *projected_tail], add_generation_prompt=True
            )
            + output_allowance
        )
        if projected_tokens > ceiling:
            raise ChatCliError(
                "Private thinking cannot preserve its quality reserve "
                f"({projected_tokens} projected tokens exceed the "
                f"{ceiling}-token planning ceiling)",
                hints=[
                    "Shorten the thinking prompt or roleplay assets",
                    "Reduce --context-keep-recent-messages to shorten the chat request",
                    "Increase --ctx-size if the server supports a larger per-slot context window",
                ],
            )
        if len(selected) != len(messages):
            self._status("Thinking> reducing conversation context for planning quality")
        self._request_diagnostics.append(
            "- planning context: "
            f"kept_messages={len(selected)}/{len(messages)}, projected_final={projected_tokens}, "
            f"ceiling={ceiling} ({THINKING_PROMPT_MAX_RATIO:.0%} of context)"
        )
        return selected

    def _bound_strategy_memory(
        self, ledger: list[str], summary: str, system: str, messages: list[dict[str, str]]
    ) -> tuple[list[str], str]:
        """Limit private memory so it cannot crowd out the current decision."""
        memory_ceiling = int(self._context_max_tokens * THINKING_MEMORY_MAX_RATIO)
        memory_tokens = self._counter.count_message_tokens(
            [{"role": "system", "content": self._memory(summary, ledger)}],
            add_generation_prompt=False,
        )
        if memory_tokens <= memory_ceiling:
            return ledger, summary
        self._status("Thinking> reducing strategy context for planning quality")
        compacted = self._call(
            [
                {"role": "system", "content": self._prompt},
                {"role": "system", "content": system},
                *messages,
                {
                    "role": "user",
                    "content": "Compress this private strategy memory into only unresolved "
                    "constraints and anti-repetition guidance. Omit superseded details.\n"
                    + self._memory(summary, ledger),
                },
            ],
            self._max_tokens,
            stage="strategy-memory reduction",
        )
        compacted_tokens = self._counter.count_message_tokens(
            [{"role": "system", "content": self._memory(compacted, [])}],
            add_generation_prompt=False,
        )
        if compacted_tokens > memory_ceiling:
            raise ChatCliError(
                "Private strategy memory remains too large for the planning quality reserve",
                hints=[
                    "Shorten previous private strategy guidance",
                    "Increase --ctx-size if the server supports a larger per-slot context window",
                    "Use --disable-thinking to use direct replies instead",
                ],
            )
        return [], compacted

    @staticmethod
    def _planner_context(system_message: str) -> str:
        """Build compact planner context from character settings, not reply rules."""
        _roleplay_contract, marker, character_profile = system_message.partition(
            _CHARACTER_PROFILE_MARKER
        )
        if marker:
            return (
                f"{_PLANNER_ROLEPLAY_CONTEXT}\n\nCHARACTER SETTINGS:\n"
                f"{character_profile.strip()}"
            )
        return f"{_PLANNER_ROLEPLAY_CONTEXT}\n\nCHARACTER SETTINGS:\n{system_message.strip()}"

    def needs_memory_reduction(self, strategy_ledger: list[str]) -> bool:
        """Return whether strategy memory has entries outside its recent window."""
        return len(strategy_ledger) > self._keep

    def compact_memory(
        self,
        *,
        system_message: str,
        messages: list[dict[str, str]],
        strategy_ledger: list[str],
        strategy_summary: str = "",
    ) -> ThinkingMemory:
        """Compact a copied strategy-memory snapshot without mutating caller state."""
        ledger, summary = self._reduce(
            strategy_ledger,
            strategy_summary,
            system_message,
            messages,
        )
        return ThinkingMemory(strategy_summary=summary, strategy_ledger=tuple(ledger))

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
        return kept, self._call(
            reduction_messages,
            self._max_tokens,
            stage="strategy-memory reduction",
        )

    def _memory(self, summary: str, ledger: list[str]) -> str:
        rows = (
            "\n".join(f"- Recent turn {i}: {value}" for i, value in enumerate(ledger, 1))
            or "(none)"
        )
        return (
            f"STRATEGY MEMORY SUMMARY:\n{summary or '(none)'}\n\n"
            f"RECENT CONDENSED STRATEGIES:\n{rows}"
        )

    def _call(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        *,
        stage: str = "planning",
    ) -> str:
        """Return a finished planning response, requesting continuations when needed."""
        response_messages = list(messages)
        response_parts: list[str] = []
        for segment_number in range(1, MAX_THINKING_CONTINUATION_SEGMENTS + 1):
            value, finish_reason, budget = self._request(
                response_messages,
                max_tokens,
                stage=stage,
            )
            response_parts.append(value)
            if finish_reason != "length":
                return self._join_segments(response_parts)

            if segment_number == MAX_THINKING_CONTINUATION_SEGMENTS:
                raise ChatCliError(
                    f"Private thinking {stage} response was cut off before completion "
                    f"(prompt={budget.prompt_tokens}, output_limit={budget.effective_max_tokens}, "
                    f"context={budget.context_max_tokens})",
                    hints=[
                        "The chat will use a direct reply for this turn",
                        "Shorten the thinking prompt or roleplay assets if this repeats",
                        "Increase --ctx-size only if the server's actual context window "
                        "is too small",
                    ],
                )

            self._status(
                "Thinking> continuing planning response "
                f"{segment_number}/{MAX_THINKING_CONTINUATION_SEGMENTS - 1}"
            )
            response_messages.extend(
                [
                    {"role": "assistant", "content": self._join_segments(response_parts)},
                    {
                        "role": "user",
                        "content": (
                            "Continue exactly where your previous response stopped. "
                            "Do not repeat any prior text; finish the requested answer."
                        ),
                    },
                ]
            )
        raise AssertionError("unreachable")

    def _stage_target(self, stage: str) -> int:
        """Return the configured upper bound for a stage's compact output."""
        return min(self._max_tokens, _THINKING_STAGE_OUTPUT_TARGETS.get(stage, self._max_tokens))

    def _request(
        self, messages: list[dict[str, str]], max_tokens: int, *, stage: str
    ) -> tuple[str, str | None, _ThinkingRequestBudget]:
        count = self._counter.count_message_tokens(messages, add_generation_prompt=True)
        stage_target = min(max_tokens, _THINKING_STAGE_OUTPUT_TARGETS.get(stage, max_tokens))
        minimum_output = _THINKING_STAGE_MINIMUM_OUTPUTS.get(stage, stage_target)
        if stage_target < minimum_output:
            raise ChatCliError(
                f"--thinking-max-tokens ({max_tokens}) is too small for {stage} "
                f"(minimum: {minimum_output})",
                hints=[
                    f"Set --thinking-max-tokens to at least {minimum_output}",
                    "Use --disable-thinking to generate direct replies instead",
                    "Keep the default thinking limit for structured private planning",
                ],
            )
        quality_ceiling = int(self._context_max_tokens * THINKING_PROMPT_MAX_RATIO)
        if count > quality_ceiling:
            raise ChatCliError(
                "Private thinking request would exceed its planning quality ceiling "
                f"({count} prompt tokens > {quality_ceiling}, "
                f"{THINKING_PROMPT_MAX_RATIO:.0%} of context)",
                hints=[
                    "Shorten the thinking prompt or roleplay assets",
                    "Reduce --context-keep-recent-messages to shorten the chat request",
                    "Increase --ctx-size if the server supports a larger per-slot context window",
                ],
            )
        available_output_tokens = self._context_max_tokens - count
        effective_max_tokens = min(stage_target, available_output_tokens)
        if effective_max_tokens < minimum_output:
            raise ChatCliError(
                f"Thinking {stage} request cannot reserve a useful response "
                f"({count} prompt + {minimum_output} required output > "
                f"{self._context_max_tokens} context tokens)",
                hints=[
                    (
                        "Increase --ctx-size to at least "
                        f"{count + minimum_output} for the server's per-slot context window"
                    ),
                    (
                        "Lower --context-keep-recent-messages to reduce the chat history "
                        "sent to the planner"
                    ),
                    "Shorten the thinking prompt, roleplay assets, or strategy memory",
                ],
            )
        budget = _ThinkingRequestBudget(
            prompt_tokens=count,
            configured_max_tokens=max_tokens,
            stage_target_tokens=stage_target,
            minimum_output_tokens=minimum_output,
            effective_max_tokens=effective_max_tokens,
            context_max_tokens=self._context_max_tokens,
        )
        self._request_diagnostics.append(
            f"- {stage}: prompt={count}, configured_output={max_tokens}, "
            f"stage_target={stage_target}, minimum_output={minimum_output}, "
            f"effective_output={effective_max_tokens}, context={self._context_max_tokens}"
        )
        options = self._settings.to_request_options()
        options.update(
            {
                "temperature": min(0.35, self._settings.temperature),
                "max_tokens": effective_max_tokens,
            }
        )
        response = self._client.post_json(
            "/v1/chat/completions",
            {
                "model": "local",
                "stream": False,
                "messages": messages,
                "id_slot": self._slot_id,
                "chat_template_kwargs": {"enable_thinking": False},
                **options,
            },
        )
        try:
            value = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise ValueError("planner returned malformed response") from error
        if not isinstance(value, str) or not (value := value.strip()):
            raise ValueError("planner returned empty response")
        choice = response["choices"][0]
        finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        return value, finish_reason if isinstance(finish_reason, str) else None, budget

    @staticmethod
    def _join_segments(segments: list[str]) -> str:
        """Join continuation segments without running words together."""
        return " ".join(segment.strip() for segment in segments if segment.strip())

    @staticmethod
    def _require_complete_candidates(candidates: str) -> None:
        """Reject missing or overly long candidate strategies."""
        normalized = candidates.replace("**", "")
        markers = list(re.finditer(r"(?m)^\s*([123])[.)]\s+\S", normalized))
        found = {int(marker.group(1)) for marker in markers}
        if found != {1, 2, 3} or len(markers) != 3:
            raise ValueError("planner did not return three complete numbered strategies")
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(normalized)
            lines = [line for line in normalized[marker.start() : end].splitlines() if line.strip()]
            if len(lines) > 3:
                raise ValueError("planner strategy exceeds the three-line limit")

    @staticmethod
    def _require_complete_comparison(comparison: str) -> None:
        """Reject comparisons missing a labeled benefit, trade-off, or selection."""
        normalized = comparison.replace("**", "")
        entries = list(re.finditer(r"(?im)^\s*strategy\s+([123])\s*:\s*(\S.+)$", normalized))
        compared = {int(entry.group(1)) for entry in entries}
        selected = re.search(
            r"(?im)^\s*selected strategy\s*:\s*(?:strategy\s*)?[123]\b", normalized
        )
        has_tradeoffs = all(
            re.search(
                r"(?i)\bbenefit\b\s*(?::|\s)\s*\S.+?\s+trade-?offs?\b\s*(?::|\s)\s*\S",
                entry.group(2),
            )
            for entry in entries
        )
        has_all_entries = compared == {1, 2, 3} and len(entries) == 3
        is_valid = has_all_entries and selected is not None
        is_valid = is_valid and has_tradeoffs
        if not is_valid:
            raise ValueError(
                "planner comparison must use one compact Benefit/Trade-off line each for "
                "strategies 1, 2, and 3 and select one explicitly; terminal punctuation is optional"
            )

    def _artifact(
        self,
        attempt: int,
        base: list[dict[str, str]],
        candidates: str = "",
        comparison: str = "",
        strategy: str = "",
        failure: str = "",
    ) -> Path | None:
        if not self._verbose or self._debug_dir is None:
            return None
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        text = (
            f"# Thinking attempt {attempt}\n\n- slot: {self._slot_id}\n\n"
            f"## Base context\n\n{self._format_base_context(base)}\n"
        )
        if self._request_diagnostics:
            text += "\n## Request budgets\n\n" + "\n".join(self._request_diagnostics) + "\n"
        if candidates or comparison or strategy:
            text += (
                f"\n## Candidates\n\n{candidates}\n\n## Comparison\n\n{comparison}\n\n"
                f"## Condensed strategy\n\n{strategy}\n"
            )
        if failure:
            text += f"\n## Failure\n\n{failure}\n"
        artifact_path = self._debug_dir / f"thinking-{self._attempt:04d}.md"
        artifact_path.write_text(text, encoding="utf-8")
        return artifact_path

    @staticmethod
    def _format_base_context(base: list[dict[str, str]]) -> str:
        """Render debug request messages as readable Markdown instead of a Python repr."""
        return "\n\n---\n\n".join(
            f"### {index}. {message['role'].title()} message\n\n{message['content']}"
            for index, message in enumerate(base, start=1)
        )
