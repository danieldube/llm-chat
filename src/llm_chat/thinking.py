"""Private, non-streaming strategy planning for roleplay replies."""

# pylint: disable=too-complex,too-many-arguments
# pylint: disable=too-many-branches,too-many-nested-blocks
# pylint: disable=too-many-instance-attributes,too-many-locals,too-many-positional-arguments
# pylint: disable=too-many-statements,too-many-try-statements,no-self-use

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import count as sequence_count
from pathlib import Path
from typing import Any

from llm_chat.assets import GenerationSettings
from llm_chat.completion import CompletionAdmission
from llm_chat.errors import ChatCliError
from llm_chat.recall import answer_recall_block
from llm_chat.strategies import MAX_STRATEGY_CHARS, StrategyPair, parse_strategy_review
from llm_chat.token_counter import CompletionPrompt, TokenCounter

# Each planning stage is deliberately small, but models can still reach its output
# limit.  Keep enough room for a few continuations and reject an unfinished plan
# rather than feeding a partial strategy into the visible-reply prompt.
MAX_THINKING_CONTINUATION_SEGMENTS = 3


class ThinkingStage(StrEnum):
    REVIEW = "strategy review"
    CANDIDATES = "candidate generation"
    COMPARISON = "comparison"
    CONDENSATION = "strategy condensation"
    MEMORY = "strategy-memory reduction"


@dataclass(frozen=True, slots=True)
class StageBudget:
    target: int
    minimum: int


_STAGE_BUDGETS = {
    ThinkingStage.REVIEW: StageBudget(256, 128),
    ThinkingStage.CANDIDATES: StageBudget(256, 128),
    ThinkingStage.COMPARISON: StageBudget(256, 128),
    ThinkingStage.CONDENSATION: StageBudget(96, 48),
    ThinkingStage.MEMORY: StageBudget(256, 128),
}
MINIMUM_CHAT_THINKING_TOKENS = max(budget.minimum for budget in _STAGE_BUDGETS.values())


@dataclass(frozen=True, slots=True)
class ThinkingBudgetPolicy:  # pylint: disable=too-many-public-methods
    context_size: int
    override: int | None

    def prompt_ceiling(self) -> int:
        return 55 * self.context_size // 100

    def memory_ceiling(self) -> int:
        return 15 * self.context_size // 100

    @staticmethod
    def default_cap(stage: ThinkingStage) -> int:
        return _STAGE_BUDGETS[stage].target * MAX_THINKING_CONTINUATION_SEGMENTS

    def attempt_cap(self, stage: ThinkingStage) -> int:
        default = self.default_cap(stage)
        return default if self.override is None else min(default, self.override)

    @staticmethod
    def stage_budget(stage: ThinkingStage) -> StageBudget:
        return _STAGE_BUDGETS[stage]

    def request_allowance(self, stage: ThinkingStage, remaining: int) -> int:
        return min(self.stage_budget(stage).target, remaining)

    def prompt_limit(self, minimum_output: int) -> int:
        return min(self.prompt_ceiling(), self.context_size - minimum_output)


# The private planner needs the character settings and the agency/turn boundaries,
# but not the full final-reply contract.  Reusing that contract made the planner's
# later system message say "Reply only as this character", which competed with its
# structured planning task and encouraged prose instead of planner output.
_CHARACTER_PROFILE_MARKER = "\n\nCharacter profile:\n"
_STRATEGY_RECALL_OFFER = (
    "Choose one output mode for the latest user request. If it asks about an earlier detail "
    "and the exact answer is missing, look it up before planning. "
    'For a lookup, output only RECALL {"query":"<search phrase>"} on the first line. '
    "Use the user's words for the query. If the answer is available or no lookup is needed, "
    "follow the strategy task below."
)
_PLANNER_ROLEPLAY_CONTEXT = """PRIVATE ROLEPLAY PLANNING CONTEXT

Plan for the latest user message; do not draft the reply.
Use CHARACTER SETTINGS for identity, voice, knowledge, motives, and scene facts.
Do not invent the user's presence, actions, thoughts, feelings, motives, goals, or
unstated situation. Keep reply guidance to the character's immediate reaction; do not
advance time, resolve the scene, or choose the user's next action."""


_REVIEW_TASK = f"""Review the active strategies after reading the latest user message.
First decide the character's long-term objective. Ground it in the character's motives
and established events. Use "keep" for a valid objective even if you could rephrase it.
A topic change alone leaves the objective intact. An explicit resolution closes an
objective tied to that event. Clear it or choose a concrete new objective that fits
the conversation. Treat a lasting character motive as a reason for choosing an objective.

Then decide the short-term strategy. Choose a next step that serves the objective.
Retire steps that succeeded, stalled, were declined, or belong to an objective that
just ended. When the user says a matter is settled, accept that resolution and drop
any follow-up about whether that matter still needs work. When the user invites the
character to choose what comes next, consider its other established interests and
unfinished business. On a brief detour, answer the new topic and let valid plans wait.

Return one JSON object with three string fields and no commentary:
{{"long_term":"keep","short_term":"clear","guidance":"Answer the new topic."}}
For long_term and short_term, use "keep" to retain unchanged text, "clear" to leave it
empty, or write new strategy text directly. When changing the long-term objective,
write a fresh short-term strategy or clear it. A short-term strategy needs a long-term
objective. Limit each field to one line of {MAX_STRATEGY_CHARS} characters.
Guidance should answer the latest message and use both strategies where relevant.
"""


@dataclass(frozen=True, slots=True)
class ThinkingResult:
    strategy: str
    strategy_summary: str = ""
    strategy_ledger: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StrategyReview:
    strategies: StrategyPair
    guidance: str


@dataclass(frozen=True, slots=True)
class ThinkingMemory:
    """Immutable compacted private-strategy state safe to cross a worker boundary."""

    strategy_summary: str
    strategy_ledger: tuple[str, ...]


class ThinkingPlanner:
    """Plans a compact private instruction in three independently budgeted stages."""

    def __init__(
        self,
        client: Any,
        settings: GenerationSettings,
        *,
        slot_id: int,
        prompt: str,
        max_tokens: int | None,
        context_max_tokens: int,
        keep_recent_messages: int,
        token_counter: TokenCounter,
        verbose: bool,
        debug_dir: Path | None,
        status: Callable[[str], None],
    ) -> None:
        self._client, self._settings, self._slot_id = client, settings, slot_id
        self._prompt, self._keep = prompt, keep_recent_messages
        self._policy = ThinkingBudgetPolicy(context_max_tokens, max_tokens)
        self._counter, self._verbose = token_counter, verbose
        self._debug_dir, self._status = debug_dir, status
        self._artifact_ids = sequence_count(1)
        self._request_ids = sequence_count(1)

    def plan(
        self,
        *,
        system_message: str,
        messages: list[dict[str, str]],
        strategy_ledger: list[str],
        strategy_summary: str = "",
        recall: Callable[[str], list[str] | None] | None = None,
    ) -> ThinkingResult:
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
        diagnostics: list[str] = []
        answers: dict[ThinkingStage, str] = {}
        base: list[dict[str, str]] | None = None
        repair_used = False
        stage_tasks = (
            (
                ThinkingStage.CANDIDATES,
                "generating strategies",
                candidate_task,
                self._require_complete_candidates,
            ),
            (
                ThinkingStage.COMPARISON,
                "comparing strategies",
                comparison_task,
                self._require_complete_comparison,
            ),
            (ThinkingStage.CONDENSATION, "condensing selected strategy", condensation_task, None),
        )
        tail: list[dict[str, str]] = []
        try:
            planner_context, ledger, summary = self._prepare_memory(
                system_message, messages, strategy_ledger, strategy_summary, diagnostics
            )
            prefix, history, latest = self._strategy_context(planner_context, messages)
            required_tail = [
                *latest,
                {"role": "system", "content": self._memory(summary, ledger)},
            ]
            projected_stages = [
                {"role": "user", "content": candidate_task},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": comparison_task},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": condensation_task},
            ]
            history = self._project_history(
                prefix, history, required_tail + projected_stages, diagnostics
            )
            base = [*prefix, *history, *required_tail]
            for stage, status, task, validate in stage_tasks:
                self._status(f"Thinking> {status}")
                tail.append({"role": "user", "content": task})
                repair: list[dict[str, str]] = []
                while True:
                    requesting_recall = stage == ThinkingStage.CANDIDATES and recall is not None
                    request_tail = tail
                    if requesting_recall:
                        request_tail = [
                            {
                                "role": "user",
                                "content": f"{_STRATEGY_RECALL_OFFER}\n\n{task}",
                            }
                        ]
                    answer = self._call(
                        required_tail + request_tail + repair,
                        stage=stage,
                        prefix=prefix,
                        history=history,
                        diagnostics=diagnostics,
                    )
                    if requesting_recall and recall is not None:
                        evidence = recall(answer)
                        recall = None
                        if evidence is not None:
                            if evidence:
                                required_tail.append(answer_recall_block(evidence))
                                base = [*prefix, *history, *required_tail]
                                history = self._project_history(
                                    prefix, history, required_tail + projected_stages, diagnostics
                                )
                                base = [*prefix, *history, *required_tail]
                            continue
                    answers[stage] = answer
                    try:
                        self._require_nonblank(answer)
                        if validate is not None:
                            validate(answer)
                    except ValueError as error:
                        if repair_used:
                            raise ChatCliError(
                                f"Private thinking {stage} failed after retry: {error}",
                                hints=[
                                    "Try a model that follows the requested format",
                                    "Use --disable-thinking to use direct replies",
                                ],
                            ) from error
                        self._plan_artifact(repair_used, base, answers, diagnostics, str(error))
                        repair_used = True
                        if stage == ThinkingStage.COMPARISON:
                            self._status(
                                "Thinking> comparison format was invalid; retrying comparison once"
                            )
                            if answer:
                                repair.append({"role": "assistant", "content": answer})
                            repair.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"The previous comparison was rejected because: {error}. "
                                        "Rewrite only the comparison in the exact requested format."
                                    ),
                                }
                            )
                        else:
                            self._status(f"Thinking> {stage} output was invalid; retrying once")
                    else:
                        tail.append({"role": "assistant", "content": answer})
                        break
        except ChatCliError as error:
            path = self._plan_artifact(repair_used, base, answers, diagnostics, str(error))
            if path is not None and error.log_path is None:
                raise ChatCliError(error.message, hints=error.hints, log_path=path) from error
            raise
        self._plan_artifact(repair_used, base, answers, diagnostics)
        return ThinkingResult(answers[ThinkingStage.CONDENSATION], summary, tuple(ledger))

    def review(
        self,
        *,
        system_message: str,
        messages: list[dict[str, str]],
        active: StrategyPair,
        recall: Callable[[str], list[str] | None] | None = None,
        legacy_hint: str = "",
    ) -> StrategyReview:
        """Review both horizons together and produce guidance for this reply."""
        prefix, history, latest = self._strategy_context(
            self._planner_context(system_message), messages
        )
        if legacy_hint:
            history = [
                {
                    "role": "system",
                    "content": "Earlier private intentions (optional): " + legacy_hint,
                },
                *history,
            ]
        tail = [
            *latest,
            {
                "role": "system",
                "content": "Active private strategies: " + json.dumps(asdict(active)),
            },
        ]
        diagnostics: list[str] = []
        reviews: list[str] = []
        repair = ""
        self._status("Thinking> reviewing strategies")
        try:
            while True:
                task = _REVIEW_TASK
                if recall is not None:
                    task = f"{_STRATEGY_RECALL_OFFER}\n\n{task}"
                if repair:
                    task += f"\nThe previous review was rejected: {repair}. Return a fresh object."
                response = self._call(
                    [*tail, {"role": "user", "content": task}],
                    stage=ThinkingStage.REVIEW,
                    prefix=prefix,
                    history=history,
                    diagnostics=diagnostics,
                )
                reviews.append(response)
                if recall is not None:
                    evidence = recall(response)
                    recall = None
                    if evidence is not None:
                        if evidence:
                            tail.append(answer_recall_block(evidence))
                        continue
                try:
                    pair, guidance = parse_strategy_review(response, active)
                except ValueError as error:
                    if repair:
                        raise ChatCliError(
                            f"Private strategy review failed after repair: {error}",
                            hints=[
                                "Try a model that follows the requested format",
                                "Use --legacy-thinking or --disable-thinking",
                            ],
                        ) from error
                    repair = str(error)
                    self._status("Thinking> repairing strategy review")
                else:
                    break
        except ChatCliError as error:
            path = self._artifact(
                len(reviews),
                [*prefix, *tail],
                failure=str(error),
                diagnostics=diagnostics,
                reviews=reviews,
            )
            if path is not None and error.log_path is None:
                raise ChatCliError(error.message, hints=error.hints, log_path=path) from error
            raise
        self._artifact(len(reviews), [*prefix, *tail], diagnostics=diagnostics, reviews=reviews)
        guidance_lines = [guidance]
        if pair.long_term:
            guidance_lines.append(f"Long-term objective (when relevant): {pair.long_term}")
        if pair.short_term:
            guidance_lines.append(f"Short-term strategy (when relevant): {pair.short_term}")
        return StrategyReview(pair, "\n".join(guidance_lines))

    def _strategy_context(
        self, planner_context: str, messages: list[dict[str, str]]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
        prefix = self._planner_prefix(planner_context)
        history = messages[:-1]
        if history and history[0]["role"] == "system":
            prefix.append(history[0])
            history = history[1:]
        return prefix, history, messages[-1:]

    def _plan_artifact(
        self,
        repair_used: bool,
        base: list[dict[str, str]] | None,
        answers: dict[ThinkingStage, str],
        diagnostics: list[str],
        failure: str = "",
    ) -> Path | None:
        return self._artifact(
            2 if repair_used else 1,
            base,
            answers.get(ThinkingStage.CANDIDATES, ""),
            answers.get(ThinkingStage.COMPARISON, ""),
            answers.get(ThinkingStage.CONDENSATION, ""),
            failure,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _require_nonblank(text: str) -> None:
        if not text:
            raise ValueError("planner returned empty response")

    def _project_history(
        self,
        prefix: list[dict[str, str]],
        history: list[dict[str, str]],
        tail: list[dict[str, str]],
        diagnostics: list[str],
    ) -> list[dict[str, str]]:
        """Reserve one first-pass grant each for the projected assistant outputs."""
        reserve = sum(
            self._policy.request_allowance(stage, self._policy.attempt_cap(stage))
            for stage in (ThinkingStage.CANDIDATES, ThinkingStage.COMPARISON)
        )
        limit = self._policy.prompt_limit(
            self._policy.stage_budget(ThinkingStage.CONDENSATION).minimum
        )
        dropped, _, count = self._fit_prompt(prefix, history, tail, limit - reserve)
        projected = count + reserve
        diagnostics.append(
            f"- projected planning context: kept_optional={len(history) - dropped}/{len(history)}, "
            f"projected_final={projected}, ceiling={limit}"
        )
        if projected > limit:
            raise ChatCliError(
                "Private thinking cannot preserve its quality reserve "
                f"({projected} projected tokens with required context exceed the "
                f"{limit}-token planning ceiling)",
                hints=[
                    "Shorten the thinking prompt, roleplay assets, or rolling summary",
                    "Increase --ctx-size if the server supports a larger per-slot context window",
                ],
            )
        if dropped:
            self._status("Thinking> reducing conversation context for planning quality")
        return history[dropped:]

    def _fit_prompt(
        self,
        prefix: Sequence[dict[str, str]],
        history: Sequence[dict[str, str]],
        tail: Sequence[dict[str, str]],
        limit: int,
    ) -> tuple[int, CompletionPrompt, int]:
        """Find a measured fit by dropping an optional prefix of conversation history."""

        def measure(dropped: int) -> tuple[int, CompletionPrompt, int]:
            prompt = CompletionPrompt.from_messages(
                [*prefix, *history[dropped:], *tail], enable_thinking=False
            )
            return dropped, prompt, self._counter.count_completion_tokens(prompt)

        available = len(history)
        fit = measure(0)
        if fit[2] <= limit or not available:
            return fit

        oversized, dropped = 0, 1
        sampled = set()
        while True:
            fit = measure(dropped)
            if fit[2] <= limit:
                break
            if dropped == available:
                # Rendered counts can be nonmonotonic, so a skipped suffix may fit.
                for skipped in range(1, available):
                    if skipped not in sampled:
                        candidate = measure(skipped)
                        if candidate[2] <= limit:
                            return candidate
                return fit
            sampled.add(dropped)
            oversized, dropped = dropped, min(2 * dropped, available)

        # Counts can be nonmonotonic. Retain a measured fit and refine only this interval.
        while fit[0] - oversized > 1:
            middle = (fit[0] + oversized) // 2
            candidate = measure(middle)
            if candidate[2] <= limit:
                fit = candidate
            else:
                oversized = middle
        return fit

    def _planner_prefix(self, planner_context: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self._prompt},
            {"role": "system", "content": planner_context},
        ]

    def _bound_strategy_memory(
        self,
        ledger: list[str],
        summary: str,
        system: str,
        messages: list[dict[str, str]],
        diagnostics: list[str] | None = None,
    ) -> tuple[list[str], str]:
        """Limit private memory so it cannot crowd out the current decision."""
        if not ledger and not summary:
            return ledger, summary
        memory_ceiling = self._policy.memory_ceiling()
        memory_tokens = self._memory_tokens(summary, ledger)
        if memory_tokens <= memory_ceiling:
            return ledger, summary
        self._status("Thinking> reducing strategy context for planning quality")
        compacted = self._summarize_strategy_memory(
            system,
            messages,
            "Compress this private strategy memory into only unresolved "
            "constraints and anti-repetition guidance. Omit superseded details.\n"
            + self._memory(summary, ledger),
            diagnostics,
        )
        compacted_tokens = self._memory_tokens(compacted, [])
        if compacted_tokens > memory_ceiling:
            raise ChatCliError(
                "Private strategy memory remains too large after compression "
                f"({compacted_tokens} tokens > {memory_ceiling}-token strategy-memory ceiling)",
                hints=[
                    "Shorten previous private strategy guidance",
                    "Increase --ctx-size if the server supports a larger per-slot context window",
                    "Use --disable-thinking to use direct replies instead",
                ],
            )
        return [], compacted

    def _memory_tokens(self, summary: str, ledger: list[str]) -> int:
        return self._counter.count_message_tokens(
            [{"role": "system", "content": self._memory(summary, ledger)}],
            add_generation_prompt=False,
        )

    @staticmethod
    def _planner_context(system_message: str) -> str:
        """Build compact planner context from character settings, not reply rules."""
        _roleplay_contract, marker, character_profile = system_message.partition(
            _CHARACTER_PROFILE_MARKER
        )
        if marker:
            return (
                f"{_PLANNER_ROLEPLAY_CONTEXT}\n\nCHARACTER SETTINGS:\n{character_profile.strip()}"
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
        diagnostics: list[str] = []
        try:
            _, ledger, summary = self._prepare_memory(
                system_message, messages, strategy_ledger, strategy_summary, diagnostics
            )
        except ChatCliError as error:
            path = self._artifact(None, None, failure=str(error), diagnostics=diagnostics)
            if path is not None and error.log_path is None:
                raise ChatCliError(error.message, hints=error.hints, log_path=path) from error
            raise
        if diagnostics:
            self._artifact(None, None, diagnostics=diagnostics)
        return ThinkingMemory(strategy_summary=summary, strategy_ledger=tuple(ledger))

    def _prepare_memory(
        self,
        system_message: str,
        messages: list[dict[str, str]],
        ledger: list[str],
        summary: str,
        diagnostics: list[str],
    ) -> tuple[str, list[str], str]:
        planner_context = self._planner_context(system_message)
        ledger, summary = self._reduce(ledger, summary, planner_context, messages, diagnostics)
        ledger, summary = self._bound_strategy_memory(
            ledger, summary, planner_context, messages, diagnostics
        )
        return planner_context, ledger, summary

    def _reduce(
        self,
        ledger: list[str],
        summary: str,
        system: str,
        messages: list[dict[str, str]],
        diagnostics: list[str] | None = None,
    ) -> tuple[list[str], str]:
        if len(ledger) <= self._keep:
            return list(ledger), summary.strip()
        self._status("Thinking> reducing strategy context")
        older, kept = ledger[: -self._keep], ledger[-self._keep :]
        return kept, self._summarize_strategy_memory(
            system,
            messages,
            "Summarize older private strategies compactly. "
            f"Previous summary: {summary or '(none)'}\nStrategies:\n"
            + "\n".join(f"- {x}" for x in older),
            diagnostics,
        )

    def _summarize_strategy_memory(
        self,
        system: str,
        messages: list[dict[str, str]],
        task: str,
        diagnostics: list[str] | None,
    ) -> str:
        """Fit optional history around the actual strategy-memory request."""
        stage = ThinkingStage.MEMORY
        result = self._call(
            [{"role": "user", "content": task}],
            stage=stage,
            prefix=self._planner_prefix(system),
            history=messages,
            diagnostics=diagnostics,
        )
        if not result:
            raise ChatCliError(
                f"Private thinking {stage} returned an empty strategy summary",
                hints=[
                    "Try a model that reliably summarizes strategy memory",
                    "Use --disable-thinking",
                ],
            )
        return result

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
        *,
        stage: ThinkingStage,
        prefix: Sequence[dict[str, str]] = (),
        history: Sequence[dict[str, str]] = (),
        diagnostics: list[str] | None = None,
    ) -> str:
        """Return a confirmed completion within one stage attempt."""
        if diagnostics is None:
            diagnostics = []
        cap = remaining = self._policy.attempt_cap(stage)
        minimum = self._policy.stage_budget(stage).minimum
        if remaining < minimum:
            raise ChatCliError(
                f"--thinking-max-tokens ({remaining}) is too small for {stage} "
                f"(minimum: {minimum})",
                hints=[
                    f"Set --thinking-max-tokens to at least {minimum}",
                    "Use --disable-thinking",
                ],
            )
        partial = ""
        initial_history_count = len(history)
        for segment in range(1, MAX_THINKING_CONTINUATION_SEGMENTS + 1):
            continuation = []
            if partial:
                continuation = [
                    {"role": "assistant", "content": partial},
                    {
                        "role": "user",
                        "content": (
                            "Continue exactly where your previous response stopped. "
                            "Do not repeat any prior text; finish the requested answer."
                        ),
                    },
                ]
            detail = f"{stage} segment {segment}/{MAX_THINKING_CONTINUATION_SEGMENTS}"
            dropped, prompt, _ = self._fit_prompt(
                prefix, history, messages + continuation, self._policy.prompt_limit(minimum)
            )
            history = history[dropped:]
            value, finish_reason, grant = self._request(
                prompt,
                stage=stage,
                detail=detail,
                kept_optional=len(history),
                available_optional=initial_history_count,
                allowance=self._policy.request_allowance(stage, remaining),
                minimum=minimum,
                remaining=remaining,
                diagnostics=diagnostics,
            )
            if finish_reason == "stop":
                # A blank final segment cannot confirm the preceding partial answer.
                return self._join_segments(partial, value).strip() if value.strip() else ""

            remaining -= grant
            limits = []
            if not remaining:
                limits.append("cumulative allowance exhausted")
            if segment == MAX_THINKING_CONTINUATION_SEGMENTS:
                limits.append("segment limit exhausted")
            if limits:
                hints = [
                    "Shorten the thinking prompt, roleplay assets, or requested planning output",
                    "Increase --ctx-size if the server supports a larger per-slot context window",
                ]
                default_cap = self._policy.default_cap(stage)
                if cap < default_cap and not remaining:
                    hints.append(f"Raise --thinking-max-tokens up to {default_cap} for this stage")
                raise ChatCliError(
                    f"Private thinking {detail} was cut off before completion "
                    f"({', '.join(limits)}, cap={cap}, remaining={remaining}, last grant={grant})",
                    hints=hints,
                )
            if not value.strip():
                raise ChatCliError(
                    f"Private thinking {detail} cutoff made no progress "
                    f"(cap={cap}, remaining={remaining}, last grant={grant})",
                    hints=[
                        "Check the llama-server log",
                        "Try a model that reliably produces planning text",
                    ],
                )
            partial = self._join_segments(partial, value)
            minimum = 1
            self._status(
                f"Thinking> continuing planning response {segment}/"
                f"{MAX_THINKING_CONTINUATION_SEGMENTS - 1}"
            )
        raise AssertionError("unreachable")

    def _request(
        self,
        prompt: CompletionPrompt,
        *,
        stage: ThinkingStage,
        detail: str,
        kept_optional: int,
        available_optional: int,
        allowance: int,
        minimum: int,
        remaining: int,
        diagnostics: list[str],
    ) -> tuple[str, str, int]:
        context = self._policy.context_size
        capacity = CompletionAdmission(self._counter).evaluate(
            prompt,
            context_limit=context,
            requested_output=allowance,
            minimum_output=minimum,
        )
        count, grant = capacity.prompt_tokens, capacity.output_tokens
        ceiling = self._policy.prompt_ceiling()
        admitted = count <= ceiling and capacity.admitted
        diagnostics.append(
            f"- {detail}: cap={self._policy.attempt_cap(stage)}, remaining={remaining}, "
            f"prompt={count}, configured_override={self._policy.override}, "
            f"stage_target={self._policy.stage_budget(stage).target}, minimum_output={minimum}, "
            f"effective_output={grant if admitted else 0}, context={context}, "
            f"kept_optional={kept_optional}/{available_optional}, admitted={admitted}"
        )
        if not admitted:
            reason = (
                f"{count} prompt tokens > {ceiling} quality ceiling"
                if count > ceiling
                else f"{count} prompt + {minimum} required output > {context} context tokens"
            )
            raise ChatCliError(
                f"Private thinking {detail} cannot fit its measured required prompt ({reason})",
                hints=[
                    "Shorten the thinking prompt, roleplay assets, or strategy memory",
                    "Increase --ctx-size if the server supports a larger per-slot context window",
                ],
            )
        options = self._settings.to_request_options()
        options.update(temperature=min(0.35, self._settings.temperature), max_tokens=grant)
        started_at = time.perf_counter()
        response = self._client.post_json(
            "/v1/chat/completions",
            {"stream": False, **prompt.to_request_fields(), "id_slot": self._slot_id, **options},
        )
        elapsed = time.perf_counter() - started_at
        usage = response.get("usage") if isinstance(response, dict) else None
        generated = (
            usage.get("completion_tokens", "unknown") if isinstance(usage, dict) else "unknown"
        )
        diagnostics.append(
            f"- Completion {next(self._request_ids)}: {detail}, seconds={elapsed:.3f}, "
            f"prompt_tokens={count}, generated_tokens={generated}"
        )
        try:
            choices = response["choices"]
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError("expected a first choice in the choices list")
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            if finish_reason not in ("stop", "length"):
                raise ValueError(f"unconfirmed finish_reason {finish_reason!r}")
            message = choice.get("message")
            value = message.get("content") if isinstance(message, dict) else None
            if finish_reason == "stop" and not isinstance(value, str):
                raise ValueError("missing or non-string completed content")
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as error:
            raise ChatCliError(
                f"Private thinking {detail} returned an invalid completion ({error})",
                hints=[
                    "Check that llama-server reports a supported finish_reason",
                    "Check the llama-server log",
                ],
            ) from error
        return value if isinstance(value, str) else "", finish_reason, grant

    @staticmethod
    def _join_segments(previous: str, value: str) -> str:
        """Preserve boundary whitespace, using a space when neither side supplies it."""
        if previous and not (previous[-1].isspace() or value[0].isspace()):
            return previous + " " + value
        return previous + value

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
        attempt: int | None,
        base: list[dict[str, str]] | None,
        candidates: str = "",
        comparison: str = "",
        strategy: str = "",
        failure: str = "",
        *,
        diagnostics: list[str] | None = None,
        reviews: list[str] | None = None,
    ) -> Path | None:
        if not self._verbose or self._debug_dir is None:
            return None
        heading = (
            f"Thinking attempt {attempt}" if attempt is not None else "Strategy-memory maintenance"
        )
        if reviews is not None:
            heading = "Strategy review"
        text = f"# {heading}\n\n- slot: {self._slot_id}\n"
        if base is not None:
            text += f"\n## Projected base context\n\n{self._format_base_context(base)}\n"
        if diagnostics:
            text += "\n## Request budgets\n\n" + "\n".join(diagnostics) + "\n"
        if reviews is not None:
            for index, review in enumerate(reviews, start=1):
                text += f"\n## Review response {index}\n\n{review}\n"
        if candidates or comparison or strategy:
            text += (
                f"\n## Candidates\n\n{candidates}\n\n## Comparison\n\n{comparison}\n\n"
                f"## Condensed strategy\n\n{strategy}\n"
            )
        if failure:
            text += f"\n## Failure\n\n{failure}\n"
        artifact_path = self._debug_dir / f"thinking-{next(self._artifact_ids):04d}.md"
        try:
            self._debug_dir.mkdir(parents=True, exist_ok=True)
            artifact_path.write_text(text, encoding="utf-8")
        except (OSError, UnicodeError):
            # Verbose diagnostics must not override a plan or maintenance result.
            return None
        return artifact_path

    @staticmethod
    def _format_base_context(base: list[dict[str, str]]) -> str:
        """Render debug request messages as readable Markdown instead of a Python repr."""
        return "\n\n---\n\n".join(
            f"### {index}. {message['role'].title()} message\n\n{message['content']}"
            for index, message in enumerate(base, start=1)
        )
