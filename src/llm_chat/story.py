"""One-shot story generation workflow."""

# Shared prompt-artifact rendering intentionally uses the same Markdown wire format as
# chat diagnostics; centralizing it would couple otherwise independent workflows.
# pylint: disable=duplicate-code

# The snapshot and timing methods intentionally keep their formatting fields together so
# the emitted diagnostic documents remain easy to audit.
# pylint: disable=locally-disabled,suppressed-message,useless-suppression

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

from llm_chat.assets import GenerationSettings, StoryAssets
from llm_chat.completion import CompletionAdmission, CompletionClient, CompletionEngine
from llm_chat.errors import ChatCliError
from llm_chat.timing import StepTimingLogger
from llm_chat.token_counter import CompletionPrompt, TokenCounter

DEFAULT_STORY_RESERVED_TOKENS = 128
DEFAULT_STORY_TARGET_USAGE_RATIO = 0.8
DEFAULT_STORY_MAX_CONTINUATIONS: int | None = None
CONTINUATION_ELIGIBLE_FINISH_REASONS = frozenset({"stop", "eos", "eos_token"})


@dataclass(frozen=True, slots=True)
class StoryBudget:
    """Measured one-shot story prompt budget."""

    ctx_size: int
    prompt_tokens: int
    reserved_tokens: int
    generation_tokens: int


class StoryGeneratorOptions(NamedTuple):
    """Runtime options for one-shot story generation."""

    ctx_size: int
    reserved_tokens: int = DEFAULT_STORY_RESERVED_TOKENS
    max_tokens_override: int | None = None
    target_usage_ratio: float = DEFAULT_STORY_TARGET_USAGE_RATIO
    max_continuations: int | None = DEFAULT_STORY_MAX_CONTINUATIONS
    slot_id: int | None = None
    verbose: bool = False
    debug_log_path: Path | None = None


@dataclass(frozen=True, slots=True)
class _StoryDependencies:
    """Objects shared by the story generation steps."""

    assets: StoryAssets
    token_counter: TokenCounter
    admission: CompletionAdmission


@dataclass(slots=True)
class _FallbackState:
    """Fallback request metrics."""

    used: bool = False
    seconds: float | None = None


@dataclass(slots=True)
class _OutputState:
    """Stream output metrics."""

    chunk_count: int = 0
    started: bool = False
    first_chunk_at: float | None = None


@dataclass(slots=True)
class _GenerationState:
    """Mutable output and metrics collected during streamed generation."""

    full_story: str = ""
    finish_reason: str | None = None
    fallback: _FallbackState = field(default_factory=_FallbackState)
    output: _OutputState = field(default_factory=_OutputState)


class _GenerationTiming(NamedTuple):
    """Timing inputs for a completed story generation."""

    reply: str
    started_at: float
    first_chunk_at: float | None
    finished_at: float
    chunk_count: int
    used_fallback: bool
    fallback_seconds: float | None
    finish_reason: str | None


@dataclass(slots=True)
class _StoryDiagnostics:
    """Configuration and counters for story troubleshooting output."""

    verbose: bool
    log_path: Path | None
    context_snapshot_index: int = 0
    token_budget_index: int = 0


class StoryGenerator:
    """Generate a complete standalone story from setting and facts in one request."""

    def __init__(  # pylint: disable=too-many-arguments
        self,
        assets: StoryAssets,
        generation_settings: GenerationSettings,
        client: CompletionClient,
        token_counter: TokenCounter,
        *,
        options: StoryGeneratorOptions,
    ) -> None:
        self._validate_options(options)
        self._dependencies = _StoryDependencies(
            assets, token_counter, CompletionAdmission(token_counter)
        )
        self._options = options
        self._diagnostics = _StoryDiagnostics(options.verbose, options.debug_log_path)
        self._completion_engine = CompletionEngine(
            client, generation_settings, slot_id=options.slot_id
        )
        self._step_timing = StepTimingLogger(self._debug, enabled=options.verbose)

    @staticmethod
    def _validate_options(options: StoryGeneratorOptions) -> None:
        StoryGenerator._validate_positive_option("ctx_size", options.ctx_size)
        StoryGenerator._validate_positive_option("reserved_tokens", options.reserved_tokens)
        if not 0 < options.target_usage_ratio <= 1:
            raise ValueError(
                f"target_usage_ratio must be > 0 and <= 1, got {options.target_usage_ratio}"
            )
        if options.max_continuations is not None and options.max_continuations < 0:
            raise ValueError(f"max_continuations must be >= 0, got {options.max_continuations}")

    @staticmethod
    def _validate_positive_option(name: str, value: int) -> None:
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value}")

    def generate(self) -> str:
        """Generate, emit, and return a complete standalone story."""
        with self._step_timing.step("story.generate.total"):
            with self._step_timing.step("story.generate.prompt_assembly"):
                messages = self.build_messages()

            with self._step_timing.step("story.generate.budget_hint"):
                # First pass estimates available generation room so we can
                # add explicit length guidance.
                provisional_budget = self.compute_budget(messages)
                messages = self.build_messages(
                    generation_tokens_hint=provisional_budget.generation_tokens,
                )

            with self._step_timing.step("story.generate.budget"):
                prompt = CompletionPrompt.from_messages(messages)
                budget = self._compute_prompt_budget(prompt)

            with self._step_timing.step("story.generate.payload"):
                payload = self._completion_engine.build_payload(
                    prompt,
                    stream=True,
                    max_tokens=budget.generation_tokens,
                )
                self._write_context_snapshot(messages, payload)
                self._write_token_budget_snapshot(budget, payload)
                self._debug_request_envelope(messages, budget, payload)

            with self._step_timing.step("story.generate.completion"):
                return self._generate_from_payload(payload, budget)

    def _generate_from_payload(self, payload: dict[str, object], budget: StoryBudget) -> str:  # pylint: disable=too-many-locals
        """Execute one or more story requests, stream text to stdout, and return final story."""
        self._debug("Story generation started")
        generation_started_at = perf_counter()
        state = _GenerationState()
        self._complete_request(payload, state)
        continuation_count = 0

        while self._continuation_allowed(state, budget, continuation_count):
            generated_tokens = self._estimated_story_tokens(state.full_story)
            continuation_payload = self._build_continuation_payload(
                story_so_far=state.full_story,
                remaining_tokens=max(0, budget.generation_tokens - generated_tokens),
            )
            if continuation_payload is None:
                break

            continuation_count += 1
            self._debug_continuation(continuation_count, generated_tokens, budget, state)
            continuation_separator = self._continuation_paragraph_break(state.full_story)
            if continuation_separator:
                print(continuation_separator, end="", flush=True)
                state.output.started = True
                state.full_story += continuation_separator
            self._complete_request(continuation_payload, state)

        return self._finish_generation(state, budget, generation_started_at)

    def _finish_generation(
        self, state: _GenerationState, budget: StoryBudget, started_at: float
    ) -> str:
        if state.output.started and state.full_story and not state.full_story.endswith("\n"):
            print()
        self._log_generation_timing(
            _GenerationTiming(
                reply=state.full_story,
                started_at=started_at,
                first_chunk_at=state.output.first_chunk_at,
                finished_at=perf_counter(),
                chunk_count=state.output.chunk_count,
                used_fallback=state.fallback.used,
                fallback_seconds=state.fallback.seconds,
                finish_reason=state.finish_reason,
            )
        )
        self._debug(f"Story output streamed to terminal: chars={len(state.full_story)}")
        self._warn_if_context_underused(
            reply=state.full_story, budget=budget, finish_reason=state.finish_reason
        )
        return state.full_story

    def _complete_request(self, payload: dict[str, object], state: _GenerationState) -> None:
        """Stream one request and merge its result into the generation state."""
        result = self._completion_engine.complete_streaming(
            payload, on_delta=partial(self._write_delta, state)
        )
        state.output.chunk_count = max(state.output.chunk_count, result.streamed_chunk_count)
        if result.used_fallback and result.text:
            print(result.text, end="", flush=True)
            state.output.started = True
        state.full_story += result.text
        state.finish_reason = result.finish_reason
        state.fallback.used = state.fallback.used or result.used_fallback
        if result.fallback_seconds is not None:
            state.fallback.seconds = (state.fallback.seconds or 0.0) + result.fallback_seconds

    @staticmethod
    def _write_delta(state: _GenerationState, delta: str) -> None:
        if state.output.first_chunk_at is None:
            state.output.first_chunk_at = perf_counter()
        state.output.chunk_count += 1
        print(delta, end="", flush=True)
        state.output.started = True

    def _continuation_allowed(  # pylint: disable=too-many-locals
        self, state: _GenerationState, budget: StoryBudget, continuation_count: int
    ) -> bool:
        """Return whether the current result warrants another completion request."""
        limit = self._options.max_continuations
        if limit is not None and continuation_count >= limit:
            return False
        generated_tokens = self._estimated_story_tokens(state.full_story)
        expected_min_tokens = max(
            1, int(budget.generation_tokens * self._options.target_usage_ratio)
        )
        return (
            generated_tokens < expected_min_tokens
            and state.finish_reason in CONTINUATION_ELIGIBLE_FINISH_REASONS
        )

    def _estimated_story_tokens(self, story: str) -> int:
        return self._dependencies.token_counter.count_text_tokens(story) if story else 0

    def _debug_continuation(
        self, attempt: int, generated_tokens: int, budget: StoryBudget, state: _GenerationState
    ) -> None:
        expected_min_tokens = max(
            1, int(budget.generation_tokens * self._options.target_usage_ratio)
        )
        self._debug(
            "Story continuation started: "
            f"attempt={attempt}, generated_tokens_est={generated_tokens}, "
            f"expected_min_tokens={expected_min_tokens}, finish_reason={state.finish_reason}"
        )

    def _warn_if_context_underused(
        self,
        *,
        reply: str,
        budget: StoryBudget,
        finish_reason: str | None,
    ) -> None:
        """Warn when generation ends far below the expected budget usage target."""
        if finish_reason == "length":
            return
        reply_tokens_est = self._estimated_story_tokens(reply)
        expected_min_tokens = max(
            1, int(budget.generation_tokens * self._options.target_usage_ratio)
        )
        if reply_tokens_est >= expected_min_tokens:
            return
        print(
            (
                "warning: story generation ended before using most of the available context "
                f"window (estimated {reply_tokens_est}/{budget.generation_tokens} tokens)."
            ),
            file=sys.stderr,
        )
        print(
            "hint: re-run the app to retry the story generation with a fuller output.",
            file=sys.stderr,
        )

    def _continuation_messages(self, story_so_far: str) -> list[dict[str, str]]:
        """Build continuation request messages that preserve and extend the current draft."""
        return [
            {"role": "system", "content": self._dependencies.assets.system_prompt.strip()},
            {
                "role": "user",
                "content": (
                    "Continue the exact same story from the current endpoint. "
                    "Do not restart, recap, or add section headers. "
                    "Keep continuity with all established facts and details."
                ),
            },
            {"role": "assistant", "content": story_so_far},
            {
                "role": "user",
                "content": (
                    "Continue immediately from the final sentence and keep writing until the "
                    "remaining conflict is fully resolved. Output only story prose."
                ),
            },
        ]

    def _build_continuation_payload(  # pylint: disable=too-many-locals,assignment-from-no-return
        self,
        *,
        story_so_far: str,
        remaining_tokens: int,
    ) -> dict[str, object] | None:
        """Build a continuation payload sized to remaining story budget."""
        if remaining_tokens <= 0:
            return None
        prompt = CompletionPrompt.from_messages(self._continuation_messages(story_so_far))
        capacity = self._dependencies.admission.evaluate(
            prompt,
            context_limit=self._options.ctx_size,
            requested_output=remaining_tokens,
            reserved_tokens=self._options.reserved_tokens,
        )
        if not capacity.admitted:
            self._debug(
                "Skipping continuation: continuation prompt leaves no generation room "
                f"(ctx_size={self._options.ctx_size}, prompt_tokens={capacity.prompt_tokens}, "
                f"reserved_tokens={self._options.reserved_tokens})"
            )
            return None

        continuation_max_tokens = capacity.output_tokens
        payload = self._completion_engine.build_payload(
            prompt,
            stream=True,
            max_tokens=continuation_max_tokens,
        )
        self._debug(
            "Story continuation envelope: "
            f"prompt_tokens={capacity.prompt_tokens}, remaining_tokens={remaining_tokens}, "
            f"continuation_max_tokens={continuation_max_tokens}"
        )
        return payload

    @staticmethod
    def _continuation_paragraph_break(story_so_far: str) -> str:
        """Return separator needed to start continuation in a new paragraph."""
        if not story_so_far:
            return ""
        if story_so_far.endswith("\n\n"):
            return ""
        if story_so_far.endswith("\n"):
            return "\n"
        return "\n\n"

    def build_messages(
        self,
        *,
        generation_tokens_hint: int | None = None,
    ) -> list[dict[str, str]]:
        """Build the complete one-shot story prompt."""
        length_contract = ""
        if generation_tokens_hint is not None:
            minimum_tokens = max(1, int(generation_tokens_hint * self._options.target_usage_ratio))
            minimum_words = max(120, int(minimum_tokens * 0.75))
            length_contract = (
                "## Length requirement\n"
                "Use most of the available response budget for this single story.\n"
                f"Write at least about {minimum_tokens} tokens (roughly {minimum_words} words).\n"
                "Do not end early; continue until the core conflict is fully resolved.\n\n"
            )

        user_prompt = (
            "Write one complete standalone story using the full available response budget.\n\n"
            "Do not ask follow-up questions. Do not wait for more instructions. "
            "Do not continue an existing story.\n"
            "Respect every provided fact. If facts constrain the setting, treat them as canon.\n\n"
            f"{length_contract}"
            "## Setting\n"
            f"{self._dependencies.assets.setting.strip()}\n\n"
            "## Facts that must be respected\n"
            f"{self._dependencies.assets.facts.strip()}\n"
        )
        return [
            {"role": "system", "content": self._dependencies.assets.system_prompt.strip()},
            {"role": "user", "content": user_prompt},
        ]

    def compute_budget(  # pylint: disable=assignment-from-no-return
        self, messages: list[dict[str, str]]
    ) -> StoryBudget:
        """Compute story generation tokens from the live context window."""
        return self._compute_prompt_budget(CompletionPrompt.from_messages(messages))

    def _compute_prompt_budget(self, prompt: CompletionPrompt) -> StoryBudget:
        requested = self._options.max_tokens_override
        capacity = self._dependencies.admission.evaluate(
            prompt,
            context_limit=self._options.ctx_size,
            requested_output=self._options.ctx_size if requested is None else requested,
            minimum_output=1 if requested is None else requested,
            reserved_tokens=self._options.reserved_tokens,
        )
        prompt_tokens = capacity.prompt_tokens
        if not capacity.output_tokens:
            required = prompt_tokens + self._options.reserved_tokens + 1
            raise ChatCliError(
                "Story prompt is too large for the configured context window",
                hints=[
                    f"Increase --ctx-size above {required} (current: {self._options.ctx_size})",
                    "Shorten the story setting or facts files so the prompt leaves room to write",
                    (
                        "Lower --story-reserved-tokens if you understand the risk of using less "
                        f"safety margin (current: {self._options.reserved_tokens})"
                    ),
                ],
            )

        if not capacity.admitted:
            raise ChatCliError(
                "Requested story max tokens exceed the available context window",
                hints=[
                    f"Set --story-max-tokens to at most {capacity.output_tokens} for this prompt",
                    f"Increase --ctx-size above {self._options.ctx_size} to allow a longer story",
                    "Shorten the story setting or facts files to free generation tokens",
                ],
            )

        return StoryBudget(
            ctx_size=self._options.ctx_size,
            prompt_tokens=prompt_tokens,
            reserved_tokens=self._options.reserved_tokens,
            generation_tokens=capacity.output_tokens,
        )

    def _write_context_snapshot(  # pylint: disable=too-many-locals
        self,
        messages: list[dict[str, str]],
        payload: dict[str, object],
    ) -> None:
        """Write the complete story request context for verbose troubleshooting."""
        if not self._diagnostics.verbose or self._diagnostics.log_path is None:
            return

        self._diagnostics.context_snapshot_index += 1
        context_path = (
            self._diagnostics.log_path.parent
            / f"story-context-window-{self._diagnostics.context_snapshot_index:04d}.md"
        )
        context_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Story Context Window {self._diagnostics.context_snapshot_index:04d}",
            "",
            "Endpoint: `/v1/chat/completions`",
            "",
            "## Request Options",
            "",
            f"- stream: {payload.get('stream')}",
            f"- max_tokens: {payload.get('max_tokens')}",
            f"- temperature: {payload.get('temperature')}",
            f"- top_p: {payload.get('top_p')}",
            f"- min_p: {payload.get('min_p')}",
            f"- stop: {payload.get('stop')}",
            f"- id_slot: {payload.get('id_slot', '(none)')}",
            "",
            "## Messages",
            "",
        ]
        for index, message in enumerate(messages, start=1):
            role = message.get("role", "unknown")
            content = message.get("content", "")
            lines.append(f"### [{index}] role={role}")
            lines.append("")
            if content:
                lines.append("```")
                lines.extend(content.splitlines())
                lines.append("```")
            else:
                lines.append("`<empty>`")
            lines.append("")

        context_path.write_text("\n".join(lines), encoding="utf-8")

    def _write_token_budget_snapshot(  # pylint: disable=too-many-locals
        self,
        budget: StoryBudget,
        payload: dict[str, object],
    ) -> None:
        """Write story token budget diagnostics for verbose troubleshooting."""
        if not self._diagnostics.verbose or self._diagnostics.log_path is None:
            return

        self._diagnostics.token_budget_index += 1
        budget_path = (
            self._diagnostics.log_path.parent
            / f"story-token-budget-{self._diagnostics.token_budget_index:04d}.md"
        )
        budget_path.parent.mkdir(parents=True, exist_ok=True)

        max_tokens_override = (
            self._options.max_tokens_override
            if self._options.max_tokens_override is not None
            else "(none)"
        )
        estimated_total_tokens = budget.prompt_tokens + budget.generation_tokens
        lines = [
            f"# Story Token Budget {self._diagnostics.token_budget_index:04d}",
            "",
            f"- ctx_size: {budget.ctx_size}",
            f"- prompt_tokens: {budget.prompt_tokens}",
            f"- reserved_tokens: {budget.reserved_tokens}",
            f"- story_max_tokens_override: {max_tokens_override}",
            f"- final_generation_tokens: {budget.generation_tokens}",
            f"- request_max_tokens: {payload.get('max_tokens')}",
            f"- estimated_total_tokens: {estimated_total_tokens}",
            f"- headroom_after_prompt_and_generation: {budget.ctx_size - estimated_total_tokens}",
        ]
        budget_path.write_text("\n".join(lines), encoding="utf-8")

    def _debug_request_envelope(
        self,
        messages: list[dict[str, str]],
        budget: StoryBudget,
        payload: dict[str, object],
    ) -> None:
        """Write compact story request diagnostics to the debug log."""
        self._debug(
            "Story request envelope: "
            f"message_count={len(messages)}, prompt_tokens={budget.prompt_tokens}, "
            f"ctx_size={budget.ctx_size}, reserved_tokens={budget.reserved_tokens}, "
            f"generation_tokens={budget.generation_tokens}, "
            f"request_max_tokens={payload.get('max_tokens')}, "
            f"estimated_total_tokens={budget.prompt_tokens + budget.generation_tokens}"
        )

    def _log_generation_timing(  # pylint: disable=too-many-locals
        self, timing: _GenerationTiming
    ) -> None:
        """Emit detailed story generation timing metrics for verbose debugging."""
        if not self._diagnostics.verbose:
            return

        total_seconds = max(0.0, timing.finished_at - timing.started_at)
        first_token_seconds = (
            max(0.0, timing.first_chunk_at - timing.started_at)
            if timing.first_chunk_at is not None
            else None
        )
        decode_seconds = (
            max(0.0, timing.finished_at - timing.first_chunk_at)
            if timing.first_chunk_at is not None
            else None
        )
        reply_tokens_est = self._estimated_story_tokens(timing.reply)
        tokens_per_second_est = (
            (reply_tokens_est / decode_seconds)
            if decode_seconds is not None and decode_seconds > 0 and reply_tokens_est > 0
            else None
        )

        first_token_value = (
            f"{first_token_seconds:.2f}" if first_token_seconds is not None else "n/a"
        )
        decode_value = f"{decode_seconds:.2f}" if decode_seconds is not None else "n/a"
        rate_value = f"{tokens_per_second_est:.2f}" if tokens_per_second_est is not None else "n/a"
        fallback_value = (
            f"{timing.fallback_seconds:.2f}" if timing.fallback_seconds is not None else "n/a"
        )

        self._debug(
            "Story generation timing: "
            f"time_to_first_token_s={first_token_value}, "
            f"stream_decode_s={decode_value}, total_generation_s={total_seconds:.2f}, "
            f"tokens_streamed_est={reply_tokens_est}, "
            f"tokens_per_second_est={rate_value}, chunks_streamed={timing.chunk_count}, "
            f"used_fallback={timing.used_fallback}, fallback_request_s={fallback_value}, "
            f"finish_reason={timing.finish_reason or 'n/a'}"
        )

    def _debug(self, message: str) -> None:
        """Append a debug line to the configured story debug log."""
        if self._diagnostics.log_path is None:
            return
        self._diagnostics.log_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")
        with self._diagnostics.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{timestamp}] {message}\n")
