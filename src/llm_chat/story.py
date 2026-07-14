"""One-shot story generation workflow."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

from llm_chat.assets import GenerationSettings, StoryAssets
from llm_chat.completion import CompletionClient, CompletionEngine
from llm_chat.errors import ChatCliError
from llm_chat.timing import StepTimingLogger
from llm_chat.token_counter import TokenCounter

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


class StoryGenerator:
    """Generate a complete standalone story from setting and facts in one request."""

    def __init__(
        self,
        assets: StoryAssets,
        generation_settings: GenerationSettings,
        client: CompletionClient,
        token_counter: TokenCounter,
        *,
        ctx_size: int,
        reserved_tokens: int = DEFAULT_STORY_RESERVED_TOKENS,
        max_tokens_override: int | None = None,
        target_usage_ratio: float = DEFAULT_STORY_TARGET_USAGE_RATIO,
        max_continuations: int | None = DEFAULT_STORY_MAX_CONTINUATIONS,
        slot_id: int | None = None,
        verbose: bool = False,
        debug_log_path: Path | None = None,
    ) -> None:
        if ctx_size <= 0:
            raise ValueError(f"ctx_size must be a positive integer, got {ctx_size}")
        if reserved_tokens <= 0:
            raise ValueError(f"reserved_tokens must be a positive integer, got {reserved_tokens}")
        if target_usage_ratio <= 0 or target_usage_ratio > 1:
            raise ValueError(
                "target_usage_ratio must be > 0 and <= 1, " f"got {target_usage_ratio}"
            )
        if max_continuations is not None and max_continuations < 0:
            raise ValueError(f"max_continuations must be >= 0, got {max_continuations}")
        self._assets = assets
        self._generation_settings = generation_settings
        self._client = client
        self._token_counter = token_counter
        self._ctx_size = ctx_size
        self._reserved_tokens = reserved_tokens
        self._max_tokens_override = max_tokens_override
        self._target_usage_ratio = target_usage_ratio
        self._max_continuations = max_continuations
        self._verbose = verbose
        self._debug_log_path = debug_log_path
        self._step_timing = StepTimingLogger(self._debug, enabled=self._verbose)
        self._context_snapshot_index = 0
        self._token_budget_index = 0
        self._completion_engine = CompletionEngine(client, generation_settings, slot_id=slot_id)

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
                budget = self.compute_budget(messages)

            with self._step_timing.step("story.generate.payload"):
                payload = self._completion_engine.build_payload(
                    messages,
                    stream=True,
                    max_tokens=budget.generation_tokens,
                )
                self._write_context_snapshot(messages, payload)
                self._write_token_budget_snapshot(budget, payload)
                self._debug_request_envelope(messages, budget, payload)

            with self._step_timing.step("story.generate.completion"):
                return self._generate_from_payload(payload, budget)

    def _generate_from_payload(self, payload: dict[str, object], budget: StoryBudget) -> str:
        """Execute one or more story requests, stream text to stdout, and return final story."""
        self._debug("Story generation started")
        generation_started_at = perf_counter()
        first_chunk_at: float | None = None
        chunk_count = 0
        chunks_started = False

        def write_stdout(delta: str) -> None:
            nonlocal chunks_started, first_chunk_at, chunk_count
            if first_chunk_at is None:
                first_chunk_at = perf_counter()
            chunk_count += 1
            print(delta, end="", flush=True)
            chunks_started = True

        result = self._completion_engine.complete_streaming(payload, on_delta=write_stdout)
        chunk_count = max(chunk_count, result.streamed_chunk_count)
        if result.used_fallback and result.text:
            print(result.text, end="", flush=True)
            chunks_started = True

        full_story = result.text
        final_finish_reason = result.finish_reason
        used_fallback = result.used_fallback
        fallback_seconds = result.fallback_seconds
        continuation_count = 0

        while self._max_continuations is None or continuation_count < self._max_continuations:
            generated_tokens_est = (
                self._token_counter.count_text_tokens(full_story) if full_story else 0
            )
            expected_min_tokens = max(1, int(budget.generation_tokens * self._target_usage_ratio))
            if generated_tokens_est >= expected_min_tokens:
                break
            if final_finish_reason not in CONTINUATION_ELIGIBLE_FINISH_REASONS:
                break

            remaining_tokens = max(0, budget.generation_tokens - generated_tokens_est)
            continuation_payload = self._build_continuation_payload(
                story_so_far=full_story,
                remaining_tokens=remaining_tokens,
            )
            if continuation_payload is None:
                break

            continuation_count += 1
            self._debug(
                "Story continuation started: "
                f"attempt={continuation_count}, generated_tokens_est={generated_tokens_est}, "
                f"expected_min_tokens={expected_min_tokens}, finish_reason={final_finish_reason}"
            )

            continuation_separator = self._continuation_paragraph_break(full_story)
            if continuation_separator:
                print(continuation_separator, end="", flush=True)
                chunks_started = True
                full_story += continuation_separator

            continuation_result = self._completion_engine.complete_streaming(
                continuation_payload,
                on_delta=write_stdout,
            )
            chunk_count = max(chunk_count, continuation_result.streamed_chunk_count)
            if continuation_result.used_fallback and continuation_result.text:
                print(continuation_result.text, end="", flush=True)
                chunks_started = True

            full_story += continuation_result.text
            final_finish_reason = continuation_result.finish_reason
            used_fallback = used_fallback or continuation_result.used_fallback
            if continuation_result.fallback_seconds is not None:
                fallback_seconds = (fallback_seconds or 0.0) + continuation_result.fallback_seconds

        if chunks_started and full_story and not full_story.endswith("\n"):
            print()
        self._log_generation_timing(
            reply=full_story,
            generation_started_at=generation_started_at,
            first_chunk_at=first_chunk_at,
            generation_finished_at=perf_counter(),
            chunk_count=chunk_count,
            used_fallback=used_fallback,
            fallback_seconds=fallback_seconds,
            finish_reason=final_finish_reason,
        )
        self._debug(f"Story output streamed to terminal: chars={len(full_story)}")
        self._warn_if_context_underused(
            reply=full_story,
            budget=budget,
            finish_reason=final_finish_reason,
        )
        return full_story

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
        reply_tokens_est = self._token_counter.count_text_tokens(reply) if reply else 0
        expected_min_tokens = max(1, int(budget.generation_tokens * self._target_usage_ratio))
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
            {"role": "system", "content": self._assets.system_prompt.strip()},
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

    def _build_continuation_payload(
        self,
        *,
        story_so_far: str,
        remaining_tokens: int,
    ) -> dict[str, object] | None:
        """Build a continuation payload sized to remaining story budget."""
        if remaining_tokens <= 0:
            return None
        messages = self._continuation_messages(story_so_far)
        prompt_tokens = self._token_counter.count_message_tokens(
            messages,
            add_generation_prompt=True,
        )
        available_generation_tokens = self._ctx_size - prompt_tokens - self._reserved_tokens
        if available_generation_tokens <= 0:
            self._debug(
                "Skipping continuation: continuation prompt leaves no generation room "
                f"(ctx_size={self._ctx_size}, prompt_tokens={prompt_tokens}, "
                f"reserved_tokens={self._reserved_tokens})"
            )
            return None

        continuation_max_tokens = min(remaining_tokens, available_generation_tokens)
        payload = self._completion_engine.build_payload(
            messages,
            stream=True,
            max_tokens=continuation_max_tokens,
        )
        self._debug(
            "Story continuation envelope: "
            f"prompt_tokens={prompt_tokens}, remaining_tokens={remaining_tokens}, "
            f"continuation_max_tokens={continuation_max_tokens}"
        )
        return payload

    def _continuation_paragraph_break(self, story_so_far: str) -> str:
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
            minimum_tokens = max(1, int(generation_tokens_hint * self._target_usage_ratio))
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
            f"{self._assets.setting.strip()}\n\n"
            "## Facts that must be respected\n"
            f"{self._assets.facts.strip()}\n"
        )
        return [
            {"role": "system", "content": self._assets.system_prompt.strip()},
            {"role": "user", "content": user_prompt},
        ]

    def compute_budget(self, messages: list[dict[str, str]]) -> StoryBudget:
        """Compute story generation tokens from the live context window."""
        prompt_tokens = self._token_counter.count_message_tokens(
            messages,
            add_generation_prompt=True,
        )
        available_generation_tokens = self._ctx_size - prompt_tokens - self._reserved_tokens
        if available_generation_tokens <= 0:
            required = prompt_tokens + self._reserved_tokens + 1
            raise ChatCliError(
                "Story prompt is too large for the configured context window",
                hints=[
                    f"Increase --ctx-size above {required} (current: {self._ctx_size})",
                    "Shorten the story setting or facts files so the prompt leaves room to write",
                    (
                        "Lower --story-reserved-tokens if you understand the risk of using less "
                        f"safety margin (current: {self._reserved_tokens})"
                    ),
                ],
            )

        if self._max_tokens_override is not None:
            if self._max_tokens_override > available_generation_tokens:
                raise ChatCliError(
                    "Requested story max tokens exceed the available context window",
                    hints=[
                        (
                            "Set --story-max-tokens to at most "
                            f"{available_generation_tokens} for this prompt"
                        ),
                        f"Increase --ctx-size above {self._ctx_size} to allow a longer story",
                        "Shorten the story setting or facts files to free generation tokens",
                    ],
                )
            generation_tokens = self._max_tokens_override
        else:
            generation_tokens = available_generation_tokens

        return StoryBudget(
            ctx_size=self._ctx_size,
            prompt_tokens=prompt_tokens,
            reserved_tokens=self._reserved_tokens,
            generation_tokens=generation_tokens,
        )

    def _write_context_snapshot(
        self,
        messages: list[dict[str, str]],
        payload: dict[str, object],
    ) -> None:
        """Write the complete story request context for verbose troubleshooting."""
        if not self._verbose or self._debug_log_path is None:
            return

        self._context_snapshot_index += 1
        context_path = (
            self._debug_log_path.parent
            / f"story-context-window-{self._context_snapshot_index:04d}.md"
        )
        context_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Story Context Window {self._context_snapshot_index:04d}",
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

    def _write_token_budget_snapshot(
        self,
        budget: StoryBudget,
        payload: dict[str, object],
    ) -> None:
        """Write story token budget diagnostics for verbose troubleshooting."""
        if not self._verbose or self._debug_log_path is None:
            return

        self._token_budget_index += 1
        budget_path = (
            self._debug_log_path.parent / f"story-token-budget-{self._token_budget_index:04d}.md"
        )
        budget_path.parent.mkdir(parents=True, exist_ok=True)

        max_tokens_override = (
            self._max_tokens_override if self._max_tokens_override is not None else "(none)"
        )
        estimated_total_tokens = budget.prompt_tokens + budget.generation_tokens
        lines = [
            f"# Story Token Budget {self._token_budget_index:04d}",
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

    def _log_generation_timing(
        self,
        *,
        reply: str,
        generation_started_at: float,
        first_chunk_at: float | None,
        generation_finished_at: float,
        chunk_count: int,
        used_fallback: bool,
        fallback_seconds: float | None,
        finish_reason: str | None,
    ) -> None:
        """Emit detailed story generation timing metrics for verbose debugging."""
        if not self._verbose:
            return

        total_seconds = max(0.0, generation_finished_at - generation_started_at)
        first_token_seconds = (
            max(0.0, first_chunk_at - generation_started_at) if first_chunk_at is not None else None
        )
        decode_seconds = (
            max(0.0, generation_finished_at - first_chunk_at)
            if first_chunk_at is not None
            else None
        )
        reply_tokens_est = self._token_counter.count_text_tokens(reply) if reply else 0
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
        fallback_value = f"{fallback_seconds:.2f}" if fallback_seconds is not None else "n/a"

        self._debug(
            "Story generation timing: "
            f"time_to_first_token_s={first_token_value}, "
            f"stream_decode_s={decode_value}, total_generation_s={total_seconds:.2f}, "
            f"tokens_streamed_est={reply_tokens_est}, "
            f"tokens_per_second_est={rate_value}, chunks_streamed={chunk_count}, "
            f"used_fallback={used_fallback}, fallback_request_s={fallback_value}, "
            f"finish_reason={finish_reason or 'n/a'}"
        )

    def _debug(self, message: str) -> None:
        """Append a debug line to the configured story debug log."""
        if self._debug_log_path is None:
            return
        self._debug_log_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")
        with self._debug_log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{timestamp}] {message}\n")
