"""Shared chat-completion request helpers for llama.cpp-backed workflows."""

# CompletionEngine exposes the llama.cpp completion vocabulary as a small façade; the
# streaming state machine is clearer as one ordered protocol than as callback fragments.
# pylint: disable=too-complex,too-many-branches,too-many-instance-attributes,too-many-locals
# pylint: disable=too-many-nested-blocks,too-many-public-methods,too-many-statements
# pylint: disable=too-many-try-statements,duplicate-code

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError
from llm_chat.token_counter import CompletionPrompt, CompletionPromptCounter

DEFAULT_STOP_SEQUENCES = ("<|im_end|>",)


class CompletionClient(Protocol):
    """Minimal HTTP interface required by CompletionEngine."""

    def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any: ...

    def post_json(self, path: str, payload: dict[str, Any]) -> Any: ...


@dataclass(frozen=True, slots=True)
class CompletionCapacity:
    """Rendered prompt tokens, output grant, and shortfall against the required minimum."""

    prompt_tokens: int
    output_tokens: int
    shortfall: int

    @property
    def admitted(self) -> bool:
        return not self.shortfall


# Admission has one operation with explicit, independent budget inputs.
class CompletionAdmission:  # pylint: disable=too-few-public-methods
    """Evaluate the exact prompt before a workflow sends a completion."""

    def __init__(self, counter: CompletionPromptCounter) -> None:
        self._counter = counter

    def evaluate(  # pylint: disable=too-many-arguments
        self,
        prompt: CompletionPrompt,
        *,
        context_limit: int | None,
        requested_output: int,
        minimum_output: int = 1,
        reserved_tokens: int = 0,
    ) -> CompletionCapacity:
        prompt_tokens = self._counter.count_completion_tokens(prompt)
        available_output = requested_output
        if context_limit is not None:
            output_room = context_limit - prompt_tokens - reserved_tokens
            available_output = min(requested_output, output_room)
        return CompletionCapacity(
            prompt_tokens=prompt_tokens,
            output_tokens=max(0, available_output),
            shortfall=max(0, minimum_output - available_output),
        )


@dataclass(frozen=True, slots=True)
class CompletionResult:
    """Completed model output plus finish metadata."""

    text: str
    finish_reason: str | None
    used_fallback: bool = False
    fallback_seconds: float | None = None
    streamed_chunk_count: int = 0
    streamed_delta_count: int = 0


class CompletionEngine:
    """Build and execute OpenAI-compatible llama.cpp chat-completion requests."""

    def __init__(
        self,
        client: CompletionClient,
        generation_settings: GenerationSettings,
        *,
        slot_id: int | None = None,
        stop_sequences: tuple[str, ...] = DEFAULT_STOP_SEQUENCES,
    ) -> None:
        self._client = client
        self._generation_settings = generation_settings
        self._slot_id = slot_id
        self._stop_sequences = stop_sequences

    @property
    def stop_sequences(self) -> tuple[str, ...]:
        """Return configured stop sequences filtered from generated output."""
        return self._stop_sequences

    def generation_request_options(self, *, max_tokens: int | None = None) -> dict[str, object]:
        """Return generation options with optional per-request max-token override."""
        options: dict[str, object] = dict(self._generation_settings.to_request_options())
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        options["stop"] = list(self._stop_sequences)
        return options

    def build_payload(
        self,
        prompt: CompletionPrompt,
        *,
        stream: bool = True,
        max_tokens: int | None = None,
    ) -> dict[str, object]:
        """Build an OpenAI-compatible chat-completions payload."""
        payload: dict[str, object] = {
            "stream": stream,
            **prompt.to_request_fields(),
            **self.generation_request_options(max_tokens=max_tokens),
        }
        if self._slot_id is not None:
            payload["id_slot"] = self._slot_id
        return payload

    def complete_streaming(
        self,
        payload: dict[str, object],
        *,
        on_delta: Callable[[str], None] | None = None,
    ) -> CompletionResult:
        """Stream a completion, filtering stop sequences before deltas reach the caller."""
        chunks: list[str] = []
        chunk_count = 0
        streamed_delta_count = 0
        pending_delta = ""

        for delta in self._client.post_json_stream("/v1/chat/completions", payload):
            streamed_delta_count += 1
            delta, pending_delta, stop_seen = self.consume_stop_filtered_delta(
                pending=pending_delta,
                delta=str(delta),
            )
            if stop_seen and not delta:
                break
            if delta:
                if on_delta is not None:
                    on_delta(delta)
                chunks.append(delta)
                chunk_count += 1
            if stop_seen:
                break

        if pending_delta:
            if on_delta is not None:
                on_delta(pending_delta)
            chunks.append(pending_delta)
            chunk_count += 1

        reply = self.strip_trailing_stop_sequences("".join(chunks))
        if reply:
            return CompletionResult(
                text=reply,
                finish_reason=self.last_stream_finish_reason(),
                streamed_chunk_count=chunk_count,
                streamed_delta_count=streamed_delta_count,
            )

        if streamed_delta_count > 0:
            raise ChatCliError(
                "llama-server returned only stop tokens for the completion",
                hints=[
                    "Try again with a shorter or more direct prompt",
                    "Check whether the selected model's chat template matches llama.cpp",
                    "See logs: generated/llama-server.log",
                ],
            )

        reply, finish_reason, fallback_seconds = self.fallback_non_stream_reply(payload)
        return CompletionResult(
            text=reply,
            finish_reason=finish_reason,
            used_fallback=True,
            fallback_seconds=fallback_seconds,
            streamed_chunk_count=chunk_count,
            streamed_delta_count=streamed_delta_count,
        )

    def fallback_non_stream_reply(
        self, payload: dict[str, object]
    ) -> tuple[str, str | None, float | None]:
        """Request a non-stream reply and parse OpenAI-compatible response body."""
        non_stream_payload = dict(payload)
        non_stream_payload["stream"] = False
        fallback_started_at = time.perf_counter()
        response = self._client.post_json("/v1/chat/completions", non_stream_payload)
        fallback_seconds = time.perf_counter() - fallback_started_at
        try:
            choice = response["choices"][0]
            reply = self.strip_trailing_stop_sequences(str(choice["message"]["content"]))
            finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        except (KeyError, IndexError, TypeError) as error:
            raise ChatCliError(
                f"Unexpected response format from llama-server: {response}",
                hints=[
                    "Response structure doesn't match OpenAI format",
                    "Check that llama-server is the correct version",
                    "Check generation_params.json for invalid settings",
                    "See logs: generated/llama-server.log",
                ],
            ) from error
        return reply, finish_reason, fallback_seconds

    def consume_stop_filtered_delta(
        self,
        *,
        pending: str,
        delta: str,
    ) -> tuple[str, str, bool]:
        """Filter stop sequences from streamed text before it reaches output."""
        buffer = f"{pending}{delta}"
        stop_index = self.first_stop_sequence_index(buffer)
        if stop_index is not None:
            return buffer[:stop_index], "", True

        pending_length = self.stop_sequence_prefix_suffix_length(buffer)
        if not pending_length:
            return buffer, "", False
        return buffer[:-pending_length], buffer[-pending_length:], False

    def first_stop_sequence_index(self, text: str) -> int | None:
        """Return the first index of any configured stop sequence in text."""
        indexes = [
            index
            for stop_sequence in self._stop_sequences
            if (index := text.find(stop_sequence)) >= 0
        ]
        return min(indexes) if indexes else None

    def stop_sequence_prefix_suffix_length(self, text: str) -> int:
        """Return chars to hold back because they may be the start of a stop sequence."""
        max_length = 0
        for stop_sequence in self._stop_sequences:
            max_prefix_length = min(len(stop_sequence) - 1, len(text))
            for length in range(1, max_prefix_length + 1):
                if text.endswith(stop_sequence[:length]):
                    max_length = max(max_length, length)
        return max_length

    def strip_trailing_stop_sequences(self, text: str) -> str:
        """Remove leaked trailing stop tokens from completed text."""
        cleaned = text.strip()
        while True:
            for stop_sequence in self._stop_sequences:
                if cleaned.endswith(stop_sequence):
                    cleaned = cleaned[: -len(stop_sequence)].rstrip()
                    break
            else:
                return cleaned

    def last_stream_finish_reason(self) -> str | None:
        """Read finish reason metadata from clients that expose it."""
        finish_reason = getattr(self._client, "last_stream_finish_reason", None)
        return finish_reason if isinstance(finish_reason, str) else None
