"""Chat runtime bundle created after llama.cpp startup or discovery."""

# LlmRuntime is a flat hand-off record. Nesting independently consumed resources would
# add arbitrary access layers without defining a stronger domain abstraction.
# pylint: disable=too-many-instance-attributes

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from llm_chat.server import ManagedServerClient, ServerOptions, SlotReservationHandle
from llm_chat.token_counter import LlamaCppTokenCounter


@dataclass(frozen=True, slots=True)
class LlmRuntime:
    """Runtime resources for interactive chat."""

    server_options: ServerOptions
    server_status: Literal["started", "reused"]
    client: ManagedServerClient
    token_counter: LlamaCppTokenCounter
    slot_id: int | None
    slot_reservation: SlotReservationHandle | None
    context_max_tokens: int
    per_slot_ctx_size: int = 0
    thinking_slot_id: int | None = None
    thinking_slot_reservation: SlotReservationHandle | None = None
