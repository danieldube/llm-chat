"""Shared runtime bundle created after llama.cpp startup/discovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from llm_chat.server import ManagedServerClient, ServerOptions, SlotReservationHandle
from llm_chat.token_counter import LlamaCppTokenCounter


@dataclass(frozen=True, slots=True)
class LlmRuntime:
    """Runtime resources shared by chat and one-shot story workflows."""

    server_options: ServerOptions
    server_status: Literal["started", "reused"]
    client: ManagedServerClient
    token_counter: LlamaCppTokenCounter
    slot_id: int | None
    slot_reservation: SlotReservationHandle | None
    ctx_size: int
    context_max_tokens: int
