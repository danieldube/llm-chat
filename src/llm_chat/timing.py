"""Timing helpers for structured step-level debug traces."""

# This context-manager adapter has one purposeful public operation.
# pylint: disable=too-few-public-methods

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter


class StepTimingLogger:
    """Emit start/end timing markers for named steps through a provided sink."""

    def __init__(self, emit: Callable[[str], None], enabled: bool) -> None:
        self._emit = emit
        self._enabled = enabled

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Record elapsed time for one step."""
        if not self._enabled:
            yield
            return

        self._emit(f"starting with step {name}")
        started_at = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - started_at
            self._emit(f"  step {name} took {elapsed:.2f} seconds.")
