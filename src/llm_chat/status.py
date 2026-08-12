"""Thread-safe transient status rendering for interactive chat."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable


class ChatStatusBar:
    """Render all transient chat activity on one prompt-safe terminal line."""

    def __init__(self, *, enabled: bool | None = None) -> None:
        self._enabled_override = enabled
        self._activities: dict[str, str] = {}
        self._input_active = False
        self._current_line_visible = False
        self._lock = threading.RLock()

    @property
    def enabled(self) -> bool:
        """Return whether ANSI status rendering is safe for the current streams."""
        if self._enabled_override is not None:
            return self._enabled_override
        return sys.stdin.isatty() and sys.stdout.isatty()

    def read_input(self, prompt: str, on_wait: Callable[[], None] | None = None) -> str:
        """Read one input line while reserving the following line for status updates."""
        if not self.enabled:
            if on_wait is not None:
                on_wait()
            return input(prompt)

        return self._read_tty_input(prompt, on_wait)

    def _read_tty_input(self, prompt: str, on_wait: Callable[[], None] | None) -> str:
        """Read from a TTY after placing the cursor above the reserved status row."""

        with self._lock:
            self._clear_current_line_locked()
            self._reserve_status_row_locked()
            print(prompt, end="", flush=True)
            self._input_active = True
            self._render_locked()
        try:
            return self._wait_for_tty_input(on_wait)
        finally:
            self._finish_tty_input()

    @staticmethod
    def _wait_for_tty_input(on_wait: Callable[[], None] | None) -> str:
        if on_wait is not None:
            on_wait()
        return input("")

    def _finish_tty_input(self) -> None:
        with self._lock:
            # Enter moves the cursor onto the reserved status row. Clear its old
            # contents, then keep unfinished work visible at the maintenance barrier.
            if self._activities:
                print("\r\033[2K", end="", flush=True)
            self._input_active = False
            self._current_line_visible = False
            self._render_locked()

    @staticmethod
    def _reserve_status_row_locked() -> None:
        """Allocate a real row below the input cursor before readline starts."""
        # A cursor-down escape alone does not allocate a terminal row. At the
        # bottom of a terminal, readline can consequently repaint that same row
        # and overwrite the status. Move down with CR/LF first (scrolling if
        # needed), then return to the now-stable prompt row.
        print("\r\n\033[1A\r", end="", flush=True)

    def update(self, message: str) -> None:
        """Add or replace one named activity parsed from ``Source> detail``."""
        source, detail = self._split_message(message)
        with self._lock:
            self._activities[source] = detail
            self._render_locked()

    def clear(self, source: str) -> None:
        """Remove one activity and redraw the remaining aggregate status."""
        with self._lock:
            self._activities.pop(source.rstrip(">: "), None)
            self._render_locked()

    def clear_all(self) -> None:
        """Remove every activity and clear the transient line."""
        with self._lock:
            self._activities.clear()
            self._render_locked()

    def _render_locked(self) -> None:
        if not self.enabled:
            return
        status = "  ·  ".join(f"{source}: {detail}" for source, detail in self._activities.items())
        if self._input_active:
            self._render_below_input_locked(status)
            return
        self._render_current_line_locked(status)

    @staticmethod
    def _render_below_input_locked(status: str) -> None:
        # Save the live input cursor, update the reserved row below it, and
        # restore the cursor without touching readline's editable buffer.
        print("\0337\033[1B\r\033[2K", end="")
        if status:
            print(f"\033[2m{status}\033[0m", end="")
        print("\0338", end="", flush=True)

    def _render_current_line_locked(self, status: str) -> None:
        self._clear_current_line_locked()
        if status:
            print(f"\r\033[2K\033[2m{status}\033[0m", end="", flush=True)
            self._current_line_visible = True

    def _clear_current_line_locked(self) -> None:
        if not self.enabled or not self._current_line_visible:
            return
        print("\r\033[2K", end="", flush=True)
        self._current_line_visible = False

    @staticmethod
    def _split_message(message: str) -> tuple[str, str]:
        source, separator, detail = message.partition(">")
        if separator and source.strip() and detail.strip():
            return source.strip(), detail.strip()
        return "Status", message.strip() or "working"
