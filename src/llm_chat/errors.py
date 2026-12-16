"""Error types and handling for llm-chat."""

from __future__ import annotations

from pathlib import Path


class ChatCliError(RuntimeError):
    """Raised when the CLI cannot complete a required operation.

    Attributes:
        message: Main error message describing what went wrong
        hints: List of actionable suggestions for the user
        log_path: Path to relevant log file if applicable
    """

    def __init__(
        self,
        message: str,
        hints: list[str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.message = message
        self.hints = hints or []
        self.log_path = log_path
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Format the error message with hints and log file reference."""
        parts = [self.message]

        if self.hints:
            parts.append("\nSuggestions:")
            for hint in self.hints:
                parts.append(f"  • {hint}")

        if self.log_path:
            parts.append(f"\nCheck the log file: {self.log_path}")

        return "".join(parts)

    def format_for_display(self, *, prefix: str) -> str:
        """Format the terminal message with one hint per line."""
        lines = [f"{prefix}{self.message}"]
        if self.hints:
            lines.append("")
            lines.extend(f"  {hint}" for hint in self.hints)
        if self.log_path:
            lines.extend(("", f"For more details, check: {self.log_path}"))
        return "\n".join(lines)

    @classmethod
    def from_exception(
        cls,
        message: str,
        exception: Exception,
        hints: list[str] | None = None,
        log_path: Path | None = None,
    ) -> ChatCliError:
        """Create a ChatCliError from another exception, preserving the chain."""
        error = cls(message, hints=hints, log_path=log_path)
        # Re-raise with the original exception as context
        raise error from exception
