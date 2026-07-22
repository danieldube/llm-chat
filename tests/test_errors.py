"""Tests for error handling."""

# Similar error fixtures intentionally document consistent presentation contracts.
# pylint: disable=duplicate-code

from __future__ import annotations

import unittest
from pathlib import Path

from llm_chat.errors import ChatCliError


class ChatCliErrorTests(unittest.TestCase):
    """Test ChatCliError exception class."""

    def test_error_with_hints_formats_message(self) -> None:
        error = ChatCliError(
            "Something went wrong",
            hints=["Try this", "Or try that"],
        )
        formatted = str(error)
        self.assertIn("Something went wrong", formatted)
        self.assertIn("Try this", formatted)
        self.assertIn("Or try that", formatted)

    def test_error_with_log_path_includes_reference(self) -> None:
        log_path = Path("/tmp/server.log")
        error = ChatCliError(
            "Server failed",
            hints=["Check logs"],
            log_path=log_path,
        )
        formatted = str(error)
        self.assertIn(str(log_path), formatted)

    def test_error_message_property_accessible(self) -> None:
        msg = "Test message"
        error = ChatCliError(msg, hints=["hint1"])
        self.assertEqual(error.message, msg)
        self.assertEqual(error.hints, ["hint1"])


if __name__ == "__main__":
    unittest.main()
