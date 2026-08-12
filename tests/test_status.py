"""Tests for the prompt-safe aggregate chat status bar."""

# pylint: disable=too-many-locals

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from llm_chat.status import ChatStatusBar


class ChatStatusBarTests(unittest.TestCase):
    def test_non_tty_input_keeps_plain_prompt_and_suppresses_transient_status(self) -> None:
        status = ChatStatusBar(enabled=False)
        output = io.StringIO()

        with patch("builtins.input", return_value="hello") as read, redirect_stdout(output):
            value = status.read_input(
                "You> ",
                on_wait=lambda: status.update("Context> compressing conversation"),
            )

        self.assertEqual(value, "hello")
        read.assert_called_once_with("You> ")
        self.assertEqual(output.getvalue(), "")

    def test_tty_status_aggregates_parallel_activity_below_live_prompt(self) -> None:
        status = ChatStatusBar(enabled=True)
        output = io.StringIO()

        def start_work() -> None:
            status.update("Context> compressing conversation")
            status.update("Thinking> compressing strategy memory")

        with patch("builtins.input", return_value="hello") as read, redirect_stdout(output):
            value = status.read_input("You> ", on_wait=start_work)

        rendered = output.getvalue()
        self.assertEqual(value, "hello")
        read.assert_called_once_with("")
        self.assertIn("You> ", rendered)
        self.assertIn("Context: compressing conversation", rendered)
        self.assertIn("Thinking: compressing strategy memory", rendered)
        self.assertIn("\r\n\033[1A\rYou> ", rendered)
        self.assertIn("\0337\033[1B", rendered)
        self.assertLess(
            rendered.index("\r\n\033[1A\rYou> "),
            rendered.index("Context: compressing conversation"),
        )

    def test_clearing_one_activity_preserves_the_other(self) -> None:
        status = ChatStatusBar(enabled=True)
        output = io.StringIO()

        with redirect_stdout(output):
            status.update("Context> compressing conversation")
            status.update("Thinking> comparing strategies")
            status.clear("Context")

        self.assertTrue(output.getvalue().endswith("Thinking: comparing strategies\033[0m"))


if __name__ == "__main__":
    unittest.main()
