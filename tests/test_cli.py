"""Tests for CLI argument parsing."""

from __future__ import annotations

import unittest

from llm_chat.cli import parse_args


class CliValidationTests(unittest.TestCase):
    """Test CLI argument parsing and validation."""

    def test_parse_args_rejects_non_positive_port(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--port", "0"])


if __name__ == "__main__":
    unittest.main()

