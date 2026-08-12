"""Tests for workflow-level configuration decisions."""

from __future__ import annotations

import unittest

from llm_chat.cli import parse_args


class ThinkingContextBudgetTests(unittest.TestCase):
    def test_thinking_uses_the_server_slot_budget_without_a_separate_option(self) -> None:
        self.assertFalse(hasattr(parse_args([]), "thinking_context_max_tokens"))
