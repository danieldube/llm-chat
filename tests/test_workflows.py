"""Tests for workflow-level configuration decisions."""

from __future__ import annotations

import unittest

from llm_chat.workflows import _resolve_thinking_context_max_tokens


class ThinkingContextBudgetTests(unittest.TestCase):
    def test_default_uses_the_full_per_slot_context(self) -> None:
        self.assertEqual(_resolve_thinking_context_max_tokens(None, 4096), 4096)

    def test_explicit_context_budget_overrides_per_slot_context(self) -> None:
        self.assertEqual(_resolve_thinking_context_max_tokens(3200, 4096), 3200)

    def test_default_budget_remains_positive_for_an_unknown_slot_size(self) -> None:
        self.assertEqual(_resolve_thinking_context_max_tokens(None, 0), 1)
