"""Tests for workflow-level configuration decisions."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

from llm_chat.assets import GenerationSettings
from llm_chat.cli import _build_workflow_dependencies, parse_args
from llm_chat.context import LegacyContextReduction, ModelDrivenContextReduction
from llm_chat.runtime import LlmRuntime


class ThinkingContextBudgetTests(unittest.TestCase):
    def test_thinking_uses_the_server_slot_budget_without_a_separate_option(self) -> None:
        self.assertFalse(hasattr(parse_args([]), "thinking_context_max_tokens"))


class ContextReductionBootstrapTests(unittest.TestCase):
    def test_cli_selects_the_concrete_strategy_through_the_bootstrap(self) -> None:
        runtime = Mock(spec=LlmRuntime)
        settings = GenerationSettings(0.8, 0.9, 0.05, 1.1, 0.0, 0.0, 128)
        for arguments, expected in (
            ([], ModelDrivenContextReduction),
            (["--legacy-context-reduction"], LegacyContextReduction),
        ):
            with self.subTest(arguments=arguments):
                deps = _build_workflow_dependencies(
                    legacy_context_reduction=parse_args(arguments).legacy_context_reduction
                )
                self.assertIsInstance(deps.build_context_reduction(runtime, settings), expected)
