"""Tests for request capacity calculations shared by completion workflows."""

import unittest
from unittest.mock import Mock

from llm_chat.completion import CompletionAdmission, CompletionCapacity
from llm_chat.token_counter import CompletionPrompt, CompletionPromptCounter


class CompletionAdmissionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.prompt = CompletionPrompt.from_messages([{"role": "user", "content": "Hello"}])
        self.counter = Mock(spec=CompletionPromptCounter)
        self.counter.count_completion_tokens.return_value = 75
        self.admission = CompletionAdmission(self.counter)

    def test_caps_output_after_reserving_context_room(self) -> None:
        capacity = self.admission.evaluate(
            self.prompt, context_limit=100, requested_output=50, reserved_tokens=5
        )

        self.assertEqual(capacity, CompletionCapacity(75, 20, 0))
        self.assertTrue(capacity.admitted)
        self.counter.count_completion_tokens.assert_called_once_with(self.prompt)

    def test_reports_shortfall_for_useful_minimum_and_overflow(self) -> None:
        for limit, output, shortfall in ((100, 25, 5), (70, 0, 35)):
            with self.subTest(limit=limit):
                capacity = self.admission.evaluate(
                    self.prompt, context_limit=limit, requested_output=50, minimum_output=30
                )
                self.assertEqual(capacity, CompletionCapacity(75, output, shortfall))
                self.assertFalse(capacity.admitted)
