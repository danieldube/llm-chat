"""Tests for context reduction utilities."""

# Complete budget fixtures make the arithmetic auditable at the assertion site.
# pylint: disable=too-many-locals,duplicate-code

from __future__ import annotations

import unittest

from llm_chat.context import ContextReducer, TokenBudgetPolicy, TokenBudgetSnapshot


class ContextReducerTests(unittest.TestCase):
    """Verify prompt assembly and history reduction behavior."""

    def test_zero_retention_summarizes_every_message(self) -> None:
        summary, retained = ContextReducer(keep_recent_messages=0).reduce(
            system_prompt="System",
            character_profile="Name: Alice",
            prior_conversation_summary="Prior memory",
            chat_history=[
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Last"},
            ],
            summarizer_or_context_limit=lambda prompt: prompt,
        )
        self.assertEqual(retained, [])
        self.assertIn("Prior memory", summary)
        self.assertIn("- User: First", summary)
        self.assertIn("- Assistant: Last", summary)

    def test_reduce_uses_template_prompt_with_existing_summary_and_turns(self) -> None:
        captured_prompt: str | None = None

        def summarize(prompt: str) -> str:
            nonlocal captured_prompt
            captured_prompt = prompt
            return (
                "# Conversation Summary\n- Updated\n\n"
                "# Open Threads\n- Thread\n\n"
                "# Stable Facts\n- Fact"
            )

        reducer = ContextReducer(keep_recent_messages=2)
        old_summary = "# Conversation Summary\n- Existing"
        history = [
            {"role": "user", "content": "I prefer tea over coffee."},
            {"role": "assistant", "content": "Noted. You prefer tea."},
            {"role": "user", "content": "What did we decide yesterday?"},
        ]

        new_summary, new_history = reducer.reduce(
            system_prompt="System",
            character_profile="Name: Alice",
            prior_conversation_summary=old_summary,
            chat_history=history,
            summarizer_or_context_limit=summarize,
        )

        self.assertIsNotNone(captured_prompt)
        prompt = captured_prompt or ""
        self.assertIn("Existing summary:", prompt)
        self.assertIn(old_summary, prompt)
        self.assertIn("New conversation turns:", prompt)
        self.assertIn("- User: I prefer tea over coffee.", prompt)
        self.assertEqual(new_summary.splitlines()[0], "# Conversation Summary")
        self.assertEqual(len(new_history), 2)

    def test_reduce_returns_original_history_when_context_fits(self) -> None:
        reducer = ContextReducer(keep_recent_messages=2)
        summary = ""
        history = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]

        new_summary, new_history = reducer.reduce(
            system_prompt="System",
            character_profile="Name: Alice",
            prior_conversation_summary=summary,
            chat_history=history,
            summarizer_or_context_limit=1000,
        )

        self.assertEqual(new_summary, summary)
        self.assertEqual(new_history, history)

    def test_reduce_falls_back_to_local_summary_when_no_summarizer(self) -> None:
        reducer = ContextReducer(keep_recent_messages=1)
        history = [
            {"role": "user", "content": "We promised to meet at dawn near the old bridge."},
            {"role": "assistant", "content": "I will be there."},
        ]

        new_summary, new_history = reducer.reduce(
            system_prompt="System",
            character_profile="Name: Alice",
            prior_conversation_summary="",
            chat_history=history,
            summarizer_or_context_limit=10,
        )

        self.assertIn("# Conversation Summary", new_summary)
        self.assertIn("# Open Threads", new_summary)
        self.assertIn("# Stable Facts", new_summary)
        self.assertEqual(new_history, [{"role": "assistant", "content": "I will be there."}])

    def test_reduction_uses_all_eligible_older_messages_for_the_rolling_summary(self) -> None:
        captured_prompt: str | None = None

        def summarize(prompt: str) -> str:
            nonlocal captured_prompt
            captured_prompt = prompt
            return (
                "# Conversation Summary\n- Updated\n\n"
                "# Open Threads\n- Thread\n\n"
                "# Stable Facts\n- Fact"
            )

        reducer = ContextReducer(keep_recent_messages=1)
        history = [
            {"role": "user", "content": "turn-1"},
            {"role": "assistant", "content": "turn-2"},
            {"role": "user", "content": "turn-3"},
            {"role": "assistant", "content": "turn-4"},
            {"role": "user", "content": "turn-5"},
        ]

        _summary, _history = reducer.reduce(
            system_prompt="System",
            character_profile="Name: Alice",
            prior_conversation_summary="",
            chat_history=history,
            summarizer_or_context_limit=summarize,
        )

        self.assertIsNotNone(captured_prompt)
        prompt = captured_prompt or ""
        self.assertIn("- User: turn-1", prompt)
        self.assertIn("- Assistant: turn-2", prompt)
        self.assertIn("- User: turn-3", prompt)
        self.assertIn("- Assistant: turn-4", prompt)


class TokenBudgetPolicyTests(unittest.TestCase):
    """Verify token budget snapshot evaluation and threshold behavior."""

    def test_requires_reduction_false_when_total_at_threshold(self) -> None:
        snapshot = TokenBudgetSnapshot(
            context_max_tokens=100,
            system_and_character_tokens=20,
            summary_tokens=10,
            history_tokens=20,
        )
        policy = TokenBudgetPolicy(reduction_threshold_ratio=0.5)

        self.assertFalse(policy.requires_reduction(snapshot))

    def test_requires_reduction_when_prompt_leaves_no_output_room(self) -> None:
        snapshot = TokenBudgetSnapshot(
            context_max_tokens=100,
            system_and_character_tokens=20,
            summary_tokens=10,
            history_tokens=60,
            prompt_tokens=100,
        )

        self.assertTrue(TokenBudgetPolicy().requires_reduction(snapshot))

    def test_requires_reduction_true_when_total_exceeds_threshold(self) -> None:
        snapshot = TokenBudgetSnapshot(
            context_max_tokens=120,
            system_and_character_tokens=30,
            summary_tokens=20,
            history_tokens=15,
        )
        policy = TokenBudgetPolicy(reduction_threshold_ratio=0.5)

        decision = policy.evaluate(snapshot)

        self.assertTrue(decision.requires_reduction)
        self.assertEqual(decision.threshold_tokens, 60)
        self.assertEqual(decision.total_tokens, 65)
        self.assertEqual(decision.overflow_tokens, 5)
        self.assertEqual(decision.headroom_tokens, 0)

    def test_snapshot_rejects_negative_component_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBudgetSnapshot(
                context_max_tokens=128,
                system_and_character_tokens=-1,
                summary_tokens=0,
                history_tokens=10,
            )

    def test_policy_rejects_out_of_range_threshold_ratio(self) -> None:
        with self.assertRaises(ValueError):
            TokenBudgetPolicy(reduction_threshold_ratio=0)
        with self.assertRaises(ValueError):
            TokenBudgetPolicy(reduction_threshold_ratio=1.1)


if __name__ == "__main__":
    unittest.main()
