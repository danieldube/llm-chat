"""Tests for snapshot-based parallel chat maintenance."""

# These tests intentionally exercise private orchestration barriers and immutable results.
# pylint: disable=no-self-use,protected-access,too-many-try-statements,unused-argument

from __future__ import annotations

import threading
import unittest
from typing import Any

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession
from llm_chat.status import ChatStatusBar
from llm_chat.thinking import ThinkingMemory
from llm_chat.token_counter import CompletionPrompt


class _TokenCounter:
    def count_text_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
        return self.count_message_tokens(
            prompt.to_request_fields()["messages"], add_generation_prompt=True
        )

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        return sum(self.count_text_tokens(message.get("content", "")) + 2 for message in messages)


class _Client:
    def __init__(self) -> None:
        self.summary_calls = 0

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path != "/v1/chat/completions":
            raise AssertionError(path)
        self.summary_calls += 1
        return {
            "choices": [
                {
                    "message": {"content": "# Conversation Summary\n- Background result"},
                    "finish_reason": "stop",
                }
            ]
        }

    def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
        raise AssertionError("visible generation is outside these tests")


class _Planner:
    def __init__(self, compact: Any) -> None:
        self._compact = compact

    @staticmethod
    def needs_memory_reduction(strategy_ledger: list[str]) -> bool:
        return len(strategy_ledger) > 1

    def compact_memory(self, **kwargs: Any) -> ThinkingMemory:
        return self._compact(**kwargs)


class BackgroundMaintenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assets = RoleplayAssets("Be helpful", "Name: Alice\nRole: Assistant")
        self.settings = GenerationSettings(0.7, 0.9, 0.05, 1.1, 0.0, 0.0, 200)

    def _session(self, *, planner: Any = None) -> ChatSession:
        return ChatSession(
            self.assets,
            self.settings,
            _Client(),
            context_max_tokens=500,
            context_reduction_threshold_ratio=0.1,
            context_keep_recent_messages=2,
            slot_id=0,
            token_counter=_TokenCounter(),
            thinking_planner=planner,
            status_bar=ChatStatusBar(enabled=False),
        )

    def test_background_maintenance_only_compacts_thinking_without_mutating_transcript(
        self,
    ) -> None:
        thinking_started = threading.Event()
        release = threading.Event()

        def compact_thinking(**_kwargs: Any) -> ThinkingMemory:
            thinking_started.set()
            self.assertTrue(release.wait(1.0))
            return ThinkingMemory("compressed strategy", ("newest",))

        session = self._session(planner=_Planner(compact_thinking))
        session._messages = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "latest answer"},
        ]
        session._strategy_ledger = ["oldest", "newest"]

        try:
            session._start_background_maintenance()
            self.assertTrue(thinking_started.wait(1.0))
            self.assertEqual(session._messages[0]["content"], "old question")
            self.assertEqual(session._strategy_ledger, ["oldest", "newest"])

            release.set()
            session._finish_background_maintenance(apply=True)

            self.assertEqual(session._strategy_ledger, ["newest"])
            self.assertEqual(session._strategy_summary, "compressed strategy")
            self.assertEqual(session._client.summary_calls, 0)
        finally:
            release.set()
            session._shutdown_background_maintenance()

    def test_completed_compression_cannot_replace_a_newer_snapshot(self) -> None:
        planner = _Planner(lambda **_: ThinkingMemory("stale summary", ("newest",)))
        session = self._session(planner=planner)
        session._messages = [{"role": "user", "content": "Current turn"}]
        session._strategy_ledger = ["oldest", "newest"]
        session._strategy_summary = "Existing summary"

        try:
            session._start_background_maintenance()
            self.assertIsNotNone(session._maintenance_batch)
            session._strategy_ledger.append("New strategy")
            session._finish_background_maintenance(apply=True)
            self.assertEqual(session._strategy_ledger, ["oldest", "newest", "New strategy"])
            self.assertEqual(session._strategy_summary, "Existing summary")
        finally:
            session._shutdown_background_maintenance()

    def test_under_budget_history_never_starts_conversation_compression(self) -> None:
        session = self._session()
        session._messages = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "latest answer"},
        ]
        try:
            session._start_background_maintenance()
            self.assertIsNone(session._maintenance_batch)
            self.assertEqual(session._client.summary_calls, 0)
            self.assertEqual(session._conversation_summary, "")
        finally:
            session._shutdown_background_maintenance()

    def test_discarded_background_work_cannot_replace_command_mutated_state(self) -> None:
        session = self._session()
        session._messages = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
        ]
        try:
            session._start_background_maintenance()
            session._discard_background_maintenance()
            session._messages.clear()

            self.assertEqual(session._messages, [])
            self.assertEqual(session._conversation_summary, "")
            self.assertIsNone(session._maintenance_batch)
        finally:
            session._shutdown_background_maintenance()


if __name__ == "__main__":
    unittest.main()
