"""Tests for snapshot-based parallel chat maintenance."""

# These tests intentionally exercise private orchestration barriers and immutable results.
# pylint: disable=no-self-use,protected-access,too-many-locals,too-many-statements
# pylint: disable=too-many-try-statements,unused-argument

from __future__ import annotations

import threading
import unittest
from typing import Any

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession, _PreparedContextCompression
from llm_chat.status import ChatStatusBar
from llm_chat.thinking import ThinkingMemory


class _TokenCounter:
    def count_text_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        return sum(self.count_text_tokens(message.get("content", "")) + 2 for message in messages)


class _Client:
    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path != "/v1/chat/completions":
            raise AssertionError(path)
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

    def test_context_and_thinking_compression_run_concurrently_without_mutating_state(self) -> None:
        context_started = threading.Event()
        thinking_started = threading.Event()
        release = threading.Event()

        def compact_thinking(**_kwargs: Any) -> ThinkingMemory:
            thinking_started.set()
            self.assertTrue(context_started.wait(1.0))
            self.assertTrue(release.wait(1.0))
            return ThinkingMemory("compressed strategy", ("newest",))

        session = self._session(planner=_Planner(compact_thinking))
        session._messages = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "latest answer"},
        ]
        session._strategy_ledger = ["oldest", "newest"]

        def compact_context(
            source_messages: tuple[tuple[str, str], ...], source_summary: str
        ) -> _PreparedContextCompression:
            context_started.set()
            self.assertTrue(thinking_started.wait(1.0))
            self.assertTrue(release.wait(1.0))
            return _PreparedContextCompression(
                source_messages,
                source_summary,
                "compressed conversation",
                source_messages[-1:],
            )

        session._prepare_context_compression = compact_context
        try:
            session._start_background_maintenance()
            self.assertTrue(context_started.wait(1.0))
            self.assertTrue(thinking_started.wait(1.0))
            self.assertEqual(session._messages[0]["content"], "old question")
            self.assertEqual(session._strategy_ledger, ["oldest", "newest"])

            release.set()
            session._finish_background_maintenance(apply=True)

            self.assertEqual(session._strategy_ledger, ["newest"])
            self.assertEqual(session._strategy_summary, "compressed strategy")
            self.assertIsNotNone(session._prepared_context_compression)
        finally:
            release.set()
            session._shutdown_background_maintenance()

    def test_prepared_conversation_result_preserves_exact_next_turn_keep_window(self) -> None:
        session = self._session()
        session._messages = [
            {"role": "user", "content": "old question " + ("detail " * 30)},
            {"role": "assistant", "content": "latest answer " + ("detail " * 30)},
        ]
        try:
            session._start_background_maintenance()
            session._finish_background_maintenance(apply=True)
            self.assertEqual(len(session._messages), 2)

            session._messages.append({"role": "user", "content": "new question"})
            request_messages = session._build_request_messages(
                session._assets.combined_system_message
            )

            self.assertIn("Background result", session._conversation_summary)
            self.assertEqual(
                session._messages,
                [
                    {"role": "assistant", "content": "latest answer " + ("detail " * 30)},
                    {"role": "user", "content": "new question"},
                ],
            )
            self.assertEqual(request_messages[-2:], session._messages)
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
            self.assertIsNone(session._prepared_context_compression)
        finally:
            session._shutdown_background_maintenance()


if __name__ == "__main__":
    unittest.main()
