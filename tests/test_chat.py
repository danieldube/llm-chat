"""Tests for chat session streaming output behavior."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from typing import Any
from unittest.mock import patch

from llm_chat.assets import GenerationSettings, RoleplayAssets
import llm_chat.chat as chat_module
from llm_chat.chat import ChatSession
from llm_chat.server import HttpJsonClient


class ChatStreamingTests(unittest.TestCase):
    """Verify streaming terminal behavior for assistant responses."""

    def setUp(self) -> None:
        self.assets = RoleplayAssets(
            system_prompt="You are helpful",
            character_profile="Name: Alice\nRole: Assistant",
        )
        self.settings = GenerationSettings(
            temperature=0.8,
            top_p=0.9,
            min_p=0.05,
            repeat_penalty=1.1,
            presence_penalty=0.1,
            frequency_penalty=0.2,
            max_tokens=200,
        )

    def test_request_reply_streams_chunks_to_stdout(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Hello"
                yield " world"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not be used when stream emits chunks")

        session = ChatSession(self.assets, self.settings, MockClient("http://localhost:8080"))
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with redirect_stdout(stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Hello world")
        self.assertIn("Alice> Hello world", stream.getvalue())

    def test_request_reply_falls_back_when_stream_is_empty(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Fallback reply"}}]}

        session = ChatSession(self.assets, self.settings, MockClient("http://localhost:8080"))
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with redirect_stdout(stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Fallback reply")
        self.assertIn("Alice> Fallback reply", stream.getvalue())

    def test_run_only_renders_full_transcript_once_per_session_until_reset(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Hello"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Hello"}}]}

        session = ChatSession(self.assets, self.settings, MockClient("http://localhost:8080"))

        render_calls = 0
        original_render = session._render

        def counting_render() -> None:
            nonlocal render_calls
            render_calls += 1
            original_render()

        session._render = counting_render

        with (
            patch("builtins.input", side_effect=["hi", "/quit"]),
            redirect_stdout(io.StringIO()),
        ):
            session.run()

        self.assertEqual(render_calls, 1)

    def test_streaming_spinner_does_not_clear_completed_reply_line(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Long answer part 1"
                yield " and part 2"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not run for streamed output")

        class FakeSpinner:
            last_instance: "FakeSpinner | None" = None

            def __init__(self, prefix: str, interval_seconds: float = 0.1) -> None:
                self.prefix = prefix
                self.interval_seconds = interval_seconds
                self.enabled = True
                self.stop_calls: list[bool] = []
                FakeSpinner.last_instance = self

            def start(self) -> None:
                return

            def stop(self, clear_line: bool = False) -> None:
                self.stop_calls.append(clear_line)

        session = ChatSession(self.assets, self.settings, MockClient("http://localhost:8080"))
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with (
            patch.object(chat_module, "_ThinkingSpinner", FakeSpinner),
            redirect_stdout(stream),
        ):
            reply = session._request_reply()

        self.assertEqual(reply, "Long answer part 1 and part 2")
        self.assertIn("Alice> Long answer part 1 and part 2", stream.getvalue())
        self.assertIsNotNone(FakeSpinner.last_instance)
        self.assertEqual(FakeSpinner.last_instance.stop_calls, [True, False])


if __name__ == "__main__":
    unittest.main()



