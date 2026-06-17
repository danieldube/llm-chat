"""Tests for chat session streaming output behavior."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from llm_chat.assets import GenerationSettings, RoleplayAssets
import llm_chat.chat as chat_module
from llm_chat.chat import ChatSession
from llm_chat.history import ChatHistoryRepository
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

    def test_request_reply_injects_summary_when_context_is_trimmed(self) -> None:
        class MockClient(HttpJsonClient):
            last_payload: dict[str, Any] | None = None

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                MockClient.last_payload = payload
                yield "Trimmed"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Trimmed"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            context_max_tokens=140,
            summary_max_tokens=30,
            context_keep_recent_messages=1,
        )
        session._messages = [
            {"role": "user", "content": "Turn one " + ("detail " * 40)},
            {"role": "assistant", "content": "Reply one " + ("detail " * 40)},
            {"role": "user", "content": "Turn two " + ("detail " * 40)},
            {"role": "assistant", "content": "Reply two " + ("detail " * 40)},
            {"role": "user", "content": "Final question with details " + ("detail " * 20)},
        ]

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(reply, "Trimmed")
        self.assertIsNotNone(MockClient.last_payload)
        sent_messages = MockClient.last_payload["messages"]
        self.assertGreaterEqual(len(sent_messages), 2)
        self.assertTrue(
            any(
                message["role"] == "system"
                and "Conversation summary (earlier turns):" in message["content"]
                for message in sent_messages
            )
        )
        self.assertEqual(
            sent_messages[-1]["content"], "Final question with details " + ("detail " * 20)
        )

    def test_context_compression_writes_detailed_debug_log(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Compressed"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Compressed"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                debug_log_path=debug_log,
                context_max_tokens=140,
                summary_max_tokens=30,
                context_keep_recent_messages=1,
            )
            session._messages = [
                {"role": "user", "content": "Turn one " + ("detail " * 40)},
                {"role": "assistant", "content": "Reply one " + ("detail " * 40)},
                {"role": "user", "content": "Turn two " + ("detail " * 40)},
                {"role": "assistant", "content": "Reply two " + ("detail " * 40)},
                {"role": "user", "content": "Final question with details " + ("detail " * 20)},
            ]

            with redirect_stdout(io.StringIO()):
                reply = session._request_reply()

            self.assertEqual(reply, "Compressed")
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("Context assembly:", trace)
            self.assertIn("Recent-window selection:", trace)
            self.assertIn("Summary draft:", trace)
            self.assertIn("Context compression applied:", trace)
            self.assertIn("Request envelope:", trace)
            self.assertIn("compression_ratio_est=", trace)
            self.assertIn("history_token_savings_est=", trace)

    def test_request_reply_auto_continues_when_stream_hits_length_limit(self) -> None:
        class MockClient(HttpJsonClient):
            def __init__(self, base_url: str) -> None:
                super().__init__(base_url)
                self.calls = 0
                self.payloads: list[dict[str, Any]] = []

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self.calls += 1
                self.payloads.append(payload)
                if self.calls == 1:
                    self._last_stream_finish_reason = "length"
                    yield "And while I must admit: my fascination with these stories is growing"
                    return
                self._last_stream_finish_reason = "stop"
                yield " by leaps and bounds, remember - my job is not to get distracted."

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not run in this test")

        client = MockClient("http://localhost:8080")
        session = ChatSession(self.assets, self.settings, client)
        session._messages.append({"role": "user", "content": "Tell me more"})

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(client.calls, 2)
        self.assertIn("job is not to get distracted", reply)
        self.assertTrue(any(msg["role"] == "user" for msg in client.payloads[1]["messages"]))

    def test_request_reply_continuation_deduplicates_repeated_prefix(self) -> None:
        first_segment = "A long answer begins with useful context and details"

        class MockClient(HttpJsonClient):
            def __init__(self, base_url: str) -> None:
                super().__init__(base_url)
                self.calls = 0

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self.calls += 1
                if self.calls == 1:
                    self._last_stream_finish_reason = "length"
                    yield first_segment
                    return
                self._last_stream_finish_reason = "stop"
                yield f"{first_segment} before ending with the final point."

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not run in this test")

        client = MockClient("http://localhost:8080")
        session = ChatSession(self.assets, self.settings, client)
        session._messages.append({"role": "user", "content": "Tell me everything"})

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(client.calls, 2)
        self.assertEqual(
            reply,
            "A long answer begins with useful context and details "
            "before ending with the final point.",
        )

    def test_verbose_mode_does_not_print_context_window_to_stderr(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Verbose"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Verbose"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            verbose=True,
        )
        session._messages.append({"role": "user", "content": "Hello there"})

        stdout_stream = io.StringIO()
        stderr_stream = io.StringIO()
        with redirect_stdout(stdout_stream), redirect_stderr(stderr_stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Verbose")
        stderr_output = stderr_stream.getvalue()
        self.assertEqual(stderr_output, "")

    def test_verbose_mode_writes_full_request_context_window_to_debug_log(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Logged"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Logged"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                debug_log_path=debug_log,
                verbose=True,
            )
            session._messages.append({"role": "user", "content": "Please log this context"})

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                reply = session._request_reply()

            self.assertEqual(reply, "Logged")
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("Request context window sent to /v1/chat/completions", trace)
            self.assertIn("role=system", trace)
            self.assertIn("You are helpful", trace)
            self.assertIn("role=user", trace)
            self.assertIn("Please log this context", trace)
            self.assertIn("End request context window", trace)


class ChatSwitchingTests(unittest.TestCase):
    """Verify chat switching and persistence commands."""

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

    def test_newchat_and_switch_commands_change_active_history(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "reply"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "reply"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            history_repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            first_chat_id = history_repo.create_chat("Alice")
            session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                history_repo=history_repo,
                chat_id=first_chat_id,
                initial_messages=[],
            )

            with (
                patch("builtins.input", side_effect=["hello", "/newchat", "/switch " + first_chat_id, "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                session.run()

            original_messages = history_repo.load_chat("Alice", first_chat_id)
            self.assertEqual(len(original_messages), 2)
            self.assertEqual(original_messages[0]["content"], "hello")

    def test_preloaded_messages_render_without_errors(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "reply"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            chat_id="chat-1",
            initial_messages=[
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "reply"},
            ],
        )

        stream = io.StringIO()
        with (
            patch("builtins.input", side_effect=["/quit"]),
            redirect_stdout(stream),
        ):
            session.run()

        rendered = stream.getvalue()
        self.assertIn("Chat: chat-1", rendered)
        self.assertIn("old", rendered)


if __name__ == "__main__":
    unittest.main()



