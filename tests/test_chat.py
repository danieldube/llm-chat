"""Tests for chat session streaming output behavior."""

# These are white-box state-machine tests: private state assertions avoid widening the
# production API, and local doubles keep each streaming scenario self-contained.
# pylint: disable=protected-access,too-complex,too-many-lines,too-many-locals
# pylint: disable=too-many-public-methods,too-many-statements,too-many-try-statements
# pylint: disable=no-self-use,duplicate-code,too-few-public-methods

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession
from llm_chat.completion import CompletionEngine
from llm_chat.context import LegacyContextReduction, ModelDrivenContextReduction
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository
from llm_chat.server import HttpJsonClient
from llm_chat.thinking import ThinkingPlanner, ThinkingResult
from llm_chat.token_counter import CompletionPrompt


class _DeterministicTokenCounter:
    """Simple local token counter for unit tests that don't exercise token endpoints."""

    def count_text_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
        return self.count_message_tokens(
            prompt.to_request_fields()["messages"], add_generation_prompt=True
        )

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        prompt_tokens = 2 if add_generation_prompt else 0
        return prompt_tokens + sum(
            self.count_text_tokens(message.get("role", ""))
            + self.count_text_tokens(message.get("content", ""))
            + 1
            for message in messages
        )


class _CountingTokenCounter(_DeterministicTokenCounter):
    """Deterministic token counter that records message-token counting calls."""

    def __init__(self) -> None:
        self.message_count_calls = 0

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        self.message_count_calls += 1
        return super().count_message_tokens(
            messages,
            add_generation_prompt=add_generation_prompt,
        )


class ChatStreamingTests(unittest.TestCase):
    """Verify streaming terminal behavior for assistant responses."""

    def test_summary_with_one_token_of_room(self) -> None:
        client = HttpJsonClient("http://localhost:8080")
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            context_max_tokens=7000,
            token_counter=self.token_counter,
        )
        with (
            patch.object(self.token_counter, "count_completion_tokens", return_value=6999),
            patch.object(client, "post_json") as post,
        ):
            post.return_value = {
                "choices": [{"message": {"content": "Done"}, "finish_reason": "stop"}]
            }
            self.assertEqual(session._summarize_context_with_llm("History"), "Done")
            self.assertEqual(post.call_args.args[1]["max_tokens"], 1)
            post.return_value = {"choices": [{"finish_reason": "length"}]}
            with self.assertRaisesRegex(ChatCliError, "summary.*cut off"):
                session._summarize_context_with_llm("History")

    def test_local_summary_fallback_replaces_older_messages(self) -> None:
        history = [
            {"role": "user", "content": "Remember tea"},
            {"role": "assistant", "content": "Okay"},
        ]
        for case, response in (
            (
                "null content",
                {"choices": [{"message": {"content": None}, "finish_reason": "stop"}]},
            ),
            ("malformed response", {"choices": []}),
            ("request failure", ChatCliError("Server unavailable")),
        ):
            with self.subTest(case=case):
                client = HttpJsonClient("http://localhost:8080")
                session = ChatSession(
                    self.assets,
                    self.settings,
                    client,
                    initial_messages=list(history),
                    context_keep_recent_messages=1,
                    token_counter=self.token_counter,
                )
                with (
                    patch.object(client, "post_json", side_effect=[response]) as post,
                    redirect_stdout(io.StringIO()) as output,
                ):
                    session._force_summarize_history()
                post.assert_called_once()
                self.assertIn(
                    "Summarized 1 older message, kept 1 recent message.", output.getvalue()
                )
                self.assertIn("Remember tea", session._conversation_summary)
                self.assertNotIn("Okay", session._conversation_summary)
                self.assertEqual(session._messages, history[1:])

    def test_truncated_summary_preserves_history(self) -> None:
        class Client(HttpJsonClient):
            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Partial"}, "finish_reason": "length"}]}

        history = [
            {"role": "user", "content": "Keep this fact"},
            {"role": "user", "content": "Now"},
        ]
        session = ChatSession(
            self.assets,
            self.settings,
            Client("http://localhost:8080"),
            initial_messages=history,
            initial_summary="Prior memory",
            context_keep_recent_messages=1,
            token_counter=self.token_counter,
        )

        with self.assertRaisesRegex(ChatCliError, "summary.*cut off"):
            session._force_summarize_history()

        self.assertEqual(session._messages, history)
        self.assertEqual(session._conversation_summary, "Prior memory")

    def test_summary_that_cannot_fit_is_never_sent_or_committed(self) -> None:
        class Counter(_DeterministicTokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                self.assert_complete_input(prompt)
                return 7025

            @staticmethod
            def assert_complete_input(prompt: CompletionPrompt) -> None:
                assert "Prior memory" in prompt.messages[-1][1]
                assert "Old turn" in prompt.messages[-1][1]

        class Client(HttpJsonClient):
            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("The oversized summary must never be sent")

        history = [{"role": "user", "content": "Old turn"}, {"role": "user", "content": "Now"}]
        session = ChatSession(
            self.assets,
            self.settings,
            Client("http://localhost:8080"),
            initial_messages=history,
            initial_summary="Prior memory",
            context_max_tokens=7000,
            context_keep_recent_messages=1,
            token_counter=Counter(),
        )

        with self.assertRaisesRegex(ChatCliError, "Rolling summary.*26 tokens short"):
            session._force_summarize_history()

        self.assertEqual(session._messages, history)
        self.assertEqual(session._conversation_summary, "Prior memory")

    def test_over_budget_continuation_reduces_eligible_history(self) -> None:
        class Counter(_DeterministicTokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                contents = [content for _, content in prompt.messages]
                if "Old turn" in contents and "Beginning" in contents:
                    return 7025
                return super().count_completion_tokens(prompt)

        class Client(HttpJsonClient):
            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {
                    "choices": [{"message": {"content": "New memory"}, "finish_reason": "stop"}]
                }

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                if payload["messages"][-1]["content"] == "Current turn":
                    self._last_stream_finish_reason = "length"
                    yield "Beginning"
                else:
                    assert payload["messages"][1]["content"] == "CONVERSATION MEMORY:\nNew memory"
                    assert payload["messages"][-2]["content"] == "Beginning"
                    self._last_stream_finish_reason = "stop"
                    yield " ending."

        session = ChatSession(
            self.assets,
            self.settings,
            Client("http://localhost:8080"),
            initial_messages=[
                {"role": "user", "content": "Old turn"},
                {"role": "user", "content": "Current turn"},
            ],
            context_max_tokens=7000,
            context_keep_recent_messages=1,
            token_counter=Counter(),
        )

        with redirect_stdout(io.StringIO()):
            self.assertEqual(session._request_reply(), "Beginning ending.")
        self.assertEqual(session._conversation_summary, "New memory")

    def test_guided_continuation_recovers_before_validating_reply_shape(self) -> None:
        beginning = "Action: Nods.\n\nResponse: Beginning"
        guidance = {"role": "system", "content": "PRIVATE RESPONSE GUIDANCE: Stay brief."}

        class Planner:
            def plan(self, **_kwargs: Any) -> ThinkingResult:
                return ThinkingResult("Stay brief.", "", ())

        class Counter(_DeterministicTokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                if ("user", "Old turn") in prompt.messages and ("assistant", beginning) in (
                    prompt.messages
                ):
                    return 7025
                return super().count_completion_tokens(prompt)

        class Client(HttpJsonClient):
            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "New memory"}}]}

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                messages = payload["messages"]
                assert guidance in messages
                if messages[-1] == guidance:
                    self._last_stream_finish_reason = "length"
                    yield beginning
                else:
                    assert messages[1]["content"] == "CONVERSATION MEMORY:\nNew memory"
                    assert messages[-2]["content"] == beginning
                    self._last_stream_finish_reason = "stop"
                    yield " ending."

        client = Client("http://localhost:8080")
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            initial_messages=[
                {"role": "user", "content": "Old turn"},
                {"role": "user", "content": "Current turn"},
            ],
            context_max_tokens=7000,
            context_keep_recent_messages=1,
            token_counter=Counter(),
            thinking_planner=Planner(),
        )

        with (
            patch.object(client, "post_json_stream", wraps=client.post_json_stream) as stream,
            patch.object(
                session, "_is_valid_thinking_reply", wraps=session._is_valid_thinking_reply
            ) as validate,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            reply = session._request_reply()

        self.assertEqual(reply, f"{beginning} ending.")
        self.assertEqual(stdout.getvalue().count(reply), 1)
        validate.assert_called_once_with(reply)
        self.assertEqual(stream.call_count, 2)
        self.assertEqual(session._conversation_summary, "New memory")

    def test_over_budget_continuation_reports_partial_reply_when_no_history_can_be_reduced(
        self,
    ) -> None:
        class Counter(_DeterministicTokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                return 7025 if ("assistant", "Partial") in prompt.messages else 6860

        class Client(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                assert all(message["content"] != "Rejected turn" for message in payload["messages"])
                self._last_stream_finish_reason = "length"
                yield "Partial"

        session = ChatSession(
            self.assets,
            self.settings,
            Client("http://localhost:8080"),
            context_max_tokens=7000,
            token_counter=Counter(),
        )

        with (
            patch("builtins.input", side_effect=["Current turn", "Rejected turn", "/quit"]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            session.run()
        self.assertIn("Reply is incomplete", stderr.getvalue())
        self.assertIn(
            "Turn rejected. Required conversation context leaves no output room", stderr.getvalue()
        )
        self.assertEqual(
            session._messages,
            [
                {"role": "user", "content": "Current turn"},
                {"role": "assistant", "content": "Partial"},
            ],
        )

    def test_summary_failure_after_partial_reply_keeps_transcript_and_prompt(self) -> None:
        for user_input in ("Follow-up", "/summarize"):
            for summary_failure in ("oversized", "truncated"):
                with self.subTest(user_input=user_input, summary_failure=summary_failure):
                    self._check_summary_failure_after_partial_reply(user_input, summary_failure)

    def _check_summary_failure_after_partial_reply(
        self, user_input: str, summary_failure: str
    ) -> None:
        class Counter(_DeterministicTokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                if prompt.messages[0][1].startswith("You are a precise summarizer"):
                    return 7025 if summary_failure == "oversized" else 1000
                if ("user", "Follow-up") in prompt.messages or (
                    ("assistant", "Partial") in prompt.messages and prompt.messages[-1][0] == "user"
                ):
                    return 7025
                return 1000

        class Client(HttpJsonClient):
            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                assert "Prior memory" in payload["messages"][-1]["content"]
                return {
                    "choices": [
                        {"message": {"content": "Unfinished summary"}, "finish_reason": "length"}
                    ]
                }

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                assert payload["messages"][-1]["content"] == "Current turn"
                self._last_stream_finish_reason = "length"
                yield "Partial"

        client = Client("http://localhost:8080")
        older_message = {"role": "assistant", "content": "Earlier reply"}
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            initial_messages=[older_message],
            initial_summary="Prior memory",
            context_max_tokens=7000,
            context_keep_recent_messages=2,
            token_counter=Counter(),
        )
        with (
            patch("builtins.input", side_effect=["Current turn", user_input, "/quit"]) as read,
            patch.object(client, "post_json", wraps=client.post_json) as summarize,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            session.run()

        self.assertEqual(read.call_count, 3)
        self.assertEqual(summarize.call_count, int(summary_failure == "truncated"))
        self.assertIn("Reply is incomplete", stderr.getvalue())
        self.assertIn(
            "Summary failed." if user_input == "/summarize" else "Turn rejected.",
            stderr.getvalue(),
        )
        self.assertIn(
            "26 tokens short" if summary_failure == "oversized" else "cut off before completion",
            stderr.getvalue(),
        )
        hints = (
            [
                "Increase --context-keep-recent-messages to summarize fewer messages",
                "Raise --context-max-tokens if the server slot has room",
            ]
            if summary_failure == "oversized"
            else [
                "Try summarizing earlier to leave more output room for the rolling summary",
                "Check generated/context-reduction-*.md when verbose mode is enabled",
            ]
        )
        self.assertIn("\n\n" + "".join(f"  {hint}\n" for hint in hints), stderr.getvalue())
        self.assertEqual(session._conversation_summary, "Prior memory")
        self.assertEqual(
            session._messages,
            [
                older_message,
                {"role": "user", "content": "Current turn"},
                {"role": "assistant", "content": "Partial"},
            ],
        )

    def test_regeneration_summary_failure_keeps_saved_partial_reply(self) -> None:
        class Counter(_DeterministicTokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                if prompt.messages[0][1].startswith("You are a precise summarizer") or (
                    ("user", "Old turn") in prompt.messages
                ):
                    return 7025
                return 1000

        history = [
            {"role": "user", "content": "Old turn"},
            {"role": "assistant", "content": "Old reply"},
            {"role": "user", "content": "Current turn"},
            {"role": "assistant", "content": "Partial"},
        ]
        client = HttpJsonClient("http://localhost:8080")
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            initial_messages=history,
            initial_summary="Prior memory",
            context_max_tokens=7000,
            context_keep_recent_messages=2,
            token_counter=Counter(),
        )
        with (
            patch("builtins.input", side_effect=["/", "/quit"]) as read,
            patch.object(client, "post_json") as summarize,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()) as stderr,
        ):
            session.run()

        self.assertEqual(read.call_count, 2)
        summarize.assert_not_called()
        self.assertIn("Regeneration failed. Rolling summary has no output room", stderr.getvalue())
        self.assertIn(
            "\n  Increase --context-keep-recent-messages to summarize fewer messages\n"
            "  Raise --context-max-tokens if the server slot has room\n",
            stderr.getvalue(),
        )
        self.assertEqual(session._messages, history)
        self.assertEqual(session._conversation_summary, "Prior memory")

    def test_completion_count_triggers_reduction_before_first_reply(self) -> None:
        class NearLimitCounter(_DeterministicTokenCounter):
            def count_message_tokens(
                self, messages: list[dict[str, str]], *, add_generation_prompt: bool
            ) -> int:
                if {"role": "user", "content": "Old turn"} in messages and len(messages) == 11:
                    return 7025 if add_generation_prompt else 6995
                return super().count_message_tokens(
                    messages, add_generation_prompt=add_generation_prompt
                )

        class Client(HttpJsonClient):
            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Updated memory"}}]}

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                assert payload["messages"][1]["content"] == "CONVERSATION MEMORY:\nUpdated memory"
                yield "Reply"

        session = ChatSession(
            self.assets,
            self.settings,
            Client("http://localhost:8080"),
            initial_messages=[{"role": "user", "content": "Old turn"}]
            + [
                {"role": "assistant" if not index % 2 else "user", "content": "Recent message"}
                for index in range(7)
            ],
            context_max_tokens=7000,
            token_counter=NearLimitCounter(),
        )
        with (
            patch("builtins.input", side_effect=["New turn", "/quit"]),
            redirect_stdout(io.StringIO()),
        ):
            session.run()
        self.assertEqual(len(session._messages), 9)
        self.assertEqual(session._messages[-1], {"role": "assistant", "content": "Reply"})

    def test_completion_budget_caps_stream_fallback_and_blocks_oversized_continuation(
        self,
    ) -> None:
        class NearLimitCounter(_DeterministicTokenCounter):
            def count_message_tokens(
                self, messages: list[dict[str, str]], *, add_generation_prompt: bool
            ) -> int:
                body_tokens = 2998 if len(messages) >= 5 else 2848
                return body_tokens + (2 if add_generation_prompt else 0)

        class MockClient(HttpJsonClient):
            def __init__(self) -> None:
                super().__init__("http://localhost:8080")
                self.payloads: list[dict[str, Any]] = []

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self.payloads.append(payload)
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                self.payloads.append(payload)
                return {"choices": [{"message": {"content": "Short reply"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            client = MockClient()
            session = ChatSession(
                self.assets,
                replace(self.settings, max_tokens=550),
                client,
                initial_messages=[{"role": "user", "content": "Hello"}],
                context_max_tokens=3000,
                token_counter=NearLimitCounter(),
                debug_log_path=debug_log,
            )
            with redirect_stdout(io.StringIO()):
                reply = session._request_reply()
            self.assertEqual(reply, "Short reply")
            self.assertEqual([item["max_tokens"] for item in client.payloads], [150, 150])
            self.assertEqual([item["stream"] for item in client.payloads], [True, False])
            self.assertIn("estimated_total_tokens=3000", debug_log.read_text(encoding="utf-8"))

            continuation = session._build_continuation_payload(
                system_message=self.assets.combined_system_message,
                history_messages=client.payloads[0]["messages"][1:],
                reply_so_far=reply,
            )
            with self.assertRaisesRegex(ChatCliError, "3000 prompt tokens"):
                session._stream_reply(continuation, render=False)
            self.assertEqual(len(client.payloads), 2)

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
        self.token_counter = _DeterministicTokenCounter()

    def test_request_reply_streams_chunks_to_stdout(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Hello"
                yield " world"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError(
                    "post_json fallback should not be used when stream emits chunks"
                )

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with redirect_stdout(stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Hello world")
        self.assertIn("Alice> Hello world", stream.getvalue())

    def test_request_reply_uses_direct_reply_when_private_planning_fails(self) -> None:
        class MockClient(HttpJsonClient):
            def __init__(self) -> None:
                super().__init__("http://localhost:8080")
                self.private_payloads: list[dict[str, Any]] = []
                self.visible_payloads: list[dict[str, Any]] = []

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                self.private_payloads.append(payload)
                if len(self.private_payloads) == 1:
                    return {
                        "choices": [{"message": {"content": "Compacted"}, "finish_reason": "stop"}]
                    }
                return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self.visible_payloads.append(payload)
                yield "A direct reply."

        client = MockClient()
        planner = ThinkingPlanner(
            client,
            self.settings,
            slot_id=1,
            prompt="Plan",
            max_tokens=128,
            context_max_tokens=2000,
            keep_recent_messages=1,
            token_counter=self.token_counter,
            verbose=False,
            debug_dir=None,
            status=lambda _: None,
        )
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            slot_id=0,
            token_counter=self.token_counter,
            thinking_planner=planner,
            initial_strategy_ledger=["Older", "Recent"],
            initial_strategy_summary="Existing strategy memory",
        )
        session._messages.append({"role": "user", "content": "Hi"})

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(reply, "A direct reply.")
        self.assertEqual([p["id_slot"] for p in client.private_payloads], [1, 1])
        self.assertIn("Compacted", str(client.private_payloads[1]["messages"]))
        self.assertEqual([p["id_slot"] for p in client.visible_payloads], [0])
        self.assertNotIn("PRIVATE RESPONSE GUIDANCE", str(client.visible_payloads[0]["messages"]))
        self.assertEqual(session._strategy_ledger, ["Older", "Recent"])
        self.assertEqual(session._strategy_summary, "Existing strategy memory")
        self.assertEqual(session._last_strategy, "")

    def test_background_memory_failure_leaves_snapshot_untouched(self) -> None:
        class MockClient(HttpJsonClient):
            def __init__(self) -> None:
                super().__init__("http://localhost:8080")
                self.payloads: list[dict[str, Any]] = []

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                self.payloads.append(payload)
                if len(self.payloads) == 1:
                    return {
                        "choices": [
                            {
                                "message": {"content": "oversized " * 150},
                                "finish_reason": "stop",
                            }
                        ]
                    }
                return {"choices": [{"message": {"content": "Unconfirmed compression"}}]}

        client = MockClient()
        planner = ThinkingPlanner(
            client,
            self.settings,
            slot_id=1,
            prompt="Plan",
            max_tokens=None,
            context_max_tokens=2000,
            keep_recent_messages=1,
            token_counter=self.token_counter,
            verbose=False,
            debug_dir=None,
            status=lambda _: None,
        )
        messages = [{"role": "user", "content": "Hi"}]
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            token_counter=self.token_counter,
            thinking_planner=planner,
            initial_messages=messages,
            initial_strategy_ledger=["Older", "Recent"],
            initial_strategy_summary="Existing summary",
        )
        try:
            session._start_background_maintenance()
            session._finish_background_maintenance(apply=True)
            self.assertEqual(session._strategy_ledger, ["Older", "Recent"])
            self.assertEqual(session._strategy_summary, "Existing summary")
            self.assertEqual(session._messages, messages)
            self.assertEqual([p["id_slot"] for p in client.payloads], [1, 1])
            self.assertIn(
                "Compress this private strategy memory", str(client.payloads[1]["messages"])
            )
        finally:
            session._shutdown_background_maintenance()

    def test_thinking_reply_validation_rejects_trailing_rule_commentary(self) -> None:
        reply = """Action: I close the file.

Response: \"Busy.\"

Action rules followed - concrete action."""

        self.assertFalse(ChatSession._is_valid_thinking_reply(reply))

    def test_thinking_reply_validation_accepts_only_action_and_response(self) -> None:
        reply = """Action: I close the file.

Response: \"Busy.\""""

        self.assertTrue(ChatSession._is_valid_thinking_reply(reply))

    def test_thinking_reply_validation_accepts_compact_label_spacing(self) -> None:
        reply = 'Action: I close the file.\nResponse: "Busy."'

        self.assertTrue(ChatSession._is_valid_thinking_reply(reply))

    def test_thinking_reply_validation_rejects_multiline_action(self) -> None:
        reply = 'Action:\nI close the file.\nResponse: "Busy."'

        self.assertFalse(ChatSession._is_valid_thinking_reply(reply))

    def test_thinking_reply_validation_rejects_repeated_labels(self) -> None:
        reply = """Action: I close the file.

Response: "Busy."
Action: I check the clock."""

        self.assertFalse(ChatSession._is_valid_thinking_reply(reply))

    def test_thinking_reply_retries_before_rendering_rule_commentary(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("repair uses the patched stream method")

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("repair uses the patched stream method")

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )
        invalid_reply = """Action: I close the file.

Response: \"Busy.\"

Response rules followed - dry voice."""
        repaired_reply = """Action: I close the file.

Response: \"Busy.\""""

        with patch.object(
            session, "_stream_reply", return_value=(repaired_reply, "stop")
        ) as stream_reply:
            result = session._ensure_thinking_reply_shape(
                system_message="Roleplay contract.",
                history_messages=[{"role": "user", "content": "How are you?"}],
                reply=invalid_reply,
            )

        self.assertEqual(result, repaired_reply)
        self.assertEqual(stream_reply.call_count, 1)
        repair_payload = stream_reply.call_args.args[0]
        self.assertFalse(stream_reply.call_args.kwargs["render"])
        self.assertIn(
            "Return a complete replacement now", repair_payload["messages"][-1]["content"]
        )
        self.assertEqual(repair_payload["temperature"], 0.2)
        self.assertFalse(
            any(message.get("content") == invalid_reply for message in repair_payload["messages"])
        )

    def test_rejected_guided_reply_writes_verbose_diagnostic_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            session = ChatSession(
                self.assets,
                self.settings,
                HttpJsonClient("http://localhost:8080"),
                token_counter=self.token_counter,
                verbose=True,
                debug_log_path=debug_log,
            )
            invalid_reply = "Not the requested structure."
            repaired_reply = "Still not the requested structure."

            with patch.object(session, "_stream_reply", return_value=(repaired_reply, "stop")):
                result = session._ensure_thinking_reply_shape(
                    system_message="Roleplay contract.",
                    history_messages=[{"role": "user", "content": "How are you?"}],
                    reply=invalid_reply,
                )

            artifact = Path(tmp_dir) / "guided-reply-0001.md"
            self.assertIsNone(result)
            self.assertEqual(
                artifact.read_text(encoding="utf-8"),
                "# Rejected Guided Reply\n\n"
                "## Initial output\n\nNot the requested structure.\n\n"
                "## Repair output\n\nStill not the requested structure.\n\n"
                "## Failure\n\n\n",
            )

    def test_request_reply_uses_direct_reply_when_guided_repair_remains_malformed(self) -> None:
        class _Planner:
            def plan(self, **_kwargs: Any) -> ThinkingResult:
                return ThinkingResult("Keep the reply brief.", "", ())

        class MockClient(HttpJsonClient):
            def __init__(self) -> None:
                super().__init__("http://localhost:8080")
                self.payloads: list[dict[str, Any]] = []

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self.payloads.append(payload)
                messages = payload["messages"]
                has_private_guidance = any(
                    "PRIVATE RESPONSE GUIDANCE" in message["content"] for message in messages
                )
                if (
                    "Return a complete replacement now" in messages[-1]["content"]
                    or has_private_guidance
                ):
                    yield "Not the requested structure."
                else:
                    yield "A direct reply."

        client = MockClient()
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            token_counter=self.token_counter,
            thinking_planner=_Planner(),
        )
        session._messages.append({"role": "user", "content": "Hi"})

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(reply, "A direct reply.")
        self.assertEqual(len(client.payloads), 3)
        self.assertEqual(client.payloads[1]["temperature"], 0.2)
        self.assertFalse(
            any(
                message.get("content") == "Not the requested structure."
                for message in client.payloads[1]["messages"]
            )
        )
        self.assertFalse(
            any(
                "PRIVATE RESPONSE GUIDANCE" in message["content"]
                for message in client.payloads[2]["messages"]
            )
        )
        self.assertEqual(session._last_strategy, "")

    def test_request_reply_uses_direct_reply_when_guided_completion_is_empty(self) -> None:
        class _Planner:
            def plan(self, **_kwargs: Any) -> ThinkingResult:
                return ThinkingResult("Keep the reply brief.", "", ())

        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self._last_stream_finish_reason = "length"
                if not any(
                    "PRIVATE RESPONSE GUIDANCE" in message["content"]
                    for message in payload["messages"]
                ):
                    self._last_stream_finish_reason = "stop"
                    yield "A direct reply."

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {
                    "choices": [
                        {
                            "message": {"content": "", "reasoning_content": "Private reasoning"},
                            "finish_reason": "length",
                        }
                    ]
                }

        client = MockClient("http://localhost:8080")
        session = ChatSession(
            self.assets,
            self.settings,
            client,
            token_counter=self.token_counter,
            thinking_planner=_Planner(),
        )
        session._messages.append({"role": "user", "content": "Hi"})

        output = io.StringIO()
        with (
            patch.object(client, "post_json_stream", wraps=client.post_json_stream) as stream,
            redirect_stdout(output),
        ):
            reply = session._request_reply()

        self.assertEqual(reply, "A direct reply.")
        self.assertEqual(stream.call_count, 2)
        for call in stream.call_args_list:
            self.assertEqual(call.args[1]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("Private reasoning", output.getvalue())

    def test_request_reply_uses_direct_reply_when_guided_completion_is_cut_off(self) -> None:
        class _Planner:
            def plan(self, **_kwargs: Any) -> ThinkingResult:
                return ThinkingResult("Keep the reply brief.", "", ())

        session = ChatSession(
            self.assets,
            self.settings,
            HttpJsonClient("http://localhost:8080"),
            token_counter=self.token_counter,
            thinking_planner=_Planner(),
        )
        session._messages.append({"role": "user", "content": "Hi"})

        with (
            patch.object(
                session,
                "_stream_reply",
                side_effect=[("Incomplete guided reply", "length"), ("A direct reply.", "stop")],
            ) as stream_reply,
            patch.object(
                session,
                "_continue_reply_if_needed",
                side_effect=[
                    ChatCliError("Assistant response was cut off"),
                    ("A direct reply.", "stop"),
                ],
            ),
            redirect_stdout(io.StringIO()),
        ):
            reply = session._request_reply()

        self.assertEqual(reply, "A direct reply.")
        self.assertEqual(stream_reply.call_count, 2)
        direct_payload = stream_reply.call_args_list[1].args[0]
        self.assertFalse(
            any(
                "PRIVATE RESPONSE GUIDANCE" in message["content"]
                for message in direct_payload["messages"]
            )
        )
        self.assertEqual(session._last_strategy, "")

    def test_request_reply_falls_back_when_stream_is_empty(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Fallback reply"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with redirect_stdout(stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Fallback reply")
        self.assertIn("Alice> Fallback reply", stream.getvalue())

    def test_request_payload_includes_chatml_stop_sequence(self) -> None:
        class MockClient(HttpJsonClient):
            last_payload: dict[str, Any] | None = None

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                MockClient.last_payload = payload
                yield "Clean reply"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not run for streamed output")

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Hi"})

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(reply, "Clean reply")
        self.assertIsNotNone(MockClient.last_payload)
        self.assertEqual(MockClient.last_payload.get("stop"), ["<|im_end|>"])

    def test_streaming_filters_split_chatml_stop_sequence_from_stdout(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Hello"
                yield " there<|im"
                yield "_end|>"
                yield "ignored after stop"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not run for streamed output")

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with redirect_stdout(stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Hello there")
        self.assertIn("Alice> Hello there", stream.getvalue())
        self.assertNotIn("<|im_end|>", stream.getvalue())
        self.assertNotIn("ignored after stop", stream.getvalue())

    def test_fallback_strips_duplicate_chatml_stop_sequences(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Fallback<|im_end|><|im_end|>"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with redirect_stdout(stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Fallback")
        self.assertIn("Alice> Fallback", stream.getvalue())
        self.assertNotIn("<|im_end|>", stream.getvalue())

    def test_run_only_renders_full_transcript_once_per_session_until_reset(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Hello"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Hello"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )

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

    def test_run_keeps_one_blank_line_between_turns(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Hello"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Hello"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )

        answers = iter(["hi", "/quit"])

        def fake_input(prompt: str) -> str:
            value = next(answers)
            # Mirror terminal echo so spacing checks can assert full turn boundaries.
            print(f"{prompt}{value}")
            return value

        stream = io.StringIO()
        with patch("builtins.input", side_effect=fake_input), redirect_stdout(stream):
            session.run()

        self.assertIn("You> hi\n\nAlice> Hello\n\nYou> /quit", stream.getvalue())

    def test_slash_command_regenerates_last_assistant_reply(self) -> None:
        class MockClient(HttpJsonClient):
            def __init__(self, base_url: str) -> None:
                super().__init__(base_url)
                self._replies = iter(["First", "Second"])

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                reply = next(self._replies, None)
                if reply is not None:
                    yield reply

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "unused"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )

        with (
            patch("builtins.input", side_effect=["hi", "/", "/quit"]),
            redirect_stdout(io.StringIO()),
        ):
            session.run()

        self.assertEqual(len(session._messages), 2)
        self.assertEqual(session._messages[0], {"role": "user", "content": "hi"})
        self.assertEqual(session._messages[1], {"role": "assistant", "content": "Second"})

    def test_slash_command_without_previous_reply_prints_hint(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "unused"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )

        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=["/", "/quit"]),
            redirect_stdout(output),
        ):
            session.run()

        self.assertIn("Nothing to regenerate yet. Send a message first.", output.getvalue())

    def test_run_raises_chat_cli_error_when_terminal_input_decode_fails(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "unused"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )

        decode_error = UnicodeDecodeError("utf-8", b"\xc3(", 0, 1, "invalid continuation byte")
        with (
            patch("builtins.input", side_effect=decode_error),
            redirect_stdout(io.StringIO()),
            self.assertRaises(ChatCliError) as ctx,
        ):
            session.run()

        self.assertIn("Failed to decode terminal input", ctx.exception.message)
        self.assertIn("UTF-8", " ".join(ctx.exception.hints))

    def test_streaming_status_clears_before_completed_reply_line(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Long answer part 1"
                yield " and part 2"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not run for streamed output")

        class FakeStatusBar:
            def __init__(self) -> None:
                self.enabled = True
                self.updates: list[str] = []
                self.clears: list[str] = []

            def update(self, message: str) -> None:
                self.updates.append(message)

            def clear(self, source: str) -> None:
                self.clears.append(source)

        status_bar = FakeStatusBar()

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
            status_bar=status_bar,
        )
        session._messages.append({"role": "user", "content": "Hi"})

        stream = io.StringIO()
        with redirect_stdout(stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Long answer part 1 and part 2")
        self.assertIn("Alice> Long answer part 1 and part 2", stream.getvalue())
        self.assertEqual(status_bar.updates, ["Reply> waiting for Alice"])
        self.assertGreaterEqual(status_bar.clears.count("Reply"), 1)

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
            context_max_tokens=600,
            context_reduction_threshold_ratio=0.2,
            context_keep_recent_messages=1,
            token_counter=self.token_counter,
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
        payload = MockClient.last_payload
        self.assertIsInstance(payload, dict)
        assert isinstance(payload, dict)
        sent_messages = payload.get("messages")
        assert isinstance(sent_messages, list)
        self.assertGreaterEqual(len(sent_messages), 2)
        self.assertTrue(
            any(
                message["role"] == "system" and "CONVERSATION MEMORY:" in message["content"]
                for message in sent_messages
            )
        )
        self.assertEqual(
            sent_messages[-1]["content"], "Final question with details " + ("detail " * 20)
        )
        # Summarized turns are removed from active history once summary is created.
        self.assertEqual(len(session._messages), 1)
        self.assertEqual(
            session._messages[0]["content"], "Final question with details " + ("detail " * 20)
        )

    def test_request_reply_includes_slot_id_in_payload_when_configured(self) -> None:
        class MockClient(HttpJsonClient):
            last_payload: dict[str, Any] | None = None

            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                MockClient.last_payload = payload
                yield "Slot"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Slot"}}]}

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            slot_id=3,
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Hello"})

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(reply, "Slot")
        self.assertIsNotNone(MockClient.last_payload)
        self.assertEqual(MockClient.last_payload.get("id_slot"), 3)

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
                context_max_tokens=600,
                context_reduction_threshold_ratio=0.2,
                context_keep_recent_messages=1,
                token_counter=self.token_counter,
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
            self.assertIn("Context reduction applied:", trace)
            self.assertIn("Request envelope:", trace)
            self.assertIn("compression_ratio=", trace)
            self.assertIn("history_token_savings=", trace)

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
        session = ChatSession(self.assets, self.settings, client, token_counter=self.token_counter)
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
        session = ChatSession(self.assets, self.settings, client, token_counter=self.token_counter)
        session._messages.append({"role": "user", "content": "Tell me everything"})

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(client.calls, 2)
        self.assertEqual(
            reply,
            "A long answer begins with useful context and details "
            "before ending with the final point.",
        )

    def test_request_reply_rejects_output_that_remains_length_limited(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                self._last_stream_finish_reason = "length"
                yield "unfinished"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json fallback should not run in this test")

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Tell me everything"})

        with (
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ChatCliError, "cut off before completion"),
        ):
            session._request_reply()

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
            token_counter=self.token_counter,
        )
        session._messages.append({"role": "user", "content": "Hello there"})

        stdout_stream = io.StringIO()
        stderr_stream = io.StringIO()
        with redirect_stdout(stdout_stream), redirect_stderr(stderr_stream):
            reply = session._request_reply()

        self.assertEqual(reply, "Verbose")
        stderr_output = stderr_stream.getvalue()
        self.assertEqual(stderr_output, "")

    def test_verbose_mode_writes_full_request_context_window_to_dedicated_file(self) -> None:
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
                token_counter=self.token_counter,
            )
            session._messages.append({"role": "user", "content": "Please log this context"})

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                reply = session._request_reply()

            self.assertEqual(reply, "Logged")
            context_window = Path(tmp_dir) / "context-window-0001.md"
            self.assertTrue(context_window.exists())
            trace = context_window.read_text(encoding="utf-8")
            self.assertIn("# Context Window 0001", trace)
            self.assertIn("## [1] role=system", trace)
            self.assertIn("You are helpful", trace)
            self.assertIn("## [2] role=system", trace)
            self.assertIn("CONVERSATION MEMORY:", trace)
            self.assertIn("No older summary is available in this context window.", trace)
            self.assertIn("## [3] role=user", trace)
            self.assertIn("Please log this context", trace)

    def test_verbose_mode_writes_step_timing_logs_to_debug_log_only(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Timed"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Timed"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                debug_log_path=debug_log,
                verbose=True,
                token_counter=self.token_counter,
            )
            session._messages.append({"role": "user", "content": "Measure this reply"})

            stdout_stream = io.StringIO()
            stderr_stream = io.StringIO()
            with redirect_stdout(stdout_stream), redirect_stderr(stderr_stream):
                reply = session._request_reply()

            self.assertEqual(reply, "Timed")
            self.assertEqual(stderr_stream.getvalue(), "")
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("starting with step request_reply.total", trace)
            self.assertIn("  step request_reply.total took ", trace)
            self.assertIn("starting with step request_reply.context_assembly", trace)
            self.assertIn("starting with step request_reply.primary_generation", trace)
            self.assertIn("Generation timing:", trace)
            self.assertIn("health_check_ms=", trace)
            self.assertIn("time_to_first_token_s=", trace)
            self.assertIn("stream_decode_s=", trace)
            self.assertIn("tokens_streamed_est=", trace)
            self.assertIn("tokens_per_second_est=", trace)

    def test_verbose_mode_logs_token_count_and_writes_count_file(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Counted"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Counted"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                debug_log_path=debug_log,
                verbose=True,
                token_counter=self.token_counter,
            )
            session._messages.append({"role": "user", "content": "Please count this context"})

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                reply = session._request_reply()

            self.assertEqual(reply, "Counted")
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("Token count: current_token_length=", trace)

            count_file = Path(tmp_dir) / "count-tokens-0001.md"
            self.assertTrue(count_file.exists())
            count_trace = count_file.read_text(encoding="utf-8")
            self.assertIn("# Token Count 0001", count_trace)
            self.assertIn("current_token_length:", count_trace)
            self.assertIn("## Context Window", count_trace)
            self.assertIn("Please count this context", count_trace)

    def test_verbose_mode_writes_context_reduction_file_with_input_and_result(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Compressed"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "# Conversation Summary\n- Updated summary\n\n"
                                    "# Open Threads\n- Pending plan\n\n"
                                    "# Stable Facts\n- Tea preference"
                                )
                            }
                        }
                    ]
                }

        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                debug_log_path=debug_log,
                verbose=True,
                context_max_tokens=500,
                context_reduction_threshold_ratio=0.2,
                context_keep_recent_messages=1,
                token_counter=self.token_counter,
            )
            session._messages = [
                {"role": "user", "content": "Turn one " + ("detail " * 40)},
                {"role": "assistant", "content": "Reply one " + ("detail " * 40)},
                {"role": "user", "content": "Final question with detail " + ("detail " * 20)},
            ]

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                reply = session._request_reply()

            self.assertEqual(reply, "Compressed")
            debug_trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("Token budget decision:", debug_trace)
            reduction_file = Path(tmp_dir) / "context-reduction-0001.md"
            self.assertTrue(reduction_file.exists())
            trace = reduction_file.read_text(encoding="utf-8")
            self.assertIn("# Context Reduction 0001", trace)
            self.assertIn("## Input Context", trace)
            self.assertIn("Existing summary:", trace)
            self.assertIn("New conversation turns:", trace)
            self.assertIn("## LLM Result", trace)
            self.assertIn("# Conversation Summary", trace)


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
        self.token_counter = _DeterministicTokenCounter()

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
                token_counter=self.token_counter,
            )

            with (
                patch(
                    "builtins.input",
                    side_effect=["hello", "/newchat", "/switch " + first_chat_id, "/quit"],
                ),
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
            token_counter=self.token_counter,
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

    def test_switch_chat_loads_persisted_summary(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "reply"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            history_repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            first_chat_id = history_repo.create_chat("Alice")
            second_chat_id = history_repo.create_chat("Alice")
            second_summary = "# Conversation Summary\n- Important prior events"
            history_repo.save_chat(
                "Alice",
                second_chat_id,
                [{"role": "user", "content": "Earlier context"}],
                second_summary,
            )

            session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                history_repo=history_repo,
                chat_id=first_chat_id,
                initial_messages=[],
                token_counter=self.token_counter,
            )

            try:
                with redirect_stdout(io.StringIO()):
                    session._switch_chat(second_chat_id)

                self.assertEqual(session._conversation_summary, second_summary)
            finally:
                session._release_chat_lock()

    def test_restart_reuses_persisted_summary(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "reply"}}]}

        with tempfile.TemporaryDirectory() as tmp_dir:
            history_repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            chat_id = history_repo.create_chat("Alice")
            persisted_summary = "# Conversation Summary\n- Persisted state"
            history_repo.save_chat(
                "Alice",
                chat_id,
                [{"role": "user", "content": "Hello"}],
                persisted_summary,
            )
            loaded_state = history_repo.load_chat_state("Alice", chat_id)

            restarted_session = ChatSession(
                self.assets,
                self.settings,
                MockClient("http://localhost:8080"),
                history_repo=history_repo,
                chat_id=chat_id,
                initial_messages=loaded_state.messages,
                initial_summary=loaded_state.conversation_summary,
                token_counter=self.token_counter,
            )

            self.assertEqual(restarted_session._conversation_summary, persisted_summary)

    def test_summarize_command_compresses_history_without_context_budget(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json_stream should not run for /summarize")

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "# Conversation Summary\n- Updated by command\n\n"
                                    "# Open Threads\n- Pending\n\n"
                                    "# Characters Emotional State\n- Steady\n\n"
                                    "# Stable Facts\n- Favorite drink is tea"
                                )
                            }
                        }
                    ]
                }

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            context_keep_recent_messages=1,
            token_counter=self.token_counter,
        )
        session._messages = [
            {"role": "user", "content": "Turn one"},
            {"role": "assistant", "content": "Turn one reply"},
            {"role": "user", "content": "Turn two"},
            {"role": "assistant", "content": "Most recent"},
        ]

        with (
            patch("builtins.input", side_effect=["/summarize", "/quit"]),
            redirect_stdout(io.StringIO()) as output,
        ):
            session.run()

        self.assertEqual(len(session._messages), 1)
        self.assertEqual(session._messages[0]["content"], "Most recent")
        self.assertIn("# Conversation Summary", session._conversation_summary)
        self.assertIn("Context reduction applied.", output.getvalue())


class ChatSessionHelperTests(unittest.TestCase):
    """Verify extracted helper methods used by request assembly and continuation."""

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
        self.token_counter = _DeterministicTokenCounter()

        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "reply"}}]}

        self.session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            token_counter=self.token_counter,
        )

    def test_build_continuation_payload_keeps_context_and_appends_continue_prompt(self) -> None:
        history_messages = [{"role": "user", "content": "Tell me more"}]

        payload = self.session._build_continuation_payload(
            system_message="System context",
            history_messages=history_messages,
            reply_so_far="First segment",
        )

        self.assertEqual(payload["model"], "local")
        self.assertTrue(payload["stream"])
        messages = payload["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "System context"})
        self.assertEqual(messages[1], {"role": "user", "content": "Tell me more"})
        self.assertEqual(messages[2], {"role": "assistant", "content": "First segment"})
        self.assertEqual(
            messages[3],
            {
                "role": "user",
                "content": (
                    "Continue from exactly where your previous response stopped. "
                    "Do not repeat prior text."
                ),
            },
        )

    def test_full_request_fit_ignores_standalone_system_token_estimate(self) -> None:
        class NonAdditiveCounter(_DeterministicTokenCounter):
            def count_message_tokens(
                self, messages: list[dict[str, str]], *, add_generation_prompt: bool
            ) -> int:
                return 120 if len(messages) == 1 else 40

        self.session._context_max_tokens = 100
        self.session._token_counter = NonAdditiveCounter()
        self.session._messages = [{"role": "user", "content": "Hello"}]

        messages = self.session._build_request_messages(self.assets.combined_system_message)

        self.assertEqual(messages[-1], self.session._messages[0])

    def test_full_history_request_messages_returns_copy(self) -> None:
        self.session._messages = [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
        ]

        result = self.session._full_history_request_messages()
        result.append({"role": "user", "content": "three"})

        self.assertEqual(len(self.session._messages), 2)
        self.assertEqual(len(result), 3)

    def test_build_request_messages_includes_summary_when_context_budget_disabled(self) -> None:
        self.session._context_max_tokens = None
        self.session._conversation_summary = "# Conversation Summary\n- Prior turns"
        self.session._messages = [
            {"role": "user", "content": "latest question"},
        ]

        request_messages = self.session._build_request_messages(
            self.session._assets.combined_system_message
        )

        self.assertEqual(request_messages[0]["role"], "system")
        self.assertIn("CONVERSATION MEMORY:", request_messages[0]["content"])
        self.assertEqual(request_messages[1]["role"], "user")
        self.assertEqual(request_messages[1]["content"], "latest question")

    def test_build_request_messages_includes_empty_summary_note_when_summary_missing(self) -> None:
        self.session._context_max_tokens = None
        self.session._conversation_summary = ""
        self.session._messages = [
            {"role": "user", "content": "latest question"},
        ]

        request_messages = self.session._build_request_messages(
            self.session._assets.combined_system_message
        )

        self.assertEqual(request_messages[0]["role"], "system")
        self.assertIn("CONVERSATION MEMORY:", request_messages[0]["content"])
        self.assertIn(
            "No older summary is available in this context window.",
            request_messages[0]["content"],
        )
        self.assertEqual(request_messages[1]["role"], "user")
        self.assertEqual(request_messages[1]["content"], "latest question")

    def test_context_budget_uses_exact_combined_template_count(self) -> None:
        class NonAdditiveTemplateCounter:
            def count_text_tokens(self, text: str) -> int:
                return len(text.split())

            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                return self.count_message_tokens(
                    prompt.to_request_fields()["messages"], add_generation_prompt=True
                )

            def count_message_tokens(
                self, messages: list[dict[str, str]], *, add_generation_prompt: bool
            ) -> int:
                # A chat template can add non-additive structure when messages are combined.
                del add_generation_prompt
                return 200 if len(messages) >= 4 else 20 * len(messages)

        session = ChatSession(
            self.assets,
            self.settings,
            self.session._client,
            context_max_tokens=150,
            context_keep_recent_messages=1,
            token_counter=NonAdditiveTemplateCounter(),
        )
        history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
        ]

        snapshot = session._build_token_budget_snapshot(
            system_message=self.assets.combined_system_message,
            request_history=history,
        )

        self.assertEqual(snapshot.total_tokens, 200)
        self.assertTrue(session._token_budget_policy.requires_reduction(snapshot))

    def test_startup_preflight_rejects_required_context_without_output_room(
        self,
    ) -> None:
        self.session._context_max_tokens = 15
        self.session._context_keep_recent_messages = 1
        self.session._conversation_summary = "# Conversation Summary\n- Detailed summary content"
        self.session._messages = [
            {
                "role": "user",
                "content": "This is a long user turn that increases the required startup budget.",
            }
        ]

        with self.assertRaises(ChatCliError) as ctx:
            self.session.validate_startup_context_budget()

        self.assertIn(
            "Required conversation context leaves no output room at startup", ctx.exception.message
        )

    def test_startup_preflight_accepts_required_context_with_output_room(
        self,
    ) -> None:
        self.session._context_max_tokens = 5000
        self.session._context_keep_recent_messages = 1
        self.session._conversation_summary = "# Conversation Summary\n- Brief"
        self.session._messages = [{"role": "user", "content": "Short turn"}]

        self.session.validate_startup_context_budget()

    def test_force_summarize_history_noops_when_keep_window_already_covers_history(self) -> None:
        class NoSummarizeClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("post_json should not run when there is nothing to summarize")

        session = ChatSession(
            self.assets,
            self.settings,
            NoSummarizeClient("http://localhost:8080"),
            context_keep_recent_messages=10,
            token_counter=self.token_counter,
        )
        session._messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
        session._conversation_summary = ""

        stream = io.StringIO()
        with redirect_stdout(stream):
            session._force_summarize_history()

        self.assertEqual(len(session._messages), 2)
        self.assertEqual(session._conversation_summary, "")
        self.assertIn(
            "All conversation messages are already within the recent message window.",
            stream.getvalue(),
        )

    def test_build_request_messages_with_reducer_injects_summary_message(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "# Conversation Summary\n- Updated\n\n"
                                    "# Open Threads\n- Thread\n\n"
                                    "# Stable Facts\n- Fact"
                                )
                            }
                        }
                    ]
                }

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            context_max_tokens=500,
            context_reduction_threshold_ratio=0.1,
            context_keep_recent_messages=1,
            token_counter=self.token_counter,
        )
        session._messages = [
            {"role": "user", "content": "Turn one " + ("detail " * 40)},
            {"role": "assistant", "content": "Reply one " + ("detail " * 40)},
            {"role": "user", "content": "Final question"},
        ]

        messages = session._build_request_messages(session._assets.combined_system_message)

        self.assertGreaterEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("CONVERSATION MEMORY:", messages[0]["content"])

    def test_context_reduction_rejects_required_context_without_output_room(
        self,
    ) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {
                    "choices": [{"message": {"content": " ".join(["very-long-summary"] * 120)}}]
                }

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            context_max_tokens=400,
            context_reduction_threshold_ratio=0.2,
            context_keep_recent_messages=1,
            token_counter=self.token_counter,
        )
        session._messages = [
            {"role": "user", "content": "Turn one " + ("detail " * 30)},
            {"role": "assistant", "content": "Reply one " + ("detail " * 30)},
            {"role": "user", "content": "Final question"},
        ]

        previous_messages = list(session._messages)
        with self.assertRaises(ChatCliError) as ctx:
            session._build_request_messages(session._assets.combined_system_message)

        self.assertIn("Required conversation context leaves no output room", ctx.exception.message)
        self.assertEqual(session._messages, previous_messages)
        self.assertEqual(session._conversation_summary, "")

    def test_build_request_messages_with_reducer_updates_context_status(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "# Conversation Summary\n- Updated\n\n"
                                    "# Open Threads\n- Thread\n\n"
                                    "# Stable Facts\n- Fact"
                                )
                            }
                        }
                    ]
                }

        class FakeStatusBar:
            enabled = False

            def __init__(self) -> None:
                self.updates: list[str] = []
                self.clears: list[str] = []

            def update(self, message: str) -> None:
                self.updates.append(message)

            def clear(self, source: str) -> None:
                self.clears.append(source)

        status_bar = FakeStatusBar()

        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            context_max_tokens=400,
            context_reduction_threshold_ratio=0.25,
            context_keep_recent_messages=1,
            token_counter=self.token_counter,
            status_bar=status_bar,
        )
        session._messages = [
            {"role": "user", "content": "Turn one " + ("detail " * 30)},
            {"role": "assistant", "content": "Reply one " + ("detail " * 30)},
            {"role": "user", "content": "Final question"},
        ]

        messages = session._build_request_messages(session._assets.combined_system_message)

        self.assertGreaterEqual(len(messages), 2)
        self.assertEqual(status_bar.updates, ["Context> summarizing older messages"])
        self.assertEqual(status_bar.clears, ["Context"])

    def test_select_recent_messages_reuses_cached_message_token_estimates(self) -> None:
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                return iter(())

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "reply"}}]}

        counting_counter = _CountingTokenCounter()
        session = ChatSession(
            self.assets,
            self.settings,
            MockClient("http://localhost:8080"),
            context_max_tokens=50_000,
            context_keep_recent_messages=8,
            token_counter=counting_counter,
        )
        session._messages = [
            {
                "role": "user" if not index % 2 else "assistant",
                "content": f"message-{index}-" + ("detail " * 10),
            }
            for index in range(30)
        ]

        selected_first, _tokens_first, _remaining_first, _cut_first = (
            session._select_recent_messages(session._assets.combined_system_message)
        )
        first_pass_calls = counting_counter.message_count_calls

        selected_second, _tokens_second, _remaining_second, _cut_second = (
            session._select_recent_messages(session._assets.combined_system_message)
        )
        second_pass_increment = counting_counter.message_count_calls - first_pass_calls

        self.assertEqual(len(selected_first), len(selected_second))
        self.assertEqual(selected_first, selected_second)
        self.assertLessEqual(second_pass_increment, 3)


class ContextStrategySessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assets = RoleplayAssets("Speak briefly", "Name: Alice")
        self.settings = GenerationSettings(0.8, 0.9, 0.05, 1.1, 0.0, 0.0, 128)
        self.counter = _DeterministicTokenCounter()
        self.history = [
            {"role": role, "content": f"{number}: " + "old conversation details " * 12}
            for number in range(1, 7)
            for role in ("user", "assistant")
        ]

    def _session(  # pylint: disable=too-many-arguments
        self,
        repo: ChatHistoryRepository,
        chat_id: str,
        client: HttpJsonClient,
        *,
        model_driven: bool = True,
        keep_recent: int = 2,
    ) -> ChatSession:
        legacy = LegacyContextReduction(self.counter)
        strategy = (
            ModelDrivenContextReduction(
                client=client,
                engine=CompletionEngine(client, self.settings, slot_id=3),
                token_counter=self.counter,
                fallback=legacy,
            )
            if model_driven
            else legacy
        )
        return ChatSession(
            self.assets,
            self.settings,
            client,
            history_repo=repo,
            chat_id=chat_id,
            saved_state=repo.load_chat_state("Alice", chat_id),
            context_max_tokens=1500,
            context_keep_recent_messages=keep_recent,
            context_reduction=strategy,
            token_counter=self.counter,
        )

    @staticmethod
    def _response(content: str, reason: str = "stop") -> dict[str, Any]:
        return {"choices": [{"message": {"content": content}, "finish_reason": reason}]}

    def test_repeated_reductions_and_restart_preserve_all_original_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            repo.save_chat("Alice", chat_id, self.history)
            client = HttpJsonClient("http://localhost")
            for through_id in (2, 4, 6, 8, 10):
                session = self._session(repo, chat_id, client)
                with (
                    patch.object(
                        client,
                        "post_json",
                        side_effect=[
                            self._response(
                                json.dumps({"through_id": through_id, "summary": "Unscoped draft."})
                            ),
                            self._response("Remember the tea."),
                        ],
                    ) as post,
                    patch("builtins.input", side_effect=["/summarize", "/quit"]),
                    redirect_stdout(io.StringIO()) as output,
                ):
                    session.run()
                payload = post.call_args_list[0].args[1]
                data = json.loads(payload["messages"][-1]["content"])
                if through_id < data["allowed_end_ids"][-1]:
                    scoped_prompt = post.call_args_list[1].args[1]["messages"][-1]["content"]
                    self.assertIn(self.history[through_id - 1]["content"], scoped_prompt)
                    self.assertNotIn(self.history[through_id]["content"], scoped_prompt)
                    self.assertEqual(
                        repo.load_chat_state("Alice", chat_id).conversation_summary,
                        "Remember the tea.",
                    )
                self.assertEqual(payload["id_slot"], 3)
                self.assertEqual(data["messages"][0]["id"], through_id - 1)
                self.assertIn(self.history[0]["content"], output.getvalue())
                state = repo.load_chat_state("Alice", chat_id)
                self.assertEqual(state.messages, self.history[through_id:])
                self.assertEqual(state.summary_source_end_id, through_id)
                self.assertEqual(repo.load_chat("Alice", chat_id), self.history)
            legacy = self._session(repo, chat_id, client, model_driven=False)
            self.assertEqual(legacy._messages, self.history[10:])
            self.assertEqual(legacy._archived_messages, self.history[:10])

    def test_automatic_reduction_keeps_active_input_and_dispatches_a_fitting_reply(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            repo.save_chat("Alice", chat_id, self.history)
            client = HttpJsonClient("http://localhost")
            session = self._session(repo, chat_id, client)
            session._context_max_tokens = 850
            with (
                patch.object(
                    client,
                    "post_json",
                    return_value=self._response('{"through_id": 4, "summary": "Tea preference."}'),
                ) as post,
                patch.object(
                    client, "post_json_stream", return_value=iter(["Ginger tea."])
                ) as stream,
                patch("builtins.input", side_effect=["What tea?", "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                session.run()

            control = post.call_args.args[1]
            reply = stream.call_args.args[1]
            for payload in (control, reply):
                prompt_tokens = self.counter.count_completion_tokens(
                    CompletionPrompt.from_request_fields(payload)
                )
                self.assertLessEqual(prompt_tokens + payload["max_tokens"], 850)
            self.assertEqual(reply["messages"][-1]["content"], "What tea?")
            self.assertEqual(reply["messages"][1]["role"], "user")
            self.assertIn("Tea preference.", reply["messages"][1]["content"])
            self.assertEqual(repo.load_chat("Alice", chat_id)[:-2], self.history)

    def test_invalid_nonshrinking_and_truncated_proposals_try_the_fallback_once(self) -> None:
        responses = (
            self._response('{"through_id": 1, "summary": "Cuts a turn."}'),
            self._response(json.dumps({"through_id": 10, "summary": "very long " * 500})),
            self._response('{"through_id": 2, "summary": "Incomplete."}', "length"),
        )
        for response in responses:
            with self.subTest(response=response), tempfile.TemporaryDirectory() as directory:
                repo = ChatHistoryRepository(Path(directory))
                chat_id = repo.create_chat("Alice")
                repo.save_chat("Alice", chat_id, self.history)
                client = HttpJsonClient("http://localhost")
                session = self._session(repo, chat_id, client)
                with (
                    patch.object(
                        client,
                        "post_json",
                        side_effect=[response, self._response("Fallback memory.")],
                    ) as post,
                    redirect_stdout(io.StringIO()),
                ):
                    session._force_summarize_history()
                self.assertEqual(post.call_count, 2)
                self.assertEqual(repo.load_chat_state("Alice", chat_id).messages, self.history[-2:])
                self.assertEqual(repo.load_chat("Alice", chat_id), self.history)

    def test_no_op_on_a_fitting_manual_request_is_not_saved(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            repo.save_chat("Alice", chat_id, self.history)
            client = HttpJsonClient("http://localhost")
            session = self._session(repo, chat_id, client)
            with (
                patch.object(
                    client,
                    "post_json",
                    return_value=self._response('{"through_id": 0, "summary": ""}'),
                ) as post,
                patch.object(repo, "save_chat") as save,
                redirect_stdout(io.StringIO()),
            ):
                session._force_summarize_history()
            post.assert_called_once()
            save.assert_not_called()

    def test_failed_save_restores_transcript_and_prompt_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            repo.save_chat("Alice", chat_id, self.history)
            client = HttpJsonClient("http://localhost")
            session = self._session(repo, chat_id, client)
            original = repo.load_chat_state("Alice", chat_id)
            with (
                patch.object(
                    client,
                    "post_json",
                    side_effect=[
                        self._response('{"through_id": 2, "summary": "Unscoped draft."}'),
                        self._response("Memory."),
                    ],
                ),
                patch.object(repo, "save_chat", side_effect=ChatCliError("Cannot write")),
                self.assertRaisesRegex(ChatCliError, "Cannot write"),
            ):
                session._force_summarize_history()
            self.assertEqual(session._chat_state(), original)
            self.assertEqual(repo.load_chat_state("Alice", chat_id), original)

    def test_regeneration_restores_user_input_after_reopening_a_legacy_cut(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            repo.save_chat(
                "Alice",
                chat_id,
                self.history[-1:],
                "Legacy memory.",
                archived_messages=self.history[:-1],
            )
            client = HttpJsonClient("http://localhost")
            session = self._session(repo, chat_id, client, keep_recent=1)
            with (
                patch.object(
                    client, "post_json_stream", return_value=iter(["New reply"])
                ) as stream,
                redirect_stdout(io.StringIO()),
            ):
                session._regenerate_last_reply()
            payload = stream.call_args.args[1]
            self.assertTrue(
                payload["messages"][-1]["content"].endswith(self.history[-2]["content"])
            )
            state = repo.load_chat_state("Alice", chat_id)
            self.assertEqual(state.summary_source_end_id, len(self.history) - 1)
            self.assertEqual(state.messages[0], self.history[-2])
            self.assertEqual(
                repo.load_chat("Alice", chat_id),
                [*self.history[:-1], {"role": "assistant", "content": "New reply"}],
            )

    def test_model_reduction_recovers_an_oversized_continuation(self) -> None:
        leading_text = "The beginning of the reply."

        class Counter(_DeterministicTokenCounter):
            def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
                if ("assistant", leading_text) in prompt.messages and any(
                    content.startswith("1: old conversation") for _, content in prompt.messages
                ):
                    return 1501
                return super().count_completion_tokens(prompt)

        class Client(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                if payload["messages"][-1]["content"] == "Continue the story.":
                    self._last_stream_finish_reason = "length"
                    yield leading_text
                else:
                    self._last_stream_finish_reason = "stop"
                    yield " The end."

        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            repo.save_chat("Alice", chat_id, self.history)
            self.counter = Counter()
            client = Client("http://localhost")
            session = self._session(repo, chat_id, client)
            with (
                patch.object(
                    client,
                    "post_json",
                    side_effect=[
                        self._response('{"through_id": 2, "summary": "Unscoped draft."}'),
                        self._response("First turn."),
                    ],
                ) as post,
                patch("builtins.input", side_effect=["Continue the story.", "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                session.run()
            self.assertEqual(post.call_count, 2)
            state = repo.load_chat_state("Alice", chat_id)
            self.assertEqual(state.archived_messages, self.history[:2])
            self.assertEqual(state.messages[-1]["content"], leading_text + " The end.")

    def test_long_chat_keeps_each_completion_in_budget_and_preserves_every_turn(self) -> None:
        limit = 500
        turns = [
            f"Scene {number}." + " Discuss the next part of our journey and record the details." * 3
            for number in range(25)
        ]
        requests = []

        def check_budget(payload: dict[str, Any]) -> None:
            prompt_count = self.counter.count_completion_tokens(
                CompletionPrompt.from_request_fields(payload)
            )
            self.assertLessEqual(prompt_count + payload["max_tokens"], limit)
            requests.append(prompt_count)

        def propose(_path: str, payload: dict[str, Any]) -> dict[str, Any]:
            check_budget(payload)
            data = json.loads(payload["messages"][-1]["content"])
            return self._response(
                json.dumps(
                    {
                        "through_id": data["allowed_end_ids"][-1],
                        "summary": "The user is recording the journey.",
                    }
                )
            )

        def reply(_path: str, payload: dict[str, Any]) -> Any:
            check_budget(payload)
            yield "Recorded."

        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            client = HttpJsonClient("http://localhost")
            session = self._session(repo, chat_id, client)
            session._context_max_tokens = limit
            with (
                patch.object(client, "post_json", side_effect=propose) as control,
                patch.object(client, "post_json_stream", side_effect=reply) as answer,
                patch("builtins.input", side_effect=[*turns, "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                session.run()

            self.assertEqual(answer.call_count, len(turns))
            self.assertGreater(control.call_count, 3)
            saved = repo.load_chat("Alice", chat_id)
            self.assertGreater(
                sum(self.counter.count_text_tokens(m["content"]) for m in saved), 2 * limit
            )
            self.assertEqual([entry["content"] for entry in saved[::2]], turns)
            self.assertEqual(len(requests), control.call_count + answer.call_count)

    def test_switch_and_reset_handle_both_views(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            source_id = repo.create_chat("Alice")
            target_id = repo.create_chat("Alice")
            repo.save_chat(
                "Alice",
                source_id,
                self.history[-2:],
                "First chat",
                archived_messages=self.history[:-2],
            )
            repo.save_chat(
                "Alice",
                target_id,
                self.history[-2:],
                "Second chat",
                archived_messages=self.history[:2],
            )
            session = self._session(repo, source_id, HttpJsonClient("http://localhost"))
            with (
                patch("builtins.input", side_effect=[f"/switch {target_id}", "/reset", "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                session.run()
            self.assertEqual(repo.load_chat("Alice", source_id), self.history)
            target = repo.load_chat_state("Alice", target_id)
            self.assertEqual(target.messages, [])
            self.assertEqual(target.archived_messages, [])
            self.assertEqual(target.summary_source_end_id, 0)


if __name__ == "__main__":
    unittest.main()
