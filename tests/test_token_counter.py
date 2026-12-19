"""Tests for llama.cpp-backed exact token counting."""

# The HTTP handler must use BaseHTTPRequestHandler's do_POST name, while white-box chat
# assertions and complete request fixtures are clearer than public test-only hooks.
# pylint: disable=invalid-name,protected-access,too-many-locals,no-self-use,duplicate-code

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import Mock, call
from urllib.error import HTTPError

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession
from llm_chat.errors import ChatCliError
from llm_chat.server import HttpJsonClient
from llm_chat.token_counter import CompletionPrompt, LlamaCppTokenCounter


class CompletionPromptCounterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.prompt = CompletionPrompt.from_messages(
            [{"role": "user", "content": "Hello"}], enable_thinking=False
        )
        self.client = Mock(spec=HttpJsonClient)
        self.counter = LlamaCppTokenCounter(self.client)

    def test_native_count_reuses_prompt_fields_and_caches_result(self) -> None:
        self.client.post_json.return_value = {"input_tokens": 25}

        self.assertEqual(self.counter.count_completion_tokens(self.prompt), 25)
        self.assertEqual(self.counter.count_completion_tokens(self.prompt), 25)
        self.client.post_json.assert_called_once_with(
            "/v1/chat/completions/input_tokens", self.prompt.to_request_fields()
        )

    def test_missing_native_endpoint_uses_completion_tokenizer_settings(self) -> None:
        missing = ChatCliError("Endpoint missing")
        missing.__cause__ = HTTPError("", 404, "Not Found", {}, None)
        self.client.post_json.side_effect = [
            missing,
            {"prompt": "rendered"},
            {"tokens": list(range(25))},
            {"prompt": "next"},
            {"tokens": [1, 2]},
        ]
        next_prompt = CompletionPrompt.from_messages([{"role": "user", "content": "Next"}])

        self.assertEqual(self.counter.count_completion_tokens(self.prompt), 25)
        self.assertEqual(self.counter.count_completion_tokens(next_prompt), 2)
        self.assertEqual(
            self.client.post_json.call_args_list[:3],
            [
                call("/v1/chat/completions/input_tokens", self.prompt.to_request_fields()),
                call("/apply-template", self.prompt.to_request_fields()),
                call(
                    "/tokenize",
                    {
                        "content": "rendered",
                        "with_pieces": False,
                        "add_special": True,
                        "parse_special": True,
                    },
                ),
            ],
        )
        self.assertEqual(self.client.post_json.call_count, 5)

    def test_native_count_failure_propagates(self) -> None:
        self.client.post_json.side_effect = ChatCliError("Server unavailable")

        with self.assertRaisesRegex(ChatCliError, "Server unavailable"):
            self.counter.count_completion_tokens(self.prompt)
        self.client.post_json.assert_called_once()

    def test_native_count_rejects_boolean(self) -> None:
        self.client.post_json.return_value = {"input_tokens": True}

        with self.assertRaisesRegex(ChatCliError, "unexpected response format"):
            self.counter.count_completion_tokens(self.prompt)
        self.client.post_json.assert_called_once()


def _mock_apply_template(messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    parts: list[str] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "")
        parts.append(f"<|{role}|>\n{content}\n")
    if add_generation_prompt:
        parts.append("<|assistant|>\n")
    return "".join(parts)


def _mock_tokenize(text: str) -> list[str]:
    return [token for token in text.split() if token]


class _LlamaTokenHandler(BaseHTTPRequestHandler):
    apply_template_calls = 0
    tokenize_calls = 0

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        payload = json.loads(body)

        if self.path == "/apply-template":
            type(self).apply_template_calls += 1
            messages = payload.get("messages", [])
            add_generation_prompt = bool(payload.get("add_generation_prompt", False))
            rendered = _mock_apply_template(messages, add_generation_prompt)
            self._send_json({"prompt": rendered})
            return

        if self.path == "/tokenize":
            type(self).tokenize_calls += 1
            content = str(payload.get("content", ""))
            tokens = _mock_tokenize(content)
            if payload.get("add_special"):
                tokens.insert(0, "<bos>")
            self._send_json({"tokens": list(range(len(tokens)))})
            return

        self.send_response(404)
        self.end_headers()

    # BaseHTTPRequestHandler names this parameter ``format``; matching the override
    # contract is clearer than renaming it and triggering an incompatible-signature error.
    def log_message(  # pylint: disable=redefined-builtin
        self, format: str, *args: object
    ) -> None:
        del format, args

    def _send_json(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class LlamaCppTokenCounterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _LlamaTokenHandler.apply_template_calls = 0
        _LlamaTokenHandler.tokenize_calls = 0
        cls._server = ThreadingHTTPServer(("127.0.0.1", 0), _LlamaTokenHandler)
        cls._thread = threading.Thread(target=cls._server.serve_forever, daemon=True)
        cls._thread.start()
        cls._base_url = f"http://127.0.0.1:{cls._server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._server.shutdown()
        cls._server.server_close()
        cls._thread.join(timeout=1.0)

    def test_count_message_tokens_uses_apply_template_and_tokenize(self) -> None:
        client = HttpJsonClient(self._base_url)
        counter = LlamaCppTokenCounter(client)
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "hello there"},
        ]

        expected_prompt = _mock_apply_template(messages, add_generation_prompt=True)
        expected_tokens = len(_mock_tokenize(expected_prompt)) + 1

        tokens = counter.count_message_tokens(messages, add_generation_prompt=True)

        self.assertEqual(tokens, expected_tokens)
        self.assertGreaterEqual(_LlamaTokenHandler.apply_template_calls, 1)
        self.assertGreaterEqual(_LlamaTokenHandler.tokenize_calls, 1)

    def test_chat_session_uses_injected_llama_counter_for_context_budgeting(self) -> None:
        assets = RoleplayAssets(
            system_prompt="System prompt",
            character_profile="Name: Alice\nRole: Assistant",
        )
        settings = GenerationSettings(
            temperature=0.8,
            top_p=0.9,
            min_p=0.05,
            repeat_penalty=1.1,
            presence_penalty=0.2,
            frequency_penalty=0.1,
            max_tokens=64,
        )

        class _MockChatClient:
            def post_json_stream(self, path: str, payload: dict[str, Any]):
                del path, payload
                yield "ok"

            def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
                del path, payload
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

        token_counter = LlamaCppTokenCounter(HttpJsonClient(self._base_url))
        session = ChatSession(
            assets,
            settings,
            _MockChatClient(),
            context_max_tokens=300,
            context_reduction_threshold_ratio=0.05,
            context_keep_recent_messages=1,
            token_counter=token_counter,
        )
        session._messages = [
            {"role": "user", "content": "first message with extra words"},
            {"role": "assistant", "content": "assistant reply with extra words"},
            {"role": "user", "content": "latest prompt"},
        ]

        with redirect_stdout(io.StringIO()):
            reply = session._request_reply()

        self.assertEqual(reply, "ok")
        self.assertGreaterEqual(_LlamaTokenHandler.apply_template_calls, 2)
        self.assertGreaterEqual(_LlamaTokenHandler.tokenize_calls, 2)


if __name__ == "__main__":
    unittest.main()
