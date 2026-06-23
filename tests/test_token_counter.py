"""Tests for llama.cpp-backed token counting."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession
from llm_chat.server import HttpJsonClient
from llm_chat.token_counter import LlamaCppTokenCounter


class _MockLlamaServer:
    def __init__(
        self,
        *,
        input_tokens_status: int = 200,
        input_tokens: int = 42,
        fallback_prompt: str = "<templated-prompt>",
        fallback_tokens: list[int] | None = None,
        n_ctx: int = 4096,
    ) -> None:
        self._input_tokens_status = input_tokens_status
        self._input_tokens = input_tokens
        self._fallback_prompt = fallback_prompt
        self._fallback_tokens = fallback_tokens or [1, 2, 3, 4]
        self._n_ctx = n_ctx
        self.request_counts: dict[str, int] = {}
        self._server = self._build_server()
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _MockLlamaServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)

    def _build_server(self) -> ThreadingHTTPServer:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parent.request_counts[self.path] = parent.request_counts.get(self.path, 0) + 1
                if self.path == "/props":
                    self._send_json({"default_generation_settings": {"n_ctx": parent._n_ctx}})
                    return
                self._send_json({"error": "not found"}, status=404)

            def do_POST(self) -> None:  # noqa: N802
                parent.request_counts[self.path] = parent.request_counts.get(self.path, 0) + 1
                _ = self._read_json_body()

                if self.path == "/v1/chat/completions/input_tokens":
                    if parent._input_tokens_status != 200:
                        self._send_json(
                            {"error": "unsupported endpoint"},
                            status=parent._input_tokens_status,
                        )
                        return
                    self._send_json({"object": "response.input_tokens", "input_tokens": parent._input_tokens})
                    return

                if self.path == "/apply-template":
                    self._send_json({"prompt": parent._fallback_prompt})
                    return

                if self.path == "/tokenize":
                    self._send_json({"tokens": parent._fallback_tokens})
                    return

                self._send_json({"error": "not found"}, status=404)

            def _read_json_body(self) -> Any:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))

            def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
                return

        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


class LlamaCppTokenCounterTests(unittest.TestCase):
    def test_counts_chat_tokens_from_input_tokens_endpoint(self) -> None:
        with _MockLlamaServer(input_tokens=37) as server:
            client = HttpJsonClient(server.base_url, timeout_seconds=5.0)
            counter = LlamaCppTokenCounter(client)

            tokens = counter.count_messages([
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Explain context windows."},
            ])

            self.assertEqual(tokens, 37)
            self.assertEqual(server.request_counts.get("/v1/chat/completions/input_tokens"), 1)
            self.assertIsNone(server.request_counts.get("/apply-template"))
            self.assertIsNone(server.request_counts.get("/tokenize"))

    def test_falls_back_to_apply_template_and_tokenize_when_endpoint_is_unsupported(self) -> None:
        with _MockLlamaServer(input_tokens_status=404, fallback_tokens=[10, 11, 12, 13, 14]) as server:
            client = HttpJsonClient(server.base_url, timeout_seconds=5.0)
            counter = LlamaCppTokenCounter(client)

            tokens = counter.count_messages([
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Explain context windows."},
            ])

            self.assertEqual(tokens, 5)
            self.assertEqual(server.request_counts.get("/v1/chat/completions/input_tokens"), 1)
            self.assertEqual(server.request_counts.get("/apply-template"), 1)
            self.assertEqual(server.request_counts.get("/tokenize"), 1)

    def test_reads_context_size_from_props(self) -> None:
        with _MockLlamaServer(n_ctx=8192) as server:
            client = HttpJsonClient(server.base_url, timeout_seconds=5.0)
            counter = LlamaCppTokenCounter(client)

            self.assertEqual(counter.get_context_size(), 8192)

    def test_chat_session_uses_injected_token_counter(self) -> None:
        class _NoopChatClient:
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("not used in this test")

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                raise AssertionError("not used in this test")

        assets = RoleplayAssets(
            system_prompt="You are helpful",
            character_profile="Name: Alice\nRole: Assistant",
        )
        settings = GenerationSettings(
            temperature=0.8,
            top_p=0.9,
            min_p=0.05,
            repeat_penalty=1.1,
            presence_penalty=0.1,
            frequency_penalty=0.2,
            max_tokens=200,
        )

        with _MockLlamaServer(input_tokens=77) as server:
            token_counter = LlamaCppTokenCounter(HttpJsonClient(server.base_url, timeout_seconds=5.0))
            session = ChatSession(
                assets,
                settings,
                _NoopChatClient(),
                token_counter=token_counter,
            )

            token_count = session._messages_token_cost([{"role": "user", "content": "hello"}])

            self.assertEqual(token_count, 77)
            self.assertEqual(server.request_counts.get("/v1/chat/completions/input_tokens"), 1)


if __name__ == "__main__":
    unittest.main()

