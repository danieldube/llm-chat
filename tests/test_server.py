"""Tests for server startup guards and managed client recovery."""

# Protocol doubles intentionally implement minimal interfaces and retain callback
# signatures whose arguments are irrelevant in a given scenario.
# pylint: disable=no-self-use,too-few-public-methods,too-many-public-methods
# pylint: disable=unused-argument,duplicate-code

from __future__ import annotations

import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import MagicMock, patch

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError
from llm_chat.server import (
    HttpJsonClient,
    ManagedServerClient,
    ServerOptions,
    SharedLlamaServerGuard,
    discover_remote_context_size,
    discover_remote_default_model,
    discover_server_slots,
    reserve_slot_for_session,
    reserve_slots_for_session,
)


class SharedLlamaServerGuardTests(unittest.TestCase):
    """Verify cross-process startup checks and model compatibility logic."""

    def _server_options(self, tmp_dir: str, model: str = "repo/model:Q4") -> ServerOptions:
        root = Path(tmp_dir)
        return ServerOptions(
            llama_cpp_path=root,
            host="127.0.0.1",
            port=8080,
            model=model,
            ctx_size=4096,
            threads=4,
            threads_batch=4,
            startup_timeout_seconds=5.0,
            log_path=root / "generated" / "llama-server.log",
        )

    def _remote_server_options(
        self, tmp_dir: str, host: str = "https://example.com", port: int = 8000
    ) -> ServerOptions:
        root = Path(tmp_dir)
        return ServerOptions(
            llama_cpp_path=root,
            host=host,
            port=port,
            model="repo/model:Q4",
            ctx_size=4096,
            threads=4,
            threads_batch=4,
            startup_timeout_seconds=5.0,
            log_path=root / "generated" / "llama-server.log",
        )

    def _generation_settings(self) -> GenerationSettings:
        return GenerationSettings(
            temperature=0.8,
            top_p=0.9,
            min_p=0.05,
            repeat_penalty=1.1,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            max_tokens=128,
        )

    def test_reuses_running_server_when_model_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            guard = SharedLlamaServerGuard(
                self._server_options(tmp_dir), self._generation_settings()
            )
            fake_lock = MagicMock()
            fake_lock.__enter__ = MagicMock(return_value=fake_lock)
            fake_lock.__exit__ = MagicMock(return_value=None)

            with (
                patch.object(guard, "_acquire_startup_lock", return_value=fake_lock),
                patch.object(guard, "_is_server_ready", return_value=True),
                patch.object(guard, "_detect_running_model", return_value="repo/model:Q4"),
                patch("llm_chat.server.LlamaServerProcess.start") as start_mock,
            ):
                status = guard.ensure_server_running()

            start_mock.assert_not_called()
            self.assertEqual(status, "reused")

    def test_remote_base_url_keeps_scheme_default_port_when_url_has_no_port(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            options = self._remote_server_options(
                tmp_dir,
                host="https://mw0fznrc45gmqx-8000.proxy.runpod.net",
                port=8000,
            )
            self.assertTrue(options.is_remote)
            self.assertEqual(
                options.base_url,
                "https://mw0fznrc45gmqx-8000.proxy.runpod.net",
            )

    def test_remote_base_url_preserves_explicit_url_port(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            options = self._remote_server_options(
                tmp_dir,
                host="https://example.com:8443",
                port=8000,
            )
            self.assertTrue(options.is_remote)
            self.assertEqual(options.base_url, "https://example.com:8443")

    def test_remote_mode_does_not_start_local_server_when_unreachable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            guard = SharedLlamaServerGuard(
                self._remote_server_options(tmp_dir), self._generation_settings()
            )
            fake_lock = MagicMock()
            fake_lock.__enter__ = MagicMock(return_value=fake_lock)
            fake_lock.__exit__ = MagicMock(return_value=None)

            with (
                patch.object(guard, "_acquire_startup_lock", return_value=fake_lock),
                patch.object(guard, "_is_server_ready", return_value=False),
                patch.object(guard, "_is_server_loading", return_value=False),
                patch("llm_chat.server.LlamaServerProcess.start") as start_mock,
                self.assertRaises(ChatCliError) as ctx,
            ):
                guard.ensure_server_running()

            start_mock.assert_not_called()
            self.assertIn("Remote llama-server is not reachable", ctx.exception.message)
            self.assertIn(
                "will not start a local llama-server process",
                " ".join(ctx.exception.hints or []),
            )

    def test_fails_when_running_server_model_differs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            guard = SharedLlamaServerGuard(
                self._server_options(tmp_dir), self._generation_settings()
            )
            fake_lock = MagicMock()
            fake_lock.__enter__ = MagicMock(return_value=fake_lock)
            fake_lock.__exit__ = MagicMock(return_value=None)

            with (
                patch.object(guard, "_acquire_startup_lock", return_value=fake_lock),
                patch.object(guard, "_is_server_ready", return_value=True),
                patch.object(guard, "_detect_running_model", return_value="different/model:Q8"),
                self.assertRaises(ChatCliError) as ctx,
            ):
                guard.ensure_server_running()

            self.assertIn("different model", ctx.exception.message)

    def test_accepts_matching_hf_ref_and_resolved_cache_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            guard = SharedLlamaServerGuard(
                self._server_options(
                    tmp_dir, model="bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:Q4_K_M"
                ),
                self._generation_settings(),
            )
            fake_lock = MagicMock()
            fake_lock.__enter__ = MagicMock(return_value=fake_lock)
            fake_lock.__exit__ = MagicMock(return_value=None)

            running_path = (
                "/home/example-user/.cache/huggingface/hub/"
                "models--bartowski--dolphin-2.9.4-llama3.1-8b-GGUF/snapshots/abc123/"
                "dolphin-2.9.4-llama3.1-8b-Q4_K_M.gguf"
            )

            with (
                patch.object(guard, "_acquire_startup_lock", return_value=fake_lock),
                patch.object(guard, "_is_server_ready", return_value=True),
                patch.object(guard, "_detect_running_model", return_value=running_path),
                patch("llm_chat.server.LlamaServerProcess.start") as start_mock,
            ):
                guard.ensure_server_running()

            start_mock.assert_not_called()

    def test_rejects_same_repo_when_quant_differs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            guard = SharedLlamaServerGuard(
                self._server_options(
                    tmp_dir, model="bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:Q8_0"
                ),
                self._generation_settings(),
            )
            fake_lock = MagicMock()
            fake_lock.__enter__ = MagicMock(return_value=fake_lock)
            fake_lock.__exit__ = MagicMock(return_value=None)

            running_path = (
                "/home/example-user/.cache/huggingface/hub/"
                "models--bartowski--dolphin-2.9.4-llama3.1-8b-GGUF/snapshots/abc123/"
                "dolphin-2.9.4-llama3.1-8b-Q4_K_M.gguf"
            )

            with (
                patch.object(guard, "_acquire_startup_lock", return_value=fake_lock),
                patch.object(guard, "_is_server_ready", return_value=True),
                patch.object(guard, "_detect_running_model", return_value=running_path),
                self.assertRaises(ChatCliError) as ctx,
            ):
                guard.ensure_server_running()

            self.assertIn("different model", ctx.exception.message)

    def test_starts_server_when_none_is_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            guard = SharedLlamaServerGuard(
                self._server_options(tmp_dir), self._generation_settings()
            )
            fake_lock = MagicMock()
            fake_lock.__enter__ = MagicMock(return_value=fake_lock)
            fake_lock.__exit__ = MagicMock(return_value=None)

            with (
                patch.object(guard, "_acquire_startup_lock", return_value=fake_lock),
                patch.object(guard, "_is_server_ready", return_value=False),
                patch.object(guard, "_is_server_loading", return_value=False),
                patch("llm_chat.server.LlamaServerProcess.start") as start_mock,
            ):
                status = guard.ensure_server_running()

            start_mock.assert_called_once()
            self.assertEqual(status, "started")

    def test_reuses_server_when_health_endpoint_reports_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            guard = SharedLlamaServerGuard(
                self._server_options(tmp_dir), self._generation_settings()
            )
            fake_lock = MagicMock()
            fake_lock.__enter__ = MagicMock(return_value=fake_lock)
            fake_lock.__exit__ = MagicMock(return_value=None)

            with (
                patch.object(guard, "_acquire_startup_lock", return_value=fake_lock),
                patch.object(guard, "_is_server_ready", return_value=False),
                patch.object(guard, "_is_server_loading", return_value=True),
                patch.object(guard, "_wait_for_loading_server", return_value="ready"),
                patch.object(guard, "_detect_running_model", return_value="repo/model:Q4"),
                patch("llm_chat.server.LlamaServerProcess.start") as start_mock,
            ):
                status = guard.ensure_server_running()

            start_mock.assert_not_called()
            self.assertEqual(status, "reused")


class ManagedServerClientTests(unittest.TestCase):
    """Verify automatic server recovery behavior for request failures."""

    class _FakeGuard:
        def __init__(self) -> None:
            self.ensure_calls = 0
            self.log_path = Path("generated/llama-server.log")

        def ensure_server_running(self) -> None:
            self.ensure_calls += 1

    class _RetryOnceClient:
        def __init__(self) -> None:
            self.calls = 0

        def get_json(self, path: str) -> dict[str, str]:
            raise NotImplementedError

        def post_json(self, path: str, payload: dict[str, object]) -> dict[str, str]:
            self.calls += 1
            if self.calls == 1:
                raise ChatCliError("Cannot reach llama-server at http://127.0.0.1:8080")
            return {"status": "ok"}

        def post_json_stream(self, path: str, payload: dict[str, object]):
            raise NotImplementedError

    class _StreamReconnectClient:
        def __init__(self) -> None:
            self.calls = 0

        def get_json(self, path: str) -> dict[str, str]:
            raise NotImplementedError

        def post_json(self, path: str, payload: dict[str, object]) -> dict[str, str]:
            raise NotImplementedError

        def post_json_stream(self, path: str, payload: dict[str, object]):
            self.calls += 1
            if self.calls == 1:
                raise ChatCliError("Cannot reach llama-server at http://127.0.0.1:8080")
            yield "ok"

    class _PartialStreamDisconnectClient:
        def get_json(self, path: str) -> dict[str, str]:
            raise NotImplementedError

        def post_json(self, path: str, payload: dict[str, object]) -> dict[str, str]:
            raise NotImplementedError

        def post_json_stream(self, path: str, payload: dict[str, object]):
            yield "partial"
            raise ChatCliError("Cannot reach llama-server at http://127.0.0.1:8080")

    def test_post_json_retries_after_server_becomes_unreachable(self) -> None:
        guard = self._FakeGuard()
        client = ManagedServerClient(self._RetryOnceClient(), guard)

        response = client.post_json("/v1/chat/completions", {"stream": False})

        self.assertEqual(response, {"status": "ok"})
        self.assertEqual(guard.ensure_calls, 2)

    def test_post_json_stream_retries_when_disconnect_happens_before_output(self) -> None:
        guard = self._FakeGuard()
        client = ManagedServerClient(self._StreamReconnectClient(), guard)

        deltas = list(client.post_json_stream("/v1/chat/completions", {"stream": True}))

        self.assertEqual(deltas, ["ok"])
        self.assertEqual(guard.ensure_calls, 2)
        self.assertEqual(client.last_stream_retry_count, 1)
        self.assertIsNotNone(client.last_stream_health_check_seconds)
        self.assertGreaterEqual(client.last_stream_health_check_seconds or 0.0, 0.0)

    def test_post_json_stream_raises_clear_error_when_disconnect_happens_mid_stream(self) -> None:
        guard = self._FakeGuard()
        client = ManagedServerClient(self._PartialStreamDisconnectClient(), guard)

        with self.assertRaises(ChatCliError) as ctx:
            list(client.post_json_stream("/v1/chat/completions", {"stream": True}))

        self.assertIn("lost while streaming", ctx.exception.message)
        self.assertEqual(guard.ensure_calls, 2)


class SlotInventoryTests(unittest.TestCase):
    """Verify llama-server slot probing and reservation behavior."""

    class _SlotsClient:
        def __init__(self, payload: object) -> None:
            self._payload = payload

        def get_json(self, path: str) -> object:
            if path != "/slots":
                raise AssertionError(f"unexpected path {path}")
            return self._payload

    class _NoSlotsClient:
        def get_json(self, path: str) -> object:
            raise ChatCliError("GET /slots failed with HTTP 404: not found")

    def test_discover_server_slots_parses_used_and_free_slots(self) -> None:
        inventory = discover_server_slots(
            self._SlotsClient(
                {
                    "slots": [
                        {"id_slot": 0, "state": "processing"},
                        {"id_slot": 1, "state": "idle"},
                    ]
                }
            )
        )

        self.assertTrue(inventory.supported)
        self.assertEqual(inventory.used_slot_ids, [0])
        self.assertEqual(inventory.free_slot_ids, [1])

    def test_discover_server_slots_handles_unsupported_endpoint(self) -> None:
        inventory = discover_server_slots(self._NoSlotsClient())

        self.assertFalse(inventory.supported)
        self.assertIn("/slots endpoint", inventory.reason or "")

    def test_reserve_slot_for_session_fails_when_no_free_slot(self) -> None:
        inventory = discover_server_slots(
            self._SlotsClient(
                {
                    "slots": [
                        {"id_slot": 0, "state": "processing"},
                        {"id_slot": 1, "state": "busy"},
                    ]
                }
            )
        )

        with tempfile.TemporaryDirectory() as tmp_dir, self.assertRaises(ChatCliError) as ctx:
            reserve_slot_for_session(inventory, Path(tmp_dir) / "slot-locks")

        self.assertIn("All llama-server slots are currently in use", ctx.exception.message)

    def test_reserve_two_slots_reports_single_slot_capacity_before_locking(self) -> None:
        inventory = discover_server_slots(self._SlotsClient([{"id": 0, "is_processing": False}]))

        with tempfile.TemporaryDirectory() as tmp_dir:
            lock_dir = Path(tmp_dir) / "slot-locks"
            with self.assertRaisesRegex(ChatCliError, r"requires 2 .* /slots reports 1") as ctx:
                reserve_slots_for_session(inventory, lock_dir, 2)

            self.assertFalse(lock_dir.exists())
            self.assertIn("--parallel 2", " ".join(ctx.exception.hints or []))
            self.assertIn("--disable-thinking", " ".join(ctx.exception.hints or []))


class RemoteDefaultsDiscoveryTests(unittest.TestCase):
    """Verify remote model and context auto-discovery behavior."""

    class _PayloadClient:
        def __init__(self, payloads: dict[str, object]) -> None:
            self._payloads = payloads

        def get_json(self, path: str) -> object:
            if path not in self._payloads:
                raise ChatCliError(f"GET {path} failed with HTTP 404: not found")
            return self._payloads[path]

    def test_discover_remote_context_size_reads_n_ctx_from_props(self) -> None:
        client = self._PayloadClient(
            {
                "/props": {
                    "default_generation_settings": {"n_ctx": 8192},
                    "n_ctx": 4096,
                }
            }
        )

        self.assertEqual(discover_remote_context_size(client), 4096)

    def test_discover_remote_default_model_returns_single_model(self) -> None:
        client = self._PayloadClient(
            {
                "/v1/models": {
                    "data": [
                        {
                            "id": "/workspace/models/dolphin.gguf",
                        }
                    ]
                }
            }
        )

        self.assertEqual(discover_remote_default_model(client), "/workspace/models/dolphin.gguf")

    def test_discover_remote_default_model_fails_with_multiple_models(self) -> None:
        client = self._PayloadClient(
            {
                "/v1/models": {
                    "data": [
                        {"id": "/workspace/models/a.gguf"},
                        {"id": "/workspace/models/b.gguf"},
                    ]
                }
            }
        )

        with self.assertRaises(ChatCliError) as ctx:
            discover_remote_default_model(client)

        self.assertIn("Multiple models are available", ctx.exception.message)
        self.assertIn("/workspace/models/a.gguf", " ".join(ctx.exception.hints or []))
        self.assertIn("/workspace/models/b.gguf", " ".join(ctx.exception.hints or []))


class HttpJsonClientHeaderTests(unittest.TestCase):
    """Verify outbound requests include compatibility headers."""

    class _FakeResponse:
        def __init__(self, body: bytes) -> None:
            self._body = body
            self.headers = Message()

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def read(self) -> bytes:
            return self._body

        def __iter__(self):
            return iter(self._body.splitlines())

    def test_get_json_sends_llm_chat_user_agent(self) -> None:
        client = HttpJsonClient("https://example.com")
        captured_user_agent: list[str] = []

        def fake_urlopen(request, timeout):
            captured_user_agent.append(request.headers.get("User-agent", ""))
            return self._FakeResponse(b'{"status":"ok"}')

        with patch("llm_chat.server.urlopen", side_effect=fake_urlopen):
            response = client.get_json("/health")

        self.assertEqual(response, {"status": "ok"})
        self.assertEqual(captured_user_agent, ["llm-chat/1.0"])

    def test_post_json_stream_sends_llm_chat_user_agent(self) -> None:
        client = HttpJsonClient("https://example.com")
        captured_user_agent: list[str] = []

        def fake_urlopen(request, timeout):
            captured_user_agent.append(request.headers.get("User-agent", ""))
            return self._FakeResponse(b'{"choices":[{"message":{"content":"JSON reply"}}]}')

        with patch("llm_chat.server.urlopen", side_effect=fake_urlopen):
            self.assertEqual(list(client.post_json_stream("/v1/chat/completions", {})), [])

        self.assertEqual(captured_user_agent, ["llm-chat/1.0"])

    def test_stream_yields_final_delta_and_preserves_finish_reason(self) -> None:
        client = HttpJsonClient("https://example.com")
        response = self._FakeResponse(
            b'data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":"stop"}]}\n\n'
        )
        response.headers["Content-Type"] = "text/event-stream"
        with patch("llm_chat.server.urlopen", return_value=response):
            self.assertEqual(list(client.post_json_stream("/v1/chat/completions", {})), ["Answer"])
        self.assertEqual(client.last_stream_finish_reason, "stop")

    def test_empty_event_stream_is_incomplete(self) -> None:
        client = HttpJsonClient("https://example.com")
        response = self._FakeResponse(b"")
        response.headers["Content-Type"] = "text/event-stream"
        with (
            patch("llm_chat.server.urlopen", return_value=response),
            self.assertRaisesRegex(ChatCliError, "stream ended before completion"),
        ):
            list(client.post_json_stream("/v1/chat/completions", {}))


if __name__ == "__main__":
    unittest.main()
