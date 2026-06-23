"""Tests for server startup guards and managed client recovery."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError
from llm_chat.server import (
    ManagedServerClient,
    ServerOptions,
    SharedLlamaServerGuard,
    discover_server_slots,
    reserve_slot_for_session,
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


if __name__ == "__main__":
    unittest.main()
