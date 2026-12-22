"""Tests for CLI argument parsing."""

# CLI tests deliberately keep each complete startup scenario in one method and verify
# cleanup through a private spy hook rather than expanding the production API.
# pylint: disable=protected-access,too-many-locals,too-many-public-methods
# pylint: disable=too-many-statements,too-many-try-statements,duplicate-code

from __future__ import annotations

import json
import multiprocessing
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

from llm_chat.cli import DEFAULT_MODEL, entrypoint, parse_args, run
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository
from llm_chat.server import SlotInfo, SlotInventory


def _acquire_chat_lock_in_child(
    base_dir: str,
    character_name: str,
    chat_id: str,
    queue: multiprocessing.Queue,
) -> None:
    repo = ChatHistoryRepository(Path(base_dir))
    try:
        lock = repo.acquire_chat_lock(character_name, chat_id)
        lock.release()
        queue.put("acquired")
    except ChatCliError as error:
        queue.put(error.message)


class CliValidationTests(unittest.TestCase):
    """Test CLI argument parsing and validation."""

    def test_cli_rejects_zero_recent_messages(self) -> None:
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as error:
            parse_args(["--context-keep-recent-messages", "0"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn(
            "--context-keep-recent-messages: value must be a positive integer", stderr.getvalue()
        )

    def test_parse_args_rejects_non_positive_port(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--port", "0"])

    def test_parse_args_accepts_context_reduction_threshold_ratio(self) -> None:
        args = parse_args(["--context-reduction-threshold-ratio", "0.75"])
        self.assertEqual(args.context_reduction_threshold_ratio, 0.75)

    def test_parse_args_rejects_context_reduction_threshold_ratio_above_one(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--context-reduction-threshold-ratio", "1.2"])

    def test_small_thinking_override_does_not_block_disabled_chat(self) -> None:
        with patch("llm_chat.cli._run_chat_mode", return_value=0) as start:
            self.assertEqual(run(["--thinking-max-tokens", "127", "--disable-thinking"]), 0)
            self.assertEqual(start.call_args.args[0].thinking_max_tokens, 127)

    def test_unknown_arguments_fail_before_chat_starts(self) -> None:
        for argument in ("unknown-command", "--unknown-option", "chat"):
            with self.subTest(argument=argument):
                with (
                    redirect_stderr(StringIO()) as stderr,
                    patch("llm_chat.cli._run_chat_mode") as start,
                    self.assertRaises(SystemExit) as error,
                ):
                    run([argument])
                self.assertEqual(error.exception.code, 2)
                self.assertIn(f"unrecognized arguments: {argument}", stderr.getvalue())
                start.assert_not_called()

    def test_help_describes_context_limit_and_reduction_threshold_relationship(self) -> None:
        stream = StringIO()
        with self.assertRaises(SystemExit), redirect_stdout(stream):
            parse_args(["--help"])

        output = " ".join(stream.getvalue().split())
        self.assertIn(
            "Chat context limit in tokens for the rendered prompt and generated output",
            output,
        )
        self.assertIn(
            "Fraction of the effective chat context limit used as the reduction threshold",
            output,
        )

    def test_run_does_not_load_character_facts_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            memories = root / "memories.md"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            memories.write_text("- Alice loves tea", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    side_effect=ChatCliError("startup failed for test"),
                ),
                patch("llm_chat.cli.parse_memory_markdown") as parse_memories,
                self.assertRaises(ChatCliError),
            ):
                run(
                    [
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--memories",
                        str(memories),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                    ]
                )

            parse_memories.assert_not_called()

    def test_run_loads_character_facts_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            memories = root / "memories.md"
            history_dir = root / "chats"
            memory_db = root / "memories.db"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            memories.write_text("- Alice loves tea", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    side_effect=ChatCliError("startup failed for test"),
                ),
                patch("llm_chat.cli.parse_memory_markdown", return_value=[]) as parse_memories,
                self.assertRaises(ChatCliError),
            ):
                run(
                    [
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--enable-memory",
                        "--memories",
                        str(memories),
                        "--memory-db-path",
                        str(memory_db),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                    ]
                )

            parse_memories.assert_called_once()

    def test_startup_failure_releases_chat_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    side_effect=ChatCliError("startup failed for test"),
                ),
                self.assertRaises(ChatCliError),
            ):
                run(
                    [
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--ctx-size",
                        "4096",
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                    ]
                )

            repo = ChatHistoryRepository(history_dir)
            chat_id = repo.latest_chat_id("Alice")
            self.assertIsNotNone(chat_id)

            ctx = multiprocessing.get_context("fork")
            queue: multiprocessing.Queue = ctx.Queue()
            process = ctx.Process(
                target=_acquire_chat_lock_in_child,
                args=(str(history_dir), "Alice", str(chat_id), queue),
            )
            process.start()
            process.join(timeout=5)

            self.assertFalse(process.is_alive())
            child_result = queue.get(timeout=2)
            self.assertEqual(child_result, "acquired")

    def test_startup_fails_when_all_slots_are_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            used_slots = SlotInventory(
                supported=True,
                slots=[SlotInfo(slot_id=0, in_use=True), SlotInfo(slot_id=1, in_use=True)],
            )

            with (
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    return_value="reused",
                ),
                patch("llm_chat.cli.discover_server_slots", return_value=used_slots),
                self.assertRaises(ChatCliError) as ctx,
            ):
                run(
                    [
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--ctx-size",
                        "4096",
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                    ]
                )

            self.assertIn("All llama-server slots are currently in use", ctx.exception.message)

    def test_verbose_startup_logs_slot_inventory_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"
            debug_log = root / "chat-debug.log"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            slot_inventory = SlotInventory(
                supported=True,
                slots=[SlotInfo(slot_id=0, in_use=True), SlotInfo(slot_id=1, in_use=False)],
            )

            with (
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    return_value="reused",
                ),
                patch("llm_chat.cli.discover_server_slots", return_value=slot_inventory),
                patch(
                    "llm_chat.cli.ChatSession.run",
                    autospec=True,
                    side_effect=lambda session: session._release_chat_lock(),
                ),
                patch("llm_chat.cli.time.sleep", return_value=None),
            ):
                exit_code = run(
                    [
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--ctx-size",
                        "4096",
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                        "--disable-thinking",
                        "--verbose",
                        "--chat-debug-log-file",
                        str(debug_log),
                    ]
                )

            self.assertEqual(exit_code, 0)
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn(
                "[*] Slot inventory: slot_support=supported, used_slots=1, free_slots=1, "
                "used_ids=[0], free_ids=[1]",
                trace,
            )

    def test_remote_mode_auto_discovers_model_and_ctx_size_when_unspecified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            unsupported_slots = SlotInventory(supported=False, slots=[], reason="disabled")

            with (
                patch(
                    "llm_chat.cli.discover_remote_default_model",
                    return_value="/workspace/models/only.gguf",
                ) as model_discovery,
                patch(
                    "llm_chat.cli.discover_remote_context_size",
                    return_value=8192,
                ) as ctx_discovery,
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    return_value="reused",
                ),
                patch("llm_chat.cli.discover_server_slots", return_value=unsupported_slots),
                patch("llm_chat.cli.ChatSession", autospec=True) as chat_session_cls,
                patch("llm_chat.cli.time.sleep", return_value=None),
            ):
                chat_session_cls.return_value.run.return_value = None
                exit_code = run(
                    [
                        "--host",
                        "https://example.com",
                        "--port",
                        "8000",
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                        "--disable-thinking",
                    ]
                )

            self.assertEqual(exit_code, 0)
            model_discovery.assert_called_once()
            ctx_discovery.assert_called_once()
            session_kwargs = chat_session_cls.call_args.kwargs
            self.assertEqual(session_kwargs["context_max_tokens"], 7000)

    def test_remote_context_discovery_updates_the_thinking_slot_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            thinking_prompt = root / "thinking_prompt.txt"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            thinking_prompt.write_text("Plan a reply.", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 64,
                    }
                ),
                encoding="utf-8",
            )
            slot_inventory = SlotInventory(
                supported=True,
                slots=[SlotInfo(slot_id=0, in_use=False), SlotInfo(slot_id=1, in_use=False)],
            )

            with (
                patch(
                    "llm_chat.cli.discover_remote_default_model",
                    return_value="/workspace/models/only.gguf",
                ) as discover_model,
                patch(
                    "llm_chat.cli.discover_remote_context_size", return_value=8192
                ) as discover_context,
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    autospec=True,
                    return_value="reused",
                ) as ensure_server,
                patch("llm_chat.cli.discover_server_slots", return_value=slot_inventory),
                patch("llm_chat.cli.ChatSession", autospec=True) as chat_session_cls,
                patch("llm_chat.workflows.ThinkingPlanner", autospec=True) as planner_cls,
                patch("llm_chat.cli.time.sleep", return_value=None),
            ):
                chat_session_cls.return_value.run.return_value = None
                argv = [
                    "--host",
                    "https://example.com",
                    "--port",
                    "8000",
                    "--llama-cpp-path",
                    str(root / "missing-llama-cpp"),
                    "--system-prompt",
                    str(system_prompt),
                    "--character-profile",
                    str(profile),
                    "--generation-params",
                    str(generation),
                    "--thinking-prompt",
                    str(thinking_prompt),
                    "--chat-history-dir",
                    str(history_dir),
                    "--chat-id",
                    "new",
                ]
                with self.assertRaisesRegex(ChatCliError, "127.*too small"):
                    run(argv + ["--thinking-max-tokens", "127"])
                discover_model.assert_not_called()
                ensure_server.assert_not_called()
                discover_context.assert_not_called()
                planner_cls.assert_not_called()

                for override in (None, 128):
                    with self.subTest(override=override):
                        extra = [] if override is None else ["--thinking-max-tokens", str(override)]
                        self.assertEqual(run(argv + extra), 0)
                        self.assertEqual(planner_cls.call_args.kwargs["context_max_tokens"], 8192)
                        self.assertEqual(planner_cls.call_args.kwargs["max_tokens"], override)
                        self.assertEqual(planner_cls.call_args.kwargs["slot_id"], 1)
                        self.assertEqual(planner_cls.call_args.args[1].max_tokens, 64)
                self.assertEqual(discover_model.call_count, 2)
                self.assertEqual(ensure_server.call_count, 2)

                explicit_context = argv + ["--ctx-size", "16384", "--context-max-tokens", "7000"]
                self.assertEqual(run(explicit_context), 0)
                guard = ensure_server.call_args.args[0]
                self.assertEqual(guard._server_options.ctx_size, 16384)
                self.assertEqual(chat_session_cls.call_args.kwargs["context_max_tokens"], 7000)
                self.assertEqual(planner_cls.call_args.kwargs["context_max_tokens"], 8192)

                discover_context.side_effect = ChatCliError("Server did not report a context size")
                self.assertEqual(run(explicit_context), 0)
                self.assertEqual(planner_cls.call_args.kwargs["context_max_tokens"], 16384)

    def test_reused_server_props_timeout_keeps_explicit_thinking_context_size(self) -> None:  # pylint: disable=too-complex
        props_requested = Event()
        release_response = Event()
        model = "/workspace/models/test.gguf"

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802  # pylint: disable=invalid-name
                if self.path == "/health":
                    payload = {"status": "ok"}
                elif self.path == "/props":
                    # The first request validates the model on the reused server.
                    if props_requested.is_set():
                        release_response.wait(timeout=5)
                    props_requested.set()
                    payload = {"model_path": model, "n_ctx": 4096}
                elif self.path == "/slots":
                    payload = [{"id": 0, "is_processing": False}, {"id": 1, "is_processing": False}]
                else:
                    self.send_error(404)
                    return

                data = json.dumps(payload).encode()
                with suppress(BrokenPipeError, ConnectionResetError):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        ):
            root = Path(tmp_dir)
            profile = root / "character_profile.txt"
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            argv = [
                "llm-chat",
                "--host",
                f"http://127.0.0.1:{server.server_port}",
                "--model",
                model,
                "--ctx-size",
                "16384",
                "--request-timeout",
                "0.25",
                "--character-profile",
                str(profile),
                "--log-file",
                str(root / "llama-server.log"),
                "--chat-history-dir",
                str(root / "chats"),
                "--chat-id",
                "new",
            ]
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                errors = StringIO()
                with (
                    patch("sys.argv", argv),
                    patch("llm_chat.cli.ChatSession", autospec=True) as session,
                    patch("llm_chat.workflows.ThinkingPlanner", autospec=True) as planner,
                    redirect_stderr(errors),
                ):
                    self.assertEqual(entrypoint(), 0, errors.getvalue())
                session.return_value.run.assert_called_once()
                self.assertEqual(planner.call_args.kwargs["context_max_tokens"], 16384)
            finally:
                release_response.set()
                server.shutdown()
                thread.join()

    def test_remote_mode_skips_auto_discovery_when_model_and_ctx_are_overridden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch("llm_chat.cli.discover_remote_default_model") as model_discovery,
                patch("llm_chat.cli.discover_remote_context_size") as ctx_discovery,
                patch("llm_chat.cli.SharedLlamaServerGuard") as guard_cls,
                self.assertRaises(ChatCliError),
            ):
                guard_cls.return_value.ensure_server_running.side_effect = ChatCliError(
                    "startup failed for test"
                )
                run(
                    [
                        "--host",
                        "https://example.com",
                        "--port",
                        "8000",
                        "--model",
                        "/workspace/models/override.gguf",
                        "--ctx-size",
                        "16384",
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                        "--disable-thinking",
                    ]
                )

            model_discovery.assert_not_called()
            ctx_discovery.assert_not_called()
            server_options = guard_cls.call_args[0][0]
            self.assertEqual(server_options.model, "/workspace/models/override.gguf")
            self.assertEqual(server_options.ctx_size, 16384)

    def test_remote_mode_derives_context_budget_from_detected_ctx_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            unsupported_slots = SlotInventory(supported=False, slots=[], reason="disabled")

            with (
                patch(
                    "llm_chat.cli.discover_remote_default_model",
                    return_value="/workspace/models/only.gguf",
                ),
                patch("llm_chat.cli.discover_remote_context_size", return_value=8192),
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    return_value="reused",
                ),
                patch("llm_chat.cli.discover_server_slots", return_value=unsupported_slots),
                patch("llm_chat.cli.ChatSession", autospec=True) as chat_session_cls,
                patch("llm_chat.cli.time.sleep", return_value=None),
            ):
                chat_session_cls.return_value.run.return_value = None
                exit_code = run(
                    [
                        "--host",
                        "https://example.com",
                        "--port",
                        "8000",
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                        "--disable-thinking",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(chat_session_cls.call_args.kwargs["context_max_tokens"], 7000)

    def test_local_mode_uses_running_server_model_when_unspecified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch(
                    "llm_chat.cli.discover_loaded_model",
                    return_value="/workspace/models/running.gguf",
                ) as model_discovery,
                patch("llm_chat.cli.SharedLlamaServerGuard") as guard_cls,
                self.assertRaises(ChatCliError),
            ):
                guard_cls.return_value.ensure_server_running.side_effect = ChatCliError(
                    "startup failed for test"
                )
                run(
                    [
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8000",
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                    ]
                )

            model_discovery.assert_called_once()
            server_options = guard_cls.call_args[0][0]
            self.assertEqual(server_options.model, "/workspace/models/running.gguf")

    def test_local_mode_falls_back_to_default_model_when_no_running_server_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch("llm_chat.cli.discover_loaded_model", return_value=None) as model_discovery,
                patch("llm_chat.cli.SharedLlamaServerGuard") as guard_cls,
                self.assertRaises(ChatCliError),
            ):
                guard_cls.return_value.ensure_server_running.side_effect = ChatCliError(
                    "startup failed for test"
                )
                run(
                    [
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8000",
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                    ]
                )

            model_discovery.assert_called_once()
            server_options = guard_cls.call_args[0][0]
            self.assertEqual(server_options.model, DEFAULT_MODEL)

    def test_local_mode_auto_discovers_ctx_size_when_unspecified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            system_prompt = root / "system_prompt.txt"
            profile = root / "character_profile.txt"
            generation = root / "generation_params.json"
            history_dir = root / "chats"

            system_prompt.write_text("You are helpful", encoding="utf-8")
            profile.write_text("Name: Alice\nRole: Assistant", encoding="utf-8")
            generation.write_text(
                json.dumps(
                    {
                        "temperature": 0.8,
                        "top_p": 0.9,
                        "min_p": 0.05,
                        "repeat_penalty": 1.1,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "max_tokens": 128,
                    }
                ),
                encoding="utf-8",
            )

            unsupported_slots = SlotInventory(supported=False, slots=[], reason="disabled")

            with (
                patch("llm_chat.cli.discover_loaded_model", return_value=DEFAULT_MODEL),
                patch("llm_chat.cli.discover_remote_context_size", return_value=16384),
                patch(
                    "llm_chat.cli.SharedLlamaServerGuard.ensure_server_running",
                    return_value="reused",
                ),
                patch("llm_chat.cli.discover_server_slots", return_value=unsupported_slots),
                patch("llm_chat.cli.ChatSession", autospec=True) as chat_session_cls,
                patch("llm_chat.cli.time.sleep", return_value=None),
            ):
                chat_session_cls.return_value.run.return_value = None
                exit_code = run(
                    [
                        "--host",
                        "127.0.0.1",
                        "--port",
                        "8000",
                        "--llama-cpp-path",
                        str(root / "missing-llama-cpp"),
                        "--system-prompt",
                        str(system_prompt),
                        "--character-profile",
                        str(profile),
                        "--generation-params",
                        str(generation),
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
                        "--disable-thinking",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(chat_session_cls.call_args.kwargs["context_max_tokens"], 14000)


if __name__ == "__main__":
    unittest.main()
