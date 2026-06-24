"""Tests for CLI argument parsing."""

from __future__ import annotations

import json
import multiprocessing
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from llm_chat.cli import parse_args, run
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

    def test_parse_args_rejects_non_positive_port(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--port", "0"])

    def test_parse_args_accepts_context_reduction_threshold_ratio(self) -> None:
        args = parse_args(["--context-reduction-threshold-ratio", "0.75"])
        self.assertEqual(args.context_reduction_threshold_ratio, 0.75)

    def test_parse_args_rejects_context_reduction_threshold_ratio_above_one(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--context-reduction-threshold-ratio", "1.2"])

    def test_help_describes_context_budget_and_reduction_threshold_relationship(self) -> None:
        stream = StringIO()
        with self.assertRaises(SystemExit), redirect_stdout(stream):
            parse_args(["--help"])

        output = stream.getvalue()
        self.assertIn(
            "Hard token budget for prompt context (system/profile/summary/history)",
            output,
        )
        self.assertIn(
            "Fraction of --context-max-tokens that triggers proactive reduction",
            output,
        )

    def test_run_does_not_load_memories_when_feature_is_disabled(self) -> None:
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

    def test_run_loads_memories_when_feature_is_enabled(self) -> None:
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
                        "--chat-history-dir",
                        str(history_dir),
                        "--chat-id",
                        "new",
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


if __name__ == "__main__":
    unittest.main()
