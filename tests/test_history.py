"""Tests for chat history repository."""

# Transaction tests keep setup, operation, and filesystem assertions together; splitting
# them or their cohesive TestCase groups to satisfy metric counts would obscure scenarios.
# pylint: disable=too-many-locals,too-many-public-methods,too-many-try-statements
# pylint: disable=duplicate-code

from __future__ import annotations

import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository


def _try_acquire_lock(
    base_dir: str, character_name: str, chat_id: str, queue: multiprocessing.Queue
) -> None:
    repo = ChatHistoryRepository(Path(base_dir))
    try:
        lock = repo.acquire_chat_lock(character_name, chat_id)
        lock.release()
        queue.put("acquired")
    except ChatCliError as error:
        queue.put(error.message)


class ChatHistoryRepositoryTests(unittest.TestCase):
    """Validate chat history create/load/list flows."""

    def test_create_and_load_chat_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            chat_id = repo.create_chat("Alice")
            messages = [{"role": "user", "content": "Hello"}]
            summary = "# Conversation Summary\n- User greeted assistant"
            repo.save_chat("Alice", chat_id, messages, summary)

            loaded = repo.load_chat("Alice", chat_id)
            self.assertEqual(loaded, messages)
            loaded_state = repo.load_chat_state("Alice", chat_id)
            self.assertEqual(loaded_state.conversation_summary, summary)

    def test_load_chat_state_defaults_missing_summary_to_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_dir = Path(tmp_dir) / "chats"
            repo = ChatHistoryRepository(base_dir)
            character_dir = repo.resolve_character_dir("Alice")
            character_dir.mkdir(parents=True, exist_ok=True)
            chat_id = "1"
            path = character_dir / f"{chat_id}.json"
            path.write_text(
                json.dumps(
                    {
                        "chat_id": chat_id,
                        "character_name": "Alice",
                        "updated_at": "2026-01-01T00:00:00+00:00",
                        "messages": [{"role": "user", "content": "Hi"}],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            loaded_state = repo.load_chat_state("Alice", chat_id)

            self.assertEqual(loaded_state.messages, [{"role": "user", "content": "Hi"}])
            self.assertEqual(loaded_state.conversation_summary, "")

    def test_latest_chat_id_prefers_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            _first = repo.create_chat("Alice")
            second = repo.create_chat("Alice")

            latest = repo.latest_chat_id("Alice")
            self.assertEqual(latest, second)

    def test_create_chat_uses_short_numeric_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            first = repo.create_chat("Alice")
            second = repo.create_chat("Alice")

            self.assertEqual(first, "1")
            self.assertEqual(second, "2")

    def test_create_chat_ignores_legacy_non_numeric_ids_for_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            repo.save_chat("Alice", "20260616-233356-861557-fa8546cc", [])
            chat_id = repo.create_chat("Alice")

            self.assertEqual(chat_id, "1")

    def test_invalid_chat_id_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = ChatHistoryRepository(Path(tmp_dir) / "chats")
            with self.assertRaises(ChatCliError):
                repo.save_chat("Alice", "bad id with spaces", [])

    def test_parallel_process_cannot_lock_same_chat_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_dir = Path(tmp_dir) / "chats"
            repo = ChatHistoryRepository(base_dir)
            chat_id = repo.create_chat("Alice")
            parent_lock = repo.acquire_chat_lock("Alice", chat_id)

            ctx = multiprocessing.get_context("fork")
            queue: multiprocessing.Queue = ctx.Queue()
            process = ctx.Process(
                target=_try_acquire_lock,
                args=(str(base_dir), "Alice", chat_id, queue),
            )
            process.start()
            process.join(timeout=5)

            parent_lock.release()

            self.assertFalse(process.is_alive())
            child_result = queue.get(timeout=2)
            self.assertIn("already open", child_result)

    def test_parallel_process_can_lock_different_chat_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_dir = Path(tmp_dir) / "chats"
            repo = ChatHistoryRepository(base_dir)
            first = repo.create_chat("Alice")
            second = repo.create_chat("Alice")
            parent_lock = repo.acquire_chat_lock("Alice", first)

            ctx = multiprocessing.get_context("fork")
            queue: multiprocessing.Queue = ctx.Queue()
            process = ctx.Process(
                target=_try_acquire_lock,
                args=(str(base_dir), "Alice", second, queue),
            )
            process.start()
            process.join(timeout=5)

            parent_lock.release()

            self.assertFalse(process.is_alive())
            child_result = queue.get(timeout=2)
            self.assertEqual(child_result, "acquired")


class SavedTranscriptTests(unittest.TestCase):
    def test_legacy_summary_remains_of_unknown_origin_after_first_reduction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            file = repo.resolve_character_dir("Alice") / f"{chat_id}.json"
            message = {"role": "user", "content": "Only surviving message"}
            file.write_text(
                json.dumps({"messages": [message], "conversation_summary": "Older memory"}),
                encoding="utf-8",
            )
            state = repo.load_chat_state("Alice", chat_id)
            self.assertTrue(state.summary_has_unknown_sources)
            self.assertEqual(state.messages, [message])
            self.assertEqual(state.summary_source_end_id, 0)
            repo.save_chat(
                "Alice",
                chat_id,
                [],
                "Updated older memory",
                archived_messages=state.messages,
                summary_has_unknown_sources=True,
            )
            migrated = repo.load_chat_state("Alice", chat_id)
            self.assertTrue(migrated.summary_has_unknown_sources)
            self.assertEqual(migrated.summary_source_end_id, 1)
            self.assertEqual(repo.load_chat("Alice", chat_id), [message])

    def test_failed_replace_leaves_prior_save_and_removes_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = ChatHistoryRepository(Path(directory))
            chat_id = repo.create_chat("Alice")
            before = repo.load_chat_state("Alice", chat_id)
            with (
                patch.object(Path, "replace", side_effect=OSError("cannot replace")),
                self.assertRaisesRegex(ChatCliError, "Failed to save chat"),
            ):
                repo.save_chat("Alice", chat_id, [{"role": "user", "content": "New message"}])
            self.assertEqual(repo.load_chat_state("Alice", chat_id), before)
            self.assertEqual(list(repo.resolve_character_dir("Alice").glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
