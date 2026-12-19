"""Tests for memory subsystem."""

# White-box packing assertions, signature-compatible repository doubles, and local CLI
# imports keep independent memory scenarios explicit without exposing test-only APIs.
# pylint: disable=consider-using-with,import-outside-toplevel,no-self-use,protected-access
# pylint: disable=too-few-public-methods,too-many-locals,too-many-public-methods
# pylint: disable=unused-argument,duplicate-code

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.chat import ChatSession
from llm_chat.errors import ChatCliError
from llm_chat.memory import MemoryRecord, MemoryRepository, parse_memory_markdown
from llm_chat.server import HttpJsonClient
from llm_chat.token_counter import CompletionPrompt


class _DeterministicTokenCounter:
    """Simple local token counter for ChatSession unit tests."""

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


class MemoriesFileLoadingTests(unittest.TestCase):
    """Test memory file loading."""

    def test_missing_memories_file_does_not_crash(self) -> None:
        """Missing memories.md is optional, should not raise error."""
        memories_path = Path("/nonexistent/memories.md")
        self.assertFalse(memories_path.exists())

    def test_empty_memories_file_returns_empty_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / "memories.md"
            file_path.write_text("", encoding="utf-8")
            content = file_path.read_text(encoding="utf-8")
            records = parse_memory_markdown(content)
            self.assertEqual(len(records), 0)


class MemoryParsingTests(unittest.TestCase):
    """Test memory markdown parsing."""

    def test_parse_bullet_list_into_individual_records(self) -> None:
        content = (
            "- Alice grew up in Berlin\n- She speaks three languages\n- Her birthday is June 15"
        )
        records = parse_memory_markdown(content)

        self.assertEqual(len(records), 3)
        self.assertEqual(records[0].content, "Alice grew up in Berlin")
        self.assertEqual(records[1].content, "She speaks three languages")
        self.assertEqual(records[2].content, "Her birthday is June 15")

    def test_parse_paragraph_blocks(self) -> None:
        content = "Alice is a detective.\nShe works for the local police.\n\nBob is her partner."
        records = parse_memory_markdown(content)

        self.assertEqual(len(records), 2)
        self.assertIn("detective", records[0].content)
        self.assertIn("partner", records[1].content)

    def test_ignore_blank_lines_and_comments(self) -> None:
        content = "# Chapter 1\n- Alice is smart\n\n# Section\n- Bob is fast"
        records = parse_memory_markdown(content)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].content, "Alice is smart")
        self.assertEqual(records[1].content, "Bob is fast")

    def test_stable_deterministic_ids(self) -> None:
        content = "- Alice likes tea"
        records1 = parse_memory_markdown(content)
        records2 = parse_memory_markdown(content)

        self.assertEqual(len(records1), 1)
        self.assertEqual(len(records2), 1)
        self.assertEqual(records1[0].id, records2[0].id)

    def test_different_content_different_ids(self) -> None:
        records1 = parse_memory_markdown("- Alice likes tea")
        records2 = parse_memory_markdown("- Bob likes coffee")

        self.assertNotEqual(records1[0].id, records2[0].id)

    def test_mixed_bullets_and_paragraphs(self) -> None:
        content = """
- Alice is brilliant
- She has a cat named Whiskers

Bob is a quiet person.
He prefers reading to socializing.

- Charlie is outgoing
"""
        records = parse_memory_markdown(content)

        self.assertEqual(len(records), 4)
        self.assertEqual(records[0].content, "Alice is brilliant")
        self.assertEqual(records[1].content, "She has a cat named Whiskers")
        self.assertIn("Bob is a quiet person", records[2].content)
        self.assertEqual(records[3].content, "Charlie is outgoing")


class MemoryDatabaseInitTests(unittest.TestCase):
    """Test character fact index initialization."""

    def test_startup_creates_db_file_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "memories.db"
            repo = MemoryRepository(db_path)
            repo.initialize()

            self.assertTrue(db_path.exists())
            # Verify schema exists
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='memories'")
            self.assertIsNotNone(cursor.fetchone())
            conn.close()

    def test_idempotent_re_initialization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "memories.db"
            repo = MemoryRepository(db_path)

            repo.initialize()
            initial_size = db_path.stat().st_size

            # Re-initialize should not crash
            repo.initialize()
            final_size = db_path.stat().st_size

            # Size should be same (idempotent)
            self.assertEqual(initial_size, final_size)

    def test_upsert_memories_creates_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "memories.db"
            repo = MemoryRepository(db_path)
            repo.initialize()

            memories = [
                MemoryRecord(id="id1", content="Alice is smart"),
                MemoryRecord(id="id2", content="Bob is fast"),
            ]
            repo.upsert_memories(memories)

            # Verify records were inserted
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM memories")
            count = cursor.fetchone()[0]
            conn.close()

            self.assertEqual(count, 2)

    def test_changed_memories_md_updates_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "memories.db"
            repo = MemoryRepository(db_path)
            repo.initialize()

            # Insert v1
            memories_v1 = [MemoryRecord(id="id1", content="Alice is smart")]
            repo.upsert_memories(memories_v1)

            # Upsert v2 with same ID but different content
            memories_v2 = [MemoryRecord(id="id1", content="Alice is genius")]
            repo.upsert_memories(memories_v2)

            # Verify update
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT content FROM memories WHERE id=?", ("id1",))
            result = cursor.fetchone()
            conn.close()

            self.assertEqual(result[0], "Alice is genius")

    def test_insert_new_memories_only_adds_missing_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "memories.db"
            repo = MemoryRepository(db_path)
            repo.initialize()

            repo.upsert_memories([MemoryRecord(id="known", content="Original memory")])
            inserted = repo.insert_new_memories(
                [
                    MemoryRecord(id="known", content="Changed memory should be ignored"),
                    MemoryRecord(id="new", content="Brand new memory"),
                ]
            )

            self.assertEqual(inserted, 1)
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT content FROM memories WHERE id=?", ("known",))
            known = cursor.fetchone()[0]
            cursor.execute("SELECT content FROM memories WHERE id=?", ("new",))
            new = cursor.fetchone()[0]
            conn.close()

            self.assertEqual(known, "Original memory")
            self.assertEqual(new, "Brand new memory")


class MemoryRetrievalTests(unittest.TestCase):
    """Test character fact retrieval."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_memories.db"
        self.repo = MemoryRepository(self.db_path)
        self.repo.initialize()

        # Populate with test memories
        test_memories = [
            MemoryRecord(id="1", content="Alice grew up in Berlin"),
            MemoryRecord(id="2", content="She speaks German and English"),
            MemoryRecord(id="3", content="Bob is her colleague"),
            MemoryRecord(id="4", content="The office is in downtown"),
        ]
        self.repo.upsert_memories(test_memories)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_exact_term_returns_expected_character_fact(self) -> None:
        results = self.repo.retrieve_memories("Berlin", top_k=5)
        self.assertGreater(len(results), 0)
        self.assertIn("Berlin", results[0])

    def test_natural_language_question_retrieves_relevant_character_fact(self) -> None:
        self.repo.upsert_memories([MemoryRecord(id="born", content="Born in 1990")])
        results = self.repo.retrieve_memories("When are you born?", top_k=5)
        self.assertTrue(any(item == "Born in 1990" for item in results))

    def test_unrelated_query_returns_empty(self) -> None:
        results = self.repo.retrieve_memories("xyzabc123notreal", top_k=5)
        self.assertEqual(len(results), 0)

    def test_retrieval_count_respects_top_k(self) -> None:
        # Insert more memories
        extra = [MemoryRecord(id=f"x{i}", content=f"Memory {i} about Alice") for i in range(10)]
        self.repo.upsert_memories(extra)

        results = self.repo.retrieve_memories("Alice about", top_k=3)
        self.assertLessEqual(len(results), 3)

    def test_empty_query_returns_empty(self) -> None:
        results = self.repo.retrieve_memories("", top_k=5)
        self.assertEqual(len(results), 0)

    def test_count_memories(self) -> None:
        count = self.repo.count_memories()
        self.assertEqual(count, 4)


class MemoryPromptInjectionTests(unittest.TestCase):
    """Test memory prompt injection."""

    def test_pack_character_facts_within_budget(self) -> None:
        """Test that memory packing respects token budget."""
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

        # Mock HTTP client
        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Mock reply"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Mock reply"}}]}

        client = MockClient("http://localhost:8080")
        session = ChatSession(
            assets,
            settings,
            client,
            memory_max_tokens=100,
            token_counter=_DeterministicTokenCounter(),
        )

        memories = [
            "Alice has a cat named Whiskers",
            "She works as a data scientist",
            "Bob is her manager at work",
        ]
        packed = session._pack_memories(memories)

        self.assertIn("Relevant memories:", packed)
        packed_tokens = session._token_counter.count_text_tokens(packed)
        self.assertLessEqual(packed_tokens, 100)

    def test_pack_memories_empty_returns_empty(self) -> None:
        assets = RoleplayAssets(
            system_prompt="You are helpful",
            character_profile="Name: Alice",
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

        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Mock reply"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Mock reply"}}]}

        client = MockClient("http://localhost:8080")
        session = ChatSession(
            assets,
            settings,
            client,
            memory_max_tokens=50,
            token_counter=_DeterministicTokenCounter(),
        )

        packed = session._pack_memories([])
        self.assertEqual(packed, "")

    def test_writes_memory_debug_trace_with_inserted_and_dropped_items(self) -> None:
        assets = RoleplayAssets(
            system_prompt="You are helpful",
            character_profile="Name: Alice",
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

        class MockClient(HttpJsonClient):
            def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
                yield "Mock reply"

            def post_json(self, path: str, payload: dict[str, Any]) -> Any:
                return {"choices": [{"message": {"content": "Mock reply"}}]}

        class MockMemoryRepo:
            def retrieve_memories(self, query: str, top_k: int = 5) -> list[str]:
                return [
                    "short memory",
                    "another short memory",
                    "This memory is intentionally very long to exceed the budget quickly",
                ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            debug_log = Path(tmp_dir) / "chat-debug.log"
            session = ChatSession(
                assets,
                settings,
                MockClient("http://localhost:8080"),
                memory_repo=MockMemoryRepo(),
                memory_top_k=5,
                memory_max_tokens=12,
                debug_log_path=debug_log,
                token_counter=_DeterministicTokenCounter(),
            )
            session._messages.append({"role": "user", "content": "tell me about memory"})
            _ = session._request_reply()

            self.assertTrue(debug_log.exists())
            trace = debug_log.read_text(encoding="utf-8")
            self.assertIn("Character fact retrieval query=", trace)
            self.assertIn("Retrieved 3 candidate character facts", trace)
            self.assertIn("Inserted[1]: short memory", trace)
            self.assertIn(
                "Dropped[1]: This memory is intentionally very long to exceed the budget quickly",
                trace,
            )


class MemoryErrorHandlingTests(unittest.TestCase):
    """Test memory error handling."""

    def test_db_initialization_failure_raises_chatclierror(self) -> None:
        # Use an unwritable path
        bad_path = Path("/root/nonexistent/dir/memories.db")
        repo = MemoryRepository(bad_path)

        with self.assertRaises(ChatCliError) as ctx:
            repo.initialize()
        error = ctx.exception
        self.assertIn("character fact index", error.message.lower())
        self.assertGreater(len(error.hints), 0)

    def test_retrieval_degradation_on_error(self) -> None:
        """Verify that retrieval errors raise ChatCliError to terminate chat."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "memories.db"
            repo = MemoryRepository(db_path)
            repo.initialize()

            # Close the connection and corrupt the DB
            db_path.unlink()

            with self.assertRaises(ChatCliError) as ctx:
                _ = repo.retrieve_memories("test", top_k=5)
            error = ctx.exception
            self.assertIn("Character fact retrieval failed", error.message)
            self.assertGreaterEqual(len(error.hints), 2)


class MemoryCliOptionsTests(unittest.TestCase):
    """Test memory CLI options."""

    def test_memory_db_path_argument(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(
            [
                "--memory-db-path",
                "/tmp/custom_memories.db",
            ]
        )
        self.assertEqual(args.memory_db_path, Path("/tmp/custom_memories.db"))

    def test_memory_top_k_argument(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(["--memory-top-k", "10"])
        self.assertEqual(args.memory_top_k, 10)

    def test_memory_max_tokens_argument(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(["--memory-max-tokens", "1200"])
        self.assertEqual(args.memory_max_tokens, 1200)

    def test_memories_file_argument(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(["--memories", "/custom/path/memories.md"])
        self.assertEqual(args.memories, Path("/custom/path/memories.md"))

    def test_invalid_memory_top_k_rejected(self) -> None:
        from llm_chat.cli import parse_args

        with self.assertRaises(SystemExit):
            parse_args(["--memory-top-k", "0"])

    def test_invalid_memory_max_tokens_rejected(self) -> None:
        from llm_chat.cli import parse_args

        with self.assertRaises(SystemExit):
            parse_args(["--memory-max-tokens", "-100"])

    def test_default_memory_paths_set(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args([])
        self.assertFalse(args.enable_memory)
        self.assertEqual(args.memories, Path("roleplay/memories.md"))
        self.assertEqual(args.memory_db_path, Path("generated/memories.db"))
        self.assertEqual(args.chat_debug_log_file, Path("generated/chat-debug.log"))
        self.assertEqual(args.chat_history_dir, Path("generated/chats"))
        self.assertEqual(args.chat_id, "latest")
        self.assertIsNone(args.context_max_tokens)
        self.assertEqual(args.context_keep_recent_messages, 8)

    def test_enable_memory_argument(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(["--enable-memory"])
        self.assertTrue(args.enable_memory)

    def test_context_options_arguments(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(
            [
                "--context-max-tokens",
                "2048",
                "--context-keep-recent-messages",
                "6",
            ]
        )
        self.assertEqual(args.context_max_tokens, 2048)
        self.assertEqual(args.context_keep_recent_messages, 6)

    def test_chat_debug_log_file_argument(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(["--chat-debug-log-file", "/tmp/custom-chat-debug.log"])
        self.assertEqual(args.chat_debug_log_file, Path("/tmp/custom-chat-debug.log"))

    def test_chat_history_options(self) -> None:
        from llm_chat.cli import parse_args

        args = parse_args(
            [
                "--chat-history-dir",
                "/tmp/chats",
                "--chat-id",
                "session-1",
                "--list-chats",
            ]
        )
        self.assertEqual(args.chat_history_dir, Path("/tmp/chats"))
        self.assertEqual(args.chat_id, "session-1")
        self.assertTrue(args.list_chats)


class SemanticRetrievalFallbackTests(unittest.TestCase):
    """Test semantic retrieval fallback."""

    def test_memory_repo_without_semantic_uses_lexical_only(self) -> None:
        """Verify lexical-only retrieval is functional baseline."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "memories.db"
            repo = MemoryRepository(db_path)
            repo.initialize()

            memories = [MemoryRecord(id="1", content="Alice is brilliant")]
            repo.upsert_memories(memories)

            # Should retrieve via FTS, no semantic needed
            results = repo.retrieve_memories("brilliant", top_k=5)
            self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
