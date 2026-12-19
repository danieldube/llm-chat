"""Character memory subsystem: storage, retrieval, and indexing."""

# Parsing markdown and committing SQLite transactions are linear workflows. Extracting
# counter-sized fragments would separate state transitions from their error boundaries.
# pylint: disable=too-complex,too-many-branches,too-many-locals,too-many-nested-blocks
# pylint: disable=too-many-statements,too-many-try-statements

from __future__ import annotations

import hashlib
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from llm_chat.errors import ChatCliError

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
    "you",
    "your",
}


@dataclass(frozen=True)
class MemoryRecord:
    """A single memory entry with stable ID for upsert operations."""

    id: str
    content: str
    source_line: int | None = None


def parse_memory_markdown(content: str) -> list[MemoryRecord]:
    """Parse roleplay/memories.md into individual character fact records.

    Supports bullet points and paragraph blocks.
    Each character fact gets a deterministic ID based on content hash.
    """
    memories: list[MemoryRecord] = []
    lines = content.split("\n")
    current_block: list[str] = []
    line_num = 1

    for line in lines:
        stripped = line.strip()

        # Skip empty lines and comments
        if not stripped or stripped.startswith("#"):
            if current_block:
                # Flush pending block
                memory_text = " ".join(current_block).strip()
                if memory_text:
                    memory_id = hashlib.sha256(memory_text.encode()).hexdigest()[:16]
                    memories.append(
                        MemoryRecord(id=memory_id, content=memory_text, source_line=line_num)
                    )
                current_block = []
            line_num += 1
            continue

        # Bullet point: flush previous block and start new memory
        if stripped.startswith(("-", "*", "•")):
            if current_block:
                memory_text = " ".join(current_block).strip()
                if memory_text:
                    memory_id = hashlib.sha256(memory_text.encode()).hexdigest()[:16]
                    memories.append(
                        MemoryRecord(id=memory_id, content=memory_text, source_line=line_num)
                    )
            # Extract bullet content (remove marker)
            bullet_content = re.sub(r"^[-*•]\s+", "", stripped)
            current_block = [bullet_content]
        else:
            # Continuation of paragraph
            current_block.append(stripped)

        line_num += 1

    # Flush final block
    if current_block:
        memory_text = " ".join(current_block).strip()
        if memory_text:
            memory_id = hashlib.sha256(memory_text.encode()).hexdigest()[:16]
            memories.append(MemoryRecord(id=memory_id, content=memory_text, source_line=line_num))

    return memories


class MemoryRepository:
    """SQLite-backed memory store with FTS5 indexing."""

    def __init__(self, db_path: Path, verbose: bool = False) -> None:
        self._db_path = db_path
        self._verbose = verbose
        self._connection: sqlite3.Connection | None = None

    def initialize(self) -> None:
        """Create DB schema if not exists. Idempotent."""
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._db_path))
            cursor = conn.cursor()

            # Create main memory table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    source_line INTEGER,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

            # Create FTS5 virtual table for full-text search
            cursor.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    id UNINDEXED,
                    content
                )
                """
            )

            conn.commit()
            conn.close()
            if self._verbose:
                print(f"[*] Character fact index initialized: {self._db_path}", file=sys.stderr)
        except Exception as error:
            raise ChatCliError(
                f"Failed to initialize character fact index: {error}",
                hints=[
                    f"Check that the directory {self._db_path.parent} is writable",
                    "Try deleting the corrupted database and restarting",
                    f"Database path: {self._db_path}",
                ],
            ) from error

    def upsert_memories(self, memories: list[MemoryRecord]) -> None:
        """Insert or update memories, deduplicating by ID."""
        if not memories:
            return
        try:
            conn = sqlite3.connect(str(self._db_path))
            cursor = conn.cursor()

            for memory in memories:
                # Upsert into main table
                cursor.execute(
                    """
                    INSERT INTO memories (id, content, source_line, updated_at)
                    VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(id) DO UPDATE SET content=excluded.content,
                    source_line=excluded.source_line, updated_at=CURRENT_TIMESTAMP
                    """,
                    (memory.id, memory.content, memory.source_line),
                )

                # Upsert into FTS table (delete + re-insert for simplicity)
                cursor.execute("DELETE FROM memories_fts WHERE id = ?", (memory.id,))
                cursor.execute(
                    "INSERT INTO memories_fts (id, content) VALUES (?, ?)",
                    (memory.id, memory.content),
                )

            conn.commit()
            conn.close()
            if self._verbose:
                print(f"[*] Saved {len(memories)} character facts", file=sys.stderr)
        except Exception as error:
            raise ChatCliError(
                f"Failed to save character facts to the index: {error}",
                hints=[
                    "Check database file permissions",
                    "Ensure the database is not locked by another process",
                    f"Database path: {self._db_path}",
                ],
            ) from error

    def insert_new_memories(self, memories: list[MemoryRecord]) -> int:
        """Insert only unknown memories, preserving existing rows as-is."""
        if not memories:
            return 0
        inserted = 0
        try:
            conn = sqlite3.connect(str(self._db_path))
            cursor = conn.cursor()

            for memory in memories:
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO memories (id, content, source_line, updated_at)
                    VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    (memory.id, memory.content, memory.source_line),
                )
                if cursor.rowcount > 0:
                    inserted += 1
                    cursor.execute(
                        "INSERT INTO memories_fts (id, content) VALUES (?, ?)",
                        (memory.id, memory.content),
                    )

            conn.commit()
            conn.close()
            if self._verbose:
                print(
                    f"[*] Added {inserted} new character facts "
                    f"({len(memories) - inserted} already known)",
                    file=sys.stderr,
                )
            return inserted
        except Exception as error:
            raise ChatCliError(
                f"Failed to add new character facts to the index: {error}",
                hints=[
                    "Check database file permissions",
                    "Ensure the database is not locked by another process",
                    f"Database path: {self._db_path}",
                ],
            ) from error

    def retrieve_memories(self, query: str, top_k: int = 5) -> list[str]:
        """Retrieve the top character facts by FTS5 rank."""
        fts_query = self._to_fts_query(query)
        if not fts_query:
            return []
        try:
            conn = sqlite3.connect(str(self._db_path))
            cursor = conn.cursor()

            # FTS5 search with ranking by relevance
            cursor.execute(
                """
                SELECT content FROM memories_fts
                WHERE content MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, top_k),
            )

            results = [row[0] for row in cursor.fetchall()]
            conn.close()
            return results
        except sqlite3.Error as error:
            raise ChatCliError(
                f"Character fact retrieval failed: {error}",
                hints=[
                    f"Check that the character fact index at {self._db_path} is readable",
                    "If the index is corrupted, rebuild it from the character facts file",
                    "Simplify special characters in queries if this persists",
                ],
            ) from error

    @staticmethod
    def _to_fts_query(query: str) -> str:
        """Convert free-form user text into a safe FTS5 AND query.

        Example: "When are you born?" -> '"when" AND "are" AND "you" AND "born"'
        """
        tokens = re.findall(r"[A-Za-z0-9_]+", query.lower())
        if not tokens:
            return ""
        keywords = [token for token in tokens if token not in STOPWORDS]
        selected = keywords or tokens
        # OR matching avoids over-constraining natural-language questions.
        return " OR ".join(f'"{token}"' for token in selected)

    def count_memories(self) -> int:
        """Return total count of memories."""
        try:
            conn = sqlite3.connect(str(self._db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM memories")
            result = cursor.fetchone()
            conn.close()
            return int(result[0]) if result else 0
        # Counting is optional status output and must degrade to zero even when a driver
        # or filesystem implementation raises outside sqlite3's exception hierarchy.
        except Exception:  # pylint: disable=broad-exception-caught
            return 0
