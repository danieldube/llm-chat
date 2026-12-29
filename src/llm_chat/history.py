"""Chat history persistence and listing."""

# Repository methods intentionally own complete lock/file transactions. Splitting them
# around metric limits would make atomicity and cleanup substantially harder to audit.
# pylint: disable=too-complex,too-many-locals,too-many-public-methods,too-many-statements
# pylint: disable=too-many-try-statements,duplicate-code

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from llm_chat.errors import ChatCliError
from llm_chat.recall import RecallState


@dataclass(frozen=True)
class ChatSummary:
    """Minimal metadata for chat selection UI."""

    chat_id: str
    message_count: int
    updated_at: str


@dataclass(frozen=True)
class ChatState:  # pylint: disable=too-many-instance-attributes
    """Saved conversation state needed to reopen a chat."""

    messages: list[dict[str, str]]
    conversation_summary: str
    strategy_ledger: list[str] = field(default_factory=list)
    strategy_summary: str = ""
    archived_messages: list[dict[str, str]] = field(default_factory=list)
    summary_has_unknown_sources: bool = False
    summary_source_end_id: int = 0
    recall: RecallState | None = None


@dataclass
class ChatLockHandle:
    """Represents an active process lock for one chat ID."""

    chat_id: str
    lock_path: Path
    _file_handle: IO[str]
    _released: bool = False

    def release(self) -> None:
        """Release lock and close file descriptor."""
        if self._released:
            return
        try:
            fcntl.flock(self._file_handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            # Best-effort unlock: descriptor may already be closed on abnormal paths.
            pass
        finally:
            try:
                self._file_handle.close()
            finally:
                self._released = True


class ChatHistoryRepository:
    """File-backed repository for saved chats scoped by character name."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir

    def resolve_character_dir(self, character_name: str) -> Path:
        """Resolve persistent storage path for one character."""
        slug = _slugify(character_name)
        return self._base_dir / slug

    def recall_path(self, character_name: str, chat_id: str) -> Path:
        return self.resolve_character_dir(character_name) / ".recall" / chat_id

    def create_chat(self, character_name: str) -> str:
        """Create a new empty chat and return a short numeric chat ID."""
        with self._acquire_chat_id_lock(character_name):
            next_id = self._next_numeric_chat_id(character_name)
            while self._chat_path(character_name, str(next_id)).exists():
                next_id += 1
            chat_id = str(next_id)
            self.save_chat(character_name, chat_id, [])
            return chat_id

    def acquire_chat_lock(self, character_name: str, chat_id: str) -> ChatLockHandle:
        """Acquire an exclusive non-blocking lock for one chat ID."""
        if not _is_valid_chat_id(chat_id):
            raise ChatCliError(
                f"Invalid chat id: {chat_id}",
                hints=[
                    "Use only letters, digits, underscore, or hyphen",
                    "Select an ID from /chats or --list-chats output",
                ],
            )

        try:
            lock_dir = self.resolve_character_dir(character_name) / ".locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock_path = lock_dir / f"{chat_id}.lock"
            file_handle = lock_path.open("a+", encoding="utf-8")
            try:
                fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                file_handle.close()
                raise ChatCliError(
                    f"Chat '{chat_id}' is already open in another llm-chat process",
                    hints=[
                        "Pick another chat with /switch <chat-id>",
                        "Create a fresh chat with /newchat or --chat-id new",
                        "Close the other process if you want to reuse this chat id",
                    ],
                ) from error

            # Keep operator-visible metadata in the lock file for debugging.
            try:
                file_handle.seek(0)
                file_handle.truncate(0)
                file_handle.write(f"pid={os.getpid()}\nacquired_at={_utc_now_iso()}\n")
                file_handle.flush()
            except OSError:
                fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)
                file_handle.close()
                raise
            return ChatLockHandle(chat_id=chat_id, lock_path=lock_path, _file_handle=file_handle)
        except OSError as error:
            raise ChatCliError(
                f"Failed to acquire chat lock for '{chat_id}': {error}",
                hints=[
                    f"Check write permissions for {self._base_dir}",
                    "Ensure no file system issues under generated/chats",
                    "Try a different --chat-history-dir path",
                ],
            ) from error

    def save_chat(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        character_name: str,
        chat_id: str,
        messages: list[dict[str, str]],
        conversation_summary: str = "",
        strategy_ledger: list[str] | None = None,
        strategy_summary: str = "",
        *,
        archived_messages: list[dict[str, str]] | None = None,
        summary_has_unknown_sources: bool | None = None,
        summary_source_end_id: int | None = None,
        recall: RecallState | None = None,
    ) -> None:
        """Persist chat transcript and rolling summary to disk."""
        if not _is_valid_chat_id(chat_id):
            raise ChatCliError(
                f"Invalid chat id: {chat_id}",
                hints=[
                    "Use only letters, digits, underscore, or hyphen",
                    "Select an ID from /chats or --list-chats output",
                ],
            )

        archived = archived_messages or []
        payload: dict[str, Any] = {
            "schema_version": 1,
            "chat_id": chat_id,
            "character_name": character_name,
            "updated_at": _utc_now_iso(),
            "messages": [*archived, *messages],
            "retained_from_message_id": len(archived) + 1,
            "summary_through_message_id": (
                len(archived) if summary_source_end_id is None else summary_source_end_id
            ),
            "summary_has_unknown_sources": (
                bool(conversation_summary) and not archived
                if summary_has_unknown_sources is None
                else summary_has_unknown_sources
            ),
            "conversation_summary": conversation_summary,
            "strategy_ledger": strategy_ledger or [],
            "strategy_summary": strategy_summary,
        }

        if recall is not None:
            payload["recall"] = asdict(recall)

        tmp_path: Path | None = None
        try:
            character_dir = self.resolve_character_dir(character_name)
            character_dir.mkdir(parents=True, exist_ok=True)
            path = self._chat_path(character_name, chat_id)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(character_dir),
                prefix=f".{chat_id}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(payload, tmp_file, indent=2)
            tmp_path.replace(path)
        except OSError as error:
            raise ChatCliError(
                f"Failed to save chat: {error}",
                hints=[
                    f"Check write permissions for {self._base_dir}",
                    "Ensure disk has free space",
                    "Try using a different generated directory",
                ],
            ) from error
        finally:
            if tmp_path is not None:
                with suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

    def load_chat(self, character_name: str, chat_id: str) -> list[dict[str, str]]:
        """Load one chat transcript by ID."""
        state = self.load_chat_state(character_name, chat_id)
        return [*state.archived_messages, *state.messages]

    def load_chat_state(  # pylint: disable=too-many-branches
        self, character_name: str, chat_id: str
    ) -> ChatState:
        """Load one chat transcript and persisted summary by ID."""
        path = self._chat_path(character_name, chat_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ChatCliError(
                f"Chat not found: {chat_id}",
                hints=[
                    "Use /chats or --list-chats to view available chats",
                    "Start a new chat with /newchat",
                ],
            ) from error
        except json.JSONDecodeError as error:
            raise ChatCliError(
                f"Saved chat file is corrupted: {path}",
                hints=[
                    "Fix or remove the corrupted JSON file",
                    "Use /newchat to start a fresh chat",
                ],
            ) from error

        messages = payload.get("messages") if isinstance(payload, dict) else None
        if not isinstance(messages, list):
            raise ChatCliError(
                f"Invalid saved chat format in {path}",
                hints=[
                    "Expected JSON with a messages list",
                    "Remove the file to recreate it automatically",
                ],
            )

        conversation_summary = payload.get("conversation_summary", "")
        if not isinstance(conversation_summary, str):
            raise ChatCliError(
                f"Invalid saved chat format in {path}",
                hints=[
                    "Expected conversation_summary to be a string",
                    "Fix the file or remove it to recreate chat state automatically",
                ],
            )

        strategy_ledger = payload.get("strategy_ledger", [])
        if not isinstance(strategy_ledger, list) or not all(
            isinstance(item, str) for item in strategy_ledger
        ):
            raise ChatCliError(
                f"Invalid strategy_ledger in {path}",
                hints=[
                    "Expected strategy_ledger to be a list of strings",
                    "Fix the file or remove it to recreate chat state automatically",
                ],
            )
        strategy_summary = payload.get("strategy_summary", "")
        if not isinstance(strategy_summary, str):
            raise ChatCliError(
                f"Invalid strategy_summary in {path}",
                hints=[
                    "Expected strategy_summary to be a string",
                    "Fix the file or remove it to recreate chat state automatically",
                ],
            )

        version = payload.get("schema_version", 0)
        if not isinstance(version, int) or isinstance(version, bool) or version not in {0, 1}:
            raise ChatCliError(
                f"Unsupported saved chat format in {path}",
                hints=["Open this chat with a compatible llm-chat version", "Use /newchat"],
            )
        if not version:
            messages = [message for message in messages if isinstance(message, dict)]
        elif not all(
            isinstance(message, dict)
            and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str)
            for message in messages
        ):
            raise ChatCliError(
                f"Invalid saved chat messages in {path}",
                hints=["Check that every message has a role and content", "Use /newchat"],
            )
        through_id = payload.get("summary_through_message_id", 0) if version else 0
        retained_from_id = payload.get("retained_from_message_id") if version else 1
        unknown_sources = (
            payload.get("summary_has_unknown_sources") if version else bool(conversation_summary)
        )
        valid_ids = (
            isinstance(through_id, int)
            and not isinstance(through_id, bool)
            and isinstance(retained_from_id, int)
            and not isinstance(retained_from_id, bool)
        )
        if (  # pylint: disable=too-many-boolean-expressions
            not valid_ids
            or not 1 <= retained_from_id <= through_id + 1 <= len(messages) + 1
            or (through_id and not conversation_summary.strip())
            or not isinstance(unknown_sources, bool)
        ):
            raise ChatCliError(
                f"Invalid saved chat summary source references in {path}",
                hints=["Restore a known good copy of the saved chat", "Use /newchat"],
            )

        return ChatState(
            messages=messages[retained_from_id - 1 :],
            archived_messages=messages[: retained_from_id - 1],
            summary_source_end_id=through_id,
            summary_has_unknown_sources=unknown_sources,
            conversation_summary=conversation_summary,
            strategy_ledger=strategy_ledger,
            strategy_summary=strategy_summary,
            recall=self._load_recall_state(payload, path),
        )

    @staticmethod
    def _load_recall_state(payload: dict[str, Any], path: Path) -> RecallState | None:
        if "recall" not in payload:
            return None
        try:
            return RecallState.from_json(payload["recall"])
        except (KeyError, ValueError) as error:
            raise ChatCliError(
                f"Invalid recall state in {path}",
                hints=["Restore the saved chat from a backup or use /newchat"],
            ) from error

    def list_chats(self, character_name: str) -> list[ChatSummary]:
        """List saved chats for a character, newest first."""
        character_dir = self.resolve_character_dir(character_name)
        if not character_dir.exists():
            return []

        summaries: list[ChatSummary] = []
        for path in character_dir.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            messages = payload.get("messages")
            updated_at = str(payload.get("updated_at", ""))
            if not isinstance(messages, list):
                continue
            summaries.append(
                ChatSummary(
                    chat_id=path.stem,
                    message_count=len(messages),
                    updated_at=updated_at,
                )
            )
        return sorted(summaries, key=lambda item: item.updated_at, reverse=True)

    def latest_chat_id(self, character_name: str) -> str | None:
        """Return latest chat ID for a character, if any."""
        summaries = self.list_chats(character_name)
        if not summaries:
            return None
        return summaries[0].chat_id

    def _chat_path(self, character_name: str, chat_id: str) -> Path:
        return self.resolve_character_dir(character_name) / f"{chat_id}.json"

    def _next_numeric_chat_id(self, character_name: str) -> int:
        character_dir = self.resolve_character_dir(character_name)
        if not character_dir.exists():
            return 1
        highest = 0
        for path in character_dir.glob("*.json"):
            stem = path.stem
            if stem.isdigit():
                highest = max(highest, int(stem))
        return highest + 1

    def _acquire_chat_id_lock(self, character_name: str) -> Any:
        lock_dir = self.resolve_character_dir(character_name) / ".locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / "chat-id-sequence.lock"
        lock_handle = lock_path.open("a+", encoding="utf-8")
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        return _ChatIdAllocationLock(lock_handle)


class _ChatIdAllocationLock:
    """Context manager for serialized per-character chat ID allocation."""

    def __init__(self, file_handle: Any) -> None:
        self._file_handle = file_handle

    def __enter__(self) -> _ChatIdAllocationLock:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            fcntl.flock(self._file_handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._file_handle.close()


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip().lower())
    return cleaned.strip("-") or "character"


def _is_valid_chat_id(chat_id: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+", chat_id))


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")
