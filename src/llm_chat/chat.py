"""Chat session management."""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository, ChatLockHandle
from llm_chat.memory import MemoryRepository, estimate_tokens
from llm_chat.server import HttpJsonClient

EXIT_COMMANDS = {"/exit", "/quit"}
LIST_CHATS_COMMAND = "/chats"
NEW_CHAT_COMMAND = "/newchat"
SWITCH_CHAT_COMMAND = "/switch"


class ChatSession:
    """Manages interactive chat session with memory support."""

    def __init__(
        self,
        assets: RoleplayAssets,
        generation_settings: GenerationSettings,
        client: HttpJsonClient,
        memory_repo: MemoryRepository | None = None,
        memory_top_k: int = 5,
        memory_max_tokens: int = 800,
        debug_log_path: Path | None = None,
        history_repo: ChatHistoryRepository | None = None,
        chat_id: str | None = None,
        initial_messages: list[dict[str, str]] | None = None,
        chat_lock: ChatLockHandle | None = None,
    ) -> None:
        self._assets = assets
        self._generation_settings = generation_settings
        self._client = client
        self._memory_repo = memory_repo
        self._memory_top_k = memory_top_k
        self._memory_max_tokens = memory_max_tokens
        self._debug_log_path = debug_log_path
        self._history_repo = history_repo
        self._chat_id = chat_id
        self._chat_lock = chat_lock
        self._messages: list[dict[str, str]] = list(initial_messages or [])

    def run(self) -> None:
        """Run interactive chat loop."""
        needs_full_render = True
        try:
            while True:
                if needs_full_render:
                    self._render()
                    needs_full_render = False
                try:
                    user_input = input("You> ").strip()
                except EOFError:
                    print()
                    return
                except KeyboardInterrupt:
                    print()
                    return

                if not user_input:
                    continue
                if user_input in EXIT_COMMANDS:
                    self._persist_history()
                    return
                if user_input == "/reset":
                    self._messages.clear()
                    self._persist_history()
                    needs_full_render = True
                    continue
                if user_input == LIST_CHATS_COMMAND:
                    self._print_chats()
                    continue
                if user_input == NEW_CHAT_COMMAND:
                    self._start_new_chat()
                    needs_full_render = True
                    continue
                if user_input.startswith(f"{SWITCH_CHAT_COMMAND} "):
                    chat_id = user_input[len(SWITCH_CHAT_COMMAND) + 1 :].strip()
                    self._switch_chat(chat_id)
                    needs_full_render = True
                    continue

                self._messages.append({"role": "user", "content": user_input})
                self._debug(f"User turn: {user_input}")
                assistant_reply = self._request_reply()
                self._messages.append({"role": "assistant", "content": assistant_reply})
                self._persist_history()
                self._debug(f"Assistant reply: {assistant_reply}")
        finally:
            self._release_chat_lock()

    def _request_reply(self) -> str:
        """Request reply from model with optional memory context."""
        # Build system message with optional memory context
        system_message = self._assets.combined_system_message
        if self._memory_repo is not None and self._messages:
            # Try to retrieve relevant memories based on last user message
            latest_user_msg = next(
                (msg["content"] for msg in reversed(self._messages) if msg["role"] == "user"),
                "",
            )
            if latest_user_msg:
                self._debug(
                    f"Memory retrieval query={latest_user_msg!r}, top_k={self._memory_top_k}"
                )
                memories = self._memory_repo.retrieve_memories(latest_user_msg, self._memory_top_k)
                self._debug(f"Retrieved {len(memories)} candidate memories")
                for index, memory in enumerate(memories, start=1):
                    self._debug(f"Candidate[{index}]: {memory}")
                if memories:
                    memory_context, inserted, dropped = self._pack_memories_with_details(memories)
                    self._debug(
                        "Memory packing result: "
                        f"inserted={len(inserted)}, dropped={len(dropped)}, "
                        f"token_budget={self._memory_max_tokens}"
                    )
                    for index, memory in enumerate(inserted, start=1):
                        self._debug(f"Inserted[{index}]: {memory}")
                    for index, memory in enumerate(dropped, start=1):
                        self._debug(f"Dropped[{index}]: {memory}")
                    system_message = f"{system_message}\n\n{memory_context}"
                else:
                    self._debug("No memories matched query")
        elif self._memory_repo is None:
            self._debug("Memory retrieval skipped: memory repository not configured")

        payload = {
            "model": "local",
            "stream": True,
            "messages": [
                {"role": "system", "content": system_message},
                *self._messages,
            ],
            **self._generation_settings.to_request_options(),
        }
        return self._stream_reply(payload)

    def _stream_reply(self, payload: dict[str, object]) -> str:
        """Stream the assistant response to terminal while collecting full text."""
        speaker = self._assets.character_name
        spinner = _ThinkingSpinner(f"{speaker}> thinking")
        chunks: list[str] = []
        started_output = False

        if not spinner.enabled:
            print(f"{speaker}> ", end="", flush=True)
            started_output = True
        else:
            spinner.start()

        try:
            for delta in self._client.post_json_stream("/v1/chat/completions", payload):
                if not started_output:
                    spinner.stop(clear_line=True)
                    print(f"{speaker}> ", end="", flush=True)
                    started_output = True
                print(delta, end="", flush=True)
                chunks.append(delta)
        except ChatCliError:
            if spinner.enabled:
                spinner.stop(clear_line=True)
            if started_output:
                print()
            raise

        if spinner.enabled:
            # Only clear when no streamed text was printed on the current line.
            spinner.stop(clear_line=not started_output)

        reply = "".join(chunks).strip()
        if reply:
            if started_output:
                print()
            return reply

        # Fallback for servers that ignore stream mode and return full JSON body.
        non_stream_payload = dict(payload)
        non_stream_payload["stream"] = False
        response = self._client.post_json("/v1/chat/completions", non_stream_payload)
        try:
            reply = str(response["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as error:
            raise ChatCliError(
                f"Unexpected response format from llama-server: {response}",
                hints=[
                    "Response structure doesn't match OpenAI format",
                    "Check that llama-server is the correct version",
                    "Check generation_params.json for invalid settings",
                    "See logs: generated/llama-server.log",
                ],
            ) from error

        if reply:
            if started_output:
                print(reply)
            else:
                print(f"{speaker}> {reply}")
            return reply

        raise ChatCliError(
            "llama-server returned an empty assistant response",
            hints=[
                "Try asking again with a shorter prompt",
                "Check generation_params.json for overly restrictive values",
                "See logs: generated/llama-server.log",
            ],
        )

    def _pack_memories(self, memories: list[str]) -> str:
        """Pack retrieved memories into a bounded context block, respecting token budget."""
        context, _inserted, _dropped = self._pack_memories_with_details(memories)
        return context

    def _pack_memories_with_details(self, memories: list[str]) -> tuple[str, list[str], list[str]]:
        """Pack memories and return inserted/dropped decisions for debug traces."""
        if not memories:
            return "", [], []

        available_tokens = self._memory_max_tokens

        packed_lines = ["Relevant memories:"]
        current_tokens = estimate_tokens("Relevant memories:")
        inserted: list[str] = []
        dropped: list[str] = []

        for index, memory in enumerate(memories):
            memory_tokens = estimate_tokens(memory)
            if current_tokens + memory_tokens > available_tokens:
                dropped.extend(memories[index:])
                break
            packed_lines.append(f"  - {memory}")
            current_tokens += memory_tokens
            inserted.append(memory)

        if len(packed_lines) == 1:
            return "", inserted, dropped  # No memories fit in budget

        return "\n".join(packed_lines), inserted, dropped

    def _debug(self, message: str) -> None:
        """Append a debug line to the configured chat debug log."""
        if self._debug_log_path is None:
            return
        self._debug_log_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().isoformat(timespec="seconds")
        with self._debug_log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{timestamp}] {message}\n")

    def _render(self) -> None:
        """Render current chat state to terminal."""
        clear_terminal()
        print(f"Character: {self._assets.character_name}")
        if self._chat_id:
            print(f"Chat: {self._chat_id}")
        print("Commands: /reset, /chats, /newchat, /switch <chat-id>, /quit")
        print()
        if not self._messages:
            print("Conversation is empty.")
            print()
            return

        for message in self._messages:
            speaker = "You" if message["role"] == "user" else self._assets.character_name
            print(f"{speaker}:")
            print(message["content"])
            print()

    def _print_chats(self) -> None:
        """Print persisted chats for the active character."""
        if self._history_repo is None:
            print("No chat history repository configured.")
            return

        chats = self._history_repo.list_chats(self._assets.character_name)
        if not chats:
            print("No saved chats yet. Use /newchat to create one.")
            return

        print("Saved chats:")
        for chat in chats:
            marker = "*" if chat.chat_id == self._chat_id else " "
            print(
                f" {marker} {chat.chat_id} ({chat.message_count} messages, updated {chat.updated_at})"
            )

    def _start_new_chat(self) -> None:
        """Create and switch to a new chat."""
        if self._history_repo is None:
            self._messages = []
            return
        next_chat_id = self._history_repo.create_chat(self._assets.character_name)
        next_lock = self._history_repo.acquire_chat_lock(self._assets.character_name, next_chat_id)
        previous_lock = self._chat_lock
        self._chat_id = next_chat_id
        self._chat_lock = next_lock
        self._messages = []
        if previous_lock is not None:
            previous_lock.release()
        print(f"Switched to new chat: {self._chat_id}")

    def _switch_chat(self, chat_id: str) -> None:
        """Switch to an existing chat id."""
        if self._history_repo is None:
            raise ChatCliError(
                "Cannot switch chats: history repository is not configured",
                hints=[
                    "Start CLI with default generated directory settings",
                    "Ensure the generated/chat-history directory is writable",
                ],
            )
        if chat_id == self._chat_id:
            print(f"Already in chat: {chat_id}")
            return

        next_lock = self._history_repo.acquire_chat_lock(self._assets.character_name, chat_id)
        try:
            messages = self._history_repo.load_chat(self._assets.character_name, chat_id)
        except Exception:
            next_lock.release()
            raise

        previous_lock = self._chat_lock
        self._chat_id = chat_id
        self._chat_lock = next_lock
        self._messages = messages
        if previous_lock is not None:
            previous_lock.release()
        print(f"Switched to chat: {chat_id}")

    def _persist_history(self) -> None:
        """Persist current chat transcript if persistence is configured."""
        if self._history_repo is None or self._chat_id is None:
            return
        self._history_repo.save_chat(self._assets.character_name, self._chat_id, self._messages)

    def _release_chat_lock(self) -> None:
        """Release the currently held chat lock if present."""
        if self._chat_lock is None:
            return
        self._chat_lock.release()
        self._chat_lock = None


def clear_terminal() -> None:
    """Clear terminal if both stdin and stdout are TTY."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        print("\033[2J\033[H", end="")


class _ThinkingSpinner:
    """Minimal spinner animation shown while waiting for the first streamed token."""

    def __init__(self, prefix: str, interval_seconds: float = 0.1) -> None:
        self._prefix = prefix
        self._interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.enabled = sys.stdout.isatty()

    def start(self) -> None:
        if not self.enabled:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def stop(self, clear_line: bool = False) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if clear_line:
            print("\r\033[2K", end="", flush=True)

    def _spin(self) -> None:
        frames = "|/-\\"
        index = 0
        while not self._stop_event.is_set():
            frame = frames[index % len(frames)]
            print(f"\r{self._prefix} {frame}", end="", flush=True)
            index += 1
            time.sleep(self._interval_seconds)




