"""Chat session management."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.errors import ChatCliError
from llm_chat.memory import MemoryRepository, estimate_tokens
from llm_chat.server import HttpJsonClient

EXIT_COMMANDS = {"/exit", "/quit"}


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
    ) -> None:
        self._assets = assets
        self._generation_settings = generation_settings
        self._client = client
        self._memory_repo = memory_repo
        self._memory_top_k = memory_top_k
        self._memory_max_tokens = memory_max_tokens
        self._debug_log_path = debug_log_path
        self._messages: list[dict[str, str]] = []

    def run(self) -> None:
        """Run interactive chat loop."""
        while True:
            self._render()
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
                return
            if user_input == "/reset":
                self._messages.clear()
                continue

            self._messages.append({"role": "user", "content": user_input})
            self._debug(f"User turn: {user_input}")
            assistant_reply = self._request_reply()
            self._messages.append({"role": "assistant", "content": assistant_reply})
            self._debug(f"Assistant reply: {assistant_reply}")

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
            "stream": False,
            "messages": [
                {"role": "system", "content": system_message},
                *self._messages,
            ],
            **self._generation_settings.to_request_options(),
        }
        response = self._client.post_json("/v1/chat/completions", payload)
        try:
            return str(response["choices"][0]["message"]["content"]).strip()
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
        print("Commands: /reset, /quit")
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


def clear_terminal() -> None:
    """Clear terminal if both stdin and stdout are TTY."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        print("\033[2J\033[H", end="")




