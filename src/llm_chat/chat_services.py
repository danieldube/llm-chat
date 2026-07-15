"""Supporting services for chat session orchestration."""

from __future__ import annotations

import string
import sys
import threading
import time
from typing import TYPE_CHECKING

from llm_chat.context import TokenBudgetDecision, TokenBudgetSnapshot
from llm_chat.errors import ChatCliError

if TYPE_CHECKING:
    from llm_chat.chat import ChatSession


class ChatPersistenceService:
    """Handle chat history presentation and persistence concerns."""

    def __init__(self, session: ChatSession) -> None:
        self._session = session

    def render(self) -> None:
        clear_terminal()
        print(f"Character: {self._session._assets.character_name}")
        if self._session._chat_id:
            print(f"Chat: {self._session._chat_id}")
        print("Commands: /, /reset, /summarize, /chats, /newchat, /switch <chat-id>, /quit")
        print()
        if not self._session._messages:
            print("Conversation is empty.")
            print()
            return

        for message in self._session._messages:
            speaker = "You" if message["role"] == "user" else self._session._assets.character_name
            print(f"{speaker}:")
            print(message["content"])
            print()

    def print_chats(self) -> None:
        if self._session._history_repo is None:
            print("No chat history repository configured.")
            return

        chats = self._session._history_repo.list_chats(self._session._assets.character_name)
        if not chats:
            print("No saved chats yet. Use /newchat to create one.")
            return

        print("Saved chats:")
        for chat in chats:
            marker = "*" if chat.chat_id == self._session._chat_id else " "
            print(
                f" {marker} {chat.chat_id} ({chat.message_count} messages, "
                f"updated {chat.updated_at})"
            )

    def start_new_chat(self) -> None:
        if self._session._history_repo is None:
            self._session._messages = []
            return
        next_chat_id = self._session._history_repo.create_chat(self._session._assets.character_name)
        next_lock = self._session._history_repo.acquire_chat_lock(
            self._session._assets.character_name,
            next_chat_id,
        )
        previous_lock = self._session._chat_lock
        self._session._chat_id = next_chat_id
        self._session._chat_lock = next_lock
        self._session._messages = []
        self._session._conversation_summary = ""
        if previous_lock is not None:
            previous_lock.release()
        print(f"Switched to new chat: {self._session._chat_id}")

    def switch_chat(self, chat_id: str) -> None:
        if self._session._history_repo is None:
            raise ChatCliError(
                "Cannot switch chats: history repository is not configured",
                hints=[
                    "Start CLI with default generated directory settings",
                    "Ensure the generated/chat-history directory is writable",
                ],
            )
        if chat_id == self._session._chat_id:
            print(f"Already in chat: {chat_id}")
            return

        next_lock = self._session._history_repo.acquire_chat_lock(
            self._session._assets.character_name,
            chat_id,
        )
        try:
            character_name = self._session._assets.character_name
            state = self._session._history_repo.load_chat_state(character_name, chat_id)
        except Exception:
            next_lock.release()
            raise

        previous_lock = self._session._chat_lock
        self._session._chat_id = chat_id
        self._session._chat_lock = next_lock
        self._session._messages = state.messages
        self._session._conversation_summary = state.conversation_summary
        if previous_lock is not None:
            previous_lock.release()
        print(f"Switched to chat: {chat_id}")

    def persist_history(self) -> None:
        if self._session._history_repo is None or self._session._chat_id is None:
            return
        self._session._history_repo.save_chat(
            self._session._assets.character_name,
            self._session._chat_id,
            self._session._messages,
            self._session._conversation_summary,
        )

    def release_chat_lock(self) -> None:
        if self._session._chat_lock is None:
            return
        self._session._chat_lock.release()
        self._session._chat_lock = None


def clear_terminal() -> None:
    """Clear terminal if both stdin and stdout are TTY."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        print("\033[2J\033[H", end="")


class ChatConversationService:
    """Own prompt assembly, context reduction, and streaming reply policy."""

    def __init__(
        self, session: ChatSession, spinner_cls: type[_ThinkingSpinner] | None = None
    ) -> None:
        self._session = session
        self._spinner_cls = spinner_cls or _ThinkingSpinner

    def _make_spinner(self, prefix: str) -> _ThinkingSpinner:
        try:
            from llm_chat import chat as chat_module

            spinner_cls = getattr(chat_module, "_ThinkingSpinner", self._spinner_cls)
        except Exception:
            spinner_cls = self._spinner_cls
        return spinner_cls(prefix)

    def request_reply(self) -> str:
        with self._session._step_timing.step("request_reply.total"):
            with self._session._step_timing.step("request_reply.memory_context"):
                system_message = self.build_system_message_with_memory()

            with self._session._step_timing.step("request_reply.context_assembly"):
                history_messages, payload = self.build_generation_payload(system_message)

            with self._session._step_timing.step("request_reply.primary_generation"):
                reply, finish_reason = self.stream_reply(payload)

            reply, finish_reason = self.continue_reply_if_needed(
                system_message=system_message,
                history_messages=history_messages,
                reply=reply,
                finish_reason=finish_reason,
            )

            if finish_reason == "length":
                self._session._debug(
                    "Assistant reply may still be truncated after continuation attempts; "
                    f"max_tokens={self._session._generation_settings.max_tokens}"
                )

            return reply

    def build_system_message_with_memory(self) -> str:
        system_message = self._session._assets.combined_system_message
        if self._session._memory_repo is None:
            self._session._debug("Memory retrieval skipped: memory repository not configured")
            return system_message
        if not self._session._messages:
            return system_message

        latest_user_msg = self.latest_user_message()
        if not latest_user_msg:
            return system_message

        self._session._debug(
            f"Memory retrieval query={latest_user_msg!r}, top_k={self._session._memory_top_k}"
        )
        memories = self._session._memory_repo.retrieve_memories(
            latest_user_msg,
            self._session._memory_top_k,
        )
        self._session._debug(f"Retrieved {len(memories)} candidate memories")
        for index, memory in enumerate(memories, start=1):
            self._session._debug(f"Candidate[{index}]: {memory}")

        if not memories:
            self._session._debug("No memories matched query")
            return system_message

        memory_context, inserted, dropped = self._session._pack_memories_with_details(memories)
        self._session._debug(
            "Memory packing result: "
            f"inserted={len(inserted)}, dropped={len(dropped)}, "
            f"token_budget={self._session._memory_max_tokens}"
        )
        for index, memory in enumerate(inserted, start=1):
            self._session._debug(f"Inserted[{index}]: {memory}")
        for index, memory in enumerate(dropped, start=1):
            self._session._debug(f"Dropped[{index}]: {memory}")
        return f"{system_message}\n\n{memory_context}" if memory_context else system_message

    def latest_user_message(self) -> str:
        """Return content of the latest user-authored message."""
        return next(
            (msg["content"] for msg in reversed(self._session._messages) if msg["role"] == "user"),
            "",
        )

    def build_generation_payload(
        self, system_message: str
    ) -> tuple[list[dict[str, str]], dict[str, object]]:
        history_messages = self.build_request_messages(system_message)
        full_prompt_messages = [{"role": "system", "content": system_message}, *history_messages]
        self.print_request_context(full_prompt_messages)
        self.debug_request_envelope(full_prompt_messages, history_messages)
        payload: dict[str, object] = {
            "model": "local",
            "stream": True,
            "messages": full_prompt_messages,
            **self.generation_request_options(),
        }
        if self._session._slot_id is not None:
            payload["id_slot"] = self._session._slot_id
        return history_messages, payload

    def generation_request_options(self) -> dict[str, object]:
        return self._session._completion_engine.generation_request_options()

    def debug_request_envelope(
        self,
        full_prompt_messages: list[dict[str, str]],
        history_messages: list[dict[str, str]],
    ) -> None:
        request_context_tokens = self._session._messages_token_cost(full_prompt_messages)
        self.log_token_count(request_context_tokens, full_prompt_messages)
        raw_history_tokens = self._session._messages_token_cost(self._session._messages)
        sent_history_tokens = self._session._messages_token_cost(history_messages)
        compression_ratio = (
            (raw_history_tokens / sent_history_tokens) if sent_history_tokens > 0 else 1.0
        )
        history_token_savings = max(0, raw_history_tokens - sent_history_tokens)
        self._session._debug(
            "Request envelope: "
            f"message_count={len(full_prompt_messages)}, "
            f"total_prompt_tokens={request_context_tokens}, "
            f"raw_history_tokens={raw_history_tokens}, "
            f"sent_history_tokens={sent_history_tokens}, "
            f"history_token_savings={history_token_savings}, "
            f"compression_ratio={compression_ratio:.2f}, "
            f"generation_max_tokens={self._session._generation_settings.max_tokens}, "
            "estimated_total_tokens="
            f"{request_context_tokens + self._session._generation_settings.max_tokens}"
        )

    def log_token_count(
        self,
        token_count: int,
        full_prompt_messages: list[dict[str, str]],
    ) -> None:
        if not self._session._verbose:
            return
        self._session._debug(f"Token count: current_token_length={token_count}")
        self.write_token_count_snapshot(token_count, full_prompt_messages)

    def write_token_count_snapshot(
        self,
        token_count: int,
        full_prompt_messages: list[dict[str, str]],
    ) -> None:
        if self._session._debug_log_path is None:
            return

        self._session._token_count_index += 1
        count_path = (
            self._session._debug_log_path.parent
            / f"count-tokens-{self._session._token_count_index:04d}.md"
        )
        count_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Token Count {self._session._token_count_index:04d}",
            "",
            f"- current_token_length: {token_count}",
            f"- message_count: {len(full_prompt_messages)}",
            "",
            "## Context Window",
            "",
        ]
        for index, message in enumerate(full_prompt_messages, start=1):
            role = message.get("role", "unknown")
            content = message.get("content", "")
            lines.append(f"### [{index}] role={role}")
            lines.append("")
            if content:
                lines.append("```")
                lines.extend(content.splitlines())
                lines.append("```")
            else:
                lines.append("`<empty>`")
            lines.append("")

        count_path.write_text("\n".join(lines), encoding="utf-8")

    def continue_reply_if_needed(
        self,
        *,
        system_message: str,
        history_messages: list[dict[str, str]],
        reply: str,
        finish_reason: str | None,
    ) -> tuple[str, str | None]:
        continuation_count = 0
        max_continuations = 2
        while finish_reason == "length" and continuation_count < max_continuations:
            continuation_count += 1
            self._session._debug(
                "Assistant response hit max_tokens; requesting continuation "
                f"segment {continuation_count}/{max_continuations}"
            )
            continuation_payload = self.build_continuation_payload(
                system_message=system_message,
                history_messages=history_messages,
                reply_so_far=reply,
            )
            with self._session._step_timing.step(
                f"request_reply.continuation_generation.{continuation_count}"
            ):
                continuation_reply, finish_reason = self.stream_reply(continuation_payload)
            if not continuation_reply:
                break
            reply = self.append_reply_segment(reply, continuation_reply)
        return reply, finish_reason

    def build_continuation_payload(
        self,
        *,
        system_message: str,
        history_messages: list[dict[str, str]],
        reply_so_far: str,
    ) -> dict[str, object]:
        continuation_prompt = (
            "Continue from exactly where your previous response stopped. Do not repeat prior text."
        )
        continuation_messages = [
            *history_messages,
            {"role": "assistant", "content": reply_so_far},
            {"role": "user", "content": continuation_prompt},
        ]
        return {
            "model": "local",
            "stream": True,
            "messages": [{"role": "system", "content": system_message}, *continuation_messages],
            **({"id_slot": self._session._slot_id} if self._session._slot_id is not None else {}),
            **self.generation_request_options(),
        }

    def append_reply_segment(self, base: str, segment: str) -> str:
        if not base:
            return segment
        if not segment:
            return base
        merged = self.merge_overlap(base, segment)
        if merged is not None:
            return merged
        if base.endswith((" ", "\n")):
            return f"{base}{segment}"
        if segment[0].isspace():
            return f"{base}{segment}"
        if segment[0] in ".,!?;:)]}'\"":
            return f"{base}{segment}"
        return f"{base} {segment}"

    def merge_overlap(self, base: str, segment: str) -> str | None:
        segment_lstrip = segment.lstrip()
        if segment_lstrip == base:
            return base
        if segment_lstrip.startswith(base):
            return self.append_reply_segment(base, segment_lstrip[len(base) :])
        if base.endswith(segment):
            return base

        max_overlap = min(len(base), len(segment_lstrip))
        min_overlap = 24
        for overlap in range(max_overlap, min_overlap - 1, -1):
            if base[-overlap:] != segment_lstrip[:overlap]:
                continue
            if not self.is_safe_overlap(base, segment_lstrip, overlap):
                continue
            return f"{base}{segment_lstrip[overlap:]}"
        return None

    def is_safe_overlap(self, base: str, segment: str, overlap: int) -> bool:
        left = len(base) - overlap
        right = overlap
        separators = set(string.whitespace + string.punctuation)
        left_ok = left == 0 or base[left - 1] in separators
        right_ok = right == len(segment) or segment[right] in separators
        return left_ok or right_ok

    def build_request_messages(self, system_message: str) -> list[dict[str, str]]:
        if self._session._context_max_tokens is None:
            return self.request_messages_with_summary(self.full_history_request_messages())

        system_tokens = self._session._prompt_token_cost(system_message, [])
        available_tokens_after_system = self._session._context_max_tokens - system_tokens
        self.debug_context_assembly(
            system_message=system_message,
            system_tokens=system_tokens,
            available_tokens_after_system=available_tokens_after_system,
        )
        self.ensure_system_prompt_fits_context_window(
            available_tokens_after_system=available_tokens_after_system,
            system_tokens=system_tokens,
        )

        selected_recent = self.select_recent_messages_with_debug(system_message)
        snapshot = self.build_token_budget_snapshot(
            system_message=system_message,
            request_history=self._session._messages,
        )
        decision = self._session._token_budget_policy.evaluate(snapshot)
        self.log_token_budget_decision(phase="request", snapshot=snapshot, decision=decision)

        if not decision.requires_reduction:
            self._session._debug(
                "Context assembly: no summarization needed; full history fits in budget"
            )
            return self.validate_required_context_state(
                system_message=system_message,
                request_history=self._session._messages,
            )

        reducible_count = max(
            0,
            len(self._session._messages) - self._session._context_keep_recent_messages,
        )
        if reducible_count <= 0:
            self._session._debug(
                "Context assembly: reduction requested by token budget policy "
                "but no reducible turns are available"
            )
            return self.validate_required_context_state(
                system_message=system_message,
                request_history=selected_recent,
            )

        return self.build_request_messages_with_reducer(
            system_message=system_message, decision=decision
        )

    def full_history_request_messages(self) -> list[dict[str, str]]:
        self._session._debug(
            "Context assembly: disabled (context_max_tokens=None), sending full history"
        )
        return list(self._session._messages)

    def validate_startup_context_budget(self) -> None:
        if self._session._context_max_tokens is None:
            return

        keep_count = min(self._session._context_keep_recent_messages, len(self._session._messages))
        required_recent_turns = list(self._session._messages[-keep_count:])
        summary_text = self._session._conversation_summary.strip() or "(summary pending)"
        snapshot = self.build_token_budget_snapshot(
            system_message=self._session._assets.combined_system_message,
            request_history=required_recent_turns,
            summary_text=summary_text,
        )
        decision = self._session._token_budget_policy.evaluate(snapshot)
        self.log_token_budget_decision(
            phase="startup_preflight",
            snapshot=snapshot,
            decision=decision,
        )

        required_tokens = snapshot.total_tokens
        self._session._debug(
            "Startup context budget preflight: "
            f"required_tokens={required_tokens}, max_tokens={self._session._context_max_tokens}, "
            f"required_recent_messages={len(required_recent_turns)}"
        )
        if required_tokens <= self._session._context_max_tokens:
            return

        raise ChatCliError(
            "Configured context window is too small for required chat state at startup",
            hints=[
                (
                    "Increase --context-max-tokens to at least "
                    f"{required_tokens} (current: {self._session._context_max_tokens})"
                ),
                (
                    "Or lower --context-keep-recent-messages to reduce required recent turns "
                    f"(current: {self._session._context_keep_recent_messages})"
                ),
                "Or shorten roleplay/system_prompt.txt and roleplay/character_profile.txt",
            ],
        )

    def debug_context_assembly(
        self,
        *,
        system_message: str,
        system_tokens: int,
        available_tokens_after_system: int,
    ) -> None:
        total_history_messages = len(self._session._messages)
        total_history_tokens = self._session._prompt_token_cost(
            system_message,
            self._session._messages,
        )
        self._session._debug(
            "Context assembly: "
            f"context_max_tokens={self._session._context_max_tokens}, "
            f"system_tokens={system_tokens}, "
            f"available_tokens_after_system={available_tokens_after_system}, "
            f"history_messages={total_history_messages}, "
            f"history_tokens={total_history_tokens}, "
            f"keep_recent={self._session._context_keep_recent_messages}"
        )

    def build_token_budget_snapshot(
        self,
        *,
        system_message: str,
        request_history: list[dict[str, str]],
        summary_text: str | None = None,
    ) -> TokenBudgetSnapshot:
        if self._session._context_max_tokens is None:
            raise ValueError(
                "context_max_tokens must be configured to build token budget snapshots"
            )

        system_and_character_tokens = self._session._message_token_cost(
            {"role": "system", "content": system_message}
        )
        resolved_summary = (
            self._session._conversation_summary.strip()
            if summary_text is None
            else summary_text.strip()
        )
        summary_tokens = (
            self._session._message_token_cost(self.build_summary_message(resolved_summary))
            if resolved_summary
            else 0
        )
        history_tokens = self._session._messages_token_cost(request_history)
        return TokenBudgetSnapshot(
            context_max_tokens=self._session._context_max_tokens,
            system_and_character_tokens=system_and_character_tokens,
            summary_tokens=summary_tokens,
            history_tokens=history_tokens,
        )

    def log_token_budget_decision(
        self,
        *,
        phase: str,
        snapshot: TokenBudgetSnapshot,
        decision: TokenBudgetDecision,
    ) -> None:
        if not self._session._verbose:
            return
        self._session._debug(
            "Token budget decision: "
            f"phase={phase}, requires_reduction={decision.requires_reduction}, "
            f"threshold_ratio={decision.reduction_threshold_ratio:.2f}, "
            f"threshold_tokens={decision.threshold_tokens}, "
            f"context_max_tokens={decision.context_max_tokens}, "
            f"system_and_character_tokens={snapshot.system_and_character_tokens}, "
            f"summary_tokens={snapshot.summary_tokens}, history_tokens={snapshot.history_tokens}, "
            f"total_tokens={decision.total_tokens}, usage_ratio={decision.usage_ratio:.3f}, "
            f"headroom_tokens={decision.headroom_tokens}, "
            f"overflow_tokens={decision.overflow_tokens}"
        )

    def select_recent_messages_with_debug(self, system_message: str) -> list[dict[str, str]]:
        (
            selected_recent,
            selected_recent_tokens,
            remaining_budget,
            cut_index,
        ) = self.select_recent_messages(system_message)
        self._session._debug(
            "Recent-window selection: "
            f"selected_messages={len(selected_recent)}, selected_tokens={selected_recent_tokens}, "
            f"cut_index={cut_index}, remaining_budget={remaining_budget}"
        )
        return selected_recent

    def build_request_messages_with_reducer(
        self,
        *,
        system_message: str,
        decision: TokenBudgetDecision,
    ) -> list[dict[str, str]]:
        older_messages_count = max(
            0,
            len(self._session._messages) - self._session._context_keep_recent_messages,
        )
        old_summary = self._session._conversation_summary
        reduction_spinner = self._make_spinner("Context> compressing")
        if reduction_spinner.enabled:
            reduction_spinner.start()
        try:
            new_summary, reduced_history = self._session._context_reducer.reduce(
                system_prompt=system_message,
                character_profile=self._session._assets.character_profile,
                prior_conversation_summary=old_summary,
                chat_history=self._session._messages,
                summarizer_or_context_limit=self.summarize_context_with_llm,
            )
        finally:
            if reduction_spinner.enabled:
                reduction_spinner.stop(clear_line=True)
        self._session._conversation_summary = new_summary

        summary_text = new_summary.strip()
        if not summary_text:
            raise ChatCliError(
                "Context summary is required but was empty after reduction",
                hints=[
                    (
                        "Retry with the same input; the summary generation may have "
                        "produced empty output"
                    ),
                    (
                        "If this repeats, increase --context-max-tokens to allow a "
                        "larger required state"
                    ),
                    (
                        "If --verbose is enabled, inspect "
                        "generated/context-reduction-*.md for details"
                    ),
                ],
            )

        self._session._messages = list(reduced_history)
        required_state_messages = self.validate_required_context_state(
            system_message=system_message,
            request_history=self._session._messages,
        )
        required_tokens = self._session._prompt_token_cost(system_message, required_state_messages)

        self._session._debug(
            "Context compression applied: "
            f"older_messages={older_messages_count}, "
            f"reduced_history_messages={len(reduced_history)}, "
            f"summary_updated={new_summary != old_summary}, summary_included=True, "
            f"threshold_tokens={decision.threshold_tokens}, final_tokens={required_tokens}"
        )
        return required_state_messages

    def request_messages_with_summary(
        self, request_history: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        summary_text = self._session._conversation_summary.strip()
        return [self.build_summary_message(summary_text), *list(request_history)]

    def validate_required_context_state(
        self,
        *,
        system_message: str,
        request_history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        required_state_messages = self.request_messages_with_summary(request_history)
        context_max_tokens = self._session._context_max_tokens
        if context_max_tokens is None:
            return required_state_messages

        required_tokens = self._session._prompt_token_cost(system_message, required_state_messages)
        if required_tokens <= context_max_tokens:
            return required_state_messages

        self._session._debug(
            "Context compression failed: required context does not fit budget "
            f"(required_tokens={required_tokens}, max_tokens={context_max_tokens}, "
            f"required_recent_messages={len(request_history)})"
        )
        raise ChatCliError(
            (
                "Context window is too small for required chat state "
                "(system prompt, summary, and recent turns)"
            ),
            hints=[
                (
                    "Increase --context-max-tokens to at least "
                    f"{required_tokens} (current: {context_max_tokens})"
                ),
                (
                    "Or lower --context-keep-recent-messages to reduce required recent turns "
                    f"(current: {self._session._context_keep_recent_messages})"
                ),
                "Or shorten roleplay/system_prompt.txt and roleplay/character_profile.txt",
            ],
        )

    def force_summarize_history(self) -> None:
        if not self._session._messages:
            print("Conversation is empty; nothing to summarize.")
            return

        old_message_count = len(self._session._messages)
        old_summary = self._session._conversation_summary
        reduction_spinner = self._make_spinner("Context> compressing")
        if reduction_spinner.enabled:
            reduction_spinner.start()
        try:
            new_summary, reduced_history = self._session._context_reducer.reduce(
                system_prompt=self._session._assets.combined_system_message,
                character_profile=self._session._assets.character_profile,
                prior_conversation_summary=old_summary,
                chat_history=self._session._messages,
                summarizer_or_context_limit=self.summarize_context_with_llm,
            )
        finally:
            if reduction_spinner.enabled:
                reduction_spinner.stop(clear_line=True)

        if len(reduced_history) == old_message_count and new_summary.strip() == old_summary.strip():
            print("No summarization performed: history already within keep-recent window.")
            return

        summary_text = new_summary.strip()
        if not summary_text:
            raise ChatCliError(
                "Context summary is required but was empty after manual summarization",
                hints=[
                    "Retry /summarize; summary generation may have produced empty output",
                    (
                        "Lower --context-keep-recent-messages so more history can be summarized "
                        f"(current: {self._session._context_keep_recent_messages})"
                    ),
                    "If --verbose is enabled, inspect generated/context-reduction-*.md for details",
                ],
            )

        self._session._conversation_summary = summary_text
        self._session._messages = list(reduced_history)
        self._session._persistence.persist_history()
        dropped_messages = max(0, old_message_count - len(reduced_history))
        self._session._debug(
            "Manual context compression applied: "
            f"dropped_messages={dropped_messages}, kept_messages={len(reduced_history)}, "
            f"summary_updated={summary_text != old_summary.strip()}"
        )
        print(
            "History summarized: "
            "dropped "
            f"{dropped_messages} older messages, "
            f"kept {len(reduced_history)} recent messages."
        )

    def regenerate_last_reply(self) -> None:
        """Drop the latest assistant message and generate a replacement reply."""
        if not self._session._messages or self._session._messages[-1].get("role") != "assistant":
            print("Nothing to regenerate yet. Send a message first.")
            return

        previous_reply = self._session._messages.pop()
        self._session._debug("Regenerating last assistant reply")
        print()
        try:
            assistant_reply = self.request_reply()
        except ChatCliError:
            # Keep transcript stable if regeneration fails.
            self._session._messages.append(previous_reply)
            raise
        self._session._messages.append({"role": "assistant", "content": assistant_reply})
        self._session._persistence.persist_history()
        self._session._debug(f"Assistant reply regenerated: {assistant_reply}")
        print()

    def ensure_system_prompt_fits_context_window(
        self, *, available_tokens_after_system: int, system_tokens: int
    ) -> None:
        if available_tokens_after_system > 0:
            return
        self._session._debug(
            "Context budget too small after system prompt; "
            f"system_tokens={system_tokens}, max_tokens={self._session._context_max_tokens}; "
            "aborting chat request"
        )
        raise ChatCliError(
            "Context window is too small for the configured system prompt",
            hints=[
                (
                    "Increase --context-max-tokens above "
                    f"{system_tokens} (current: {self._session._context_max_tokens})"
                ),
                "Or shorten roleplay/system_prompt.txt and roleplay/character_profile.txt",
                (
                    "If --verbose is enabled, inspect generated/count-tokens-*.md "
                    "for exact token counts"
                ),
            ],
        )

    def build_summary_message(self, summary_text: str) -> dict[str, str]:
        summary_body = summary_text.strip() or (
            "No older summary is available in this context window."
        )
        return {"role": "system", "content": f"CONVERSATION MEMORY:\n{summary_body}"}

    def summarize_context_with_llm(self, prompt: str) -> str:
        payload: dict[str, object] = {
            "model": "local",
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise summarizer for roleplay chat transcripts.",
                },
                {"role": "user", "content": prompt},
            ],
            **self.generation_request_options(),
            "temperature": 0.2,
        }
        if self._session._slot_id is not None:
            payload["id_slot"] = self._session._slot_id

        try:
            response = self._session._client.post_json("/v1/chat/completions", payload)
            choice = response["choices"][0]
            content = self.strip_trailing_stop_sequences(str(choice["message"]["content"]))
            self.write_context_reduction_debug(prompt=prompt, llm_result=content)
            if content:
                return content
        except Exception as error:
            self.write_context_reduction_debug(
                prompt=prompt,
                llm_result="",
                error_message=str(error),
            )
            self._session._debug(
                f"Context summary request failed; using fallback summary ({error})"
            )
            return ""

        self._session._debug(
            "Context summary request returned empty content; using fallback summary"
        )
        return ""

    def write_context_reduction_debug(
        self,
        *,
        prompt: str,
        llm_result: str,
        error_message: str | None = None,
    ) -> None:
        if not self._session._verbose or self._session._debug_log_path is None:
            return

        self._session._context_reduction_index += 1
        reduction_path = (
            self._session._debug_log_path.parent
            / f"context-reduction-{self._session._context_reduction_index:04d}.md"
        )
        reduction_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Context Reduction {self._session._context_reduction_index:04d}",
            "",
            "## Input Context",
            "",
            "```",
            *prompt.splitlines(),
            "```",
            "",
            "## LLM Result",
            "",
            "```",
            *(llm_result.splitlines() if llm_result else ["<empty>"]),
            "```",
        ]
        if error_message:
            lines.extend(["", "## Error", "", "```", error_message, "```"])

        reduction_path.write_text("\n".join(lines), encoding="utf-8")

    def select_recent_messages(
        self, system_message: str
    ) -> tuple[list[dict[str, str]], int, int, int]:
        if self._session._context_max_tokens is None:
            selected = list(self._session._messages)
            used_tokens = self._session._prompt_token_cost(system_message, selected)
            return selected, used_tokens, 0, 0
        if not self._session._messages:
            used_tokens = self._session._prompt_token_cost(system_message, [])
            return [], used_tokens, max(0, self._session._context_max_tokens - used_tokens), 0

        total_messages = len(self._session._messages)
        forced_keep = min(self._session._context_keep_recent_messages, total_messages)
        cutoff = total_messages - forced_keep
        selected = list(self._session._messages[cutoff:])
        system_tokens = self._session._prompt_token_cost(system_message, [])
        estimated_selected_tokens = system_tokens + self._estimated_messages_token_cost(selected)
        cut_index = cutoff

        while cut_index > 0:
            candidate = self._session._messages[cut_index - 1]
            candidate_estimated_tokens = (
                estimated_selected_tokens + self._cached_message_token_estimate(candidate)
            )
            if candidate_estimated_tokens > self._session._context_max_tokens:
                break
            selected = [candidate, *selected]
            estimated_selected_tokens = candidate_estimated_tokens
            cut_index -= 1

        selected, used_tokens, cut_index = self._refine_recent_window_with_exact_counts(
            system_message=system_message,
            selected=selected,
            cut_index=cut_index,
            cutoff=cutoff,
        )
        remaining_tokens = max(0, self._session._context_max_tokens - used_tokens)
        return selected, used_tokens, remaining_tokens, cut_index

    def _cached_message_token_estimate(self, message: dict[str, str]) -> int:
        key = (message.get("role", ""), message.get("content", ""))
        cached = self._session._message_token_estimate_cache.get(key)
        if cached is not None:
            return cached
        token_count = self._session._message_token_cost({"role": key[0], "content": key[1]})
        self._session._message_token_estimate_cache[key] = token_count
        return token_count

    def _estimated_messages_token_cost(self, messages: list[dict[str, str]]) -> int:
        return sum(self._cached_message_token_estimate(message) for message in messages)

    def _refine_recent_window_with_exact_counts(
        self,
        *,
        system_message: str,
        selected: list[dict[str, str]],
        cut_index: int,
        cutoff: int,
    ) -> tuple[list[dict[str, str]], int, int]:
        exact_tokens = self._session._prompt_token_cost(system_message, selected)
        context_max_tokens = self._session._context_max_tokens
        if context_max_tokens is None:
            return selected, exact_tokens, cut_index

        while exact_tokens > context_max_tokens and cut_index < cutoff:
            selected = selected[1:]
            cut_index += 1
            exact_tokens = self._session._prompt_token_cost(system_message, selected)

        while cut_index > 0:
            candidate = self._session._messages[cut_index - 1]
            candidate_selected = [candidate, *selected]
            candidate_tokens = self._session._prompt_token_cost(system_message, candidate_selected)
            if candidate_tokens > context_max_tokens:
                break
            selected = candidate_selected
            exact_tokens = candidate_tokens
            cut_index -= 1

        return selected, exact_tokens, cut_index

    def debug_preview(self, text: str, max_chars: int = 80) -> str:
        one_line = " ".join(text.split())
        if len(one_line) <= max_chars:
            return one_line
        return f"{one_line[:max_chars]}..."

    def stream_reply(self, payload: dict[str, object]) -> tuple[str, str | None]:
        speaker = self._session._assets.character_name
        spinner = self._make_spinner(f"{speaker}> thinking")
        chunks: list[str] = []
        chunk_count = 0
        started_output = self.start_output(spinner, speaker)
        stream_started_at = time.perf_counter()
        first_chunk_at: float | None = None
        used_fallback = False
        fallback_seconds: float | None = None

        try:
            (
                chunks,
                chunk_count,
                started_output,
                first_chunk_at,
                streamed_delta_count,
            ) = self.collect_stream_chunks(
                payload=payload,
                speaker=speaker,
                spinner=spinner,
                started_output=started_output,
            )
        except ChatCliError:
            if spinner.enabled:
                spinner.stop(clear_line=True)
            if started_output:
                print()
            raise

        if spinner.enabled:
            spinner.stop(clear_line=not started_output)

        reply = self.strip_trailing_stop_sequences("".join(chunks))
        finish_reason = self.last_stream_finish_reason()
        if reply:
            if started_output:
                print()
            self.log_generation_timing(
                reply=reply,
                stream_started_at=stream_started_at,
                first_chunk_at=first_chunk_at,
                stream_finished_at=time.perf_counter(),
                chunk_count=chunk_count,
                used_fallback=used_fallback,
                fallback_seconds=fallback_seconds,
            )
            return reply, finish_reason

        if streamed_delta_count > 0:
            raise ChatCliError(
                "llama-server returned only stop tokens for the assistant response",
                hints=[
                    "Try asking again with a shorter or more direct prompt",
                    "Check whether the selected model's chat template matches llama.cpp",
                    "See logs: generated/llama-server.log",
                ],
            )

        used_fallback = True
        reply, finish_reason, fallback_seconds = self.fallback_non_stream_reply(payload)

        if reply:
            if started_output:
                print(reply)
            else:
                print(f"{speaker}> {reply}")
            self.log_generation_timing(
                reply=reply,
                stream_started_at=stream_started_at,
                first_chunk_at=first_chunk_at,
                stream_finished_at=time.perf_counter(),
                chunk_count=chunk_count,
                used_fallback=used_fallback,
                fallback_seconds=fallback_seconds,
            )
            return reply, finish_reason

        raise ChatCliError(
            "llama-server returned an empty assistant response",
            hints=[
                "Try asking again with a shorter prompt",
                "Check generation_params.json for overly restrictive values",
                "See logs: generated/llama-server.log",
            ],
        )

    def start_output(self, spinner: _ThinkingSpinner, speaker: str) -> bool:
        if not spinner.enabled:
            print(f"{speaker}> ", end="", flush=True)
            return True
        spinner.start()
        return False

    def collect_stream_chunks(
        self,
        *,
        payload: dict[str, object],
        speaker: str,
        spinner: _ThinkingSpinner,
        started_output: bool,
    ) -> tuple[list[str], int, bool, float | None, int]:
        chunks: list[str] = []
        chunk_count = 0
        streamed_delta_count = 0
        first_chunk_at: float | None = None
        pending_delta = ""
        for delta in self._session._client.post_json_stream("/v1/chat/completions", payload):
            streamed_delta_count += 1
            delta, pending_delta, stop_seen = self.consume_stop_filtered_delta(
                pending=pending_delta,
                delta=delta,
            )
            if stop_seen and not delta:
                break
            if not delta:
                continue
            now = time.perf_counter()
            if first_chunk_at is None:
                first_chunk_at = now
            if not started_output:
                spinner.stop(clear_line=True)
                print(f"{speaker}> ", end="", flush=True)
                started_output = True
            print(delta, end="", flush=True)
            chunks.append(delta)
            chunk_count += 1
            if stop_seen:
                break

        if pending_delta:
            now = time.perf_counter()
            if first_chunk_at is None:
                first_chunk_at = now
            if not started_output:
                spinner.stop(clear_line=True)
                print(f"{speaker}> ", end="", flush=True)
                started_output = True
            print(pending_delta, end="", flush=True)
            chunks.append(pending_delta)
            chunk_count += 1

        return chunks, chunk_count, started_output, first_chunk_at, streamed_delta_count

    def consume_stop_filtered_delta(
        self,
        *,
        pending: str,
        delta: str,
    ) -> tuple[str, str, bool]:
        buffer = f"{pending}{delta}"
        stop_index = self.first_stop_sequence_index(buffer)
        if stop_index is not None:
            return buffer[:stop_index], "", True

        pending_length = self.stop_sequence_prefix_suffix_length(buffer)
        if pending_length == 0:
            return buffer, "", False
        return buffer[:-pending_length], buffer[-pending_length:], False

    def first_stop_sequence_index(self, text: str) -> int | None:
        return self._session._completion_engine.first_stop_sequence_index(text)

    def stop_sequence_prefix_suffix_length(self, text: str) -> int:
        return self._session._completion_engine.stop_sequence_prefix_suffix_length(text)

    def strip_trailing_stop_sequences(self, text: str) -> str:
        return self._session._completion_engine.strip_trailing_stop_sequences(text)

    def fallback_non_stream_reply(
        self, payload: dict[str, object]
    ) -> tuple[str, str | None, float | None]:
        return self._session._completion_engine.fallback_non_stream_reply(payload)

    def last_stream_finish_reason(self) -> str | None:
        return self._session._completion_engine.last_stream_finish_reason()

    def log_generation_timing(
        self,
        *,
        reply: str,
        stream_started_at: float,
        first_chunk_at: float | None,
        stream_finished_at: float,
        chunk_count: int,
        used_fallback: bool,
        fallback_seconds: float | None,
    ) -> None:
        if not self._session._verbose:
            return

        health_check_seconds = getattr(
            self._session._client,
            "last_stream_health_check_seconds",
            None,
        )
        retry_count = getattr(self._session._client, "last_stream_retry_count", 0)
        total_seconds = max(0.0, stream_finished_at - stream_started_at)
        first_token_seconds = (
            max(0.0, first_chunk_at - stream_started_at) if first_chunk_at is not None else None
        )
        decode_seconds = (
            max(0.0, stream_finished_at - first_chunk_at) if first_chunk_at is not None else None
        )
        reply_tokens_est = self._session._token_counter.count_text_tokens(reply) if reply else 0
        tokens_per_second_est = (
            (reply_tokens_est / decode_seconds)
            if decode_seconds is not None and decode_seconds > 0 and reply_tokens_est > 0
            else None
        )

        health_check_ms = (
            f"{health_check_seconds * 1000:.2f}"
            if isinstance(health_check_seconds, float | int)
            else "n/a"
        )
        first_token_value = (
            f"{first_token_seconds:.2f}" if first_token_seconds is not None else "n/a"
        )
        decode_value = f"{decode_seconds:.2f}" if decode_seconds is not None else "n/a"
        rate_value = f"{tokens_per_second_est:.2f}" if tokens_per_second_est is not None else "n/a"
        fallback_value = f"{fallback_seconds:.2f}" if fallback_seconds is not None else "n/a"

        self._session._debug(
            "Generation timing: "
            f"health_check_ms={health_check_ms}, "
            f"time_to_first_token_s={first_token_value}, "
            f"stream_decode_s={decode_value}, "
            f"total_stream_s={total_seconds:.2f}, "
            f"tokens_streamed_est={reply_tokens_est}, "
            f"tokens_per_second_est={rate_value}, "
            f"chunks_streamed={chunk_count}, "
            f"retry_count={retry_count}, "
            f"used_fallback={used_fallback}, "
            f"fallback_request_s={fallback_value}"
        )

    def print_request_context(self, full_prompt_messages: list[dict[str, str]]) -> None:
        if self._session._debug_log_path is None:
            return

        self._session._context_snapshot_index += 1
        context_path = self._session._debug_log_path.parent / (
            f"context-window-{self._session._context_snapshot_index:04d}.md"
        )
        context_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Context Window {self._session._context_snapshot_index:04d}",
            "",
            "Endpoint: `/v1/chat/completions`",
            "",
        ]
        for index, message in enumerate(full_prompt_messages, start=1):
            role = message.get("role", "unknown")
            content = message.get("content", "")
            lines.append(f"## [{index}] role={role}")
            lines.append("")
            if content:
                lines.append("```")
                lines.extend(content.splitlines())
                lines.append("```")
            else:
                lines.append("`<empty>`")
            lines.append("")

        context_path.write_text("\n".join(lines), encoding="utf-8")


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
