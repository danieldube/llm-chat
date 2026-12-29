"""Chat session management."""

# ChatSession is the interactive façade and retains cohesive chat state so lock release,
# persistence, context reduction, and streaming remain one transaction. Splitting methods
# solely at the project's very low metric thresholds previously duplicated this module.
# pylint: disable=too-complex,too-many-arguments,too-many-branches,too-many-instance-attributes
# pylint: disable=too-many-lines,too-many-locals,too-many-nested-blocks
# pylint: disable=too-many-positional-arguments,too-many-return-statements,too-many-statements
# pylint: disable=too-many-try-statements,duplicate-code

from __future__ import annotations

import re
import string
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Protocol, cast

from llm_chat.assets import GenerationSettings, RoleplayAssets
from llm_chat.completion import (
    DEFAULT_STOP_SEQUENCES,
    CompletionAdmission,
    CompletionCapacity,
    CompletionEngine,
)
from llm_chat.context import (
    ContextReductionStrategy,
    LegacyContextReduction,
    ReductionMessage,
    ReductionProposal,
    ReductionRequest,
    TokenBudgetDecision,
    TokenBudgetPolicy,
    TokenBudgetSnapshot,
    complete_turn_cut_points,
)
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository, ChatLockHandle, ChatState
from llm_chat.recall import (
    COMMAND,
    CONTROL_TOKENS,
    MAX_SEARCHES,
    OFFER_INSTRUCTION,
    REVISE_SELECTION_INSTRUCTION,
    SEARCH_INSTRUCTION,
    SELECT_INSTRUCTION,
    CommandGate,
    RecallArchive,
    RecallExcerpt,
    RecallState,
    RecallSummary,
    answer_recall_block,
    answer_recall_lines,
    parse_query,
    parse_selection,
    turn_texts,
)
from llm_chat.status import ChatStatusBar
from llm_chat.thinking import ThinkingMemory, ThinkingPlanner
from llm_chat.timing import StepTimingLogger
from llm_chat.token_counter import CompletionPrompt, LlamaCppTokenCounter, TokenCounter


class ChatClient(Protocol):
    """Minimal HTTP interface required by ChatSession."""

    def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any: ...

    def post_json(self, path: str, payload: dict[str, Any]) -> Any: ...


EXIT_COMMANDS = {"/exit", "/quit"}
LIST_CHATS_COMMAND = "/chats"
NEW_CHAT_COMMAND = "/newchat"
SWITCH_CHAT_COMMAND = "/switch"
SUMMARIZE_COMMAND = "/summarize"
REGENERATE_LAST_COMMAND = "/"
CHAT_COMPLETION_STOP_SEQUENCES = DEFAULT_STOP_SEQUENCES
MAX_CHAT_CONTINUATION_SEGMENTS = 8
_ROLEPLAY_REPLY_SHAPE = re.compile(
    r"\A[ \t]*Action:[ \t]*\S[^\n]*\n+[ \t]*Response:[ \t]*\S[\s\S]*?\s*\Z"
)
_REPEATED_REPLY_LABEL = re.compile(r"(?im)^\s*(?:Action|Response)\s*:")
_TRAILING_RULE_COMMENTARY = re.compile(
    r"(?im)^\s*(?:(?:Action|Response)\s+(?:rules?|format|structure|requirements?|"
    r"checks?|validation)\b|(?:format|rule|compliance)\s+(?:checks?|verified|followed)\b)"
)
REPAIR_TEMPERATURE = 0.2
PRIVATE_GUIDANCE_PREFIX = "PRIVATE RESPONSE GUIDANCE: "
RECALL_SELECTION_REQUEST = "Recall selection"

MessageSnapshot = tuple[tuple[str, str], ...]


class _ChatContextError(ChatCliError):
    """The required chat context could not be prepared."""


class _RecallAnswerError(ChatCliError):
    """The model emitted a recall command where the CLI needed an answer."""


@dataclass(frozen=True, slots=True)
class _MaintenanceBatch:
    """Background thinking job and the live-state snapshots it may replace."""

    thinking_future: Future[ThinkingMemory] | None
    source_messages: MessageSnapshot
    source_strategy_ledger: tuple[str, ...]
    source_strategy_summary: str


class ChatSession:
    """Manages an interactive chat session."""

    _messages: list[dict[str, str]]
    _archived_messages: list[dict[str, str]]
    _conversation_summary: str
    _summary_source_end_id: int
    _summary_has_unknown_sources: bool
    _strategy_ledger: list[str]
    _strategy_summary: str

    def __init__(
        self,
        assets: RoleplayAssets,
        generation_settings: GenerationSettings,
        client: ChatClient,
        debug_log_path: Path | None = None,
        history_repo: ChatHistoryRepository | None = None,
        chat_id: str | None = None,
        initial_messages: list[dict[str, str]] | None = None,
        initial_summary: str = "",
        chat_lock: ChatLockHandle | None = None,
        context_max_tokens: int | None = None,
        context_reduction_threshold_ratio: float = 1.0,
        context_keep_recent_messages: int = 8,
        slot_id: int | None = None,
        verbose: bool = False,
        token_counter: TokenCounter | None = None,
        thinking_planner: ThinkingPlanner | None = None,
        initial_strategy_ledger: list[str] | None = None,
        initial_strategy_summary: str = "",
        status_bar: ChatStatusBar | None = None,
        context_reduction: ContextReductionStrategy | None = None,
        saved_state: ChatState | None = None,
        recall_archive: RecallArchive | None = None,
        initial_recall: RecallState | None = None,
    ) -> None:
        self._assets = assets
        self._generation_settings = generation_settings
        self._client = client
        self._debug_log_path = debug_log_path
        self._history_repo = history_repo
        self._chat_id = chat_id
        self._chat_lock = chat_lock
        self._recall_archive = recall_archive
        self._superseded_turn: int | None = None
        self._recall_warning_shown = False
        self._recall_summary: RecallSummary | None = None
        state = saved_state or ChatState(
            list(initial_messages or []),
            initial_summary,
            list(initial_strategy_ledger or []),
            initial_strategy_summary,
            summary_has_unknown_sources=bool(initial_summary),
        )
        if initial_recall is not None:
            state = replace(state, recall=initial_recall)
        self._load_state(state)
        self._context_max_tokens = context_max_tokens
        self._context_keep_recent_messages = context_keep_recent_messages
        self._token_counter = token_counter or LlamaCppTokenCounter(
            self._client, enable_thinking=False
        )
        self._token_budget_policy = TokenBudgetPolicy(context_reduction_threshold_ratio)
        self._context_reduction = context_reduction or LegacyContextReduction(self._token_counter)
        self._completion_engine = CompletionEngine(
            self._client,
            self._generation_settings,
            slot_id=slot_id,
            stop_sequences=CHAT_COMPLETION_STOP_SEQUENCES,
        )
        self._verbose = verbose
        self._step_timing = StepTimingLogger(self._debug, enabled=self._verbose)
        self._context_snapshot_index = 0
        self._context_reduction_index = 0
        self._token_count_index = 0
        self._guided_reply_debug_index = 0
        self._message_token_estimate_cache: dict[tuple[str, str], int] = {}
        self._thinking_planner = thinking_planner
        self._last_strategy = ""
        self._status_bar = status_bar or ChatStatusBar()
        self._maintenance_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="llm-chat-maintenance",
        )
        self._maintenance_batch: _MaintenanceBatch | None = None

    def run(self) -> None:
        """Run interactive chat loop."""
        needs_full_render = True
        try:
            self.validate_startup_context_budget()
            if self._recall_archive is not None:
                self._persist_history()
            while True:
                if needs_full_render:
                    self._render()
                    needs_full_render = False
                try:
                    user_input = self._status_bar.read_input(
                        "You> ",
                        on_wait=self._start_background_maintenance,
                    ).strip()
                except EOFError:
                    print()
                    return
                except KeyboardInterrupt:
                    print()
                    return
                except UnicodeDecodeError as error:
                    stdin_encoding = sys.stdin.encoding or "utf-8"
                    raise ChatCliError(
                        (
                            "Failed to decode terminal input as UTF-8-compatible text "
                            f"(stdin encoding: {stdin_encoding})."
                        ),
                        hints=[
                            (
                                "Set your shell locale to UTF-8 "
                                "(for example, export LANG=en_US.UTF-8)."
                            ),
                            "If input is piped, ensure the source emits valid UTF-8 text.",
                            "Try running with PYTHONUTF8=1 to force UTF-8 mode.",
                        ],
                    ) from error

                if not user_input:
                    continue
                if user_input in EXIT_COMMANDS:
                    self._persist_history()
                    return
                if user_input == "/reset":
                    self._discard_background_maintenance()
                    recall = replace(self._recall, pending=[]) if self._recall else None
                    if recall is not None:
                        recall.reset()
                    self._commit_state(ChatState([], "", recall=recall))
                    needs_full_render = True
                    continue
                if user_input == LIST_CHATS_COMMAND:
                    self._print_chats()
                    continue
                if user_input == NEW_CHAT_COMMAND:
                    self._discard_background_maintenance()
                    self._start_new_chat()
                    needs_full_render = True
                    continue
                if user_input.startswith(f"{SWITCH_CHAT_COMMAND} "):
                    self._discard_background_maintenance()
                    chat_id = user_input[len(SWITCH_CHAT_COMMAND) + 1 :].strip()
                    self._switch_chat(chat_id)
                    needs_full_render = True
                    continue
                if user_input == SUMMARIZE_COMMAND:
                    self._discard_background_maintenance()
                    try:
                        self._force_summarize_history()
                    except _ChatContextError as error:
                        print(error.format_for_display(prefix="Summary failed. "), file=sys.stderr)
                        continue
                    needs_full_render = True
                    continue
                if user_input == REGENERATE_LAST_COMMAND:
                    self._discard_background_maintenance()
                    try:
                        self._regenerate_last_reply()
                    except (_ChatContextError, _RecallAnswerError) as error:
                        print(
                            error.format_for_display(prefix="Regeneration failed. "),
                            file=sys.stderr,
                        )
                    continue

                self._finish_background_maintenance(apply=True)
                prior_state = self._chat_state()
                self._messages = [*self._messages, {"role": "user", "content": user_input}]
                self._debug(f"User message: {user_input}")
                print()
                try:
                    assistant_reply = self._request_reply()
                except (_ChatContextError, _RecallAnswerError) as error:
                    self._load_state(prior_state)
                    print(error.format_for_display(prefix="Turn rejected. "), file=sys.stderr)
                    continue
                except ChatCliError:
                    self._load_state(prior_state)
                    raise
                self._messages.append({"role": "assistant", "content": assistant_reply})
                if self._recall is not None:
                    self._recall.record(user_input, assistant_reply)
                if self._last_strategy:
                    self._strategy_ledger.append(self._last_strategy)
                self._persist_or_restore(prior_state)
                self._debug(f"Assistant reply: {assistant_reply}")
                print()
        finally:
            self._shutdown_background_maintenance()
            self._status_bar.clear_all()
            self._release_chat_lock()

    def _start_background_maintenance(self) -> None:
        """Start snapshot-only maintenance while the terminal is accepting input."""
        if self._maintenance_batch is not None:
            return

        source_messages = self._snapshot_messages(self._messages)
        thinking_future: Future[ThinkingMemory] | None = None
        if self._thinking_planner is not None and self._thinking_planner.needs_memory_reduction(
            self._strategy_ledger
        ):
            thinking_future = self._maintenance_executor.submit(
                self._prepare_thinking_compression,
                source_messages,
                tuple(self._strategy_ledger),
                self._strategy_summary,
            )

        if thinking_future is None:
            return
        self._maintenance_batch = _MaintenanceBatch(
            thinking_future=thinking_future,
            source_messages=source_messages,
            source_strategy_ledger=tuple(self._strategy_ledger),
            source_strategy_summary=self._strategy_summary,
        )
        self._debug(f"Background maintenance started: thinking={thinking_future is not None}")

    def _prepare_thinking_compression(
        self,
        source_messages: MessageSnapshot,
        source_ledger: tuple[str, ...],
        source_summary: str,
    ) -> ThinkingMemory:
        """Reduce copied strategy memory on its dedicated llama.cpp slot."""
        planner = self._thinking_planner
        if planner is None:
            raise AssertionError("thinking maintenance requires a planner")
        self._status_bar.update("Thinking> compressing strategy memory in background")
        try:
            return planner.compact_memory(
                system_message=self._assets.combined_system_message,
                messages=self._restore_messages(source_messages),
                strategy_ledger=list(source_ledger),
                strategy_summary=source_summary,
            )
        finally:
            self._status_bar.clear("Thinking")

    def _finish_background_maintenance(self, *, apply: bool) -> None:
        """Join one maintenance batch and optionally commit results on the main thread."""
        batch = self._maintenance_batch
        self._maintenance_batch = None
        if batch is None:
            return

        thinking_result: ThinkingMemory | None = None
        errors: list[Exception] = []
        if batch.thinking_future is not None:
            try:
                thinking_result = batch.thinking_future.result()
            except Exception as error:  # pylint: disable=broad-exception-caught
                errors.append(error)
        self._status_bar.clear("Thinking")

        if errors and apply:
            maintenance_error = errors[0]
            if isinstance(maintenance_error, ChatCliError):
                self._debug(
                    f"Background private-thinking maintenance skipped: {maintenance_error.message}"
                )
                return
            raise ChatCliError(
                f"Background chat maintenance failed: {maintenance_error}",
                hints=[
                    "Retry the same turn; background compression will be prepared again",
                    "Use --disable-thinking if failures originate in private strategy planning",
                    "Enable --verbose and inspect generated chat artifacts for details",
                ],
            ) from maintenance_error
        if not apply:
            self._debug("Background maintenance discarded before a state-changing command")
            return

        current_messages = self._snapshot_messages(self._messages)
        thinking_snapshot_matches = all(
            (
                current_messages == batch.source_messages,
                tuple(self._strategy_ledger) == batch.source_strategy_ledger,
                self._strategy_summary == batch.source_strategy_summary,
            )
        )
        if thinking_result is not None and thinking_snapshot_matches:
            self._strategy_ledger = list(thinking_result.strategy_ledger)
            self._strategy_summary = thinking_result.strategy_summary
            self._debug("Background thinking compression committed")
        elif thinking_result is not None:
            self._debug("Background thinking compression discarded: source snapshot is stale")

    def _discard_background_maintenance(self) -> None:
        """Drain snapshot work without allowing it to affect mutable chat state."""
        self._finish_background_maintenance(apply=False)

    def _shutdown_background_maintenance(self) -> None:
        """Finish workers before workflow code releases their reserved server slots."""
        try:
            self._discard_background_maintenance()
        except Exception as error:  # pylint: disable=broad-exception-caught  # pragma: no cover
            self._debug(f"Background maintenance shutdown ignored error: {error}")
        self._maintenance_executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _snapshot_messages(messages: list[dict[str, str]]) -> MessageSnapshot:
        """Copy role/content state into an immutable, equality-friendly representation."""
        return tuple((message.get("role", ""), message.get("content", "")) for message in messages)

    @staticmethod
    def _restore_messages(snapshot: MessageSnapshot) -> list[dict[str, str]]:
        """Restore request dictionaries from an immutable message snapshot."""
        return [{"role": role, "content": content} for role, content in snapshot]

    def _request_reply(self) -> str:
        """Request a reply and report its recall activity in verbose mode."""
        debug_log_path = self._debug_log_path
        recall = self._recall
        if not self._verbose or debug_log_path is None:
            return self._generate_reply()
        if self._history_repo is None or self._chat_id is None or recall is None:
            return self._generate_reply()
        summary = RecallSummary(
            turn_id=self._superseded_turn or recall.position + 1,
            character=self._assets.character_name,
            chat_id=self._chat_id,
            generation=recall.generation,
        )
        self._recall_summary = summary
        try:
            return self._generate_reply()
        finally:
            self._recall_summary = None
            summary.write(debug_log_path.parent)

    def _recall_unavailable(self) -> str | None:
        if self._recall_archive is None or not self._recall_archive.model_ready:
            return "the embedding model is unavailable"
        if self._recall is None or self._recall.position <= len(self._recall.pending):
            return "there are no indexed earlier turns"
        return None

    def _generate_reply(self) -> str:
        with self._step_timing.step("request_reply.total"):
            system_message = self._assets.combined_system_message
            with self._step_timing.step("request_reply.context_assembly"):
                conversation = self._build_request_messages(system_message)
                unavailable_reason = self._recall_unavailable()
                planned_recall: list[str] | None = None

                def recall_for_strategy(response: str) -> list[str] | None:
                    nonlocal planned_recall
                    planned_recall = self._resolve_strategy_recall(
                        system_message, conversation, response
                    )
                    return planned_recall

                prior_strategy = self._strategy_ledger, self._strategy_summary
                used_thinking = False
                self._last_strategy = ""
                if self._thinking_planner is not None:
                    try:
                        result = self._thinking_planner.plan(
                            system_message=system_message,
                            messages=conversation,
                            strategy_ledger=self._strategy_ledger,
                            strategy_summary=self._strategy_summary,
                            recall=recall_for_strategy if unavailable_reason is None else None,
                        )
                    except ChatCliError as error:
                        # Planning is an optional quality enhancement. A malformed
                        # or length-limited private response must never prevent the
                        # user from receiving the ordinary visible reply.
                        self._debug(f"Private thinking skipped for this turn: {error.message}")
                    else:
                        self._strategy_ledger = list(result.strategy_ledger)
                        self._strategy_summary = result.strategy_summary
                        self._last_strategy = result.strategy
                        used_thinking = True
                    finally:
                        self._status_bar.clear("Thinking")
                history_messages, payload = self._build_generation_payload(
                    system_message, conversation
                )
                if planned_recall:
                    history_messages, payload = self._recall_answer_prompt(
                        system_message, history_messages, payload, planned_recall
                    )
                    if used_thinking and history_messages[-1] != answer_recall_block(
                        planned_recall
                    ):
                        used_thinking = False
                        self._last_strategy = ""
                        history_messages, payload = self._build_generation_payload(
                            system_message, conversation, include_private_guidance=False
                        )
                        history_messages, payload = self._recall_answer_prompt(
                            system_message, history_messages, payload, planned_recall
                        )

            buffered_reply = used_thinking
            reject_recall_commands = False
            reply = ""
            try:
                with self._step_timing.step("request_reply.primary_generation"):
                    try:
                        if (
                            unavailable_reason is None
                            and not used_thinking
                            and planned_recall is None
                        ):
                            (
                                history_messages,
                                reply,
                                finish_reason,
                                reject_recall_commands,
                            ) = self._reply_with_recall(
                                system_message, history_messages, payload, render=not buffered_reply
                            )
                        elif planned_recall is not None:
                            reject_recall_commands = True
                            reply, finish_reason = self._stream_recall_answer(
                                payload, render=not buffered_reply
                            )
                        else:
                            if self._recall_summary is not None and unavailable_reason is not None:
                                self._recall_summary.instruction_status = (
                                    f"Not sent ({unavailable_reason})"
                                )
                            reply, finish_reason = self._stream_reply(
                                payload, render=not buffered_reply
                            )
                    except _RecallAnswerError:
                        # See ADR 0055 for the one ordinary reply attempt.
                        buffered_reply = False
                        reject_recall_commands = True
                        self._strategy_ledger, self._strategy_summary = prior_strategy
                        self._last_strategy = ""
                        history_messages, payload = self._build_generation_payload(
                            system_message, conversation, include_private_guidance=False
                        )
                        reply, finish_reason = self._stream_recall_answer(
                            payload, render=True, request_name="Ordinary reply after recall"
                        )
                reply, finish_reason = self._continue_reply_if_needed(
                    system_message=system_message,
                    history_messages=history_messages,
                    reply=reply,
                    finish_reason=finish_reason,
                    render=not buffered_reply,
                    reject_recall_commands=reject_recall_commands,
                )
            except ChatCliError as error:
                if not buffered_reply:
                    raise
                self._debug(f"Guided reply could not be completed: {error.message}")
                self._write_guided_reply_debug(initial=reply, failure=error.message)
                guided_reply = None
            else:
                guided_reply = (
                    self._ensure_thinking_reply_shape(
                        system_message=system_message,
                        history_messages=history_messages,
                        reply=reply,
                    )
                    if buffered_reply
                    else reply
                )

            if buffered_reply:
                if guided_reply is None:
                    self._debug("Using direct reply without private guidance")
                    self._last_strategy = ""
                    direct_history, direct_payload = self._build_generation_payload(
                        system_message,
                        self._request_messages_with_summary(self._messages),
                        include_private_guidance=False,
                    )
                    recall = [
                        line
                        for message in history_messages
                        for line in answer_recall_lines(message["role"], message["content"])
                    ]
                    if recall:
                        direct_history, direct_payload = self._recall_answer_prompt(
                            system_message, direct_history, direct_payload, recall
                        )
                    stream_direct = self._stream_recall_answer if recall else self._stream_reply
                    reply, finish_reason = stream_direct(direct_payload, render=True)
                    reply, _ = self._continue_reply_if_needed(
                        system_message=system_message,
                        history_messages=direct_history,
                        reply=reply,
                        finish_reason=finish_reason,
                        render=True,
                        reject_recall_commands=bool(recall),
                    )
                else:
                    reply = guided_reply
                    self._print_buffered_reply(reply)

            return reply

    def _recall_payload(
        self, system: str, history: list[dict[str, str]], *, max_tokens: int | None = None
    ) -> dict[str, object]:
        prompt = self._completion_prompt([{"role": "system", "content": system}, *history])
        return self._completion_engine.build_payload(prompt, max_tokens=max_tokens)

    def _recall_capacity(self, payload: dict[str, object]) -> CompletionCapacity | None:
        try:
            return self._completion_capacity(payload)
        except ChatCliError as error:
            self._debug(f"Recall prompt could not be rendered: {error.message}")
            return None

    def _recall_answer_prompt(
        self,
        system: str,
        history: list[dict[str, str]],
        base: dict[str, object],
        recall: list[str],
    ) -> tuple[list[dict[str, str]], dict[str, object]]:
        for size in range(len(recall), 0, -1):
            evidence = [*history, answer_recall_block(recall[:size])]
            trial = self._recall_payload(system, evidence)
            capacity = self._recall_capacity(trial)
            if capacity is None:
                break
            if capacity.output_tokens >= self._recall_reply_reserve(base):
                return evidence, trial
        return history, base

    def _resolve_strategy_recall(
        self, system: str, history: list[dict[str, str]], response: str
    ) -> list[str] | None:
        summary = self._recall_summary
        if summary is not None:
            summary.instruction_status = "Sent (private strategy)"
        command = response.lstrip().partition("\n")[0]
        if not command.startswith(COMMAND):
            return None
        if summary is not None:
            summary.commands.append(("Strategy search command", command))
        return self._select_recalls(
            f"{system}\n\n{SEARCH_INSTRUCTION}",
            history,
            parse_query(command),
            self._recall_reply_reserve(self._recall_payload(system, history)),
            answer_system=system,
        )

    @staticmethod
    def _recall_reply_reserve(payload: dict[str, object]) -> int:
        return min(64, cast(int, payload["max_tokens"]))

    def _reply_with_recall(
        self, system: str, history: list[dict[str, str]], base: dict[str, object], *, render: bool
    ) -> tuple[list[dict[str, str]], str, str | None, bool]:
        recall_system = f"{system}\n\n{SEARCH_INSTRUCTION}"
        offer = [*history, {"role": "system", "content": OFFER_INSTRUCTION}]
        payload = self._recall_payload(recall_system, offer)
        reserve = self._recall_reply_reserve(base)
        capacity = self._recall_capacity(payload)
        if capacity is None or capacity.output_tokens < reserve:
            if self._recall_summary is not None:
                reason = (
                    "the template rejected the prompt" if capacity is None else "context budget"
                )
                self._recall_summary.instruction_status = f"Not sent ({reason})"
            reply, finish = self._stream_reply(base, render=render)
            return history, reply, finish, False

        if self._recall_summary is not None:
            self._recall_summary.instruction_status = "Sent"
        gate = CommandGate()
        reply, finish = self._stream_reply(
            payload,
            render=render,
            request_name="Recall offer",
            capacity=capacity,
            command_gate=gate,
        )
        if gate.command is not True:
            return history, reply, finish, False

        query = parse_query(reply)
        kept = self._select_recalls(recall_system, history, query, reserve, answer_system=system)
        final_history, final_payload = self._recall_answer_prompt(system, history, base, kept)
        reply, finish = self._stream_recall_answer(final_payload, render=render)
        return final_history, reply, finish, True

    def _stream_recall_answer(
        self,
        payload: dict[str, object],
        *,
        render: bool,
        request_name: str = "Recall answer",
        capacity: CompletionCapacity | None = None,
    ) -> tuple[str, str | None]:
        gate = CommandGate()
        reply, finish = self._stream_reply(
            payload, render=render, request_name=request_name, capacity=capacity, command_gate=gate
        )
        if gate.command is True:
            raise _RecallAnswerError(
                "The model returned a recall command when an answer was required",
                hints=[
                    "Retry the turn",
                    "Use a model and chat template that follow recall instructions",
                ],
            )
        return reply, finish

    def _select_recalls(
        self,
        system: str,
        prefix: list[dict[str, str]],
        query: str | None,
        reserve: int,
        *,
        answer_system: str,
    ) -> list[str]:
        kept: dict[int, dict[str, str]] = {}
        retained = set(turn_texts(prefix))
        searched: set[str] = set()
        seen: set[int] = set()
        if self._superseded_turn is not None:
            seen.add(self._superseded_turn)
        for _ in range(MAX_SEARCHES):
            if query is None:
                break
            key = " ".join(query.casefold().split())
            if key in searched:
                break
            searched.add(key)
            candidates = self._find_recalls(query, seen, retained)
            if self._recall_summary is not None:
                self._recall_summary.searches.append((query, candidates))
            possible: dict[int, RecallExcerpt] = {}
            instruction = SELECT_INSTRUCTION
            if kept:
                instruction += f" {REVISE_SELECTION_INSTRUCTION}"
            control = {"role": "user", "content": instruction}
            for candidate in candidates:
                messages = [
                    *prefix,
                    *kept.values(),
                    *(item.message(candidate=True) for item in possible.values()),
                    candidate.message(candidate=True),
                    control,
                ]
                trial = self._recall_payload(system, messages, max_tokens=CONTROL_TOKENS)
                capacity = self._recall_capacity(trial)
                if capacity is None:
                    return []
                if capacity.output_tokens >= CONTROL_TOKENS:
                    possible[candidate.position] = candidate
            if not possible:
                if not kept:
                    break
                control["content"] += ' There are no new candidates. Return "keep": [].'
            seen.update(possible)
            selection_history = [
                *prefix,
                *kept.values(),
                *(item.message(candidate=True) for item in possible.values()),
                control,
            ]
            selection_payload = self._recall_payload(
                system, selection_history, max_tokens=CONTROL_TOKENS
            )
            if not possible:
                capacity = self._recall_capacity(selection_payload)
                if capacity is None:
                    return []
                if capacity.output_tokens < CONTROL_TOKENS:
                    break
            selection_payload["temperature"] = 0.0
            try:
                text, finish = self._stream_reply(
                    selection_payload, render=False, request_name=RECALL_SELECTION_REQUEST
                )
            except ChatCliError as error:
                self._debug(f"Recall selection failed: {error.message}")
                break
            selected = (
                parse_selection(text, possible.keys(), kept.keys()) if finish != "length" else None
            )
            if selected is None:
                self._debug("Recall selection did not match the candidate IDs or format")
                break
            query = selected.query
            self._debug(f"Recall selected turn IDs: {selected.keep}; withdrawn: {selected.drop}")
            for turn_id in selected.drop:
                del kept[turn_id]
            if self._recall_summary is not None:
                self._recall_summary.withdrawn.extend(selected.drop)
            for turn_id in selected.keep:
                message = possible[turn_id].message()
                lines = [item["content"] for item in kept.values()]
                lines.append(message["content"])
                trial = self._recall_payload(answer_system, [*prefix, answer_recall_block(lines)])
                capacity = self._recall_capacity(trial)
                if capacity is None:
                    return []
                if capacity.output_tokens >= reserve:
                    kept[turn_id] = message
        return [message["content"] for message in kept.values()]

    def _find_recalls(
        self, query: str, seen: set[int], retained: set[tuple[str, str]]
    ) -> list[RecallExcerpt]:
        if self._recall_archive is None or self._recall is None:
            return []
        if self._history_repo is None or self._chat_id is None:
            return []
        path = self._history_repo.recall_path(self._assets.character_name, self._chat_id)
        try:
            return self._recall_archive.search(path, self._recall, query, seen, retained=retained)
        except Exception as error:  # pylint: disable=broad-exception-caught
            self._debug(f"Recall search failed: {error}")
            return []

    def _build_generation_payload(
        self,
        system_message: str,
        history_messages: list[dict[str, str]] | None = None,
        *,
        include_private_guidance: bool = True,
    ) -> tuple[list[dict[str, str]], dict[str, object]]:
        """Assemble request messages and generation payload."""
        history_messages = (
            history_messages
            if history_messages is not None
            else self._build_request_messages(system_message)
        )
        if include_private_guidance and self._last_strategy:
            history_messages = [
                *history_messages,
                {"role": "system", "content": PRIVATE_GUIDANCE_PREFIX + self._last_strategy},
            ]
        full_prompt_messages = [{"role": "system", "content": system_message}, *history_messages]
        self._debug_request_history(history_messages)
        payload = self._completion_engine.build_payload(
            self._completion_prompt(full_prompt_messages)
        )
        return history_messages, payload

    @staticmethod
    def _completion_prompt(messages: list[dict[str, str]]) -> CompletionPrompt:
        return CompletionPrompt.from_messages(messages, enable_thinking=False)

    def _debug_request_history(self, history_messages: list[dict[str, str]]) -> None:
        """Write base conversation token estimates to the debug log."""
        if self._debug_log_path is None:
            return
        raw_history_tokens = self._messages_token_cost(self._messages)
        sent_history_tokens = self._messages_token_cost(history_messages)
        compression_ratio = (
            (raw_history_tokens / sent_history_tokens) if sent_history_tokens > 0 else 1.0
        )
        history_token_savings = max(0, raw_history_tokens - sent_history_tokens)
        self._debug(
            "Request history: "
            f"raw_history_tokens={raw_history_tokens}, "
            f"sent_history_tokens={sent_history_tokens}, "
            f"history_token_savings={history_token_savings}, "
            f"compression_ratio={compression_ratio:.2f}"
        )

    def _bound_completion_payload(
        self,
        payload: dict[str, object],
        *,
        request_name: str,
        capacity: CompletionCapacity | None = None,
    ) -> dict[str, object]:
        """Fit a chat completion's final prompt and output into the available context."""
        limit = self._context_max_tokens
        if limit is None and self._debug_log_path is None:
            return payload
        prompt = CompletionPrompt.from_request_fields(payload)
        requested = cast(int, payload["max_tokens"])
        if capacity is None:
            capacity = self._completion_capacity(payload)
        prompt_tokens = capacity.prompt_tokens
        allowed = capacity.output_tokens
        if not capacity.admitted:
            raise ChatCliError(
                f"{request_name} has no output room. "
                f"{prompt_tokens} prompt tokens with a {limit}-token context limit "
                f"({capacity.shortfall} tokens short)",
                hints=[
                    "Increase --context-keep-recent-messages to summarize fewer messages",
                    "Raise --context-max-tokens if the server slot has room",
                ]
                if request_name == "Rolling summary"
                else [
                    "Shorten the input or reduce --context-keep-recent-messages",
                    "Raise --context-max-tokens if the server slot has room",
                    "Shorten the system prompt or character profile",
                ],
            )
        self._debug(
            f"Request envelope: request={request_name}, "
            f"message_count={len(prompt.messages)}, total_prompt_tokens={prompt_tokens}, "
            f"requested_max_tokens={requested}, generation_max_tokens={allowed}, "
            f"estimated_total_tokens={prompt_tokens + allowed}, context_limit={limit}"
        )
        return {**payload, "max_tokens": allowed}

    def _completion_capacity(self, payload: dict[str, object]) -> CompletionCapacity:
        return CompletionAdmission(self._token_counter).evaluate(
            CompletionPrompt.from_request_fields(payload),
            context_limit=self._context_max_tokens,
            requested_output=cast(int, payload["max_tokens"]),
        )

    def _log_token_count(
        self,
        token_count: int,
        full_prompt_messages: list[dict[str, str]],
    ) -> None:
        """Emit verbose token count diagnostics and persist context snapshot."""
        if not self._verbose:
            return
        self._debug(f"Token count: current_token_length={token_count}")
        self._write_token_count_snapshot(token_count, full_prompt_messages)

    def _write_token_count_snapshot(
        self,
        token_count: int,
        full_prompt_messages: list[dict[str, str]],
    ) -> None:
        """Write counted context window and token total to markdown for debugging."""
        if self._debug_log_path is None:
            return

        self._token_count_index += 1
        count_path = self._debug_log_path.parent / f"count-tokens-{self._token_count_index:04d}.md"
        count_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Token Count {self._token_count_index:04d}",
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

    def _continue_reply_if_needed(
        self,
        *,
        system_message: str,
        history_messages: list[dict[str, str]],
        reply: str,
        finish_reason: str | None,
        render: bool = True,
        reject_recall_commands: bool = False,
    ) -> tuple[str, str | None]:
        """Request continuation segments when generation ended due to token limit."""
        # See ADRs 0058 and 0059 for the command gate on answer continuations.
        stream_segment = (
            self._stream_recall_answer if reject_recall_commands else self._stream_reply
        )
        continuation_count = 0
        while finish_reason == "length" and continuation_count < MAX_CHAT_CONTINUATION_SEGMENTS:
            continuation_count += 1
            self._debug(
                "Assistant response hit max_tokens; requesting continuation "
                f"segment {continuation_count}/{MAX_CHAT_CONTINUATION_SEGMENTS}"
            )
            continuation_payload = self._build_continuation_payload(
                system_message=system_message,
                history_messages=history_messages,
                reply_so_far=reply,
            )
            capacity = (
                self._completion_capacity(continuation_payload)
                if self._context_max_tokens is not None
                else None
            )
            if capacity is not None and not capacity.admitted:
                for index, message in enumerate(history_messages):
                    lines = answer_recall_lines(message["role"], message["content"])
                    if not lines:
                        continue
                    while lines and not capacity.admitted:
                        lines.pop()
                        history_messages[index : index + 1] = (
                            [answer_recall_block(lines)] if lines else []
                        )
                        continuation_payload = self._build_continuation_payload(
                            system_message=system_message,
                            history_messages=history_messages,
                            reply_so_far=reply,
                        )
                        capacity = self._completion_capacity(continuation_payload)
                    break
            if capacity is not None and not capacity.admitted:
                # The rolling summary and live turns precede any guidance or repair prompt.
                request_suffix = history_messages[1 + len(self._messages) :]
                recovered = self._recover_continuation(system_message, reply, request_suffix)
                if recovered is not None:
                    recovered_history, continuation_payload, capacity = recovered
                    history_messages[:] = recovered_history
                elif render:
                    print(
                        "Reply is incomplete. The continuation cannot fit in the chat context.",
                        file=sys.stderr,
                    )
                    return reply, finish_reason
            with self._step_timing.step(
                f"request_reply.continuation_generation.{continuation_count}"
            ):
                continuation_reply, finish_reason = stream_segment(
                    continuation_payload,
                    render=render,
                    request_name="Reply continuation",
                    capacity=capacity,
                )
            if not continuation_reply:
                break
            reply = self._append_reply_segment(reply, continuation_reply)
        if finish_reason == "length":
            raise ChatCliError(
                "Assistant response was cut off before completion",
                hints=[
                    "Increase max_tokens in generation_params.json",
                    "Shorten the prompt or reduce --context-keep-recent-messages",
                    "Try the request again if the model is producing unusually long output",
                ],
            )
        return reply, finish_reason

    def _recover_continuation(
        self, system_message: str, reply: str, request_suffix: list[dict[str, str]]
    ) -> tuple[list[dict[str, str]], dict[str, object], CompletionCapacity] | None:
        """Try to fit a continuation by summarizing eligible older messages."""
        if len(self._messages) <= self._context_keep_recent_messages:
            return None

        def continuation(summary: str, recent: list[dict[str, str]]) -> dict[str, object]:
            history = self._request_messages_with_summary(recent, summary_text=summary)
            return self._build_continuation_payload(
                system_message=system_message,
                history_messages=[*history, *request_suffix],
                reply_so_far=reply,
            )

        try:
            proposal = self._propose_history_reduction(
                system_message,
                measure=lambda summary, recent: (
                    self._completion_capacity(continuation(summary, recent)).prompt_tokens
                ),
            )
            if proposal is None:
                return None
            summary, recent = proposal
            self._validate_required_conversation_context(
                system_message=system_message, request_history=recent, summary_text=summary
            )
            payload = continuation(summary, recent)
            capacity = self._completion_capacity(payload)
        except ChatCliError as error:
            self._debug(f"Reply continuation could not reduce context: {error.message}")
            return None
        if not capacity.admitted:
            return None

        history = [
            *self._request_messages_with_summary(recent, summary_text=summary),
            *request_suffix,
        ]
        self._apply_history_reduction(summary, recent)
        return history, payload, capacity

    def _ensure_thinking_reply_shape(
        self,
        *,
        system_message: str,
        history_messages: list[dict[str, str]],
        reply: str,
    ) -> str | None:
        """Repair malformed private-guided output, or request a direct-reply fallback."""
        if self._is_valid_thinking_reply(reply):
            return reply

        self._debug("Guided reply failed format validation; regenerating once")
        repair_history = [
            *history_messages,
            {
                "role": "user",
                "content": (
                    "Return a complete replacement now. Use exactly these two labels, once each: "
                    "Action: <one action on one line> then Response: <in-character prose>. "
                    "Do not add analysis, format notes, rule checks, or other labels."
                ),
            },
        ]
        payload = self._completion_engine.build_payload(
            self._completion_prompt(
                [{"role": "system", "content": system_message}, *repair_history]
            )
        )
        payload["temperature"] = min(self._generation_settings.temperature, REPAIR_TEMPERATURE)
        try:
            repaired, finish_reason = self._stream_reply(payload, render=False)
            repaired, _ = self._continue_reply_if_needed(
                system_message=system_message,
                history_messages=repair_history,
                reply=repaired,
                finish_reason=finish_reason,
                render=False,
            )
        except ChatCliError as error:
            self._debug(f"Guided reply repair could not be completed: {error.message}")
            self._write_guided_reply_debug(initial=reply, failure=error.message)
            return None
        self._write_guided_reply_debug(initial=reply, repaired=repaired)
        if self._is_valid_thinking_reply(repaired):
            return repaired
        self._debug("Guided reply repair failed format validation")
        return None

    @staticmethod
    def _is_valid_thinking_reply(reply: str) -> bool:
        """Check stable reply structure without requiring a particular blank-line layout."""
        normalized = reply.strip()
        if not _ROLEPLAY_REPLY_SHAPE.fullmatch(normalized):
            return False
        response_start = re.search(r"(?im)^\s*Response\s*:\s*", normalized)
        if response_start is None:
            return False
        response = normalized[response_start.end() :]
        return not bool(
            _REPEATED_REPLY_LABEL.search(response) or _TRAILING_RULE_COMMENTARY.search(response)
        )

    def _write_guided_reply_debug(
        self, *, initial: str, repaired: str = "", failure: str = ""
    ) -> None:
        """Persist rejected guided output when verbose diagnostics are enabled."""
        if not self._verbose or self._debug_log_path is None:
            return
        self._guided_reply_debug_index += 1
        artifact_path = (
            self._debug_log_path.parent / f"guided-reply-{self._guided_reply_debug_index:04d}.md"
        )
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(
            "# Rejected Guided Reply\n\n"
            f"## Initial output\n\n{initial}\n\n"
            f"## Repair output\n\n{repaired}\n\n"
            f"## Failure\n\n{failure}\n",
            encoding="utf-8",
        )

    def _print_buffered_reply(self, reply: str) -> None:
        """Render a validated guided reply after buffered generation."""
        print(f"{self._assets.character_name}> {reply}")

    def _build_continuation_payload(
        self,
        *,
        system_message: str,
        history_messages: list[dict[str, str]],
        reply_so_far: str,
    ) -> dict[str, object]:
        """Build follow-up generation payload that asks the model to continue."""
        continuation_prompt = (
            "Continue from exactly where your previous response stopped. Do not repeat prior text."
        )
        continuation_messages = [
            *history_messages,
            {"role": "assistant", "content": reply_so_far},
            {"role": "user", "content": continuation_prompt},
        ]
        return self._completion_engine.build_payload(
            self._completion_prompt(
                [{"role": "system", "content": system_message}, *continuation_messages]
            )
        )

    def _append_reply_segment(self, base: str, segment: str) -> str:
        """Append a continuation segment while avoiding accidental word concatenation."""
        if not base:
            return segment
        if not segment:
            return base
        merged = self._merge_overlap(base, segment)
        if merged is not None:
            return merged
        if base.endswith((" ", "\n")):
            return f"{base}{segment}"
        if segment[0].isspace():
            return f"{base}{segment}"
        if segment[0] in ".,!?;:)]}'\"":
            return f"{base}{segment}"
        return f"{base} {segment}"

    def _merge_overlap(self, base: str, segment: str) -> str | None:
        """Merge continuation text when the model repeats prior output before continuing."""
        segment_lstrip = segment.lstrip()
        if segment_lstrip == base:
            return base
        if segment_lstrip.startswith(base):
            return self._append_reply_segment(base, segment_lstrip[len(base) :])
        if base.endswith(segment):
            return base

        max_overlap = min(len(base), len(segment_lstrip))
        min_overlap = 24
        for overlap in range(max_overlap, min_overlap - 1, -1):
            if base[-overlap:] != segment_lstrip[:overlap]:
                continue
            if not self._is_safe_overlap(base, segment_lstrip, overlap):
                continue
            return f"{base}{segment_lstrip[overlap:]}"
        return None

    @staticmethod
    def _is_safe_overlap(base: str, segment: str, overlap: int) -> bool:
        """Return True when overlap boundaries align with token-like separators."""
        left = len(base) - overlap
        right = overlap
        separators = set(string.whitespace + string.punctuation)

        left_ok = not left or base[left - 1] in separators
        right_ok = right == len(segment) or segment[right] in separators
        return left_ok or right_ok

    def _build_request_messages(self, system_message: str) -> list[dict[str, str]]:
        """Assemble bounded request history so latency does not grow unbounded over long chats."""
        if self._context_max_tokens is None:
            return self._request_messages_with_summary(self._full_history_request_messages())

        snapshot = self._build_token_budget_snapshot(
            system_message=system_message,
            request_history=self._messages,
        )
        if self._debug_log_path is not None:
            self._debug_context_assembly(snapshot)
            self._select_recent_messages_with_debug(system_message)
        decision = self._token_budget_policy.evaluate(snapshot)
        self._log_token_budget_decision(phase="request", snapshot=snapshot, decision=decision)

        if not decision.requires_reduction:
            self._debug("Context assembly: no summarization needed; full history fits in budget")
            return self._validate_required_conversation_context(
                system_message=system_message,
                request_history=self._messages,
            )

        reducible_count = max(0, len(self._messages) - self._context_keep_recent_messages)
        if reducible_count <= 0:
            self._debug(
                "Context assembly: reduction requested by token budget policy "
                "but no older messages are eligible for context reduction"
            )
            return self._validate_required_conversation_context(
                system_message=system_message,
                request_history=self._messages,
            )

        return self._build_request_messages_with_reducer(
            system_message=system_message,
            decision=decision,
        )

    def _full_history_request_messages(self) -> list[dict[str, str]]:
        """Return full history when context window limiting is disabled."""
        self._debug("Context assembly: disabled (context_max_tokens=None), sending full history")
        return list(self._messages)

    def validate_startup_context_budget(self) -> None:
        """Fail fast when required context state cannot fit into configured context budget."""
        if self._context_max_tokens is None:
            return

        keep_count = min(self._context_keep_recent_messages, len(self._messages))
        required_recent_messages = self._messages[-keep_count:] if keep_count else []
        snapshot = self._build_token_budget_snapshot(
            system_message=self._assets.combined_system_message,
            request_history=required_recent_messages,
        )
        decision = self._token_budget_policy.evaluate(snapshot)
        self._log_token_budget_decision(
            phase="startup_preflight",
            snapshot=snapshot,
            decision=decision,
        )

        required_tokens = snapshot.total_tokens
        self._debug(
            "Startup context budget preflight: "
            f"required_tokens={required_tokens}, max_tokens={self._context_max_tokens}, "
            f"required_recent_messages={len(required_recent_messages)}"
        )
        if required_tokens < self._context_max_tokens:
            return

        raise ChatCliError(
            "Required conversation context leaves no output room at startup",
            hints=[
                (
                    "Increase --context-max-tokens to at least "
                    f"{required_tokens + 1} to leave output room "
                    f"(current: {self._context_max_tokens})"
                ),
                (
                    "Or lower --context-keep-recent-messages to retain fewer recent messages "
                    f"(current: {self._context_keep_recent_messages})"
                ),
                "Or shorten roleplay/system_prompt.txt and roleplay/character_profile.txt",
            ],
        )

    def _debug_context_assembly(self, snapshot: TokenBudgetSnapshot) -> None:
        """Report exact prompt size alongside component estimates."""
        self._debug(
            "Context assembly: "
            f"context_max_tokens={snapshot.context_max_tokens}, "
            f"prompt_tokens={snapshot.total_tokens}, "
            f"system_token_estimate={snapshot.system_and_character_tokens}, "
            f"history_messages={len(self._messages)}, "
            f"history_token_estimate={snapshot.history_tokens}, "
            f"keep_recent={self._context_keep_recent_messages}"
        )

    def _build_token_budget_snapshot(
        self,
        *,
        system_message: str,
        request_history: list[dict[str, str]],
    ) -> TokenBudgetSnapshot:
        """Build measured token snapshot consumed by TokenBudgetPolicy."""
        if self._context_max_tokens is None:
            raise ValueError(
                "context_max_tokens must be configured to build token budget snapshots"
            )

        system_and_character_tokens = self._message_token_cost(
            {"role": "system", "content": system_message}
        )
        resolved_summary = self._conversation_summary.strip()
        summary_tokens = (
            self._messages_token_cost(
                self._context_reduction.render_prompt_history(resolved_summary, [])
            )
            if resolved_summary
            else 0
        )
        history_tokens = self._messages_token_cost(request_history)
        prompt_tokens = self._prompt_token_cost(
            system_message,
            self._request_messages_with_summary(request_history),
        )
        return TokenBudgetSnapshot(
            context_max_tokens=self._context_max_tokens,
            system_and_character_tokens=system_and_character_tokens,
            summary_tokens=summary_tokens,
            history_tokens=history_tokens,
            prompt_tokens=prompt_tokens,
        )

    def _log_token_budget_decision(
        self,
        *,
        phase: str,
        snapshot: TokenBudgetSnapshot,
        decision: TokenBudgetDecision,
    ) -> None:
        """Emit policy decision diagnostics in verbose mode."""
        if not self._verbose:
            return
        self._debug(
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

    def _select_recent_messages_with_debug(self, system_message: str) -> None:
        """Select recent messages and log resulting token/budget counters."""
        selected_recent, selected_recent_tokens, remaining_budget, cut_index = (
            self._select_recent_messages(system_message)
        )
        self._debug(
            "Recent-window selection: "
            f"selected_messages={len(selected_recent)}, selected_tokens={selected_recent_tokens}, "
            f"cut_index={cut_index}, remaining_budget={remaining_budget}"
        )

    def _build_request_messages_with_reducer(
        self,
        *,
        system_message: str,
        decision: TokenBudgetDecision,
    ) -> list[dict[str, str]]:
        """Build the rolling summary and retained messages through context reduction."""
        old_message_count = len(self._messages)
        old_summary = self._conversation_summary
        proposal = self._propose_history_reduction(system_message)
        if proposal is None:
            return self._validate_required_conversation_context(
                system_message=system_message, request_history=self._messages
            )
        summary_text, retained_messages = proposal
        required_context_messages = self._validate_required_conversation_context(
            system_message=system_message,
            request_history=retained_messages,
            summary_text=summary_text,
        )
        required_tokens = self._prompt_token_cost(system_message, required_context_messages)
        self._apply_history_reduction(summary_text, retained_messages)
        self._debug(
            "Context reduction applied: "
            f"older_messages={old_message_count - len(retained_messages)}, "
            f"reduced_history_messages={len(retained_messages)}, "
            f"summary_updated={summary_text != old_summary}, summary_included=True, "
            f"threshold_tokens={decision.threshold_tokens}, "
            f"final_tokens={required_tokens}"
        )
        return required_context_messages

    def _propose_history_reduction(
        self,
        system_message: str,
        *,
        measure: Callable[[str, list[dict[str, str]]], int] | None = None,
    ) -> tuple[str, list[dict[str, str]]] | None:
        offset = len(self._archived_messages)
        messages = tuple(
            ReductionMessage(message_id, role, content)
            for message_id, (role, content) in enumerate(
                self._snapshot_messages(self._messages), start=offset + 1
            )
        )
        limit = self._context_max_tokens

        def measure_context(summary: str, recent: list[dict[str, str]]) -> int:
            return self._prompt_token_cost(
                system_message, self._request_messages_with_summary(recent, summary_text=summary)
            )

        measure_request = measure or measure_context

        def original_fits() -> bool:
            return (
                limit is None or measure_request(self._conversation_summary, self._messages) < limit
            )

        def accept(proposal: ReductionProposal) -> bool:
            split = proposal.through_id - offset
            if (
                split not in complete_turn_cut_points(messages, self._context_keep_recent_messages)
                or not proposal.summary.strip()
            ):
                return False
            recent = self._messages[split:]
            tokens = measure_request(proposal.summary, recent)
            return (
                (limit is None or tokens < limit)
                and tokens < measure_request(self._conversation_summary, self._messages)
                and (
                    limit is None
                    or measure is None
                    or measure_context(proposal.summary, recent) < limit
                )
            )

        self._status_bar.update("Context> summarizing older messages")
        try:
            proposal = self._context_reduction.propose(
                ReductionRequest(
                    messages,
                    self._conversation_summary,
                    system_message,
                    self._assets.character_profile,
                    self._context_keep_recent_messages,
                    limit,
                    original_fits,
                    self._summarize_context_with_llm,
                ),
                accept,
            )
        finally:
            self._status_bar.clear("Context")
        if proposal is None:
            return None
        if not proposal.summary.strip():
            raise _ChatContextError(
                "A rolling summary is required but was empty after reduction",
                hints=[
                    "Retry the same request to regenerate the rolling summary",
                    "Increase --context-max-tokens if the server slot has room",
                    "Use --verbose and inspect generated/context-reduction-*.md",
                ],
            )
        return proposal.summary.strip(), self._messages[proposal.through_id - offset :]

    def _apply_history_reduction(self, summary: str, recent: list[dict[str, str]]) -> None:
        count = len(self._messages) - len(recent)
        self._archived_messages = [*self._archived_messages, *self._messages[:count]]
        self._summary_source_end_id = max(self._summary_source_end_id, len(self._archived_messages))
        self._conversation_summary = summary
        self._messages = recent

    def _request_messages_with_summary(
        self, request_history: list[dict[str, str]], *, summary_text: str | None = None
    ) -> list[dict[str, str]]:
        """Inject rolling summary block as the first request message."""
        summary = self._conversation_summary if summary_text is None else summary_text
        return self._context_reduction.render_prompt_history(summary, request_history)

    def _validate_required_conversation_context(
        self,
        *,
        system_message: str,
        request_history: list[dict[str, str]],
        summary_text: str | None = None,
    ) -> list[dict[str, str]]:
        """Check that the required conversation context leaves output room."""
        required_context_messages = self._request_messages_with_summary(
            request_history, summary_text=summary_text
        )
        context_max_tokens = self._context_max_tokens
        if context_max_tokens is None:
            return required_context_messages

        required_tokens = self._prompt_token_cost(system_message, required_context_messages)
        if required_tokens < context_max_tokens:
            return required_context_messages

        self._debug(
            "Required conversation context leaves no output room "
            f"(required_tokens={required_tokens}, max_tokens={context_max_tokens}, "
            f"required_recent_messages={len(request_history)})"
        )
        raise _ChatContextError(
            (
                "Required conversation context leaves no output room "
                "(system prompt, character profile, rolling summary, and recent messages)"
            ),
            hints=[
                (
                    "Increase --context-max-tokens to at least "
                    f"{required_tokens + 1} to leave output room "
                    f"(current: {context_max_tokens})"
                ),
                (
                    "Or lower --context-keep-recent-messages to retain fewer recent messages "
                    f"(current: {self._context_keep_recent_messages})"
                ),
                "Or shorten roleplay/system_prompt.txt and roleplay/character_profile.txt",
            ],
        )

    def _force_summarize_history(self) -> None:
        """Request context reduction independently of the reduction threshold."""
        if not self._messages:
            print("Conversation is empty; nothing to summarize.")
            return

        prior_state = self._chat_state()
        old_message_count = len(self._messages)
        system_message = self._assets.combined_system_message
        proposal = self._propose_history_reduction(system_message)
        if proposal is None:
            if old_message_count <= self._context_keep_recent_messages:
                print("All conversation messages are already within the recent message window.")
            else:
                self._validate_required_conversation_context(
                    system_message=system_message, request_history=self._messages
                )
                print("No context reduction applied.")
            return

        summary_text, retained_messages = proposal
        self._validate_required_conversation_context(
            system_message=system_message,
            request_history=retained_messages,
            summary_text=summary_text,
        )
        self._apply_history_reduction(summary_text, retained_messages)
        self._persist_or_restore(prior_state)
        dropped_messages = max(0, old_message_count - len(retained_messages))
        self._debug(
            "Manual context reduction applied: "
            f"dropped_messages={dropped_messages}, kept_messages={len(retained_messages)}, "
            f"summary_updated={summary_text != prior_state.conversation_summary.strip()}"
        )
        kept = len(retained_messages)
        print(
            "Context reduction applied. Summarized "
            f"{dropped_messages} older message{'s' if dropped_messages != 1 else ''}, "
            f"kept {kept} recent message{'s' if kept != 1 else ''}."
        )

    def _summarize_context_with_llm(self, prompt: str) -> str:
        """Ask the model to update the rolling summary using eligible older messages."""
        completion_prompt = self._completion_prompt(
            [
                {
                    "role": "system",
                    "content": "You are a precise summarizer for roleplay chat transcripts.",
                },
                {"role": "user", "content": prompt},
            ]
        )
        payload = self._completion_engine.build_payload(completion_prompt, stream=False)
        payload["temperature"] = 0.2

        try:
            payload = self._bound_completion_payload(payload, request_name="Rolling summary")
        except ChatCliError as error:
            raise _ChatContextError(error.message, error.hints, error.log_path) from error
        try:
            response = self._client.post_json("/v1/chat/completions", payload)
            choice = response["choices"][0]
            finish_reason = choice.get("finish_reason")
            message = choice.get("message")
            raw_content = message.get("content") if isinstance(message, dict) else None
            content = (
                self._strip_trailing_stop_sequences(raw_content)
                if isinstance(raw_content, str)
                else ""
            )
        # Request and parsing errors signal the reducer to build a local summary.
        except Exception as error:  # pylint: disable=broad-exception-caught
            self._write_context_reduction_debug(
                prompt=prompt,
                llm_result="",
                error_message=str(error),
            )
            self._debug(f"Rolling summary request failed; using fallback summary ({error})")
            return ""

        if finish_reason == "length":
            truncated = _ChatContextError(
                "Rolling summary was cut off before completion",
                hints=[
                    "Try summarizing earlier to leave more output room for the rolling summary",
                    "Check generated/context-reduction-*.md when verbose mode is enabled",
                ],
            )
            self._write_context_reduction_debug(
                prompt=prompt, llm_result=content, error_message=truncated.message
            )
            raise truncated
        self._write_context_reduction_debug(prompt=prompt, llm_result=content)
        if not content:
            self._debug("Rolling summary request returned empty content; using fallback summary")
        return content

    def _write_context_reduction_debug(
        self,
        *,
        prompt: str,
        llm_result: str,
        error_message: str | None = None,
    ) -> None:
        """Write reducer input/output markdown for verbose troubleshooting."""
        if not self._verbose or self._debug_log_path is None:
            return

        self._context_reduction_index += 1
        reduction_path = (
            self._debug_log_path.parent
            / f"context-reduction-{self._context_reduction_index:04d}.md"
        )
        reduction_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Context Reduction {self._context_reduction_index:04d}",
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
            lines.extend(
                [
                    "",
                    "## Error",
                    "",
                    "```",
                    error_message,
                    "```",
                ]
            )

        reduction_path.write_text("\n".join(lines), encoding="utf-8")

    def _select_recent_messages(
        self, system_message: str
    ) -> tuple[list[dict[str, str]], int, int, int]:
        """Select newest messages quickly, then validate exact fit near the budget boundary."""
        if self._context_max_tokens is None:
            selected = list(self._messages)
            used_tokens = self._prompt_token_cost(
                system_message, self._request_messages_with_summary(selected)
            )
            return selected, used_tokens, 0, 0
        if not self._messages:
            used_tokens = self._prompt_token_cost(
                system_message, self._request_messages_with_summary([])
            )
            return [], used_tokens, max(0, self._context_max_tokens - used_tokens), 0

        total_messages = len(self._messages)
        forced_keep = min(self._context_keep_recent_messages, total_messages)
        cutoff = total_messages - forced_keep
        selected = list(self._messages[cutoff:])
        system_tokens = self._message_token_cost({"role": "system", "content": system_message})
        estimated_selected_tokens = system_tokens + self._estimated_messages_token_cost(selected)
        cut_index = cutoff

        while cut_index > 0:
            candidate = self._messages[cut_index - 1]
            candidate_estimated_tokens = (
                estimated_selected_tokens + self._cached_message_token_estimate(candidate)
            )
            if candidate_estimated_tokens > self._context_max_tokens:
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
        return selected, used_tokens, max(0, self._context_max_tokens - used_tokens), cut_index

    def _cached_message_token_estimate(self, message: dict[str, str]) -> int:
        """Return cached per-message token estimate for fast recent-window scans."""
        key = (message.get("role", ""), message.get("content", ""))
        cached = self._message_token_estimate_cache.get(key)
        if cached is not None:
            return cached
        token_count = self._message_token_cost({"role": key[0], "content": key[1]})
        self._message_token_estimate_cache[key] = token_count
        return token_count

    def _estimated_messages_token_cost(self, messages: list[dict[str, str]]) -> int:
        """Estimate message token cost from cached per-message counts."""
        return sum(self._cached_message_token_estimate(message) for message in messages)

    def _refine_recent_window_with_exact_counts(
        self,
        *,
        system_message: str,
        selected: list[dict[str, str]],
        cut_index: int,
        cutoff: int,
    ) -> tuple[list[dict[str, str]], int, int]:
        """Reconcile estimated selection against exact prompt counts near the budget boundary."""
        exact_tokens = self._prompt_token_cost(
            system_message, self._request_messages_with_summary(selected)
        )
        context_max_tokens = self._context_max_tokens
        if context_max_tokens is None:
            return selected, exact_tokens, cut_index

        while exact_tokens >= context_max_tokens and cut_index < cutoff:
            selected = selected[1:]
            cut_index += 1
            exact_tokens = self._prompt_token_cost(
                system_message, self._request_messages_with_summary(selected)
            )

        while cut_index > 0:
            candidate = self._messages[cut_index - 1]
            candidate_selected = [candidate, *selected]
            candidate_tokens = self._prompt_token_cost(
                system_message, self._request_messages_with_summary(candidate_selected)
            )
            if candidate_tokens >= context_max_tokens:
                break
            selected = candidate_selected
            exact_tokens = candidate_tokens
            cut_index -= 1

        return selected, exact_tokens, cut_index

    @staticmethod
    def _debug_preview(text: str, max_chars: int = 80) -> str:
        """Return a compact one-line preview for debug traces."""
        one_line = " ".join(text.split())
        if len(one_line) <= max_chars:
            return one_line
        return f"{one_line[:max_chars]}..."

    def _messages_token_cost(self, messages: list[dict[str, str]]) -> int:
        """Calculate request token cost for a list of role/content messages."""
        if not messages:
            return 0
        return self._token_counter.count_message_tokens(
            messages,
            add_generation_prompt=False,
        )

    def _message_token_cost(self, message: dict[str, str]) -> int:
        """Calculate request token cost for a single chat message."""
        return self._messages_token_cost([message])

    def _prompt_token_cost(
        self,
        system_message: str,
        history_messages: list[dict[str, str]],
    ) -> int:
        """Calculate full prompt tokens exactly as sent to /v1/chat/completions."""
        full_prompt_messages = [{"role": "system", "content": system_message}, *history_messages]
        return self._token_counter.count_completion_tokens(
            self._completion_prompt(full_prompt_messages)
        )

    def _stream_reply(
        self,
        payload: dict[str, object],
        *,
        render: bool = True,
        request_name: str = "Chat completion",
        capacity: CompletionCapacity | None = None,
        command_gate: CommandGate | None = None,
    ) -> tuple[str, str | None]:
        """Stream assistant text and return reply plus finish reason metadata."""
        if self._debug_log_path is not None and capacity is None:
            capacity = self._completion_capacity(payload)
        payload = self._bound_completion_payload(
            payload, request_name=request_name, capacity=capacity
        )
        if self._debug_log_path is not None and capacity is not None:
            messages = [
                {"role": role, "content": content}
                for role, content in CompletionPrompt.from_request_fields(payload).messages
            ]
            self._print_request_context(messages, request_name=request_name)
            self._log_token_count(capacity.prompt_tokens, messages)
        speaker = self._assets.character_name
        chunks: list[str] = []
        chunk_count = 0
        started_output = self._start_output(speaker, render=render and command_gate is None)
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
            ) = self._collect_stream_chunks(
                payload=payload,
                speaker=speaker,
                started_output=started_output,
                render=render,
                command_gate=command_gate,
            )
        except ChatCliError:
            self._status_bar.clear("Reply")
            if started_output and render:
                print()
            raise

        self._status_bar.clear("Reply")

        reply = self._strip_trailing_stop_sequences("".join(chunks))
        finish_reason = self._last_stream_finish_reason()
        if reply:
            if started_output and render:
                print()
            self._log_generation_timing(
                reply=reply,
                stream_started_at=stream_started_at,
                first_chunk_at=first_chunk_at,
                stream_finished_at=time.perf_counter(),
                chunk_count=chunk_count,
                used_fallback=used_fallback,
                fallback_seconds=fallback_seconds,
            )
            self._record_recall_completion(payload, request_name, command_gate, reply)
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

        # Fallback for servers that ignore stream mode and return full JSON body.
        self._debug(f"Reply stream returned no visible text (finish_reason={finish_reason})")
        used_fallback = True
        reply, finish_reason, fallback_seconds = self._fallback_non_stream_reply(payload)

        if reply:
            visible = reply
            if command_gate is not None:
                visible = command_gate.feed(reply) + command_gate.finish()
            if started_output and render:
                print(visible)
            elif render and visible:
                print(f"{speaker}> {visible}")
            self._log_generation_timing(
                reply=reply,
                stream_started_at=stream_started_at,
                first_chunk_at=first_chunk_at,
                stream_finished_at=time.perf_counter(),
                chunk_count=chunk_count,
                used_fallback=used_fallback,
                fallback_seconds=fallback_seconds,
            )
            self._record_recall_completion(payload, request_name, command_gate, reply)
            return reply, finish_reason

        self._debug(f"Non-stream reply returned no visible text (finish_reason={finish_reason})")
        raise ChatCliError(
            "llama-server returned an empty assistant response",
            hints=[
                "Try asking again with a shorter prompt",
                "Check generation_params.json for overly restrictive values",
                "See logs: generated/llama-server.log",
            ],
        )

    def _record_recall_completion(
        self,
        payload: dict[str, object],
        request_name: str,
        command_gate: CommandGate | None,
        reply: str,
    ) -> None:
        summary = self._recall_summary
        if summary is None:
            return
        if request_name == RECALL_SELECTION_REQUEST:
            summary.commands.append(("Selection", reply.strip()))
            return
        if command_gate is not None and command_gate.command:
            summary.commands.append(("Search command", reply.lstrip().partition("\n")[0]))
            return
        recalled = {
            excerpt.message()["content"]: excerpt
            for _, results in summary.searches
            for excerpt in results
        }
        messages = CompletionPrompt.from_request_fields(payload).messages
        summary.answer_contexts.append(
            [
                recalled[line]
                for role, content in messages
                for line in answer_recall_lines(role, content)
                if line in recalled
            ]
        )

    def _start_output(self, speaker: str, *, render: bool) -> bool:
        """Show reply status or print the speaker prefix for non-interactive output."""
        self._status_bar.update(f"Reply> waiting for {speaker}")
        if render and not self._status_bar.enabled:
            print(f"{speaker}> ", end="", flush=True)
            return True
        return False

    def _collect_stream_chunks(
        self,
        *,
        payload: dict[str, object],
        speaker: str,
        started_output: bool,
        render: bool,
        command_gate: CommandGate | None = None,
    ) -> tuple[list[str], int, bool, float | None, int]:
        chunks: list[str] = []
        streamed_delta_count = 0
        first_chunk_at: float | None = None
        pending_delta = ""

        def display(text: str) -> None:
            nonlocal started_output
            if not render or not text:
                return
            if not started_output:
                self._status_bar.clear("Reply")
                print(f"{speaker}> ", end="", flush=True)
                started_output = True
            print(text, end="", flush=True)

        def collect(delta: str) -> None:
            nonlocal first_chunk_at
            if delta:
                if first_chunk_at is None:
                    first_chunk_at = time.perf_counter()
                chunks.append(delta)
                display(delta if command_gate is None else command_gate.feed(delta))

        for delta in self._client.post_json_stream("/v1/chat/completions", payload):
            streamed_delta_count += 1
            delta, pending_delta, stop_seen = self._completion_engine.consume_stop_filtered_delta(
                pending=pending_delta,
                delta=delta,
            )
            collect(delta)
            if stop_seen:
                break
        collect(pending_delta)
        if command_gate is not None:
            display(command_gate.finish())
        return chunks, len(chunks), started_output, first_chunk_at, streamed_delta_count

    def _strip_trailing_stop_sequences(self, text: str) -> str:
        """Remove leaked trailing stop tokens from completed non-stream or buffered text."""
        return self._completion_engine.strip_trailing_stop_sequences(text)

    def _fallback_non_stream_reply(
        self, payload: dict[str, object]
    ) -> tuple[str, str | None, float | None]:
        """Request a non-stream reply and parse OpenAI-compatible response body."""
        return self._completion_engine.fallback_non_stream_reply(payload)

    def _log_generation_timing(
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
        """Emit detailed generation timing metrics for verbose debugging."""
        if not self._verbose:
            return

        health_check_seconds = getattr(self._client, "last_stream_health_check_seconds", None)
        retry_count = getattr(self._client, "last_stream_retry_count", 0)
        total_seconds = max(0.0, stream_finished_at - stream_started_at)
        first_token_seconds = (
            max(0.0, first_chunk_at - stream_started_at) if first_chunk_at is not None else None
        )
        decode_seconds = (
            max(0.0, stream_finished_at - first_chunk_at) if first_chunk_at is not None else None
        )
        # Count tokens from final assembled reply to smooth chunk granularity noise.
        reply_tokens_est = self._token_counter.count_text_tokens(reply) if reply else 0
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

        self._debug(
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

    def _print_request_context(
        self, full_prompt_messages: list[dict[str, str]], *, request_name: str
    ) -> None:
        """Write full request context to a dedicated markdown file when debug logging is enabled."""
        if self._debug_log_path is None:
            return

        self._context_snapshot_index += 1
        context_path = (
            self._debug_log_path.parent / f"context-window-{self._context_snapshot_index:04d}.md"
        )
        context_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# Context Window {self._context_snapshot_index:04d}",
            "",
            "Endpoint: `/v1/chat/completions`",
            "",
            f"Request: {request_name}",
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

    def _last_stream_finish_reason(self) -> str | None:
        """Read finish reason metadata from clients that expose it."""
        return self._completion_engine.last_stream_finish_reason()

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
        print("Commands: /, /reset, /summarize, /chats, /newchat, /switch <chat-id>, /quit")
        print()
        if not (self._archived_messages or self._messages):
            print("Conversation is empty.")
            print()
            return

        for message in (*self._archived_messages, *self._messages):
            speaker = "You" if message["role"] == "user" else self._assets.character_name
            print(f"{speaker}:")
            print(message["content"])
            print()

    def _regenerate_last_reply(self) -> None:
        """Drop the latest assistant message and generate a replacement reply."""
        if not self._messages or self._messages[-1].get("role") != "assistant":
            print("Nothing to regenerate yet. Send a message first.")
            return

        prior_state = self._chat_state()
        self._messages = self._messages[:-1]
        if (
            not self._messages
            and self._archived_messages
            and self._archived_messages[-1]["role"] == "user"
        ):
            self._messages = self._archived_messages[-1:]
            self._archived_messages = self._archived_messages[:-1]
        self._strategy_ledger = list(self._strategy_ledger)
        recall = self._recall
        user = recall.last_user if recall is not None else ""
        if self._messages and self._messages[-1].get("role") == "user":
            user = self._messages[-1]["content"]
        self._superseded_turn = recall.position if recall is not None else None
        if self._thinking_planner is not None and self._strategy_ledger:
            self._strategy_ledger.pop()
        self._debug("Regenerating last assistant reply")
        print()
        try:
            assistant_reply = self._request_reply()
        except ChatCliError:
            self._load_state(prior_state)
            raise
        finally:
            self._superseded_turn = None
        if recall is not None and user:
            recall.record(user, assistant_reply, regenerate=True)
        self._messages.append({"role": "assistant", "content": assistant_reply})
        if self._last_strategy:
            self._strategy_ledger.append(self._last_strategy)
        self._persist_or_restore(prior_state)
        self._debug(f"Assistant reply regenerated: {assistant_reply}")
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
                f" {marker} {chat.chat_id} ({chat.message_count} messages, "
                f"updated {chat.updated_at})"
            )

    def _start_new_chat(self) -> None:
        """Create and switch to a new chat."""
        if self._history_repo is None:
            self._load_state(ChatState([], ""))
            return
        next_chat_id = self._history_repo.create_chat(self._assets.character_name)
        next_lock = self._history_repo.acquire_chat_lock(self._assets.character_name, next_chat_id)
        previous_lock = self._chat_lock
        self._chat_id = next_chat_id
        self._chat_lock = next_lock
        self._load_state(ChatState([], ""))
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
            state = self._history_repo.load_chat_state(self._assets.character_name, chat_id)
        except Exception:
            next_lock.release()
            raise

        previous_lock = self._chat_lock
        self._chat_id = chat_id
        self._chat_lock = next_lock
        self._load_state(state)
        if previous_lock is not None:
            previous_lock.release()
        if self._recall_archive is not None:
            # See ADR 0052 for the lifetime of a cached turn archive table.
            self._recall_archive.invalidate_table()
            self._persist_history()
        print(f"Switched to chat: {chat_id}")

    def _chat_state(self) -> ChatState:
        return ChatState(
            list(self._messages),
            self._conversation_summary,
            list(self._strategy_ledger),
            self._strategy_summary,
            self._archived_messages,
            self._summary_has_unknown_sources,
            self._summary_source_end_id,
            replace(self._recall, pending=list(self._recall.pending)) if self._recall else None,
        )

    def _load_state(self, state: ChatState) -> None:
        self._messages = list(state.messages)
        self._conversation_summary = state.conversation_summary.strip()
        self._strategy_ledger = list(state.strategy_ledger)
        self._strategy_summary = state.strategy_summary.strip()
        self._archived_messages = state.archived_messages
        self._summary_has_unknown_sources = state.summary_has_unknown_sources
        self._summary_source_end_id = state.summary_source_end_id
        self._recall = state.recall
        if self._recall_archive is not None and self._recall is None:
            self._recall = RecallState.backfill([*self._archived_messages, *self._messages])

    def _commit_state(self, state: ChatState) -> None:
        prior_state = self._chat_state()
        self._load_state(state)
        self._persist_or_restore(prior_state)

    def _persist_or_restore(self, prior_state: ChatState) -> None:
        try:
            self._persist_history()
        except ChatCliError:
            self._load_state(prior_state)
            raise

    def _persist_history(self) -> None:
        """Persist current chat transcript if persistence is configured."""
        if self._history_repo is None or self._chat_id is None:
            return
        save_chat = partial(
            self._history_repo.save_chat,
            self._assets.character_name,
            self._chat_id,
            self._messages,
            self._conversation_summary,
            self._strategy_ledger,
            self._strategy_summary,
            archived_messages=self._archived_messages,
            summary_has_unknown_sources=self._summary_has_unknown_sources,
            summary_source_end_id=self._summary_source_end_id,
        )
        state = self._recall
        # See ADR 0084 for committing pending recall updates before indexing.
        save_chat(recall=state)
        if state is None or not (state.pending or state.cleanup):
            return
        if self._recall_archive is None or not self._recall_archive.model_ready:
            return
        path = self._history_repo.recall_path(self._assets.character_name, self._chat_id)
        try:
            self._recall_archive.flush(path, state)
            save_chat(recall=replace(state, pending=[], cleanup=False))
        except Exception as error:  # pylint: disable=broad-exception-caught
            self._debug(f"Recall archive update pending: {error}")
            if not self._recall_warning_shown:
                self._recall_warning_shown = True
                print(
                    "Recall indexing is pending. Check the archive and embedding cache, "
                    "then restart chat. Use --verbose for details.",
                    file=sys.stderr,
                )
            return
        state.pending.clear()
        state.cleanup = False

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
