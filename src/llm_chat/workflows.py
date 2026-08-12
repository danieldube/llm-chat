"""Application workflow services for chat and story modes."""

# These dataclasses are explicit dependency/context carriers, and workflow classes expose
# one public entry point by design. Further wrappers would add indirection, not structure.
# pylint: disable=duplicate-code

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, TypeVar

from llm_chat.assets import GenerationSettings, RoleplayAssets, StoryAssets, read_required_text
from llm_chat.chat import ChatSession
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository, ChatLockHandle
from llm_chat.memory import MemoryRecord, MemoryRepository
from llm_chat.runtime import LlmRuntime
from llm_chat.server import SlotReservationHandle
from llm_chat.status import ChatStatusBar
from llm_chat.story import StoryGenerator, StoryGeneratorOptions
from llm_chat.thinking import ThinkingPlanner
from llm_chat.timing import StepTimingLogger

BuildRuntime = Callable[..., LlmRuntime]
SleepFn = Callable[[float], None]
ResultT = TypeVar("ResultT")


def _resolve_thinking_context_max_tokens(
    configured_max_tokens: int | None, per_slot_ctx_size: int
) -> int:
    """Use the slot capacity; each planner request checks its own output room."""
    return configured_max_tokens or max(1, per_slot_ctx_size)


class _ChatBanner(NamedTuple):
    """Values displayed when an interactive chat is ready."""

    assets: RoleplayAssets
    chat_id: str
    runtime: LlmRuntime
    debug_log_path: Path | None
    memory_repo: MemoryRepository | None


class _ChatRequest(NamedTuple):
    """Inputs needed to construct an interactive chat session."""

    assets: RoleplayAssets
    context: WorkflowContext
    history_repo: ChatHistoryRepository
    chat_id: str
    memory_repo: MemoryRepository | None
    chat_lock: ChatLockHandle


class _ChatSessionState(NamedTuple):
    """Resources and session created for interactive chat."""

    session: ChatSession
    assets: RoleplayAssets
    chat_id: str
    runtime: LlmRuntime
    memory_repo: MemoryRepository | None


@dataclass(frozen=True)
class WorkflowDependencies:  # pylint: disable=too-many-instance-attributes
    """Concrete dependencies injected by the CLI composition layer."""

    build_runtime: BuildRuntime
    chat_session_cls: type[ChatSession]
    history_repo_cls: type[ChatHistoryRepository]
    memory_repo_cls: type[MemoryRepository]
    parse_memory_markdown: Callable[[str], list[MemoryRecord]]
    story_generator_cls: type[StoryGenerator]
    sleep: SleepFn


@dataclass(frozen=True)
class WorkflowContext:  # pylint: disable=too-many-instance-attributes
    """Shared runtime inputs for workflow services."""

    args: Namespace
    generation_settings: GenerationSettings
    verbose: bool
    step_timing: StepTimingLogger
    log_step: Callable[[str], None]
    debug_log: Callable[[str], None]
    debug_log_path: Path | None


class ChatModeWorkflow:  # pylint: disable=too-few-public-methods
    """Run the interactive chat-mode application flow."""

    def __init__(self, deps: WorkflowDependencies) -> None:
        self._deps = deps

    def run(  # pylint: disable=too-many-locals
        self, assets: RoleplayAssets, context: WorkflowContext
    ) -> int:
        args = context.args
        if args.mode != "chat":
            raise ChatCliError(f"ChatModeWorkflow requires chat mode, got {args.mode!r}")
        memory_repo = self._load_memories(context)

        history_repo = self._deps.history_repo_cls(args.chat_history_dir)
        if args.list_chats:
            return self._list_chats(assets, history_repo)

        selected_chat_id = self._select_chat_id(
            assets=assets,
            history_repo=history_repo,
            selected_chat_id=args.chat_id,
        )

        chat_lock = history_repo.acquire_chat_lock(assets.character_name, selected_chat_id)
        return self._run_locked_chat(
            _ChatRequest(
                assets,
                context,
                history_repo,
                selected_chat_id,
                memory_repo,
                chat_lock,
            )
        )

    def _run_locked_chat(  # pylint: disable=too-many-locals,too-many-try-statements
        self, request: _ChatRequest
    ) -> int:
        """Run a chat while ensuring both slot reservations and its chat lock are released."""
        chat_lock = request.chat_lock
        runtime: LlmRuntime | None = None
        slot_reservation: SlotReservationHandle | None = None
        thinking_slot_reservation: SlotReservationHandle | None = None
        try:
            state = self._prepare_chat(request)
            runtime = state.runtime
            slot_reservation = runtime.slot_reservation
            thinking_slot_reservation = runtime.thinking_slot_reservation
            self._run_chat_session(state, request.context)
            return 0
        finally:
            if slot_reservation is not None:
                slot_reservation.release()
            if thinking_slot_reservation is not None:
                thinking_slot_reservation.release()
            chat_lock.release()

    def _load_memories(  # pylint: disable=too-complex,too-many-locals
        self, context: WorkflowContext
    ) -> MemoryRepository | None:
        args = context.args
        if not args.enable_memory:
            if context.verbose:
                context.log_step("Memory feature disabled (use --enable-memory to turn it on)")
            return None
        if not args.memories.exists():
            if context.verbose:
                context.log_step(f"No memories file found at {args.memories} (optional)")
            return None
        with context.step_timing.step("startup.load_memories"):
            context.log_step(f"Loading memories from {args.memories}")
            content = self._memory_operation(
                args.memories, lambda: args.memories.read_text(encoding="utf-8")
            )
            records = self._memory_operation(
                args.memories, lambda: self._deps.parse_memory_markdown(content)
            )
            repository = self._memory_operation(
                args.memories,
                lambda: self._deps.memory_repo_cls(args.memory_db_path, verbose=context.verbose),
            )
            self._memory_operation(args.memories, repository.initialize)
            added_count = self._memory_operation(
                args.memories, lambda: repository.insert_new_memories(records)
            )
            context.log_step(
                f"Memory database ready: {added_count} new memories added "
                f"({len(records)} total in file)"
            )
            return repository

    @staticmethod
    def _memory_operation(path: Path, operation: Callable[[], ResultT]) -> ResultT:
        try:
            return operation()
        except ChatCliError:
            raise
        except Exception as error:
            raise ChatCliError(
                f"Failed to load memories from {path}: {error}",
                hints=[
                    f"Check that {path} is readable",
                    "Ensure the file is valid UTF-8 encoded text",
                    "Try checking the file for special character encoding issues",
                ],
            ) from error

    def _prepare_chat(  # pylint: disable=too-many-locals,too-many-statements
        self, request: _ChatRequest
    ) -> _ChatSessionState:
        assets = request.assets
        context = request.context
        history_repo = request.history_repo
        chat_id = request.chat_id
        memory_repo = request.memory_repo
        chat_lock = request.chat_lock
        args = context.args
        with context.step_timing.step("startup.load_chat_history"):
            chat_state = history_repo.load_chat_state(assets.character_name, chat_id)
        runtime = self._build_runtime(context)
        status_bar = ChatStatusBar()
        planner = None
        if not args.disable_thinking:
            if runtime.thinking_slot_id is None:
                raise ChatCliError(
                    "Private thinking requires a dedicated llama-server slot",
                    hints=[
                        "Start llama-server with two slots",
                        "Upgrade llama.cpp for /slots",
                        "Use --disable-thinking",
                    ],
                )
            thinking_prompt = read_required_text(args.thinking_prompt)
            planner = ThinkingPlanner(
                runtime.client,
                context.generation_settings,
                slot_id=runtime.thinking_slot_id,
                prompt=thinking_prompt,
                max_tokens=args.thinking_max_tokens or context.generation_settings.max_tokens,
                # _request() validates every individual request, including each
                # continuation, against this limit.  Reserving all continuation
                # outputs here as well double-counts that space and rejects
                # otherwise valid final planning stages.
                context_max_tokens=_resolve_thinking_context_max_tokens(
                    args.thinking_context_max_tokens, runtime.per_slot_ctx_size
                ),
                keep_recent_messages=args.thinking_keep_recent_messages,
                token_counter=runtime.token_counter,
                verbose=context.verbose,
                debug_dir=context.debug_log_path.parent if context.debug_log_path else None,
                status=status_bar.update,
            )
        if context.verbose and context.debug_log_path is not None:
            context.log_step(f"Writing chat/memory debug trace to {context.debug_log_path}")
        session = self._deps.chat_session_cls(
            assets,
            context.generation_settings,
            runtime.client,
            memory_repo=memory_repo,
            memory_top_k=args.memory_top_k,
            memory_max_tokens=args.memory_max_tokens,
            debug_log_path=context.debug_log_path,
            history_repo=history_repo,
            chat_id=chat_id,
            initial_messages=chat_state.messages,
            initial_summary=chat_state.conversation_summary,
            chat_lock=chat_lock,
            context_max_tokens=runtime.context_max_tokens,
            context_reduction_threshold_ratio=args.context_reduction_threshold_ratio,
            context_keep_recent_messages=args.context_keep_recent_messages,
            slot_id=runtime.slot_id,
            verbose=context.verbose,
            token_counter=runtime.token_counter,
            thinking_planner=planner,
            initial_strategy_ledger=chat_state.strategy_ledger,
            initial_strategy_summary=chat_state.strategy_summary,
            status_bar=status_bar,
        )
        return _ChatSessionState(session, assets, chat_id, runtime, memory_repo)

    def _run_chat_session(self, state: _ChatSessionState, context: WorkflowContext) -> None:
        self._print_chat_startup_banner(
            _ChatBanner(
                state.assets,
                state.chat_id,
                state.runtime,
                context.debug_log_path,
                state.memory_repo,
            )
        )
        self._deps.sleep(1.0)
        state.session.run()

    def _build_runtime(self, context: WorkflowContext) -> LlmRuntime:
        args = context.args
        return self._deps.build_runtime(
            args,
            context.generation_settings,
            context_max_tokens=args.context_max_tokens,
            slot_lock_dir=args.chat_history_dir / "_slot-locks",
            step_timing=context.step_timing,
            log_step=context.log_step,
            debug_log=context.debug_log,
            verbose=context.verbose,
        )

    @staticmethod
    def _select_chat_id(
        *,
        assets: RoleplayAssets,
        history_repo: ChatHistoryRepository,
        selected_chat_id: str,
    ) -> str:
        if selected_chat_id == "latest":
            latest_chat_id = history_repo.latest_chat_id(assets.character_name)
            if latest_chat_id is None:
                latest_chat_id = history_repo.create_chat(assets.character_name)
            selected_chat_id = latest_chat_id
        elif selected_chat_id == "new":
            selected_chat_id = history_repo.create_chat(assets.character_name)
        return selected_chat_id

    @staticmethod
    def _list_chats(assets: RoleplayAssets, history_repo: ChatHistoryRepository) -> int:
        chats = history_repo.list_chats(assets.character_name)
        if not chats:
            print(f"No saved chats for {assets.character_name}.")
            print("Start a chat first to create one.")
        else:
            print(f"Saved chats for {assets.character_name}:")
            for chat in chats:
                print(
                    f"- {chat.chat_id} ({chat.message_count} messages, updated {chat.updated_at})"
                )
        return 0

    @staticmethod
    def _print_chat_startup_banner(banner: _ChatBanner) -> None:
        assets = banner.assets
        runtime = banner.runtime
        print(f"llama-server ready at {runtime.server_options.base_url}")
        if runtime.server_status == "reused":
            print("server status: reused existing compatible llama-server")
        else:
            print("server status: started a new llama-server process")
        print(f"log file: {runtime.server_options.log_path}")
        print(f"character: {assets.character_name}")
        print(f"chat: {banner.chat_id}")
        ChatModeWorkflow._print_chat_optional_details(banner)

    @staticmethod
    def _print_chat_optional_details(banner: _ChatBanner) -> None:
        if banner.debug_log_path is not None:
            print(f"chat debug log: {banner.debug_log_path}")
        if banner.runtime.slot_id is not None:
            print(f"slot: {banner.runtime.slot_id}")
        if banner.memory_repo is not None:
            memory_count = banner.memory_repo.count_memories()
            print(f"memories: {memory_count} loaded")


class StoryModeWorkflow:  # pylint: disable=too-few-public-methods
    """Run the one-shot story generation flow."""

    def __init__(self, deps: WorkflowDependencies) -> None:
        self._deps = deps

    def run(self, story_assets: StoryAssets, context: WorkflowContext) -> int:
        self._validate_story_args(context)
        runtime = self._build_story_runtime(context)
        try:
            return self._generate_story(story_assets, context, runtime)
        finally:
            if runtime.slot_reservation is not None:
                runtime.slot_reservation.release()

    @staticmethod
    def _validate_story_args(context: WorkflowContext) -> None:
        args = context.args
        if args.mode != "story":
            raise ChatCliError(f"StoryModeWorkflow requires story mode, got {args.mode!r}")
        if args.setting is None or args.facts is None:
            raise ChatCliError(
                "Story mode requires both --setting and --facts",
                hints=[
                    "Provide a setting file: --setting story/setting.md",
                    "Provide a facts file: --facts story/facts.md",
                    "Use chat mode without the story subcommand for interactive character chats",
                ],
            )

    def _build_story_runtime(self, context: WorkflowContext) -> LlmRuntime:
        args = context.args
        return self._deps.build_runtime(
            args,
            context.generation_settings,
            context_max_tokens=args.context_max_tokens,
            slot_lock_dir=args.chat_history_dir / "_slot-locks",
            step_timing=context.step_timing,
            log_step=context.log_step,
            debug_log=context.debug_log,
            verbose=context.verbose,
        )

    def _generate_story(
        self, assets: StoryAssets, context: WorkflowContext, runtime: LlmRuntime
    ) -> int:
        args = context.args
        generator = self._deps.story_generator_cls(
            assets,
            context.generation_settings,
            runtime.client,
            runtime.token_counter,
            options=StoryGeneratorOptions(
                ctx_size=runtime.ctx_size,
                reserved_tokens=args.story_reserved_tokens,
                max_tokens_override=args.story_max_tokens,
                target_usage_ratio=args.story_min_usage_ratio,
                max_continuations=args.story_max_continuations,
                slot_id=runtime.slot_id,
                verbose=context.verbose,
                debug_log_path=context.debug_log_path,
            ),
        )
        self._print_story_startup(runtime, context)
        generator.generate()
        return 0

    @staticmethod
    def _print_story_startup(runtime: LlmRuntime, context: WorkflowContext) -> None:
        if not context.verbose:
            return
        print(f"llama-server ready at {runtime.server_options.base_url}")
        print(f"server status: {runtime.server_status} llama-server")
        print(f"log file: {runtime.server_options.log_path}")
        print(f"ctx size: {runtime.ctx_size}")
        if runtime.slot_id is not None:
            print(f"slot: {runtime.slot_id}")
        if context.debug_log_path is not None:
            print(f"story debug log: {context.debug_log_path}")
