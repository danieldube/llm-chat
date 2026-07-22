"""Application workflow services for chat and story modes."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from llm_chat.assets import GenerationSettings, RoleplayAssets, StoryAssets
from llm_chat.chat import ChatSession
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository
from llm_chat.memory import MemoryRecord, MemoryRepository
from llm_chat.runtime import LlmRuntime
from llm_chat.server import SlotReservationHandle
from llm_chat.story import StoryGenerator, StoryGeneratorOptions
from llm_chat.timing import StepTimingLogger

BuildRuntime = Callable[..., LlmRuntime]
SleepFn = Callable[[float], None]


@dataclass(frozen=True)
class WorkflowDependencies:
    """Concrete dependencies injected by the CLI composition layer."""

    build_runtime: BuildRuntime
    chat_session_cls: type[ChatSession]
    history_repo_cls: type[ChatHistoryRepository]
    memory_repo_cls: type[MemoryRepository]
    parse_memory_markdown: Callable[[str], list[MemoryRecord]]
    story_generator_cls: type[StoryGenerator]
    sleep: SleepFn


@dataclass(frozen=True)
class WorkflowContext:
    """Shared runtime inputs for workflow services."""

    args: Namespace
    generation_settings: GenerationSettings
    verbose: bool
    step_timing: StepTimingLogger
    log_step: Callable[[str], None]
    debug_log: Callable[[str], None]
    debug_log_path: Path | None


class ChatModeWorkflow:
    """Run the interactive chat-mode application flow."""

    def __init__(self, deps: WorkflowDependencies) -> None:
        self._deps = deps

    def run(self, assets: RoleplayAssets, context: WorkflowContext) -> int:
        args = context.args
        if args.mode != "chat":
            raise ChatCliError(f"ChatModeWorkflow requires chat mode, got {args.mode!r}")

        chat_debug_log_path = context.debug_log_path

        memory_repo: MemoryRepository | None = None
        if args.enable_memory and args.memories.exists():
            with context.step_timing.step("startup.load_memories"):
                context.log_step(f"Loading memories from {args.memories}")
                try:
                    memories_content = args.memories.read_text(encoding="utf-8")
                    memory_records = self._deps.parse_memory_markdown(memories_content)
                    memory_repo = self._deps.memory_repo_cls(
                        args.memory_db_path, verbose=context.verbose
                    )
                    memory_repo.initialize()
                    added_count = memory_repo.insert_new_memories(memory_records)
                    context.log_step(
                        "Memory database ready: "
                        f"{added_count} new memories added ({len(memory_records)} total in file)"
                    )
                except ChatCliError:
                    raise
                except Exception as error:
                    raise ChatCliError(
                        f"Failed to load memories from {args.memories}: {error}",
                        hints=[
                            f"Check that {args.memories} is readable",
                            "Ensure the file is valid UTF-8 encoded text",
                            "Try checking the file for special character encoding issues",
                        ],
                    ) from error
        elif args.enable_memory and context.verbose:
            context.log_step(f"No memories file found at {args.memories} (optional)")
        elif context.verbose:
            context.log_step("Memory feature disabled (use --enable-memory to turn it on)")

        history_repo = self._deps.history_repo_cls(args.chat_history_dir)
        selected_chat_id = args.chat_id
        if args.list_chats:
            return self._list_chats(assets, history_repo)

        selected_chat_id = self._select_chat_id(
            assets=assets,
            history_repo=history_repo,
            selected_chat_id=selected_chat_id,
        )

        chat_lock = history_repo.acquire_chat_lock(assets.character_name, selected_chat_id)
        session: ChatSession | None = None
        runtime: LlmRuntime | None = None
        slot_reservation: SlotReservationHandle | None = None
        try:
            with context.step_timing.step("startup.load_chat_history"):
                chat_state = history_repo.load_chat_state(assets.character_name, selected_chat_id)
                initial_messages = chat_state.messages
                initial_summary = chat_state.conversation_summary

            runtime = self._build_runtime(context)
            slot_reservation = runtime.slot_reservation

            if context.verbose and chat_debug_log_path is not None:
                context.log_step(f"Writing chat/memory debug trace to {chat_debug_log_path}")

            session = self._deps.chat_session_cls(
                assets,
                context.generation_settings,
                runtime.client,
                memory_repo=memory_repo,
                memory_top_k=args.memory_top_k,
                memory_max_tokens=args.memory_max_tokens,
                debug_log_path=chat_debug_log_path,
                history_repo=history_repo,
                chat_id=selected_chat_id,
                initial_messages=initial_messages,
                initial_summary=initial_summary,
                chat_lock=chat_lock,
                context_max_tokens=runtime.context_max_tokens,
                context_reduction_threshold_ratio=args.context_reduction_threshold_ratio,
                context_keep_recent_messages=args.context_keep_recent_messages,
                slot_id=runtime.slot_id,
                verbose=context.verbose,
                token_counter=runtime.token_counter,
            )

            self._print_chat_startup_banner(
                assets=assets,
                selected_chat_id=selected_chat_id,
                runtime=runtime,
                chat_debug_log_path=chat_debug_log_path,
                memory_repo=memory_repo,
            )
            self._deps.sleep(1.0)
            session.run()
            return 0
        finally:
            if slot_reservation is not None:
                slot_reservation.release()
            chat_lock.release()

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

    def _select_chat_id(
        self,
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

    def _list_chats(self, assets: RoleplayAssets, history_repo: ChatHistoryRepository) -> int:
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

    def _print_chat_startup_banner(
        self,
        *,
        assets: RoleplayAssets,
        selected_chat_id: str,
        runtime: LlmRuntime,
        chat_debug_log_path: Path | None,
        memory_repo: MemoryRepository | None,
    ) -> None:
        print(f"llama-server ready at {runtime.server_options.base_url}")
        if runtime.server_status == "reused":
            print("server status: reused existing compatible llama-server")
        else:
            print("server status: started a new llama-server process")
        print(f"log file: {runtime.server_options.log_path}")
        print(f"character: {assets.character_name}")
        print(f"chat: {selected_chat_id}")
        if chat_debug_log_path is not None:
            print(f"chat debug log: {chat_debug_log_path}")
        if runtime.slot_id is not None:
            print(f"slot: {runtime.slot_id}")
        if memory_repo is not None:
            memory_count = memory_repo.count_memories()
            print(f"memories: {memory_count} loaded")


class StoryModeWorkflow:
    """Run the one-shot story generation flow."""

    def __init__(self, deps: WorkflowDependencies) -> None:
        self._deps = deps

    def run(self, story_assets: StoryAssets, context: WorkflowContext) -> int:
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

        runtime = self._deps.build_runtime(
            args,
            context.generation_settings,
            context_max_tokens=args.context_max_tokens,
            slot_lock_dir=args.chat_history_dir / "_slot-locks",
            step_timing=context.step_timing,
            log_step=context.log_step,
            debug_log=context.debug_log,
            verbose=context.verbose,
        )

        generator = self._deps.story_generator_cls(
            story_assets,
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

        if context.verbose:
            print(f"llama-server ready at {runtime.server_options.base_url}")
            print(f"server status: {runtime.server_status} llama-server")
            print(f"log file: {runtime.server_options.log_path}")
            print(f"ctx size: {runtime.ctx_size}")
            if runtime.slot_id is not None:
                print(f"slot: {runtime.slot_id}")
            if context.debug_log_path is not None:
                print(f"story debug log: {context.debug_log_path}")

        try:
            generator.generate()
            return 0
        finally:
            if runtime.slot_reservation is not None:
                runtime.slot_reservation.release()
