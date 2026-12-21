#!/usr/bin/env python3
"""Interactive roleplay CLI backed by a local llama.cpp server."""

# CLI parsing/composition intentionally keeps the complete option vocabulary and
# startup transaction visible in one place; splitting by lint counters would obscure
# argparse relationships and cleanup order.
# pylint: disable=too-complex,too-many-arguments,too-many-branches,too-many-locals
# pylint: disable=too-many-nested-blocks,too-many-statements,duplicate-code

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from llm_chat.assets import GenerationSettings, load_roleplay_assets, load_story_assets
from llm_chat.chat import ChatSession
from llm_chat.errors import ChatCliError
from llm_chat.history import ChatHistoryRepository
from llm_chat.memory import MemoryRepository, parse_memory_markdown
from llm_chat.runtime import LlmRuntime
from llm_chat.server import (
    HttpJsonClient,
    ManagedServerClient,
    ServerOptions,
    SharedLlamaServerGuard,
    SlotReservationHandle,
    discover_loaded_model,
    discover_remote_context_size,
    discover_remote_default_model,
    discover_server_slots,
    reserve_slot_for_session,
    reserve_slots_for_session,
)
from llm_chat.story import (
    DEFAULT_STORY_MAX_CONTINUATIONS,
    DEFAULT_STORY_RESERVED_TOKENS,
    DEFAULT_STORY_TARGET_USAGE_RATIO,
    StoryGenerator,
)
from llm_chat.thinking import MINIMUM_CHAT_THINKING_TOKENS
from llm_chat.timing import StepTimingLogger
from llm_chat.token_counter import LlamaCppTokenCounter
from llm_chat.workflows import (
    ChatModeWorkflow,
    StoryModeWorkflow,
    WorkflowContext,
    WorkflowDependencies,
)

# Default configuration
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_MODEL = "bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:Q4_K_M"
DEFAULT_CTX_SIZE = 4096
DEFAULT_THREADS = 8
DEFAULT_THREADS_BATCH = 6
DEFAULT_TIMEOUT_SECONDS = 360.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_SYSTEM_PROMPT_PATH = Path("roleplay/system_prompt.txt")
DEFAULT_CHARACTER_PROFILE_PATH = Path("roleplay/character_profile.txt")
DEFAULT_GENERATION_PARAMS_PATH = Path("roleplay/generation_params.json")
DEFAULT_MEMORIES_PATH = Path("roleplay/memories.md")
DEFAULT_STORY_SYSTEM_PROMPT_PATH = Path("story/system_prompt.txt")
DEFAULT_STORY_SETTING_PATH = Path("story/setting.md")
DEFAULT_STORY_FACTS_PATH = Path("story/facts.md")
DEFAULT_STORY_GENERATION_PARAMS_PATH = Path("story/generation_params.json")
DEFAULT_MEMORY_DB_PATH = Path("generated/memories.db")
DEFAULT_CHAT_DEBUG_LOG_PATH = Path("generated/chat-debug.log")
DEFAULT_STORY_DEBUG_LOG_PATH = Path("generated/story-debug.log")
DEFAULT_CHAT_HISTORY_DIR = Path("generated/chats")
DEFAULT_LOG_PATH = Path("generated/llama-server.log")
DEFAULT_MEMORY_TOP_K = 5
DEFAULT_MEMORY_MAX_TOKENS = 800
DEFAULT_CONTEXT_MAX_TOKENS = 3500
DEFAULT_CONTEXT_KEEP_RECENT_MESSAGES = 8
DEFAULT_CONTEXT_REDUCTION_THRESHOLD_RATIO = 1.0
DEFAULT_THINKING_PROMPT_PATH = Path("roleplay/thinking_prompt.txt")


class CliHelpFormatter(argparse.HelpFormatter):
    """Keep important option descriptions readable and stable in test runners."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, width=120)


def derive_context_max_tokens(ctx_size: int) -> int:
    """Derive prompt budget from server context window when not explicitly configured."""
    return max(1, (ctx_size * DEFAULT_CONTEXT_MAX_TOKENS) // DEFAULT_CTX_SIZE)


def positive_int(value: str) -> int:
    """Validate positive integer argument."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def positive_float(value: str) -> float:
    """Validate positive float argument."""
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def ratio_float(value: str) -> float:
    """Validate float ratio argument in the (0, 1] range."""
    parsed = float(value)
    if parsed <= 0 or parsed > 1:
        raise argparse.ArgumentTypeError("value must be > 0 and <= 1")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    mode = "chat"
    if raw_args and raw_args[0] in {"chat", "story"}:
        mode = raw_args.pop(0)

    parser = argparse.ArgumentParser(
        description=(
            "Run an interactive roleplay chat or one-shot story generation backed by llama.cpp."
        ),
        formatter_class=CliHelpFormatter,
    )
    parser.add_argument(
        "--llama-cpp-path",
        type=Path,
        default=Path(os.environ.get("LLAMA_CPP_PATH", "~/projects/llama.cpp")).expanduser(),
        help="Path to the local llama.cpp checkout (default: ~/projects/llama.cpp)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Server host (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=positive_int,
        default=DEFAULT_PORT,
        help=f"Server port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model reference passed to llama-server",
    )
    parser.add_argument(
        "--ctx-size",
        type=positive_int,
        default=None,
        help=f"Context size for llama-server (default: {DEFAULT_CTX_SIZE})",
    )
    parser.add_argument(
        "--threads",
        type=positive_int,
        default=DEFAULT_THREADS,
        help=f"Generation threads for llama-server (default: {DEFAULT_THREADS})",
    )
    parser.add_argument(
        "--threads-batch",
        type=positive_int,
        default=DEFAULT_THREADS_BATCH,
        help=f"Batch threads for llama-server (default: {DEFAULT_THREADS_BATCH})",
    )
    parser.add_argument(
        "--startup-timeout",
        type=positive_float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Seconds to wait for llama-server startup (default: {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--request-timeout",
        type=positive_float,
        default=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        help=(
            "Seconds to wait for a chat completion response "
            f"(default: {DEFAULT_REQUEST_TIMEOUT_SECONDS})"
        ),
    )
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=DEFAULT_SYSTEM_PROMPT_PATH,
        help=f"Path to the system prompt file (default: {DEFAULT_SYSTEM_PROMPT_PATH})",
    )
    parser.add_argument(
        "--character-profile",
        type=Path,
        default=DEFAULT_CHARACTER_PROFILE_PATH,
        help=f"Path to the character profile file (default: {DEFAULT_CHARACTER_PROFILE_PATH})",
    )
    parser.add_argument(
        "--generation-params",
        type=Path,
        default=None,
        help=(
            f"Path to the generation settings JSON file "
            f"(default: {DEFAULT_GENERATION_PARAMS_PATH} for chat, "
            f"{DEFAULT_STORY_GENERATION_PARAMS_PATH} for story)"
        ),
    )
    parser.add_argument(
        "--enable-memory",
        action="store_true",
        help=("Enable character fact retrieval from the memories file (default: disabled)"),
    )
    parser.add_argument(
        "--memories",
        type=Path,
        default=DEFAULT_MEMORIES_PATH,
        help=(
            "Path to the character facts file used when --enable-memory is set "
            f"(default: {DEFAULT_MEMORIES_PATH})"
        ),
    )
    parser.add_argument(
        "--memory-db-path",
        type=Path,
        default=DEFAULT_MEMORY_DB_PATH,
        help=f"Path to the character fact index (default: {DEFAULT_MEMORY_DB_PATH})",
    )
    parser.add_argument(
        "--memory-top-k",
        type=positive_int,
        default=DEFAULT_MEMORY_TOP_K,
        help=f"Maximum character facts to retrieve per reply (default: {DEFAULT_MEMORY_TOP_K})",
    )
    parser.add_argument(
        "--memory-max-tokens",
        type=positive_int,
        default=DEFAULT_MEMORY_MAX_TOKENS,
        help=f"Estimated character fact budget in tokens (default: {DEFAULT_MEMORY_MAX_TOKENS})",
    )
    parser.add_argument(
        "--context-max-tokens",
        type=positive_int,
        default=None,
        help=(
            "Chat context limit in tokens for the rendered prompt and generated output. "
            "Default scales with the detected server context window "
            "(or --ctx-size override) "
            f"(base: {DEFAULT_CONTEXT_MAX_TOKENS} at ctx-size {DEFAULT_CTX_SIZE})"
        ),
    )
    parser.add_argument(
        "--context-keep-recent-messages",
        type=positive_int,
        default=DEFAULT_CONTEXT_KEEP_RECENT_MESSAGES,
        help=(
            "Number of recent messages to preserve during context reduction "
            f"(default: {DEFAULT_CONTEXT_KEEP_RECENT_MESSAGES})"
        ),
    )
    parser.add_argument(
        "--context-reduction-threshold-ratio",
        type=ratio_float,
        default=DEFAULT_CONTEXT_REDUCTION_THRESHOLD_RATIO,
        help=(
            "Fraction of the effective chat context limit used as the reduction threshold "
            "(e.g., 3000 * 0.85 = 2550 tokens) "
            f"(default: {DEFAULT_CONTEXT_REDUCTION_THRESHOLD_RATIO})"
        ),
    )
    parser.add_argument(
        "--chat-debug-log-file",
        type=Path,
        default=DEFAULT_CHAT_DEBUG_LOG_PATH,
        help=(
            "Path to the chat and character fact debug log "
            f"(default: {DEFAULT_CHAT_DEBUG_LOG_PATH})"
        ),
    )
    parser.add_argument(
        "--chat-history-dir",
        type=Path,
        default=DEFAULT_CHAT_HISTORY_DIR,
        help=f"Directory for saved chats (default: {DEFAULT_CHAT_HISTORY_DIR})",
    )
    parser.add_argument(
        "--chat-id",
        type=str,
        default="latest",
        help="Open the latest saved chat, create a new chat, or open a specific chat ID",
    )
    parser.add_argument(
        "--list-chats",
        action="store_true",
        help="List saved chats for the current character and exit",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_PATH,
        help=f"Path to the llama-server log file (default: {DEFAULT_LOG_PATH})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output for debugging (shows startup steps and full error details)",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable private thinking and use direct replies",
    )
    parser.add_argument(
        "--thinking-prompt",
        type=Path,
        default=DEFAULT_THINKING_PROMPT_PATH,
        help=f"Path to the private thinking prompt file (default: {DEFAULT_THINKING_PROMPT_PATH})",
    )
    parser.add_argument(
        "--thinking-keep-recent-messages",
        type=positive_int,
        default=DEFAULT_CONTEXT_KEEP_RECENT_MESSAGES,
        help="Number of recent strategy ledger entries to retain",
    )
    parser.add_argument(
        "--thinking-max-tokens",
        type=positive_int,
        default=None,
        help="Output token cap for each private thinking stage attempt, including continuations",
    )
    parser.add_argument(
        "--story-system-prompt",
        type=Path,
        default=DEFAULT_STORY_SYSTEM_PROMPT_PATH,
        help=f"Path to the story system prompt file (default: {DEFAULT_STORY_SYSTEM_PROMPT_PATH})",
    )
    parser.add_argument(
        "--setting",
        type=Path,
        default=DEFAULT_STORY_SETTING_PATH,
        help=f"Story mode setting file (default: {DEFAULT_STORY_SETTING_PATH})",
    )
    parser.add_argument(
        "--facts",
        type=Path,
        default=DEFAULT_STORY_FACTS_PATH,
        help=f"Story facts file (default: {DEFAULT_STORY_FACTS_PATH})",
    )
    parser.add_argument(
        "--story-debug-log-file",
        type=Path,
        default=DEFAULT_STORY_DEBUG_LOG_PATH,
        help=f"Path to story debug log file (default: {DEFAULT_STORY_DEBUG_LOG_PATH})",
    )
    parser.add_argument(
        "--story-reserved-tokens",
        type=positive_int,
        default=DEFAULT_STORY_RESERVED_TOKENS,
        help=(f"Story output reserve in tokens (default: {DEFAULT_STORY_RESERVED_TOKENS})"),
    )
    parser.add_argument(
        "--story-max-tokens",
        type=positive_int,
        default=None,
        help="Requested story budget in tokens (must fit). Default uses all output room",
    )
    parser.add_argument(
        "--story-min-usage-ratio",
        type=ratio_float,
        default=DEFAULT_STORY_TARGET_USAGE_RATIO,
        help=(
            "Story usage target as a fraction of the story budget "
            f"(default: {DEFAULT_STORY_TARGET_USAGE_RATIO})"
        ),
    )
    parser.add_argument(
        "--story-max-continuations",
        type=positive_int,
        default=DEFAULT_STORY_MAX_CONTINUATIONS,
        help=("Maximum story continuations after eligible normal stops (default: unlimited)"),
    )
    args = parser.parse_args(raw_args)
    args.mode = mode
    if args.generation_params is None:
        args.generation_params = (
            DEFAULT_STORY_GENERATION_PARAMS_PATH
            if mode == "story"
            else DEFAULT_GENERATION_PARAMS_PATH
        )
    return args


def _build_llm_runtime(
    args: argparse.Namespace,
    generation_settings: GenerationSettings,
    *,
    context_max_tokens: int | None,
    slot_lock_dir: Path,
    step_timing: StepTimingLogger,
    log_step: Callable[[str], None],
    debug_log: Callable[[str], None],
    verbose: bool,
) -> LlmRuntime:
    """Start/reuse llama-server and return shared runtime resources."""
    with step_timing.step("startup.configure_server"):
        is_remote_host = args.host.startswith("http://") or args.host.startswith("https://")
        model = args.model
        thinking_enabled = args.mode == "chat" and not args.disable_thinking
        per_slot_ctx_size = args.ctx_size if args.ctx_size is not None else DEFAULT_CTX_SIZE
        ctx_size = per_slot_ctx_size * (2 if thinking_enabled and not is_remote_host else 1)

        if args.model is None:
            discovery_options = ServerOptions(
                llama_cpp_path=args.llama_cpp_path,
                host=args.host,
                port=args.port,
                model=DEFAULT_MODEL,
                ctx_size=ctx_size,
                threads=args.threads,
                threads_batch=args.threads_batch,
                startup_timeout_seconds=args.startup_timeout,
                log_path=args.log_file,
            )
            discovery_client = HttpJsonClient(discovery_options.base_url, timeout_seconds=5.0)

            if is_remote_host:
                model = discover_remote_default_model(discovery_client)
                log_step(f"Remote default model selected: {model}")
            else:
                discovered_model = discover_loaded_model(discovery_client)
                if discovered_model is not None:
                    model = discovered_model
                    log_step(f"Using model from running server: {model}")
                else:
                    model = DEFAULT_MODEL
                    log_step(
                        f"No running server model detected; falling back to default model: {model}"
                    )

        if model is None:
            model = DEFAULT_MODEL

        log_step(f"Configuring server: {args.host}:{args.port} with {model}")
        server_options = ServerOptions(
            llama_cpp_path=args.llama_cpp_path,
            host=args.host,
            port=args.port,
            model=model,
            ctx_size=ctx_size,
            threads=args.threads,
            threads_batch=args.threads_batch,
            startup_timeout_seconds=args.startup_timeout,
            log_path=args.log_file,
            parallel_slots=2 if thinking_enabled and not is_remote_host else 1,
        )

    with step_timing.step("startup.ensure_server_running"):
        log_step(f"Ensuring llama-server is available (logging to {args.log_file})")
        if verbose:
            if server_options.is_remote:
                debug_log(
                    "[*] Remote mode: using configured endpoint "
                    f"{server_options.base_url} (no local llama-server launch)"
                )
            else:
                command = [
                    str(server_options.executable_path),
                    "-hf",
                    server_options.model,
                    "--host",
                    server_options.host,
                    "--port",
                    str(server_options.port),
                ]
                debug_log(f"[*] Command: {' '.join(command[:5])} ...")

        server_guard = SharedLlamaServerGuard(server_options, generation_settings)
        server_status = server_guard.ensure_server_running()

    with step_timing.step("startup.create_clients"):
        base_client = HttpJsonClient(server_options.base_url, timeout_seconds=args.request_timeout)

        # Keep local/remote behavior aligned: resolve context window from live server
        # whenever --ctx-size is omitted. In local mode this happens after startup checks,
        # so a missing local process can be started first.
        if args.ctx_size is None:
            detected_ctx_size = discover_remote_context_size(base_client)
            if detected_ctx_size != ctx_size:
                log_step(
                    "Server context window detected: "
                    f"ctx_size={detected_ctx_size} (previous configured ctx_size={ctx_size})"
                )
            else:
                log_step(f"Server context window detected: ctx_size={detected_ctx_size}")
            ctx_size = detected_ctx_size
            # llama.cpp's /props n_ctx is the context available to one server
            # slot.  Keep the thinking slot aligned with a reused server rather
            # than retaining the pre-discovery default.
            per_slot_ctx_size = detected_ctx_size
        elif thinking_enabled and server_status == "reused":
            # A reused server may have been started with a smaller context than --ctx-size.
            # Keep the explicit setting for visible chat and for servers without /props metadata.
            try:
                per_slot_ctx_size = discover_remote_context_size(base_client)
            except ChatCliError as error:
                log_step(
                    f"Using --ctx-size for private thinking because context discovery failed: "
                    f"{error.message}"
                )

        resolved_context_max_tokens = context_max_tokens
        if resolved_context_max_tokens is None:
            resolved_context_max_tokens = derive_context_max_tokens(ctx_size)
            log_step(
                "Context budget set from context window: "
                f"context_max_tokens={resolved_context_max_tokens}, ctx_size={ctx_size}"
            )

        client = ManagedServerClient(base_client, server_guard)
        token_counter = LlamaCppTokenCounter(
            client, enable_thinking=False if args.mode == "chat" else None
        )

    slot_reservation: SlotReservationHandle | None = None
    selected_slot_id: int | None = None
    thinking_reservation: SlotReservationHandle | None = None
    with step_timing.step("startup.select_slot"):
        slot_inventory = discover_server_slots(base_client)
        used_ids = slot_inventory.used_slot_ids
        free_ids = slot_inventory.free_slot_ids
        log_step(
            "Slot inventory: "
            f"slot_support={'supported' if slot_inventory.supported else 'unsupported'}, "
            f"used_slots={len(used_ids)}, free_slots={len(free_ids)}, "
            f"used_ids={used_ids}, free_ids={free_ids}"
        )
        if thinking_enabled and not slot_inventory.supported:
            raise ChatCliError(
                "Private thinking requires llama-server /slots support",
                hints=[
                    "Upgrade llama.cpp",
                    "Start llama-server with two slots",
                    "Use --disable-thinking",
                ],
            )
        if not slot_inventory.supported:
            reason = slot_inventory.reason or "unknown reason"
            log_step(f"llama-server slot pinning unavailable: {reason}")
        elif thinking_enabled:
            dual_reservations = reserve_slots_for_session(slot_inventory, slot_lock_dir, 2)
            slot_reservation = dual_reservations[0]
            thinking_reservation = dual_reservations[1]
            selected_slot_id = slot_reservation.slot_id
        else:
            slot_reservation = reserve_slot_for_session(slot_inventory, slot_lock_dir)
            assert slot_reservation is not None
            selected_slot_id = slot_reservation.slot_id
            log_step(
                "Reserved llama-server slot "
                f"{selected_slot_id} (used={slot_inventory.used_slot_ids}, "
                f"free_before_reservation={slot_inventory.free_slot_ids})"
            )

    return LlmRuntime(
        server_options=server_options,
        server_status=server_status,
        client=client,
        token_counter=token_counter,
        slot_id=selected_slot_id,
        slot_reservation=slot_reservation,
        ctx_size=ctx_size,
        context_max_tokens=resolved_context_max_tokens,
        per_slot_ctx_size=per_slot_ctx_size,
        thinking_slot_id=thinking_reservation.slot_id if thinking_reservation else None,
        thinking_slot_reservation=thinking_reservation,
    )


def _build_workflow_dependencies() -> WorkflowDependencies:
    """Package CLI-owned concrete dependencies for workflow services."""
    return WorkflowDependencies(
        build_runtime=_build_llm_runtime,
        chat_session_cls=ChatSession,
        history_repo_cls=ChatHistoryRepository,
        memory_repo_cls=MemoryRepository,
        parse_memory_markdown=parse_memory_markdown,
        story_generator_cls=StoryGenerator,
        sleep=time.sleep,
    )


def _run_story_mode(
    args: argparse.Namespace,
    *,
    verbose: bool,
    step_timing: StepTimingLogger,
    log_step: Callable[[str], None],
    debug_log: Callable[[str], None],
    debug_log_path: Path | None,
) -> int:
    """Run non-interactive one-shot story generation."""
    if args.setting is None or args.facts is None:
        raise ChatCliError(
            "Story mode requires both --setting and --facts",
            hints=[
                "Provide a setting file: --setting story/setting.md",
                "Provide a facts file: --facts story/facts.md",
                "Use chat mode without the story subcommand for interactive character chats",
            ],
        )

    with step_timing.step("startup.load_story_assets"):
        log_step(f"Loading story setting from {args.setting}")
        log_step(f"Loading story facts from {args.facts}")
        story_assets = load_story_assets(args.setting, args.facts, args.story_system_prompt)

    with step_timing.step("startup.load_generation_settings"):
        log_step(f"Loading generation settings from {args.generation_params}")
        generation_settings = GenerationSettings.from_json_file(args.generation_params)

    workflow = StoryModeWorkflow(_build_workflow_dependencies())
    context = WorkflowContext(
        args=args,
        generation_settings=generation_settings,
        verbose=verbose,
        step_timing=step_timing,
        log_step=log_step,
        debug_log=debug_log,
        debug_log_path=debug_log_path,
    )
    return workflow.run(story_assets, context)


def _run_chat_mode(
    args: argparse.Namespace,
    *,
    verbose: bool,
    step_timing: StepTimingLogger,
    log_step: Callable[[str], None],
    debug_log: Callable[[str], None],
    debug_log_path: Path | None,
) -> int:
    """Run interactive chat mode."""
    with step_timing.step("startup.load_roleplay_assets"):
        log_step(f"Loading system prompt from {args.system_prompt}")
        log_step(f"Loading character profile from {args.character_profile}")
        assets = load_roleplay_assets(args.system_prompt, args.character_profile)

    with step_timing.step("startup.load_generation_settings"):
        log_step(f"Loading generation settings from {args.generation_params}")
        generation_settings = GenerationSettings.from_json_file(args.generation_params)

    workflow = ChatModeWorkflow(_build_workflow_dependencies())
    context = WorkflowContext(
        args=args,
        generation_settings=generation_settings,
        verbose=verbose,
        step_timing=step_timing,
        log_step=log_step,
        debug_log=debug_log,
        debug_log_path=debug_log_path,
    )
    return workflow.run(assets, context)


def run(argv: list[str] | None = None) -> int:
    """Run the CLI application."""
    args = parse_args(argv)
    limit = args.thinking_max_tokens
    planning_enabled = args.mode == "chat" and not args.disable_thinking and not args.list_chats
    if planning_enabled and limit is not None and limit < MINIMUM_CHAT_THINKING_TOKENS:
        raise ChatCliError(
            f"--thinking-max-tokens ({limit}) is too small for private chat planning "
            f"(minimum: {MINIMUM_CHAT_THINKING_TOKENS})",
            hints=[
                f"Set --thinking-max-tokens to at least {MINIMUM_CHAT_THINKING_TOKENS}",
                "Use --disable-thinking to generate direct replies",
            ],
        )
    verbose = args.verbose
    debug_log_path: Path | None = None
    if verbose:
        debug_log_path = (
            args.story_debug_log_file if args.mode == "story" else args.chat_debug_log_file
        )

    if debug_log_path is not None:
        debug_log_path.parent.mkdir(parents=True, exist_ok=True)
        debug_log_path.write_text("", encoding="utf-8")

    def debug_log(message: str) -> None:
        if debug_log_path is None:
            return
        with debug_log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{message}\n")

    step_timing = StepTimingLogger(debug_log, enabled=verbose)

    # Verbose startup logging
    def log_step(message: str) -> None:
        if verbose:
            debug_log(f"[*] {message}")

    if args.mode == "story":
        return _run_story_mode(
            args,
            verbose=verbose,
            step_timing=step_timing,
            log_step=log_step,
            debug_log=debug_log,
            debug_log_path=debug_log_path,
        )
    return _run_chat_mode(
        args,
        verbose=verbose,
        step_timing=step_timing,
        log_step=log_step,
        debug_log=debug_log,
        debug_log_path=debug_log_path,
    )


def entrypoint() -> int:
    """Main entry point for CLI."""

    try:
        return run()
    except ChatCliError as error:
        print(error.format_for_display(prefix="\nerror: "), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n\nInterrupted by user", file=sys.stderr)
        return 1
    # Entrypoint is the process boundary: unexpected exceptions are reported with a
    # traceback while domain failures retain their concise ChatCliError presentation.
    except Exception as error:  # pylint: disable=broad-exception-caught
        print(f"\nerror: Unexpected error: {type(error).__name__}: {error}", file=sys.stderr)
        print("(This is likely a bug. Please report with the traceback above.)", file=sys.stderr)
        if sys.stderr.isatty():  # Only show traceback in interactive mode
            traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(entrypoint())
