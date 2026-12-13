#!/usr/bin/env python3
"""Run an intentionally unbounded, manual end-to-end chat soak test."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from typing import TextIO

DEFAULT_INTERVAL_SECONDS = 5.0
DEFAULT_SERVER_PORT = 8000
DEFAULT_RESPONSE_TIMEOUT_SECONDS = 600.0
DEFAULT_SESSION_LOG_PATH = Path("generated/end-to-end-chat.log")
DEFAULT_CHAT_DEBUG_LOG_PATH = Path("generated/end-to-end-chat-debug.log")
DEFAULT_PROMPTS = (
    "How has your day been so far? Tell me about one small thing you noticed.",
    "What is something you have been thinking about lately?",
    "Describe a place where you feel comfortable and explain why.",
    "Tell me about a book, film, or song you enjoy and what makes it memorable.",
    "What would you like to do next?",
    "Tell me a short story about an ordinary moment that became interesting.",
)


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the real llm-chat CLI indefinitely with generic prompts. Stop it with CTRL+C."
        )
    )
    parser.add_argument(
        "--interval",
        type=_positive_float,
        default=DEFAULT_INTERVAL_SECONDS,
        help=f"Seconds between prompts (default: {DEFAULT_INTERVAL_SECONDS})",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="Prompt to cycle through; may be supplied more than once",
    )
    parser.add_argument(
        "--max-turns",
        type=_positive_int,
        default=None,
        help="Stop successfully after this many turns (default: run until interrupted)",
    )
    parser.add_argument(
        "--response-timeout",
        type=_positive_float,
        default=DEFAULT_RESPONSE_TIMEOUT_SECONDS,
        help=(
            "Seconds to wait for each assistant response before failing "
            f"(default: {DEFAULT_RESPONSE_TIMEOUT_SECONDS})"
        ),
    )
    parser.add_argument(
        "app_args",
        nargs=argparse.REMAINDER,
        help="Arguments for llm-chat after '--' (for example, -- --model my-model)",
    )
    args = parser.parse_args(argv)
    if args.app_args and args.app_args[0] == "--":
        args.app_args.pop(0)
    args.prompts = tuple(args.prompts or DEFAULT_PROMPTS)
    if not args.prompts:
        parser.error("at least one prompt is required")
    return args


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _start_cli(app_args: list[str]) -> subprocess.Popen[str]:
    environment = os.environ.copy()
    source_path = str(_project_root() / "src")
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source_path
        if not existing_pythonpath
        else os.pathsep.join((source_path, existing_pythonpath))
    )
    command = [
        sys.executable,
        "-m",
        "llm_chat",
        "--verbose",
        "--chat-debug-log-file",
        str(DEFAULT_CHAT_DEBUG_LOG_PATH),
        "--port",
        str(DEFAULT_SERVER_PORT),
        *app_args,
        "--chat-id",
        "new",
    ]
    return subprocess.Popen(
        command,
        cwd=_project_root(),
        env=environment,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
        start_new_session=True,
    )


def _write_log_line(log_file: TextIO, log_lock: Lock, line: str) -> None:
    """Append one child-process output line to the session log."""
    with log_lock:
        log_file.write(line)
        log_file.flush()


def _pump_stdout(
    stream: TextIO,
    lines: Queue[str | None],
    log_file: TextIO,
    log_lock: Lock,
) -> None:
    """Copy CLI output into a queue, including its newline-free input prompt."""
    while chunk := stream.read(1):
        _write_log_line(log_file, log_lock, chunk)
        lines.put(chunk)
    lines.put(None)


def _pump_stderr(stream: TextIO, log_file: TextIO, log_lock: Lock) -> None:
    """Preserve CLI errors on the terminal and in the session log."""
    for line in stream:
        _write_log_line(log_file, log_lock, line)
        sys.stderr.write(line)
        sys.stderr.flush()


def _stop_cli(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _wait_for_interval(process: subprocess.Popen[str], interval: float) -> int | None:
    deadline = time.monotonic() + interval
    while True:
        return_code = process.poll()
        if return_code is not None:
            return return_code
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(remaining, 0.25))


def _first_line(text: str) -> str:
    """Return the trimmed first line for a compact turn summary."""
    lines = text.splitlines()
    return (lines[0] if lines else text).strip()


def _read_answer_first_line(
    process: subprocess.Popen[str],
    lines: Queue[str | None],
    assistant_name: str | None,
    response_timeout: float,
) -> tuple[str | None, str | None, bool]:
    """Wait for a completed assistant response and return its first line.

    The CLI prints ``You> `` without a trailing newline.  That prompt marks the
    end of a streamed response, whereas the first ``Character>`` line does not.
    """
    deadline = time.monotonic() + response_timeout
    pending = ""
    response = ""
    collecting_response = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, assistant_name, True
        try:
            output_line = lines.get(timeout=min(remaining, 0.25))
        except Empty:
            if process.poll() is not None:
                return None, assistant_name, False
            continue

        if output_line is None:
            return None, assistant_name, False
        pending += output_line

        if assistant_name is None:
            character_marker = "Character: "
            marker_index = pending.find(character_marker)
            if marker_index >= 0:
                line_end = pending.find("\n", marker_index)
                if line_end >= 0:
                    assistant_name = pending[
                        marker_index + len(character_marker) : line_end
                    ].strip()

        if assistant_name is None:
            continue

        if not collecting_response:
            prefix = f"{assistant_name}> "
            prefix_index = pending.find(prefix)
            if prefix_index < 0:
                continue
            response = pending[prefix_index + len(prefix) :]
            pending = ""
            collecting_response = True
            continue

        response += pending
        pending = ""
        prompt_marker = "\nYou> "
        prompt_index = response.find(prompt_marker)
        if prompt_index >= 0:
            completed_response = response[:prompt_index].strip()
            return _first_line(completed_response), assistant_name, False


def run(argv: list[str] | None = None) -> int:
    """Feed generic prompts to a fresh CLI chat until it exits or is interrupted."""
    args = _parse_args(argv)
    session_log_path = _project_root() / DEFAULT_SESSION_LOG_PATH
    session_log_path.parent.mkdir(parents=True, exist_ok=True)
    session_log = session_log_path.open("w", encoding="utf-8")
    print(f"Full session log: {session_log_path}", file=sys.stderr, flush=True)
    process = _start_cli(args.app_args)
    if process.stdout is None:
        raise RuntimeError("llm-chat stdout was not opened")
    if process.stderr is None:
        raise RuntimeError("llm-chat stderr was not opened")
    output_lines: Queue[str | None] = Queue()
    log_lock = Lock()
    stdout_reader = Thread(
        target=_pump_stdout,
        args=(process.stdout, output_lines, session_log, log_lock),
        daemon=True,
    )
    stderr_reader = Thread(
        target=_pump_stderr,
        args=(process.stderr, session_log, log_lock),
        daemon=True,
    )
    stdout_reader.start()
    stderr_reader.start()
    prompt_index = 0
    assistant_name: str | None = None
    try:
        while True:
            prompt = _first_line(args.prompts[prompt_index % len(args.prompts)])
            prompt_index += 1
            if process.stdin is None:
                raise RuntimeError("llm-chat stdin was not opened")
            process.stdin.write(f"{prompt}\n")
            process.stdin.flush()
            answer, assistant_name, timed_out = _read_answer_first_line(
                process,
                output_lines,
                assistant_name,
                args.response_timeout,
            )
            if answer is None:
                if timed_out:
                    print(
                        f"\nTimed out after {args.response_timeout:g} seconds waiting for turn "
                        f"{prompt_index}; inspect {DEFAULT_SESSION_LOG_PATH}, "
                        f"{DEFAULT_CHAT_DEBUG_LOG_PATH}, and generated/llama-server.log.",
                        file=sys.stderr,
                    )
                    return 1
                return_code = process.poll()
                print(
                    f"\nllm-chat exited unexpectedly with status {return_code}; "
                    "inspect generated/llama-server.log.",
                    file=sys.stderr,
                )
                return return_code if return_code and return_code > 0 else 1
            print(f"Turn {prompt_index} | sent messages: {prompt_index}")
            print(f"  Request: {prompt}")
            print(f"  Answer: {answer}")
            if args.max_turns is not None and prompt_index >= args.max_turns:
                print(f"Completed {prompt_index} soak turns.")
                return 0
            return_code = _wait_for_interval(process, args.interval)
            if return_code is not None:
                print(
                    f"\nllm-chat exited unexpectedly with status {return_code}; "
                    "inspect generated/llama-server.log.",
                    file=sys.stderr,
                )
                return return_code if return_code > 0 else 1
    except (BrokenPipeError, OSError) as error:
        print(f"\nCould not send the next soak prompt: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopping end-to-end chat soak test.")
        return 0
    finally:
        if process.stdin is not None:
            with suppress(OSError):
                process.stdin.close()
        _stop_cli(process)
        stdout_reader.join(timeout=1)
        stderr_reader.join(timeout=1)
        with suppress(OSError):
            session_log.close()


if __name__ == "__main__":
    raise SystemExit(run())
