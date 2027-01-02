"""Replay a roleplay scenario against both private planners on a running server."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import TextIO

ROOT = Path(__file__).resolve().parents[1]
CASE = (
    "Nessa says the client sent the same demand twice. The stockroom ledger might "
    "prove the date without naming your source. I'm at home. What would you like to do?",
    "The stockroom ledger is missing, and I'd rather you didn't ask me to look for it.",
    "Can we take a break? Tell me about an old comedy you walked out of.",
    "One correction about the case. The ledger was never missing. I checked, and it "
    "only lists the projector repairs. Nessa has offered to share her dated receipt.",
    "The receipt established the date. The client accepted it and withdrew the demand.",
    "What would you like to work on now?",
)


def _capture(stream: TextIO, characters: Queue[tuple[float, str]]) -> None:
    while character := stream.read(1):
        characters.put((time.monotonic(), character))
    characters.put((time.monotonic(), ""))


def _read_turn(
    characters: Queue[tuple[float, str]], timeout: float
) -> tuple[str, float | None, float]:
    deadline = time.monotonic() + timeout
    output = ""
    first = None
    speaker = "Mira Vale> "
    while True:
        try:
            now, character = characters.get(timeout=max(0.0, deadline - time.monotonic()))
        except Empty as error:
            raise RuntimeError(f"Timed out waiting for the CLI: {output[-800:]}") from error
        if not character:
            raise RuntimeError(f"CLI exited early: {output[-800:]}")
        output += character
        if first is None and speaker in output and output.rsplit(speaker, 1)[1].strip():
            first = now
        if output.endswith("\nYou> "):
            return output, first, now


def _metrics(directory: Path) -> dict[str, int]:
    traces = "\n".join(path.read_text(encoding="utf-8") for path in directory.glob("thinking-*.md"))
    debug_log = directory / "chat.log"
    debug = debug_log.read_text(encoding="utf-8") if debug_log.exists() else ""
    completions = {
        request_id: (int(prompt), int(generated) if generated.isdigit() else 0)
        for request_id, prompt, generated in re.findall(
            r"^- Completion (\d+): .*prompt_tokens=(\d+), generated_tokens=(\w+)$",
            traces,
            re.M,
        )
    }
    return {
        "private_completions": len(completions),
        "private_prompt_tokens": sum(prompt for prompt, _ in completions.values()),
        "private_generated_tokens": sum(generated for _, generated in completions.values()),
        "visible_stream_results": debug.count("Generation timing:"),
        "visible_generated_tokens_estimate": sum(
            map(int, re.findall(r"tokens_streamed_est=(\d+)", debug))
        ),
        "guided_repairs": debug.count("Guided reply failed format validation"),
        "direct_fallbacks": debug.count("Using direct reply without private guidance")
        + debug.count("Private thinking skipped for this turn"),
    }


def _run(mode: str, port: int, directory: Path, timeout: float) -> None:
    directory.mkdir()
    history = directory / "chats"
    command = [
        sys.executable,
        "-u",
        "-m",
        "llm_chat",
        "--port",
        str(port),
        "--chat-id",
        "new",
        "--chat-history-dir",
        str(history),
        "--verbose",
        "--chat-debug-log-file",
        str(directory / "chat.log"),
        "--log-file",
        str(directory / "llama-server.log"),
        "--request-timeout",
        str(timeout),
    ]
    if mode == "legacy":
        command.append("--legacy-thinking")
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    characters: Queue[tuple[float, str]] = Queue()
    turns = []
    with (
        (directory / "stderr.log").open("w", encoding="utf-8") as errors,
        subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            encoding="utf-8",
        ) as process,
    ):
        assert process.stdin is not None and process.stdout is not None
        Thread(target=_capture, args=(process.stdout, characters), daemon=True).start()
        try:
            _read_turn(characters, timeout)
            for prompt in CASE:
                started = time.monotonic()
                process.stdin.write(prompt + "\n")
                process.stdin.flush()
                output, first, finished = _read_turn(characters, timeout)
                state_path = next(history.glob("*/*.json"))
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if len(state["messages"]) < 2 or state["messages"][-2]["content"] != prompt:
                    raise RuntimeError(f"Latest user message was not saved: {output}")
                turns.append(
                    {
                        "user": prompt,
                        "reply": state["messages"][-1]["content"],
                        "strategies": state.get("strategies"),
                        "first_visible_seconds": round(first - started, 3) if first else None,
                        "turn_seconds": round(finished - started, 3),
                    }
                )
            process.stdin.write("/quit\n")
            process.stdin.flush()
            if process.wait(timeout=timeout) != 0:
                raise RuntimeError(f"{mode} CLI failed; see {directory}")
        finally:
            if process.poll() is None:
                process.kill()
            report = {"turns": turns, "metrics": _metrics(directory)}
            (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--legacy-first", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    modes = ("legacy", "review") if args.legacy_first else ("review", "legacy")
    for mode in modes:
        _run(mode, args.port, output / mode, args.timeout)
        print(f"Saved {mode} report in {output / mode}", flush=True)


if __name__ == "__main__":
    main()
