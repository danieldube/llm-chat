#!/usr/bin/env python3
"""Interactive roleplay CLI backed by a local llama.cpp server."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_MODEL = "bartowski/dolphin-2.9.4-llama3.1-8b-GGUF:Q4_K_M"
DEFAULT_CTX_SIZE = 4096
DEFAULT_THREADS = 4
DEFAULT_THREADS_BATCH = 4
DEFAULT_TIMEOUT_SECONDS = 180.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_SYSTEM_PROMPT_PATH = Path("roleplay/system_prompt.txt")
DEFAULT_CHARACTER_PROFILE_PATH = Path("roleplay/character_profile.txt")
DEFAULT_GENERATION_PARAMS_PATH = Path("roleplay/generation_params.json")
DEFAULT_LOG_PATH = Path("generated/llama-server.log")
EXIT_COMMANDS = {"/exit", "/quit"}


class ChatCliError(RuntimeError):
    """Raised when the CLI cannot complete a required operation.

    Attributes:
        message: Main error message describing what went wrong
        hints: List of actionable suggestions for the user
        log_path: Path to relevant log file if applicable
    """

    def __init__(
        self,
        message: str,
        hints: list[str] | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.message = message
        self.hints = hints or []
        self.log_path = log_path
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Format the error message with hints and log file reference."""
        parts = [self.message]

        if self.hints:
            parts.append("\nSuggestions:")
            for hint in self.hints:
                parts.append(f"  • {hint}")

        if self.log_path:
            parts.append(f"\nCheck the log file: {self.log_path}")

        return "".join(parts)

    @classmethod
    def from_exception(
        cls,
        message: str,
        exception: Exception,
        hints: list[str] | None = None,
        log_path: Path | None = None,
    ) -> "ChatCliError":
        """Create a ChatCliError from another exception, preserving the chain."""
        error = cls(message, hints=hints, log_path=log_path)
        # Re-raise with the original exception as context
        raise error from exception


@dataclass(frozen=True)
class RoleplayAssets:
    system_prompt: str
    character_profile: str

    @property
    def combined_system_message(self) -> str:
        return (
            f"{self.system_prompt.strip()}\n\n"
            "Character profile:\n"
            f"{self.character_profile.strip()}"
        ).strip()

    @property
    def character_name(self) -> str:
        match = re.search(r"^Name:\s*(.+?)\s*$", self.character_profile, re.MULTILINE)
        if match:
            return match.group(1).strip()
        return "Character"


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float
    top_p: float
    min_p: float
    repeat_penalty: float
    presence_penalty: float
    frequency_penalty: float
    max_tokens: int

    @classmethod
    def from_json_file(cls, path: Path) -> "GenerationSettings":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ChatCliError(
                f"Required file not found: {path}",
                hints=[
                    f"Create a generation parameters file at {path}",
                    "Use --generation-params to specify a different path",
                    "See roleplay/generation_params.json for an example",
                ],
            ) from error
        except json.JSONDecodeError as error:
            raise ChatCliError(
                f"Invalid JSON in generation parameter file: {path}\nError: {error.msg} at line {error.lineno}, column {error.colno}",
                hints=[
                    "Check the file for syntax errors (missing commas, quotes, etc.)",
                    "Ensure all keys are properly quoted strings",
                    "Try using a JSON validator tool online",
                ],
            ) from error

        if not isinstance(payload, dict):
            raise ChatCliError(
                "Generation parameter file must contain a JSON object (dict), not a list or primitive",
                hints=[
                    "The top level should be wrapped in curly braces: { ... }",
                    "See roleplay/generation_params.json for correct format",
                ],
            )

        required_keys = (
            "temperature",
            "top_p",
            "min_p",
            "repeat_penalty",
            "presence_penalty",
            "frequency_penalty",
            "max_tokens",
        )
        missing_keys = [key for key in required_keys if key not in payload]
        if missing_keys:
            missing = ", ".join(missing_keys)
            raise ChatCliError(
                f"Missing generation setting(s): {missing}",
                hints=[
                    f"All required keys must be present: {', '.join(required_keys)}",
                    "See roleplay/generation_params.json for an example",
                    "Use --generation-params to specify a different file",
                ],
            )

        max_tokens = int(payload["max_tokens"])
        if max_tokens <= 0:
            raise ChatCliError(
                f"max_tokens must be a positive integer, got {max_tokens}",
                hints=[
                    "Set max_tokens to a value > 0 (e.g., 200, 500, 1000)",
                    "Larger values allow longer responses but increase inference time",
                ],
            )

        return cls(
            temperature=float(payload["temperature"]),
            top_p=float(payload["top_p"]),
            min_p=float(payload["min_p"]),
            repeat_penalty=float(payload["repeat_penalty"]),
            presence_penalty=float(payload["presence_penalty"]),
            frequency_penalty=float(payload["frequency_penalty"]),
            max_tokens=max_tokens,
        )

    def to_request_options(self) -> dict[str, float | int]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True)
class ServerOptions:
    llama_cpp_path: Path
    host: str
    port: int
    model: str
    ctx_size: int
    threads: int
    threads_batch: int
    startup_timeout_seconds: float
    log_path: Path

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def executable_path(self) -> Path:
        return self.llama_cpp_path / "build" / "bin" / "llama-server"


class HttpJsonClient:
    def __init__(self, base_url: str, timeout_seconds: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def get_json(self, path: str) -> Any:
        return self._request_json("GET", path)

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        return self._request_json("POST", path, payload)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        data: bytes | None = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = Request(
            url=f"{self._base_url}{path}",
            headers=headers,
            data=data,
            method=method,
        )

        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except HTTPError as error:
            message = error.read().decode("utf-8", errors="replace")
            hints = [
                "Check the llama-server log file for details",
                f"Verify the request is valid for endpoint {path}",
            ]
            if error.code == 404:
                hints.insert(0, f"Endpoint {path} not found - verify llama-server is the correct version")
            elif error.code >= 500:
                hints.insert(0, "Server error - check log file, may need to restart server")
            raise ChatCliError(
                f"{method} {path} failed with HTTP {error.code}: {message}",
                hints=hints,
            ) from error
        except URLError as error:
            raise ChatCliError(
                f"Cannot reach llama-server at {self._base_url}",
                hints=[
                    f"Check if the server is running (logs at generated/llama-server.log)",
                    f"Verify port acceptance: lsof -i :{self._base_url.split(':')[-1]} or netstat",
                    "Check firewall rules if accessing from another host",
                    "llama-server may still be initializing - wait a moment",
                ],
            ) from error

        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise ChatCliError(
                f"{method} {path} returned invalid JSON (invalid response format)",
                hints=[
                    "Check the llama-server log file for errors",
                    "Server may have crashed or returned an error page instead of JSON",
                    "Try manually visiting http://.../health to check server status",
                ],
            ) from error


class LlamaServerProcess:
    def __init__(
        self,
        server_options: ServerOptions,
        generation_settings: GenerationSettings,
    ) -> None:
        self._server_options = server_options
        self._generation_settings = generation_settings
        self._process: subprocess.Popen[Any] | None = None

    def start(self) -> None:
        executable_path = self._server_options.executable_path
        if not executable_path.exists():
            raise ChatCliError(
                f"llama-server executable not found: {executable_path}",
                hints=[
                    "Verify llama.cpp is cloned and built: git clone https://github.com/ggerganov/llama.cpp",
                    f"Build with: make -C {self._server_options.llama_cpp_path}",
                    f"Or use --llama-cpp-path to specify the correct location",
                    f"Expected path: {executable_path}",
                ],
            )

        self._server_options.log_path.parent.mkdir(parents=True, exist_ok=True)
        command = self._build_command()

        try:
            with self._server_options.log_path.open("w", encoding="utf-8") as log_file:
                self._process = subprocess.Popen(
                    command,
                    cwd=self._server_options.llama_cpp_path,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
        except OSError as error:
            raise ChatCliError(
                f"Failed to start llama-server: {error}",
                hints=[
                    f"Check that {self._server_options.executable_path} is executable: chmod +x",
                    f"Verify working directory exists: {self._server_options.llama_cpp_path}",
                    "Check available system resources (memory, VRAM)",
                    f"See startup log: {self._server_options.log_path}",
                ],
            ) from error

        atexit.register(self.stop)
        try:
            self._wait_until_ready()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        if self._process is None:
            return
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=10)
        self._process = None

    def _build_command(self) -> list[str]:
        generation = self._generation_settings
        options = self._server_options
        return [
            str(options.executable_path),
            "-hf",
            options.model,
            "--host",
            options.host,
            "--port",
            str(options.port),
            "--ctx-size",
            str(options.ctx_size),
            "--threads",
            str(options.threads),
            "--threads-batch",
            str(options.threads_batch),
            "--temp",
            str(generation.temperature),
            "--top-p",
            str(generation.top_p),
            "--min-p",
            str(generation.min_p),
            "--repeat-penalty",
            str(generation.repeat_penalty),
            "--presence-penalty",
            str(generation.presence_penalty),
            "--frequency-penalty",
            str(generation.frequency_penalty),
            "--n-predict",
            str(generation.max_tokens),
        ]

    def _wait_until_ready(self) -> None:
        client = HttpJsonClient(self._server_options.base_url, timeout_seconds=5.0)
        deadline = time.monotonic() + self._server_options.startup_timeout_seconds

        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise ChatCliError(
                    "llama-server exited before becoming ready (crashed during initialization)",
                    hints=[
                        f"Check the startup log for error details: {self._server_options.log_path}",
                        "Common causes: out of memory, unable to download model, corrupted model file",
                        f"Try with a smaller model or more available VRAM/RAM",
                        f"Check disk space for model cache (typically in ~/.cache/huggingface/)",
                    ],
                    log_path=self._server_options.log_path,
                )
            try:
                health = client.get_json("/health")
            except ChatCliError:
                time.sleep(1.0)
                continue

            if health.get("status") == "ok":
                return

            time.sleep(1.0)

        raise ChatCliError(
            f"Timed out after {self._server_options.startup_timeout_seconds}s waiting for llama-server to become ready",
            hints=[
                f"The server is taking longer than expected to initialize",
                f"Check the startup log: {self._server_options.log_path}",
                f"Try increasing --startup-timeout (current: {self._server_options.startup_timeout_seconds}s)",
                "Model download or initialization may still be in progress - wait and retry",
                "Check disk/network access, and available system resources (RAM, VRAM)",
            ],
            log_path=self._server_options.log_path,
        )


class ChatSession:
    def __init__(
        self,
        assets: RoleplayAssets,
        generation_settings: GenerationSettings,
        client: HttpJsonClient,
    ) -> None:
        self._assets = assets
        self._generation_settings = generation_settings
        self._client = client
        self._messages: list[dict[str, str]] = []

    def run(self) -> None:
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
            assistant_reply = self._request_reply()
            self._messages.append({"role": "assistant", "content": assistant_reply})

    def _request_reply(self) -> str:
        payload = {
            "model": "local",
            "stream": False,
            "messages": [
                {"role": "system", "content": self._assets.combined_system_message},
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
                    f"See logs: generated/llama-server.log",
                ],
            ) from error

    def _render(self) -> None:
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


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start a local roleplay chat backed by llama.cpp.")
    parser.add_argument(
        "--llama-cpp-path",
        type=Path,
        default=Path(os.environ.get("LLAMA_CPP_PATH", "~/projects/llama.cpp")).expanduser(),
        help="Path to the local llama.cpp checkout (default: ~/projects/llama.cpp)",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Server host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=positive_int, default=DEFAULT_PORT, help=f"Server port (default: {DEFAULT_PORT})")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model reference passed to llama-server")
    parser.add_argument(
        "--ctx-size",
        type=positive_int,
        default=DEFAULT_CTX_SIZE,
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
        default=DEFAULT_GENERATION_PARAMS_PATH,
        help=f"Path to the generation parameter JSON file (default: {DEFAULT_GENERATION_PARAMS_PATH})",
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
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    verbose = args.verbose
    
    # Verbose startup logging
    def log_step(message: str) -> None:
        if verbose:
            print(f"[*] {message}", file=sys.stderr)
    
    log_step(f"Loading system prompt from {args.system_prompt}")
    assets = load_roleplay_assets(args.system_prompt, args.character_profile)
    
    log_step(f"Loading generation settings from {args.generation_params}")
    generation_settings = GenerationSettings.from_json_file(args.generation_params)
    
    log_step(f"Configuring server: {args.host}:{args.port} with {args.model}")
    server_options = ServerOptions(
        llama_cpp_path=args.llama_cpp_path,
        host=args.host,
        port=args.port,
        model=args.model,
        ctx_size=args.ctx_size,
        threads=args.threads,
        threads_batch=args.threads_batch,
        startup_timeout_seconds=args.startup_timeout,
        log_path=args.log_file,
    )

    log_step(f"Starting llama-server (logging to {args.log_file})")
    if verbose:
        command = [
            str(server_options.executable_path),
            "-hf",
            server_options.model,
            "--host",
            server_options.host,
            "--port",
            str(server_options.port),
        ]
        print(f"[*] Command: {' '.join(command[:5])} ...", file=sys.stderr)
    
    server = LlamaServerProcess(server_options, generation_settings)
    server.start()

    client = HttpJsonClient(server_options.base_url, timeout_seconds=args.request_timeout)
    session = ChatSession(assets, generation_settings, client)

    print(f"llama-server ready at {server_options.base_url}")
    print(f"log file: {server_options.log_path}")
    print(f"character: {assets.character_name}")
    time.sleep(1.0)
    try:
        session.run()
    finally:
        server.stop()
    return 0


def load_roleplay_assets(system_prompt_path: Path, character_profile_path: Path) -> RoleplayAssets:
    return RoleplayAssets(
        system_prompt=read_required_text(system_prompt_path),
        character_profile=read_required_text(character_profile_path),
    )


def read_required_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ChatCliError(
            f"Required file not found: {path}",
            hints=[
                f"Create the file or use appropriate --system-prompt/--character-profile flag",
                f"Example location: roleplay/ directory",
            ],
        ) from error

    if not text.strip():
        raise ChatCliError(
            f"Required file is empty: {path}",
            hints=[
                f"File exists but contains no meaningful content",
                f"Add text content to {path}",
            ],
        )

    return text


def clear_terminal() -> None:
    if sys.stdin.isatty() and sys.stdout.isatty():
        print("\033[2J\033[H", end="")


def entrypoint() -> int:
    try:
        return run()
    except ChatCliError as error:
        # Print formatted error message with hints
        print(f"\nerror: {error.message}", file=sys.stderr)
        if error.hints:
            print("", file=sys.stderr)
            for hint in error.hints:
                print(f"  {hint}", file=sys.stderr)
        if error.log_path:
            print(f"\nFor more details, check: {error.log_path}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n\nInterrupted by user", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"\nerror: Unexpected error: {type(error).__name__}: {error}", file=sys.stderr)
        print("(This is likely a bug. Please report with the traceback above.)", file=sys.stderr)
        import traceback
        if sys.stderr.isatty():  # Only show traceback in interactive mode
            traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(entrypoint())

