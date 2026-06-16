"""Server management: HTTP client and llama.cpp process handling."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from llm_chat.assets import GenerationSettings
from llm_chat.errors import ChatCliError


@dataclass(frozen=True)
class ServerOptions:
    """Configuration for llama-server startup."""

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
    """HTTP client for OpenAI-compatible JSON endpoints."""

    def __init__(self, base_url: str, timeout_seconds: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def get_json(self, path: str) -> Any:
        return self._request_json("GET", path)

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        return self._request_json("POST", path, payload)

    def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
        """Yield streamed text deltas from an SSE chat completion endpoint."""
        data = json.dumps(payload).encode("utf-8")
        request = Request(
            url=f"{self._base_url}{path}",
            headers={
                "Accept": "text/event-stream, application/json",
                "Content-Type": "application/json",
            },
            data=data,
            method="POST",
        )

        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_line = line[5:].strip()
                    if data_line == "[DONE]":
                        return
                    try:
                        event = json.loads(data_line)
                    except json.JSONDecodeError as error:
                        raise ChatCliError(
                            f"{path} stream returned invalid JSON event: {data_line}",
                            hints=[
                                "Check the llama-server log file for stream errors",
                                "Verify llama-server supports OpenAI streaming responses",
                                "Try non-stream mode to compare behavior",
                            ],
                        ) from error

                    try:
                        delta = event["choices"][0]["delta"].get("content")
                    except (KeyError, IndexError, TypeError) as error:
                        raise ChatCliError(
                            f"Unexpected streamed response format from llama-server: {event}",
                            hints=[
                                "Response structure doesn't match OpenAI streaming format",
                                "Check that llama-server is the correct version",
                                "See logs: generated/llama-server.log",
                            ],
                        ) from error

                    if isinstance(delta, str) and delta:
                        yield delta
        except HTTPError as error:
            message = error.read().decode("utf-8", errors="replace")
            raise ChatCliError(
                f"POST {path} streaming request failed with HTTP {error.code}: {message}",
                hints=[
                    "Check the llama-server log file for details",
                    "Verify llama-server supports streaming for this endpoint",
                    "Try reducing generation settings if the model is overloaded",
                ],
            ) from error
        except URLError as error:
            raise ChatCliError(
                f"Cannot reach llama-server at {self._base_url}",
                hints=[
                    "Check if the server is running (logs at generated/llama-server.log)",
                    f"Verify port acceptance: lsof -i :{self._base_url.split(':')[-1]} or netstat",
                    "llama-server may still be initializing - wait a moment",
                ],
            ) from error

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
                hints.insert(
                    0,
                    "Endpoint {path} not found - verify llama-server is the correct version",
                )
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
                    "Check if the server is running (logs at generated/llama-server.log)",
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
    """Manages llama-server subprocess lifecycle."""

    def __init__(
        self,
        server_options: ServerOptions,
        generation_settings: GenerationSettings,
    ) -> None:
        self._server_options = server_options
        self._generation_settings = generation_settings
        self._process: subprocess.Popen[Any] | None = None

    def start(self) -> None:
        """Start llama-server and wait for readiness."""
        executable_path = self._server_options.executable_path
        if not executable_path.exists():
            raise ChatCliError(
                f"llama-server executable not found: {executable_path}",
                hints=[
                    "Verify llama.cpp is cloned and built: git clone https://github.com/ggerganov/llama.cpp",
                    f"Build with: make -C {self._server_options.llama_cpp_path}",
                    "Or use --llama-cpp-path to specify the correct location",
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

        import atexit

        atexit.register(self.stop)
        try:
            self._wait_until_ready()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        """Stop llama-server subprocess."""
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
        """Build llama-server command with options."""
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
        """Poll server health endpoint until ready or timeout."""
        client = HttpJsonClient(self._server_options.base_url, timeout_seconds=5.0)
        deadline = time.monotonic() + self._server_options.startup_timeout_seconds

        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise ChatCliError(
                    "llama-server exited before becoming ready (crashed during initialization)",
                    hints=[
                        f"Check the startup log for error details: {self._server_options.log_path}",
                        "Common causes: out of memory, unable to download model, "
                        "corrupted model file",
                        "Try with a smaller model or more available VRAM/RAM",
                        "Check disk space for model cache (typically in ~/.cache/huggingface/)",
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
            f"Timed out after {self._server_options.startup_timeout_seconds}s "
            "waiting for llama-server to become ready",
            hints=[
                "The server is taking longer than expected to initialize",
                f"Check the startup log: {self._server_options.log_path}",
                f"Try increasing --startup-timeout "
                f"(current: {self._server_options.startup_timeout_seconds}s)",
                "Model download or initialization may still be in progress - wait and retry",
                "Check disk/network access, and available system resources (RAM, VRAM)",
            ],
            log_path=self._server_options.log_path,
        )





