"""Server management: HTTP client and llama.cpp process handling."""

# This module implements protocol parsing and lifecycle state machines. Their branches
# correspond to distinct wire/process states; counter-driven extraction would scatter
# retry, lock, and cleanup invariants without reducing domain complexity.
# pylint: disable=too-complex,too-many-branches,too-many-instance-attributes,too-many-lines
# pylint: disable=too-many-locals,too-many-nested-blocks,too-many-public-methods
# pylint: disable=too-many-return-statements,too-many-statements,too-many-try-statements
# pylint: disable=duplicate-code

from __future__ import annotations

import atexit
import fcntl
import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.client import IncompleteRead
from pathlib import Path
from typing import IO, Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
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
    parallel_slots: int = 1

    @property
    def base_url(self) -> str:
        if self.is_remote:
            return _normalize_remote_base_url(self.host)
        return f"http://{self.host}:{self.port}"

    @property
    def is_remote(self) -> bool:
        return self.host.startswith("http://") or self.host.startswith("https://")

    @property
    def executable_path(self) -> Path:
        return self.llama_cpp_path / "build" / "bin" / "llama-server"


@dataclass(frozen=True)
class SlotInfo:
    """One llama-server slot plus current usage state."""

    slot_id: int
    in_use: bool


@dataclass(frozen=True)
class SlotInventory:
    """Runtime slot inventory reported by llama-server."""

    supported: bool
    slots: list[SlotInfo]
    reason: str | None = None

    @property
    def used_slot_ids(self) -> list[int]:
        return sorted(slot.slot_id for slot in self.slots if slot.in_use)

    @property
    def free_slot_ids(self) -> list[int]:
        return sorted(slot.slot_id for slot in self.slots if not slot.in_use)


@dataclass
class SlotReservationHandle:
    """Represents a held local lock for one selected llama-server slot."""

    slot_id: int
    lock_path: Path
    _file_handle: IO[str]
    _released: bool = False

    def release(self) -> None:
        """Release reserved slot lock and close descriptor."""
        if self._released:
            return
        try:
            fcntl.flock(self._file_handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                self._file_handle.close()
            finally:
                self._released = True


def discover_server_slots(client: HttpJsonClient) -> SlotInventory:
    """Probe llama-server for slot support and current slot usage."""
    try:
        payload = client.get_json("/slots")
    except ChatCliError as error:
        message = error.message.lower()
        if "get /slots failed with http 404" in message:
            return SlotInventory(
                supported=False,
                slots=[],
                reason="/slots endpoint is unavailable on this llama-server build",
            )
        raise

    slots = _parse_slot_inventory(payload)
    if not slots:
        return SlotInventory(
            supported=False,
            slots=[],
            reason="/slots response format did not expose slot ids",
        )
    return SlotInventory(supported=True, slots=slots)


def reserve_slot_for_session(
    slot_inventory: SlotInventory, lock_dir: Path
) -> SlotReservationHandle | None:
    """Reserve one free slot for this CLI process across its full session lifetime."""
    if not slot_inventory.supported:
        return None

    if not slot_inventory.slots:
        raise ChatCliError(
            "llama-server reported slot support but no slots were available",
            hints=[
                "Restart llama-server with a slot-capable configuration",
                "Check whether your llama.cpp build supports /slots",
            ],
        )

    lock_dir.mkdir(parents=True, exist_ok=True)

    for slot_id in slot_inventory.free_slot_ids:
        lock_path = lock_dir / f"slot-{slot_id}.lock"
        file_handle = lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            file_handle.close()
            continue
        return SlotReservationHandle(slot_id=slot_id, lock_path=lock_path, _file_handle=file_handle)

    used = slot_inventory.used_slot_ids
    used_text = ", ".join(str(slot_id) for slot_id in used) if used else "none"
    raise ChatCliError(
        "All llama-server slots are currently in use",
        hints=[
            f"Used slots reported by server: {used_text}",
            "Wait for another chat session to finish and retry",
            "Start llama-server with more slots if parallel chats are required",
        ],
    )


def reserve_slots_for_session(
    slot_inventory: SlotInventory, lock_dir: Path, count: int
) -> list[SlotReservationHandle]:
    """Atomically reserve distinct free slots, releasing partial reservations on failure."""
    total_slots = len(slot_inventory.slots)
    if slot_inventory.supported and total_slots < count:
        raise ChatCliError(
            f"This session requires {count} llama-server slots, but /slots reports {total_slots}",
            hints=[
                f"Start llama-server with --parallel {count} and --slots",
                "For single-slot chat, retry with --disable-thinking",
            ],
        )

    reservations: list[SlotReservationHandle] = []
    try:
        for _ in range(count):
            # Reuse the inventory but exclude locks obtained in this call.
            remaining = SlotInventory(
                True,
                [
                    slot
                    for slot in slot_inventory.slots
                    if slot.slot_id not in {h.slot_id for h in reservations}
                ],
            )
            handle = reserve_slot_for_session(remaining, lock_dir)
            if handle is None:
                raise ChatCliError("llama-server slot reservation is unavailable")
            reservations.append(handle)
        return reservations
    except Exception:
        for handle in reservations:
            handle.release()
        raise


def _parse_slot_inventory(payload: Any) -> list[SlotInfo]:
    """Normalize common /slots payload shapes into slot descriptors."""
    entries: list[tuple[int | None, Any]] = []

    if isinstance(payload, list):
        entries = list(enumerate(payload))
    elif isinstance(payload, dict):
        if isinstance(payload.get("slots"), list):
            entries = list(enumerate(payload["slots"]))
        elif isinstance(payload.get("data"), list):
            entries = list(enumerate(payload["data"]))
        else:
            dict_entries: list[tuple[int | None, Any]] = []
            for key, value in payload.items():
                if not isinstance(value, dict):
                    continue
                try:
                    key_index: int | None = int(str(key))
                except ValueError:
                    key_index = None
                dict_entries.append((key_index, value))
            entries = dict_entries

    slots: list[SlotInfo] = []
    for fallback_index, item in entries:
        if not isinstance(item, dict):
            continue
        slot_id = _extract_slot_id(item, fallback_index)
        if slot_id is None:
            continue
        slots.append(SlotInfo(slot_id=slot_id, in_use=_slot_in_use(item)))

    deduped: dict[int, SlotInfo] = {}
    for slot in slots:
        existing = deduped.get(slot.slot_id)
        if existing is None:
            deduped[slot.slot_id] = slot
            continue
        deduped[slot.slot_id] = SlotInfo(
            slot_id=slot.slot_id, in_use=existing.in_use or slot.in_use
        )
    return sorted(deduped.values(), key=lambda item: item.slot_id)


def _extract_slot_id(payload: dict[str, Any], fallback: int | None) -> int | None:
    for key in ("id_slot", "slot_id", "id", "slot"):
        value = payload.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return fallback


def _slot_in_use(payload: dict[str, Any]) -> bool:
    for key in ("in_use", "is_busy", "busy", "is_processing", "active", "is_active"):
        value = payload.get(key)
        if isinstance(value, bool):
            return value

    for key in ("state", "status"):
        state = payload.get(key)
        if isinstance(state, str):
            lowered = state.strip().lower()
            return lowered not in {"free", "idle", "available", "empty", "ready"}

    for key in ("n_past", "prompt_tokens", "tokens", "n_tokens"):
        value = payload.get(key)
        if isinstance(value, int) and value > 0:
            return True

    return False


class HttpJsonClient:
    """HTTP client for OpenAI-compatible JSON endpoints."""

    def __init__(self, base_url: str, timeout_seconds: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._user_agent = "llm-chat/1.0"
        self._last_stream_finish_reason: str | None = None

    @property
    def last_stream_finish_reason(self) -> str | None:
        """Finish reason reported by the most recent streaming request, if any."""
        return self._last_stream_finish_reason

    def get_json(self, path: str) -> Any:
        return self._request_json("GET", path)

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        return self._request_json("POST", path, payload)

    def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
        """Yield streamed text deltas from an SSE chat completion endpoint."""
        self._last_stream_finish_reason = None
        data = json.dumps(payload).encode("utf-8")
        request = Request(
            url=f"{self._base_url}{path}",
            headers={
                "Accept": "text/event-stream, application/json",
                "Content-Type": "application/json",
                "User-Agent": self._user_agent,
            },
            data=data,
            method="POST",
        )

        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                is_event_stream = response.headers.get_content_type() == "text/event-stream"
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    is_event_stream = True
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
                        choice = event["choices"][0]
                    except (KeyError, IndexError, TypeError) as error:
                        raise ChatCliError(
                            f"Unexpected streamed response format from llama-server: {event}",
                            hints=[
                                "Response structure doesn't match OpenAI streaming format",
                                "Check that llama-server is the correct version",
                                "See logs: generated/llama-server.log",
                            ],
                        ) from error

                    finish_reason = (
                        choice.get("finish_reason") if isinstance(choice, dict) else None
                    )
                    if isinstance(finish_reason, str) and finish_reason:
                        self._last_stream_finish_reason = finish_reason

                    delta_payload = choice.get("delta") if isinstance(choice, dict) else None
                    delta = (
                        delta_payload.get("content") if isinstance(delta_payload, dict) else None
                    )

                    if isinstance(delta, str) and delta:
                        yield delta
                    if self._last_stream_finish_reason is not None:
                        return
                if is_event_stream:
                    raise self._incomplete_stream_error(path)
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
        except (IncompleteRead, ConnectionError, TimeoutError) as error:
            raise self._incomplete_stream_error(path) from error

    @staticmethod
    def _incomplete_stream_error(path: str) -> ChatCliError:
        return ChatCliError(
            f"{path} stream ended before completion",
            hints=[
                "Check whether llama-server is still running",
                "Resend your last message after reopening the chat",
            ],
            log_path=Path("generated/llama-server.log"),
        )

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        data: bytes | None = None
        headers = {"Accept": "application/json"}
        headers["User-Agent"] = self._user_agent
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
        except TimeoutError as error:
            raise ChatCliError(
                f"{method} {path} timed out after {self._timeout_seconds:g}s",
                hints=[
                    "Check generated/llama-server.log for server errors or slow requests",
                    "Increase --request-timeout if the server needs more time to respond",
                ],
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


def discover_remote_context_size(client: HttpJsonClient) -> int:
    """Fetch context window size from a llama-server endpoint."""
    try:
        props = client.get_json("/props")
    except ChatCliError as error:
        raise ChatCliError(
            "Could not determine server context window size",
            hints=[
                f"Endpoint error: {error.message}",
                "Verify the server exposes /props",
                "Or pass --ctx-size explicitly to override automatic detection",
                "Check endpoint connectivity and try again",
            ],
        ) from error

    n_ctx = _extract_context_size_from_props(props)
    if n_ctx is None:
        raise ChatCliError(
            "Server did not report a valid context window size",
            hints=[
                "Verify /props includes n_ctx or default_generation_settings.n_ctx",
                "Or pass --ctx-size explicitly to continue",
                "Check server version compatibility",
            ],
        )
    return n_ctx


def discover_remote_default_model(client: HttpJsonClient) -> str:
    """Select a default remote model when only one model is available."""
    try:
        payload = client.get_json("/v1/models")
    except ChatCliError as error:
        raise ChatCliError(
            "Could not determine remote model list",
            hints=[
                f"Endpoint error: {error.message}",
                "Verify the remote server exposes /v1/models",
                "Or pass --model explicitly to skip auto-detection",
                "Check remote connectivity and try again",
            ],
        ) from error

    models = _extract_model_ids(payload)
    if not models:
        raise ChatCliError(
            "Remote server returned no models",
            hints=[
                "Verify a model is loaded on the remote server",
                "Check /v1/models response format",
                "Or pass --model explicitly if your endpoint uses a custom format",
            ],
        )
    if len(models) == 1:
        return models[0]

    available_models = ", ".join(models)
    raise ChatCliError(
        "Multiple models are available on the remote server; specify --model",
        hints=[
            f"Available models: {available_models}",
            "Re-run with --model set to one of the values above",
            "If you expected one model, check remote server model configuration",
        ],
    )


def discover_loaded_model(client: HttpJsonClient) -> str | None:
    """Best-effort detection of the currently loaded model on a running server."""
    for path in ("/props", "/v1/models", "/health"):
        try:
            payload = client.get_json(path)
        except ChatCliError:
            continue
        model = extract_model_from_payload(payload)
        if model:
            return model
    return None


def _extract_context_size_from_props(payload: Any) -> int | None:
    """Extract n_ctx from common /props response layouts."""
    if not isinstance(payload, dict):
        return None

    top_level = payload.get("n_ctx")
    if isinstance(top_level, int) and top_level > 0:
        return top_level

    default_settings = payload.get("default_generation_settings")
    if isinstance(default_settings, dict):
        nested = default_settings.get("n_ctx")
        if isinstance(nested, int) and nested > 0:
            return nested

    return None


def _extract_model_ids(payload: Any) -> list[str]:
    """Extract model ids from common OpenAI-compatible /v1/models payloads."""
    candidates: list[str] = []

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            model_id = value.get("id")
            if isinstance(model_id, str) and model_id.strip():
                candidates.append(model_id.strip())
            for key in ("model", "name"):
                raw = value.get(key)
                if isinstance(raw, str) and raw.strip():
                    candidates.append(raw.strip())

    if isinstance(payload, dict):
        for key in ("data", "models"):
            value = payload.get(key)
            if isinstance(value, list):
                for item in value:
                    collect(item)
    elif isinstance(payload, list):
        for item in payload:
            collect(item)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def extract_model_from_payload(payload: Any) -> str | None:
    """Extract one model identifier from common llama-server payloads."""
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, dict) and isinstance(first.get("id"), str):
                return str(first["id"]).strip()

        for key in (
            "model",
            "model_path",
            "model_alias",
            "hf_repo",
            "hf_model",
            "model_id",
            "id",
        ):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        for value in payload.values():
            nested = extract_model_from_payload(value)
            if nested:
                return nested

    if isinstance(payload, list):
        for item in payload:
            nested = extract_model_from_payload(item)
            if nested:
                return nested

    return None


def is_llama_server_unreachable(error: ChatCliError) -> bool:
    """Return True when an error indicates the server cannot be reached."""
    return "Cannot reach llama-server" in error.message


def is_llama_server_loading(error: ChatCliError) -> bool:
    """Return True when /health reports a transient model-loading state."""
    message = error.message.lower()
    if "get /health failed with http 503" not in message:
        return False
    return "loading model" in message or "unavailable_error" in message


def _normalize_remote_base_url(host: str) -> str:
    """Normalize a remote endpoint URL from --host."""
    parsed = urlsplit(host)
    if parsed.scheme not in {"http", "https"}:
        raise ChatCliError(
            f"Unsupported URL scheme in --host: {parsed.scheme or '<missing>'}",
            hints=[
                "Use a full remote URL like https://example.com",
                "Supported schemes are http and https",
                "For local mode, pass a hostname like 127.0.0.1 without a scheme",
            ],
        )

    if not parsed.hostname:
        raise ChatCliError(
            f"Invalid remote server URL in --host: {host}",
            hints=[
                "Provide a valid hostname, for example https://example.com",
                "Avoid empty hostnames or malformed URLs",
                "If this is local mode, remove the URL scheme and use a plain host",
            ],
        )

    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ChatCliError(
            f"Remote --host must be a base URL without path/query/fragment: {host}",
            hints=[
                "Use only scheme + hostname [+ optional port], for example https://example.com",
                "Keep API paths out of --host; llm-chat appends endpoint paths automatically",
                "Remove query parameters and URL fragments from --host",
            ],
        )

    try:
        url_port = parsed.port
    except ValueError as error:
        raise ChatCliError(
            f"Invalid port in remote --host URL: {host}",
            hints=[
                "Use a numeric port between 1 and 65535",
                "Or omit the URL port and pass --port separately",
                "Example: --host https://example.com --port 8000",
            ],
        ) from error

    # In remote URL mode, trust the URL authority. If no explicit port is provided,
    # keep scheme default ports (443 for https, 80 for http).
    final_port = url_port
    hostname = parsed.hostname
    assert hostname is not None
    host_token = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    if final_port is None:
        return f"{parsed.scheme}://{host_token}"
    return f"{parsed.scheme}://{host_token}:{final_port}"


class SharedLlamaServerGuard:
    """Coordinate shared llama-server startup/reuse across CLI processes."""

    def __init__(
        self,
        server_options: ServerOptions,
        generation_settings: GenerationSettings,
    ) -> None:
        self._server_options = server_options
        self._generation_settings = generation_settings
        self._lock_path = self._server_options.log_path.parent / "llama-server-session.lock"

    def ensure_server_running(self) -> Literal["reused", "started"]:
        """Ensure a compatible server is available, starting one when needed."""
        with self._acquire_startup_lock():
            health_client = HttpJsonClient(self._server_options.base_url, timeout_seconds=5.0)
            if self._is_server_ready(health_client):
                self._validate_running_model(health_client)
                return "reused"

            if self._is_server_loading(health_client):
                loading_state = self._wait_for_loading_server(health_client)
                if loading_state == "ready":
                    self._validate_running_model(health_client)
                    return "reused"
                if loading_state == "timeout":
                    if self._server_options.is_remote:
                        raise ChatCliError(
                            "Remote llama-server did not become ready within startup timeout",
                            hints=[
                                (
                                    "The current configuration points to a remote server, "
                                    "so llm-chat will not start a local llama-server process"
                                ),
                                (
                                    "Increase --startup-timeout if the remote model "
                                    "is still loading "
                                    f"(current: {self._server_options.startup_timeout_seconds}s)"
                                ),
                                (
                                    "Verify remote health endpoint: "
                                    f"{self._server_options.base_url}/health"
                                ),
                            ],
                        )
                    raise ChatCliError(
                        "A llama-server is already starting up but did not become ready in time",
                        hints=[
                            "Wait a bit longer and retry the command",
                            (
                                "Increase --startup-timeout (current: "
                                f"{self._server_options.startup_timeout_seconds}s)"
                            ),
                            f"Check startup details in: {self._server_options.log_path}",
                        ],
                        log_path=self._server_options.log_path,
                    )

            if self._server_options.is_remote:
                raise ChatCliError(
                    f"Remote llama-server is not reachable at {self._server_options.base_url}",
                    hints=[
                        (
                            "The current configuration points to a remote server, "
                            "so llm-chat will not start a local llama-server process"
                        ),
                        "Start or fix the remote server, then retry",
                        f"Verify remote health endpoint: {self._server_options.base_url}/health",
                    ],
                )

            LlamaServerProcess(self._server_options, self._generation_settings).start()
            return "started"

    def _validate_running_model(self, client: HttpJsonClient) -> None:
        """Validate that an already-running server matches requested model."""
        running_model = self._detect_running_model(client)
        if running_model is None:
            raise ChatCliError(
                "A llama-server is already running, but its loaded model could not be determined",
                hints=[
                    "Stop the existing server and retry so llm-chat can start one itself",
                    "Or ensure the running server supports /props or /v1/models endpoints",
                    f"Expected configured model: {self._server_options.model}",
                ],
                log_path=self._server_options.log_path,
            )

        if not self._models_are_compatible(running_model, self._server_options.model):
            raise ChatCliError(
                "A llama-server is already running with a different model",
                hints=[
                    f"Running model: {running_model}",
                    f"Configured model: {self._server_options.model}",
                    "Stop the existing server or change --model to match it",
                ],
                log_path=self._server_options.log_path,
            )

    @property
    def log_path(self) -> Path:
        """Path to shared llama-server log file used by this guard."""
        return self._server_options.log_path

    @staticmethod
    def _is_server_ready(client: HttpJsonClient) -> bool:
        try:
            health = client.get_json("/health")
        except ChatCliError as error:
            if is_llama_server_unreachable(error) or is_llama_server_loading(error):
                return False
            raise
        return isinstance(health, dict) and health.get("status") == "ok"

    @staticmethod
    def _is_server_loading(client: HttpJsonClient) -> bool:
        """Return True when /health indicates an in-progress startup state."""
        try:
            client.get_json("/health")
        except ChatCliError as error:
            return is_llama_server_loading(error)
        return False

    def _wait_for_loading_server(
        self, client: HttpJsonClient
    ) -> Literal["ready", "gone", "timeout"]:
        """Wait for an already-starting server to become ready or disappear."""
        deadline = time.monotonic() + self._server_options.startup_timeout_seconds
        while time.monotonic() < deadline:
            if self._is_server_ready(client):
                return "ready"
            if not self._is_server_loading(client):
                return "gone"
            time.sleep(1.0)
        return "timeout"

    @staticmethod
    def _detect_running_model(client: HttpJsonClient) -> str | None:
        return discover_loaded_model(client)

    def _acquire_startup_lock(self) -> Any:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_handle = self._lock_path.open("a+", encoding="utf-8")
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        return _ServerStartLock(lock_handle)

    def _models_are_compatible(self, running_model: str, configured_model: str) -> bool:
        running = running_model.strip()
        configured = configured_model.strip()
        if running == configured:
            return True

        configured_repo, configured_quant = self._parse_configured_hf_ref(configured)
        running_repo, running_quant = self._parse_running_model_path(running)
        if configured_repo is None or running_repo is None:
            return False
        if configured_repo != running_repo:
            return False
        if configured_quant is None or running_quant is None:
            return True
        return configured_quant == running_quant

    def _parse_configured_hf_ref(self, model: str) -> tuple[str | None, str | None]:
        if "/" not in model:
            return None, None
        repo, _, quant = model.partition(":")
        repo = repo.strip().lower()
        if not repo:
            return None, None
        quant_value = self._normalize_quant(quant) if quant else None
        return repo, quant_value

    def _parse_running_model_path(self, model: str) -> tuple[str | None, str | None]:
        repo_match = re.search(r"models--([^/]+)--([^/]+)", model)
        if repo_match is None:
            return None, None
        repo = f"{repo_match.group(1)}/{repo_match.group(2)}".lower()

        quant_match = re.search(r"(Q\d+(?:_[A-Za-z0-9]+)*)", model.upper())
        quant = self._normalize_quant(quant_match.group(1)) if quant_match else None
        return repo, quant

    @staticmethod
    def _normalize_quant(quant: str) -> str:
        return quant.strip().upper()


class _ServerStartLock:
    """Context manager for serialized cross-process server startup checks."""

    def __init__(self, file_handle: Any) -> None:
        self._file_handle = file_handle

    def __enter__(self) -> _ServerStartLock:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            fcntl.flock(self._file_handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._file_handle.close()


class ManagedServerClient:
    """HTTP client wrapper that can recover from server shutdowns."""

    def __init__(self, client: HttpJsonClient, server_guard: SharedLlamaServerGuard) -> None:
        self._client = client
        self._server_guard = server_guard
        self._last_stream_health_check_seconds: float | None = None
        self._last_stream_retry_count = 0

    @property
    def last_stream_finish_reason(self) -> str | None:
        """Expose finish reason from the wrapped streaming client when available."""
        return getattr(self._client, "last_stream_finish_reason", None)

    @property
    def last_stream_health_check_seconds(self) -> float | None:
        """Total time spent ensuring server availability for the last stream call."""
        return self._last_stream_health_check_seconds

    @property
    def last_stream_retry_count(self) -> int:
        """Number of pre-stream reconnect retries used by the last stream call."""
        return self._last_stream_retry_count

    def get_json(self, path: str) -> Any:
        return self._with_retry(lambda: self._client.get_json(path))

    def post_json(self, path: str, payload: dict[str, Any]) -> Any:
        return self._with_retry(lambda: self._client.post_json(path, payload))

    def post_json_stream(self, path: str, payload: dict[str, Any]) -> Any:
        self._last_stream_retry_count = 0
        self._last_stream_health_check_seconds = 0.0
        health_started_at = time.perf_counter()
        self._server_guard.ensure_server_running()
        self._last_stream_health_check_seconds += time.perf_counter() - health_started_at
        yielded_any = False
        try:
            for delta in self._client.post_json_stream(path, payload):
                yielded_any = True
                yield delta
            return
        except ChatCliError as error:
            if not is_llama_server_unreachable(error):
                raise
            self._last_stream_retry_count += 1
            retry_started_at = time.perf_counter()
            self._server_guard.ensure_server_running()
            self._last_stream_health_check_seconds += time.perf_counter() - retry_started_at
            if yielded_any:
                raise ChatCliError(
                    "Connection to llama-server was lost while streaming a response",
                    hints=[
                        "The server was restarted for the next request",
                        "Please resend your last message to generate a complete reply",
                        f"Check server logs for root cause: {self._server_guard.log_path}",
                    ],
                    log_path=self._server_guard.log_path,
                ) from error

        yield from self._client.post_json_stream(path, payload)

    def _with_retry(self, operation: Callable[[], Any]) -> Any:
        self._server_guard.ensure_server_running()
        try:
            return operation()
        except ChatCliError as error:
            if not is_llama_server_unreachable(error):
                raise
            self._server_guard.ensure_server_running()
            return operation()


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
                    (
                        "Verify llama.cpp is cloned and built: "
                        "git clone https://github.com/ggerganov/llama.cpp"
                    ),
                    f"Build with: make -C {self._server_options.llama_cpp_path}",
                    "Or use --llama-cpp-path to specify the correct location",
                    f"Expected path: {executable_path}",
                ],
            )

        self._server_options.log_path.parent.mkdir(parents=True, exist_ok=True)
        command = self._build_command()

        try:
            with self._server_options.log_path.open("w", encoding="utf-8") as log_file:
                # The process intentionally outlives this log-file context; stop() owns
                # its lifecycle, so a subprocess context manager would terminate early.
                self._process = subprocess.Popen(  # pylint: disable=consider-using-with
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
            "--parallel",
            str(options.parallel_slots),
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
