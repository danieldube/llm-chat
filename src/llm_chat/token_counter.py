"""Token counting strategies for chat prompt budgeting."""

from __future__ import annotations

import re
from typing import Any, Protocol

from llm_chat.errors import ChatCliError
from llm_chat.memory import estimate_tokens

_UNSUPPORTED_ENDPOINT_HTTP_CODES = (404, 405, 501)


class TokenCounterClient(Protocol):
    """Minimal HTTP contract needed by token counters."""

    def get_json(self, path: str) -> Any: ...

    def post_json(self, path: str, payload: dict[str, Any]) -> Any: ...


class TokenCounter(Protocol):
    """Counts chat tokens for request budgeting."""

    def count_messages(self, messages: list[dict[str, str]]) -> int: ...

    def get_context_size(self) -> int | None: ...


class EstimatedTokenCounter:
    """Fallback counter that preserves the previous local heuristic."""

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return sum(
            estimate_tokens(message.get("role", "")) + estimate_tokens(message.get("content", "")) + 4
            for message in messages
        )

    def get_context_size(self) -> int | None:
        return None


class LlamaCppTokenCounter:
    """Exact token counter backed by llama.cpp server endpoints."""

    def __init__(self, client: TokenCounterClient, model: str = "local") -> None:
        self._client = client
        self._model = model

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        payload: dict[str, Any] = {"model": self._model, "messages": messages}
        try:
            response = self._client.post_json("/v1/chat/completions/input_tokens", payload)
            return self._parse_input_tokens_response(response)
        except ChatCliError as error:
            if not self._is_unsupported_endpoint_error(error):
                raise

        rendered_prompt = self._render_chat_template(messages)
        return self._tokenize_rendered_prompt(rendered_prompt)

    def get_context_size(self) -> int | None:
        try:
            response = self._client.get_json("/props")
        except ChatCliError as error:
            if self._is_unsupported_endpoint_error(error):
                return None
            raise

        try:
            n_ctx = int(response["default_generation_settings"]["n_ctx"])
        except (KeyError, TypeError, ValueError) as error:
            raise ChatCliError(
                "llama-server returned an invalid /props payload for context size",
                hints=[
                    "Verify the running llama-server supports /props",
                    "Confirm default_generation_settings.n_ctx is present and numeric",
                    "Check logs: generated/llama-server.log",
                ],
            ) from error
        if n_ctx <= 0:
            raise ChatCliError(
                f"llama-server reported invalid context size n_ctx={n_ctx}",
                hints=[
                    "Restart llama-server and verify startup arguments",
                    "Ensure --ctx-size is configured with a positive value",
                    "Check logs: generated/llama-server.log",
                ],
            )
        return n_ctx

    def _render_chat_template(self, messages: list[dict[str, str]]) -> str:
        response = self._client.post_json("/apply-template", {"messages": messages})
        prompt = response.get("prompt") if isinstance(response, dict) else None
        if not isinstance(prompt, str):
            raise ChatCliError(
                "llama-server /apply-template response did not include a prompt string",
                hints=[
                    "Verify llama-server supports /apply-template",
                    "Check that request messages use role/content fields",
                    "Check logs: generated/llama-server.log",
                ],
            )
        return prompt

    def _tokenize_rendered_prompt(self, prompt: str) -> int:
        payload: dict[str, Any] = {
            "content": prompt,
            "add_special": False,
            "parse_special": True,
            "with_pieces": False,
        }
        response = self._client.post_json("/tokenize", payload)
        tokens = response.get("tokens") if isinstance(response, dict) else None
        if not isinstance(tokens, list):
            raise ChatCliError(
                "llama-server /tokenize response did not include a token list",
                hints=[
                    "Verify llama-server supports /tokenize",
                    "Check that /apply-template returned a valid prompt",
                    "Check logs: generated/llama-server.log",
                ],
            )
        return len(tokens)

    def _parse_input_tokens_response(self, response: Any) -> int:
        if not isinstance(response, dict):
            raise ChatCliError(
                "llama-server input token response is not a JSON object",
                hints=[
                    "Verify /v1/chat/completions/input_tokens endpoint availability",
                    "Check that llama-server is running a compatible version",
                    "Check logs: generated/llama-server.log",
                ],
            )
        value = response.get("input_tokens")
        if not isinstance(value, int) or value < 0:
            raise ChatCliError(
                f"llama-server returned invalid input_tokens value: {value}",
                hints=[
                    "Verify llama-server supports OpenAI input token counting",
                    "Try fallback by enabling /apply-template and /tokenize endpoints",
                    "Check logs: generated/llama-server.log",
                ],
            )
        return value

    def _is_unsupported_endpoint_error(self, error: ChatCliError) -> bool:
        match = re.search(r"HTTP\s+(\d{3})", error.message)
        if match is None:
            return False
        return int(match.group(1)) in _UNSUPPORTED_ENDPOINT_HTTP_CODES

