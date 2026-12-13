"""Token counting utilities backed by llama.cpp endpoints."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol

from llm_chat.errors import ChatCliError


class TokenizationClient(Protocol):  # pylint: disable=too-few-public-methods
    """Minimal client methods required for token counting requests."""

    def post_json(self, path: str, payload: dict[str, Any]) -> Any: ...


class TokenCounter(Protocol):
    """Interface for counting text and message tokens."""

    def count_text_tokens(self, text: str) -> int: ...

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int: ...


class LlamaCppTokenCounter:
    """Exact token counting via llama.cpp chat template + tokenize endpoints."""

    def __init__(self, client: TokenizationClient, *, enable_thinking: bool | None = None) -> None:
        self._client = client
        self._enable_thinking = enable_thinking
        self._text_cache: dict[tuple[str, bool], int] = {}
        self._messages_cache: dict[str, int] = {}

    def count_text_tokens(self, text: str) -> int:
        return self._count_text_tokens(text, add_special=False)

    def _count_text_tokens(self, text: str, *, add_special: bool) -> int:
        cache_key = (text, add_special)
        if cache_key in self._text_cache:
            return self._text_cache[cache_key]
        response = self._client.post_json(
            "/tokenize", {"content": text, "with_pieces": False, "add_special": add_special}
        )
        token_count = self._extract_token_count(response)
        self._text_cache[cache_key] = token_count
        return token_count

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        cache_key = self._messages_cache_key(messages, add_generation_prompt)
        if cache_key in self._messages_cache:
            return self._messages_cache[cache_key]
        token_count = self._request_message_tokens(messages, add_generation_prompt)
        self._messages_cache[cache_key] = token_count
        return token_count

    def _request_message_tokens(
        self, messages: list[dict[str, str]], add_generation_prompt: bool
    ) -> int:
        payload: dict[str, Any] = {
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
        }
        if self._enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self._enable_thinking}
        response = self._client.post_json("/apply-template", payload)
        return self._count_text_tokens(
            self._extract_rendered_prompt(response), add_special=add_generation_prompt
        )

    @staticmethod
    def _messages_cache_key(messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
        raw = json.dumps(
            {
                "messages": messages,
                "add_generation_prompt": add_generation_prompt,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _extract_rendered_prompt(response: Any) -> str:
        if isinstance(response, str):
            return response
        value = _first_value_of_type(response, ("prompt", "content", "text", "rendered"), str)
        if isinstance(value, str):
            return value
        raise _invalid_response_error(
            endpoint="/apply-template",
            response=response,
            expectation="a prompt string under one of: prompt/content/text/rendered",
        )

    @staticmethod
    def _extract_token_count(response: Any) -> int:
        if isinstance(response, list):
            return len(response)
        if isinstance(response, dict):
            return _extract_dict_token_count(response)
        raise _invalid_response_error(
            endpoint="/tokenize",
            response=response,
            expectation="a token list under tokens/ids or integer n_tokens",
        )


def _first_value_of_type(response: Any, keys: tuple[str, ...], value_type: type[Any]) -> Any | None:
    if not isinstance(response, dict):
        return None
    return next((response[key] for key in keys if isinstance(response.get(key), value_type)), None)


def _extract_dict_token_count(response: dict[str, Any]) -> int:
    tokens = _first_value_of_type(response, ("tokens", "ids"), list)
    if isinstance(tokens, list):
        return len(tokens)
    n_tokens = response.get("n_tokens")
    if isinstance(n_tokens, int) and n_tokens >= 0:
        return n_tokens
    raise _invalid_response_error(
        endpoint="/tokenize",
        response=response,
        expectation="a token list under tokens/ids or integer n_tokens",
    )


def _invalid_response_error(*, endpoint: str, response: Any, expectation: str) -> ChatCliError:
    return ChatCliError(
        f"{endpoint} returned an unexpected response format: {response}",
        hints=[
            f"Expected {expectation}",
            "Check that llama-server supports this endpoint format",
            "See logs: generated/llama-server.log",
        ],
    )
