"""Token counting utilities backed by llama.cpp endpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError

from llm_chat.errors import ChatCliError

COMPLETION_INPUT_TOKENS_PATH = "/v1/chat/completions/input_tokens"


@dataclass(frozen=True, slots=True)
class CompletionPrompt:
    """Text-only prompt fields shared by this CLI's requests and exact counts."""

    messages: tuple[tuple[str, str], ...]
    model: str = "local"
    enable_thinking: bool | None = None
    add_generation_prompt: bool = True

    @classmethod
    def from_messages(
        cls,
        messages: list[dict[str, str]],
        *,
        model: str = "local",
        enable_thinking: bool | None = None,
        add_generation_prompt: bool = True,
    ) -> CompletionPrompt:
        return cls(
            tuple((message["role"], message["content"]) for message in messages),
            model,
            enable_thinking,
            add_generation_prompt,
        )

    @classmethod
    def from_request_fields(cls, fields: dict[str, Any]) -> CompletionPrompt:
        return cls.from_messages(
            fields["messages"],
            model=fields["model"],
            enable_thinking=fields.get("chat_template_kwargs", {}).get("enable_thinking"),
            add_generation_prompt=fields.get("add_generation_prompt", True),
        )

    def to_request_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": role, "content": content} for role, content in self.messages],
            "add_generation_prompt": self.add_generation_prompt,
        }
        if self.enable_thinking is not None:
            fields["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        return fields


class TokenizationClient(Protocol):  # pylint: disable=too-few-public-methods
    """Minimal client methods required for token counting requests."""

    def post_json(self, path: str, payload: dict[str, Any]) -> Any: ...


class CompletionPromptCounter(Protocol):  # pylint: disable=too-few-public-methods
    """Measure the prompt used by a completion request."""

    def count_completion_tokens(self, prompt: CompletionPrompt) -> int: ...


class TokenCounter(CompletionPromptCounter, Protocol):
    """Measure completion prompts, message fragments, and text."""

    def count_text_tokens(self, text: str) -> int: ...

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int: ...


class LlamaCppTokenCounter:
    """Measure completion prompts and text using the active llama.cpp model."""

    def __init__(self, client: TokenizationClient, *, enable_thinking: bool | None = None) -> None:
        self._client = client
        self._enable_thinking = enable_thinking
        self._text_cache: dict[tuple[str, bool], int] = {}
        self._prompt_cache: dict[tuple[str, str], int] = {}
        self._has_completion_counter = True

    def count_text_tokens(self, text: str) -> int:
        return self._count_text_tokens(text, add_special=False)

    def _count_text_tokens(self, text: str, *, add_special: bool) -> int:
        cache_key = (text, add_special)
        if cache_key in self._text_cache:
            return self._text_cache[cache_key]
        response = self._client.post_json(
            "/tokenize",
            {
                "content": text,
                "with_pieces": False,
                "add_special": add_special,
                "parse_special": True,
            },
        )
        token_count = self._extract_token_count(response)
        self._text_cache[cache_key] = token_count
        return token_count

    def count_completion_tokens(self, prompt: CompletionPrompt) -> int:
        fields = prompt.to_request_fields()
        cache_key = ("completion", self._cache_key(fields))
        if cache_key not in self._prompt_cache:
            self._prompt_cache[cache_key] = self._request_completion_tokens(fields)
        return self._prompt_cache[cache_key]

    def _request_completion_tokens(self, fields: dict[str, Any]) -> int:
        if self._has_completion_counter:
            count = self._request_native_completion_tokens(fields)
            if count is not None:
                return count
        response = self._client.post_json("/apply-template", fields)
        return self._count_text_tokens(self._extract_rendered_prompt(response), add_special=True)

    def _request_native_completion_tokens(self, fields: dict[str, Any]) -> int | None:
        try:
            response = self._client.post_json(COMPLETION_INPUT_TOKENS_PATH, fields)
        except ChatCliError as error:
            cause = error.__cause__
            if not isinstance(cause, HTTPError) or cause.code not in {404, 405, 501}:
                raise
            self._has_completion_counter = False
            return None
        return _extract_completion_token_count(response)

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        if add_generation_prompt:
            return self.count_completion_tokens(
                CompletionPrompt.from_messages(messages, enable_thinking=self._enable_thinking)
            )
        fields: dict[str, Any] = {
            "messages": messages,
            "add_generation_prompt": False,
        }
        if self._enable_thinking is not None:
            fields["chat_template_kwargs"] = {"enable_thinking": self._enable_thinking}
        cache_key = ("messages", self._cache_key(fields))
        if cache_key not in self._prompt_cache:
            response = self._client.post_json("/apply-template", fields)
            self._prompt_cache[cache_key] = self._count_text_tokens(
                self._extract_rendered_prompt(response), add_special=False
            )
        return self._prompt_cache[cache_key]

    @staticmethod
    def _cache_key(fields: dict[str, Any]) -> str:
        raw = json.dumps(fields, sort_keys=True, ensure_ascii=True)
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


def _extract_completion_token_count(response: Any) -> int:
    count = response.get("input_tokens") if isinstance(response, dict) else None
    if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
        return count
    raise _invalid_response_error(
        endpoint=COMPLETION_INPUT_TOKENS_PATH,
        response=response,
        expectation="a non-negative integer input_tokens",
    )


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
