"""Token counting utilities backed by llama.cpp endpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Protocol

from llm_chat.errors import ChatCliError
from llm_chat.memory import estimate_tokens


class TokenizationClient(Protocol):
    """Minimal client methods required for token counting requests."""

    def post_json(self, path: str, payload: dict[str, Any]) -> Any: ...


class TokenCounter(Protocol):
    """Interface for counting text and message tokens."""

    def count_text_tokens(self, text: str) -> int: ...

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int: ...


@dataclass(frozen=True)
class HeuristicTokenCounter:
    """Fallback estimator that mirrors historical behavior."""

    def count_text_tokens(self, text: str) -> int:
        return estimate_tokens(text)

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        del add_generation_prompt
        return sum(
            self.count_text_tokens(message.get("role", ""))
            + self.count_text_tokens(message.get("content", ""))
            + 4
            for message in messages
        )


class LlamaCppTokenCounter:
    """Exact token counting via llama.cpp chat template + tokenize endpoints."""

    def __init__(self, client: TokenizationClient) -> None:
        self._client = client
        self._text_cache: dict[str, int] = {}
        self._messages_cache: dict[str, int] = {}

    def count_text_tokens(self, text: str) -> int:
        if text in self._text_cache:
            return self._text_cache[text]

        payload = {
            "content": text,
            "with_pieces": False,
        }
        response = self._client.post_json("/tokenize", payload)
        token_count = self._extract_token_count(response)
        self._text_cache[text] = token_count
        return token_count

    def count_message_tokens(
        self, messages: list[dict[str, str]], *, add_generation_prompt: bool
    ) -> int:
        cache_key = self._messages_cache_key(messages, add_generation_prompt)
        if cache_key in self._messages_cache:
            return self._messages_cache[cache_key]

        payload = {
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
        }
        response = self._client.post_json("/apply-template", payload)
        rendered_prompt = self._extract_rendered_prompt(response)
        token_count = self.count_text_tokens(rendered_prompt)
        self._messages_cache[cache_key] = token_count
        return token_count

    def _messages_cache_key(
        self, messages: list[dict[str, str]], add_generation_prompt: bool
    ) -> str:
        raw = json.dumps(
            {
                "messages": messages,
                "add_generation_prompt": add_generation_prompt,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _extract_rendered_prompt(self, response: Any) -> str:
        if isinstance(response, str):
            return response
        if not isinstance(response, dict):
            raise self._invalid_response_error(
                endpoint="/apply-template",
                response=response,
                expectation="a JSON object with rendered prompt text",
            )

        for key in ("prompt", "content", "text", "rendered"):
            value = response.get(key)
            if isinstance(value, str):
                return value

        raise self._invalid_response_error(
            endpoint="/apply-template",
            response=response,
            expectation="a prompt string under one of: prompt/content/text/rendered",
        )

    def _extract_token_count(self, response: Any) -> int:
        if isinstance(response, list):
            return len(response)
        if not isinstance(response, dict):
            raise self._invalid_response_error(
                endpoint="/tokenize",
                response=response,
                expectation="a JSON object with token ids",
            )

        for key in ("tokens", "ids"):
            value = response.get(key)
            if isinstance(value, list):
                return len(value)

        n_tokens = response.get("n_tokens")
        if isinstance(n_tokens, int) and n_tokens >= 0:
            return n_tokens

        raise self._invalid_response_error(
            endpoint="/tokenize",
            response=response,
            expectation="a token list under tokens/ids or integer n_tokens",
        )

    def _invalid_response_error(
        self, *, endpoint: str, response: Any, expectation: str
    ) -> ChatCliError:
        return ChatCliError(
            f"{endpoint} returned an unexpected response format: {response}",
            hints=[
                f"Expected {expectation}",
                "Check that llama-server supports this endpoint format",
                "See logs: generated/llama-server.log",
            ],
        )
