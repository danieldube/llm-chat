"""Roleplay assets loading and generation settings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

from llm_chat.errors import ChatCliError

DEFAULT_STORY_SYSTEM_PROMPT = """You are a creative fiction writer.

Write complete, coherent standalone stories. Use vivid prose, respect all supplied facts,
and do not ask the user follow-up questions. The story should have a beginning, middle,
and ending unless the requested format explicitly says otherwise.
"""

REQUIRED_GENERATION_KEYS = (
    "temperature",
    "top_p",
    "min_p",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
    "max_tokens",
)


@dataclass(frozen=True)
class RoleplayAssets:
    """Roleplay assets: system prompt and character profile."""

    system_prompt: str
    character_profile: str

    @property
    def combined_system_message(self) -> str:
        return (
            f"{self.system_prompt.strip()}\n\nCharacter profile:\n{self.character_profile.strip()}"
        ).strip()

    @property
    def character_name(self) -> str:
        match = re.search(r"^Name:\s*(.+?)\s*$", self.character_profile, re.MULTILINE)
        if match:
            return match.group(1).strip()
        return "Character"


@dataclass(frozen=True)
class StoryAssets:
    """One-shot story-generation assets."""

    system_prompt: str
    setting: str
    facts: str


@dataclass(frozen=True)
class GenerationSettings:  # pylint: disable=too-many-instance-attributes
    """Model generation parameters."""

    temperature: float
    top_p: float
    min_p: float
    repeat_penalty: float
    presence_penalty: float
    frequency_penalty: float
    max_tokens: int

    @classmethod
    def from_json_file(cls, path: Path) -> GenerationSettings:
        """Load generation settings from JSON file."""
        payload = _read_generation_payload(path)
        _validate_generation_keys(payload)
        return cls(**_generation_values(payload))

    def to_request_options(self) -> dict[str, float | int]:
        """Convert to model request options."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "repeat_penalty": self.repeat_penalty,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "max_tokens": self.max_tokens,
        }


def load_roleplay_assets(system_prompt_path: Path, character_profile_path: Path) -> RoleplayAssets:
    """Load roleplay assets from files."""
    return RoleplayAssets(
        system_prompt=read_required_text(system_prompt_path),
        character_profile=read_required_text(character_profile_path),
    )


def load_story_assets(
    setting_path: Path,
    facts_path: Path,
    system_prompt_path: Path | None = None,
) -> StoryAssets:
    """Load one-shot story-generation assets from files."""
    system_prompt = (
        read_required_text(system_prompt_path)
        if system_prompt_path is not None
        else DEFAULT_STORY_SYSTEM_PROMPT
    )
    return StoryAssets(
        system_prompt=system_prompt,
        setting=read_required_text(setting_path),
        facts=read_required_text(facts_path),
    )


def read_required_text(path: Path) -> str:
    """Read required text file with helpful error handling."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ChatCliError(
            f"Required file not found: {path}",
            hints=[
                "Create the file or use appropriate --system-prompt/--character-profile flag",
                "Example location: roleplay/ directory",
            ],
        ) from error

    if not text.strip():
        raise ChatCliError(
            f"Required file is empty: {path}",
            hints=[
                "File exists but contains no meaningful content",
                f"Add text content to {path}",
            ],
        )

    return text


def _read_generation_payload(path: Path) -> dict[str, object]:
    payload = _read_generation_json(path)
    if not isinstance(payload, dict):
        raise ChatCliError(
            "Generation parameter file must contain a JSON object (dict), not a list or primitive",
            hints=[
                "The top level should be wrapped in curly braces: { ... }",
                "See roleplay/generation_params.json for correct format",
            ],
        )
    return payload


def _read_generation_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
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
            f"Invalid JSON in generation parameter file: {path}\n"
            f"Error: {error.msg} at line {error.lineno}, column {error.colno}",
            hints=[
                "Check the file for syntax errors (missing commas, quotes, etc.)",
                "Ensure all keys are properly quoted strings",
                "Try using a JSON validator tool online",
            ],
        ) from error


def _validate_generation_keys(payload: dict[str, object]) -> None:
    missing_keys = [key for key in REQUIRED_GENERATION_KEYS if key not in payload]
    if not missing_keys:
        return
    raise ChatCliError(
        f"Missing generation setting(s): {', '.join(missing_keys)}",
        hints=[
            f"All required keys must be present: {', '.join(REQUIRED_GENERATION_KEYS)}",
            "See roleplay/generation_params.json for an example",
            "Use --generation-params to specify a different file",
        ],
    )


class _GenerationValues(TypedDict):
    temperature: float
    top_p: float
    min_p: float
    repeat_penalty: float
    presence_penalty: float
    frequency_penalty: float
    max_tokens: int


def _generation_values(payload: dict[str, object]) -> _GenerationValues:
    max_tokens = int(cast(Any, payload["max_tokens"]))
    if max_tokens <= 0:
        raise ChatCliError(
            f"max_tokens must be a positive integer, got {max_tokens}",
            hints=[
                "Set max_tokens to a value > 0 (e.g., 200, 500, 1000)",
                "Larger values allow longer responses but increase inference time",
            ],
        )
    return {
        "temperature": float(cast(Any, payload["temperature"])),
        "top_p": float(cast(Any, payload["top_p"])),
        "min_p": float(cast(Any, payload["min_p"])),
        "repeat_penalty": float(cast(Any, payload["repeat_penalty"])),
        "presence_penalty": float(cast(Any, payload["presence_penalty"])),
        "frequency_penalty": float(cast(Any, payload["frequency_penalty"])),
        "max_tokens": max_tokens,
    }
