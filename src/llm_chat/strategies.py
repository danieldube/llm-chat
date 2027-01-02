"""Strategy snapshots and validated private review decisions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

MAX_STRATEGY_CHARS = 240
_JSON_FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\Z", re.DOTALL | re.I)


def _validate_text(value: object, *, allow_empty: bool) -> str:
    if not isinstance(value, str) or len(value) > MAX_STRATEGY_CHARS or value != value.strip():
        raise ValueError(f"expected a single line of at most {MAX_STRATEGY_CHARS} characters")
    if value and not value.isprintable():
        raise ValueError("strategy text must contain only printable characters")
    if not value and not allow_empty:
        raise ValueError("strategy text cannot be empty")
    return value


@dataclass(frozen=True, slots=True)
class StrategyPair:
    long_term: str = ""
    short_term: str = ""

    def __post_init__(self) -> None:
        _validate_text(self.long_term, allow_empty=True)
        _validate_text(self.short_term, allow_empty=True)
        if self.short_term and not self.long_term:
            raise ValueError("a short-term strategy requires a long-term strategy")

    @classmethod
    def from_json(cls, payload: object) -> StrategyPair:
        if not isinstance(payload, dict) or payload.keys() != {"long_term", "short_term"}:
            raise ValueError("expected long_term and short_term fields")
        return cls(
            _validate_text(payload["long_term"], allow_empty=True),
            _validate_text(payload["short_term"], allow_empty=True),
        )


@dataclass(frozen=True, slots=True)
class StrategyState:
    active: StrategyPair = StrategyPair()
    previous: StrategyPair | None = None

    @classmethod
    def from_json(cls, payload: object) -> StrategyState:
        if not isinstance(payload, dict) or payload.keys() != {"active", "previous"}:
            raise ValueError("expected active and previous strategy snapshots")
        previous = payload["previous"]
        return cls(
            active=StrategyPair.from_json(payload["active"]),
            previous=StrategyPair.from_json(previous) if previous is not None else None,
        )


def _apply_decision(decision: object, prior: str) -> str:
    if decision == "keep":
        if not prior:
            raise ValueError("use clear or supply a strategy when there is no strategy to keep")
        return prior
    if decision == "clear":
        return ""
    return _validate_text(decision, allow_empty=False)


def parse_strategy_review(response: str, prior: StrategyPair) -> tuple[StrategyPair, str]:
    response = response.strip()
    fenced = _JSON_FENCE.fullmatch(response)
    payload = json.loads(fenced[1] if fenced is not None else response)
    if not isinstance(payload, dict) or payload.keys() != {"long_term", "short_term", "guidance"}:
        raise ValueError("expected a JSON object with long_term, short_term, and guidance")
    long_term = _apply_decision(payload["long_term"], prior.long_term)
    if long_term != prior.long_term and payload["short_term"] == "keep":
        raise ValueError(
            "supply or clear the short-term strategy when the long-term strategy changes"
        )
    pair = StrategyPair(long_term, _apply_decision(payload["short_term"], prior.short_term))
    return pair, _validate_text(payload["guidance"], allow_empty=False)
