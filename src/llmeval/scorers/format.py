"""Structured output format validation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llmeval.app.dataset import INTENTS

from .base import clamp01, get_value


@dataclass(frozen=True)
class FormatValidityScorer:
    """Validate schema, intent vocabulary, and reply shape."""

    name: str = "format_validity"

    def score(self, example: Any, output: Any) -> float:
        intent = get_value(output, "intent")
        reply = get_value(output, "reply")
        checks = [
            intent in INTENTS,
            isinstance(reply, str),
            isinstance(reply, str) and 12 <= len(reply) <= 240,
            isinstance(reply, str) and "\n" not in reply,
        ]
        return clamp01(sum(checks) / len(checks))
