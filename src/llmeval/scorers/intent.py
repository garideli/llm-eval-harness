"""Intent match scorer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import get_value


@dataclass(frozen=True)
class IntentMatchScorer:
    """Exact match between predicted and gold intent."""

    name: str = "intent_match"

    def score(self, example: Any, output: Any) -> float:
        return float(get_value(example, "intent") == get_value(output, "intent"))
