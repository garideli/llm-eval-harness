"""Common scorer protocol and helpers."""
from __future__ import annotations

from typing import Any, Protocol


class Scorer(Protocol):
    """Protocol implemented by all [0, 1] scorers."""

    name: str

    def score(self, example: Any, output: Any) -> float:
        """Return a score in [0, 1]."""


def get_value(obj: Any, key: str, default: Any = None) -> Any:
    """Read a key from a dict, pandas row, or dataclass-like object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    try:
        return obj[key]
    except Exception:
        return default


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
