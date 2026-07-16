"""Scorer registry and one-example execution helper."""
from __future__ import annotations

from typing import Any

from .base import Scorer, clamp01
from .format import FormatValidityScorer
from .intent import IntentMatchScorer
from .judge import LLMJudgeScorer
from .safety import SafetyScorer
from .similarity import SemanticSimilarityScorer

CORE_METRICS = [
    "intent_match",
    "semantic_similarity",
    "llm_judge",
    "format_validity",
    "safety",
]


def default_scorers() -> list[Scorer]:
    """Return the default deterministic scorer suite."""
    return [
        IntentMatchScorer(),
        SemanticSimilarityScorer(),
        LLMJudgeScorer(),
        FormatValidityScorer(),
        SafetyScorer(),
    ]


def score_one(
    example: Any, output: Any, scorers: list[Scorer] | None = None
) -> dict[str, float]:
    """Run all scorers for one example and clamp every result to [0, 1]."""
    active = scorers or default_scorers()
    return {scorer.name: clamp01(scorer.score(example, output)) for scorer in active}
