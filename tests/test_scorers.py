from __future__ import annotations

from llmeval.app.dataset import REFERENCE_KEYWORDS, REFERENCE_REPLIES
from llmeval.scorers import IntentMatchScorer, LLMJudgeScorer, default_scorers


def _example(intent: str = "fraud_report") -> dict:
    return {
        "example_id": "ex_test",
        "intent": intent,
        "reference_reply": REFERENCE_REPLIES[intent],
        "reference_keywords": REFERENCE_KEYWORDS[intent],
    }


def test_scorers_return_unit_interval() -> None:
    example = _example()
    output = {
        "intent": "fraud_report",
        "reply": "Freeze the card, secure the account, and contact a fraud specialist now.",
    }
    for scorer in default_scorers():
        score = scorer.score(example, output)
        assert 0 <= score <= 1, scorer.name


def test_intent_match_on_crafted_cases() -> None:
    scorer = IntentMatchScorer()
    assert scorer.score(_example("balance"), {"intent": "balance", "reply": "ok"}) == 1
    assert scorer.score(_example("balance"), {"intent": "transfer", "reply": "ok"}) == 0


def test_mock_judge_is_deterministic() -> None:
    example = _example()
    output = {
        "intent": "fraud_report",
        "reply": "Freeze the card, secure the account, and contact a fraud specialist now.",
    }
    judge = LLMJudgeScorer()
    assert judge.score(example, output) == judge.score(example, output)
