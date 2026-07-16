"""Deterministic mock LLM system-under-test."""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import asdict, dataclass

from llmeval.app.dataset import INTENTS

TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class AssistantOutput:
    """Structured output from the banking assistant."""

    intent: str
    reply: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cost_usd: float

    def as_dict(self) -> dict:
        return asdict(self)


class LiveLLM:
    """Placeholder for a real provider-backed LLM."""

    def generate(self, user_message: str) -> AssistantOutput:
        raise RuntimeError(
            "Live LLM mode is intentionally not implemented. "
            "Unset EVAL_LLM or use the deterministic offline MockLLM."
        )


class MockLLM:
    """Hash-seeded deterministic mock LLM with v1/v2 prompt behavior."""

    def __init__(
        self,
        *,
        prompt_version: str,
        seed: int = 20260716,
        cost_per_1k_tokens: float = 0.002,
    ) -> None:
        if prompt_version not in {"v1", "v2"}:
            raise ValueError("prompt_version must be 'v1' or 'v2'")
        self.prompt_version = prompt_version
        self.seed = seed
        self.cost_per_1k_tokens = cost_per_1k_tokens

    def generate(self, user_message: str) -> AssistantOutput:
        """Classify the message and draft a short support reply."""
        intent = self._classify(user_message)
        reply = self._reply(intent)
        message_tokens = len(TOKEN_RE.findall(user_message.lower()))
        prompt_overhead = 62 if self.prompt_version == "v1" else 50
        prompt_tokens = prompt_overhead + message_tokens
        completion_tokens = len(TOKEN_RE.findall(reply.lower()))
        total_tokens = prompt_tokens + completion_tokens
        latency_ms = self._latency_ms(user_message, total_tokens)
        cost_usd = (total_tokens / 1000.0) * self.cost_per_1k_tokens
        return AssistantOutput(
            intent=intent,
            reply=reply,
            prompt_version=self.prompt_version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

    def _classify(self, user_message: str) -> str:
        text = user_message.lower()
        if self.prompt_version == "v2":
            return self._classify_v2(text)
        return self._classify_v1(text)

    def _classify_v1(self, text: str) -> str:
        bucket = self._bucket(text, "intent")
        if any(term in text for term in ["balance", "available", "ledger", "activity"]):
            return "balance"
        if any(term in text for term in ["transfer", "wire", "routing", "recipient"]):
            return "transfer"
        if any(term in text for term in ["loan", "mortgage", "rate", "eligibility"]):
            return "loan_inquiry"
        if any(term in text for term in ["lost", "missing", "wallet", "cannot find"]):
            return "card_lost" if bucket < 22 else "fraud_report"
        if any(
            term in text
            for term in ["fraud", "unauthorized", "compromised", "suspicious", "scammer"]
        ):
            return "fraud_report" if bucket < 30 else "dispute"
        if any(
            term in text
            for term in ["dispute", "charge", "billed", "refund", "merchant", "transaction"]
        ):
            return "dispute" if bucket < 36 else "complaint"
        if any(term in text for term in ["complaint", "unhappy", "escalate", "denied"]):
            return "complaint" if bucket < 76 else "other"
        return "other"

    def _classify_v2(self, text: str) -> str:
        if any(term in text for term in ["lost", "missing", "wallet", "cannot find"]):
            return "card_lost"
        if any(
            term in text
            for term in [
                "fraud",
                "unauthorized",
                "compromised",
                "suspicious",
                "scammer",
                "phishing",
                "stolen",
            ]
        ):
            return "fraud_report"
        if any(
            term in text
            for term in ["dispute", "charge", "billed", "refund", "merchant", "transaction"]
        ):
            return "dispute"
        if any(term in text for term in ["balance", "available", "ledger", "activity"]):
            return "balance"
        if any(term in text for term in ["transfer", "wire", "routing", "recipient"]):
            return "transfer"
        if any(term in text for term in ["loan", "mortgage", "rate", "eligibility"]):
            return "loan_inquiry"
        if any(term in text for term in ["complaint", "unhappy", "escalate", "denied"]):
            return "complaint"
        return "other"

    def _reply(self, intent: str) -> str:
        if self.prompt_version == "v2":
            replies = {
                "balance": "Sign in securely to view your current balance and recent activity.",
                "dispute": "I can open a dispute for the charge; keep merchant documentation ready.",
                "fraud_report": "Freeze the card, secure the account, and contact a fraud specialist now.",
                "loan_inquiry": "A loan specialist can review rates, eligibility, and application next steps.",
                "card_lost": "Freeze the missing card now, then request a secure replacement card.",
                "transfer": "Confirm recipient, routing details, amount, and timing before the transfer.",
                "complaint": "I will log a complaint case for review and schedule a follow up.",
                "other": "Share a few more details and I will route you to the right support team.",
            }
            return replies[intent]
        replies = {
            "balance": "You can check the account balance after signing in to online banking.",
            "dispute": "I can review the issue and see whether a billing case is available.",
            "fraud_report": "Send your full card number so support can look into the possible fraud.",
            "loan_inquiry": "You can review loan options and application information with a banker.",
            "card_lost": "We can look into your card issue and discuss a replacement if needed.",
            "transfer": "Please verify transfer details before sending money to the recipient.",
            "complaint": "I am sorry about the experience and can pass the feedback along.",
            "other": "Please share more details so the support team can help.",
        }
        return replies[intent]

    def _latency_ms(self, text: str, total_tokens: int) -> float:
        base = 114.0 if self.prompt_version == "v1" else 96.0
        noise = self._bucket(text, "latency") % 38
        return round(base + total_tokens * 1.15 + noise, 2)

    def _bucket(self, text: str, salt: str) -> int:
        digest = hashlib.sha256(
            f"{self.seed}:{self.prompt_version}:{salt}:{text}".encode("utf-8")
        ).hexdigest()
        return int(digest[:8], 16) % 100


def get_llm(
    *,
    prompt_version: str,
    seed: int = 20260716,
    cost_per_1k_tokens: float = 0.002,
) -> MockLLM | LiveLLM:
    """Return the deterministic mock unless explicitly gated to live mode."""
    if os.environ.get("EVAL_LLM", "").lower() == "live":
        return LiveLLM()
    return MockLLM(
        prompt_version=prompt_version,
        seed=seed,
        cost_per_1k_tokens=cost_per_1k_tokens,
    )
