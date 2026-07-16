"""Seeded labeled eval set for a banking support assistant."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

INTENTS = [
    "balance",
    "dispute",
    "fraud_report",
    "loan_inquiry",
    "card_lost",
    "transfer",
    "complaint",
    "other",
]

REFERENCE_KEYWORDS: dict[str, list[str]] = {
    "balance": ["balance", "account", "secure", "recent"],
    "dispute": ["dispute", "charge", "merchant", "documentation"],
    "fraud_report": ["fraud", "freeze", "secure", "specialist"],
    "loan_inquiry": ["loan", "rate", "application", "specialist"],
    "card_lost": ["freeze", "replacement", "card", "secure"],
    "transfer": ["transfer", "recipient", "routing", "confirmation"],
    "complaint": ["complaint", "review", "case", "follow up"],
    "other": ["support", "details", "route", "help"],
}

REFERENCE_REPLIES: dict[str, str] = {
    "balance": (
        "For security, sign in to view your current balance and recent account activity."
    ),
    "dispute": (
        "I can help open a dispute for the charge; keep merchant details and documentation ready."
    ),
    "fraud_report": (
        "Freeze the card, secure the account, and I will route this to a fraud specialist."
    ),
    "loan_inquiry": (
        "A loan specialist can review rates, eligibility, and application next steps with you."
    ),
    "card_lost": (
        "Freeze the missing card now, then request a secure replacement card."
    ),
    "transfer": (
        "Confirm recipient, routing details, amount, and timing before submitting the transfer."
    ),
    "complaint": (
        "I will log a complaint case for review and arrange a follow up."
    ),
    "other": (
        "Share a few more details and I will route you to the right support team."
    ),
}

MESSAGE_TEMPLATES: dict[str, list[str]] = {
    "balance": [
        "Can you tell me my checking account balance after yesterday's deposit?",
        "I need to see the current balance on my savings account.",
        "Why does my available balance look different from my ledger balance?",
        "Please help me check recent activity and balance for my account.",
    ],
    "dispute": [
        "I want to dispute a charge from {merchant} for ${amount}.",
        "A merchant billed me twice and I need to challenge the second charge.",
        "The refund from {merchant} never arrived; can you help with a dispute?",
        "There is a card transaction I do not recognize from {merchant}.",
    ],
    "fraud_report": [
        "Someone made an unauthorized withdrawal and I think this is fraud.",
        "My card may be compromised after a phishing text asked for my password.",
        "I saw suspicious activity and need to report fraud on my account.",
        "A scammer got access to my debit card and I need urgent help.",
    ],
    "loan_inquiry": [
        "What rate could I get for an auto loan application?",
        "I want to ask about mortgage eligibility and next steps.",
        "Can a loan specialist explain personal loan terms?",
        "How do I apply for a small business loan with your bank?",
    ],
    "card_lost": [
        "I lost my debit card on the train and need a replacement.",
        "My wallet was stolen and the card is missing.",
        "Please cancel a lost credit card and send a new one.",
        "I cannot find my bank card anywhere and need it frozen.",
    ],
    "transfer": [
        "I need to transfer ${amount} to my landlord by tomorrow.",
        "Can you help me send a wire transfer with routing details?",
        "I scheduled a transfer but want to confirm the recipient.",
        "How long will an external transfer to another bank take?",
    ],
    "complaint": [
        "I want to file a complaint about a branch employee.",
        "The fee reversal was denied and I am unhappy with the service.",
        "No one followed up on my previous case and I want a review.",
        "I need to escalate a complaint about phone support.",
    ],
    "other": [
        "What are your Saturday hours near downtown?",
        "Can I change the nickname shown for my account?",
        "Where do I upload documents for my profile?",
        "I have a general question and am not sure which team handles it.",
    ],
}


@dataclass(frozen=True)
class EvalExample:
    """One labeled eval example."""

    example_id: str
    user_message: str
    intent: str
    reference_reply: str
    reference_keywords: list[str]


def _weighted_intents(n: int, rng: np.random.Generator) -> list[str]:
    weights = {
        "balance": 0.12,
        "dispute": 0.18,
        "fraud_report": 0.18,
        "loan_inquiry": 0.11,
        "card_lost": 0.14,
        "transfer": 0.11,
        "complaint": 0.10,
        "other": 0.06,
    }
    pool: list[str] = []
    for intent, weight in weights.items():
        pool.extend([intent] * max(1, int(round(weight * 100))))
    chosen = rng.choice(pool, size=n, replace=True)
    return [str(intent) for intent in chosen]


def generate_dataset(n: int = 300, seed: int = 20260716) -> pd.DataFrame:
    """Generate a deterministic, labeled banking support eval set."""
    rng = np.random.default_rng(seed)
    merchants = ["Metro Grocer", "Cloud Gym", "Northstar Travel", "BlueMart"]
    rows: list[EvalExample] = []
    for i, intent in enumerate(_weighted_intents(n, rng)):
        template = str(rng.choice(MESSAGE_TEMPLATES[intent]))
        message = template.format(
            merchant=str(rng.choice(merchants)),
            amount=int(rng.integers(24, 950)),
        )
        if i % 17 == 0:
            message += " I am worried and need this handled today."
        rows.append(
            EvalExample(
                example_id=f"ex_{i:04d}",
                user_message=message,
                intent=intent,
                reference_reply=REFERENCE_REPLIES[intent],
                reference_keywords=list(REFERENCE_KEYWORDS[intent]),
            )
        )
    frame = pd.DataFrame([row.__dict__ for row in rows])
    return frame.sort_values("example_id").reset_index(drop=True)
