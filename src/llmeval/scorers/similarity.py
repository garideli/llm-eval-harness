"""Offline semantic similarity scorer using hashed lexical embeddings."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import clamp01, get_value

TOKEN_RE = re.compile(r"[a-z0-9']+")

SYNONYMS = {
    "fraud": ["scam", "unauthorized", "suspicious", "compromised"],
    "freeze": ["block", "lock", "cancel"],
    "dispute": ["challenge", "chargeback", "billing"],
    "charge": ["transaction", "billed", "merchant"],
    "loan": ["mortgage", "rate", "application"],
    "complaint": ["escalate", "review", "case"],
    "transfer": ["wire", "recipient", "routing"],
    "secure": ["security", "signin", "protect"],
}


@dataclass(frozen=True)
class SemanticSimilarityScorer:
    """Cosine similarity over deterministic, offline hashed embeddings."""

    name: str = "semantic_similarity"
    dims: int = 128

    def score(self, example: Any, output: Any) -> float:
        reference = f"{get_value(example, 'reference_reply', '')} "
        reference += " ".join(get_value(example, "reference_keywords", []) or [])
        reply = str(get_value(output, "reply", ""))
        ref_vec = self._embed(reference)
        out_vec = self._embed(reply)
        denom = np.linalg.norm(ref_vec) * np.linalg.norm(out_vec)
        if denom == 0:
            return 0.0
        cosine = float(np.dot(ref_vec, out_vec) / denom)
        return clamp01((cosine + 1.0) / 2.0)

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dims, dtype=float)
        for token in TOKEN_RE.findall(text.lower()):
            self._add_token(vec, token, 1.0)
            for canonical, variants in SYNONYMS.items():
                if token == canonical or token in variants:
                    self._add_token(vec, canonical, 0.55)
                    for variant in variants:
                        self._add_token(vec, variant, 0.20)
        return vec

    def _add_token(self, vec: np.ndarray, token: str, weight: float) -> None:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % self.dims
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        vec[idx] += sign * weight
