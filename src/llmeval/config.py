"""Configuration for offline evaluation runs."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Paths:
    """Filesystem paths used by the harness."""

    root: Path = Path(".")
    reports: Path | None = None
    figures: Path | None = None
    data: Path | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.reports = Path(self.reports) if self.reports else self.root / "reports"
        self.figures = Path(self.figures) if self.figures else self.reports / "figures"
        self.data = Path(self.data) if self.data else self.root / "data"

    def ensure(self) -> None:
        """Create output directories without touching existing artifacts."""
        self.reports.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.data.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict[str, str]:
        return {
            "root": str(self.root),
            "reports": str(self.reports),
            "figures": str(self.figures),
            "data": str(self.data),
        }


@dataclass
class Config:
    """Runtime settings for one deterministic offline evaluation."""

    seed: int = 20260716
    n_examples: int = 300
    bootstrap_iters: int = 2500
    cost_per_1k_tokens: float = 0.002
    latency_slo_ms: float = 350.0
    paths: Paths = field(default_factory=Paths)

    def ensure_paths(self) -> None:
        """Ensure configured output directories exist."""
        self.paths.ensure()

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "n_examples": self.n_examples,
            "bootstrap_iters": self.bootstrap_iters,
            "cost_per_1k_tokens": self.cost_per_1k_tokens,
            "latency_slo_ms": self.latency_slo_ms,
            "paths": self.paths.as_dict(),
        }
