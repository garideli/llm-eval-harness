"""Statistical primitives for trustworthy LLM evaluation.

A single mean score is not an evaluation -- without an interval you cannot tell a
real regression from sampling noise, and shipping on point estimates is how teams
chase phantom improvements. This module provides the two things every serious eval
harness needs, dependency-free (numpy only):

    * `bootstrap_ci`      -- a percentile bootstrap confidence interval for the
                             mean of a metric across the eval set.
    * `paired_bootstrap_test` -- a paired test for whether version B differs from
                             version A on the *same* examples. Pairing removes
                             example-difficulty variance, so it detects smaller,
                             real differences than an unpaired test.

Everything is seeded for reproducibility.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .logging_utils import get_logger

log = get_logger("stats")


@dataclass
class Interval:
    """A point estimate with a confidence interval."""

    mean: float
    low: float
    high: float
    level: float = 0.95

    def as_dict(self) -> dict[str, float]:
        return {"mean": round(self.mean, 4), "ci_low": round(self.low, 4),
                "ci_high": round(self.high, 4), "ci_level": self.level}


def bootstrap_ci(
    values: np.ndarray, *, iters: int = 5000, level: float = 0.95, seed: int = 0
) -> Interval:
    """Percentile-bootstrap CI for the mean of ``values``."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return Interval(float("nan"), float("nan"), float("nan"), level)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(iters, x.size))
    boot_means = x[idx].mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(boot_means, [alpha, 1 - alpha])
    return Interval(float(x.mean()), float(low), float(high), level)


@dataclass
class RegressionResult:
    """Outcome of comparing version B against baseline A on one metric."""

    metric: str
    mean_a: float
    mean_b: float
    delta: float            # mean_b - mean_a (positive = B better, for higher-is-better)
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool
    direction: str          # "improvement" | "regression" | "no change"

    def as_dict(self) -> dict:
        return {
            "metric": self.metric, "mean_a": round(self.mean_a, 4),
            "mean_b": round(self.mean_b, 4), "delta": round(self.delta, 4),
            "ci_low": round(self.ci_low, 4), "ci_high": round(self.ci_high, 4),
            "p_value": round(self.p_value, 4), "significant": self.significant,
            "direction": self.direction,
        }


def paired_bootstrap_test(
    a: np.ndarray, b: np.ndarray, *, metric: str = "metric",
    iters: int = 5000, level: float = 0.95, seed: int = 0,
    higher_is_better: bool = True,
) -> RegressionResult:
    """Paired bootstrap test on the per-example difference d = b - a.

    Returns a CI for the mean difference and a two-sided bootstrap p-value (the
    proportion of resampled mean-differences on the opposite side of zero,
    doubled). ``significant`` is True when the CI excludes zero.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired test requires equal-length, aligned arrays")
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(iters, d.size))
    boot = d[idx].mean(axis=1)
    alpha = (1 - level) / 2
    ci_low, ci_high = np.quantile(boot, [alpha, 1 - alpha])
    # Two-sided bootstrap p-value about zero.
    frac_le0 = float((boot <= 0).mean())
    p_value = 2 * min(frac_le0, 1 - frac_le0)
    significant = not (ci_low <= 0 <= ci_high)
    delta = float(d.mean())
    if not significant:
        direction = "no change"
    else:
        better = delta > 0 if higher_is_better else delta < 0
        direction = "improvement" if better else "regression"
    return RegressionResult(
        metric=metric, mean_a=float(a.mean()), mean_b=float(b.mean()), delta=delta,
        ci_low=float(ci_low), ci_high=float(ci_high), p_value=p_value,
        significant=significant, direction=direction,
    )
