from __future__ import annotations

import numpy as np

from llmeval.stats import bootstrap_ci, paired_bootstrap_test


def test_bootstrap_ci_covers_mean() -> None:
    values = np.array([0.1, 0.4, 0.7, 0.9, 1.0])
    interval = bootstrap_ci(values, iters=1000, seed=7)
    assert interval.low <= values.mean() <= interval.high
    assert 0 <= interval.low <= interval.high <= 1


def test_paired_regression_significant_and_null() -> None:
    a = np.zeros(80)
    b = np.ones(80) * 0.2
    result = paired_bootstrap_test(a, b, iters=1000, seed=9)
    assert result.significant
    assert result.direction == "improvement"

    null = paired_bootstrap_test(a, a.copy(), iters=1000, seed=9)
    assert not null.significant
    assert null.direction == "no change"
