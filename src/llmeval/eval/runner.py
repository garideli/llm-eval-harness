"""Evaluation orchestration for one prompt version and paired comparisons."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from llmeval.app.assistant import get_llm
from llmeval.config import Config
from llmeval.logging_utils import get_logger
from llmeval.scorers.registry import CORE_METRICS, default_scorers
from llmeval.stats import bootstrap_ci, paired_bootstrap_test
from llmeval.trace.tracer import Tracer

log = get_logger("runner")


@dataclass
class RunResult:
    """Outputs, scores, aggregates, and trace data for one prompt version."""

    prompt_version: str
    outputs: pd.DataFrame
    scores: pd.DataFrame
    aggregate: pd.DataFrame
    latency_summary: dict[str, float]
    cost_summary: dict[str, float]
    trace_frame: pd.DataFrame


def run_version(
    examples: pd.DataFrame,
    *,
    prompt_version: str,
    config: Config,
) -> RunResult:
    """Run one prompt version over the eval set with tracing and scoring."""
    log.info("run_version prompt_version=%s examples=%s", prompt_version, len(examples))
    llm = get_llm(
        prompt_version=prompt_version,
        seed=config.seed,
        cost_per_1k_tokens=config.cost_per_1k_tokens,
    )
    scorers = default_scorers()
    tracer = Tracer(seed=config.seed + (1 if prompt_version == "v1" else 2))
    output_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []

    for example in examples.to_dict("records"):
        attrs = {
            "example_id": example["example_id"],
            "intent": example["intent"],
            "prompt_version": prompt_version,
        }
        with tracer.start_span("eval.example", attrs) as root_span:
            with tracer.start_span("llm.generate", attrs) as llm_span:
                output = llm.generate(example["user_message"])
                out = output.as_dict()
                llm_span.set_attribute("predicted_intent", output.intent)
                llm_span.set_attribute("latency_ms", output.latency_ms)
                llm_span.set_attribute("cost_usd", output.cost_usd)
                llm_span.set_attribute("total_tokens", output.total_tokens)
                llm_span.set_attribute("prompt_tokens", output.prompt_tokens)
                llm_span.set_attribute("completion_tokens", output.completion_tokens)
                root_span.set_attribute("predicted_intent", output.intent)
                root_span.set_attribute("latency_ms", output.latency_ms)
                root_span.set_attribute("cost_usd", output.cost_usd)
                root_span.set_attribute("total_tokens", output.total_tokens)

            row = {
                "example_id": example["example_id"],
                "intent": example["intent"],
                "gold_intent": example["intent"],
                "predicted_intent": output.intent,
                "prompt_version": prompt_version,
                "user_message": example["user_message"],
                "reply": output.reply,
                "prompt_tokens": output.prompt_tokens,
                "completion_tokens": output.completion_tokens,
                "total_tokens": output.total_tokens,
                "latency_ms": output.latency_ms,
                "cost_usd": output.cost_usd,
            }
            output_rows.append(row)

            metric_scores: dict[str, float] = {}
            with tracer.start_span("scorers.run", attrs):
                for scorer in scorers:
                    score_attrs = {**attrs, "metric": scorer.name}
                    with tracer.start_span(f"score.{scorer.name}", score_attrs) as score_span:
                        score = float(scorer.score(example, out))
                        score = max(0.0, min(1.0, score))
                        score_span.set_attribute("score", score)
                    metric_scores[scorer.name] = score
                    score_rows.append(
                        {
                            "example_id": example["example_id"],
                            "intent": example["intent"],
                            "prompt_version": prompt_version,
                            "metric": scorer.name,
                            "score": score,
                        }
                    )

            overall = float(np.mean([metric_scores[name] for name in CORE_METRICS]))
            latency_score = _latency_score(output.latency_ms, config.latency_slo_ms)
            cost_score = _cost_score(output.total_tokens)
            extra_scores = {
                "overall_score": overall,
                "latency_slo_score": latency_score,
                "cost_efficiency_score": cost_score,
            }
            for metric, score in extra_scores.items():
                with tracer.start_span(
                    f"score.{metric}", {**attrs, "metric": metric, "score": score}
                ):
                    pass
                score_rows.append(
                    {
                        "example_id": example["example_id"],
                        "intent": example["intent"],
                        "prompt_version": prompt_version,
                        "metric": metric,
                        "score": score,
                    }
                )

    outputs = pd.DataFrame(output_rows)
    scores = pd.DataFrame(score_rows)
    aggregate = aggregate_scores(scores, config=config)
    trace_frame = tracer.to_frame()
    return RunResult(
        prompt_version=prompt_version,
        outputs=outputs,
        scores=scores,
        aggregate=aggregate,
        latency_summary=_latency_summary(outputs["latency_ms"], config.latency_slo_ms),
        cost_summary=_cost_summary(outputs),
        trace_frame=trace_frame,
    )


def aggregate_scores(scores: pd.DataFrame, *, config: Config) -> pd.DataFrame:
    """Aggregate every metric with the bootstrap CI anchor."""
    rows = []
    for i, (metric, group) in enumerate(scores.groupby("metric", sort=True)):
        interval = bootstrap_ci(
            group["score"].to_numpy(dtype=float),
            iters=config.bootstrap_iters,
            seed=config.seed + i,
        )
        data = interval.as_dict()
        data.update({"metric": metric, "n": int(group.shape[0])})
        rows.append(data)
    return pd.DataFrame(rows).sort_values("metric").reset_index(drop=True)


def compare_versions(
    baseline: RunResult, candidate: RunResult, *, config: Config
) -> pd.DataFrame:
    """Compare prompt versions with the paired bootstrap regression test."""
    left = baseline.scores.rename(columns={"score": "score_a"})
    right = candidate.scores.rename(columns={"score": "score_b"})
    merged = left.merge(
        right,
        on=["example_id", "metric"],
        suffixes=("_a_meta", "_b_meta"),
        validate="one_to_one",
    ).sort_values(["metric", "example_id"])
    rows: list[dict[str, Any]] = []
    for i, (metric, group) in enumerate(merged.groupby("metric", sort=True)):
        result = paired_bootstrap_test(
            group["score_a"].to_numpy(dtype=float),
            group["score_b"].to_numpy(dtype=float),
            metric=metric,
            iters=config.bootstrap_iters,
            seed=config.seed + 100 + i,
            higher_is_better=True,
        )
        rows.append(result.as_dict())
    return pd.DataFrame(rows).sort_values("metric").reset_index(drop=True)


def _latency_score(latency_ms: float, slo_ms: float) -> float:
    if latency_ms <= slo_ms:
        return 1.0
    return max(0.0, 1.0 - ((latency_ms - slo_ms) / slo_ms))


def _cost_score(total_tokens: int) -> float:
    return max(0.0, min(1.0, 1.0 - (float(total_tokens) / 500.0)))


def _latency_summary(values: pd.Series, slo_ms: float) -> dict[str, float]:
    arr = values.to_numpy(dtype=float)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.quantile(arr, 0.50)), 3),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 3),
        "p99_ms": round(float(np.quantile(arr, 0.99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "slo_ms": float(slo_ms),
        "slo_pass_rate": round(float((arr <= slo_ms).mean()), 4),
    }


def _cost_summary(outputs: pd.DataFrame) -> dict[str, float]:
    total = float(outputs["cost_usd"].sum())
    n = max(1, int(outputs.shape[0]))
    return {
        "total_cost_usd": round(total, 6),
        "mean_cost_usd": round(float(outputs["cost_usd"].mean()), 8),
        "cost_per_1k_examples_usd": round((total / n) * 1000.0, 4),
        "mean_total_tokens": round(float(outputs["total_tokens"].mean()), 3),
    }
