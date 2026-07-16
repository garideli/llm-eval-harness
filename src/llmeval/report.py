"""Markdown and JSON report generation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from llmeval.config import Config
from llmeval.eval.runner import RunResult


def render_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a GitHub-flavored markdown table without extra dependencies."""
    string_rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in string_rows))
        for i in range(len(headers))
    ]
    header = "| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body = [
        "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        for row in string_rows
    ]
    return "\n".join([header, sep, *body])


def write_report(
    *,
    config: Config,
    baseline: RunResult,
    candidate: RunResult,
    comparison: pd.DataFrame,
    trace_frame: pd.DataFrame,
) -> dict[str, Any]:
    """Write eval_report.md, eval_metrics.json, and trace_spans.parquet."""
    config.paths.ensure()
    trace_path = config.paths.reports / "trace_spans.parquet"
    trace_frame.to_parquet(trace_path, index=False)

    metrics_payload = build_metrics_payload(config, baseline, candidate, comparison)
    metrics_path = config.paths.reports / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    report_path = config.paths.reports / "eval_report.md"
    report_path.write_text(
        build_markdown_report(config, baseline, candidate, comparison, trace_frame),
        encoding="utf-8",
    )
    return metrics_payload


def build_metrics_payload(
    config: Config, baseline: RunResult, candidate: RunResult, comparison: pd.DataFrame
) -> dict[str, Any]:
    """Build the machine-readable metrics payload."""
    return {
        "config": config.as_dict(),
        "versions": {
            baseline.prompt_version: {
                "aggregate": baseline.aggregate.to_dict(orient="records"),
                "latency": baseline.latency_summary,
                "cost": baseline.cost_summary,
            },
            candidate.prompt_version: {
                "aggregate": candidate.aggregate.to_dict(orient="records"),
                "latency": candidate.latency_summary,
                "cost": candidate.cost_summary,
            },
        },
        "comparison": comparison.to_dict(orient="records"),
        "headline": headline_metrics(baseline, candidate, comparison),
    }


def headline_metrics(
    baseline: RunResult, candidate: RunResult, comparison: pd.DataFrame
) -> dict[str, Any]:
    """Summarize the run for README/report callouts."""
    v1_overall = _mean_for(baseline.aggregate, "overall_score")
    v2_overall = _mean_for(candidate.aggregate, "overall_score")
    improvements = comparison[
        (comparison["significant"] == True) & (comparison["direction"] == "improvement")
    ]
    regressions = comparison[
        (comparison["significant"] == True) & (comparison["direction"] == "regression")
    ]
    judge = candidate.scores[candidate.scores["metric"] == "llm_judge"][
        ["example_id", "score"]
    ]
    intent = candidate.scores[candidate.scores["metric"] == "intent_match"][
        ["example_id", "score"]
    ]
    judge_agreement = float(
        judge.merge(intent, on="example_id", suffixes=("_judge", "_intent"))
        .assign(judge_pass=lambda df: df["score_judge"] >= 0.75)
        .assign(intent_pass=lambda df: df["score_intent"] == 1.0)
        .pipe(lambda df: (df["judge_pass"] == df["intent_pass"]).mean())
    )
    return {
        "overall_v1": round(v1_overall, 4),
        "overall_v2": round(v2_overall, 4),
        "overall_delta": round(v2_overall - v1_overall, 4),
        "significant_improvements": int(improvements.shape[0]),
        "significant_regressions": int(regressions.shape[0]),
        "p95_latency_ms": candidate.latency_summary["p95_ms"],
        "cost_per_1k_examples_usd": candidate.cost_summary["cost_per_1k_examples_usd"],
        "judge_vs_label_agreement": round(judge_agreement, 4),
    }


def build_markdown_report(
    config: Config,
    baseline: RunResult,
    candidate: RunResult,
    comparison: pd.DataFrame,
    trace_frame: pd.DataFrame,
) -> str:
    """Build the human-readable markdown report."""
    metric_table = metric_ci_table(candidate.aggregate)
    regression_table = regression_markdown_table(comparison)
    examples = example_trace_sections(candidate, trace_frame, limit=3)
    headline = headline_metrics(baseline, candidate, comparison)
    return "\n\n".join(
        [
            "# LLM Evaluation Report",
            (
                f"Prompt v2 overall score: {headline['overall_v2']:.3f} "
                f"(delta {headline['overall_delta']:+.3f} vs v1). "
                f"Significant improvements: {headline['significant_improvements']}; "
                f"regressions: {headline['significant_regressions']}."
            ),
            "## Per-Metric Bootstrap CIs\n\n" + metric_table,
            "## Paired Regression Test\n\n" + regression_table,
            (
                "## Latency and Cost\n\n"
                f"p95 latency: {candidate.latency_summary['p95_ms']:.1f} ms; "
                f"SLO pass rate: {candidate.latency_summary['slo_pass_rate']:.1%}; "
                f"cost per 1k examples: ${candidate.cost_summary['cost_per_1k_examples_usd']:.4f}."
            ),
            "## Example Traces\n\n" + "\n\n".join(examples),
            f"Trace parquet: `{config.paths.reports / 'trace_spans.parquet'}`",
        ]
    )


def metric_ci_table(aggregate: pd.DataFrame) -> str:
    rows = []
    for row in aggregate.sort_values("metric").to_dict("records"):
        rows.append(
            [
                row["metric"],
                f"{row['mean']:.3f}",
                f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]",
                row["n"],
            ]
        )
    return render_table(["Metric", "Mean", "95% CI", "N"], rows)


def regression_markdown_table(comparison: pd.DataFrame) -> str:
    rows = []
    for row in comparison.sort_values("metric").to_dict("records"):
        rows.append(
            [
                row["metric"],
                f"{row['mean_a']:.3f}",
                f"{row['mean_b']:.3f}",
                f"{row['delta']:+.3f}",
                f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]",
                "yes" if row["significant"] else "no",
                row["direction"],
            ]
        )
    return render_table(
        ["Metric", "v1", "v2", "Delta", "95% CI", "Significant", "Direction"], rows
    )


def example_trace_sections(
    result: RunResult, trace_frame: pd.DataFrame, *, limit: int = 3
) -> list[str]:
    examples = result.outputs.head(limit).to_dict("records")
    sections: list[str] = []
    for example in examples:
        example_id = example["example_id"]
        spans = trace_frame[
            (trace_frame["example_id"] == example_id)
            & (trace_frame["prompt_version"] == result.prompt_version)
        ]
        gold = example.get("gold_intent", example.get("intent"))
        predicted = example.get("predicted_intent", example.get("intent"))
        lines = [f"### {example_id}: {gold} -> {predicted}"]
        lines.append(f"User: {example['user_message']}")
        lines.append(f"Assistant: {example['reply']}")
        lines.append("")
        lines.append("```text")
        for line in _span_tree_lines(spans):
            lines.append(line)
        lines.append("```")
        score_rows = (
            result.scores[result.scores["example_id"] == example_id]
            .sort_values("metric")
            .to_dict("records")
        )
        lines.append(
            render_table(
                ["Metric", "Score"],
                [[row["metric"], f"{row['score']:.3f}"] for row in score_rows],
            )
        )
        sections.append("\n".join(lines))
    return sections


def _span_tree_lines(spans: pd.DataFrame) -> list[str]:
    if spans.empty:
        return ["(no spans)"]
    by_parent: dict[str | None, list[dict[str, Any]]] = {}
    for row in spans.sort_values("start_time_unix_nano").to_dict("records"):
        by_parent.setdefault(row["parent_span_id"], []).append(row)

    lines: list[str] = []

    def visit(parent_id: str | None, depth: int) -> None:
        for row in by_parent.get(parent_id, []):
            metric = f" metric={row['metric']}" if pd.notna(row.get("metric")) else ""
            score = f" score={row['score']:.3f}" if pd.notna(row.get("score")) else ""
            lines.append(
                f"{'  ' * depth}- {row['name']} ({row['duration_ms']:.2f} ms){metric}{score}"
            )
            visit(row["span_id"], depth + 1)

    visit(None, 0)
    return lines


def _mean_for(aggregate: pd.DataFrame, metric: str) -> float:
    match = aggregate[aggregate["metric"] == metric]
    if match.empty:
        return float("nan")
    return float(match.iloc[0]["mean"])
