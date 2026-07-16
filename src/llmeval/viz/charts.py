"""Matplotlib chart generation for the eval storefront."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from llmeval.config import Config
from llmeval.eval.runner import RunResult

FIGURE_FILES = [
    "metric_scores.png",
    "version_comparison.png",
    "latency_distribution.png",
    "cost_breakdown.png",
    "score_by_intent.png",
    "judge_agreement.png",
]

PALETTE = {
    "blue": "#2f6fbb",
    "orange": "#d9822b",
    "green": "#2a9d8f",
    "red": "#b23a48",
    "gray": "#5f6b7a",
    "light": "#eef2f7",
}


def build_all_charts(
    baseline: RunResult,
    candidate: RunResult,
    comparison: pd.DataFrame,
    *,
    config: Config,
) -> list[Path]:
    """Write the six required PNG charts."""
    out_dir = config.paths.figures
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _metric_scores(candidate, out_dir / "metric_scores.png"),
        _version_comparison(baseline, candidate, comparison, out_dir / "version_comparison.png"),
        _latency_distribution(candidate, config, out_dir / "latency_distribution.png"),
        _cost_breakdown(candidate, out_dir / "cost_breakdown.png"),
        _score_by_intent(candidate, out_dir / "score_by_intent.png"),
        _judge_agreement(candidate, out_dir / "judge_agreement.png"),
    ]
    return paths


def _style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#d9dee8", linewidth=0.8, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#aab2bd")
    ax.spines["bottom"].set_color("#aab2bd")
    ax.tick_params(colors="#30363d", labelsize=9)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _metric_scores(result: RunResult, path: Path) -> Path:
    agg = result.aggregate.sort_values("mean")
    y = np.arange(len(agg))
    err_low = agg["mean"] - agg["ci_low"]
    err_high = agg["ci_high"] - agg["mean"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(y, agg["mean"], color=PALETTE["blue"], alpha=0.88)
    ax.errorbar(
        agg["mean"],
        y,
        xerr=np.vstack([err_low, err_high]),
        fmt="none",
        ecolor="#222222",
        elinewidth=1.2,
        capsize=3,
    )
    ax.set_yticks(y, agg["metric"])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Mean score with 95% bootstrap CI")
    ax.set_title("Prompt v2 metric scores")
    _style(ax)
    return _save(fig, path)


def _version_comparison(
    baseline: RunResult, candidate: RunResult, comparison: pd.DataFrame, path: Path
) -> Path:
    a = baseline.aggregate[["metric", "mean"]].rename(columns={"mean": "v1"})
    b = candidate.aggregate[["metric", "mean"]].rename(columns={"mean": "v2"})
    merged = a.merge(b, on="metric").merge(
        comparison[["metric", "significant", "direction"]], on="metric"
    )
    x = np.arange(len(merged))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.bar(x - width / 2, merged["v1"], width, label="v1", color=PALETTE["gray"])
    ax.bar(x + width / 2, merged["v2"], width, label="v2", color=PALETTE["green"])
    for i, row in merged.iterrows():
        if bool(row["significant"]):
            marker = "*" if row["direction"] == "improvement" else "!"
            ax.text(i, max(row["v1"], row["v2"]) + 0.035, marker, ha="center", fontsize=13)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x, merged["metric"], rotation=30, ha="right")
    ax.set_ylabel("Mean score")
    ax.set_title("Prompt v1 vs v2 paired comparison")
    ax.legend(frameon=False, ncols=2)
    _style(ax)
    return _save(fig, path)


def _latency_distribution(result: RunResult, config: Config, path: Path) -> Path:
    lat = result.outputs["latency_ms"].to_numpy(dtype=float)
    p50, p95, p99 = np.quantile(lat, [0.5, 0.95, 0.99])
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.hist(lat, bins=24, color=PALETTE["blue"], alpha=0.82, edgecolor="white")
    for value, label, color in [
        (p50, "p50", PALETTE["green"]),
        (p95, "p95", PALETTE["orange"]),
        (p99, "p99", PALETTE["red"]),
        (config.latency_slo_ms, "SLO", "#111111"),
    ]:
        ax.axvline(value, color=color, linewidth=1.8, linestyle="--")
        ax.text(value, ax.get_ylim()[1] * 0.92, label, rotation=90, va="top", ha="right")
    ax.set_xlabel("Synthetic latency (ms)")
    ax.set_ylabel("Examples")
    ax.set_title("Prompt v2 latency distribution")
    _style(ax)
    return _save(fig, path)


def _cost_breakdown(result: RunResult, path: Path) -> Path:
    grouped = (
        result.outputs.groupby("intent", sort=True)
        .agg(mean_cost_usd=("cost_usd", "mean"), mean_tokens=("total_tokens", "mean"))
        .reset_index()
    )
    x = np.arange(len(grouped))
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    ax.bar(x, grouped["mean_cost_usd"] * 1_000_000, color=PALETTE["orange"], alpha=0.88)
    ax.set_xticks(x, grouped["intent"], rotation=30, ha="right")
    ax.set_ylabel("Mean cost per example (micro-USD)")
    ax.set_title("Prompt v2 token cost by intent")
    _style(ax)
    ax2 = ax.twinx()
    ax2.plot(x, grouped["mean_tokens"], color=PALETTE["blue"], marker="o", linewidth=1.8)
    ax2.set_ylabel("Mean tokens")
    ax2.spines["top"].set_visible(False)
    return _save(fig, path)


def _score_by_intent(result: RunResult, path: Path) -> Path:
    metrics = [
        "intent_match",
        "semantic_similarity",
        "llm_judge",
        "format_validity",
        "safety",
        "overall_score",
    ]
    data = result.scores[result.scores["metric"].isin(metrics)]
    pivot = data.pivot_table(
        index="metric", columns="intent", values="score", aggfunc="mean"
    ).reindex(metrics)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    image = ax.imshow(pivot.to_numpy(dtype=float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)), pivot.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index)
    ax.set_title("Prompt v2 score heatmap by gold intent")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white")
    fig.colorbar(image, ax=ax, shrink=0.82, label="Mean score")
    return _save(fig, path)


def _judge_agreement(result: RunResult, path: Path) -> Path:
    judge = result.scores[result.scores["metric"] == "llm_judge"][
        ["example_id", "score"]
    ].rename(columns={"score": "judge_score"})
    intent = result.scores[result.scores["metric"] == "intent_match"][
        ["example_id", "score"]
    ].rename(columns={"score": "intent_match"})
    merged = judge.merge(intent, on="example_id")
    grouped = (
        merged.groupby("judge_score", sort=True)
        .agg(intent_accuracy=("intent_match", "mean"), n=("intent_match", "size"))
        .reset_index()
    )
    x = np.arange(len(grouped))
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.bar(x, grouped["intent_accuracy"], color=PALETTE["green"], alpha=0.9)
    ax.set_xticks(x, [f"{v:.2f}" for v in grouped["judge_score"]])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Mock judge normalized score")
    ax.set_ylabel("Intent-match rate")
    ax.set_title("Judge score calibration against intent match")
    for i, row in grouped.iterrows():
        ax.text(i, row["intent_accuracy"] + 0.025, f"n={int(row['n'])}", ha="center", fontsize=8)
    _style(ax)
    return _save(fig, path)
