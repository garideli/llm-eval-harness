#!/usr/bin/env python3
"""Run the offline LLM evaluation harness end to end."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from llmeval.app.dataset import generate_dataset
from llmeval.config import Config, Paths
from llmeval.eval.runner import compare_versions, run_version
from llmeval.logging_utils import configure_logging, get_logger
from llmeval.report import write_report
from llmeval.viz.charts import build_all_charts

log = get_logger("run_eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=int, default=300, help="Number of eval examples.")
    parser.add_argument("--seed", type=int, default=20260716, help="Deterministic random seed.")
    parser.add_argument(
        "--bootstrap-iters",
        type=int,
        default=2500,
        help="Bootstrap resamples for CIs and paired tests.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    started = time.perf_counter()
    config = Config(
        seed=args.seed,
        n_examples=args.examples,
        bootstrap_iters=args.bootstrap_iters,
        paths=Paths(root=ROOT),
    )
    config.ensure_paths()

    examples = generate_dataset(n=config.n_examples, seed=config.seed)
    v1 = run_version(examples, prompt_version="v1", config=config)
    v2 = run_version(examples, prompt_version="v2", config=config)
    comparison = compare_versions(v1, v2, config=config)
    trace_frame = pd.concat([v1.trace_frame, v2.trace_frame], ignore_index=True)

    figure_paths = build_all_charts(v1, v2, comparison, config=config)
    metrics_payload = write_report(
        config=config,
        baseline=v1,
        candidate=v2,
        comparison=comparison,
        trace_frame=trace_frame,
    )
    manifest = {
        "config": config.as_dict(),
        "counts": {
            "examples": int(examples.shape[0]),
            "spans": int(trace_frame.shape[0]),
            "figures": len(figure_paths),
        },
        "artifacts": {
            "trace_spans": str(config.paths.reports / "trace_spans.parquet"),
            "eval_report": str(config.paths.reports / "eval_report.md"),
            "eval_metrics": str(config.paths.reports / "eval_metrics.json"),
            "figures": [str(path) for path in figure_paths],
        },
        "versions": metrics_payload["versions"],
        "comparison": metrics_payload["comparison"],
        "headline": metrics_payload["headline"],
        "timings": {"wall_seconds": round(time.perf_counter() - started, 3)},
    }
    manifest_path = config.paths.reports / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    improvements = comparison[
        (comparison["significant"] == True) & (comparison["direction"] == "improvement")
    ]["metric"].tolist()
    regressions = comparison[
        (comparison["significant"] == True) & (comparison["direction"] == "regression")
    ]["metric"].tolist()
    headline = metrics_payload["headline"]
    print(
        "Evaluation complete: "
        f"overall {headline['overall_v1']:.3f} -> {headline['overall_v2']:.3f} "
        f"({headline['overall_delta']:+.3f}); "
        f"significant improvements={improvements}; "
        f"significant regressions={regressions}; "
        f"p95 latency={headline['p95_latency_ms']:.1f} ms; "
        f"cost/1k examples=${headline['cost_per_1k_examples_usd']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
