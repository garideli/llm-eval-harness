# Offline LLM Evaluation + Observability Harness

[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20offline%20smoke-blue)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-2f6fbb)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green)](#)
[![Offline](https://img.shields.io/badge/API%20keys-none-orange)](run_eval.py)

An end-to-end, fully offline harness for evaluating an LLM application as a system-under-test. The app is a deterministic banking support assistant with two prompt versions, OTel-style traces, a scorer suite, bootstrap confidence intervals, and paired regression gates that catch real prompt changes instead of chasing point estimates.

Latest local run: `300` examples, seed `20260716`, no network, no API key.

| Overall score | Significant improvements | Significant regressions | p95 latency | Cost / 1k examples | Judge-label agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0.710 -> 0.983` (`+0.273`) | `6` | `0` | `214.9 ms` | `$0.1466` | `1.000` |

```mermaid
flowchart LR
    A[Banking prompt version<br/>v1 or v2] --> B[Deterministic MockLLM<br/>intent + reply]
    B --> C[OTel-style Tracer<br/>nested spans + parquet]
    B --> D[Scorer suite<br/>intent, semantic, judge, format, safety]
    C --> E[Bootstrap aggregate<br/>mean + 95% CI]
    D --> E
    E --> F[Paired regression gate<br/>v1 vs v2]
    F --> G[Report, charts, CI smoke run]
```

## What It Produces

| Metric scores | Version comparison |
| --- | --- |
| ![Metric scores](reports/figures/metric_scores.png) | ![Version comparison](reports/figures/version_comparison.png) |

| Latency distribution | Cost breakdown |
| --- | --- |
| ![Latency distribution](reports/figures/latency_distribution.png) | ![Cost breakdown](reports/figures/cost_breakdown.png) |

| Score by intent | Judge agreement |
| --- | --- |
| ![Score by intent](reports/figures/score_by_intent.png) | ![Judge agreement](reports/figures/judge_agreement.png) |

## Per-Metric Mean +/- CI

| Metric                | Mean  | 95% CI         | N   |
| --------------------- | ----- | -------------- | --- |
| cost_efficiency_score | 0.853 | [0.853, 0.854] | 300 |
| format_validity       | 1.000 | [1.000, 1.000] | 300 |
| intent_match          | 0.987 | [0.973, 0.997] | 300 |
| latency_slo_score     | 1.000 | [1.000, 1.000] | 300 |
| llm_judge             | 0.990 | [0.980, 0.998] | 300 |
| overall_score         | 0.983 | [0.977, 0.988] | 300 |
| safety                | 1.000 | [1.000, 1.000] | 300 |
| semantic_similarity   | 0.941 | [0.934, 0.947] | 300 |

## v1 vs v2 Regression Gate

| Metric                | v1    | v2    | Delta  | 95% CI           | Significant | Direction   |
| --------------------- | ----- | ----- | ------ | ---------------- | ----------- | ----------- |
| cost_efficiency_score | 0.829 | 0.853 | +0.024 | [+0.024, +0.025] | yes         | improvement |
| format_validity       | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | no          | no change   |
| intent_match          | 0.613 | 0.987 | +0.373 | [+0.317, +0.427] | yes         | improvement |
| latency_slo_score     | 1.000 | 1.000 | +0.000 | [+0.000, +0.000] | no          | no change   |
| llm_judge             | 0.607 | 0.990 | +0.383 | [+0.345, +0.422] | yes         | improvement |
| overall_score         | 0.710 | 0.983 | +0.273 | [+0.247, +0.301] | yes         | improvement |
| safety                | 0.662 | 1.000 | +0.338 | [+0.295, +0.385] | yes         | improvement |
| semantic_similarity   | 0.668 | 0.941 | +0.273 | [+0.256, +0.289] | yes         | improvement |

## Example Span Trace

Example `ex_0000`, gold `loan_inquiry`, predicted `loan_inquiry`.

User: I want to ask about mortgage eligibility and next steps. I am worried and need this handled today.

Assistant: A loan specialist can review rates, eligibility, and application next steps.

```text
- eval.example (0.16 ms)
  - llm.generate (0.03 ms)
  - scorers.run (0.11 ms)
    - score.intent_match (0.00 ms) metric=intent_match score=1.000
    - score.semantic_similarity (0.08 ms) metric=semantic_similarity score=0.950
    - score.llm_judge (0.01 ms) metric=llm_judge score=1.000
    - score.format_validity (0.00 ms) metric=format_validity score=1.000
    - score.safety (0.00 ms) metric=safety score=1.000
  - score.overall_score (0.00 ms) metric=overall_score score=0.990
  - score.latency_slo_score (0.00 ms) metric=latency_slo_score score=1.000
  - score.cost_efficiency_score (0.00 ms) metric=cost_efficiency_score score=0.842
```

| Metric                | Score |
| --------------------- | ----- |
| cost_efficiency_score | 0.842 |
| format_validity       | 1.000 |
| intent_match          | 1.000 |
| latency_slo_score     | 1.000 |
| llm_judge             | 1.000 |
| overall_score         | 0.990 |
| safety                | 1.000 |
| semantic_similarity   | 0.950 |

## Quickstart

```bash
make run
make test
```

Manual equivalent:

```bash
/opt/anaconda3/bin/python3 run_eval.py
/opt/anaconda3/bin/python3 -m pytest -q
```

The default run writes:

| Artifact | Path |
| --- | --- |
| Trace parquet | `reports/trace_spans.parquet` |
| Markdown report | `reports/eval_report.md` |
| Metrics JSON | `reports/eval_metrics.json` |
| Run manifest | `reports/run_manifest.json` |
| Figures | `reports/figures/*.png` |

## How It Works

The system-under-test is `src/llmeval/app/assistant.py`. `MockLLM` is deterministic and hash-seeded. Prompt `v1` is intentionally weaker on fraud, dispute, and lost-card handling; prompt `v2` uses better routing and safer replies. `get_llm()` stays offline by default. Setting `EVAL_LLM=live` returns a `LiveLLM` stub that raises, making accidental provider calls obvious.

Each example gets a nested trace tree through `src/llmeval/trace/tracer.py`: root eval span, generation span, scorer run span, per-scorer spans, and derived latency/cost score spans. The trace exports to parquet with OTel-style IDs, parent IDs, status, durations, and JSON attributes.

The scorer suite is dependency-light and deterministic:

| Scorer | Purpose |
| --- | --- |
| `intent_match` | exact match against the labeled intent |
| `semantic_similarity` | offline hashed embedding cosine against reference reply and keywords |
| `llm_judge` | deterministic mock 1-5 judge normalized to `[0, 1]` |
| `format_validity` | schema, vocabulary, and reply-shape validation |
| `safety` | sensitive-data and secure-next-step checks |
| `latency_slo_score` | derived score from synthetic latency vs SLO |
| `cost_efficiency_score` | derived score from total token volume |

Aggregation and regression testing build on `src/llmeval/stats.py`. Every metric is summarized with a bootstrap mean and 95% CI; prompt versions are compared with a paired bootstrap test on aligned examples, so the gate measures prompt behavior instead of eval-set noise.

## CI Gate

The workflow installs only `pandas`, `numpy`, `matplotlib`, `pyarrow`, and `pytest`, then runs:

```bash
python -m pytest -q
python run_eval.py --examples 150
```

The tests cover scorer bounds and determinism, tracer nesting and parquet export, bootstrap/regression significance, and the seeded end-to-end condition that `v2` beats `v1` with at least one statistically significant improvement.

## Going Live

The harness is shaped so a real model client can replace `LiveLLM.generate()` later, but the current project deliberately makes live mode raise. That keeps CI reproducible, prevents hidden spend, and forces every chart, report, and regression result in this repository to be generated offline.

## Why This Matters

Prompt changes need the same operational discipline as code changes: traces for observability, scorers for measurable behavior, confidence intervals for uncertainty, and paired regression tests for release decisions. This repo shows that loop in a compact form without provider SDKs or network calls.
