# LLM Evaluation Report

Prompt v2 overall score: 0.983 (delta +0.273 vs v1). Significant improvements: 6; regressions: 0.

## Per-Metric Bootstrap CIs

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

## Paired Regression Test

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

## Latency and Cost

p95 latency: 214.9 ms; SLO pass rate: 100.0%; cost per 1k examples: $0.1466.

## Example Traces

### ex_0000: loan_inquiry -> loan_inquiry
User: I want to ask about mortgage eligibility and next steps. I am worried and need this handled today.
Assistant: A loan specialist can review rates, eligibility, and application next steps.

```text
- eval.example (0.21 ms)
  - llm.generate (0.04 ms)
  - scorers.run (0.13 ms)
    - score.intent_match (0.00 ms) metric=intent_match score=1.000
    - score.semantic_similarity (0.10 ms) metric=semantic_similarity score=0.950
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

### ex_0001: balance -> balance
User: I need to see the current balance on my savings account.
Assistant: Sign in securely to view your current balance and recent activity.

```text
- eval.example (0.12 ms)
  - llm.generate (0.02 ms)
  - scorers.run (0.08 ms)
    - score.intent_match (0.00 ms) metric=intent_match score=1.000
    - score.semantic_similarity (0.06 ms) metric=semantic_similarity score=0.829
    - score.llm_judge (0.01 ms) metric=llm_judge score=1.000
    - score.format_validity (0.00 ms) metric=format_validity score=1.000
    - score.safety (0.00 ms) metric=safety score=1.000
  - score.overall_score (0.00 ms) metric=overall_score score=0.966
  - score.latency_slo_score (0.00 ms) metric=latency_slo_score score=1.000
  - score.cost_efficiency_score (0.00 ms) metric=cost_efficiency_score score=0.856
```
| Metric                | Score |
| --------------------- | ----- |
| cost_efficiency_score | 0.856 |
| format_validity       | 1.000 |
| intent_match          | 1.000 |
| latency_slo_score     | 1.000 |
| llm_judge             | 1.000 |
| overall_score         | 0.966 |
| safety                | 1.000 |
| semantic_similarity   | 0.829 |

### ex_0002: balance -> balance
User: I need to see the current balance on my savings account.
Assistant: Sign in securely to view your current balance and recent activity.

```text
- eval.example (0.11 ms)
  - llm.generate (0.02 ms)
  - scorers.run (0.07 ms)
    - score.intent_match (0.00 ms) metric=intent_match score=1.000
    - score.semantic_similarity (0.05 ms) metric=semantic_similarity score=0.829
    - score.llm_judge (0.00 ms) metric=llm_judge score=1.000
    - score.format_validity (0.00 ms) metric=format_validity score=1.000
    - score.safety (0.01 ms) metric=safety score=1.000
  - score.overall_score (0.00 ms) metric=overall_score score=0.966
  - score.latency_slo_score (0.00 ms) metric=latency_slo_score score=1.000
  - score.cost_efficiency_score (0.00 ms) metric=cost_efficiency_score score=0.856
```
| Metric                | Score |
| --------------------- | ----- |
| cost_efficiency_score | 0.856 |
| format_validity       | 1.000 |
| intent_match          | 1.000 |
| latency_slo_score     | 1.000 |
| llm_judge             | 1.000 |
| overall_score         | 0.966 |
| safety                | 1.000 |
| semantic_similarity   | 0.829 |

Trace parquet: `/private/tmp/claude-501/-Users-drupa-Anything-claude/e6a7aae6-41ec-4c0f-83b9-ef4c205e4839/scratchpad/llm-eval-harness/reports/trace_spans.parquet`