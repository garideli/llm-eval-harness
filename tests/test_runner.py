from __future__ import annotations

from llmeval.app.dataset import generate_dataset
from llmeval.config import Config, Paths
from llmeval.eval.runner import compare_versions, run_version


def test_runner_v2_beats_v1_with_significant_improvement(tmp_path) -> None:
    config = Config(
        seed=20260716,
        n_examples=180,
        bootstrap_iters=1200,
        paths=Paths(root=tmp_path),
    )
    examples = generate_dataset(config.n_examples, config.seed)
    v1 = run_version(examples, prompt_version="v1", config=config)
    v2 = run_version(examples, prompt_version="v2", config=config)
    comparison = compare_versions(v1, v2, config=config)

    v1_overall = float(v1.aggregate[v1.aggregate["metric"] == "overall_score"]["mean"].iloc[0])
    v2_overall = float(v2.aggregate[v2.aggregate["metric"] == "overall_score"]["mean"].iloc[0])
    assert v2_overall > v1_overall
    assert (
        (comparison["significant"] == True)
        & (comparison["direction"] == "improvement")
    ).any()
