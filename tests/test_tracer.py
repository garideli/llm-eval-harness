from __future__ import annotations

import pandas as pd

from llmeval.trace.tracer import Tracer


def test_spans_nest_and_export(tmp_path) -> None:
    tracer = Tracer(seed=1)
    with tracer.start_span("root", {"example_id": "ex_1"}) as root:
        with tracer.start_span("child", {"metric": "intent_match", "score": 1.0}):
            pass
    frame = tracer.to_frame()
    assert set(
        [
            "trace_id",
            "span_id",
            "parent_span_id",
            "name",
            "duration_ms",
            "status_code",
            "attributes_json",
        ]
    ).issubset(frame.columns)
    assert (frame["duration_ms"] >= 0).all()
    child = frame[frame["name"] == "child"].iloc[0]
    assert child["parent_span_id"] == root.span_id

    path = tmp_path / "spans.parquet"
    tracer.export_parquet(path)
    exported = pd.read_parquet(path)
    assert exported.shape[0] == 2
