"""A tiny OTel-style tracer with parquet export."""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


@dataclass
class Span:
    """A minimal OpenTelemetry-style span."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_time_unix_nano: int
    end_time_unix_nano: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status_code: str = "OK"

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    @property
    def duration_ms(self) -> float:
        end = self.end_time_unix_nano or time.time_ns()
        return max(0.0, (end - self.start_time_unix_nano) / 1_000_000.0)

    def finish(self) -> None:
        self.end_time_unix_nano = time.time_ns()

    def as_record(self) -> dict[str, Any]:
        attrs = dict(self.attributes)
        record: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "start_time_unix_nano": self.start_time_unix_nano,
            "end_time_unix_nano": self.end_time_unix_nano,
            "duration_ms": self.duration_ms,
            "status_code": self.status_code,
            "attributes_json": json.dumps(attrs, sort_keys=True),
        }
        for key in [
            "example_id",
            "prompt_version",
            "intent",
            "predicted_intent",
            "metric",
            "score",
            "latency_ms",
            "cost_usd",
            "total_tokens",
        ]:
            record[key] = attrs.get(key)
        return record


class Tracer:
    """Build a nested tree of spans and export it as a dataframe/parquet file."""

    def __init__(self, *, seed: int = 20260716) -> None:
        self.seed = seed
        self._stack: list[Span] = []
        self._spans: list[Span] = []
        self._next_span = 0
        self._next_trace = 0

    @contextlib.contextmanager
    def start_span(
        self, name: str, attributes: dict[str, Any] | None = None
    ) -> Iterator[Span]:
        """Start a span nested under the current span, if any."""
        parent = self._stack[-1] if self._stack else None
        if parent is None:
            trace_id = self._make_id("trace", self._next_trace)
            self._next_trace += 1
        else:
            trace_id = parent.trace_id
        span = Span(
            name=name,
            trace_id=trace_id,
            span_id=self._make_id("span", self._next_span),
            parent_span_id=parent.span_id if parent else None,
            start_time_unix_nano=time.time_ns(),
            attributes=dict(attributes or {}),
        )
        self._next_span += 1
        self._stack.append(span)
        self._spans.append(span)
        try:
            yield span
        except Exception as exc:
            span.status_code = "ERROR"
            span.set_attribute("error.type", type(exc).__name__)
            span.set_attribute("error.message", str(exc))
            raise
        finally:
            span.finish()
            self._stack.pop()

    def to_frame(self) -> pd.DataFrame:
        """Return all spans as a tidy dataframe."""
        return pd.DataFrame([span.as_record() for span in self._spans])

    def export_parquet(self, path: str | Path) -> pd.DataFrame:
        """Write spans to a parquet file and return the exported dataframe."""
        frame = self.to_frame()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        return frame

    def _make_id(self, prefix: str, value: int) -> str:
        digest = hashlib.sha1(f"{self.seed}:{prefix}:{value}".encode("utf-8"))
        width = 32 if prefix == "trace" else 16
        return digest.hexdigest()[:width]
