"""Observability: Langfuse tracing with a local JSONL fallback.

Every agent run emits a trace with one span per graph node (inputs, outputs,
latency, token/cost estimates) and quality scores (grounding rate, task
count). When Langfuse credentials are configured the trace is shipped to
Langfuse; otherwise it is appended to a local JSONL file that the BigQuery
loader in ``deploy/`` can ingest unchanged — the record schema is identical.
"""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .config import Settings


@dataclass
class Span:
    name: str
    started_at: float
    latency_ms: float = 0.0
    input: Any = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str
    name: str
    spans: list[Span] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class Tracer:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._langfuse = None
        if settings.langfuse_enabled:
            try:  # pragma: no cover - needs live Langfuse
                from langfuse import Langfuse

                self._langfuse = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
            except Exception:
                self._langfuse = None

    def new_trace(self, name: str, metadata: dict[str, Any] | None = None) -> Trace:
        return Trace(
            trace_id=uuid.uuid4().hex[:16], name=name, metadata=metadata or {}
        )

    @contextmanager
    def span(self, trace: Trace, name: str, input: Any = None) -> Iterator[Span]:
        span = Span(name=name, started_at=time.time(), input=input)
        try:
            yield span
        finally:
            span.latency_ms = round((time.time() - span.started_at) * 1000, 2)
            trace.spans.append(span)

    def score(self, trace: Trace, name: str, value: float) -> None:
        trace.scores[name] = value

    def flush(self, trace: Trace) -> dict[str, Any]:
        record = {
            "trace_id": trace.trace_id,
            "name": trace.name,
            "spans": [asdict(s) for s in trace.spans],
            "scores": trace.scores,
            "metadata": trace.metadata,
            "total_latency_ms": round(sum(s.latency_ms for s in trace.spans), 2),
            "sink": "langfuse" if self._langfuse else "local_jsonl",
        }
        if self._langfuse:  # pragma: no cover - needs live Langfuse
            lf_trace = self._langfuse.trace(
                id=trace.trace_id, name=trace.name, metadata=trace.metadata
            )
            for s in trace.spans:
                lf_trace.span(
                    name=s.name,
                    input=s.input,
                    output=s.output,
                    metadata={"latency_ms": s.latency_ms, **s.metadata},
                )
            for score_name, value in trace.scores.items():
                lf_trace.score(name=score_name, value=value)
            self._langfuse.flush()
        path = Path(self.settings.trace_log_path)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        return record
