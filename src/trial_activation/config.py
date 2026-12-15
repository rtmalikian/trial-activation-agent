"""Runtime configuration.

Everything is environment-driven so the same image runs locally (fully
offline, deterministic fallback) and on Google Cloud Run (Vertex AI Gemini
for extraction, Langfuse for tracing, BigQuery as the trace sink).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Google Cloud / Vertex AI
    gcp_project: str = os.getenv("GCP_PROJECT", "")
    gcp_location: str = os.getenv("GCP_LOCATION", "us-central1")
    vertex_model: str = os.getenv("VERTEX_MODEL", "gemini-2.0-flash-001")
    bigquery_trace_table: str = os.getenv("BIGQUERY_TRACE_TABLE", "")

    # Langfuse observability (optional; local JSONL fallback otherwise)
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    langfuse_host: str = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    # Local behaviour
    trace_log_path: str = os.getenv("TRACE_LOG_PATH", "traces.jsonl")
    review_queue_path: str = os.getenv("REVIEW_QUEUE_PATH", "review_queue.jsonl")
    grounding_threshold: float = float(os.getenv("GROUNDING_THRESHOLD", "0.8"))

    @property
    def vertex_enabled(self) -> bool:
        return bool(self.gcp_project)

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


def load_settings() -> Settings:
    return Settings()
