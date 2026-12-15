"""Guardrails: PHI screening and citation-grounding verification."""

from __future__ import annotations

import re

from .corpus import Chunk, tokenize
from .schemas import ActivationTask

_PHI_PATTERNS = [
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # SSN-shaped
    re.compile(r"\bMRN[:\s]*\d+\b", re.IGNORECASE),
    re.compile(r"\b\d{2}/\d{2}/\d{4}\b"),  # DOB-shaped dates in free text
    re.compile(r"\bpatient\s+(name|id)\s*[:=]", re.IGNORECASE),
]


def scan_phi(text: str) -> list[str]:
    """Return PHI pattern hits; any hit blocks the request."""
    hits = []
    for pattern in _PHI_PATTERNS:
        if pattern.search(text):
            hits.append(pattern.pattern)
    return hits


def verify_grounding(
    tasks: list[ActivationTask], chunks: list[Chunk]
) -> tuple[list[ActivationTask], float, list[str]]:
    """Drop tasks whose citations do not support their content.

    A task is grounded when every cited chunk exists and shares meaningful
    vocabulary with the task text. Returns (kept, grounding_rate, reasons).
    """
    by_id = {c.chunk_id: c for c in chunks}
    kept: list[ActivationTask] = []
    reasons: list[str] = []
    for task in tasks:
        task_tokens = set(tokenize(task.task))
        grounded = False
        for citation in task.citations:
            chunk = by_id.get(citation)
            if chunk is None:
                reasons.append(f"task cites unknown chunk {citation}: {task.task[:60]}")
                continue
            overlap = len(task_tokens & set(tokenize(chunk.text)))
            if overlap >= 3:
                grounded = True
        if grounded:
            kept.append(task)
        else:
            reasons.append(f"ungrounded task dropped: {task.task[:60]}")
    rate = len(kept) / len(tasks) if tasks else 0.0
    return kept, rate, reasons
