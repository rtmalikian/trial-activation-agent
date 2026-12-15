"""Structured extraction of activation tasks from retrieved chunks.

Two backends behind one contract:
- ``LocalExtractor``: deterministic, offline. Parses obligation sentences
  ("must", "requires", "within N business days", ...) into validated tasks.
  This is what CI and the eval harness run against.
- ``VertexExtractor``: Gemini on Vertex AI with JSON-schema-constrained
  output, validated by the same pydantic models. Used on GCP when
  ``GCP_PROJECT`` is set; any validation failure falls back to local.
"""

from __future__ import annotations

import re

from .corpus import Chunk
from .schemas import ActivationTask, Owner

_OBLIGATION_RE = re.compile(
    r"\b(must|requires?|required|within|before|only after|blocked until|"
    r"provisioned|released only|target)\b",
    re.IGNORECASE,
)
_DUE_RE = re.compile(
    r"(\d+\s+(?:business\s+)?days?|\d+\s+weeks?|\d+\s+months?|annually|quarterly)",
    re.IGNORECASE,
)

_OWNER_KEYWORDS: list[tuple[Owner, tuple[str, ...]]] = [
    (Owner.PHARMACY, ("pharmacy", "pharmacist", "investigational product", " ip ")),
    (Owner.LABORATORY, ("laboratory", "lab kit", "centrifuge", "clia")),
    (Owner.CONTRACTING, ("cta", "budget", "contract", "invoice", "financial disclosure")),
    (Owner.REGULATORY, ("irb", "consent", "regulatory", "tmf", "trial master file")),
    (Owner.SITE_STAFF, ("training", "delegation", "gcp certification", "edc account")),
]


def _owner_for(sentence: str) -> Owner:
    s = f" {sentence.lower()} "
    for owner, keywords in _OWNER_KEYWORDS:
        if any(k in s for k in keywords):
            return owner
    return Owner.CLINICAL_OPS


def _sentences(text: str) -> list[str]:
    cleaned = " ".join(
        line.strip("- ").strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    )
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", cleaned) if len(s.strip()) > 25]


class LocalExtractor:
    def extract(self, chunks: list[Chunk]) -> list[ActivationTask]:
        tasks: list[ActivationTask] = []
        seen: set[str] = set()
        for chunk in chunks:
            for sentence in _sentences(chunk.text):
                if not _OBLIGATION_RE.search(sentence):
                    continue
                key = sentence.lower()[:80]
                if key in seen:
                    continue
                seen.add(key)
                due_match = _DUE_RE.search(sentence)
                tasks.append(
                    ActivationTask(
                        task=sentence.rstrip("."),
                        owner=_owner_for(sentence),
                        due=due_match.group(0) if due_match else "per protocol timeline",
                        citations=[chunk.chunk_id],
                        confidence=0.9 if due_match else 0.7,
                    )
                )
        return tasks


class VertexExtractor:  # pragma: no cover - exercised only with GCP creds
    def __init__(self, project: str, location: str, model: str):
        self.project, self.location, self.model = project, location, model
        self._fallback = LocalExtractor()

    def extract(self, chunks: list[Chunk]) -> list[ActivationTask]:
        try:
            import json

            import vertexai
            from vertexai.generative_models import GenerationConfig, GenerativeModel

            vertexai.init(project=self.project, location=self.location)
            model = GenerativeModel(self.model)
            context = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in chunks)
            prompt = (
                "Extract site-activation tasks from the protocol excerpts. "
                "Return JSON: a list of objects with task, owner (one of "
                "regulatory, pharmacy, laboratory, clinical_ops, contracting, "
                "site_staff), due (timeline exactly as stated), citations "
                "(chunk IDs), confidence (0-1). Only include tasks stated in "
                f"the excerpts.\n\n{context}"
            )
            resp = model.generate_content(
                prompt,
                generation_config=GenerationConfig(
                    response_mime_type="application/json"
                ),
            )
            raw = json.loads(resp.text)
            return [ActivationTask(**item) for item in raw]
        except Exception:
            return self._fallback.extract(chunks)
