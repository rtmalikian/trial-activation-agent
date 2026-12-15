"""Eval harness: retrieval quality, grounding, extraction coverage.

Thresholds are enforced here and in tests/test_evals.py so a regression in
retrieval or grounding fails CI rather than shipping silently.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trial_activation.agent import ActivationAgent  # noqa: E402
from trial_activation.corpus import load_corpus  # noqa: E402
from trial_activation.retrieval import HybridRetriever  # noqa: E402

THRESHOLDS = {
    "recall_at_5": 0.85,
    "grounding_rate": 0.8,
    "min_tasks": 8,
    "term_coverage": 0.8,
}


def run(data_dir: str = "data/protocol_docs", dataset: str = "evals/dataset.jsonl") -> dict:
    chunks = load_corpus(data_dir)
    retriever = HybridRetriever(chunks)
    cases = [json.loads(line) for line in Path(dataset).read_text().splitlines() if line.strip()]

    recall_hits = 0
    term_hits = 0
    term_total = 0
    for case in cases:
        hits = retriever.search(case["query"], top_k=5)
        hit_docs = {h.chunk.doc_id for h in hits}
        if hit_docs & set(case["expected_docs"]):
            recall_hits += 1
        joined = " ".join(h.chunk.text for h in hits)
        for term in case["expected_terms"]:
            term_total += 1
            if term.lower() in joined.lower():
                term_hits += 1

    agent = ActivationAgent(data_dir)
    checklist = agent.run()
    metrics = {
        "recall_at_5": recall_hits / len(cases),
        "term_coverage": term_hits / term_total,
        "grounding_rate": checklist.grounding_rate,
        "task_count": len(checklist.tasks),
        "needs_human_review": checklist.needs_human_review,
    }
    metrics["passed"] = (
        metrics["recall_at_5"] >= THRESHOLDS["recall_at_5"]
        and metrics["term_coverage"] >= THRESHOLDS["term_coverage"]
        and metrics["grounding_rate"] >= THRESHOLDS["grounding_rate"]
        and metrics["task_count"] >= THRESHOLDS["min_tasks"]
    )
    return metrics


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
