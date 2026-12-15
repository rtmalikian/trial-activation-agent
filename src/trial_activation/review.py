"""Human-in-the-loop review queue.

Checklists that fall below the grounding threshold, or that contain
low-confidence tasks, are routed here. Reviewer decisions are appended to
the queue file and can be folded back into the eval dataset so corrections
change future behaviour measurably.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import ActivationChecklist, ReviewDecision


class ReviewQueue:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def enqueue(self, checklist: ActivationChecklist, checklist_id: str) -> None:
        record = {
            "checklist_id": checklist_id,
            "status": "pending",
            "checklist": checklist.model_dump(mode="json"),
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def record_decision(self, decision: ReviewDecision) -> None:
        record = {"status": "decided", "decision": decision.model_dump(mode="json")}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def pending(self) -> list[dict]:
        if not self.path.exists():
            return []
        decided: set[str] = set()
        queued: list[dict] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("status") == "pending":
                queued.append(record)
            elif record.get("status") == "decided":
                decided.add(record["decision"]["checklist_id"])
        return [r for r in queued if r["checklist_id"] not in decided]
