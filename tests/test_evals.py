import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from run_evals import THRESHOLDS, run  # noqa: E402


def test_eval_thresholds():
    metrics = run()
    assert metrics["recall_at_5"] >= THRESHOLDS["recall_at_5"], metrics
    assert metrics["term_coverage"] >= THRESHOLDS["term_coverage"], metrics
    assert metrics["grounding_rate"] >= THRESHOLDS["grounding_rate"], metrics
    assert metrics["task_count"] >= THRESHOLDS["min_tasks"], metrics
