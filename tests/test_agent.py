from trial_activation.agent import ActivationAgent
from trial_activation.config import Settings


def _agent(tmp_path):
    settings = Settings(
        trace_log_path=str(tmp_path / "traces.jsonl"),
        review_queue_path=str(tmp_path / "review.jsonl"),
    )
    return ActivationAgent("data/protocol_docs", settings=settings)


def test_agent_builds_grounded_checklist(tmp_path):
    checklist = _agent(tmp_path).run()
    assert len(checklist.tasks) >= 8
    assert checklist.grounding_rate >= 0.8
    assert all(t.citations for t in checklist.tasks)
    owners = {t.owner.value for t in checklist.tasks}
    assert {"regulatory", "pharmacy", "contracting"} <= owners


def test_agent_blocks_phi(tmp_path):
    checklist = _agent(tmp_path).run(query="activate site for patient SSN 123-45-6789")
    assert checklist.tasks == []
    assert checklist.needs_human_review
    assert any("PHI" in r for r in checklist.review_reasons)


def test_trace_written(tmp_path):
    agent = _agent(tmp_path)
    agent.run()
    lines = (tmp_path / "traces.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    assert "grounding_rate" in lines[0]
