from trial_activation.corpus import Chunk
from trial_activation.guardrails import scan_phi, verify_grounding
from trial_activation.schemas import ActivationTask, Owner


def test_scan_phi_detects_ssn_shape():
    assert scan_phi("patient 123-45-6789 needs activation")
    assert not scan_phi("IRB approval within 20 business days")


def test_verify_grounding_drops_ungrounded():
    chunks = [
        Chunk(
            chunk_id="doc#0",
            doc_id="doc",
            heading="IRB",
            text="IRB approval letter must be received before site activation.",
        )
    ]
    good = ActivationTask(
        task="IRB approval letter must be received before site activation",
        owner=Owner.REGULATORY,
        due="before activation",
        citations=["doc#0"],
        confidence=0.9,
    )
    bad = ActivationTask(
        task="Order catering for the launch party next Friday",
        owner=Owner.CLINICAL_OPS,
        due="Friday",
        citations=["doc#0"],
        confidence=0.9,
    )
    kept, rate, reasons = verify_grounding([good, bad], chunks)
    assert kept == [good]
    assert rate == 0.5
    assert reasons
