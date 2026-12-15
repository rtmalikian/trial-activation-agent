from trial_activation.corpus import load_corpus
from trial_activation.retrieval import HybridRetriever


def test_corpus_loads():
    chunks = load_corpus("data/protocol_docs")
    assert len(chunks) >= 10
    assert all(c.chunk_id for c in chunks)


def test_hybrid_search_finds_irb_timeline():
    retriever = HybridRetriever(load_corpus("data/protocol_docs"))
    hits = retriever.search("IRB approval letter before site activation", top_k=3)
    assert hits
    assert any(h.chunk.doc_id == "irb_checklist" for h in hits)


def test_hybrid_search_finds_pharmacy_storage():
    retriever = HybridRetriever(load_corpus("data/protocol_docs"))
    hits = retriever.search("refrigerated storage temperature monitoring pharmacist", top_k=3)
    assert any("2–8" in h.chunk.text for h in hits)
