from rag_call_agent.chunking import chunk_text
from rag_call_agent.store import ChunkStore


def make_store(tmp_path):
    store = ChunkStore(str(tmp_path / "s.db"))
    doc = (
        "The refund policy allows returns within 30 days of purchase. "
        "Refunds are issued to the original payment method. "
        "Shipping fees are not refundable. "
        "The office is located in Bengaluru and opens at 9am. "
        "Support is available on weekdays only."
    )
    store.add_document("policy", chunk_text(doc, max_words=30, overlap_words=0))
    return store


def test_relevant_query_scores_top(tmp_path):
    store = make_store(tmp_path)
    hits = store.search("how long do I have to return an item", k=1)
    assert "30 days" in hits[0].text
    store.close()


def test_empty_store(tmp_path):
    store = ChunkStore(str(tmp_path / "e.db"))
    assert store.search("anything") == []
    store.close()
