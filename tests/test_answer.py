from rag_call_agent.answer import LLMClient, answer_question, retrieve
from rag_call_agent.chunking import chunk_text
from rag_call_agent.store import ChunkStore


class FakeLLM(LLMClient):
    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return "You have 30 days."


def make_store(tmp_path):
    store = ChunkStore(str(tmp_path / "s.db"))
    store.add_document("policy", chunk_text(
        "The refund policy allows returns within 30 days of purchase.",
        max_words=30, overlap_words=0))
    return store


def test_answer_uses_document(tmp_path):
    store = make_store(tmp_path)
    llm = FakeLLM()
    assert answer_question(store, llm, "what is the return window") == "You have 30 days."
    assert "30 days" in llm.prompts[0]
    store.close()


def test_refusal_when_no_relevant_chunks(tmp_path):
    store = make_store(tmp_path)
    llm = FakeLLM()
    out = answer_question(store, llm, "zzqxv wqkj vbt unrelated gibberish")
    assert out == "Sorry, the document does not cover that."
    assert llm.prompts == []  # LLM never called on refusal
    store.close()


def test_retrieve_filters_low_scores(tmp_path):
    store = make_store(tmp_path)
    assert retrieve(store, "zzqxv wqkj vbt") == []
    store.close()
