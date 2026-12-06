from fastapi.testclient import TestClient

from rag_call_agent.answer import LLMClient
from rag_call_agent.chunking import chunk_text
from rag_call_agent.server import DISCLOSURE, create_app, twiml
from rag_call_agent.store import ChunkStore


class FakeLLM(LLMClient):
    def __init__(self):
        pass

    def complete(self, prompt):
        return "You have 30 days."


def make_client(tmp_path):
    store = ChunkStore(str(tmp_path / "s.db"))
    store.add_document("policy", chunk_text(
        "The refund policy allows returns within 30 days of purchase.",
        max_words=30, overlap_words=0))
    return TestClient(create_app(store, FakeLLM(), "This call is about the refund policy."))


def test_start_begins_with_disclosure(tmp_path):
    r = make_client(tmp_path).post("/voice/start")
    assert r.status_code == 200
    assert DISCLOSURE in r.text
    assert "refund policy" in r.text
    assert "<Gather" in r.text  # call does not end after the briefing


def test_respond_answers_and_loops(tmp_path):
    r = make_client(tmp_path).post("/voice/respond",
                                   data={"SpeechResult": "what is the return window"})
    assert "You have 30 days." in r.text
    assert 'action="/voice/respond"' in r.text  # loops for follow-ups


def test_respond_empty_speech_ends_call(tmp_path):
    r = make_client(tmp_path).post("/voice/respond", data={"SpeechResult": ""})
    assert "Goodbye" in r.text
    assert "<Gather" not in r.text


def test_twiml_escapes_text():
    out = twiml(["a < b & c > d"])
    assert "a &lt; b &amp; c &gt; d" in out
