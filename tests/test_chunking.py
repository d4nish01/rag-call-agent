import pytest

from rag_call_agent.chunking import chunk_text, split_sentences


def test_split_sentences():
    assert split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("") == []


def test_chunk_respects_budget():
    text = " ".join(f"Sentence number {i} has exactly six words." for i in range(10))
    chunks = chunk_text(text, max_words=14, overlap_words=0)
    assert all(len(c.split()) <= 14 for c in chunks)
    assert len(chunks) == 5


def test_overlap_repeats_tail():
    text = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota. Kappa lambda mu."
    chunks = chunk_text(text, max_words=7, overlap_words=3)
    assert len(chunks) >= 2
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]


def test_bad_args():
    with pytest.raises(ValueError):
        chunk_text("hi", max_words=0)
    with pytest.raises(ValueError):
        chunk_text("hi", max_words=5, overlap_words=5)
