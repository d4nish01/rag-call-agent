"""Sentence-window chunking with word overlap. Same approach as grounded-docs."""
from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def chunk_text(text: str, max_words: int = 120, overlap_words: int = 25) -> list[str]:
    """Greedy sentence packing into word-budgeted chunks with tail overlap."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be in [0, max_words)")
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in split_sentences(text):
        words = len(sentence.split())
        if current and current_words + words > max_words:
            chunks.append(" ".join(current))
            tail: list[str] = []
            budget = overlap_words
            for s in reversed(current):
                w = len(s.split())
                if w > budget:
                    break
                tail.insert(0, s)
                budget -= w
            current, current_words = tail, sum(len(s.split()) for s in tail)
        current.append(sentence)
        current_words += words
    if current:
        chunks.append(" ".join(current))
    return chunks
