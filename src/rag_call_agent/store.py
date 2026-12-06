"""Sqlite chunk store with cosine retrieval."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from .embeddings import HashEmbedder, cosine

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document TEXT NOT NULL,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Hit:
    text: str
    document: str
    score: float


class ChunkStore:
    def __init__(self, path: str, embedder: HashEmbedder | None = None) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(_SCHEMA)
        self.embedder = embedder or HashEmbedder()

    def add_document(self, name: str, chunks: list[str]) -> int:
        vectors = self.embedder.embed_many(chunks)
        with self.db:
            for pos, (text, vec) in enumerate(zip(chunks, vectors)):
                self.db.execute(
                    "INSERT INTO chunks (document, position, text, vector) VALUES (?,?,?,?)",
                    (name, pos, text, json.dumps(vec)),
                )
        return len(chunks)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        qvec = self.embedder.embed(query)
        hits: list[Hit] = []
        for doc, text, vec_json in self.db.execute("SELECT document, text, vector FROM chunks"):
            hits.append(Hit(text=text, document=doc, score=cosine(qvec, json.loads(vec_json))))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def close(self) -> None:
        self.db.close()
