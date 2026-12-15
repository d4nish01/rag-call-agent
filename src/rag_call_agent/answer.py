"""Grounded answering: retrieve chunks, ask an OpenAI-compatible LLM, refuse
when the document does not cover the question."""
from __future__ import annotations

import json
import logging
import urllib.request

from .store import ChunkStore, Hit

MIN_SCORE = 0.05
REFUSAL = "Sorry, the document does not cover that."
UNAVAILABLE = ("Sorry, I could not look that up just now. "
               "Could you ask me that again in a moment?")

log = logging.getLogger(__name__)

_PROMPT = """You are answering questions on a phone call. Answer ONLY from the
context below. If the context does not cover the question, say you don't know.
Keep answers under 3 sentences, spoken style.

Context:
{context}

Question: {question}"""


class LLMClient:
    """Minimal OpenAI-compatible chat client (works against llm-gateway too)."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def complete(self, prompt: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()


def retrieve(store: ChunkStore, question: str, k: int = 4) -> list[Hit]:
    return [h for h in store.search(question, k=k) if h.score >= MIN_SCORE]


def answer_question(store: ChunkStore, llm: LLMClient, question: str) -> str:
    hits = retrieve(store, question)
    if not hits:
        return REFUSAL
    context = "\n\n".join(h.text for h in hits)
    try:
        return llm.complete(_PROMPT.format(context=context, question=question))
    except (OSError, ValueError, KeyError):
        # On a live call a provider outage must not drop the line: say something
        # the caller can act on and let the gather loop continue.
        log.exception("LLM call failed while answering a caller question")
        return UNAVAILABLE
