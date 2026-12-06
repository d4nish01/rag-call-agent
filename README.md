# RAG Call Agent (work in progress)

An agent that reads a document, then calls someone at a scheduled time, briefs them on it, and answers their questions about it on the call. Retrieval-augmented: answers come from the document, not the model's memory.

Status: **in progress.** The RAG core, scheduler and Twilio webhook server are being built commit by commit. Live calling needs your own Twilio (or Vapi) account and is not wired to a real number yet.

## The idea

```
   document (.md/.txt)                 fixed time
        |                                 |
        v                                 v
   chunk + embed  -->  vector store   scheduler tick
                                          |
                                          v
                                  Twilio: place outbound call
                                          |
                                          v
                            webhook server (this repo)
                             1. Say AI disclosure + briefing
                             2. <Gather> caller's question (speech)
                             3. retrieve chunks -> LLM answer (grounded)
                             4. <Say> the answer, loop to 2
```

The LLM call is OpenAI-compatible, so it can point straight at an [llm-gateway](https://github.com/d4nish01/llm-gateway) instance for keys, rate limits and cost tracking. The chunking/retrieval approach is the same one I used in [grounded-docs](https://github.com/d4nish01/grounded-docs).

## Calling real people: the rules

- The call **must open by saying it is an AI agent** and who asked it to call. The disclosure line is in the briefing TwiML and is not optional.
- Only call people who have agreed to be called. In India, automated/AI calls fall under TRAI's DLT (distributed ledger) telemarketing rules; unconsented automated calls can get the number blocked.
- Twilio will not show your personal mobile as caller ID unless you verify it as a caller ID first, and even then outbound calls still cost money on your own Twilio account.

## Quickstart (no phone calls yet)

```bash
pip install -e ".[dev]"
pytest
python -m rag_call_agent.ingest examples/sample_doc.md --store /tmp/callagent.db
```

## Layout

- `src/rag_call_agent/chunking.py` - sentence-window chunking with overlap
- `src/rag_call_agent/embeddings.py` - offline hash embedder (swap for API embeddings later)
- `src/rag_call_agent/store.py` - sqlite chunk store + cosine retrieval
- `src/rag_call_agent/answer.py` - grounded answering with an OpenAI-compatible client
- `src/rag_call_agent/scheduler.py` - fixed-time call jobs
- `src/rag_call_agent/server.py` - FastAPI Twilio webhooks (disclosure, gather, respond)

## What is left

- [ ] Real Twilio outbound call wiring (account, verified caller ID, DLT registration)
- [ ] Speech-to-text tuning (Twilio `<Gather input="speech">` hints per language)
- [ ] Better embeddings via an API instead of the offline hash embedder
- [ ] Call recording + transcript logging with consent

## Roadmap: two calling modes

1. **Phone calls (this repo, first)** - outbound PSTN calls via Twilio/Vapi. Works with any phone number, no app needed on the other side.
2. **App-to-app calls (next module)** - WebRTC voice rooms via LiveKit or Daily. Free of per-minute telephony cost and DLT rules, but the other person needs the app or a web link. Will slot in as an alternative transport behind the same briefing/Q&A loop.
