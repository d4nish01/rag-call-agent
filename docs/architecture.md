# Architecture

Two halves: an offline ingest path and a live call path.

- Ingest: `chunking` splits the document into overlapping sentence windows,
  `embeddings` vectors them (offline hash embedder for now), `store` keeps
  chunks + vectors in sqlite.
- Call: `scheduler` fires fixed-time jobs, each placing one Twilio REST call
  that points at `server`. The server speaks the disclosure + briefing, then
  loops gather -> `answer.answer_question` -> speak, until the caller hangs up.

The LLM client is OpenAI-compatible and defaults to localhost:9000, an
llm-gateway instance, so keys, rate limits and cost tracking stay in one place.

The WebRTC (LiveKit/Daily) mode will replace Twilio as the transport while
keeping the same briefing/answer loop.
