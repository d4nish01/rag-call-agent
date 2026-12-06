"""CLI: ingest a document, or run the webhook server."""
from __future__ import annotations

import argparse

from .chunking import chunk_text
from .config import Settings
from .store import ChunkStore


def cmd_ingest(args) -> None:
    text = open(args.file, encoding="utf-8").read()
    chunks = chunk_text(text)
    store = ChunkStore(args.store)
    n = store.add_document(args.name or args.file, chunks)
    store.close()
    print(f"ingested {n} chunks from {args.file} into {args.store}")


def cmd_serve(args) -> None:
    import uvicorn

    settings = Settings.from_env()
    from .answer import LLMClient
    from .server import create_app

    store = ChunkStore(settings.store_path)
    llm = LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    app = create_app(store, llm, args.briefing)
    uvicorn.run(app, host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-call-agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="chunk + embed a document into the store")
    ing.add_argument("file")
    ing.add_argument("--store", default="callagent.db")
    ing.add_argument("--name", default=None)
    ing.set_defaults(func=cmd_ingest)

    srv = sub.add_parser("serve", help="run the Twilio webhook server")
    srv.add_argument("--briefing", required=True, help="what the agent says after the disclosure")
    srv.add_argument("--host", default="0.0.0.0")
    srv.add_argument("--port", type=int, default=9100)
    srv.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
