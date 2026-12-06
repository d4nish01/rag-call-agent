"""FastAPI webhooks Twilio calls during the conversation.

Flow: /voice/start says the AI disclosure and the briefing, then gathers speech.
/voice/respond answers from the document and loops. No real call happens
without the disclosure - it is hard-coded into the start TwiML.
"""
from __future__ import annotations

from xml.sax.saxutils import escape

from fastapi import FastAPI, Form
from fastapi.responses import Response

from .answer import answer_question
from .store import ChunkStore

DISCLOSURE = (
    "Hello, this is an automated AI assistant calling on behalf of Md Danish. "
    "You can ask questions after the briefing, or hang up at any time."
)


def twiml(say_lines: list[str], gather_action: str | None = None) -> str:
    says = "".join(f"<Say>{escape(line)}</Say>" for line in say_lines)
    if gather_action:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f"<Response><Gather input=\"speech\" action=\"{escape(gather_action)}\" "
            f"method=\"POST\" speechTimeout=\"auto\">{says}</Gather>"
            "<Say>I did not hear anything. Goodbye.</Say></Response>"
        )
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{says}</Response>'


def create_app(store: ChunkStore, llm, briefing: str) -> FastAPI:
    app = FastAPI(title="rag-call-agent")

    @app.post("/voice/start")
    def voice_start() -> Response:
        return Response(
            twiml([DISCLOSURE, briefing, "What would you like to know?"],
                  gather_action="/voice/respond"),
            media_type="application/xml",
        )

    @app.post("/voice/respond")
    def voice_respond(speech_result: str = Form(default="", alias="SpeechResult")) -> Response:
        if not speech_result.strip():
            return Response(twiml(["I did not catch that. Goodbye."]),
                            media_type="application/xml")
        answer = answer_question(store, llm, speech_result)
        return Response(
            twiml([answer, "Anything else?"], gather_action="/voice/respond"),
            media_type="application/xml",
        )

    return app
