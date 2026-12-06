"""Configuration, loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass

_REQUIRED = (
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_FROM_NUMBER",
    "PUBLIC_BASE_URL",
)


@dataclass(frozen=True)
class Settings:
    twilio_account_sid: str
    twilio_auth_token: str
    twilio_from_number: str   # verified Twilio number, E.164
    public_base_url: str      # https URL where Twilio reaches our webhooks
    llm_base_url: str         # OpenAI-compatible, e.g. http://localhost:9000/v1 (llm-gateway)
    llm_api_key: str
    llm_model: str
    store_path: str

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        missing = [k for k in _REQUIRED if not e.get(k)]
        if missing:
            raise ValueError(f"missing required env vars: {', '.join(missing)}")
        return cls(
            twilio_account_sid=e["TWILIO_ACCOUNT_SID"],
            twilio_auth_token=e["TWILIO_AUTH_TOKEN"],
            twilio_from_number=e["TWILIO_FROM_NUMBER"],
            public_base_url=e["PUBLIC_BASE_URL"].rstrip("/"),
            llm_base_url=e.get("LLM_BASE_URL", "http://localhost:9000/v1").rstrip("/"),
            llm_api_key=e.get("LLM_API_KEY", "change-me"),
            llm_model=e.get("LLM_MODEL", "gpt-4o-mini"),
            store_path=e.get("STORE_PATH", "callagent.db"),
        )
