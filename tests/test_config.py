import pytest

from rag_call_agent.config import Settings


def full_env():
    return {
        "TWILIO_ACCOUNT_SID": "AC123",
        "TWILIO_AUTH_TOKEN": "tok",
        "TWILIO_FROM_NUMBER": "+15550001111",
        "PUBLIC_BASE_URL": "https://example.ngrok.app/",
    }


def test_from_env_ok():
    s = Settings.from_env(full_env())
    assert s.twilio_account_sid == "AC123"
    assert s.public_base_url == "https://example.ngrok.app"  # trailing slash stripped
    assert s.llm_base_url == "http://localhost:9000/v1"      # default
    assert s.store_path == "callagent.db"                    # default


def test_from_env_missing():
    env = full_env()
    del env["TWILIO_AUTH_TOKEN"]
    with pytest.raises(ValueError, match="TWILIO_AUTH_TOKEN"):
        Settings.from_env(env)
