from datetime import datetime, timedelta

from rag_call_agent.scheduler import CallJob, Scheduler, place_call


def job(at, to="+15550002222"):
    return CallJob(to_number=to, document="policy", run_at=at, briefing="brief")


def test_due_jobs_fire_in_order():
    t0 = datetime(2026, 12, 2, 9, 0)
    s = Scheduler([job(t0 + timedelta(hours=2)), job(t0 + timedelta(hours=1))])
    assert s.tick(t0) == []
    ready = s.tick(t0 + timedelta(hours=1, minutes=1))
    assert len(ready) == 1
    assert ready[0].run_at == t0 + timedelta(hours=1)
    assert s.tick(t0 + timedelta(hours=3))
    assert s.tick(t0 + timedelta(hours=4)) == []  # nothing left


def test_add_keeps_sorted():
    t0 = datetime(2026, 12, 2, 9, 0)
    s = Scheduler([job(t0 + timedelta(hours=3))])
    s.add(job(t0 + timedelta(hours=1)))
    assert s.due(t0 + timedelta(hours=2))[0].run_at == t0 + timedelta(hours=1)


class FakeResp:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_place_call_posts_to_twilio():
    captured = {}

    def opener(req, *a, **k):
        captured["url"] = req.full_url
        captured["auth"] = req.headers["Authorization"]
        captured["body"] = req.data.decode()
        return FakeResp(b'{"sid": "CA123"}')

    out = place_call(job(datetime(2026, 12, 2, 9, 0)),
                     account_sid="AC123", auth_token="tok",
                     from_number="+15550001111",
                     webhook_url="https://example.app/voice/start",
                     opener=opener)
    assert out["sid"] == "CA123"
    assert captured["url"].endswith("/Accounts/AC123/Calls.json")
    assert captured["auth"].startswith("Basic ")
    assert "To=%2B15550002222" in captured["body"]
    assert "doc%3Dpolicy" in captured["body"]  # doc rides inside the Url param, URL-encoded
