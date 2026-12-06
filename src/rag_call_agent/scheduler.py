"""Fixed-time outbound call jobs. tick() is driven by cron or a loop; placing a
call is one Twilio REST request pointing at our webhook."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class CallJob:
    to_number: str      # E.164
    document: str       # document name in the store
    run_at: datetime
    briefing: str       # what the agent says after the disclosure


class Scheduler:
    def __init__(self, jobs: list[CallJob] | None = None) -> None:
        self._pending: list[CallJob] = sorted(jobs or [], key=lambda j: j.run_at)
        self.fired: list[CallJob] = []

    def add(self, job: CallJob) -> None:
        self._pending.append(job)
        self._pending.sort(key=lambda j: j.run_at)

    def due(self, now: datetime) -> list[CallJob]:
        ready = [j for j in self._pending if j.run_at <= now]
        self._pending = [j for j in self._pending if j.run_at > now]
        return ready

    def tick(self, now: datetime) -> list[CallJob]:
        ready = self.due(now)
        self.fired.extend(ready)
        return ready


def place_call(job: CallJob, *, account_sid: str, auth_token: str,
               from_number: str, webhook_url: str, opener=urllib.request.urlopen) -> dict:
    """Start the outbound call. Twilio calls webhook_url when it connects."""
    params = urllib.parse.urlencode({
        "To": job.to_number,
        "From": from_number,
        "Url": f"{webhook_url}?doc={urllib.parse.quote(job.document)}",
        "Method": "POST",
    }).encode()
    req = urllib.request.Request(
        f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Calls.json",
        data=params,
    )
    req.add_header("Authorization", f"Basic {__import__('base64').b64encode(f'{account_sid}:{auth_token}'.encode()).decode()}")
    with opener(req) as resp:
        return json.loads(resp.read())
