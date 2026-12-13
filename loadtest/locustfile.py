"""Load profile for the gateway: questions as the coverage assistant would send them.

Traffic model (the cache hit rate depends on it, so it is spelled out):
- 400 distinct questions ("intents"), built from 40 coverage topics x 10 question kinds.
- Each request picks an intent with a Zipf distribution (s = 1.1): a few questions are asked
  often, most rarely. This is the usual shape of support and policy-lookup traffic.
- Each intent is asked in one of three wordings: as written, with different case and punctuation,
  or with a "please" / "can you tell me" wrapper. The second hits the semantic cache at
  similarity ~1.0, the third sometimes.
- 15% of requests are one-off questions (they carry a unique claim number) and can never hit.
- 20% of requests stream.

Each request is logged to LOCUST_LOG (JSONL) with its time, latency, status and the gateway's
cache and upstream headers, so the runner can compute per-phase numbers.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

from locust import FastHttpUser, constant_throughput, events, task

sys.path.insert(0, str(Path(__file__).parent))
from workload import _rng, next_question  # noqa: E402

_log_path = os.environ.get("LOCUST_LOG")
_log = open(_log_path, "a", encoding="utf-8") if _log_path else None


@events.request.add_listener
def _record(request_type, name, response_time, response_length, response=None, exception=None, **kw):
    if _log is None:
        return
    h = getattr(response, "headers", None) or {}
    _log.write(json.dumps({
        "t": round(time.time(), 3), "ms": round(response_time, 2), "name": name,
        "status": getattr(response, "status_code", 0) or 0, "ok": exception is None,
        "cache": h.get("x-gateway-cache"), "upstream": h.get("x-gateway-upstream"),
        "attempts": h.get("x-gateway-attempts"),
    }) + "\n")


@events.quitting.add_listener
def _close(**kw):
    if _log:
        _log.close()


class CoverageApp(FastHttpUser):
    wait_time = constant_throughput(float(os.environ.get("LOCUST_RPS_PER_USER", "1")))

    def on_start(self):
        self.r = random.Random(_rng.random())
        self.headers = {"x-api-key": os.environ["GATEWAY_KEY_LOADTEST"], "content-type": "application/json",
                        "anthropic-version": "2023-06-01"}

    @task
    def ask(self):
        stream = self.r.random() < 0.20
        body = {"model": "claude-sonnet-5-5", "max_tokens": 300, "stream": stream,
                "messages": [{"role": "user", "content": next_question(self.r)}]}
        name = "/v1/messages (stream)" if stream else "/v1/messages"
        with self.client.post("/v1/messages", data=json.dumps(body), headers=self.headers, name=name,
                              catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            elif stream and b"event: message_stop" not in (resp.content or b""):
                resp.failure("stream ended without message_stop")
            else:
                resp.success()
