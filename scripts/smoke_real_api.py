"""Smoke test against the real Anthropic API, through a running gateway (config/smoke.yaml).

    uv run python scripts/smoke_real_api.py --gateway http://127.0.0.1:8090 --out evals/results/...

Uses the anthropic SDK as a client app would. About eight small Haiku 5.5 calls: well under one
cent. Records, for each check, what was expected and what came back. It never records the
answer text beyond a short preview, and never any credential.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import anthropic

MODEL = "claude-haiku-5-5"
LOW = {"effort": "low"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:8090")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = os.environ["GATEWAY_KEY_SMOKE"]
    client = anthropic.Anthropic(base_url=a.gateway, api_key=key, max_retries=0)
    checks: list[dict] = []

    def check(name: str, fn) -> None:
        t = time.perf_counter()
        try:
            detail, ok = fn()
        except Exception as e:  # recorded, not raised: one failure shouldn't hide the rest
            detail, ok = {"exception": f"{type(e).__name__}: {e}"[:400]}, False
        detail["ms"] = round((time.perf_counter() - t) * 1000)
        checks.append({"check": name, "ok": ok, **detail})
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(detail)[:300], flush=True)

    q = [{"role": "user", "content": "In one short sentence: what does Medicare Part B cover?"}]

    def create():
        raw = client.messages.with_raw_response.create(model=MODEL, max_tokens=300, output_config=LOW, messages=q)
        m, h = raw.parse(), raw.headers
        text = "".join(b.text for b in m.content if b.type == "text")
        d = {"upstream": h.get("x-gateway-upstream"), "attempts": h.get("x-gateway-attempts"),
             "cache": h.get("x-gateway-cache"), "cost_usd": h.get("x-gateway-cost-usd"),
             "anthropic_request_id": h.get("request-id"), "stop_reason": m.stop_reason,
             "usage": {"input": m.usage.input_tokens, "output": m.usage.output_tokens}, "preview": text[:80]}
        ok = (h.get("x-gateway-upstream") == "anthropic" and h.get("x-gateway-attempts") == "2"
              and m.stop_reason == "end_turn" and bool(text) and float(h.get("x-gateway-cost-usd", 0)) > 0)
        return d, ok

    def cached():
        raw = client.messages.with_raw_response.create(model=MODEL, max_tokens=300, output_config=LOW, messages=q)
        h = raw.headers
        d = {"cache": h.get("x-gateway-cache"), "cost_usd": h.get("x-gateway-cost-usd"),
             "saved_usd": h.get("x-gateway-saved-usd")}
        return d, h.get("x-gateway-cache") == "exact" and h.get("x-gateway-cost-usd") == "0"

    def paraphrase():
        raw = client.messages.with_raw_response.create(
            model=MODEL, max_tokens=300, output_config=LOW,
            messages=[{"role": "user", "content": "in one short sentence what does medicare part b cover"}])
        h = raw.headers
        return {"cache": h.get("x-gateway-cache"), "similarity": h.get("x-gateway-similarity")}, h.get("x-gateway-cache") == "semantic"

    def stream():
        with client.messages.stream(model=MODEL, max_tokens=300, output_config=LOW,
                                    messages=[{"role": "user", "content": "Name two Medicare parts, comma separated."}]) as s:
            text = "".join(s.text_stream)
            m = s.get_final_message()
            h = s.response.headers
        d = {"upstream": h.get("x-gateway-upstream"), "stop_reason": m.stop_reason,
             "usage": {"input": m.usage.input_tokens, "output": m.usage.output_tokens}, "preview": text[:80]}
        return d, bool(text) and m.stop_reason == "end_turn" and h.get("x-gateway-upstream") == "anthropic"

    def tool_use():
        tools = [{"name": "lookup_ncd", "description": "Look up a Medicare National Coverage Determination by number.",
                  "input_schema": {"type": "object", "properties": {"ncd": {"type": "string"}}, "required": ["ncd"]}}]
        m = client.messages.create(model=MODEL, max_tokens=400, output_config=LOW, tools=tools,
                                   messages=[{"role": "user", "content": "Look up NCD 240.4 with the tool."}])
        calls = [b for b in m.content if b.type == "tool_use"]
        d = {"stop_reason": m.stop_reason, "tool_input": calls[0].input if calls else None}
        return d, m.stop_reason == "tool_use" and bool(calls) and calls[0].name == "lookup_ncd"

    def count():
        n = client.messages.count_tokens(model=MODEL, messages=q)
        return {"input_tokens": n.input_tokens}, n.input_tokens > 0

    def api_error_passthrough():
        # The gateway forwards unknown fields unchanged (it must, for new API features); the API
        # refuses this one, unbilled, and its own message should reach the client.
        try:
            client.messages.create(model=MODEL, max_tokens=50, messages=q, extra_body={"not_a_real_field": 1})
        except anthropic.BadRequestError as e:
            msg = str((e.body or {}).get("error", {}).get("message"))
            return ({"status": e.status_code, "message": msg[:160],
                     "anthropic_request_id": e.response.headers.get("request-id")}, "not_a_real_field" in msg)
        return {"note": "no error"}, False

    def model_not_allowed():
        try:
            client.messages.create(model="claude-opus-5-5", max_tokens=10, messages=q)
        except anthropic.PermissionDeniedError as e:
            return {"status": e.status_code}, True
        return {"note": "allowed"}, False

    for name, fn in [("create, failing over from a dead upstream", create), ("exact cache hit", cached),
                     ("semantic cache hit", paraphrase), ("streaming", stream), ("tool use", tool_use),
                     ("count_tokens", count), ("API's own 400 passed through", api_error_passthrough),
                     ("model outside the app's allowlist refused", model_not_allowed)]:
        check(name, fn)

    out = {"date": time.strftime("%Y-%m-%d"), "model": MODEL, "checks": checks,
           "passed": sum(c["ok"] for c in checks), "total": len(checks)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2) + "\n")
    print(f"{out['passed']}/{out['total']} passed")
    return 0 if out["passed"] == out["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
