"""A fake Anthropic API for tests and load tests. Nothing is billed.

- `POST /v1/messages`: deterministic answers (same request -> same text), streaming or not;
  a `tool_use` block when tools are given and the last user turn says "use tool"; JSON matching
  the schema when `output_config.format` asks for it.
- `POST /v1/messages/count_tokens` and `POST /v1/chat/completions` (OpenAI shape).
- Failure injection: random 429 / 529 / 500 at set rates, a forced status for every request,
  a mid-stream cut, an optional required key. Change it live with `POST /_control`.

Run: `python -m llm_gateway.mock_upstream --port 9101 --p429 0.1`
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
from dataclasses import asdict, dataclass, fields
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .sse import format_event


@dataclass
class MockSettings:
    latency_ms: float = 0.0
    jitter_ms: float = 0.0
    error_latency_ms: float = 20.0  # injected errors come back this fast (capped at latency_ms)
    p429: float = 0.0
    p529: float = 0.0
    p500: float = 0.0
    retry_after_s: float | None = None
    force_status: int | None = None   # every request fails with this status
    cut_stream_after: int | None = None  # drop the connection after N text deltas
    stream_chunk_chars: int = 16
    require_key: str | None = None
    seed: int | None = None


def _hash(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _last_user_text(body: dict[str, Any]) -> str:
    for m in reversed(body.get("messages") or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return " ".join(str(b.get("text", "")) for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _from_schema(schema: dict[str, Any]) -> Any:
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if t == "object" or "properties" in schema:
        return {k: _from_schema(v) for k, v in (schema.get("properties") or {}).items()}
    return {"string": "x", "number": 0, "integer": 0, "boolean": False, "array": [], "null": None}.get(t, "x")


def build_message(body: dict[str, Any]) -> dict[str, Any]:
    model = str(body.get("model", "mock"))
    user = _last_user_text(body)
    h = _hash(model, json.dumps(body.get("system"), sort_keys=True), json.dumps(body.get("messages"), sort_keys=True))
    content: list[dict[str, Any]]
    stop = "end_turn"
    fmt = (body.get("output_config") or {}).get("format") or body.get("output_format")
    if body.get("tools") and "use tool" in user.lower():
        tool = body["tools"][0]
        content = [{"type": "tool_use", "id": f"toolu_{h[:20]}", "name": tool.get("name", "tool"),
                    "input": _from_schema(tool.get("input_schema") or {})}]
        stop = "tool_use"
    elif isinstance(fmt, dict) and fmt.get("schema"):
        content = [{"type": "text", "text": json.dumps(_from_schema(fmt["schema"]))}]
    else:
        content = [{"type": "text", "text": f"Mock answer {h[:8]}: {user[:120]}"}]
    text_len = sum(len(json.dumps(b)) for b in content)
    max_tokens = int(body.get("max_tokens") or 1024)
    out_tokens = max(1, text_len // 4)
    if out_tokens > max_tokens:
        out_tokens, stop = max_tokens, "max_tokens"
    return {
        "id": f"msg_mock_{h[:20]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": max(1, len(json.dumps(body.get("messages"))) // 4),
                  "output_tokens": out_tokens,
                  "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    }


def create_mock_app(settings: MockSettings | None = None) -> FastAPI:
    app = FastAPI(title="mock-anthropic")
    s = settings or MockSettings()
    rng = random.Random(s.seed)
    stats: dict[str, int] = {"requests": 0}
    app.state.settings = s
    app.state.stats = stats
    app.state.bodies = []  # last request bodies, for assertions in tests

    def count(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    def error(status: int, etype: str, msg: str) -> JSONResponse:
        headers = {"request-id": f"req_mock_err_{rng.getrandbits(48):012x}"}  # the API sends one on errors too
        if s.retry_after_s is not None and status in (429, 529):
            headers["retry-after"] = str(s.retry_after_s)
        count(str(status))
        return JSONResponse({"type": "error", "error": {"type": etype, "message": msg}},
                            status_code=status, headers=headers)

    async def gate(request: Request) -> JSONResponse | None:
        stats["requests"] += 1
        if s.require_key is not None and request.headers.get("x-api-key") != s.require_key:
            return error(401, "authentication_error", "invalid x-api-key")
        # A real API rejects fast (429, 529) and answers slowly, so errors wait error_latency_ms
        # and successes wait the full latency.
        delay = max(0.0, s.latency_ms + rng.uniform(-s.jitter_ms, s.jitter_ms)) if (s.latency_ms or s.jitter_ms) else 0.0
        err_delay = min(delay, s.error_latency_ms)
        if s.force_status:
            if err_delay:
                await asyncio.sleep(err_delay / 1000)
            etype = {429: "rate_limit_error", 529: "overloaded_error", 400: "invalid_request_error",
                     401: "authentication_error", 404: "not_found_error"}.get(s.force_status, "api_error")
            return error(s.force_status, etype, f"forced {s.force_status}")
        r = rng.random()
        failure = None
        if r < s.p429:
            failure = (429, "rate_limit_error", "mock rate limit")
        elif r < s.p429 + s.p529:
            failure = (529, "overloaded_error", "mock overloaded")
        elif r < s.p429 + s.p529 + s.p500:
            failure = (500, "api_error", "mock internal error")
        if failure:
            if err_delay:
                await asyncio.sleep(err_delay / 1000)
            return error(*failure)
        if delay:
            await asyncio.sleep(delay / 1000)
        return None

    threads: dict[str, list[dict[str, Any]]] = {}
    continued: set[str] = set()
    app.state.threads = threads

    def thread_error(status: int, etype: str, code: str, msg: str) -> JSONResponse:
        count(str(status))
        return JSONResponse({"type": "error", "error": {"type": etype, "message": msg, "details": {"error_code": code}}},
                            status_code=status, headers={"request-id": f"req_mock_err_{rng.getrandbits(48):012x}"})

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        body = await request.json()
        app.state.bodies.append({"body": body, "headers": dict(request.headers)})
        del app.state.bodies[:-50]
        failed = await gate(request)
        if failed:
            return failed
        thread = body.get("thread")
        is_continue = isinstance(thread, dict) and thread.get("type") == "continue"
        if not isinstance(body.get("messages"), list) or (not body["messages"] and not is_continue):
            return error(400, "invalid_request_error", "messages: field required")
        if thread is not None:
            # Message threads, as the API holds them: a continue names the reply it follows, and
            # only this upstream knows that reply. Thread state isn't shared between upstreams.
            history = list(body["messages"])
            if is_continue:
                prev = thread.get("previous_message_id")
                held = threads.get(prev)
                if held is None:
                    return thread_error(404, "not_found_error", "thread_not_found",
                                        "No thread state was found for the requested `previous_message_id`.")
                if prev in continued:
                    return thread_error(409, "conflict_error", "thread_already_continued",
                                        "This thread was already continued from that message.")
                continued.add(prev)
                history = held + history
            msg = build_message({**body, "messages": history})
            msg["id"] = f"msg_mock_thr_{rng.getrandbits(64):016x}"
            threads[msg["id"]] = history + [{"role": "assistant", "content": msg["content"]}]
        else:
            msg = build_message(body)
        count("200")
        if not body.get("stream"):
            return JSONResponse(msg, headers={"request-id": f"req_mock_{msg['id'][-12:]}"})
        return StreamingResponse(_stream(msg, s), media_type="text/event-stream",
                                 headers={"request-id": f"req_mock_{msg['id'][-12:]}"})

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        body = await request.json()
        failed = await gate(request)
        if failed:
            return failed
        return JSONResponse({"input_tokens": max(1, len(json.dumps(body.get("messages"))) // 4)})

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        body = await request.json()
        app.state.bodies.append({"body": body, "headers": dict(request.headers)})
        failed = await gate(request)
        if failed:
            return failed
        text = f"Chat answer {_hash(json.dumps(body.get('messages'), sort_keys=True))[:8]}"
        usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        if not body.get("stream"):
            return JSONResponse({"id": "chatcmpl-mock", "object": "chat.completion", "model": body.get("model"),
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                              "finish_reason": "stop"}], "usage": usage})

        async def gen():
            for i in range(0, len(text), 5):
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': text[i:i+5]}, 'finish_reason': None}]})}\n\n".encode()
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n".encode()
            yield f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/_control")
    async def control(request: Request) -> dict[str, Any]:
        updates = await request.json()
        names = {f.name for f in fields(MockSettings)}
        for k, v in updates.items():
            if k in names:
                setattr(s, k, v)
        return asdict(s)

    @app.get("/_stats")
    async def get_stats() -> dict[str, int]:
        return dict(stats)

    @app.post("/_reset")
    async def reset() -> dict[str, bool]:
        stats.clear()
        stats["requests"] = 0
        app.state.bodies.clear()
        return {"ok": True}

    return app


async def _stream(msg: dict[str, Any], s: MockSettings):
    start = {**msg, "content": [], "stop_reason": None, "usage": {**msg["usage"], "output_tokens": 1}}
    yield format_event("message_start", {"type": "message_start", "message": start})
    deltas = 0
    for i, block in enumerate(msg["content"]):
        if block["type"] == "text":
            yield format_event("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            text = block["text"]
            n = max(1, s.stream_chunk_chars)
            for j in range(0, len(text), n):
                if s.cut_stream_after is not None and deltas >= s.cut_stream_after:
                    raise ConnectionResetError("mock stream cut")
                yield format_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": text[j:j + n]}})
                deltas += 1
        else:
            yield format_event("content_block_start", {"type": "content_block_start", "index": i, "content_block": {**block, "input": {}}})
            yield format_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}})
        yield format_event("content_block_stop", {"type": "content_block_stop", "index": i})
    yield format_event("message_delta", {"type": "message_delta", "delta": {"stop_reason": msg["stop_reason"], "stop_sequence": None},
                                         "usage": {"output_tokens": msg["usage"]["output_tokens"]}})
    yield format_event("message_stop", {"type": "message_stop"})


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser(description="Fake Anthropic API with failure injection")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9101)
    for name in ("latency_ms", "jitter_ms", "error_latency_ms", "p429", "p529", "p500"):
        p.add_argument(f"--{name.replace('_', '-')}", dest=name, type=float, default=20.0 if name == "error_latency_ms" else 0.0)
    p.add_argument("--retry-after-s", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()
    settings = MockSettings(latency_ms=a.latency_ms, jitter_ms=a.jitter_ms, error_latency_ms=a.error_latency_ms,
                            p429=a.p429, p529=a.p529,
                            p500=a.p500, retry_after_s=a.retry_after_s, seed=a.seed)
    uvicorn.run(create_mock_app(settings), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
