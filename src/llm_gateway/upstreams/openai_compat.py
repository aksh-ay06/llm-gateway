"""OpenAI-compatible upstream (vLLM, Ollama, LM Studio): a last-resort fallback for plain text.

It translates a Messages request to /v1/chat/completions and the answer back. The translation is
only faithful for text in, text out, so any request using tools, structured output, images,
documents or other API features is marked ineligible and skips this upstream. A wrong-shaped
answer is worse than a failed request.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncIterator, Mapping

import httpx

from ..errors import ERROR_TYPES
from ..sse import SSEParser, format_event
from .base import Completion, StreamHandle, Upstream, UpstreamError, classify, transport_error

# Request fields this adapter can honour (or safely ignore). Anything else makes it ineligible.
ALLOWED_FIELDS = {
    "model", "messages", "system", "max_tokens", "temperature", "top_p", "top_k",
    "stop_sequences", "stream", "metadata", "thinking", "output_config", "cache_control",
    "service_tier",
}
FINISH_REASONS = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


def _text_of(content: Any) -> str | None:
    """Plain text of a message's content, or None if it holds anything but text blocks."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None
    parts = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            return None
        parts.append(str(block.get("text", "")))
    return "\n".join(parts)


class OpenAICompatUpstream(Upstream):
    def ineligible_reason(self, body: Mapping[str, Any]) -> str | None:
        base = super().ineligible_reason(body)
        if base:
            return base
        extra = sorted(set(body) - ALLOWED_FIELDS)
        if extra:
            return f"cannot translate fields {extra}"
        oc = body.get("output_config")
        if isinstance(oc, dict) and set(oc) - {"effort"}:
            return "cannot translate output_config beyond effort"
        if body.get("system") is not None and _text_of(body["system"]) is None:
            return "system prompt has non-text blocks"
        for m in body.get("messages") or []:
            if not isinstance(m, dict) or _text_of(m.get("content")) is None:
                return "messages contain non-text content"
        return None

    def translate_request(self, body: Mapping[str, Any], stream: bool) -> dict[str, Any]:
        model = body["model"]
        msgs: list[dict[str, str]] = []
        if body.get("system") is not None:
            msgs.append({"role": "system", "content": _text_of(body["system"]) or ""})
        for m in body.get("messages") or []:
            msgs.append({"role": m["role"], "content": _text_of(m["content"]) or ""})
        out: dict[str, Any] = {"model": self.cfg.model_map.get(model, model), "messages": msgs}
        if "max_tokens" in body:
            out["max_tokens"] = body["max_tokens"]
        for k in ("temperature", "top_p"):
            if k in body:
                out[k] = body[k]
        if body.get("stop_sequences"):
            out["stop"] = body["stop_sequences"]
        if stream:
            out["stream"] = True
            out["stream_options"] = {"include_usage": True}
        return out

    def _headers(self) -> dict[str, str]:
        return {"content-type": "application/json", **self._auth_headers()}

    async def create(self, body: dict[str, Any], headers: Mapping[str, str]) -> Completion:
        payload = self.translate_request(body, stream=False)
        try:
            resp = await self.client.post(f"{self.cfg.base_url}/v1/chat/completions",
                                          content=json.dumps(payload).encode(), headers=self._headers(),
                                          timeout=self.timeout)
        except httpx.HTTPError as e:
            raise transport_error(self.name, e) from e
        if resp.status_code != 200:
            raise _translate_error(self.name, resp.status_code, resp.content, resp.headers)
        try:
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise UpstreamError(self.name, 502, "upstream returned an unexpected chat completion",
                                body=resp.content, retryable=True, failover=True, kind="protocol") from e
        usage = data.get("usage") or {}
        message = {
            "id": f"msg_gw_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "model": payload["model"],
            "content": [{"type": "text", "text": text}],
            "stop_reason": FINISH_REASONS.get(choice.get("finish_reason") or "stop", "end_turn"),
            "stop_sequence": None,
            "usage": {"input_tokens": int(usage.get("prompt_tokens") or 0),
                      "output_tokens": int(usage.get("completion_tokens") or 0)},
        }
        return Completion(message, {}, payload["model"])

    async def stream(self, body: dict[str, Any], headers: Mapping[str, str]) -> StreamHandle:
        payload = self.translate_request(body, stream=True)
        req = self.client.build_request("POST", f"{self.cfg.base_url}/v1/chat/completions",
                                        content=json.dumps(payload).encode(), headers=self._headers(),
                                        timeout=self.timeout)
        try:
            resp = await self.client.send(req, stream=True)
        except httpx.HTTPError as e:
            raise transport_error(self.name, e) from e
        if resp.status_code != 200:
            content = await resp.aread()
            await resp.aclose()
            raise _translate_error(self.name, resp.status_code, content, resp.headers)
        return StreamHandle(_translate_stream(self.name, resp, payload["model"]), {}, resp.aclose, payload["model"])


async def _translate_stream(name: str, resp: httpx.Response, model: str) -> AsyncIterator[bytes]:
    """Chat-completion chunks in, Messages API events out."""
    parser = SSEParser()
    started = False
    stop_reason = "end_turn"
    usage = {"input_tokens": 0, "output_tokens": 0}
    msg_id = f"msg_gw_{uuid.uuid4().hex[:24]}"

    def start() -> list[bytes]:
        return [
            format_event("message_start", {"type": "message_start", "message": {
                "id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}}),
            format_event("content_block_start", {"type": "content_block_start", "index": 0,
                                                 "content_block": {"type": "text", "text": ""}}),
        ]

    try:
        done = False
        async for raw in resp.aiter_bytes():
            for _event, data in parser.feed(raw):
                if data.strip() == "[DONE]":
                    done = True
                    continue
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = {"input_tokens": int(chunk["usage"].get("prompt_tokens") or 0),
                             "output_tokens": int(chunk["usage"].get("completion_tokens") or 0)}
                for choice in chunk.get("choices") or []:
                    if not started:
                        for b in start():
                            yield b
                        started = True
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        yield format_event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                                   "delta": {"type": "text_delta", "text": piece}})
                    if choice.get("finish_reason"):
                        stop_reason = FINISH_REASONS.get(choice["finish_reason"], "end_turn")
        if not done:
            raise UpstreamError(name, None, "stream ended without [DONE]", retryable=True, failover=True, kind="stream")
    except httpx.HTTPError as e:
        raise transport_error(name, e) from e
    if not started:
        for b in start():
            yield b
    yield format_event("content_block_stop", {"type": "content_block_stop", "index": 0})
    yield format_event("message_delta", {"type": "message_delta",
                                         "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                         "usage": usage})
    yield format_event("message_stop", {"type": "message_stop"})


def _translate_error(name: str, status: int, content: bytes, headers: httpx.Headers) -> UpstreamError:
    err = classify(name, status, content, headers)
    # OpenAI-style bodies look like {"error": {"message": ...}}; reshape to Anthropic's.
    try:
        msg = json.loads(content)["error"]["message"]
    except Exception:
        msg = err.message
    err.body = json.dumps({"type": "error", "error": {"type": ERROR_TYPES.get(status, "api_error"),
                                                      "message": f"{name}: {msg}"}}).encode()
    err.message = msg
    return err

