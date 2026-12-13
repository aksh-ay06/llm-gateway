"""Anthropic Messages API upstream: a faithful pass-through.

The gateway forwards the request body as JSON and the response as received. It uses httpx rather
than the Anthropic SDK on purpose: a proxy has to pass on fields, beta headers and stream events
it does not know about, byte for byte, and the SDK would parse them into its own types first.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator, Mapping

import httpx

from .base import Completion, StreamHandle, Upstream, UpstreamError, classify, transport_error

DEFAULT_VERSION = "2023-06-01"
# Client headers that describe the request to Anthropic and must reach it unchanged.
FORWARDED = ("anthropic-version", "anthropic-beta")
# Upstream response headers worth handing back to the client.
RETURNED = ("request-id", "anthropic-organization-id")


class AnthropicUpstream(Upstream):
    def _headers(self, client_headers: Mapping[str, str], stream: bool) -> dict[str, str]:
        h = {k.lower(): v for k, v in client_headers.items()}
        out = {k: h[k] for k in FORWARDED if h.get(k)}
        out.setdefault("anthropic-version", DEFAULT_VERSION)
        out["content-type"] = "application/json"
        out["accept"] = "text/event-stream" if stream else "application/json"
        out.update(self._auth_headers())
        return out

    async def create(self, body: dict[str, Any], headers: Mapping[str, str]) -> Completion:
        payload = {**body}
        payload.pop("stream", None)
        try:
            resp = await self.client.post(
                f"{self.cfg.base_url}/v1/messages",
                content=json.dumps(payload).encode(),
                headers=self._headers(headers, stream=False),
                timeout=self.timeout,
            )
        except httpx.HTTPError as e:
            raise transport_error(self.name, e) from e
        if resp.status_code != 200:
            raise classify(self.name, resp.status_code, resp.content, resp.headers)
        try:
            message = resp.json()
        except ValueError as e:
            raise UpstreamError(self.name, 502, "upstream returned invalid JSON", body=resp.content,
                                retryable=True, failover=True, kind="protocol") from e
        if not isinstance(message, dict) or message.get("type") != "message":
            raise UpstreamError(self.name, 502, "upstream returned something other than a message",
                                body=resp.content, retryable=True, failover=True, kind="protocol")
        return Completion(message, _returned(resp.headers), message.get("model"))

    async def stream(self, body: dict[str, Any], headers: Mapping[str, str]) -> StreamHandle:
        payload = {**body, "stream": True}
        req = self.client.build_request(
            "POST",
            f"{self.cfg.base_url}/v1/messages",
            content=json.dumps(payload).encode(),
            headers=self._headers(headers, stream=True),
            timeout=self.timeout,
        )
        try:
            resp = await self.client.send(req, stream=True)
        except httpx.HTTPError as e:
            raise transport_error(self.name, e) from e
        if resp.status_code != 200:
            content = await resp.aread()
            await resp.aclose()
            raise classify(self.name, resp.status_code, content, resp.headers)
        ctype = resp.headers.get("content-type", "")
        if "text/event-stream" not in ctype:
            content = await resp.aread()
            await resp.aclose()
            raise UpstreamError(self.name, 502, f"expected an event stream, got {ctype or 'no content-type'}",
                                body=content, retryable=True, failover=True, kind="protocol")

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            except httpx.HTTPError as e:
                raise transport_error(self.name, e) from e

        return StreamHandle(chunks(), _returned(resp.headers), resp.aclose, body.get("model"))

    async def count_tokens(self, body: dict[str, Any], headers: Mapping[str, str]) -> tuple[int, bytes, dict[str, str]]:
        try:
            resp = await self.client.post(
                f"{self.cfg.base_url}/v1/messages/count_tokens",
                content=json.dumps(body).encode(),
                headers=self._headers(headers, stream=False),
                timeout=self.timeout,
            )
        except httpx.HTTPError as e:
            raise transport_error(self.name, e) from e
        if resp.status_code != 200:
            raise classify(self.name, resp.status_code, resp.content, resp.headers)
        return resp.status_code, resp.content, _returned(resp.headers)


def _returned(headers: httpx.Headers) -> dict[str, str]:
    return {k: headers[k] for k in RETURNED if k in headers}
