"""Upstream HTTP clients: aiohttp's connection pool, behind httpx's interface, with our own queue.

Why not httpx's default pool: httpcore 1.0 rescans its pool on every request, and part of that
scan counts idle connections once per idle connection, so the cost per request grows with the
square of the pool size. Under load it was most of the gateway's CPU and capped throughput near
165 req/s on the dev laptop (profiles and numbers in DECISIONS.md, 2026-12-13). An LLM gateway
needs a big pool, since every upstream call holds a connection for seconds.

`httpx-aiohttp` runs requests on aiohttp's connector instead, and maps its errors to httpx's
exception types, so the upstream adapters and their tests are unchanged.

On top of it, a semaphore caps the requests open to one upstream and queues the rest in order.
A slot is held until the response body is closed, so a stream keeps its slot while it runs, and
the number of open slots is exported as `gateway_upstream_in_flight`.
"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import httpx


class _ReleasingStream(httpx.AsyncByteStream):
    def __init__(self, inner: httpx.AsyncByteStream, release):
        self._inner = inner
        self._release = release

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            yield chunk

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._release()


class BoundedTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport, limit: int):
        self.inner = inner
        self.limit = limit
        self._sem = asyncio.Semaphore(limit)

    @property
    def in_flight(self) -> int:
        return self.limit - self._sem._value

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await self._sem.acquire()
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                self._sem.release()

        try:
            response = await self.inner.handle_async_request(request)
        except BaseException:
            release()
            raise
        if response.is_closed:
            # Already read in full (httpx does this for a Response built from bytes): nothing
            # will close it again, so free the slot now.
            release()
            return response
        response.stream = _ReleasingStream(response.stream, release)
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


def upstream_client(limit: int, transport: httpx.AsyncBaseTransport | None = None,
                    http: str = "aiohttp") -> httpx.AsyncClient:
    """A client for one upstream: at most `limit` requests in flight, the rest wait in order."""
    if transport is None and http == "httpx":
        transport = httpx.AsyncHTTPTransport(limits=httpx.Limits(
            max_connections=limit + 8, max_keepalive_connections=limit + 8, keepalive_expiry=30))
    if transport is None:
        # aiohttp's connection pool under httpx's interface: its bookkeeping is O(1) per request.
        # The pool is slightly larger than the limit, so a request never waits inside it.
        from httpx_aiohttp import AiohttpTransport

        transport = AiohttpTransport(limits=httpx.Limits(
            max_connections=limit + 8, max_keepalive_connections=limit + 8, keepalive_expiry=30))
    return httpx.AsyncClient(transport=BoundedTransport(transport, limit))
