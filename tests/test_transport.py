import asyncio

import httpx
import pytest

from llm_gateway.upstreams.transport import BoundedTransport, upstream_client


class Chunks(httpx.AsyncByteStream):
    async def __aiter__(self):
        for _ in range(3):
            yield b"data: x\n\n"


class SlowTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.active = 0
        self.peak = 0

    async def handle_async_request(self, request):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if request.url.path == "/boom":
                raise httpx.ConnectError("boom", request=request)
            await asyncio.sleep(0.01)
        finally:
            self.active -= 1
        if request.url.path == "/bytes":  # httpx reads and closes these at construction
            return httpx.Response(200, content=b"done")
        return httpx.Response(200, stream=Chunks())


async def test_limits_concurrency_and_releases_after_body_read():
    inner = SlowTransport()
    c = upstream_client(3, inner)
    rs = await asyncio.gather(*(c.get("http://u/x") for _ in range(20)))
    assert all(r.status_code == 200 for r in rs) and inner.peak <= 3
    assert c._transport.in_flight == 0


async def test_errors_release_the_slot():
    c = upstream_client(1, SlowTransport())
    for _ in range(3):
        with pytest.raises(httpx.ConnectError):
            await c.get("http://u/boom")
    assert c._transport.in_flight == 0
    assert (await c.get("http://u/x")).status_code == 200


async def test_stream_holds_slot_until_closed():
    c = upstream_client(1, SlowTransport())
    req = c.build_request("GET", "http://u/x")
    resp = await c.send(req, stream=True)
    assert c._transport.in_flight == 1
    second = asyncio.create_task(c.get("http://u/x"))
    await asyncio.sleep(0.05)
    assert not second.done()  # waiting for the slot
    await resp.aclose()
    assert (await second).status_code == 200 and c._transport.in_flight == 0


async def test_cancelled_waiter_does_not_leak():
    c = upstream_client(1, SlowTransport())
    resp = await c.send(c.build_request("GET", "http://u/x"), stream=True)
    waiter = asyncio.create_task(c.get("http://u/x"))
    await asyncio.sleep(0.01)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await resp.aclose()
    assert c._transport.in_flight == 0
    assert (await c.get("http://u/x")).status_code == 200


async def test_close_twice_releases_once():
    t = BoundedTransport(SlowTransport(), 2)
    c = httpx.AsyncClient(transport=t)
    resp = await c.send(c.build_request("GET", "http://u/x"), stream=True)
    await resp.aclose()
    await resp.aclose()
    assert t.in_flight == 0 and t._sem._value == 2


async def test_pre_read_response_releases_immediately():
    c = upstream_client(1, SlowTransport())
    for _ in range(3):
        assert (await asyncio.wait_for(c.get("http://u/bytes"), 2)).text == "done"
    assert c._transport.in_flight == 0


def test_transport_choice():
    from httpx_aiohttp import AiohttpTransport

    assert isinstance(upstream_client(10)._transport.inner, AiohttpTransport)
    assert isinstance(upstream_client(10, http="httpx")._transport.inner, httpx.AsyncHTTPTransport)
    from llm_gateway.config import ConfigError

    from .conftest import make_config

    assert make_config(server={"ledger_path": ":memory:", "upstream_http": "httpx"}).server.upstream_http == "httpx"
    with pytest.raises(ConfigError):
        make_config(server={"ledger_path": ":memory:", "upstream_http": "curl"})


async def test_aiohttp_transport_against_a_real_server():
    """The default upstream client, over real sockets: plain, streamed, and refused connections."""
    import socket
    import threading
    import time

    import uvicorn

    from llm_gateway.mock_upstream import MockSettings, create_mock_app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(create_mock_app(MockSettings()), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.02)
    c = upstream_client(4)
    body = {"model": "m", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}
    try:
        r = await c.post(f"http://127.0.0.1:{port}/v1/messages", json=body)
        assert r.status_code == 200 and r.json()["type"] == "message"
        async with c.stream("POST", f"http://127.0.0.1:{port}/v1/messages", json={**body, "stream": True}) as resp:
            raw = b"".join([chunk async for chunk in resp.aiter_bytes()])
        assert b"event: message_stop" in raw
        assert c._transport.in_flight == 0
        with pytest.raises(httpx.ConnectError):
            await c.post("http://127.0.0.1:9/v1/messages", json=body)
        assert c._transport.in_flight == 0
    finally:
        await c.aclose()
        srv.should_exit = True
