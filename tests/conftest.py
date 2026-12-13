import hashlib

import httpx
import pytest

from llm_gateway.config import parse_config
from llm_gateway.mock_upstream import MockSettings, create_mock_app

APP_KEY = "test-key-coverage"
APP_KEY_2 = "test-key-triage"


def asgi_client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app))


class MultiTransport(httpx.AsyncBaseTransport):
    """Routes each request to the mock app registered for its host."""

    def __init__(self, apps):
        self.transports = {host: httpx.ASGITransport(app=app) for host, app in apps.items()}

    async def handle_async_request(self, request):
        t = self.transports.get(request.url.host)
        if t is None:
            raise httpx.ConnectError(f"no route to {request.url.host}", request=request)
        return await t.handle_async_request(request)


@pytest.fixture
def mocks():
    """Two mock Anthropic upstreams: 'primary' and 'secondary'."""
    return {"primary": create_mock_app(MockSettings(seed=1)), "secondary": create_mock_app(MockSettings(seed=2))}


def make_config(**over):
    raw = {
        "server": {"ledger_path": ":memory:", "log_path": None},
        "upstreams": [
            {"name": "primary", "base_url": "http://primary"},
            {"name": "secondary", "base_url": "http://secondary"},
        ],
        "routing": {"attempts_per_upstream": 2, "backoff_base_s": 0.0, "backoff_max_s": 0.0,
                    "max_retry_after_s": 0.05, "breaker": {"failure_threshold": 3, "cooldown_s": 0.2}},
        "apps": [
            {"name": "coverage", "key_sha256": hashlib.sha256(APP_KEY.encode()).hexdigest(),
             "cache": {"exact": True, "semantic": True}},
            {"name": "triage", "key_sha256": hashlib.sha256(APP_KEY_2.encode()).hexdigest(),
             "cache": {"exact": True, "semantic": False}},
        ],
    }
    for k, v in over.items():
        raw[k] = v
    return parse_config(raw)
