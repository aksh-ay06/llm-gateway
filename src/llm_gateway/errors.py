"""Errors in the Anthropic API's shape, so client SDKs raise their usual typed exceptions.

    {"type": "error", "error": {"type": "...", "message": "..."}, "request_id": "..."}
"""

from __future__ import annotations

import json
from typing import Mapping

from fastapi.responses import JSONResponse

ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    402: "billing_error",
    403: "permission_error",
    404: "not_found_error",
    409: "conflict_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "api_error",
    504: "timeout_error",
    529: "overloaded_error",
}


class GatewayError(Exception):
    """An error the gateway itself raises, turned into an Anthropic-shaped response."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        error_type: str | None = None,
        headers: Mapping[str, str] | None = None,
        retryable: bool | None = None,
        details: Mapping[str, object] | None = None,
    ):
        super().__init__(message)
        self.details = dict(details) if details else None
        self.status = status
        self.message = message
        self.error_type = error_type or ERROR_TYPES.get(status, "api_error")
        self.headers = dict(headers or {})
        # Tell the SDK not to retry errors that retrying cannot fix (budget exhausted, bad key).
        if retryable is not None:
            self.headers["x-should-retry"] = "true" if retryable else "false"

    def body(self, request_id: str | None = None) -> dict:
        body = error_body(self.error_type, self.message, request_id)
        if self.details:
            body["error"]["details"] = self.details  # e.g. {"error_code": "thread_not_found"}: the SDK acts on it
        return body


def error_body(error_type: str, message: str, request_id: str | None = None) -> dict:
    body: dict = {"type": "error", "error": {"type": error_type, "message": message}}
    if request_id:
        body["request_id"] = request_id
    return body


def error_response(err: GatewayError, request_id: str | None, extra_headers: Mapping[str, str] | None = None) -> JSONResponse:
    headers = {**err.headers, **(extra_headers or {})}
    return JSONResponse(err.body(request_id), status_code=err.status, headers=headers)


def sse_error_event(error_type: str, message: str) -> bytes:
    """The `error` event the API sends when a stream fails after it started."""
    data = json.dumps({"type": "error", "error": {"type": error_type, "message": message}})
    return f"event: error\ndata: {data}\n\n".encode()
