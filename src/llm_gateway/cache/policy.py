"""Which requests and responses may be cached, and how cache keys are built.

Both caches are scoped per app: one app can never receive an answer generated for another, or
probe what another app asked.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

# Fields that don't change what the model returns. Everything else is part of the key.
IGNORED_FIELDS = {"stream", "metadata"}
# Fields that change the answer for the same question, and so scope the semantic cache.
# max_tokens and sampling are left out on purpose: only complete answers are stored.
SEMANTIC_IGNORED = IGNORED_FIELDS | {"messages", "max_tokens", "temperature", "top_p", "top_k"}
KEY_HEADERS = ("anthropic-version", "anthropic-beta")
CACHEABLE_STOPS = {"end_turn", "stop_sequence", "tool_use"}
# Server tools fetch live data (web search, code execution); their answers go stale.
LIVE_BLOCK_TYPES = {"server_tool_use", "web_search_tool_result", "web_fetch_tool_result",
                    "code_execution_tool_result", "bash_code_execution_tool_result", "mcp_tool_use",
                    "mcp_tool_result"}


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _header_part(headers: Mapping[str, str]) -> dict[str, str]:
    h = {k.lower(): v for k, v in headers.items()}
    out = {k: h.get(k, "") for k in KEY_HEADERS}
    # Beta lists are order-insensitive.
    out["anthropic-beta"] = ",".join(sorted(b.strip() for b in out["anthropic-beta"].split(",") if b.strip()))
    return out


def exact_key(app: str, body: Mapping[str, Any], headers: Mapping[str, str]) -> str:
    payload = {"app": app, "body": {k: v for k, v in body.items() if k not in IGNORED_FIELDS},
               "headers": _header_part(headers)}
    return hashlib.sha256(canonical(payload).encode()).hexdigest()


def semantic_scope(app: str, body: Mapping[str, Any], headers: Mapping[str, str]) -> str:
    payload = {"app": app, "rest": {k: v for k, v in body.items() if k not in SEMANTIC_IGNORED},
               "headers": _header_part(headers)}
    return hashlib.sha256(canonical(payload).encode()).hexdigest()


def request_uses_live_tools(body: Mapping[str, Any]) -> bool:
    """Server tools (type other than custom) make answers time-dependent."""
    for tool in body.get("tools") or []:
        if isinstance(tool, dict) and tool.get("type") not in (None, "custom"):
            return True
    return bool(body.get("mcp_servers")) or bool(body.get("container"))


def response_cacheable(message: Mapping[str, Any]) -> bool:
    if message.get("stop_reason") not in CACHEABLE_STOPS:
        return False
    for block in message.get("content") or []:
        if isinstance(block, dict) and block.get("type") in LIVE_BLOCK_TYPES:
            return False
    return True


def semantic_query_text(body: Mapping[str, Any]) -> str | None:
    """The question, if the request is one user turn of plain text; otherwise None.

    Multi-turn conversations and tool loops are never matched by meaning: the earlier turns
    change what a good answer is.
    """
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 1:
        return None
    m = msgs[0]
    if not isinstance(m, dict) or m.get("role") != "user":
        return None
    if body.get("tools"):
        return None
    c = m.get("content")
    if isinstance(c, str):
        return c if c.strip() else None
    if isinstance(c, list) and c and all(isinstance(b, dict) and b.get("type") == "text" for b in c):
        text = "\n".join(str(b.get("text", "")) for b in c)
        return text if text.strip() else None
    return None
