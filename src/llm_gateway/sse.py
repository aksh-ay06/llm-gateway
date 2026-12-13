"""Server-sent events for the Messages API.

- `SSEParser` splits a byte stream into (event, data) pairs, across arbitrary chunk boundaries.
- `MessageAccumulator` rebuilds the final Message from stream events, so a streamed response can
  be costed, logged and cached like a non-streamed one.
- `synthesize_stream` turns a stored Message back into the event sequence, so a cache hit can be
  served to a client that asked for a stream.
"""

from __future__ import annotations

import codecs
import copy
import json
from typing import Any, Iterator


def format_event(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


class SSEParser:
    """Incremental parser. Feed bytes; get complete events back."""

    def __init__(self) -> None:
        self._buf = ""
        # Decode incrementally: a chunk boundary can fall inside a multi-byte character.
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._event: str | None = None
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> list[tuple[str, str]]:
        self._buf += self._decoder.decode(chunk)
        out: list[tuple[str, str]] = []
        while True:
            # Lines end in \n, \r\n or \r. Keep a trailing lone \r: it may be half of \r\n.
            n, r = self._buf.find("\n"), self._buf.find("\r")
            candidates = [i for i in (n, r) if i >= 0]
            if not candidates:
                break
            idx = min(candidates)
            if self._buf[idx] == "\r" and idx + 1 == len(self._buf):
                break
            line = self._buf[:idx]
            skip = 2 if self._buf[idx] == "\r" and self._buf[idx + 1] == "\n" else 1
            self._buf = self._buf[idx + skip :]
            ev = self._line(line)
            if ev:
                out.append(ev)
        return out

    def flush(self) -> list[tuple[str, str]]:
        """End of stream: a final event without its blank line still counts."""
        out = []
        self._buf += self._decoder.decode(b"", final=True)
        if self._buf:
            ev = self._line(self._buf.rstrip("\r"))
            self._buf = ""
            if ev:
                out.append(ev)
        ev = self._line("")
        if ev:
            out.append(ev)
        return out

    def _line(self, line: str) -> tuple[str, str] | None:
        if line == "":
            if not self._data and self._event is None:
                return None
            ev = (self._event or "message", "\n".join(self._data))
            self._event, self._data = None, []
            return ev
        if line.startswith(":"):
            return None  # comment / keep-alive
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            self._event = value
        elif field == "data":
            self._data.append(value)
        return None


class StreamIncomplete(Exception):
    """The stream ended or failed before `message_stop`."""


class MessageAccumulator:
    """Rebuilds the Message object from Messages API stream events."""

    def __init__(self) -> None:
        self.message: dict[str, Any] | None = None
        self._blocks: dict[int, dict[str, Any]] = {}
        self._json_parts: dict[int, list[str]] = {}
        self.done = False
        self.error: dict[str, Any] | None = None
        self.json_ok = True  # False if a tool input couldn't be parsed

    def add(self, event: str, data: str) -> None:
        try:
            d = json.loads(data) if data else {}
        except json.JSONDecodeError:
            return
        etype = d.get("type", event)
        if etype == "message_start":
            self.message = copy.deepcopy(d.get("message") or {})
            self.message.setdefault("content", [])
            self.message.setdefault("usage", {})
        elif etype == "content_block_start":
            idx = d.get("index", len(self._blocks))
            block = copy.deepcopy(d.get("content_block") or {})
            if block.get("type") in ("tool_use", "server_tool_use") and block.get("input") == {}:
                self._json_parts[idx] = []
            self._blocks[idx] = block
        elif etype == "content_block_delta":
            self._delta(d.get("index", 0), d.get("delta") or {})
        elif etype == "content_block_stop":
            idx = d.get("index", 0)
            parts = self._json_parts.pop(idx, None)
            if parts is not None and idx in self._blocks:
                raw = "".join(parts)
                try:
                    self._blocks[idx]["input"] = json.loads(raw) if raw else {}
                except json.JSONDecodeError:
                    self.json_ok = False
                    self._blocks[idx]["input"] = {}
        elif etype == "message_delta":
            if self.message is None:
                return
            for k, v in (d.get("delta") or {}).items():
                self.message[k] = v
            # Usage in message_delta is cumulative: it overwrites, never adds.
            for k, v in (d.get("usage") or {}).items():
                if v is not None:
                    self.message["usage"][k] = v
        elif etype == "message_stop":
            self.done = True
        elif etype == "error":
            self.error = d.get("error") or {"type": "api_error", "message": "stream error"}

    def _delta(self, idx: int, delta: dict[str, Any]) -> None:
        block = self._blocks.setdefault(idx, {"type": "text", "text": ""})
        dtype = delta.get("type")
        if dtype == "text_delta":
            block["text"] = block.get("text", "") + delta.get("text", "")
        elif dtype == "input_json_delta":
            self._json_parts.setdefault(idx, []).append(delta.get("partial_json", ""))
        elif dtype == "thinking_delta":
            block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
        elif dtype == "signature_delta":
            block["signature"] = delta.get("signature", "")
        elif dtype == "citations_delta":
            block.setdefault("citations", []).append(delta.get("citation"))

    def result(self) -> dict[str, Any]:
        if self.message is None or not self.done:
            raise StreamIncomplete("stream ended before message_stop")
        msg = copy.deepcopy(self.message)
        msg["content"] = [self._blocks[i] for i in sorted(self._blocks)]
        return msg


def synthesize_stream(message: dict[str, Any], chunk_chars: int = 0) -> Iterator[bytes]:
    """Replay a complete Message as the stream events the API would have sent.

    `chunk_chars` > 0 splits long text into several deltas (only cosmetic for clients).
    """
    msg = copy.deepcopy(message)
    blocks = msg.pop("content", []) or []
    usage = dict(msg.get("usage") or {})
    start = {**msg, "content": [], "stop_reason": None, "stop_sequence": None,
             "usage": {**usage, "output_tokens": min(1, usage.get("output_tokens", 0) or 0)}}
    yield format_event("message_start", {"type": "message_start", "message": start})
    for i, block in enumerate(blocks):
        btype = block.get("type")
        if btype == "text":
            empty = {k: v for k, v in block.items() if k != "citations"}
            empty["text"] = ""
            yield format_event("content_block_start", {"type": "content_block_start", "index": i, "content_block": empty})
            for c in block.get("citations") or []:
                yield format_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "citations_delta", "citation": c}})
            for piece in _chunks(block.get("text", ""), chunk_chars):
                yield format_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": piece}})
        elif btype in ("tool_use", "server_tool_use"):
            yield format_event("content_block_start", {"type": "content_block_start", "index": i, "content_block": {**block, "input": {}}})
            yield format_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": json.dumps(block.get("input", {}))}})
        elif btype == "thinking":
            yield format_event("content_block_start", {"type": "content_block_start", "index": i, "content_block": {**block, "thinking": "", "signature": ""}})
            if block.get("thinking"):
                yield format_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": block["thinking"]}})
            if block.get("signature"):
                yield format_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": block["signature"]}})
        else:
            # Other block types (redacted thinking, server tool results) arrive whole in the start event.
            yield format_event("content_block_start", {"type": "content_block_start", "index": i, "content_block": block})
        yield format_event("content_block_stop", {"type": "content_block_stop", "index": i})
    delta = {"stop_reason": message.get("stop_reason"), "stop_sequence": message.get("stop_sequence")}
    if "stop_details" in message:
        delta["stop_details"] = message["stop_details"]
    yield format_event("message_delta", {"type": "message_delta", "delta": delta, "usage": usage})
    yield format_event("message_stop", {"type": "message_stop"})


def _chunks(text: str, size: int) -> Iterator[str]:
    if not text:
        return
    if size <= 0:
        yield text
        return
    for i in range(0, len(text), size):
        yield text[i : i + size]
