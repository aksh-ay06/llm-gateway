import json

import pytest

from llm_gateway.sse import MessageAccumulator, SSEParser, StreamIncomplete, format_event, synthesize_stream

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [
        {"type": "thinking", "thinking": "let me think", "signature": "sig=="},
        {"type": "text", "text": "Hello, world. " * 5},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"claim_id": "C-1", "n": [1, 2]}},
        {"type": "redacted_thinking", "data": "opaque"},
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 42, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 0},
}


def accumulate(chunks):
    p, acc = SSEParser(), MessageAccumulator()
    for c in chunks:
        for ev, data in p.feed(c):
            acc.add(ev, data)
    for ev, data in p.flush():
        acc.add(ev, data)
    return acc


@pytest.mark.parametrize("chunk_chars", [0, 3])
def test_synthesize_then_accumulate_round_trips(chunk_chars):
    acc = accumulate(list(synthesize_stream(MESSAGE, chunk_chars=chunk_chars)))
    assert acc.result() == MESSAGE


def test_round_trip_survives_byte_by_byte_delivery():
    raw = b"".join(synthesize_stream(MESSAGE))
    acc = accumulate([raw[i : i + 1] for i in range(len(raw))])
    assert acc.result() == MESSAGE


def test_parser_handles_crlf_comments_and_multiline_data():
    p = SSEParser()
    out = p.feed(b": keep-alive\r\nevent: a\r\ndata: line1\r\ndata: line2\r\n\r\n")
    assert out == [("a", "line1\nline2")]


def test_parser_crlf_split_across_chunks():
    p = SSEParser()
    assert p.feed(b"event: a\r") == []
    assert p.feed(b"\ndata: x\r\n\r\n") == [("a", "x")]


def test_parser_bare_cr_line_endings():
    p = SSEParser()
    assert p.feed(b"event: a\rdata: x\r\r ") == [("a", "x")]


def test_parser_flush_emits_final_event_without_blank_line():
    p = SSEParser()
    assert p.feed(b"event: a\ndata: x") == []
    assert p.flush() == [("a", "x")]


def test_parser_default_event_name_and_no_space_after_colon():
    p = SSEParser()
    assert p.feed(b"data:{}\n\n") == [("message", "{}")]


def test_parser_handles_utf8_split_mid_character():
    text = "café ✓ 日本"
    raw = f"event: d\ndata: {text}\n\n".encode()
    cut = raw.index("✓".encode()) + 1  # inside the 3-byte check mark
    p = SSEParser()
    assert p.feed(raw[:cut]) == []
    assert p.feed(raw[cut:]) == [("d", text)]


def test_round_trip_non_ascii_byte_by_byte():
    msg = {**MESSAGE, "content": [{"type": "text", "text": "Coverage: ✓ approuvé — 保険"}], "stop_reason": "end_turn"}
    raw = b"".join(synthesize_stream(msg)).replace(b"\\u2713", "✓".encode())
    acc = accumulate([raw[i : i + 1] for i in range(len(raw))])
    assert acc.result() == msg


def test_incomplete_stream_raises():
    chunks = list(synthesize_stream(MESSAGE))[:-1]  # no message_stop
    with pytest.raises(StreamIncomplete):
        accumulate(chunks).result()


def test_empty_stream_raises():
    with pytest.raises(StreamIncomplete):
        accumulate([]).result()


def test_usage_in_message_delta_overwrites_not_adds():
    acc = MessageAccumulator()
    acc.add("message_start", json.dumps({"type": "message_start", "message": {"id": "m", "content": [], "usage": {"input_tokens": 5, "output_tokens": 1}}}))
    acc.add("message_delta", json.dumps({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9, "input_tokens": None}}))
    acc.add("message_stop", "{}")
    assert acc.result()["usage"] == {"input_tokens": 5, "output_tokens": 9}


def test_malformed_tool_json_is_flagged():
    acc = MessageAccumulator()
    acc.add("message_start", json.dumps({"type": "message_start", "message": {"id": "m", "usage": {}}}))
    acc.add("content_block_start", json.dumps({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "n", "input": {}}}))
    acc.add("content_block_delta", json.dumps({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a": '}}))
    acc.add("content_block_stop", json.dumps({"type": "content_block_stop", "index": 0}))
    acc.add("message_stop", "{}")
    assert acc.json_ok is False
    assert acc.result()["content"][0]["input"] == {}


def test_error_event_is_recorded_and_garbage_ignored():
    acc = MessageAccumulator()
    acc.add("error", json.dumps({"type": "error", "error": {"type": "overloaded_error", "message": "x"}}))
    acc.add("ping", "not json")
    assert acc.error["type"] == "overloaded_error"


def test_citations_round_trip():
    msg = {**MESSAGE, "content": [{"type": "text", "text": "cited", "citations": [{"type": "char_location", "cited_text": "c"}]}],
           "stop_reason": "end_turn"}
    assert accumulate(list(synthesize_stream(msg))).result() == msg


def test_stop_details_carried_through():
    msg = {**MESSAGE, "content": [], "stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "cyber"}}
    assert accumulate(list(synthesize_stream(msg))).result()["stop_details"]["category"] == "cyber"
