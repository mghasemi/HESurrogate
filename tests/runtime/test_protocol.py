"""Wire protocol: framing, truncation and the plaintext refusal."""

from __future__ import annotations

import json

import pytest

from hesurrogate.runtime.protocol import (
    MAX_PAYLOADS,
    ProtocolError,
    RemoteResponse,
    frame_request,
    frame_response,
    parse_request,
    parse_response,
)


def test_request_roundtrip_preserves_order_and_bytes():
    payloads = [b"ciphertext-0", b"ciphertext-1", b"ciphertext-2"]
    body = frame_request(b"evaluation-keys", payloads)
    keys, parsed = parse_request(body)
    assert keys == b"evaluation-keys"
    assert parsed == payloads


def test_response_roundtrip():
    body = frame_response([b"a", b"b"])
    assert parse_response(body) == [b"a", b"b"]
    assert RemoteResponse((b"a", b"b")).to_bytes() == body


def test_plaintext_json_is_refused_with_a_pointer_to_the_client():
    with pytest.raises(ProtocolError, match="plaintext features are refused"):
        parse_request(json.dumps({"features": [[1, 2, 3, 4]]}).encode())


def test_truncated_and_trailing_frames_are_rejected():
    body = frame_request(b"keys", [b"payload"])
    with pytest.raises(ProtocolError, match="truncated"):
        parse_request(body[:-1])
    with pytest.raises(ProtocolError, match="trailing bytes"):
        parse_request(body + b"\x00")


def test_empty_and_oversized_batches_are_rejected():
    with pytest.raises(ProtocolError, match="at least one payload"):
        frame_request(b"keys", [])
    with pytest.raises(ProtocolError, match="non-empty bytes"):
        frame_request(b"", [b"payload"])
    with pytest.raises(ProtocolError, match="limit"):
        frame_request(b"keys", [b"x"] * (MAX_PAYLOADS + 1))
