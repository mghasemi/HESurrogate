"""Wire format between the client SDK and the server runtime.

The server must never receive plaintext features, so the only thing that crosses the
boundary is a length-framed blob: the serialized evaluation keys followed by one
serialized ciphertext per row.

Layout (all integers big-endian)::

    request  = MAGIC | version:u8 | count:u32 | ek_len:u64 | ek | (len:u64 | payload){count}
    response = MAGIC | version:u8 | count:u32 | (len:u64 | payload){count}

Framing is explicit rather than JSON+base64: base64 inflates ciphertexts by a third and
a JSON parser would happily accept a plaintext feature matrix under the same content
type. ``parse_request`` refuses anything that is not exactly one frame, so a truncated
or concatenated body is an error, not a silently shorter batch.

Nothing here imports the FHE backend.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_FRAME_BYTES",
    "MAGIC",
    "PROTOCOL_VERSION",
    "ProtocolError",
    "RemoteResponse",
    "frame_request",
    "frame_response",
    "parse_request",
    "parse_response",
]

MAGIC = b"HEF1"
PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 64 * 1024 * 1024
MAX_PAYLOADS = 4096

_HEADER = struct.Struct(">4sBI")
_LENGTH = struct.Struct(">Q")


class ProtocolError(ValueError):
    """A body that is not exactly one well-formed HESurrogate frame."""


@dataclass(frozen=True)
class RemoteResponse:
    """Server output: one serialized ciphertext per row, in request order."""

    payloads: tuple[bytes, ...]

    def to_bytes(self) -> bytes:
        return frame_response(self.payloads)


def _check_count(count: int) -> None:
    if count < 1:
        raise ProtocolError("a frame must carry at least one payload")
    if count > MAX_PAYLOADS:
        raise ProtocolError(f"frame carries {count} payloads; the limit is {MAX_PAYLOADS}")


def frame_request(evaluation_keys: bytes, payloads: Sequence[bytes]) -> bytes:
    """Serialize evaluation keys plus one payload per row."""
    if not isinstance(evaluation_keys, (bytes, bytearray)) or not evaluation_keys:
        raise ProtocolError("evaluation keys must be a non-empty bytes object")
    payloads = tuple(bytes(payload) for payload in payloads)
    _check_count(len(payloads))
    body = bytearray(_HEADER.pack(MAGIC, PROTOCOL_VERSION, len(payloads)))
    body += _LENGTH.pack(len(evaluation_keys))
    body += evaluation_keys
    for payload in payloads:
        if not payload:
            raise ProtocolError("a payload cannot be empty")
        body += _LENGTH.pack(len(payload))
        body += payload
    if len(body) > MAX_FRAME_BYTES:
        raise ProtocolError(
            f"request is {len(body)} bytes; the limit is {MAX_FRAME_BYTES} "
            "(lower the batch size rather than raising the limit)"
        )
    return bytes(body)


def parse_request(data: bytes) -> tuple[bytes, list[bytes]]:
    """Split a request frame into ``(evaluation_keys, payloads)``."""
    view = memoryview(data)
    if len(view) > MAX_FRAME_BYTES:
        raise ProtocolError(f"request is {len(view)} bytes; the limit is {MAX_FRAME_BYTES}")
    magic, version, count = _read_header(view)
    if magic != MAGIC:
        raise ProtocolError(
            "body is not a HESurrogate request frame. This endpoint accepts serialized "
            "ciphertexts only — plaintext features are refused by design."
        )
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    _check_count(count)
    offset = _HEADER.size
    evaluation_keys, offset = _read_blob(view, offset, "evaluation keys")
    payloads: list[bytes] = []
    for _ in range(count):
        payload, offset = _read_blob(view, offset, "payload")
        payloads.append(payload)
    if offset != len(view):
        raise ProtocolError(
            f"{len(view) - offset} trailing bytes after {count} payloads; a frame must be exact"
        )
    return evaluation_keys, payloads


def frame_response(payloads: Sequence[bytes]) -> bytes:
    """Serialize one server output per row."""
    payloads = tuple(bytes(payload) for payload in payloads)
    _check_count(len(payloads))
    body = bytearray(_HEADER.pack(MAGIC, PROTOCOL_VERSION, len(payloads)))
    for payload in payloads:
        if not payload:
            raise ProtocolError("a payload cannot be empty")
        body += _LENGTH.pack(len(payload))
        body += payload
    if len(body) > MAX_FRAME_BYTES:
        raise ProtocolError(f"response is {len(body)} bytes; the limit is {MAX_FRAME_BYTES}")
    return bytes(body)


def parse_response(data: bytes) -> list[bytes]:
    """Split a response frame into per-row payloads."""
    view = memoryview(data)
    if len(view) > MAX_FRAME_BYTES:
        raise ProtocolError(f"response is {len(view)} bytes; the limit is {MAX_FRAME_BYTES}")
    magic, version, count = _read_header(view)
    if magic != MAGIC:
        raise ProtocolError("body is not a HESurrogate response frame")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    _check_count(count)
    offset = _HEADER.size
    payloads: list[bytes] = []
    for _ in range(count):
        payload, offset = _read_blob(view, offset, "payload")
        payloads.append(payload)
    if offset != len(view):
        raise ProtocolError(
            f"{len(view) - offset} trailing bytes after {count} payloads; a frame must be exact"
        )
    return payloads


def _read_header(view: memoryview) -> tuple[bytes, int, int]:
    if len(view) < _HEADER.size:
        raise ProtocolError("body is shorter than a frame header")
    return _HEADER.unpack_from(view, 0)


def _read_blob(view: memoryview, offset: int, label: str) -> tuple[bytes, int]:
    if offset + _LENGTH.size > len(view):
        raise ProtocolError(f"truncated {label} length")
    (length,) = _LENGTH.unpack_from(view, offset)
    offset += _LENGTH.size
    if length == 0:
        raise ProtocolError(f"{label} cannot be empty")
    if offset + length > len(view):
        raise ProtocolError(
            f"truncated {label}: declares {length} bytes, {len(view) - offset} left"
        )
    return bytes(view[offset : offset + length]), offset + length
