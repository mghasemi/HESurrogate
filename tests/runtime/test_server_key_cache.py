"""F5.3: in-memory evaluation-key cache on the serving runtime (deserialized keys)."""

from __future__ import annotations

import hashlib
import os
import time

import pytest

import hesurrogate.runtime.server.server as server_module
from hesurrogate.runtime.server import HEModelServer, RuntimePool
from hesurrogate.runtime.server.server import EVAL_KEY_CACHE_ENV


class _FakeDeployment:
    def __init__(self):
        self.seen: list[object] = []
        self.calls = 0

    def run(self, payload, evaluation_keys):
        self.calls += 1
        self.seen.append(evaluation_keys)
        return b"OUT:" + bytes(payload)


class _ParsedKey:
    def __init__(self, data: bytes):
        self.data = data
        self.identity = object()


def _patched_server(bundle_dir, monkeypatch, *, env: str | None = "1"):
    if env is None:
        monkeypatch.delenv(EVAL_KEY_CACHE_ENV, raising=False)
    else:
        monkeypatch.setenv(EVAL_KEY_CACHE_ENV, env)
    server = HEModelServer(bundle_dir)
    fake = _FakeDeployment()
    server._deployment = server_module._Loaded(server=fake, mtime=0.0)
    parsed: list[bytes] = []

    def parse(serialized: bytes):
        parsed.append(serialized)
        return _ParsedKey(serialized)

    monkeypatch.setattr(server_module, "deserialize_evaluation_keys", parse)
    return server, fake, parsed


def test_cache_disabled_passes_serialized_bytes_unchanged_and_never_parses(
    bundle_dir, monkeypatch
):
    server, fake, parsed = _patched_server(bundle_dir, monkeypatch, env="0")
    stats = server.eval_key_cache_stats()
    assert stats["enabled"] is False
    assert stats["limit_bytes"] == 0
    outputs = server.run(b"K1", [b"P1", b"P2"])
    assert outputs == [b"OUT:P1", b"OUT:P2"]
    assert parsed == []
    assert fake.seen == [b"K1", b"K1"]
    assert all(isinstance(item, bytes) for item in fake.seen)
    server.run(b"K1", [b"P3"])
    assert parsed == []
    stats = server.eval_key_cache_stats()
    assert stats["entries"] == 0 and stats["hits"] == 0 and stats["misses"] == 0


def test_cache_parses_once_per_key_and_reuses_the_deserialized_object(
    bundle_dir, monkeypatch
):
    server, fake, parsed = _patched_server(bundle_dir, monkeypatch, env="1")
    key = b"EVALUATION-KEY-ONE"
    outputs = server.run(key, [b"P1", b"P2"])
    assert outputs == [b"OUT:P1", b"OUT:P2"]
    assert parsed == [key]  # one parse for a multi-row request
    assert fake.seen[0] is fake.seen[1]
    assert isinstance(fake.seen[0], _ParsedKey)
    stats = server.eval_key_cache_stats()
    assert stats["misses"] == 1 and stats["hits"] == 0
    assert stats["entries"] == 1 and stats["bytes"] == len(key)

    server.run(key, [b"P3"])
    assert parsed == [key]  # hit: no re-parse
    assert fake.seen[2] is fake.seen[0]
    stats = server.eval_key_cache_stats()
    assert stats["hits"] == 1 and stats["misses"] == 1

    other = b"EVALUATION-KEY-TWO"
    server.run(other, [b"P4"])
    assert parsed == [key, other]
    assert server.eval_key_cache_stats()["entries"] == 2


def test_lru_eviction_honours_the_byte_cap(bundle_dir, monkeypatch):
    # 0.00015 MiB = 157 bytes: holds two 60-byte keys but not three.
    server, fake, parsed = _patched_server(bundle_dir, monkeypatch, env="0.00015")
    key_a = b"A" * 60
    key_b = b"B" * 60
    key_c = b"C" * 60
    server.run(key_a, [b"P"])
    server.run(key_b, [b"P"])
    server.run(key_a, [b"P"])  # touch A -> most recently used
    stats = server.eval_key_cache_stats()
    assert stats["entries"] == 2 and stats["bytes"] == 120
    assert stats["hits"] == 1

    server.run(key_c, [b"P"])  # evicts B (least recently used)
    stats = server.eval_key_cache_stats()
    assert stats["entries"] == 2 and stats["bytes"] == 120
    assert stats["evictions"] == 1
    assert len(parsed) == 3

    server.run(key_a, [b"P"])  # still cached
    assert len(parsed) == 3
    stats = server.eval_key_cache_stats()
    assert stats["hits"] == 2
    server.run(key_b, [b"P"])  # was evicted -> re-parsed
    assert len(parsed) == 4
    assert server.eval_key_cache_stats()["misses"] == 4


def test_key_larger_than_cap_is_used_but_not_retained_and_stats_are_metadata_only(
    bundle_dir, monkeypatch
):
    server, fake, parsed = _patched_server(bundle_dir, monkeypatch, env="0.00001")
    key = b"X" * 60
    server.run(key, [b"P"])
    server.run(key, [b"P"])
    assert len(parsed) == 2  # not cached

    stats = server.eval_key_cache_stats()
    assert set(stats) == {
        "enabled",
        "limit_bytes",
        "entries",
        "bytes",
        "hits",
        "misses",
        "skips",
        "evictions",
    }
    assert stats["entries"] == 0 and stats["bytes"] == 0
    assert stats["skips"] == 2 and stats["misses"] == 2
    render = repr(stats)
    assert "X" * 10 not in render
    assert hashlib.sha256(key).hexdigest() not in render  # no digest or key bytes
    assert all(isinstance(item, _ParsedKey) for item in fake.seen)


def test_cache_env_default_256mb_and_invalid_values_are_refused(bundle_dir, monkeypatch):
    monkeypatch.delenv(EVAL_KEY_CACHE_ENV, raising=False)
    server = HEModelServer(bundle_dir)
    stats = server.eval_key_cache_stats()
    assert stats["enabled"] is True
    assert stats["limit_bytes"] == 256 * 1024 * 1024

    for bad in ("abc", "-1", "nan", "inf"):
        monkeypatch.setenv(EVAL_KEY_CACHE_ENV, bad)
        with pytest.raises(ValueError, match=EVAL_KEY_CACHE_ENV):
            HEModelServer(bundle_dir)


def test_runtime_pool_swap_drops_the_old_server_key_cache(
    registry, bundle_dir, monkeypatch
):
    monkeypatch.setenv(EVAL_KEY_CACHE_ENV, "1")
    parsed: list[bytes] = []

    def parse(serialized: bytes):
        parsed.append(serialized)
        return _ParsedKey(serialized)

    monkeypatch.setattr(server_module, "deserialize_evaluation_keys", parse)
    pool = RuntimePool(registry["root"])
    first = pool.server(registry["task_name"], registry["version"])
    fake = _FakeDeployment()
    first._deployment = server_module._Loaded(server=fake, mtime=0.0)
    first.run(b"K1", [b"P"])
    assert first.eval_key_cache_stats()["entries"] == 1

    manifest = next(bundle_dir.glob("*.manifest.json"))
    future = time.time() + 5
    os.utime(manifest, (future, future))
    second = pool.server(registry["task_name"], registry["version"])
    assert second is not first
    assert first.eval_key_cache_stats()["entries"] == 0
    assert second.eval_key_cache_stats()["entries"] == 0
    assert second.eval_key_cache_stats()["misses"] == 0
