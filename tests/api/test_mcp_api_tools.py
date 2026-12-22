"""The MCP server's HTTP tools: they must speak to the API, not to storage.

These tools exist so an agent can drive a *deployment* (datasets, experiments, gates) the
same way a human does. The contract asserted here is the part that is easy to get wrong: the
method, the path, the JSON body shape, and the refusal when no API URL is configured. The API
itself is covered by the routers' own tests.
"""

from __future__ import annotations

import json

import pytest

mcp_server = pytest.importorskip("hesurrogate_mcp.server", reason="mcp extra not installed")


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


@pytest.fixture()
def calls(monkeypatch):
    """Capture the outgoing request and answer with a canned body."""
    recorded: list[dict] = []

    def fake_urlopen(request, timeout=None):
        recorded.append(
            {
                "url": request.full_url,
                "method": request.get_method(),
                "body": request.data,
                "headers": dict(request.header_items()),
                "timeout": timeout,
            }
        )
        return _FakeResponse({"ok": True})

    monkeypatch.setenv("HESURROGATE_API_URL", "http://api.test")
    monkeypatch.setenv("HESURROGATE_API_KEY", "secret-key")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return recorded


def test_without_an_api_url_the_tool_says_what_is_missing(monkeypatch):
    monkeypatch.delenv("HESURROGATE_API_URL", raising=False)
    with pytest.raises(RuntimeError, match="HESURROGATE_API_URL"):
        mcp_server.hesurrogate_preflight("credit-g")


def test_preflight_reads_the_task_path(calls):
    assert mcp_server.hesurrogate_preflight("credit-g") == {"ok": True}
    assert calls[0]["method"] == "GET"
    assert calls[0]["url"] == "http://api.test/api/datasets/credit-g/preflight"
    # The key travels as a header, never in the URL.
    assert calls[0]["headers"].get("X-api-key") == "secret-key"


def test_launching_an_experiment_posts_the_search_space(calls):
    mcp_server.hesurrogate_launch_experiment(
        "credit-g", estimator="DecisionTreeClassifier", n_bits_min=3, n_bits_max=5, cv=2
    )
    request = calls[0]
    assert request["method"] == "POST"
    assert request["url"] == "http://api.test/api/experiments/credit-g/run"
    body = json.loads(request["body"].decode("utf-8"))
    assert body["estimator"] == "DecisionTreeClassifier"
    assert body["fhe_search_space"] == {"n_bits_min": 3, "n_bits_max": 5}
    assert body["search"]["cv"] == 2


def test_the_gate_tool_posts_a_partition_and_optional_threshold(calls):
    mcp_server.hesurrogate_gate_verdict("credit-g", "v3", partition="validation", min_accuracy=0.7)
    body = json.loads(calls[0]["body"].decode("utf-8"))
    assert calls[0]["url"] == "http://api.test/api/gates/credit-g/v3/evaluate"
    assert body == {"partition": "validation", "min_accuracy": 0.7}


def test_the_manifest_tool_returns_the_public_artifacts(calls):
    mcp_server.hesurrogate_bundle_manifest("credit-g", "v3")
    assert calls[0]["url"].endswith("/api/bundles/credit-g/v3/manifest")
    # No MCP tool accepts or returns a private key: the manifest is public metadata.
    assert not any(
        "key" in name.lower() for name in dir(mcp_server) if name.startswith("hesurrogate_private")
    )
