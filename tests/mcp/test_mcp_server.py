"""MCP server: tool registration and the read-only tools over a real bundle."""

from __future__ import annotations

import asyncio
import json

import pandas as pd
import pytest

pytest.importorskip("mcp")

from hesurrogate_mcp.server import server  # noqa: E402


def _call(name: str, arguments: dict) -> dict:
    result = asyncio.run(server.call_tool(name, arguments))
    text = result.content[0].text
    return json.loads(text)


def test_tools_are_registered():
    names = {tool.name for tool in asyncio.run(server.list_tools())}
    assert {
        "hesurrogate_search",
        "hesurrogate_fidelity",
        "hesurrogate_compile_status",
        "hesurrogate_policy",
    } <= names


def test_policy_tool_lists_the_exclusions():
    payload = _call("hesurrogate_policy", {})
    names = {entry["workflow"] for entry in payload["excluded_server_workflows"]}
    assert {"monitoring", "retraining", "ensembling"} <= names


def test_compile_status_tool(registry):
    payload = _call(
        "hesurrogate_compile_status",
        {
            "registry_root": str(registry["root"]),
            "task_name": registry["task_name"],
            "model_version": registry["version"],
        },
    )
    assert payload["verified"] is True
    assert payload["task_name"] == registry["task_name"]
    assert payload["circuit"]["max_integer_bit_width"] > 0


def test_search_tool_runs_on_a_csv(tmp_path, registry):
    X, y = registry["X"], registry["y"]
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    frame["target"] = y
    csv_path = tmp_path / "toy.csv"
    frame.to_csv(csv_path, index=False)
    payload = _call(
        "hesurrogate_search",
        {
            "dataset_csv": str(csv_path),
            "target": "target",
            "estimator": "LogisticRegression",
            "n_bits_min": 4,
            "n_bits_max": 4,
            "max_iter": 2,
            "cv": 2,
        },
    )
    assert payload["leaderboard"]["mode"] == "simulate"
    assert 0.0 <= payload["leaderboard"]["accuracy_simulated"] <= 1.0


def test_fidelity_tool_recompiles_and_reports(tmp_path, registry):
    X, y = registry["X"], registry["y"]
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    frame["target"] = y
    csv_path = tmp_path / "toy.csv"
    frame.to_csv(csv_path, index=False)
    payload = _call(
        "hesurrogate_fidelity",
        {
            "bundle_path": str(registry["root"] / registry["task_name"] /
                               f"{registry['version']}.hebundle"),
            "dataset_csv": str(csv_path),
            "target": "target",
        },
    )
    assert payload["mode"] == "simulate"
    assert "scope" in payload
    assert payload["predictions"]["agreement"] >= 0.0
