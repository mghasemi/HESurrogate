"""Experiment runner for the control plane and the MCP server.

The search logic lives in :mod:`hesurrogate.control.experiments` (part of the installed
package); this module adds the append-only store the dashboard reads.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from hesurrogate.control.experiments import (  # noqa: F401  (re-exported)
    LIMITS,
    ExperimentSpec,
    run_experiment,
)
from hesurrogate.explain._data import jsonable

__all__ = ["ExperimentSpec", "ExperimentStore", "LIMITS", "run_experiment"]


class ExperimentStore:
    """Append-only JSONL store of experiment rows (the leaderboard's source)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, row: dict[str, Any]) -> None:
        """Append one row, creating the directory and file on first write."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(jsonable(row), sort_keys=True)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def rows(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Most recent rows first; a corrupt line is skipped, not fatal."""
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(rows))[: int(limit)]
