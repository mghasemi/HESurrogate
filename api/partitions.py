"""Plaintext dataset partitions: content fingerprints, lineage, immutability.

Every partition is one immutable CSV plus one JSON sidecar under
``<API home>/datasets/<task>/``::

    datasets/<task>/task.json          # target, ignored columns, problem type
    datasets/<task>/train.csv          # the rows
    datasets/<task>/train.json         # sha256, shape, columns, lineages, owner

Nothing here imports the FHE backend: this is the development-time data plane, entirely
on the client side of the boundary. Transformations (*impute*, *deduplicate*,
*clip-outliers*) never rewrite a partition in place — they write a **new** name and
record where it came from, so an experiment can always name the exact bytes it trained
on and a later transform cannot silently change a past result.

Collision is an error (HTTP 409 at the router), not an overwrite: two scientists
materialising the same name from different hypotheses must not silently clobber each
other. ``overwrite=True`` exists for re-uploading a corrected source file and records the
previous digest in the lineage.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import settings
from .safety import safe_segment

__all__ = [
    "DEFAULT_PARTITIONS",
    "PartitionError",
    "list_partitions",
    "load_partition",
    "partition_paths",
    "read_task_config",
    "save_partition",
    "task_config_path",
    "write_task_config",
]

#: Partition names the workflow reserves; any other name is allowed and treated the same.
DEFAULT_PARTITIONS = ("train", "validation", "calibration", "test")


class PartitionError(ValueError):
    """Raised when a partition cannot be read, written or interpreted."""


@dataclass(frozen=True)
class PartitionMeta:
    """Sidecar record of one partition (JSON-safe)."""

    task_name: str
    name: str
    sha256: str
    rows: int
    columns: list[str]
    created_at: str
    owner: str | None = None
    lineage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "name": self.name,
            "sha256": self.sha256,
            "rows": self.rows,
            "columns": self.columns,
            "created_at": self.created_at,
            "owner": self.owner,
            "lineage": self.lineage or {},
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _task_dir(task_name: str) -> Path:
    return settings.task_dataset_dir(safe_segment(task_name, "task name"))


def partition_paths(task_name: str, name: str) -> tuple[Path, Path]:
    """The ``(csv, json)`` pair for one partition; the name is validated first."""
    directory = _task_dir(task_name)
    clean = safe_segment(name, "partition name")
    return directory / f"{clean}.csv", directory / f"{clean}.json"


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_partition_meta(task_name: str, name: str) -> dict[str, Any] | None:
    """The sidecar of one partition, or ``None`` when it does not exist."""
    _, sidecar = partition_paths(task_name, name)
    if not sidecar.is_file():
        return None
    try:
        return json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PartitionError(f"unreadable sidecar {sidecar}: {error}") from error


def save_partition(
    task_name: str,
    name: str,
    frame: pd.DataFrame,
    *,
    lineage: dict[str, Any] | None = None,
    owner: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write one partition atomically and return its sidecar record.

    Raises:
        PartitionError: when the name exists and ``overwrite`` is false, or when the frame
            is empty (an empty partition is a bug in the caller, not a dataset).
    """
    if not isinstance(frame, pd.DataFrame):
        raise PartitionError("frame must be a pandas DataFrame")
    if frame.empty:
        raise PartitionError("cannot store an empty partition")
    csv_path, sidecar_path = partition_paths(task_name, name)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    previous = read_partition_meta(task_name, name)
    if previous is not None and not overwrite:
        raise PartitionError(
            f"partition {name!r} already exists for task {task_name!r} "
            f"(sha256 {previous.get('sha256', 'unknown')}); "
            "pass overwrite=true to replace it and record the previous digest"
        )

    temporary = csv_path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, csv_path)
    digest = _fingerprint(csv_path)

    record = PartitionMeta(
        task_name=task_name,
        name=safe_segment(name, "partition name"),
        sha256=digest,
        rows=int(len(frame)),
        columns=[str(column) for column in frame.columns],
        created_at=_now(),
        owner=owner,
        lineage={
            **(lineage or {}),
            **({"replaced_sha256": previous.get("sha256")} if previous else {}),
        },
    ).to_dict()
    sidecar_tmp = sidecar_path.with_suffix(".json.tmp")
    sidecar_tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(sidecar_tmp, sidecar_path)
    return record


def load_partition(task_name: str, name: str) -> pd.DataFrame:
    """Read one partition as a DataFrame; raise :class:`PartitionError` when absent."""
    csv_path, _ = partition_paths(task_name, name)
    if not csv_path.is_file():
        raise PartitionError(f"no partition {name!r} for task {task_name!r}")
    try:
        return pd.read_csv(csv_path)
    except (OSError, ValueError) as error:
        raise PartitionError(f"unreadable partition {csv_path}: {error}") from error


def list_partitions(task_name: str) -> list[dict[str, Any]]:
    """Every partition sidecar of one task, oldest first."""
    directory = _task_dir(task_name)
    if not directory.is_dir():
        return []
    records = []
    for path in sorted(directory.glob("*.json")):
        if path.name == "task.json":
            continue
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(records, key=lambda item: item.get("created_at") or "")


def task_config_path(task_name: str) -> Path:
    """The per-task configuration sidecar (target, ignored columns, problem type)."""
    return _task_dir(task_name) / "task.json"


def read_task_config(task_name: str) -> dict[str, Any]:
    """Target/ignored-columns configuration of a task (empty when unset)."""
    path = task_config_path(task_name)
    if not path.is_file():
        return {"task_name": task_name, "target": None, "ignored_columns": [], "problem_type": None}
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PartitionError(f"unreadable task config {path}: {error}") from error
    config.setdefault("task_name", task_name)
    config.setdefault("ignored_columns", [])
    return config


def write_task_config(task_name: str, **changes: Any) -> dict[str, Any]:
    """Merge ``changes`` into the task configuration and return the new document."""
    config = read_task_config(task_name)
    config.update({key: value for key, value in changes.items() if value is not None})
    config["task_name"] = task_name
    config["updated_at"] = _now()
    path = task_config_path(task_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)
    return config
