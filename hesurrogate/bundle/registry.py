"""Architecture-aware registry for split FHE bundles (plan §2 Phase 4.4).

The base :class:`SKSurrogate.modelbundle.ModelRegistry` tracks versions, lifecycle states
and approvals for single-file bundles. This subclass keeps that index format and adds the
one fact an FHE registry must never lose: **which machine the circuit was compiled for**.

A compiled ``server.zip`` is machine code. Promoting it to a serving environment with a
different ``os``/``arch``/``device`` is not a warning-level event — it produces a deployment
that fails at the first inference. :meth:`HEModelRegistry.promote` therefore refuses, and
offers the only honest alternative: recompile from the bundle's saved quantised model and
calibration fingerprint (:meth:`HEModelRegistry.recompile`), then register and promote the
new circuit.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from SKSurrogate.modelbundle import REGISTRY_STATES, ModelRegistry

from hesurrogate.bundle.he_bundle import (
    HEModelBundle,
    load_he_bundle,
    target_hardware,
    verify_he_bundle,
)

__all__ = ["HEModelRegistry", "ArchitectureMismatchError", "BUNDLE_SUFFIX"]

BUNDLE_SUFFIX = ".hebundle"


class ArchitectureMismatchError(RuntimeError):
    """Raised when a circuit is promoted to an environment it cannot execute on."""


def _target_mismatch(recorded: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    """The fields that disagree, restricted to what actually breaks execution."""
    recorded = recorded or {}
    mismatch = {
        key: {"recorded": recorded.get(key), "current": current.get(key)}
        for key in ("os", "arch", "device")
        if recorded.get(key) != current.get(key)
    }
    return mismatch


class HEModelRegistry(ModelRegistry):
    """Registry of ``.hebundle`` directories with architecture-gated promotion.

    Args:
        root: Registry root directory (created when missing). The index lives in
            ``root/registry.json``, versions in ``root/<task>/<version>.hebundle``.
        device: Execution device this registry instance serves (``"cpu"``/``"cuda"``).
            Used for the promotion check, not for compilation.
    """

    def __init__(self, root: str | Path, *, device: str = "cpu") -> None:
        super().__init__(root)
        self.device = device

    # ------------------------------------------------------------------ helpers
    @property
    def host_target(self) -> dict[str, str]:
        """The ``os``/``arch``/``device`` a circuit must match to run on this host."""
        return target_hardware(self.device)

    def bundle_path(self, task_name: str, model_version: str) -> Path:
        """Directory of one registered ``.hebundle`` version."""
        return self.root / task_name / f"{model_version}{BUNDLE_SUFFIX}"

    def version_target(self, task_name: str, model_version: str) -> dict[str, Any] | None:
        """The recorded target hardware of a registered version."""
        index = self._read_index()
        task = index["models"].get(task_name) or {}
        entry = (task.get("versions") or {}).get(model_version)
        if entry is None:
            raise KeyError(f"Unknown model version {model_version!r} for task {task_name!r}")
        return entry.get("target")

    def versions(self, task_name: str) -> dict[str, dict[str, Any]]:
        """Every registered version of a task, with state and target."""
        index = self._read_index()
        task = index["models"].get(task_name) or {}
        return dict(task.get("versions") or {})

    # ----------------------------------------------------------------- register
    def register(
        self,
        bundle: HEModelBundle,
        *,
        overwrite: bool = False,
        rust_export: bool = False,
    ) -> str:
        """Persist a bundle directory and record it as a candidate version.

        Args:
            bundle: A fitted, compiled :class:`HEModelBundle`.
            overwrite: Replace an existing directory at the version path. The write itself is
                always atomic; the decision to replace is the caller's, and a compile endpoint
                that re-uses a version name should pass ``True`` only deliberately.
            rust_export: Also write the ``concrete-macro`` Rust crate next to ``server.zip``.

        Returns:
            The version id the bundle was stored under.
        """
        if not isinstance(bundle, HEModelBundle):
            raise TypeError("bundle must be an HEModelBundle")
        task_name = bundle.task_name or bundle.estimator_name
        bundle.task_name = task_name
        version = bundle.model_version or uuid.uuid4().hex
        bundle.model_version = version
        bundle.created_at = bundle.created_at or datetime.now(timezone.utc).isoformat()

        path = self.bundle_path(task_name, version)
        bundle.save(path, overwrite=overwrite, rust_export=rust_export)
        verdict = verify_he_bundle(path)
        target = verdict.get("target") or bundle.provenance().get("target")

        index = self._read_index()
        task = index["models"].setdefault(
            task_name, {"versions": {}, "aliases": {}, "history": [], "audit": []}
        )
        task["versions"][version] = {
            "path": str(path.relative_to(self.root)),
            "state": "candidate",
            "created_at": bundle.created_at,
            "target": target,
            "estimator": bundle.estimator_name,
            "manifest_digest": verdict.get("manifest_digest"),
        }
        task["aliases"]["latest"] = version
        task.setdefault("audit", []).append(
            {
                "event_type": "register",
                "task_name": task_name,
                "model_version": version,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "details": {"state": "candidate", "target": target},
            }
        )
        self._write_index(index)
        return version

    # ------------------------------------------------------------------- load
    def load_version(self, task_name: str, model_version: str, *, verify: bool = True):
        """Load a registered bundle directory (``verify=True`` checks every checksum)."""
        version = self.resolve_version(task_name, model_version)
        return load_he_bundle(self.bundle_path(task_name, version), verify=verify)

    # ----------------------------------------------------------------- promote
    def promote(
        self,
        task_name: str,
        model_version: str,
        state: str,
        *,
        allow_cross_architecture: bool = False,
        X_calibration: Any = None,
        recompile: Callable[[HEModelBundle], HEModelBundle] | None = None,
    ) -> str:
        """Promote a version, refusing a circuit built for another architecture.

        Args:
            task_name, model_version, state: As in the base registry.
            allow_cross_architecture: Explicit escape hatch. Still *not* a successful
                promotion of the recorded circuit — the recorded ``server.zip`` cannot run
                there. Use it only to move the *record* (e.g. marking a build superseded).
            X_calibration: When given, the mismatch path recompiles on this host from the
                saved quantised model and registers the new circuit, then promotes it.
            recompile: Custom hook, called with the loaded bundle; must return a compiled
                ``HEModelBundle``. Overrides ``X_calibration``.

        Returns:
            The promoted version id — the original one, or the newly recompiled version.

        Raises:
            ArchitectureMismatchError: on a mismatch with no recompilation path.
        """
        if state not in REGISTRY_STATES:
            raise ValueError(f"Unknown model registry state: {state!r}")
        version = self.resolve_version(task_name, model_version)
        recorded = self.version_target(task_name, version)
        mismatch = _target_mismatch(recorded, self.host_target)

        if mismatch and not allow_cross_architecture:
            if recompile is None and X_calibration is None:
                raise ArchitectureMismatchError(
                    f"refusing to promote {task_name}/{version} to {state!r}: the circuit was "
                    f"compiled for {recorded}, this host is {self.host_target} "
                    f"(mismatched fields: {sorted(mismatch)}). A compiled server.zip is "
                    "machine code and cannot be re-targeted; recompile it from the saved "
                    "quantised model (pass X_calibration=... or recompile=...) or promote "
                    "with allow_cross_architecture=True to move the record only."
                )
            compiled = (
                recompile(self.load_version(task_name, version))
                if recompile is not None
                else self.load_version(task_name, version).recompile(X_calibration)
            )
            new_version = self.register(compiled)
            index = self._read_index()
            index["models"][task_name].setdefault("history", []).append(
                {
                    "event_type": "recompile",
                    "action": "recompile",
                    "from": version,
                    "to": new_version,
                    "from_target": recorded,
                    "to_target": self.host_target,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )
            self._write_index(index)
            version = new_version

        super().promote(task_name, version, state)
        return version

    # -------------------------------------------------------------- recompile
    def recompile(self, task_name: str, model_version: str, X_calibration: Any) -> str:
        """Recompile a registered circuit on this host and register the result."""
        version = self.resolve_version(task_name, model_version)
        bundle = self.load_version(task_name, version)
        compiled = bundle.recompile(X_calibration)
        compiled.task_name = task_name
        new_version = self.register(compiled)
        index = self._read_index()
        index["models"][task_name].setdefault("history", []).append(
            {
                "event_type": "recompile",
                "action": "recompile",
                "from": version,
                "to": new_version,
                "to_target": self.host_target,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        self._write_index(index)
        return new_version
