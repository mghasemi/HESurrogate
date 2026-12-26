"""Server-side FHE runtime: ciphertexts in, ciphertexts out, no plaintext anywhere.

Boundary: this module never sees features. It loads ``server.zip`` (the compiled
circuit), runs the serialized evaluation keys against serialized ciphertexts, and
returns serialized ciphertexts. Schema validation, preprocessing and decryption are the
client's job (:mod:`hesurrogate.runtime.client`).

Two refusals are deliberate:

* **Architecture.** ``server.zip`` is machine code. A bundle compiled for another
  ``os``/``arch``/``device`` is rejected on load, not attempted and failed at execute
  time — the same gate the Phase 4 registry applies to promotion.
* **Verification.** Checksums are verified before a circuit is loaded, so a tampered
  ``server.zip`` cannot be served.

Nothing here imports FastAPI: :mod:`hesurrogate.runtime.server.app` is the HTTP host and
imports the web stack; the runtime itself stays importable without it.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
import threading
import zipfile
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hesurrogate.backends import get_backend
from hesurrogate.bundle.he_bundle import (
    manifest_path,
    target_hardware,
    verify_he_bundle,
)
from hesurrogate.bundle.registry import BUNDLE_SUFFIX

__all__ = [
    "DEFAULT_EVAL_KEY_CACHE_MB",
    "EVAL_KEY_CACHE_ENV",
    "HEModelServer",
    "ModelNotFound",
    "RuntimePool",
    "TargetMismatchError",
    "apply_thread_environment",
    "check_target",
    "deserialize_evaluation_keys",
]

#: Environment variable selecting the in-memory evaluation-key cache cap (MiB; 0 disables).
EVAL_KEY_CACHE_ENV = "HESURROGATE_EVAL_KEY_CACHE_MB"
DEFAULT_EVAL_KEY_CACHE_MB = 256.0


def deserialize_evaluation_keys(serialized: bytes) -> Any:
    """Deserialize serialized public evaluation keys (lazy concrete import).

    Side of the FHE boundary: **server**, public keys only. The result is an opaque
    ``concrete.fhe.EvaluationKeys`` object accepted by ``FHEModelServer.run`` in place of
    the serialized bytes, which lets :class:`HEModelServer` parse the key once per cache
    lifetime instead of once per payload. Concrete-specific parsing is delegated to
    :class:`~hesurrogate.backends.concrete_ml.ConcreteMLBackend`.
    """
    return get_backend("concrete-ml").deserialize_evaluation_keys(serialized)


def _eval_key_cache_limit_bytes() -> int:
    raw = os.environ.get(EVAL_KEY_CACHE_ENV)
    if raw is None or not str(raw).strip():
        value = DEFAULT_EVAL_KEY_CACHE_MB
    else:
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError(
                f"{EVAL_KEY_CACHE_ENV} must be a non-negative number of MiB, got {raw!r}"
            ) from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{EVAL_KEY_CACHE_ENV} must be a non-negative number of MiB, got {raw!r}"
        )
    return int(value * 1024 * 1024)

#: Variables that decide how many threads each PBS/BLAS operation may spawn.
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class TargetMismatchError(RuntimeError):
    """The bundle's ``server.zip`` was compiled for a different host than this one."""


class ModelNotFound(KeyError):
    """No bundle is registered under that task/version."""


def check_target(recorded: dict[str, Any] | None, *, device: str = "cpu") -> dict[str, str]:
    """Refuse a circuit compiled for another ``os``/``arch``/``device``.

    Args:
        recorded: The manifest's ``configuration.fhe.target`` block.
        device: The device this host serves (``"cpu"``/``"cuda"``).

    Returns:
        The host target that was accepted.

    Raises:
        TargetMismatchError: When a key is missing or differs from this host.
    """
    host = target_hardware(device)
    if not recorded:
        raise TargetMismatchError(
            "bundle manifest records no target hardware; a circuit without a recorded "
            "os/arch cannot be proven to run here."
        )
    differing = {
        key: {"recorded": recorded.get(key), "host": host[key]}
        for key in ("os", "arch", "device")
        if recorded.get(key) != host[key]
    }
    if differing:
        detail = ", ".join(
            f"{key}: {value['recorded']!r} != {value['host']!r}"
            for key, value in differing.items()
        )
        raise TargetMismatchError(
            f"server.zip targets a different host ({detail}). Recompile on this machine "
            "with the Phase 4 recompilation hook; a circuit is not portable across "
            "architectures."
        )
    return host


def apply_thread_environment(threads: int = 1, *, force: bool = False) -> dict[str, Any]:
    """Pin BLAS/OpenMP thread counts so concurrent PBS runs do not oversubscribe.

    Each encrypted inference is CPU-bound and concrete's runtime already uses its own
    pool; running ``workers × threads`` above the core count makes PBS latency *worse*.
    The rule this helper encodes: **one thread per worker, workers ≈ physical cores**.

    Args:
        threads: Thread count to write into each variable.
        force: Overwrite values already present in the environment.

    Returns:
        ``{"threads": n, "applied": {...}, "existing": {...}}``.

    Raises:
        ValueError: If ``threads`` is not a positive integer.
    """
    threads = int(threads)
    if threads < 1:
        raise ValueError("threads must be a positive integer")
    applied: dict[str, str] = {}
    existing: dict[str, str] = {}
    for name in THREAD_VARIABLES:
        if name in os.environ:
            existing[name] = os.environ[name]
        if force or name not in os.environ:
            os.environ[name] = str(threads)
            applied[name] = str(threads)
    return {"threads": threads, "applied": applied, "existing": existing}


@dataclass
class _Loaded:
    server: Any
    mtime: float


class HEModelServer:
    """One bundle's server side: client specs, encrypted inference, metadata.

    Args:
        bundle_dir: A ``.hebundle`` directory containing ``server.zip``.
        device: Device this host serves; checked against the manifest target.
        verify: Verify artifact checksums before loading the circuit.
    """

    def __init__(self, bundle_dir: str | Path, *, device: str = "cpu", verify: bool = True):
        self.bundle_dir = Path(bundle_dir)
        if not self.bundle_dir.is_dir():
            raise FileNotFoundError(f"{self.bundle_dir} is not a bundle directory")
        if verify:
            verify_he_bundle(self.bundle_dir)
        self.manifest = json.loads(manifest_path(self.bundle_dir).read_text(encoding="utf-8"))
        configuration = self.manifest.get("configuration") or {}
        self.task_name = str(self.manifest.get("task_name") or "unnamed")
        self.model_version = configuration.get("model_version")
        self.estimator = configuration.get("estimator")
        self.fhe = dict(configuration.get("fhe") or {})
        self.target = check_target(self.fhe.get("target"), device=device)
        self._backend = get_backend("concrete-ml")
        self._deployment: Any = None
        self._lock = threading.Lock()
        self._eval_key_cache_limit_bytes = _eval_key_cache_limit_bytes()
        self._eval_key_cache: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._eval_key_cache_bytes = 0
        self._eval_key_cache_lock = threading.Lock()
        self._eval_key_cache_hits = 0
        self._eval_key_cache_misses = 0
        self._eval_key_cache_skips = 0
        self._eval_key_cache_evictions = 0

    # --------------------------------------------------------------- key cache
    def clear_eval_key_cache(self) -> None:
        """Drop every deserialized key (called when a bundle is swapped out)."""
        with self._eval_key_cache_lock:
            self._eval_key_cache.clear()
            self._eval_key_cache_bytes = 0

    def eval_key_cache_stats(self) -> dict[str, Any]:
        """Metadata-only cache counters (never key bytes or digests)."""
        with self._eval_key_cache_lock:
            return {
                "enabled": self._eval_key_cache_limit_bytes > 0,
                "limit_bytes": self._eval_key_cache_limit_bytes,
                "entries": len(self._eval_key_cache),
                "bytes": self._eval_key_cache_bytes,
                "hits": self._eval_key_cache_hits,
                "misses": self._eval_key_cache_misses,
                "skips": self._eval_key_cache_skips,
                "evictions": self._eval_key_cache_evictions,
            }

    def _evaluation_keys_for(self, serialized: bytes) -> Any:
        """Return cached deserialized keys, or the serialized bytes when disabled.

        The cache is keyed by SHA-256 of the serialized evaluation key and bounded by
        serialized-accounting bytes (``HESURROGATE_EVAL_KEY_CACHE_MB``, default 256 MiB,
        0 disables). Digests and keys are never logged or written; a key larger than the
        whole cap is used for the request without being retained.
        """
        if not isinstance(serialized, (bytes, bytearray)):
            return serialized
        payload = bytes(serialized)
        limit = self._eval_key_cache_limit_bytes
        if limit <= 0:
            return payload
        digest = hashlib.sha256(payload).hexdigest()
        with self._eval_key_cache_lock:
            cached = self._eval_key_cache.get(digest)
            if cached is not None:
                self._eval_key_cache.move_to_end(digest)
                self._eval_key_cache_hits += 1
                return cached[0]
        parsed = deserialize_evaluation_keys(payload)
        cost = len(payload)
        with self._eval_key_cache_lock:
            existing = self._eval_key_cache.get(digest)
            if existing is not None:
                self._eval_key_cache.move_to_end(digest)
                self._eval_key_cache_hits += 1
                return existing[0]
            self._eval_key_cache_misses += 1
            if cost > limit:
                self._eval_key_cache_skips += 1
                return parsed
            while (
                self._eval_key_cache
                and self._eval_key_cache_bytes + cost > limit
            ):
                _, (_, evicted_cost) = self._eval_key_cache.popitem(last=False)
                self._eval_key_cache_bytes -= evicted_cost
                self._eval_key_cache_evictions += 1
            self._eval_key_cache[digest] = (parsed, cost)
            self._eval_key_cache_bytes += cost
        return parsed

    # ------------------------------------------------------------------ metadata
    def metadata(self) -> dict[str, Any]:
        """Everything the control plane may show without touching ciphertexts."""
        artifacts = {
            entry.get("path"): {
                "sha256": entry.get("sha256"),
                "bytes": entry.get("bytes"),
                "role": entry.get("role"),
            }
            for entry in (self.manifest.get("artifacts") or [])
        }
        return {
            "task_name": self.task_name,
            "model_version": self.model_version,
            "estimator": self.estimator,
            "target": self.target,
            "artifacts": artifacts,
            "max_integer_bit_width": self.fhe.get("max_integer_bit_width"),
            "programmable_bootstrap_count": self.fhe.get("programmable_bootstrap_count"),
            "n_bits": self.fhe.get("n_bits"),
            "calibration": (self.manifest.get("data") or {}).get("calibration"),
            "known_gaps": list(self.manifest.get("known_gaps") or []),
            "mode": "server",
        }

    def client_specs_archive(self) -> bytes:
        """``client.zip`` + ``preprocessor.joblib`` + manifest as one ZIP.

        The client needs three files, and serving them together is the only way to make
        "the preprocessor and the circuit are from the same version" hard to get wrong:
        the manifest travels with both and its artifact checksums cover them.
        """
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("client.zip", "preprocessor.joblib"):
                path = self.bundle_dir / name
                if not path.is_file():
                    raise FileNotFoundError(f"bundle is missing {name}")
                archive.write(path, name)
            archive.write(manifest_path(self.bundle_dir), manifest_path(self.bundle_dir).name)
            archive.writestr(
                "README.txt",
                "HESurrogate client bundle\n"
                "=========================\n\n"
                "client.zip            cryptographic parameters + quantisation specs\n"
                "preprocessor.joblib   fitted client-side preprocessing and feature schema\n"
                f"{manifest_path(self.bundle_dir).name}\n"
                "                      schema-v2 manifest with SHA-256 per artifact and the\n"
                "                      target hardware the server side was compiled for\n\n"
                "The private key never leaves the client: generate it with\n"
                "hesurrogate.runtime.client.HEModelClient.generate_keys().\n",
            )
        return buffer.getvalue()

    # ----------------------------------------------------------------- inference
    def _load(self) -> Any:
        if self._deployment is None:
            with self._lock:
                if self._deployment is None:
                    server = self._backend.create_server(self.bundle_dir)
                    self._deployment = _Loaded(server=server, mtime=time_of(self.bundle_dir))
        return self._deployment.server

    def run(self, evaluation_keys: bytes, payloads: Sequence[bytes]) -> list[bytes]:
        """Execute the circuit on serialized ciphertexts.

        Args:
            evaluation_keys: Serialized public evaluation keys.
            payloads: One serialized ciphertext per row, in request order.

        Returns:
            One serialized ciphertext per row.

        Raises:
            ValueError: On an empty batch or non-bytes output from the runtime.
        """
        payloads = list(payloads)
        if not payloads:
            raise ValueError("an inference batch must carry at least one payload")
        server = self._load()
        evaluation_keys = self._evaluation_keys_for(evaluation_keys)
        outputs: list[bytes] = []
        for payload in payloads:
            result = server.run(payload, evaluation_keys)
            if not isinstance(result, (bytes, bytearray)):
                raise ValueError(
                    f"FHEModelServer.run returned {type(result).__name__}, not serialized bytes"
                )
            outputs.append(bytes(result))
        return outputs


def time_of(path: Path) -> float:
    """Newest mtime in a bundle directory, used as a cache key."""
    return max((entry.stat().st_mtime for entry in path.rglob("*") if entry.is_file()),
               default=0.0)


class RuntimePool:
    """Resolve ``(task, version)`` to a loaded :class:`HEModelServer`.

    Args:
        root: Registry root (``<task>/<version>.hebundle`` + ``registry.json``) or any
            directory tree containing ``.hebundle`` directories.
        device: Device this host serves.
        verify: Verify bundle checksums on load.

    The loaded circuit is cached per bundle directory and invalidated when any file in
    the bundle changes, so an updated version is picked up without a restart.
    """

    def __init__(self, root: str | Path, *, device: str = "cpu", verify: bool = True):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"runtime root {self.root} does not exist")
        self.device = device
        self.verify = verify
        self._cache: dict[str, tuple[float, HEModelServer]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------- listing
    def entries(self) -> list[dict[str, Any]]:
        """Every bundle under the root, with task/version/path metadata."""
        index_path = self.root / "registry.json"
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            for task_name, task in (index.get("models") or {}).items():
                for version, record in (task.get("versions") or {}).items():
                    path = (self.root / record.get("path", "")).resolve()
                    if path.is_dir():
                        entries.append(
                            {"task_name": task_name, "model_version": version, "path": str(path),
                             "state": record.get("state")}
                        )
                        seen.add(str(path))
        for path in sorted(self.root.rglob(f"*{BUNDLE_SUFFIX}")):
            if path.is_dir() and str(path.resolve()) not in seen:
                entries.append(
                    {
                        "task_name": path.parent.name,
                        "model_version": path.name[: -len(BUNDLE_SUFFIX)],
                        "path": str(path.resolve()),
                        "state": None,
                    }
                )
        return entries

    def resolve(self, task_name: str, model_version: str) -> Path:
        """Path of one bundle; ``version="latest"`` picks the newest bundle."""
        candidates = [
            entry for entry in self.entries() if entry["task_name"] == task_name
        ]
        if model_version in {"latest", "alias:latest"} and candidates:
            latest = max(candidates, key=lambda entry: time_of(Path(entry["path"])))
            return Path(latest["path"])
        for entry in candidates:
            if entry["model_version"] == model_version:
                return Path(entry["path"])
        available = sorted(entry["model_version"] for entry in candidates)
        raise ModelNotFound(
            f"no bundle for task {task_name!r} version {model_version!r}; available: {available}"
        )

    def server(self, task_name: str, model_version: str) -> HEModelServer:
        """The loaded server for one version (cached by bundle mtime)."""
        path = self.resolve(task_name, model_version)
        stamp = time_of(path)
        key = str(path)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] == stamp:
                return cached[1]
            if cached is not None:
                # Model swap: the replaced server's deserialized-key cache is dropped.
                cached[1].clear_eval_key_cache()
            server = HEModelServer(path, device=self.device, verify=self.verify)
            self._cache[key] = (stamp, server)
            return server

    def models(self) -> list[dict[str, Any]]:
        """Metadata for every servable bundle; unloadable bundles are listed as errors."""
        rows: list[dict[str, Any]] = []
        for entry in self.entries():
            try:
                rows.append(self.server(entry["task_name"], entry["model_version"]).metadata())
            except Exception as error:
                rows.append(
                    {
                        **entry,
                        "error": f"{type(error).__name__}: {error}",
                        "mode": "server",
                    }
                )
        return rows

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RuntimePool({self.root}, device={self.device!r})"


def host_summary(device: str = "cpu") -> dict[str, str]:
    """Platform information a deployment log should carry."""
    return {**target_hardware(device), "machine": platform.machine()}
