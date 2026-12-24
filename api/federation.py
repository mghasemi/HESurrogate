"""Federation imports: storage and validation of party ``.modelcard`` archives.

Side of the FHE boundary: **control plane / coordinator, plaintext**. Uploads are untrusted:
validation runs through :func:`hesurrogate.federation.load_model_card_bytes` (JSON + ``.npz``
only, no pickle/joblib, declared shapes checked before allocation), then the validated archive
is unpacked atomically to::

    $HESURROGATE_API_HOME/federation/<task>/imports/<import_id>/
        modelcard.json  arrays.npz  manifest.json  upload.json

``upload.json`` records the uploader, time, archive SHA-256, byte count and original filename.
The archive itself is validated before anything is written, and a failed write never leaves a
partial import directory behind.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hesurrogate.federation import (
    AggregationError,
    FederatedAggregator,
    ModelCard,
    ModelCardError,
    card_to_fhe_estimator,
    check_preprocessor_match,
    dp_label,
    identity_preprocessor_sha256,
    load_model_card,
    load_model_card_bytes,
    model_card_sha256,
    preprocessor_sha256,
    save_model_card,
    schema_sha256,
)
from hesurrogate.federation.model_card import MEMBERS
from hesurrogate.federation.model_card import load_model_card_from_directory as _load_dir

from .config import settings
from .safety import safe_segment

__all__ = [
    "ImportCapError",
    "max_modelcard_bytes",
    "imports_root",
    "import_dir",
    "list_imports",
    "get_import",
    "save_import",
    "delete_import",
    "load_import_card",
    "aggregations_root",
    "aggregation_dir",
    "list_aggregations",
    "get_aggregation",
    "aggregation_job",
    "compile_aggregation",
]


class ImportCapError(ValueError):
    """The task already holds the maximum number of imported model cards."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def max_modelcard_bytes() -> int:
    """Configured archive/array cap in bytes (``HESURROGATE_MAX_MODELCARD_MB``)."""
    return int(settings.max_modelcard_mb) * 1024 * 1024


def imports_root(task_name: str) -> Path:
    """Directory holding every import of one task."""
    return settings.task_federation_dir(task_name, kind="imports")


def import_dir(task_name: str, import_id: str) -> Path:
    """Directory of one import (``import_id`` validated as a path segment)."""
    return imports_root(task_name) / safe_segment(import_id, "import id")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _describe(directory: Path, upload: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    descriptor = _read_json(directory / "modelcard.json") or {}
    arrays = descriptor.get("arrays") if isinstance(descriptor.get("arrays"), dict) else {}
    feature_names = descriptor.get("feature_names")
    dtypes = descriptor.get("dtypes")
    schema_digest = None
    if isinstance(feature_names, list) and isinstance(dtypes, list):
        schema_digest = schema_sha256(list(feature_names), list(dtypes))
    return {
        "import_id": upload.get("import_id") or directory.name,
        "task_name": upload.get("task_name"),
        "filename": upload.get("filename"),
        "uploader": upload.get("uploader"),
        "uploaded_at": upload.get("uploaded_at"),
        "bytes": upload.get("bytes"),
        "sha256": upload.get("sha256"),
        "schema_version": descriptor.get("schema_version"),
        "family": descriptor.get("family"),
        "party_id": descriptor.get("party_id"),
        "created_at": descriptor.get("created_at"),
        "n_features": descriptor.get("n_features"),
        "feature_names": descriptor.get("feature_names"),
        "dtypes": descriptor.get("dtypes"),
        "preprocessor_sha256": descriptor.get("preprocessor_sha256"),
        "schema_sha256": schema_digest,
        "hyperparams": descriptor.get("hyperparams"),
        "n_arrays": len(arrays),
        "arrays": arrays,
        "files": manifest.get("files"),
    }


def list_imports(task_name: str) -> list[dict[str, Any]]:
    """Every import of a task, newest first."""
    root = imports_root(task_name)
    records: list[dict[str, Any]] = []
    if not root.is_dir():
        return records
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        upload = _read_json(directory / "upload.json")
        if upload is None:
            continue
        manifest = _read_json(directory / "manifest.json") or {}
        records.append(_describe(directory, upload, manifest))
    records.sort(key=lambda item: (item.get("uploaded_at") or "", item["import_id"]), reverse=True)
    return records


def get_import(task_name: str, import_id: str) -> dict[str, Any] | None:
    """One import's metadata, or ``None`` when it does not exist."""
    directory = import_dir(task_name, import_id)
    upload = _read_json(directory / "upload.json")
    if upload is None:
        return None
    manifest = _read_json(directory / "manifest.json") or {}
    return _describe(directory, upload, manifest)


def save_import(
    task_name: str,
    payload: bytes,
    *,
    filename: str | None = None,
    uploader: str = "anonymous",
) -> dict[str, Any]:
    """Validate one ``.modelcard`` archive and store it unpacked, atomically.

    Args:
        task_name: Task the card belongs to.
        payload: Raw archive bytes.
        filename: Original upload filename (recorded, never used as a path).
        uploader: Username recorded in ``upload.json``.

    Returns:
        The import record (as returned by :func:`get_import`).

    Raises:
        ModelCardError: The archive failed validation; nothing is stored.
        ImportCapError: The task already holds ``HESURROGATE_MAX_IMPORTS_PER_TASK`` imports.
    """
    limit = max_modelcard_bytes()
    card: ModelCard = load_model_card_bytes(payload, max_bytes=limit)
    existing = list_imports(task_name)
    cap = int(settings.max_imports_per_task)
    if len(existing) >= cap:
        raise ImportCapError(
            f"task {task_name!r} already holds {len(existing)} model-card imports; the limit "
            f"is {cap} (raise HESURROGATE_MAX_IMPORTS_PER_TASK or delete an import)"
        )
    root = imports_root(task_name)
    root.mkdir(parents=True, exist_ok=True)
    import_id = uuid.uuid4().hex[:12]
    while (root / import_id).exists():  # pragma: no cover - collision is astronomically rare
        import_id = uuid.uuid4().hex[:12]
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name in MEMBERS:
                (staging / name).write_bytes(archive.read(name))
        upload = {
            "import_id": import_id,
            "task_name": task_name,
            "filename": filename or "modelcard.modelcard",
            "uploader": uploader,
            "uploaded_at": _now(),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        (staging / "upload.json").write_text(
            json.dumps(upload, indent=2, sort_keys=True), encoding="utf-8"
        )
        final = root / import_id
        os.replace(staging, final)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    record = get_import(task_name, import_id)
    assert record is not None  # just written
    record["summary"] = card.describe()
    return record


def delete_import(task_name: str, import_id: str) -> dict[str, Any]:
    """Delete one import directory and return the metadata that was removed.

    Raises:
        KeyError: When the import does not exist.
    """
    record = get_import(task_name, import_id)
    if record is None:
        raise KeyError(f"no federation import {import_id!r} for task {task_name!r}")
    shutil.rmtree(import_dir(task_name, import_id))
    return record


def load_import_card(task_name: str, import_id: str) -> ModelCard:
    """Load the validated :class:`ModelCard` of a stored import.

    Raises:
        ModelCardError: When the stored files are missing or no longer validate.
    """
    directory = import_dir(task_name, import_id)
    if not (directory / "upload.json").is_file():
        raise ModelCardError(f"no federation import {import_id!r} for task {task_name!r}")
    return _load_dir(directory, max_bytes=max_modelcard_bytes())


# ---------------------------------------------------------------- aggregation
def aggregations_root(task_name: str) -> Path:
    """Directory holding every aggregation draft of one task."""
    return settings.task_federation_dir(task_name, kind="aggregations")


def aggregation_dir(task_name: str, aggregation_id: str) -> Path:
    """Directory of one aggregation draft (``aggregation_id`` validated as a segment)."""
    return aggregations_root(task_name) / safe_segment(aggregation_id, "aggregation id")


def _aggregation_document(directory: Path) -> dict[str, Any] | None:
    return _read_json(directory / "federation.json")


def _aggregation_summary(document: dict[str, Any]) -> dict[str, Any]:
    parties = document.get("parties") if isinstance(document.get("parties"), list) else []
    return {
        "aggregation_id": document.get("aggregation_id"),
        "task_name": document.get("task_name"),
        "strategy": document.get("strategy"),
        "party_ids": [party.get("party_id") for party in parties],
        "n_parties": len(parties),
        "schema_sha256": document.get("schema_sha256"),
        "preprocessor_sha256": document.get("preprocessor_sha256"),
        "preprocessor_policy": document.get("preprocessor_policy"),
        "dp": document.get("dp"),
        "n_bits": document.get("n_bits"),
        "created_at": document.get("created_at"),
        "status": "draft",
    }


def list_aggregations(task_name: str) -> list[dict[str, Any]]:
    """Every aggregation draft of a task, newest first (metadata only)."""
    root = aggregations_root(task_name)
    records: list[dict[str, Any]] = []
    if not root.is_dir():
        return records
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        document = _aggregation_document(directory)
        if document is not None:
            records.append(_aggregation_summary(document))
    records.sort(
        key=lambda item: (item.get("created_at") or "", item.get("aggregation_id") or ""),
        reverse=True,
    )
    return records


def get_aggregation(task_name: str, aggregation_id: str) -> dict[str, Any] | None:
    """One aggregation's federation.json document plus draft file names, or ``None``."""
    directory = aggregation_dir(task_name, aggregation_id)
    document = _aggregation_document(directory)
    if document is None:
        return None
    files = [
        name
        for name in ("federation.json", "aggregated.modelcard", "preprocessor.joblib")
        if (directory / name).is_file()
    ]
    return {**document, "files": files, "status": "draft"}


def _preprocessor_policy_payload(policy: dict[str, Any] | None) -> dict[str, Any]:
    clean = dict(policy or {"kind": "identity"})
    kind = clean.get("kind", "identity")
    if kind not in ("identity", "fit", "supplied"):
        raise AggregationError(
            f"unknown preprocessor policy kind {kind!r}; choose identity, fit or supplied"
        )
    return clean


def _resolve_preprocessor(
    task_name: str,
    policy: dict[str, Any],
    cards: list[ModelCard],
    X: np.ndarray,
    features: list[str],
) -> tuple[list[tuple[str, Any]], Any, str, dict[str, Any], np.ndarray]:
    """Build the shared preprocessor from the coordinator policy (never from party data).

    Side of the FHE boundary: **coordinator**, plaintext.

    Returns ``(steps, sklearn_pipeline, digest, policy_record, transformed_X)``.
    """
    from sklearn.pipeline import Pipeline

    feature_names = list(cards[0].feature_names)
    dtypes = list(cards[0].dtypes)
    if [str(name) for name in features] != feature_names:
        raise AggregationError(
            f"coordinator partition feature columns {list(features)} do not match the card "
            f"feature schema {feature_names}; the shared preprocessor must consume the "
            "features the parties trained on"
        )
    kind = policy.get("kind", "identity")
    if kind == "identity":
        from sklearn.preprocessing import FunctionTransformer

        steps: list[tuple[str, Any]] = [("passthrough", FunctionTransformer())]
        digest = identity_preprocessor_sha256(feature_names, dtypes)
        record = {
            "kind": "identity",
            "sha256": digest,
            "feature_names": feature_names,
            "dtypes": dtypes,
        }
    elif kind == "fit":
        from sklearn.preprocessing import MinMaxScaler, StandardScaler

        partition = policy.get("partition")
        if not partition:
            raise AggregationError(
                "preprocessor policy 'fit' needs a coordinator partition name to fit on"
            )
        name = policy.get("transformer", "StandardScaler")
        if name not in ("StandardScaler", "MinMaxScaler"):
            raise AggregationError(
                f"unknown preprocessor transformer {name!r}; supported: StandardScaler, "
                "MinMaxScaler"
            )
        transformer = (
            StandardScaler() if name == "StandardScaler" else MinMaxScaler()
        ).fit(X)
        steps = [(name.lower(), transformer)]
        digest = preprocessor_sha256(transformer)
        record = {
            "kind": "fit",
            "partition": str(partition),
            "transformer": name,
            "sha256": digest,
        }
    else:  # supplied from an existing registered bundle's preprocessor.joblib
        source_version = policy.get("source_version")
        if not source_version:
            raise AggregationError(
                "preprocessor policy 'supplied' needs source_version naming a registered bundle"
            )
        from hesurrogate.bundle.registry import HEModelRegistry

        registry = HEModelRegistry(settings.registry_dir)
        pre_path = (
            registry.bundle_path(task_name, safe_segment(str(source_version), "source version"))
            / "preprocessor.joblib"
        )
        if not pre_path.is_file():
            raise AggregationError(
                f"supplied preprocessor: registered bundle {source_version!r} does not exist "
                "or has no preprocessor.joblib"
            )
        import joblib

        record_doc = joblib.load(pre_path)
        pipeline_obj = record_doc.get("preprocessor") if isinstance(record_doc, dict) else None
        if pipeline_obj is None or not hasattr(pipeline_obj, "steps"):
            raise AggregationError(
                "supplied preprocessor: preprocessor.joblib carries no sklearn Pipeline"
            )
        steps = [(str(name), step) for name, step in pipeline_obj.steps]
        digest = preprocessor_sha256(pipeline_obj)
        record = {
            "kind": "supplied",
            "source_version": str(source_version),
            "transformer": type(pipeline_obj).__name__,
            "sha256": digest,
        }
    pipeline = Pipeline(steps)
    try:
        Xt = np.asarray(pipeline.transform(X), dtype=float)
    except Exception as error:  # noqa: BLE001 - sklearn raises several types
        raise AggregationError(f"applying the shared preprocessor failed: {error}") from error
    if Xt.ndim != 2 or Xt.shape[0] != np.shape(X)[0]:
        raise AggregationError(
            "the shared preprocessor did not return a 2-D matrix with one row per input row"
        )
    if not np.all(np.isfinite(Xt)):
        raise AggregationError("transformed coordinator features contain NaN/inf")
    return steps, pipeline, digest, record, Xt


def aggregation_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one aggregation draft in a child process's main thread (plan F2.3).

    The child loads the stored imports, fits/resolves the shared preprocessor from the
    coordinator policy, aggregates the cards, builds the Concrete ML wrapper (tracing needs
    the main thread) and writes an immutable draft under
    ``federation/<task>/aggregations/<aggregation_id>/`` (``federation.json``,
    ``aggregated.modelcard``, ``preprocessor.joblib``). The draft is then compiled by the
    existing bundle compile route with ``federation_aggregation=<id>``.
    """
    from sklearn.pipeline import Pipeline

    from hesurrogate.core.split import SplitFHEPipeline

    from .fhe import FHEInputError, load_task_data

    task_name = str(payload["task_name"])
    aggregation_id = str(payload["aggregation_id"])
    import_ids = list(payload["import_ids"])
    cards: list[ModelCard] = []
    parties: list[dict[str, Any]] = []
    for import_id in import_ids:
        upload = get_import(task_name, import_id)
        if upload is None:
            raise AggregationError(f"unknown federation import {import_id!r}")
        card = load_import_card(task_name, import_id)
        cards.append(card)
        parties.append(
            {
                "party_id": card.party_id,
                "import_id": import_id,
                "import_sha256": upload.get("sha256"),
                "family": card.family,
            }
        )
    partition = str(payload.get("partition") or "train")
    try:
        X, y, features, metadata = load_task_data(task_name, partition)
    except FHEInputError as error:
        raise AggregationError(str(error)) from error
    policy = _preprocessor_policy_payload(payload.get("preprocessor"))
    aggregator = FederatedAggregator(
        cards,
        strategy=str(payload.get("strategy") or "mean"),
        weights=payload.get("weights"),
        dp=payload.get("dp"),
    )
    steps, preprocessor_pipeline, digest, policy_record, Xt = _resolve_preprocessor(
        task_name, policy, cards, X, features
    )
    declarations = check_preprocessor_match(cards, preprocessor_sha256=digest)
    result = aggregator.aggregate()
    dp_value: Any = result.dp if result.dp is not None else "none"

    by_party = {party["party_id"]: party for party in parties}
    ordered_parties: list[dict[str, Any]] = []
    for index, party_id in enumerate(result.party_ids):
        entry = dict(by_party[party_id])
        if result.weights is not None:
            entry["weight"] = float(result.weights[index])
        ordered_parties.append(entry)

    n_bits = int(payload.get("n_bits", 4))
    estimator = card_to_fhe_estimator(result.card, Xt, n_bits=n_bits)
    pipeline = SplitFHEPipeline(list(steps) + [("estimator", estimator)])
    pipeline._validate_boundary()
    pipeline.client_feature_names_ = np.asarray(result.card.feature_names, dtype=object)
    pipeline.n_features_client_ = int(X.shape[1])
    pipeline.n_features_transformed_ = int(Xt.shape[1])
    pipeline.fhe_inputset_summary_ = {
        "min": Xt.min(axis=0).tolist(),
        "max": Xt.max(axis=0).tolist(),
        "n_rows": int(Xt.shape[0]),
    }
    pipeline.fhe_circuit_ = None
    pipeline.calibration_fingerprint_ = None

    task_kind = "classifier" if "classes" in result.card.arrays else "regressor"
    root = aggregations_root(task_name)
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    created_at = _now()
    try:
        save_model_card(staging / "aggregated.modelcard", result.card)
        import joblib

        schema = {
            "client_feature_names": list(result.card.feature_names),
            "n_features_client": int(X.shape[1]),
            "n_features_transformed": int(Xt.shape[1]),
            "task": task_kind,
            "classes": (
                result.card.arrays["classes"].tolist()
                if "classes" in result.card.arrays
                else None
            ),
        }
        joblib.dump(
            {"preprocessor": Pipeline(steps), "schema": schema},
            staging / "preprocessor.joblib",
        )
        block = {
            "schema_version": "1",
            "aggregation_id": aggregation_id,
            "task_name": task_name,
            "strategy": result.strategy,
            "parties": ordered_parties,
            "schema_sha256": result.schema_sha256,
            "feature_names": list(result.card.feature_names),
            "dtypes": list(result.card.dtypes),
            "preprocessor_policy": policy_record,
            "preprocessor_sha256": digest,
            "preprocessor_declarations": declarations,
            "dp": dp_value,
            "n_bits": n_bits,
            "partition": {
                "name": partition,
                "sha256": metadata.get("partition_sha256"),
                "rows": int(X.shape[0]),
            },
            "aggregated_modelcard_sha256": model_card_sha256(
                staging / "aggregated.modelcard"
            ),
            "aggregated_model": result.card.describe(),
            "code_version": __import__("hesurrogate").__version__,
            "created_at": created_at,
            "requested_by": payload.get("requested_by"),
        }
        (staging / "federation.json").write_text(
            json.dumps(block, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(staging, root / aggregation_id)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    assert preprocessor_pipeline is not None  # built above; kept for clarity
    return {
        "aggregation_id": aggregation_id,
        "task_name": task_name,
        "strategy": result.strategy,
        "parties": ordered_parties,
        "n_parties": len(ordered_parties),
        "schema_sha256": result.schema_sha256,
        "preprocessor_sha256": digest,
        "preprocessor_policy": policy_record,
        "dp": dp_value,
        "n_bits": n_bits,
        "aggregated_model": result.card.describe(),
        "federation": block,
        "created_at": created_at,
        "status": "draft",
    }


def compile_aggregation(
    task_name: str,
    version: str,
    aggregation_id: str,
    *,
    calibration_partition: str = "calibration",
    n_verify_samples: int = 3,
    rust_export: bool = False,
    verify_execute: bool = False,
    register: bool = True,
) -> dict[str, Any]:
    """Compile an aggregation draft into ``.hebundle`` through the normal release stage.

    Side of the FHE boundary: **control plane**, plaintext with ``fhe="simulate"`` metrics.
    Runs inside a spawned job child (main thread) because tracing/compilation require it.
    The resulting bundle manifest carries ``configuration.federation`` (the draft document)
    and the normal pipeline writes ``preprocessor.joblib`` / ``quantized_model.joblib`` /
    ``client.zip`` / ``server.zip``.
    """
    from hesurrogate.bundle.he_bundle import HEModelBundle, verify_he_bundle
    from hesurrogate.bundle.registry import HEModelRegistry
    from hesurrogate.compiler.stage import FHECompilerStage
    from hesurrogate.core.split import SplitFHEPipeline
    from hesurrogate.explain._data import jsonable

    from .fhe import FHEInputError, _score, load_task_data, settings_registry_root

    directory = aggregation_dir(task_name, aggregation_id)
    document = _aggregation_document(directory)
    if document is None:
        raise FHEInputError(
            f"no federation aggregation {aggregation_id!r} for task {task_name!r}"
        )
    card = load_model_card(directory / "aggregated.modelcard", max_bytes=max_modelcard_bytes())
    import joblib

    pre_record = joblib.load(directory / "preprocessor.joblib")
    preprocessor = pre_record.get("preprocessor") if isinstance(pre_record, dict) else None
    if preprocessor is None or not hasattr(preprocessor, "steps"):
        raise FHEInputError(
            f"aggregation {aggregation_id!r} has no sklearn preprocessor in its draft"
        )
    steps = [(str(name), step) for name, step in preprocessor.steps]

    registry = HEModelRegistry(settings_registry_root())
    bundle_path = registry.bundle_path(task_name, version)
    if bundle_path.exists():
        raise FHEInputError(f"bundle {version!r} already exists for task {task_name!r}")

    partition = str((document.get("partition") or {}).get("name") or "train")
    X, y, features, metadata = load_task_data(task_name, partition)
    if [str(name) for name in features] != list(card.feature_names):
        raise FHEInputError(
            f"partition {partition!r} columns {list(features)} do not match the aggregated "
            f"feature schema {list(card.feature_names)}"
        )
    try:
        X_cal, _, _, calibration_meta = load_task_data(task_name, calibration_partition)
    except FHEInputError:
        X_cal = X
        calibration_meta = {**metadata, "partition": partition, "fallback": True}

    Xt = np.asarray(preprocessor.transform(X), dtype=float)
    wrapper = card_to_fhe_estimator(card, Xt, n_bits=int(document.get("n_bits", 4)))
    pipeline = SplitFHEPipeline(steps + [("estimator", wrapper)])
    pipeline._validate_boundary()
    pipeline.client_feature_names_ = np.asarray(card.feature_names, dtype=object)
    pipeline.n_features_client_ = int(X.shape[1])
    pipeline.n_features_transformed_ = int(Xt.shape[1])
    pipeline.fhe_inputset_summary_ = {
        "min": Xt.min(axis=0).tolist(),
        "max": Xt.max(axis=0).tolist(),
        "n_rows": int(Xt.shape[0]),
    }
    pipeline.fhe_circuit_ = None

    stage = FHECompilerStage()
    result = stage.run(
        pipeline,
        X_cal,
        X,
        reference=X,
        max_rows=max(1, int(n_verify_samples)),
        compare_encrypted=verify_execute,
        repeats=2 if verify_execute else 1,
    )
    if not result.compilation.is_compiled:
        return jsonable(
            {
                "task_name": task_name,
                "version": version,
                "passed": False,
                "aggregation_id": aggregation_id,
                "stage": result.to_dict(),
                "calibration": calibration_meta,
                "dataset": metadata,
                "message": "compilation failed; no bundle was written",
            }
        )
    clear, simulated, agreement, mode, _task_kind = _score(pipeline, X, y, simulate=True)
    metrics = {
        "accuracy_clear": clear,
        "accuracy_simulated": simulated,
        "label_agreement": agreement,
        "metrics_mode": mode,
        "rows_scored": int(len(y)),
    }
    bundle = HEModelBundle(
        pipeline=pipeline,
        task_name=task_name,
        model_version=version,
        metrics=jsonable(metrics),
        stage=result,
        dataset_fingerprint=metadata.get("partition_sha256"),
        known_gaps=[
            "scores are simulated (fhe='simulate'); encrypted execution is a separate claim",
            "federated aggregation: party model parameters were merged in plaintext by the "
            "coordinator",
            *(
                [
                    "differential privacy was applied at the aggregation boundary "
                    f"({dp_label(document.get('dp'))}); it protects the released averaged "
                    "parameters only (not per-row local DP, not DP-SGD)"
                ]
                if isinstance(document.get("dp"), dict)
                else []
            ),
            f"calibration partition: {calibration_meta.get('partition')}",
        ],
        federation=document,
        manifest_extra={
            "api": {
                "federation_aggregation": {
                    "aggregation_id": aggregation_id,
                    "federation_sha256": hashlib.sha256(
                        (directory / "federation.json").read_bytes()
                    ).hexdigest(),
                    "calibration": calibration_meta,
                    "dataset": metadata,
                    "features": features,
                }
            }
        },
    )
    if register:
        version_registered = registry.register(bundle, rust_export=rust_export)
        bundle_path = registry.bundle_path(task_name, version_registered)
    else:
        bundle.save(bundle_path, rust_export=rust_export)
        version_registered = version
    verdict = verify_he_bundle(bundle_path)
    return jsonable(
        {
            "task_name": task_name,
            "version": version_registered,
            "passed": result.passed,
            "aggregation_id": aggregation_id,
            "bundle": str(bundle_path),
            "verified": verdict.get("verified"),
            "manifest_digest": verdict.get("manifest_digest"),
            "target": verdict.get("target"),
            "stage": result.to_dict(),
            "metrics": metrics,
            "calibration": calibration_meta,
        }
    )
