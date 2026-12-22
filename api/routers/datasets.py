"""Dataset management, plaintext EDA, materialised transforms and FHE pre-flight.

Everything in this module runs on the **client side** of the FHE boundary, in plaintext:
partitions are development data, diagnostics are descriptive statistics, and the
transforms write new immutable partitions with recorded lineage. Nothing here imports
`concrete` or compiles a circuit — the only FHE content is the advisory block from
:func:`api.profile.fhe_warnings`.

Routes (spec §2.1–§2.2)::

    POST   /api/datasets/{task}/partitions                 upload a CSV partition
    POST   /api/datasets/{task}/partitions/{name}          register inline rows
    GET    /api/datasets/{task}                            config + partitions
    PUT    /api/datasets/{task}/target                     set the target column
    PUT    /api/datasets/{task}/ignored-columns            set ignored columns
    GET    /api/datasets/{task}/{partition}/preview        first N rows
    GET    /api/datasets/{task}/{partition}/preprocessing  tiered EDA payload
    POST   /api/datasets/{task}/impute|deduplicate|clip-outliers
    GET    /api/datasets/{task}/{partition}/partition-drift
    POST   /api/datasets/{task}/compare                    multi-partition cohort EDA
    POST   /api/datasets/{task}/linkage                    key discovery / exact join
    GET    /api/datasets/{task}/cohort-report              multi-partition Markdown/PDF/ZIP
    GET    /api/datasets/{task}/{partition}/eda-report[/{format}]
    GET    /api/datasets/{task}/preflight                  advisory + FHE warnings
"""

from __future__ import annotations

import json
from io import BytesIO
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse, Response

from .. import partitions as store
from .. import preprocessing
from ..cohort import compare_many, schema_comparison
from ..deps import finite_or_none, not_found, require_user, task_access, unprocessable
from ..eda import markdown_report, partition_drift
from ..linkage import discover_keys, exact_join
from ..preflight import submit_preflight
from ..profile import eda_payload, fhe_warnings
from ..report_plots import cohort_figures
from ..reports import (
    ReportCompilationError,
    cohort_eda_latex,
    cohort_markdown_report,
    compile_report,
    eda_latex,
    source_archive,
)
from ..uploads import read_upload

router = APIRouter(
    prefix="/api/datasets",
    tags=["datasets"],
    dependencies=[Depends(task_access)],
)

#: Feature cap for a preview response; a preview is a glance, not an export.
PREVIEW_ROWS = 20


class TargetPayload(BaseModel):
    """Which column is the label (``null`` clears it)."""

    target: str | None = None


class IgnoredPayload(BaseModel):
    """Columns excluded from feature diagnostics (identifiers, leaky columns)."""

    columns: list[str] = Field(default_factory=list)


class InlinePartition(BaseModel):
    """A small partition posted as JSON rows rather than a file upload."""

    rows: list[dict[str, Any]] = Field(min_length=1)
    target: str | None = None


class TransformPayload(BaseModel):
    """Common shape of the three materialised transforms.

    ``new_partition`` is mandatory: a transform never rewrites its input, so the name of
    the result is part of the request rather than derived from the operation.
    """

    partition: str
    new_partition: str
    method: str
    columns: list[str] | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class EncodeTargetPayload(BaseModel):
    """Encode a label column into integers as a new immutable partition.

    ``binary`` requires exactly two observed labels and maps them to 0/1 in sorted
    order; ``ordinal`` maps the sorted labels to ``0..k-1``. The mapping is recorded
    in the new partition's lineage and returned, so a caller can invert it.
    """

    partition: str
    new_partition: str
    method: Literal["binary", "ordinal"] = "ordinal"
    target: str | None = None


class CohortComparePayload(BaseModel):
    """Request body for a multi-partition plaintext EDA comparison.

    ``datasets`` names partitions of the path task (same-task cohorts only in v1).
    ``target`` overrides the task's configured target; when omitted the task config is
    required (a 422 ``no-target`` otherwise).
    """

    datasets: list[str] = Field(min_length=1)
    reference: str | None = None
    features: list[str] | None = None
    target: str | None = None
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    correction: Literal["bh", "holm", "none"] = "bh"
    max_rows: int | None = Field(default=5000, gt=0)
    max_columns: int = Field(50, gt=0)
    seed: int = 0
    include_joint: bool = False
    include_support: bool = False
    n_permutations: int = Field(200, ge=1)
    kernel_max_rows: int = Field(300, ge=2)
    support_max_rows: int = Field(500, ge=2)


class CohortLinkagePayload(BaseModel):
    """Request body for structural key discovery or exact-join diagnostics.

    ``mode="discover"`` returns primary/composite key candidates, inclusion
    dependencies and renamed-column proposals. ``mode="exact"`` additionally requires
    ``left_key`` and ``right_key`` (a name or a list of names) and returns the
    exact-join diagnostics in the ``join`` block.
    """

    left: str
    right: str
    mode: Literal["discover", "exact"] = "discover"
    columns: list[str] | None = None
    left_key: str | list[str] | None = None
    right_key: str | list[str] | None = None
    target: str | None = None
    numeric_tolerance: float = Field(0.0, ge=0.0)
    max_examples: int = Field(5, ge=0)
    selection_bias_bootstrap: int = Field(50, ge=0)
    max_bias_columns: int = Field(10, gt=0)
    seed: int = 0


def _frame_or_404(task_name: str, name: str) -> pd.DataFrame:
    try:
        return store.load_partition(task_name, name)
    except store.PartitionError as error:
        raise not_found(str(error)) from error


def _target_or_refuse(task_name: str, override: str | None = None) -> str:
    target = override or store.read_task_config(task_name).get("target")
    if not target:
        raise unprocessable(
            "This task has no target column. Send target=... or PUT "
            f"/api/datasets/{task_name}/target first.",
            reason="no-target",
        )
    return str(target)


def _ignored(task_name: str) -> set[str]:
    return set(store.read_task_config(task_name).get("ignored_columns") or [])


def _store_transform(
    task_name: str,
    *,
    source: str,
    new_name: str,
    frame: pd.DataFrame,
    report: dict[str, Any],
    operation: str,
    actor: str,
) -> dict[str, Any]:
    """Persist a transform result with lineage; a name collision is HTTP 409."""
    try:
        return store.save_partition(
            task_name,
            new_name,
            frame,
            owner=actor,
            lineage={"operation": operation, "source": source, "report": report},
        )
    except store.PartitionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/{task_name}/partitions", status_code=201)
async def upload_partition(
    task_name: str,
    file: Annotated[UploadFile, File(description="CSV partition")],
    name: Annotated[str, Form()] = "train",
    target: Annotated[str | None, Form()] = None,
    delimiter: Annotated[str, Form()] = ",",
    overwrite: Annotated[bool, Form()] = False,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Upload a CSV partition, fingerprint it, and record who stored it.

    The body is streamed through :func:`api.uploads.read_upload`, so an oversized upload
    is refused with 413 before pandas ever sees it. A refusal is *not* swallowed: a
    partition that fails to parse is a client error, not an empty dataset.
    """
    payload = await read_upload(file, label=f"dataset partition {name!r}")
    if not payload:
        raise unprocessable("The uploaded partition is empty.", reason="empty-upload")
    try:
        frame = pd.read_csv(BytesIO(payload), sep=delimiter[0] if delimiter else ",")
    except Exception as error:  # noqa: BLE001 - pandas raises several unrelated types
        raise unprocessable(
            f"The uploaded CSV could not be parsed: {error}", reason="bad-csv"
        ) from error
    if frame.empty or not len(frame.columns):
        raise unprocessable(
            "The uploaded CSV parsed to zero rows — check the delimiter and encoding.",
            reason="empty-parsed",
        )
    try:
        record = store.save_partition(
            task_name,
            name,
            frame,
            owner=principal.username,
            lineage={"operation": "upload", "filename": file.filename},
            overwrite=overwrite,
        )
    except store.PartitionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if target:
        store.write_task_config(task_name, target=target)
    return record


@router.post("/{task_name}/partitions/{name}", status_code=201)
def register_inline_partition(
    task_name: str,
    name: str,
    body: InlinePartition,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Register a small partition posted as JSON rows (agent/notebook convenience)."""
    frame = pd.DataFrame(body.rows)
    try:
        record = store.save_partition(
            task_name, name, frame, owner=principal.username, lineage={"operation": "register"}
        )
    except store.PartitionError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if body.target:
        store.write_task_config(task_name, target=body.target)
    return record


@router.get("/{task_name}")
def describe_task(task_name: str) -> dict[str, Any]:
    """Task configuration plus every stored partition with its fingerprint."""
    config = store.read_task_config(task_name)
    return {"config": config, "partitions": store.list_partitions(task_name)}


@router.put("/{task_name}/target")
def set_target(task_name: str, body: TargetPayload) -> dict[str, Any]:
    """Set (or clear) the target column, refusing a name no partition has."""
    if body.target is not None:
        known = set()
        for record in store.list_partitions(task_name):
            known.update(record.get("columns") or [])
        if known and body.target not in known:
            raise unprocessable(
                f"target {body.target!r} is not a column of any partition of {task_name!r}",
                reason="unknown-target",
            )
    return store.write_task_config(task_name, target=body.target)


@router.put("/{task_name}/ignored-columns")
def set_ignored_columns(task_name: str, body: IgnoredPayload) -> dict[str, Any]:
    """Set the columns excluded from feature diagnostics and from the search."""
    return store.write_task_config(task_name, ignored_columns=list(body.columns))


@router.get("/{task_name}/{partition}/preview")
def preview_partition(
    task_name: str, partition: str, limit: int = Query(PREVIEW_ROWS, ge=1, le=200)
):
    """First ``limit`` rows, JSON-safe (NaN becomes ``null``)."""
    frame = _frame_or_404(task_name, partition)
    head = frame.head(limit)
    return {
        "partition": partition,
        "rows": int(len(frame)),
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "preview": [
            {
                str(key): finite_or_none(value) if isinstance(value, float) else value
                for key, value in row.items()
            }
            for row in head.to_dict(orient="records")
        ],
    }


@router.get("/{task_name}/{partition}/sensitive-scan")
def sensitive_scan(
    task_name: str,
    partition: str,
    max_scan_rows: int = Query(1000, ge=1, le=10000),
) -> dict[str, Any]:
    """PII-like column-name and value-pattern scan over a stored partition.

    Counts and column names only — never matched cell contents. The scan is
    limited to the first ``max_scan_rows`` rows and covers text/integer cells;
    pattern matches are review indicators, not verified identities.
    """
    from SKSurrogate.monitoring import sensitive_feature_report

    frame = _frame_or_404(task_name, partition)
    return sensitive_feature_report(frame, max_scan_rows=max_scan_rows)


@router.post("/{task_name}/encode-target", status_code=201)
def encode_target(
    task_name: str,
    body: EncodeTargetPayload,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Materialise a partition whose target column is integer-encoded.

    The source partition is never rewritten: encoding a label is a new partition with
    the mapping stored in its lineage. This keeps the immutable-partition contract the
    other transforms follow and gives the FHE search an integer target (concrete-ml's
    Hummingbird path refuses non-integer labels).
    """
    frame = _frame_or_404(task_name, body.partition)
    target = body.target or store.read_task_config(task_name).get("target")
    if not target:
        raise unprocessable(
            "This task has no target column. Send target=... or PUT "
            f"/api/datasets/{task_name}/target first.",
            reason="no-target",
        )
    if target not in frame.columns:
        raise unprocessable(
            f"target {target!r} is not a column of partition {body.partition!r}",
            reason="unknown-target",
        )
    series = frame[target]
    observed = series.dropna()
    if observed.empty:
        raise unprocessable(
            f"target {target!r} has no observed values to encode", reason="empty-target"
        )
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        labels = sorted(observed.unique().tolist())
    else:
        labels = sorted(observed.astype(str).unique().tolist())
    if body.method == "binary" and len(labels) != 2:
        raise unprocessable(
            f"binary encoding needs exactly two labels; target {target!r} has "
            f"{len(labels)} distinct value(s). Use method='ordinal' instead.",
            reason="not-binary",
        )
    mapping = {str(label): index for index, label in enumerate(labels)}
    encoded = series.map(
        lambda value: mapping.get(str(value)) if pd.notna(value) else float("nan")
    )
    result = frame.copy()
    result[target] = (
        encoded.astype("int64") if not encoded.isna().any() else encoded.astype(float)
    )
    report = {
        "operation": "encode-target",
        "method": body.method,
        "target": target,
        "classes": len(labels),
        "mapping": mapping,
        "note": (
            "Label mapping is recorded here and in the partition lineage; the source "
            "partition is unchanged."
        ),
    }
    record = _store_transform(
        task_name,
        source=body.partition,
        new_name=body.new_partition,
        frame=result,
        report=report,
        operation="encode-target",
        actor=principal.username,
    )
    return {**record, "transform": report}


@router.get("/{task_name}/{partition}/encoding-preview")
def encoding_preview_endpoint(
    task_name: str,
    partition: str,
    sample_rows: int = Query(1000, ge=50, le=10000),
    max_outputs: int = Query(40, ge=5, le=200),
) -> dict[str, Any]:
    """Preview how the fold-local model preprocessor encodes the active features.

    Fits the real ``FoldLocalDataPreprocessor`` on a bounded sample, so names and
    widths are what a candidate model sees. Widened categorical outputs matter for
    FHE: every output feature widens the circuit's input vector and accumulator.
    """
    frame = _frame_or_404(task_name, partition)
    target = _target_or_refuse(task_name)
    if target not in frame.columns:
        raise unprocessable(
            f"target {target!r} is not a column of partition {partition!r}",
            reason="unknown-target",
        )
    try:
        return preprocessing.encoding_preview(
            frame,
            target=target,
            ignored=_ignored(task_name),
            sample_rows=sample_rows,
            max_outputs=max_outputs,
        )
    except preprocessing.ImputationError as error:
        raise unprocessable(str(error), reason="encoding-preview-refused") from error


@router.get("/{task_name}/{partition}/duplicates")
def duplicate_analysis_endpoint(
    task_name: str,
    partition: str,
    max_rows: int = Query(20000, ge=50, le=200000),
) -> dict[str, Any]:
    """Descriptive duplicate-row analysis before deciding whether to deduplicate.

    Reports exact and feature-level duplicates, conflicting label groups, target
    composition shifts and distributional cost. It writes nothing.
    """
    frame = _frame_or_404(task_name, partition)
    target = _target_or_refuse(task_name)
    if target not in frame.columns:
        raise unprocessable(
            f"target {target!r} is not a column of partition {partition!r}",
            reason="unknown-target",
        )
    try:
        return preprocessing.duplicate_analysis(
            frame,
            target=target,
            ignored=_ignored(task_name),
            max_rows=max_rows,
        )
    except preprocessing.ClipError as error:
        raise unprocessable(str(error), reason="duplicate-analysis-refused") from error


@router.get("/{task_name}/{partition}/preprocessing")
def preprocessing_payload(
    task_name: str,
    partition: str,
    tier: int = Query(2, ge=1, le=3),
    max_rows: int = Query(5000, ge=50, le=50000),
    max_columns: int = Query(100, ge=1, le=1000),
    target: str | None = None,
    random_state: int = 0,
) -> dict[str, Any]:
    """Tiered plaintext EDA payload for one partition.

    ``tier=1`` is cheap (missingness, target composition, associations); ``tier=2`` adds
    quality flags, the type audit, missingness mechanism and Anderson–Darling; ``tier=3``
    adds effect sizes and half-sample stability. The payload records which tiers ran, so a
    reader never has to guess whether a section is missing or was never requested.
    """
    frame = _frame_or_404(task_name, partition)
    resolved_target = (
        target if target is not None else store.read_task_config(task_name).get("target")
    )
    try:
        return eda_payload(
            frame,
            task_name=task_name,
            partition=partition,
            target=resolved_target,
            ignored=_ignored(task_name),
            tier=tier,
            max_rows=max_rows,
            random_state=random_state,
        )
    except ValueError as error:
        raise unprocessable(str(error), reason="eda-refused") from error


@router.get("/{task_name}/{partition}/partition-drift")
def drift(
    task_name: str,
    partition: str,
    reference: str = "train",
    sample_rows: int = Query(5000, ge=50, le=50000),
) -> dict[str, Any]:
    """Plaintext development-time drift against a reference partition.

    This is the *offline* check (KS plus a PSI >= 0.2 warning, chi-square plus Cramér's V
    for categoricals). It is not server-side monitoring: the serving plane never sees a
    feature row, so live drift belongs to optional client-side SDK hooks.
    """
    current = _frame_or_404(task_name, partition)
    base = _frame_or_404(task_name, reference)
    config = store.read_task_config(task_name)
    try:
        report = partition_drift(
            base,
            current,
            target=config.get("target"),
            ignored=set(config.get("ignored_columns") or []),
            max_rows=sample_rows,
        )
    except ValueError as error:
        raise unprocessable(str(error), reason="drift-refused") from error
    return {"reference": reference, "partition": partition, "mode": "plaintext", **report}


def _cohort_analysis(
    task_name: str,
    frames: dict[str, pd.DataFrame],
    *,
    reference: str | None,
    features: list[str] | None,
    target: str,
    ignored: set[str],
    alpha: float = 0.05,
    correction: str = "bh",
    max_rows: int | None = 5000,
    max_columns: int = 50,
    seed: int = 0,
    include_joint: bool = False,
    include_support: bool = False,
    n_permutations: int = 200,
    kernel_max_rows: int = 300,
    support_max_rows: int = 500,
) -> dict[str, Any]:
    """Assemble the JSON payload shared by the compare route and the cohort report."""
    try:
        schema = schema_comparison(
            frames,
            target=target,
            ignored=ignored,
            reference=reference,
        )
        marginal = compare_many(
            frames,
            reference=reference,
            features=features,
            target=target,
            ignored=ignored,
            max_rows=max_rows,
            max_columns=max_columns,
            seed=seed,
            alpha=alpha,
            correction=correction,
            include_joint=include_joint,
            include_support=include_support,
            n_permutations=n_permutations,
            kernel_max_rows=kernel_max_rows,
            support_max_rows=support_max_rows,
        )
    except ValueError as error:
        raise unprocessable(str(error), reason="compare-refused") from error
    response: dict[str, Any] = {
        "mode": "plaintext",
        "task_name": task_name,
        "datasets": marginal["datasets"],
        "reference": marginal["reference"],
        "target": marginal["target"],
        "generated_at": schema["provenance"]["generated_at"],
        "schema": schema,
        "overview": schema["overview"],
        "marginal": {
            "datasets": marginal["datasets"],
            "reference": marginal["reference"],
            "target": marginal["target"],
            "correction": marginal["correction"],
            "alpha": marginal["alpha"],
            "family_size": marginal["family_size"],
            "omnibus_family_size": marginal["omnibus_family_size"],
            "thresholds": marginal["thresholds"],
            "omnibus": marginal["omnibus"],
            "pairwise": marginal["pairwise"],
            "features": marginal["features"],
            "flags": marginal["flags"],
            "scope": marginal["scope"],
            "caveats": marginal["caveats"],
        },
        "provenance": {
            "schema": schema["provenance"],
            "marginal": marginal["provenance"],
            "mode": "plaintext",
        },
    }
    if include_joint:
        response["joint"] = marginal["joint"]
    if include_support:
        response["support"] = marginal["support"]
    return response


def _parse_key_query(value: str) -> str | list[str]:
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if not parts:
        raise ValueError("key query parameter is empty")
    return parts[0] if len(parts) == 1 else parts


@router.post("/{task_name}/compare")
def compare_partitions(
    task_name: str,
    body: CohortComparePayload,
) -> dict[str, Any]:
    """Multi-partition plaintext cohort EDA: schema, marginal, optional joint/support.

    Runs entirely client-side in plaintext — nothing is compiled, encrypted or sent
    across the FHE boundary. ``datasets`` names partitions of ``task_name`` (same-task
    cohorts only in v1); the response carries the structural ``schema`` block, the
    ``marginal`` block (omnibus tests, all pairwise comparisons corrected as one
    feature×pair family, the K×K summary matrix and consolidated feature rows), and
    optional ``joint`` / ``support`` blocks when requested.
    """
    labels = [str(name) for name in body.datasets]
    if len(labels) < 2:
        raise unprocessable(
            "A cohort comparison needs at least two partitions.",
            reason="need-multiple-datasets",
        )
    duplicates = sorted({name for name in labels if labels.count(name) > 1})
    if duplicates:
        raise unprocessable(
            f"Duplicate dataset names in the comparison: {duplicates}",
            reason="duplicate-datasets",
        )
    frames = {name: _frame_or_404(task_name, name) for name in labels}
    target = _target_or_refuse(task_name, body.target)
    if not any(target in frame.columns for frame in frames.values()):
        raise unprocessable(
            f"Target {target!r} is not a column of any selected partition.",
            reason="unknown-target",
        )
    return _cohort_analysis(
        task_name,
        frames,
        reference=body.reference,
        features=body.features,
        target=target,
        ignored=_ignored(task_name),
        alpha=body.alpha,
        correction=body.correction,
        max_rows=body.max_rows,
        max_columns=body.max_columns,
        seed=body.seed,
        include_joint=body.include_joint,
        include_support=body.include_support,
        n_permutations=body.n_permutations,
        kernel_max_rows=body.kernel_max_rows,
        support_max_rows=body.support_max_rows,
    )


@router.get("/{task_name}/cohort-report")
def cohort_report(
    task_name: str,
    datasets: str = Query(
        ..., min_length=1, description="Comma-separated partition names"
    ),
    reference: str | None = None,
    target: str | None = None,
    fmt: Literal["md", "json", "pdf", "zip"] = "md",
    alpha: float = Query(0.05, gt=0.0, lt=1.0),
    correction: Literal["bh", "holm", "none"] = "bh",
    max_rows: int | None = Query(5000, gt=0),
    max_columns: int = Query(50, gt=0),
    seed: int = 0,
    include_joint: bool = False,
    include_support: bool = False,
    n_permutations: int = Query(200, ge=1),
    kernel_max_rows: int = Query(300, ge=2),
    support_max_rows: int = Query(500, ge=2),
    left: str | None = None,
    right: str | None = None,
    left_key: str | None = None,
    right_key: str | None = None,
) -> Response:
    """Render the multi-partition cohort EDA report as Markdown, JSON, PDF or ZIP.

    The JSON payload built by :func:`_cohort_analysis` is the single source: the same
    dictionary is rendered to Markdown, returned as JSON (``fmt=json``), and wrapped in
    the branded LaTeX document for the PDF and source-ZIP exports. Optional
    ``left``/``right`` partition names add a plaintext linkage section (and
    ``left_key``/``right_key`` add exact-join diagnostics); the linkage is computed
    with :mod:`api.linkage`. PDF compilation needs LuaLaTeX on ``PATH`` and answers
    503 when it is missing; Markdown and ZIP do not need it.
    """
    labels = [item.strip() for item in datasets.split(",") if item.strip()]
    if len(labels) < 2:
        raise unprocessable(
            "A cohort report needs at least two partitions.",
            reason="need-multiple-datasets",
        )
    duplicates = sorted({name for name in labels if labels.count(name) > 1})
    if duplicates:
        raise unprocessable(
            f"Duplicate dataset names in the report: {duplicates}",
            reason="duplicate-datasets",
        )
    frames = {name: _frame_or_404(task_name, name) for name in labels}
    resolved_target = _target_or_refuse(task_name, target)
    if not any(resolved_target in frame.columns for frame in frames.values()):
        raise unprocessable(
            f"Target {resolved_target!r} is not a column of any selected partition.",
            reason="unknown-target",
        )
    payload = _cohort_analysis(
        task_name,
        frames,
        reference=reference,
        features=None,
        target=resolved_target,
        ignored=_ignored(task_name),
        alpha=alpha,
        correction=correction,
        max_rows=max_rows,
        max_columns=max_columns,
        seed=seed,
        include_joint=include_joint,
        include_support=include_support,
        n_permutations=n_permutations,
        kernel_max_rows=kernel_max_rows,
        support_max_rows=support_max_rows,
    )
    if (left is None) != (right is None):
        raise unprocessable(
            "Provide both left and right partition names, or neither.",
            reason="invalid-linkage-query",
        )
    if left is not None and right is not None:
        left_frame = _frame_or_404(task_name, left)
        right_frame = _frame_or_404(task_name, right)
        if (left_key is None) != (right_key is None):
            raise unprocessable(
                "Provide both left_key and right_key, or neither.",
                reason="missing-keys",
            )
        try:
            discovery = discover_keys(left_frame, right_frame)
            join_payload: dict[str, Any] | None = None
            if left_key is not None and right_key is not None:
                join_payload = exact_join(
                    left_frame,
                    right_frame,
                    _parse_key_query(left_key),
                    _parse_key_query(right_key),
                    target=resolved_target,
                    seed=seed,
                )
        except (TypeError, ValueError) as error:
            raise unprocessable(str(error), reason="linkage-refused") from error
        payload["linkage"] = {
            "left": left,
            "right": right,
            "keys": discovery,
            "join": join_payload,
        }
    markdown = cohort_markdown_report(payload)
    stem = f"cohort-{task_name}"
    if fmt == "json":
        return JSONResponse(
            content={"markdown": markdown, "payload": payload, "mode": "plaintext"}
        )
    if fmt == "md":
        return Response(
            content=markdown,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{stem}.md"'},
        )
    figures = cohort_figures(payload)
    source = cohort_eda_latex(
        markdown, task_name, payload.get("generated_at") or "", figures=figures
    )
    if fmt == "zip":
        archive = source_archive(
            source,
            markdown,
            data_json=json.dumps(payload, sort_keys=True, allow_nan=False),
            figures=figures,
        )
        return Response(
            content=archive,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{stem}.zip"'},
        )
    try:
        pdf = compile_report(source, figures=figures)
    except ReportCompilationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{stem}.pdf"'},
    )


@router.post("/{task_name}/linkage")
def linkage_analysis(
    task_name: str,
    body: CohortLinkagePayload,
) -> dict[str, Any]:
    """Plaintext key discovery and exact-join diagnostics between two partitions.

    ``mode="discover"`` runs :func:`api.linkage.discover_keys` (primary/composite key
    candidates, inclusion dependencies, renamed-column proposals). ``mode="exact"``
    additionally requires ``left_key``/``right_key`` and runs
    :func:`api.linkage.exact_join`, returning its diagnostics in the ``join`` block.
    Fuzzy/probabilistic record linkage is not available (deferred). Everything runs
    client-side in plaintext; only aggregate diagnostics and bounded conflict examples
    are returned.
    """
    left_name = str(body.left)
    right_name = str(body.right)
    left_frame = _frame_or_404(task_name, left_name)
    right_frame = _frame_or_404(task_name, right_name)
    if body.mode == "exact" and (body.left_key is None or body.right_key is None):
        raise unprocessable(
            "mode='exact' requires both left_key and right_key.",
            reason="missing-keys",
        )
    resolved_target = (
        body.target
        if body.target is not None
        else store.read_task_config(task_name).get("target")
    )
    if resolved_target is not None and (
        resolved_target not in left_frame.columns
        and resolved_target not in right_frame.columns
    ):
        raise unprocessable(
            f"Target {resolved_target!r} is not a column of partition {left_name!r} "
            f"or {right_name!r}.",
            reason="unknown-target",
        )
    try:
        discovery = discover_keys(left_frame, right_frame, columns=body.columns)
        join_payload: dict[str, Any] | None = None
        if body.mode == "exact":
            join_payload = exact_join(
                left_frame,
                right_frame,
                body.left_key,  # type: ignore[arg-type]
                body.right_key,  # type: ignore[arg-type]
                target=resolved_target,
                numeric_tolerance=body.numeric_tolerance,
                max_examples=body.max_examples,
                selection_bias_bootstrap=body.selection_bias_bootstrap,
                max_bias_columns=body.max_bias_columns,
                seed=body.seed,
            )
    except (TypeError, ValueError) as error:
        raise unprocessable(str(error), reason="linkage-refused") from error
    return {
        "mode": "plaintext",
        "task_name": task_name,
        "left": left_name,
        "right": right_name,
        "analysis": body.mode,
        "target": resolved_target,
        "keys": discovery,
        "join": join_payload,
    }


@router.post("/{task_name}/impute", status_code=201)
def impute(
    task_name: str,
    body: TransformPayload,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Materialise an imputed copy as a new partition (never in place)."""
    frame = _frame_or_404(task_name, body.partition)
    target = _target_or_refuse(task_name)
    try:
        result, report = preprocessing.impute_partition(
            frame,
            target=target,
            ignored=_ignored(task_name),
            method=body.method,
            columns=body.columns,
            params=body.params,
        )
    except preprocessing.ImputationError as error:
        raise unprocessable(str(error), reason="imputation-refused") from error
    record = _store_transform(
        task_name,
        source=body.partition,
        new_name=body.new_partition,
        frame=result,
        report=report,
        operation="impute",
        actor=principal.username,
    )
    return {**record, "transform": report}


@router.post("/{task_name}/clip-outliers", status_code=201)
def clip_outliers(
    task_name: str,
    body: TransformPayload,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Materialise a winsorised copy as a new partition."""
    frame = _frame_or_404(task_name, body.partition)
    target = _target_or_refuse(task_name)
    try:
        result, report = preprocessing.clip_partition(
            frame,
            target=target,
            ignored=_ignored(task_name),
            method=body.method,
            columns=body.columns,
            params=body.params,
        )
    except preprocessing.ClipError as error:
        raise unprocessable(str(error), reason="clip-refused") from error
    record = _store_transform(
        task_name,
        source=body.partition,
        new_name=body.new_partition,
        frame=result,
        report=report,
        operation="clip-outliers",
        actor=principal.username,
    )
    return {**record, "transform": report}


@router.post("/{task_name}/deduplicate", status_code=201)
def deduplicate(
    task_name: str,
    body: TransformPayload,
    principal=Depends(require_user()),
) -> dict[str, Any]:
    """Materialise a de-duplicated copy as a new partition."""
    frame = _frame_or_404(task_name, body.partition)
    target = _target_or_refuse(task_name)
    try:
        result, report = preprocessing.drop_duplicate_rows(
            frame,
            target=target,
            ignored=_ignored(task_name),
            columns=body.columns,
            keep=body.params.get("keep", "first"),
        )
    except preprocessing.ClipError as error:
        raise unprocessable(str(error), reason="deduplicate-refused") from error
    record = _store_transform(
        task_name,
        source=body.partition,
        new_name=body.new_partition,
        frame=result,
        report=report,
        operation="deduplicate",
        actor=principal.username,
    )
    return {**record, "transform": report}


@router.get("/{task_name}/{partition}/eda-report")
def eda_report(
    task_name: str,
    partition: str,
    tier: int = Query(2, ge=1, le=3),
    max_rows: int = Query(5000, ge=50, le=50000),
) -> dict[str, Any]:
    """The EDA payload rendered as Markdown, plus the payload itself."""
    payload = preprocessing_payload(task_name, partition, tier=tier, max_rows=max_rows)
    return {"markdown": markdown_report(payload), "payload": payload}


@router.get("/{task_name}/{partition}/eda-report/{fmt}")
def eda_report_export(
    task_name: str,
    partition: str,
    fmt: Literal["md", "pdf", "zip"],
    tier: int = Query(2, ge=1, le=3),
    max_rows: int = Query(5000, ge=50, le=50000),
) -> Response:
    """Download the EDA report as Markdown, a LuaLaTeX PDF, or the LaTeX source ZIP.

    The PDF path is the only one that needs an external tool: LuaLaTeX on ``PATH``. When
    it is missing the error names it, and the ZIP export (which carries the ``.tex``
    source and the style assets) is still available.
    """
    payload = preprocessing_payload(task_name, partition, tier=tier, max_rows=max_rows)
    markdown = markdown_report(payload)
    stem = f"eda-{task_name}-{partition}"
    if fmt == "md":
        return Response(
            content=markdown,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{stem}.md"'},
        )
    source = eda_latex(
        markdown,
        task=task_name,
        partition=partition,
        generated_at=payload.get("generated_at") or "",
    )
    if fmt == "zip":
        archive = source_archive(source, markdown)
        return Response(
            content=archive,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{stem}.zip"'},
        )
    try:
        pdf = compile_report(source)
    except ReportCompilationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{stem}.pdf"'},
    )


@router.get("/{task_name}/preflight")
def preflight(
    task_name: str,
    partition: str = "train",
    target: str | None = None,
) -> dict[str, Any]:
    """Advisory pre-flight checks: SKSurrogate's warnings plus the FHE ones.

    Everything is ``blocking: false``. This route exists to be *read*, and the FHE block
    names the three data shapes that silently ruin a circuit (wide one-hot encodings,
    unclipped outliers against quantisation resolution, and a missing or tiny calibration
    partition).
    """
    frame = _frame_or_404(task_name, partition)
    resolved_target = target or store.read_task_config(task_name).get("target")
    ignored = _ignored(task_name)
    if not resolved_target:
        return {
            "partition": partition,
            "blocking": False,
            "messages": [
                {
                    "code": "no_target_configured",
                    "severity": "info",
                    "blocking": False,
                    "message": (
                        "Set a target column first; both the general pre-flight checks and "
                        "the label-composition advice need one."
                    ),
                }
            ],
            "fhe": fhe_warnings(
                frame,
                target=None,
                ignored=ignored,
                partitions={record["name"]: record for record in store.list_partitions(task_name)},
            ),
        }
    advisory = submit_preflight(frame, target=resolved_target, ignored=ignored)
    return {
        "partition": partition,
        **advisory,
        "fhe": fhe_warnings(
            frame,
            target=resolved_target,
            ignored=ignored,
            partitions={record["name"]: record for record in store.list_partitions(task_name)},
        ),
    }
