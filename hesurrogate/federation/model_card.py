"""Federation model interchange: the restricted, unpickled ``.modelcard`` format.

Side of the FHE boundary: **client / coordinator, plaintext**. Nothing here imports
``concrete`` or ``torch``; those backends are loaded lazily inside the adapter functions
that need them.

A party uploads a ``.modelcard`` ZIP containing exactly three members:

``modelcard.json``
    Metadata: ``schema_version`` (``"1"``), ``family`` (``linear``/``tree``/``torch_state``),
    the ordered feature schema, hyperparameters, party id and array descriptors.
``arrays.npz``
    Named numeric NumPy arrays; object arrays and pickles are refused.
``manifest.json``
    Per-file byte counts and SHA-256 digests for ``modelcard.json`` and ``arrays.npz``.

Every validation refusal raises :class:`ModelCardError` with the offending field or member
name in the message. Uploads are untrusted input: there is no pickle, joblib or cloudpickle
on this path, sizes are capped before arrays are allocated, and declared array shapes are
checked against the ``.npy`` headers before any array is read.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_MAX_BYTES",
    "FAMILIES",
    "ModelCardError",
    "ModelCard",
    "validate_model_card",
    "save_model_card",
    "load_model_card",
    "load_model_card_bytes",
    "load_model_card_from_directory",
    "model_card_sha256",
]

SCHEMA_VERSION = "1"
DEFAULT_MAX_BYTES = 64 * 1024 * 1024
FAMILIES = ("linear", "tree", "torch_state")

#: Fixed ZIP member names; anything else in the archive is refused.
MEMBERS = ("modelcard.json", "arrays.npz", "manifest.json")
_MANIFESTED = ("modelcard.json", "arrays.npz")
_TREE_SUFFIXES = (
    "children_left",
    "children_right",
    "feature",
    "threshold",
    "impurity",
    "n_node_samples",
    "weighted_n_node_samples",
    "value",
)


class ModelCardError(ValueError):
    """A refused or invalid ``.modelcard`` archive."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays to plain JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _check_array_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ModelCardError("modelcard.json: array names must be non-empty strings")
    if any(character in name for character in ("/", "\\", "\x00")):
        raise ModelCardError(f"modelcard.json: array name {name!r} contains a path separator")
    if any(ord(character) < 32 or ord(character) == 127 for character in name):
        raise ModelCardError(f"modelcard.json: array name {name!r} contains control characters")
    if name in (".", "..") or name.startswith("../") or name.startswith("..\\"):
        raise ModelCardError(f"modelcard.json: array name {name!r} is a relative path component")


def _check_1d(name: str, array: np.ndarray, kind: str) -> None:
    if array.ndim != 1:
        raise ModelCardError(f"arrays.npz: {name!r} must be 1-D, got shape {array.shape}")
    if kind == "int" and array.dtype.kind not in "iu":
        raise ModelCardError(f"arrays.npz: {name!r} must be an integer array, got {array.dtype}")
    if kind == "float" and array.dtype.kind != "f":
        raise ModelCardError(f"arrays.npz: {name!r} must be a float array, got {array.dtype}")


@dataclass
class ModelCard:
    """One party's trained model in the restricted interchange format.

    Attributes:
        family: ``"linear"``, ``"tree"`` or ``"torch_state"``.
        feature_names: Ordered feature names the model consumes; the order is significant.
        dtypes: Per-feature dtype strings matching ``feature_names`` (e.g. ``"float64"``).
        hyperparams: JSON-safe family metadata (``task``, ``estimator``, tree counts,
            torch architecture descriptor, ...).
        arrays: Named numeric arrays; see :func:`validate_model_card` for required keys.
        party_id: Identifier of the contributing party.
        created_at: ISO-8601 creation timestamp.
        preprocessor_sha256: Optional SHA-256 of the shared client-side preprocessor.
        schema_version: Format version; only ``"1"`` is accepted.
    """

    family: str
    feature_names: list[str]
    dtypes: list[str]
    hyperparams: dict[str, Any]
    arrays: dict[str, np.ndarray]
    party_id: str
    created_at: str = field(default_factory=_now)
    preprocessor_sha256: str | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        validate_model_card(self)

    @property
    def n_features(self) -> int:
        """Number of input features in the declared schema."""
        return len(self.feature_names)

    def describe(self) -> dict[str, Any]:
        """JSON-safe summary (metadata and array descriptors, not array payloads)."""
        return _jsonable(
            {
                "schema_version": self.schema_version,
                "family": self.family,
                "party_id": self.party_id,
                "created_at": self.created_at,
                "n_features": self.n_features,
                "feature_names": list(self.feature_names),
                "dtypes": list(self.dtypes),
                "preprocessor_sha256": self.preprocessor_sha256,
                "hyperparams": dict(self.hyperparams),
                "arrays": {
                    name: {"dtype": str(array.dtype), "shape": list(array.shape)}
                    for name, array in self.arrays.items()
                },
            }
        )


def validate_model_card(card: ModelCard) -> None:
    """Validate metadata, the feature schema and the family-specific array layout.

    Raises:
        ModelCardError: On any schema, dtype, shape or structural violation.
    """
    if card.schema_version != SCHEMA_VERSION:
        raise ModelCardError(
            f"modelcard.json: schema_version must be {SCHEMA_VERSION!r}, "
            f"got {card.schema_version!r}"
        )
    if card.family not in FAMILIES:
        raise ModelCardError(
            f"modelcard.json: family must be one of {list(FAMILIES)}, got {card.family!r}"
        )
    if not isinstance(card.party_id, str) or not card.party_id.strip():
        raise ModelCardError("modelcard.json: party_id must be a non-empty string")
    if not isinstance(card.created_at, str) or not card.created_at.strip():
        raise ModelCardError("modelcard.json: created_at must be a non-empty ISO-8601 string")
    if not isinstance(card.hyperparams, dict):
        raise ModelCardError("modelcard.json: hyperparams must be an object")

    names = card.feature_names
    if not isinstance(names, list) or not names:
        raise ModelCardError("modelcard.json: feature_names must be a non-empty list")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ModelCardError("modelcard.json: feature_names entries must be non-empty strings")
    if len(set(names)) != len(names):
        raise ModelCardError("modelcard.json: feature_names must be unique")
    if not isinstance(card.dtypes, list) or len(card.dtypes) != len(names):
        raise ModelCardError(
            "modelcard.json: dtypes must be a list with one entry per feature_name"
        )
    for index, dtype_text in enumerate(card.dtypes):
        try:
            parsed = np.dtype(dtype_text)
        except (TypeError, ValueError) as error:
            raise ModelCardError(
                f"modelcard.json: dtypes[{index}] = {dtype_text!r} is not a dtype"
            ) from error
        if parsed.kind not in "iuf" or parsed.hasobject or parsed.fields is not None:
            raise ModelCardError(
                f"modelcard.json: dtypes[{index}] = {dtype_text!r} must be a plain numeric dtype"
            )
    if card.preprocessor_sha256 is not None:
        value = card.preprocessor_sha256
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ModelCardError(
                "modelcard.json: preprocessor_sha256 must be null or 64 lowercase hex characters"
            )

    if not isinstance(card.arrays, dict) or not card.arrays:
        raise ModelCardError("arrays.npz: the model card must contain at least one array")
    for name, array in card.arrays.items():
        _check_array_name(name)
        if not isinstance(array, np.ndarray):
            raise ModelCardError(f"arrays.npz: {name!r} is not a NumPy array")
        if array.dtype.hasobject or array.dtype.kind not in "iufb":
            raise ModelCardError(
                f"arrays.npz: {name!r} has dtype {array.dtype}; only plain numeric/bool arrays "
                "are allowed (object arrays imply pickle and are refused)"
            )
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ModelCardError(f"arrays.npz: {name!r} contains NaN or inf")

    if card.family == "linear":
        _validate_linear(card)
    elif card.family == "tree":
        _validate_tree(card)
    else:
        _validate_torch_state(card)


def _validate_linear(card: ModelCard) -> None:
    arrays = card.arrays
    task = card.hyperparams.get("task")
    if task not in ("classifier", "regressor"):
        raise ModelCardError(
            "modelcard.json: hyperparams.task must be 'classifier' or 'regressor' for linear cards"
        )
    if "coef" not in arrays or "intercept" not in arrays:
        raise ModelCardError("arrays.npz: a linear card needs 'coef' and 'intercept'")
    coef = arrays["coef"]
    intercept = arrays["intercept"]
    _check_1d("intercept", intercept, "float")
    if coef.ndim != 2:
        raise ModelCardError(f"arrays.npz: 'coef' must be 2-D, got shape {coef.shape}")
    if coef.dtype.kind != "f":
        raise ModelCardError(f"arrays.npz: 'coef' must be a float array, got {coef.dtype}")
    if coef.shape[1] != card.n_features:
        raise ModelCardError(
            f"arrays.npz: 'coef' has {coef.shape[1]} columns but the schema has "
            f"{card.n_features} features"
        )
    if coef.shape[0] < 1 or intercept.shape[0] != coef.shape[0]:
        raise ModelCardError(
            f"arrays.npz: 'coef' rows ({coef.shape[0]}) must match 'intercept' length "
            f"({intercept.shape[0]})"
        )
    if task == "classifier":
        if "classes" not in arrays:
            raise ModelCardError("arrays.npz: a linear classifier card needs 'classes'")
        classes = arrays["classes"]
        _check_1d("classes", classes, "any")
        if classes.shape[0] < 2:
            raise ModelCardError("arrays.npz: 'classes' must have at least two entries")
        if coef.shape[0] not in (1, classes.shape[0]):
            raise ModelCardError(
                f"arrays.npz: 'coef' has {coef.shape[0]} rows but 'classes' has "
                f"{classes.shape[0]} entries"
            )
    elif "classes" in arrays:
        raise ModelCardError("arrays.npz: a regressor card must not carry 'classes'")
    elif coef.shape[0] != 1:
        raise ModelCardError("arrays.npz: v1 linear regression cards are single-output (1 row)")


def _validate_tree(card: ModelCard) -> None:
    arrays = card.arrays
    task = card.hyperparams.get("task")
    if task not in ("classifier", "regressor"):
        raise ModelCardError(
            "modelcard.json: hyperparams.task must be 'classifier' or 'regressor' for tree cards"
        )
    n_trees = card.hyperparams.get("n_trees", 1)
    if not isinstance(n_trees, int) or n_trees < 1:
        raise ModelCardError("modelcard.json: hyperparams.n_trees must be a positive integer")
    n_outputs = card.hyperparams.get("n_outputs", 1)
    if n_outputs != 1:
        raise ModelCardError(
            f"modelcard.json: hyperparams.n_outputs = {n_outputs!r}; v1 tree cards are "
            "single-output (n_outputs = 1)"
        )
    classes = arrays.get("classes")
    if task == "classifier":
        if classes is None:
            raise ModelCardError("arrays.npz: a tree classifier card needs 'classes'")
        _check_1d("classes", classes, "any")
        if classes.shape[0] < 2:
            raise ModelCardError("arrays.npz: 'classes' must have at least two entries")
    elif classes is not None:
        raise ModelCardError("arrays.npz: a regressor card must not carry 'classes'")

    expected = {f"tree.{index}.{suffix}" for index in range(n_trees) for suffix in _TREE_SUFFIXES}
    present = set(arrays)
    missing = sorted(expected - present)
    if missing:
        raise ModelCardError(f"arrays.npz: tree card is missing arrays {missing}")
    extra = sorted(present - expected - ({"classes"} if task == "classifier" else set()))
    if extra:
        raise ModelCardError(f"arrays.npz: unexpected arrays for a tree card: {extra}")

    for index in range(n_trees):
        prefix = f"tree.{index}."
        left = arrays[prefix + "children_left"]
        right = arrays[prefix + "children_right"]
        feature = arrays[prefix + "feature"]
        threshold = arrays[prefix + "threshold"]
        impurity = arrays[prefix + "impurity"]
        n_node_samples = arrays[prefix + "n_node_samples"]
        weighted = arrays[prefix + "weighted_n_node_samples"]
        value = arrays[prefix + "value"]
        for suffix, array, kind in (
            ("children_left", left, "int"),
            ("children_right", right, "int"),
            ("feature", feature, "int"),
            ("n_node_samples", n_node_samples, "int"),
            ("threshold", threshold, "float"),
            ("impurity", impurity, "float"),
            ("weighted_n_node_samples", weighted, "float"),
        ):
            _check_1d(prefix + suffix, array, kind)
        nodes = left.shape[0]
        if nodes < 1:
            raise ModelCardError(f"arrays.npz: {prefix}tree has zero nodes")
        for suffix, array in (
            ("children_right", right),
            ("feature", feature),
            ("threshold", threshold),
            ("impurity", impurity),
            ("n_node_samples", n_node_samples),
            ("weighted_n_node_samples", weighted),
        ):
            if array.shape[0] != nodes:
                raise ModelCardError(
                    f"arrays.npz: {prefix}{suffix} has {array.shape[0]} nodes, expected {nodes}"
                )
        for suffix, array in (("children_left", left), ("children_right", right)):
            if np.any((array < -1) | (array >= nodes)):
                raise ModelCardError(
                    f"arrays.npz: {prefix}{suffix} contains a child index outside [-1, {nodes})"
                )
        if np.any((feature < -2) | (feature >= card.n_features)):
            raise ModelCardError(
                f"arrays.npz: {prefix}feature contains an index outside [-2, {card.n_features})"
            )
        if nodes > 1 and left[0] < 0 and right[0] < 0:
            raise ModelCardError(f"arrays.npz: {prefix}tree has {nodes} nodes but no root split")
        if value.ndim != 3:
            raise ModelCardError(
                f"arrays.npz: {prefix}value must be 3-D (nodes, outputs, classes), "
                f"got shape {value.shape}"
            )
        if value.shape[0] != nodes or value.shape[1] != n_outputs:
            raise ModelCardError(
                f"arrays.npz: {prefix}value shape {value.shape} does not match "
                f"({nodes}, {n_outputs}, n_classes)"
            )
        if task == "classifier" and value.shape[2] < classes.shape[0]:
            raise ModelCardError(
                f"arrays.npz: {prefix}value has {value.shape[2]} classes, "
                f"expected {classes.shape[0]}"
            )


def _validate_torch_state(card: ModelCard) -> None:
    if "classes" in card.arrays:
        raise ModelCardError("arrays.npz: a torch_state card must not carry 'classes'")
    architecture = card.hyperparams.get("architecture")
    if not isinstance(architecture, list) or not architecture:
        raise ModelCardError(
            "modelcard.json: hyperparams.architecture must be a non-empty list for torch_state"
        )
    has_linear = False
    for index, layer in enumerate(architecture):
        if not isinstance(layer, dict):
            raise ModelCardError(
                f"modelcard.json: hyperparams.architecture[{index}] must be an object"
            )
        layer_type = layer.get("type")
        if layer_type == "Linear":
            for key in ("in_features", "out_features"):
                value = layer.get(key)
                if not isinstance(value, int) or value < 1:
                    raise ModelCardError(
                        f"modelcard.json: hyperparams.architecture[{index}].{key} must be a "
                        "positive integer"
                    )
            if not isinstance(layer.get("bias", True), bool):
                raise ModelCardError(
                    f"modelcard.json: hyperparams.architecture[{index}].bias must be a boolean"
                )
            has_linear = True
        elif layer_type == "ReLU":
            continue
        else:
            raise ModelCardError(
                f"modelcard.json: hyperparams.architecture[{index}].type = {layer_type!r} "
                "is not supported in torch_state v1 (Linear/ReLU only)"
            )
    if not has_linear:
        raise ModelCardError("modelcard.json: architecture has no Linear layer")


# --------------------------------------------------------------------- write
def _descriptor(array: np.ndarray) -> dict[str, Any]:
    return {"dtype": str(array.dtype), "shape": list(array.shape)}


def _write_zip(path: Path, members: dict[str, bytes], *, compress: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
        with zipfile.ZipFile(temporary, "w", compression=compression) as archive:
            for name in MEMBERS:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = compression
                archive.writestr(info, members[name])
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_model_card(path: str | Path, card: ModelCard) -> Path:
    """Validate and write ``card`` as a ``.modelcard`` archive at ``path``.

    Side of the FHE boundary: client / coordinator, plaintext.

    Returns:
        The written path.

    Raises:
        ModelCardError: When the card fails validation.
    """
    validate_model_card(card)
    buffer = io.BytesIO()
    np.savez(buffer, **{name: np.asarray(array) for name, array in card.arrays.items()})
    arrays_bytes = buffer.getvalue()
    modelcard = {
        "schema_version": card.schema_version,
        "family": card.family,
        "feature_names": list(card.feature_names),
        "dtypes": list(card.dtypes),
        "n_features": card.n_features,
        "hyperparams": _jsonable(card.hyperparams),
        "party_id": card.party_id,
        "created_at": card.created_at,
        "preprocessor_sha256": card.preprocessor_sha256,
        "arrays": {
            name: _descriptor(np.asarray(array)) for name, array in card.arrays.items()
        },
    }
    modelcard_bytes = json.dumps(modelcard, indent=2, sort_keys=True).encode("utf-8")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "files": [
            {
                "path": "modelcard.json",
                "bytes": len(modelcard_bytes),
                "sha256": hashlib.sha256(modelcard_bytes).hexdigest(),
            },
            {
                "path": "arrays.npz",
                "bytes": len(arrays_bytes),
                "sha256": hashlib.sha256(arrays_bytes).hexdigest(),
            },
        ],
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    target = Path(path)
    _write_zip(
        target,
        {
            "modelcard.json": modelcard_bytes,
            "arrays.npz": arrays_bytes,
            "manifest.json": manifest_bytes,
        },
    )
    return target


def model_card_sha256(path: str | Path) -> str:
    """SHA-256 of the ``.modelcard`` archive bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------- read
def _npy_header(blob: bytes, member: str) -> tuple[tuple[int, ...], np.dtype]:
    stream = io.BytesIO(blob)
    try:
        version = np.lib.format.read_magic(stream)
        shape, _fortran, dtype = np.lib.format._read_array_header(stream, version)
    except Exception as error:  # noqa: BLE001 - numpy raises several types
        raise ModelCardError(f"arrays.npz: {member!r} has a malformed .npy header") from error
    return tuple(int(size) for size in shape), np.dtype(dtype)


def _parse_card(
    modelcard_bytes: bytes, arrays_bytes: bytes, manifest_bytes: bytes, *, max_bytes: int
) -> ModelCard:
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ModelCardError(f"manifest.json: not valid JSON ({error})") from error
    if not isinstance(manifest, dict):
        raise ModelCardError("manifest.json: must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ModelCardError(
            f"manifest.json: schema_version must be {SCHEMA_VERSION!r}, "
            f"got {manifest.get('schema_version')!r}"
        )
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ModelCardError("manifest.json: files must be a non-empty list")
    entries: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(files):
        if not isinstance(entry, dict):
            raise ModelCardError(f"manifest.json: files[{index}] must be an object")
        path = entry.get("path")
        if path not in _MANIFESTED:
            raise ModelCardError(f"manifest.json: files[{index}].path = {path!r} is not allowed")
        if path in entries:
            raise ModelCardError(f"manifest.json: duplicate entry for {path!r}")
        size = entry.get("bytes")
        digest = entry.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ModelCardError(f"manifest.json: files[{index}].bytes must be a non-negative int")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ModelCardError(f"manifest.json: files[{index}].sha256 must be 64 hex chars")
        entries[path] = entry
    if set(entries) != set(_MANIFESTED):
        raise ModelCardError(
            f"manifest.json: files must list exactly {list(_MANIFESTED)}, got {sorted(entries)}"
        )
    payloads = {"modelcard.json": modelcard_bytes, "arrays.npz": arrays_bytes}
    for path in _MANIFESTED:
        entry = entries[path]
        actual = payloads[path]
        if len(actual) != entry["bytes"]:
            raise ModelCardError(
                f"manifest.json: {path} is {len(actual)} bytes, manifest says {entry['bytes']}"
            )
        if hashlib.sha256(actual).hexdigest() != entry["sha256"]:
            raise ModelCardError(f"manifest.json: sha256 mismatch for {path}")

    try:
        document = json.loads(modelcard_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ModelCardError(f"modelcard.json: not valid JSON ({error})") from error
    if not isinstance(document, dict):
        raise ModelCardError("modelcard.json: must be a JSON object")

    required = (
        "schema_version",
        "family",
        "feature_names",
        "dtypes",
        "hyperparams",
        "party_id",
        "created_at",
        "arrays",
    )
    for key in required:
        if key not in document:
            raise ModelCardError(f"modelcard.json: missing required field {key!r}")
    if document["schema_version"] != SCHEMA_VERSION:
        raise ModelCardError(
            f"modelcard.json: schema_version must be {SCHEMA_VERSION!r}, got "
            f"{document['schema_version']!r}"
        )
    descriptors = document["arrays"]
    if not isinstance(descriptors, dict) or not descriptors:
        raise ModelCardError("modelcard.json: arrays must be a non-empty object")
    declared_total = 0
    declared: dict[str, tuple[np.dtype, tuple[int, ...]]] = {}
    for name, descriptor in descriptors.items():
        _check_array_name(name)
        if not isinstance(descriptor, dict):
            raise ModelCardError(f"modelcard.json: arrays.{name} must be an object")
        dtype_text = descriptor.get("dtype")
        shape = descriptor.get("shape")
        if not isinstance(dtype_text, str):
            raise ModelCardError(f"modelcard.json: arrays.{name}.dtype must be a string")
        try:
            dtype = np.dtype(dtype_text)
        except (TypeError, ValueError) as error:
            raise ModelCardError(
                f"modelcard.json: arrays.{name}.dtype = {dtype_text!r} is not a dtype"
            ) from error
        if dtype.kind not in "iufb" or dtype.hasobject or dtype.fields is not None:
            raise ModelCardError(
                f"modelcard.json: arrays.{name}.dtype = {dtype_text!r} is not a plain "
                "numeric/bool dtype"
            )
        if not isinstance(shape, list) or any(
            not isinstance(size, int) or isinstance(size, bool) or size < 0 for size in shape
        ):
            raise ModelCardError(
                f"modelcard.json: arrays.{name}.shape must be a list of non-negative integers"
            )
        elements = 1
        for size in shape:
            elements *= size
        declared_total += elements * dtype.itemsize
        if declared_total > max_bytes:
            raise ModelCardError(
                f"modelcard.json: declared arrays exceed the {max_bytes}-byte limit "
                f"(refused at arrays.{name} before reading any array)"
            )
        declared[name] = (dtype, tuple(shape))

    try:
        archive = zipfile.ZipFile(io.BytesIO(arrays_bytes))
    except zipfile.BadZipFile as error:
        raise ModelCardError("arrays.npz: not a valid .npz archive") from error
    with archive:
        member_names = archive.namelist()
        expected_members = {f"{name}.npy" for name in declared}
        if len(member_names) != len(set(member_names)):
            raise ModelCardError("arrays.npz: duplicate member names")
        if set(member_names) != expected_members:
            raise ModelCardError(
                "arrays.npz: member list does not match the declared arrays "
                f"(expected {sorted(expected_members)}, got {sorted(member_names)})"
            )
        for name in declared:
            member = f"{name}.npy"
            with archive.open(member) as stream:
                header_blob = stream.read(4096)
            shape, dtype = _npy_header(header_blob, member)
            if dtype.hasobject or dtype.kind not in "iufb":
                raise ModelCardError(
                    f"arrays.npz: {member} has dtype {dtype}; object arrays (pickle) are refused"
                )
            declared_dtype, declared_shape = declared[name]
            if dtype != declared_dtype or shape != declared_shape:
                raise ModelCardError(
                    f"arrays.npz: {member} header is dtype={dtype}, shape={shape} but "
                    f"modelcard.json declared dtype={declared_dtype}, shape={declared_shape}"
                )
    try:
        with np.load(io.BytesIO(arrays_bytes), allow_pickle=False) as npz:
            arrays = {name: npz[name] for name in declared}
    except ModelCardError:
        raise
    except Exception as error:  # noqa: BLE001 - numpy raises several types
        raise ModelCardError(f"arrays.npz: could not be loaded without pickle ({error})") from error

    feature_names = document["feature_names"]
    if not isinstance(feature_names, list):
        raise ModelCardError("modelcard.json: feature_names must be a list")
    if document.get("n_features") != len(feature_names):
        raise ModelCardError(
            f"modelcard.json: n_features = {document.get('n_features')!r} but feature_names "
            f"has {len(feature_names)} entries"
        )
    card = ModelCard(
        family=document["family"],
        feature_names=document["feature_names"],
        dtypes=document["dtypes"],
        hyperparams=document["hyperparams"],
        arrays=arrays,
        party_id=document["party_id"],
        created_at=document["created_at"],
        preprocessor_sha256=document.get("preprocessor_sha256"),
        schema_version=document["schema_version"],
    )
    return card


def _read_zip_member(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > limit:
        raise ModelCardError(
            f"archive member {name!r} is {info.file_size} bytes; the limit is {limit}"
        )
    with archive.open(name) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ModelCardError(f"archive member {name!r} exceeds the {limit}-byte limit")
    return data


def load_model_card_bytes(data: bytes, *, max_bytes: int = DEFAULT_MAX_BYTES) -> ModelCard:
    """Validate and load a ``.modelcard`` archive held in memory.

    Side of the FHE boundary: client / coordinator, plaintext.

    Raises:
        ModelCardError: On any archive, manifest, schema or array violation.
    """
    if len(data) > max_bytes:
        raise ModelCardError(f"modelcard is {len(data)} bytes; the limit is {max_bytes}")
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise ModelCardError("not a valid ZIP archive") from error
    with archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ModelCardError("archive contains duplicate member names")
        for info in infos:
            name = info.filename
            if any(character in name for character in ("/", "\\", "\x00")):
                raise ModelCardError(f"archive member {name!r} contains a path separator")
            if name.startswith("..") or name in (".", ".."):
                raise ModelCardError(f"archive member {name!r} is a relative path component")
            if info.is_dir():
                raise ModelCardError(f"archive member {name!r} is a directory")
        extra = sorted(set(names) - set(MEMBERS))
        if extra:
            raise ModelCardError(
                f"archive members {extra} are not allowed; a .modelcard contains exactly "
                f"{list(MEMBERS)} (pickles/joblib are refused, never parsed)"
            )
        missing = sorted(set(MEMBERS) - set(names))
        if missing:
            raise ModelCardError(f"archive is missing members {missing}")
        total = sum(info.file_size for info in infos)
        if total > max_bytes:
            raise ModelCardError(
                f"archive expands to {total} bytes; the limit is {max_bytes}"
            )
        members = {name: _read_zip_member(archive, name, max_bytes) for name in MEMBERS}
    return _parse_card(
        members["modelcard.json"],
        members["arrays.npz"],
        members["manifest.json"],
        max_bytes=max_bytes,
    )


def load_model_card(path: str | Path, *, max_bytes: int = DEFAULT_MAX_BYTES) -> ModelCard:
    """Validate and load a ``.modelcard`` archive from disk.

    Side of the FHE boundary: client / coordinator, plaintext.

    Args:
        path: ``.modelcard`` file.
        max_bytes: Size cap for the archive and for the declared arrays.

    Raises:
        ModelCardError: On any archive, manifest, schema or array violation.
    """
    target = Path(path)
    if not target.is_file():
        raise ModelCardError(f"modelcard file does not exist: {target}")
    size = target.stat().st_size
    if size > max_bytes:
        raise ModelCardError(f"modelcard is {size} bytes; the limit is {max_bytes}")
    return load_model_card_bytes(target.read_bytes(), max_bytes=max_bytes)


def load_model_card_from_directory(
    directory: str | Path, *, max_bytes: int = DEFAULT_MAX_BYTES
) -> ModelCard:
    """Load a card from an unpacked ``modelcard.json`` + ``arrays.npz`` + ``manifest.json`` dir.

    Used by the control plane, which stores validated archives unpacked. The same manifest and
    array checks run as for the archive path.

    Raises:
        ModelCardError: On a missing file or any validation violation.
    """
    root = Path(directory)
    payloads: dict[str, bytes] = {}
    total = 0
    for name in _MANIFESTED:
        path = root / name
        if not path.is_file():
            raise ModelCardError(f"unpacked modelcard is missing {name}")
        data = path.read_bytes()
        total += len(data)
        if total > max_bytes:
            raise ModelCardError(f"unpacked modelcard exceeds the {max_bytes}-byte limit")
        payloads[name] = data
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ModelCardError("unpacked modelcard is missing manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    if len(manifest_bytes) > max_bytes:
        raise ModelCardError(f"manifest.json exceeds the {max_bytes}-byte limit")
    return _parse_card(
        payloads["modelcard.json"],
        payloads["arrays.npz"],
        manifest_bytes,
        max_bytes=max_bytes,
    )
