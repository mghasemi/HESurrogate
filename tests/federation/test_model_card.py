"""F1.1/F1.4: the ``.modelcard`` format — round trip, strict validation and safety refusals."""

from __future__ import annotations

import hashlib
import io
import json
import pickle  # noqa: S403 - used to craft hostile archives the loader must refuse
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hesurrogate.federation import (
    SCHEMA_VERSION,
    ModelCard,
    ModelCardError,
    load_model_card,
    load_model_card_bytes,
    load_model_card_from_directory,
    model_card_sha256,
    save_model_card,
)


def _linear_card(**overrides) -> ModelCard:
    arrays = {
        "coef": np.array([[0.5, -1.25]]),
        "intercept": np.array([0.1]),
        "classes": np.array([0, 1]),
    }
    fields = {
        "family": "linear",
        "feature_names": ["a", "b"],
        "dtypes": ["float64", "float64"],
        "hyperparams": {"task": "classifier", "estimator": "LogisticRegression"},
        "arrays": arrays,
        "party_id": "party-a",
        "created_at": "2026-12-23T00:00:00+00:00",
        "preprocessor_sha256": "a" * 64,
    }
    fields.update(overrides)
    return ModelCard(**fields)


def _parts(card: ModelCard, tmp_path: Path) -> dict[str, bytes]:
    path = save_model_card(tmp_path / "card.modelcard", card)
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _repack(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _with_doc(parts: dict[str, bytes], mutate) -> dict[str, bytes]:
    document = json.loads(parts["modelcard.json"].decode("utf-8"))
    mutate(document)
    doc_bytes = json.dumps(document).encode("utf-8")
    manifest = json.loads(parts["manifest.json"].decode("utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == "modelcard.json":
            entry["bytes"] = len(doc_bytes)
            entry["sha256"] = hashlib.sha256(doc_bytes).hexdigest()
    updated = dict(parts)
    updated["modelcard.json"] = doc_bytes
    updated["manifest.json"] = json.dumps(manifest).encode("utf-8")
    return updated


def _with_arrays(parts: dict[str, bytes], arrays_bytes: bytes) -> dict[str, bytes]:
    manifest = json.loads(parts["manifest.json"].decode("utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == "arrays.npz":
            entry["bytes"] = len(arrays_bytes)
            entry["sha256"] = hashlib.sha256(arrays_bytes).hexdigest()
    updated = dict(parts)
    updated["arrays.npz"] = arrays_bytes
    updated["manifest.json"] = json.dumps(manifest).encode("utf-8")
    return updated


def test_round_trip_preserves_metadata_arrays_and_sha(tmp_path):
    card = _linear_card()
    path = save_model_card(tmp_path / "party-a.modelcard", card)
    loaded = load_model_card(path)

    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.family == "linear"
    assert loaded.feature_names == ["a", "b"]
    assert loaded.dtypes == ["float64", "float64"]
    assert loaded.hyperparams == card.hyperparams
    assert loaded.party_id == "party-a"
    assert loaded.preprocessor_sha256 == "a" * 64
    assert loaded.n_features == 2
    for name, array in card.arrays.items():
        np.testing.assert_array_equal(loaded.arrays[name], array)

    summary = loaded.describe()
    assert summary["arrays"]["coef"] == {"dtype": "float64", "shape": [1, 2]}
    assert json.dumps(summary)  # JSON-safe
    assert model_card_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_save_refuses_an_invalid_card_and_writes_nothing(tmp_path):
    with pytest.raises(ModelCardError, match="feature_names must be unique"):
        _linear_card(feature_names=["a", "a"])
    target = tmp_path / "never.modelcard"
    card = _linear_card()
    card.party_id = "changed-after-validation"
    card.schema_version = "9"
    with pytest.raises(ModelCardError, match="schema_version"):
        save_model_card(target, card)
    assert not target.exists()


def test_unknown_schema_version_and_missing_field_name_the_field(tmp_path):
    parts = _parts(_linear_card(), tmp_path)

    bad_version = _with_doc(parts, lambda doc: doc.update(schema_version="2"))
    with pytest.raises(ModelCardError, match=r"modelcard\.json: schema_version must be '1'"):
        load_model_card_bytes(_repack(tmp_path / "v2.modelcard", bad_version).read_bytes())

    missing = _with_doc(parts, lambda doc: doc.pop("family"))
    with pytest.raises(ModelCardError, match="missing required field 'family'"):
        load_model_card_bytes(_repack(tmp_path / "missing.modelcard", missing).read_bytes())

    malformed = dict(parts)
    malformed["modelcard.json"] = b"{not json"
    manifest = json.loads(parts["manifest.json"].decode("utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == "modelcard.json":
            entry["bytes"] = len(b"{not json")
            entry["sha256"] = hashlib.sha256(b"{not json").hexdigest()
    malformed["manifest.json"] = json.dumps(manifest).encode("utf-8")
    with pytest.raises(ModelCardError, match=r"modelcard\.json: not valid JSON"):
        load_model_card_bytes(_repack(tmp_path / "malformed.modelcard", malformed).read_bytes())


def test_pickle_member_is_refused_by_name(tmp_path):
    parts = _parts(_linear_card(), tmp_path)
    parts["model.pkl"] = pickle.dumps({"not": "a model"})  # noqa: S301
    path = _repack(tmp_path / "with-pkl.modelcard", parts)
    with pytest.raises(ModelCardError, match="not allowed"):
        load_model_card(path)


def test_zip_slip_member_is_refused(tmp_path):
    parts = _parts(_linear_card(), tmp_path)
    parts["../evil"] = b"x"
    path = _repack(tmp_path / "zip-slip.modelcard", parts)
    with pytest.raises(ModelCardError, match="path separator|relative path"):
        load_model_card(path)


def test_an_object_array_npz_is_refused(tmp_path):
    parts = _parts(_linear_card(), tmp_path)
    buffer = io.BytesIO()
    np.savez(buffer, coef=np.array([{"a": 1}], dtype=object), intercept=np.array([0.1]),
             classes=np.array([0, 1]))
    hostile = _with_arrays(parts, buffer.getvalue())
    path = _repack(tmp_path / "object-array.modelcard", hostile)
    with pytest.raises(ModelCardError, match="object arrays.*refused|plain numeric"):
        load_model_card(path)


def test_declared_huge_shape_is_refused_before_any_array_is_read(tmp_path):
    parts = _parts(_linear_card(), tmp_path)
    target = _with_doc(
        parts,
        lambda doc: doc["arrays"]["coef"].update(shape=[10**9, 10**9], dtype="float64"),
    )
    path = _repack(tmp_path / "huge.modelcard", target)
    with pytest.raises(ModelCardError, match="declared arrays exceed"):
        load_model_card(path)


def test_header_must_match_the_declared_dtype_and_shape(tmp_path):
    parts = _parts(_linear_card(), tmp_path)
    target = _with_doc(parts, lambda doc: doc["arrays"]["coef"].update(dtype="float32"))
    path = _repack(tmp_path / "dtype-mismatch.modelcard", target)
    with pytest.raises(ModelCardError, match="header is dtype=float64"):
        load_model_card(path)


def test_manifest_hash_mismatch_is_refused(tmp_path):
    parts = _parts(_linear_card(), tmp_path)
    blob = bytearray(parts["arrays.npz"])
    blob[-1] ^= 0xFF
    parts["arrays.npz"] = bytes(blob)
    path = _repack(tmp_path / "tampered.modelcard", parts)
    with pytest.raises(ModelCardError, match="sha256 mismatch for arrays.npz"):
        load_model_card(path)


def test_missing_member_and_oversized_archive_are_refused(tmp_path):
    parts = _parts(_linear_card(), tmp_path)
    parts.pop("manifest.json")
    path = _repack(tmp_path / "no-manifest.modelcard", parts)
    with pytest.raises(ModelCardError, match="missing members"):
        load_model_card(path)

    valid = save_model_card(tmp_path / "valid.modelcard", _linear_card())
    size = valid.stat().st_size
    with pytest.raises(ModelCardError, match="the limit is"):
        load_model_card(valid, max_bytes=size - 1)


def test_nan_values_and_invalid_family_arrays_are_refused():
    with pytest.raises(ModelCardError, match="NaN or inf"):
        ModelCard(
            family="linear",
            feature_names=["a", "b"],
            dtypes=["float64", "float64"],
            hyperparams={"task": "classifier"},
            arrays={
                "coef": np.array([[np.nan, 0.0]]),
                "intercept": np.array([0.0]),
                "classes": np.array([0, 1]),
            },
            party_id="p",
        )
    with pytest.raises(ModelCardError, match="must be 'classifier' or 'regressor'"):
        _linear_card(hyperparams={"estimator": "LogisticRegression"})
    with pytest.raises(ModelCardError, match="must not carry 'classes'"):
        ModelCard(
            family="linear",
            feature_names=["a", "b"],
            dtypes=["float64", "float64"],
            hyperparams={"task": "regressor"},
            arrays={
                "coef": np.array([[0.5, 1.0]]),
                "intercept": np.array([0.5]),
                "classes": np.array([0]),
            },
            party_id="p",
        )
    with pytest.raises(ModelCardError, match="invalid|not a dtype|64 lowercase hex"):
        _linear_card(preprocessor_sha256="ABC")
    with pytest.raises(ModelCardError, match="tree card is missing arrays"):
        ModelCard(
            family="tree",
            feature_names=["a"],
            dtypes=["float64"],
            hyperparams={"task": "classifier", "n_trees": 1, "n_outputs": 1},
            arrays={"classes": np.array([0, 1])},
            party_id="p",
        )


def test_directory_load_matches_archive_load(tmp_path):
    card = _linear_card()
    path = save_model_card(tmp_path / "card.modelcard", card)
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    with zipfile.ZipFile(path) as archive:
        archive.extractall(unpacked)
    loaded = load_model_card_from_directory(unpacked)
    np.testing.assert_array_equal(loaded.arrays["coef"], card.arrays["coef"])
    (unpacked / "manifest.json").unlink()
    with pytest.raises(ModelCardError, match="missing manifest.json"):
        load_model_card_from_directory(unpacked)


def test_importing_federation_does_not_import_concrete_or_torch():
    code = (
        "import sys, hesurrogate.federation; "
        "assert 'concrete' not in sys.modules, 'concrete imported'; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
