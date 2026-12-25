"""Rust / MLIR export tests (plan §2 Phase 7.1).

The load-bearing assertions: a bundle's ``server.zip`` really is an MLIR export (so the
Rust macro can consume it), a *native* zip is refused with an explanation instead of a
missing-file error inside the macro, the generated crate is byte-deterministic, and the
manifest's digests catch a crate whose files were swapped after the bundle was written.
"""

from __future__ import annotations

import hashlib
import json
import zipfile

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.bundle.he_bundle import (
    HEBundleIntegrityError,
    HEModelBundle,
    verify_he_bundle,
)
from hesurrogate.bundle.rust_export import (
    CONCRETE_RUST_CRATE_VERSION,
    CONCRETE_RUST_CXX_VERSION,
    MLIR_EXPORT_FILES,
    RustExportError,
    _main_rs,
    _rust_tensor_type,
    export_rust_crate,
    mlir_export_summary,
    verify_rust_export,
)
from hesurrogate.core.split import SplitFHEPipeline


def _compiled_pipeline():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.0, 1.0, (30, 4)), rng.normal(3.0, 1.0, (30, 4))])
    y = np.array([0] * 30 + [1] * 30)
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            (
                "estimator",
                get_fhe_estimator("DecisionTreeClassifier", n_bits=4, max_depth=2, random_state=0),
            ),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    return pipeline, X


@pytest.fixture(scope="module")
def rust_bundle(tmp_path_factory):
    """One bundle saved with ``rust_export=True`` (compiled once for the whole module)."""
    pipeline, _ = _compiled_pipeline()
    root = tmp_path_factory.mktemp("rust-export")
    bundle = HEModelBundle(pipeline=pipeline, task_name="toy-tree", metrics={"accuracy": 0.9})
    path = bundle.save(root / "toy-tree.hebundle", rust_export=True)
    return path


def test_bundle_server_zip_is_an_mlir_export(rust_bundle):
    """Measured: FHEModelDev.save() defaults to via_mlir=True, so bundles ship MLIR."""
    summary = mlir_export_summary(rust_bundle)
    assert summary["export"] == "mlir"
    assert summary["portable"] is True
    assert set(MLIR_EXPORT_FILES) <= set(summary["files"])
    assert summary["mlir_bytes"] > 0
    assert summary["recompiles_at_load"] is True
    assert summary["functions"], "an MLIR export must name at least one function"
    first = summary["functions"][0]
    assert first["name"]
    assert first["inputs"] and first["inputs"][0]["shape"] is not None
    assert first["outputs"]


def test_native_server_zip_is_refused(tmp_path):
    native = tmp_path / "native.zip"
    with zipfile.ZipFile(native, "w") as zf:
        zf.writestr("library.so", b"\x7fELF")
        zf.writestr("client.specs.json", "{}")
    with pytest.raises(RustExportError) as excinfo:
        mlir_export_summary(native)
    message = str(excinfo.value)
    assert "circuit.mlir" in message
    assert "via_mlir=True" in message


def test_generated_crate_is_complete(rust_bundle, tmp_path):
    record = export_rust_crate(rust_bundle, tmp_path / "crate", crate_name="toy_server")
    crate = tmp_path / "crate"
    for name in (
        "Cargo.toml",
        "build.rs",
        "src/main.rs",
        "README.md",
        "server.zip",
        "rust_export.json",
    ):
        assert (crate / name).is_file(), name

    cargo = (crate / "Cargo.toml").read_text()
    assert f'concrete = "={CONCRETE_RUST_CRATE_VERSION}"' in cargo
    assert f'concrete-macro = "={CONCRETE_RUST_CRATE_VERSION}"' in cargo
    assert f'cxx = "={CONCRETE_RUST_CXX_VERSION}"' in cargo
    assert 'build = "build.rs"' in cargo

    build_rs = (crate / "build.rs").read_text()
    assert "DEP_CONCRETE_BUILD_DIR" in build_rs
    assert "cargo:rustc-link-lib=dylib=omp" in build_rs

    main = (crate / "src/main.rs").read_text()
    assert 'concrete_macro::from_concrete_python_export_zip!("server.zip");' in main
    assert "use concrete::common::Tensor;" in main
    assert "precompile::new_keyset(" in main
    assert "keyset.get_client()" in main and "keyset.get_server()" in main
    # concrete-macro types the generated Tensor<T> from rawInfo.integerPrecision/isSigned.
    assert "Tensor::new(vec![0u64; " in main
    assert "precompile::client::" in main and "precompile::server::" in main
    assert ".prepare_inputs(" in main and ".invoke(&server_keyset, " in main
    assert ".process_outputs(" in main
    assert "dims {:?} values {:?}" in main

    readme = (crate / "README.md").read_text()
    assert "Nightly Rust" in readme
    assert "composition_rules.json" in readme
    assert "has not been compiled by HESurrogate" not in readme
    assert record["mlir_sha256"] in readme

    assert record["export"] == "mlir"
    assert record["cxx_version"] == CONCRETE_RUST_CXX_VERSION
    assert record["compiled_by_hesurrogate"] is False
    assert record["functions"], "the record must name the artifact's functions"
    assert set(record["files"]) == {
        "Cargo.toml",
        "README.md",
        "build.rs",
        "src/main.rs",
        "server.zip",
        "rust_export.json",
    }
    assert verify_rust_export(crate)["verified"] is True


def test_crate_copy_normalises_composition_rules_without_touching_the_bundle(
    rust_bundle, tmp_path
):
    """concrete-macro deserialises composition_rules.json as a list and panics on null."""
    with zipfile.ZipFile(rust_bundle / "server.zip") as zf:
        assert zf.read("composition_rules.json").strip() == b"null"
    record = export_rust_crate(rust_bundle, tmp_path / "crate", crate_name="toy")
    with zipfile.ZipFile(tmp_path / "crate" / "server.zip") as zf:
        assert zf.read("composition_rules.json").strip() == b"[]"
        # every other member is byte-identical to the bundle's artifact
        with zipfile.ZipFile(rust_bundle / "server.zip") as original:
            assert sorted(zf.namelist()) == sorted(original.namelist())
            for name in original.namelist():
                if name != "composition_rules.json":
                    assert zf.read(name) == original.read(name)
    assert record["source_server_zip_sha256"] != record["server_zip_sha256"]
    assert record["known_adaptations"] == [
        {
            "file": "composition_rules.json",
            "change": "null -> []",
            "reason": record["known_adaptations"][0]["reason"],
        }
    ]
    assert "null -> []" in (tmp_path / "crate" / "README.md").read_text()


def test_main_rs_uses_bare_values_for_single_ports_and_tuples_for_many():
    single = _main_rs(
        {
            "functions": [
                {
                    "name": "one",
                    "inputs": [
                        {"shape": [1, 2], "integer_precision": 64, "signed": False},
                    ],
                    "outputs": [
                        {"shape": [1, 3, 1], "integer_precision": 64, "signed": False},
                    ],
                }
            ]
        }
    )
    assert "let encrypted_input_0 = client_0.prepare_inputs(input_0_0);" in single
    assert "let encrypted_output_0 = server_0.invoke(&server_keyset, encrypted_input_0);" in single
    assert "let result_0 = client_0.process_outputs(encrypted_output_0);" in single
    assert "vec![0u64; 2]" in single
    assert "result_0.0" not in single

    several = _main_rs(
        {
            "functions": [
                {
                    "name": "two",
                    "inputs": [
                        {"shape": [1, 2], "integer_precision": 8, "signed": True},
                        {"shape": [1, 3], "integer_precision": 32, "signed": False},
                    ],
                    "outputs": [
                        {"shape": [1], "integer_precision": 16, "signed": True},
                        {"shape": [1], "integer_precision": 64, "signed": True},
                    ],
                }
            ]
        }
    )
    assert "let (encrypted_input_0_0, encrypted_input_0_1)" in several
    assert "server_0.invoke(&server_keyset, encrypted_input_0_0, encrypted_input_0_1)" in several
    assert "let (encrypted_output_0_0, encrypted_output_0_1)" in several
    assert "client_0.process_outputs(encrypted_output_0_0, encrypted_output_0_1)" in several
    assert "vec![0i8; 2]" in several and "vec![0u32; 3]" in several
    assert "two[0]" in several and "two[1]" in several


def test_rust_tensor_type_refuses_a_precision_concrete_macro_cannot_generate():
    assert _rust_tensor_type(
        {"integer_precision": 16, "signed": False}, "f", "input", 0
    ) == "u16"
    with pytest.raises(RustExportError, match="integerPrecision=12"):
        _rust_tensor_type({"integer_precision": 12, "signed": False}, "f", "input", 0)


def test_generation_is_deterministic(rust_bundle, tmp_path):
    first = export_rust_crate(rust_bundle, tmp_path / "a", crate_name="toy")
    second = export_rust_crate(rust_bundle, tmp_path / "b", crate_name="toy")
    assert first["files"] == second["files"]
    for name in ("Cargo.toml", "src/main.rs", "README.md"):
        digest = hashlib.sha256((tmp_path / "a" / name).read_bytes()).hexdigest()
        assert digest == first["files"][name]


def test_overwrite_is_the_callers_decision(rust_bundle, tmp_path):
    target = tmp_path / "crate"
    export_rust_crate(rust_bundle, target, crate_name="toy")
    with pytest.raises(RustExportError):
        export_rust_crate(rust_bundle, target, crate_name="toy")
    export_rust_crate(rust_bundle, target, crate_name="toy", overwrite=True)


def test_verify_detects_a_tampered_crate(rust_bundle, tmp_path):
    crate = tmp_path / "crate"
    export_rust_crate(rust_bundle, crate, crate_name="toy")
    (crate / "src" / "main.rs").write_text("// tampered\n")
    with pytest.raises(RustExportError, match="checksum mismatch"):
        verify_rust_export(crate)


def test_manifest_records_the_rust_export_and_its_gap(rust_bundle):
    payload = json.loads(
        next(rust_bundle.glob("*manifest.json")).read_text(encoding="utf-8")
    )
    block = payload["configuration"]["fhe"]["rust_export"]
    assert block["crate_name"] == "toy-tree"
    assert block["crate_name"].count("-") == 1  # hyphens are legal in a Cargo package name
    assert block["compiled_by_hesurrogate"] is False
    assert block["known_gaps"] and "does not build" in block["known_gaps"][0]
    assert any("Rust crate" in gap for gap in payload["known_gaps"])
    # The bundle's own verifier checks the crate, not just the four top-level artifacts.
    verdict = verify_he_bundle(rust_bundle)
    assert verdict["verified"] is True
    assert {entry["path"] for entry in verdict["rust_export"]} == set(block["files"])


def test_verify_he_bundle_catches_a_swapped_crate_file(rust_bundle):
    crate = rust_bundle / "rust"
    main = crate / "src" / "main.rs"
    original = main.read_text()
    try:
        main.write_text(original + "// injected\n")
        with pytest.raises(HEBundleIntegrityError, match="rust export"):
            verify_he_bundle(rust_bundle)
    finally:
        main.write_text(original)
    assert verify_he_bundle(rust_bundle)["verified"] is True


def test_bundle_without_rust_export_records_nothing(tmp_path):
    pipeline, _ = _compiled_pipeline()
    bundle = HEModelBundle(pipeline=pipeline, task_name="plain")
    path = bundle.save(tmp_path / "plain.hebundle")
    payload = json.loads(next(path.glob("*manifest.json")).read_text(encoding="utf-8"))
    assert "rust_export" not in payload["configuration"]["fhe"]
    assert not (path / "rust").exists()
    assert verify_he_bundle(path)["rust_export"] == []
