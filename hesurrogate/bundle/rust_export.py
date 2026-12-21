"""Rust / MLIR export of a compiled circuit (plan §2 Phase 7.1).

``concrete-python`` can serialise a compiled server **as MLIR** instead of as a
platform-specific shared library: ``fhe_circuit.server.save(path, via_mlir=True)`` writes a
zip holding ``circuit.mlir``, ``configuration.json``, ``client.specs.json``,
``composition_rules.json`` and ``is_simulated``. That artifact is the one the
``concrete_macro::from_concrete_python_export_zip!`` macro consumes to generate a Rust
server; the MLIR is re-compiled on the Rust side at build time.

Measured on this stack: **the bundle already carries such a zip.** ``FHEModelDev.save()``
defaults to ``via_mlir=True`` (concrete-ml 1.9.0, ``fhe_client_server.py:286``), so
``server.zip`` in every ``.hebundle`` has ``circuit.mlir`` rather than a ``.so``. The work
Phase 7.1 actually needs is therefore *not* re-saving the circuit: it is (a) proving which
of the two shapes a given ``server.zip`` has, and (b) turning it into a crate a Rust
engineer can open and build.

What is verified here and what is not
-------------------------------------
Verified in this checkout, on a real compiled circuit: the export is MLIR-based, its file
inventory and SHA-256s, the function name and per-function input/output shapes and
encodings lifted from ``client.specs.json``, and the generated crate's byte-determinism.

**Not** verified: that the crate compiles. This host has no Rust toolchain
(``cargo``/``rustc`` absent) and ``crates.io`` is unreachable from it, so the macro
expansion, the identifier naming of the macro's generated API (documented as beta) and the
``concrete``/``concrete-macro`` crate versions cannot be exercised. The generated
``README.md`` states this and the first ``cargo build`` is the real gate.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import zipfile
from pathlib import Path
from typing import Any

__all__ = [
    "RustExportError",
    "MLIR_EXPORT_FILES",
    "CONCRETE_RUST_CRATE_VERSION",
    "mlir_export_summary",
    "export_rust_crate",
    "verify_rust_export",
]

#: Files a ``via_mlir=True`` server zip must contain to be Rust-importable.
MLIR_EXPORT_FILES = (
    "circuit.mlir",
    "configuration.json",
    "client.specs.json",
    "composition_rules.json",
)

#: Rust crate versions the manual pairs with ``concrete-python`` 2.10.
#: (Concrete's Rust integration notes require ``>= 2.10.1-rc1`` and the *same* toolchain
#: family as the Python wheels; pin exactly, never a range.)
CONCRETE_RUST_CRATE_VERSION = "2.10.1-rc1"


class RustExportError(ValueError):
    """Raised when a ``server.zip`` cannot be exported for Rust."""


# --------------------------------------------------------------------------- inspection
def _resolve_server_zip(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_dir():
        candidate = candidate / "server.zip"
    if not candidate.is_file():
        raise RustExportError(f"no server.zip at {candidate}")
    return candidate


def _abstract_shape(spec: dict[str, Any]) -> list[int] | None:
    """The user-facing (batch, …) shape of one circuit input/output."""
    type_info = spec.get("typeInfo") or {}
    lwe = type_info.get("lweCiphertext") or {}
    dims = (lwe.get("abstractShape") or {}).get("dimensions")
    if dims is None:
        dims = (spec.get("rawInfo", {}).get("shape") or {}).get("dimensions")
    return None if dims is None else [int(d) for d in dims]


def _encoding_width(spec: dict[str, Any]) -> int | None:
    width = ((spec.get("typeInfo") or {}).get("lweCiphertext") or {}).get("encoding", {})
    value = (width or {}).get("integer", {}).get("width")
    return None if value is None else int(value)


def mlir_export_summary(server_zip: str | Path) -> dict[str, Any]:
    """Prove a ``server.zip`` is an MLIR export and describe it, JSON-safely.

    Args:
        server_zip: Path to ``server.zip`` or to a bundle directory containing one.

    Returns:
        ``{"portable": True, "mlir_sha256": …, "functions": [...], …}`` — the file
        inventory, the MLIR digest, the per-function input/output shapes and integer
        encodings, and the concrete versions recorded in the zip.

    Raises:
        RustExportError: When the zip is a native (``.so``) export. A native zip is bound
            to ``linux/amd64`` and can never be imported by the Rust macro; the error says
            so instead of letting the macro fail with a missing-file error.
    """
    archive = _resolve_server_zip(server_zip)
    with zipfile.ZipFile(archive) as zf:
        names = sorted(zf.namelist())
        missing = [name for name in MLIR_EXPORT_FILES if name not in names]
        if missing:
            hint = (
                " This zip has no circuit.mlir: it is a native export bound to "
                f"{platform.machine()}. concrete-ml's FHEModelDev.save() writes MLIR by "
                "default (via_mlir=True); a bundle built through HEModelBundle.save always does."
                if "circuit.mlir" in missing
                else ""
            )
            raise RustExportError(
                f"{archive} is not an MLIR export (missing {missing}).{hint}"
            )
        mlir = zf.read("circuit.mlir")
        specs = json.loads(zf.read("client.specs.json").decode("utf-8"))
        versions = (
            json.loads(zf.read("versions.json").decode("utf-8"))
            if "versions.json" in names
            else {}
        )
        is_simulated = (
            zf.read("is_simulated").decode("utf-8").strip() == "1"
            if "is_simulated" in names
            else None
        )
        configuration = json.loads(zf.read("configuration.json").decode("utf-8"))

    tfhers = specs.get("tfhers_specs") or {}
    tfhers_inputs = tfhers.get("input_types_per_func") or {}
    radix_typed = any(
        entry is not None for values in tfhers_inputs.values() for entry in (values or [])
    )
    functions: list[dict[str, Any]] = []
    for circuit in specs.get("circuits") or []:
        name = str(circuit.get("name", ""))
        functions.append(
            {
                "name": name,
                "inputs": [
                    {"shape": _abstract_shape(spec), "integer_width": _encoding_width(spec)}
                    for spec in circuit.get("inputs") or []
                ],
                "outputs": [
                    {"shape": _abstract_shape(spec), "integer_width": _encoding_width(spec)}
                    for spec in circuit.get("outputs") or []
                ],
            }
        )

    return {
        "server_zip": str(archive),
        "portable": True,
        "export": "mlir",
        "files": names,
        "bytes": archive.stat().st_size,
        "mlir_bytes": len(mlir),
        "mlir_sha256": hashlib.sha256(mlir).hexdigest(),
        "functions": functions,
        "is_simulated": is_simulated,
        # True for a radix-format circuit; the macro accepts it, but this stack cannot
        # execute one (see hesurrogate.adapters.tfhers).
        "tfhers": radix_typed,
        "versions": versions,
        "configuration_keys": sorted(configuration) if isinstance(configuration, dict) else [],
        # MLIR means the Rust side re-compiles: no shared library travels with the zip.
        "recompiles_at_load": True,
    }


# ---------------------------------------------------------------------------- crate
def _rust_ident(name: str) -> str:
    """A valid Rust module identifier for a concrete function name.

    Concrete names a compiled concrete-ml circuit ``_lambda__proxy``; the macro exposes
    its functions under some mapping of that name. The scaffold keeps the name verbatim
    when it is already a legal identifier and otherwise falls back to ``run`` with the
    original recorded in a comment, so a reader can match it after the first build.
    """
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "f_" + cleaned
    return cleaned


def _tensor_expr(shape: list[int] | None, width: int | None) -> str:
    shape = shape or [1]
    total = 1
    for dim in shape:
        total *= dim
    rust_type = "i64" if (width is None or width > 8) else "i8"
    dims = ", ".join(str(dim) for dim in shape)
    return f"Tensor::new(vec![0 as {rust_type}; {total}], vec![{dims}])"


def _cargo_toml(crate_name: str, concrete_version: str) -> str:
    return f"""[package]
name = "{crate_name}"
version = "0.1.0"
edition = "2021"

# The MLIR inside server.zip is re-compiled by concrete-macro at build time, so the Rust
# crates and the concrete-python wheel that produced the artifact must be the same
# toolchain family. Pin exactly; do not widen these to `^`.
[dependencies]
concrete = "={concrete_version}"
concrete-macro = "={concrete_version}"
"""


def _main_rs(summary: dict[str, Any]) -> str:
    """The generated ``src/main.rs``.

    Deliberately small: keygen, then one client/server stub pair per function, with the
    input tensor built from the artifact's *abstract* shape. Anything the macro names
    differently is a beta-API problem the reader resolves with ``cargo doc --open``; the
    file says so rather than inventing a wrapper API.
    """
    lines = [
        "// Generated by hesurrogate.bundle.rust_export — do not edit by hand.",
        "//",
        "// `from_concrete_python_export_zip!` unpacks server.zip, re-compiles its MLIR and",
        "// generates Rust client/server APIs for every function in the artifact. Its",
        "// identifier naming is documented as beta: if a generated name differs from the one",
        "// used below, `cargo doc --open` lists the real paths — the artifact, not this file,",
        "// is the source of truth.",
        "",
        "use concrete::common::Tensor;",
        "",
        "mod precompile {",
        "    use concrete_macro::from_concrete_python_export_zip;",
        '    from_concrete_python_export_zip!("server.zip");',
        "}",
        "",
        "fn main() {",
        "    let mut secret_csprng = concrete::common::SecretCsprng::new(0u128);",
        "    let mut encryption_csprng = concrete::common::EncryptionCsprng::new(0u128);",
        "    let keyset = precompile::new_keyset(",
        "        secret_csprng.pin_mut(),",
        "        encryption_csprng.pin_mut(),",
        "    );",
        "    let client_keyset = keyset.get_client();",
        "    let evaluation_keys = keyset.get_server();",
    ]
    for fn in summary["functions"]:
        name = fn["name"]
        lines.append("")
        lines.append(f"    // function {name!r}: inputs {fn['inputs']} outputs {fn['outputs']}")
        if not name.isidentifier():
            lines.append(
                f"    // {name!r} is not a legal Rust path segment; resolve the generated "
                "path with `cargo doc --open`."
            )
            continue
        stub = _rust_ident(name)
        first = (fn["inputs"] or [{"shape": [1], "integer_width": None}])[0]
        lines += [
            f"    let mut {stub}_client =",
            f"        precompile::client::{name}::ClientFunction::new("
            "&client_keyset, encryption_csprng);",
            f"    let input = {_tensor_expr(first['shape'], first['integer_width'])};",
            f"    let encrypted_input = {stub}_client.prepare_inputs(input);",
            f"    let mut {stub}_server = precompile::server::{name}::ServerFunction::new();",
            f"    let encrypted_output = {stub}_server.invoke(&evaluation_keys, encrypted_input);",
            f"    let decrypted_output = {stub}_client.process_outputs(encrypted_output);",
            '    println!("{decrypted_output:?}");',
        ]
    lines += ["}", ""]
    return "\n".join(lines)


def _readme(summary: dict[str, Any], crate_name: str, concrete_version: str) -> str:
    funcs = ", ".join(f"`{fn['name']}`" for fn in summary["functions"]) or "(none)"
    return f"""# {crate_name} — Rust server for a HESurrogate circuit

Generated from `server.zip` by `hesurrogate.bundle.rust_export`. The circuit is carried as
**MLIR**: `concrete-macro` re-compiles it when this crate is built, which is what makes the
artifact portable rather than bound to one host architecture.

## What is in here

| File | Role |
| :--- | :--- |
| `server.zip` | the exact MLIR export the bundle shipped (SHA-256 `{summary['mlir_sha256']}`) |
| `Cargo.toml` | `concrete = "={concrete_version}"`, `concrete-macro = "={concrete_version}"` |
| `src/main.rs` | keygen + client/server stubs for {funcs} |

Carried over from the Python artifact:

* functions: {funcs}
* concrete-python that produced it: {summary['versions'].get('concrete-python')}
* concrete-ml that produced it: {summary['versions'].get('concrete-ml')}
* simulated circuit: {summary['is_simulated']}
* TFHE-rs radix ciphertexts: {summary['tfhers']}

## Build

```bash
cargo build --release      # re-compiles the MLIR; needs rustc >= 1.70
cargo run --release
```

**This crate has not been compiled by HESurrogate.** The CI host that generated it has no
Rust toolchain and cannot reach `crates.io`, so the macro expansion, the generated
identifier names (documented as beta) and the crate-version pin are unverified. Treat the
first `cargo build` as the gate, and keep the pins exact: the MLIR is re-compiled by a
toolchain that must match the one that emitted it.

## What a successful `cargo build` would and would not prove

It would prove the artifact is a valid MLIR export and that a Rust process can carry
concrete keys, encrypt with `prepare_inputs`, evaluate with `ServerFunction::invoke` and
decrypt with `process_outputs`. It would **not** prove that the Rust evaluation agrees
bit-for-bit with the Python simulation — that needs a comparison run over a fixed input
set and at least two keygens, exactly like the Phase 3 release gate.
"""


def export_rust_crate(
    server_zip: str | Path,
    out_dir: str | Path,
    *,
    crate_name: str = "he_server",
    concrete_version: str = CONCRETE_RUST_CRATE_VERSION,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a buildable-shape Rust crate around an MLIR-exported ``server.zip``.

    Args:
        server_zip: ``server.zip`` path, or a bundle directory containing one.
        out_dir: Destination directory for the crate.
        crate_name: Cargo package name.
        concrete_version: Exact ``concrete``/``concrete-macro`` crate version.
        overwrite: Replace an existing destination directory.

    Returns:
        A JSON-safe provenance record: the crate name, the crate pins, the MLIR digest and
        the SHA-256 of every generated file (paths relative to ``out_dir``). The bundle
        stores this record in its manifest, so a Rust artifact can be verified like any
        other artifact.

    Raises:
        RustExportError: When ``server.zip`` is not an MLIR export, or the destination
            exists and ``overwrite`` is false.
    """
    archive = _resolve_server_zip(server_zip)
    summary = mlir_export_summary(archive)
    destination = Path(out_dir)
    if destination.exists():
        if not overwrite:
            raise RustExportError(
                f"{destination} already exists; pass overwrite=True to replace it"
            )
        shutil.rmtree(destination)
    (destination / "src").mkdir(parents=True)

    files: dict[str, str] = {
        "Cargo.toml": _cargo_toml(crate_name, concrete_version),
        "src/main.rs": _main_rs(summary),
        "README.md": _readme(summary, crate_name, concrete_version),
    }
    for name, text in files.items():
        (destination / name).write_text(text, encoding="utf-8")
    shutil.copyfile(archive, destination / "server.zip")

    recorded = {
        name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
        for name in sorted([*files, "server.zip"])
    }
    record: dict[str, Any] = {
        "crate_name": crate_name,
        "concrete_version": concrete_version,
        "export": "mlir",
        "server_zip_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "mlir_sha256": summary["mlir_sha256"],
        "functions": [fn["name"] for fn in summary["functions"]],
        "files": recorded,
        "compiled_by_hesurrogate": False,
        "known_gaps": [
            "the generated crate was never built in CI: no Rust toolchain and no crates.io "
            "access on the generating host, so macro expansion and identifier names are "
            "unverified (concrete-macro's API is beta)",
            "no comparison between a Rust evaluation and the Python simulation exists; "
            "that is a separate release gate over two keygens",
        ],
    }
    (destination / "rust_export.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    record["files"]["rust_export.json"] = hashlib.sha256(
        (destination / "rust_export.json").read_bytes()
    ).hexdigest()
    return record


def verify_rust_export(
    directory: str | Path, *, record: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Check a generated crate against the digests recorded with it.

    Args:
        directory: The crate directory (inside a bundle, ``<bundle>/rust``).
        record: The manifest's ``rust_export`` block; read from ``rust_export.json`` when
            omitted.

    Returns:
        ``{"verified": True, "files": [...]}``.

    Raises:
        RustExportError: On a missing file or a digest mismatch. A crate whose
            ``server.zip`` was swapped must never be shipped as the verified one.

    ``rust_export.json`` cannot contain its own digest, so when ``record`` is read from
    that file the record itself is outside the check. Pass the manifest's block (as
    :func:`verify_he_bundle` does) to cover it too — that is why the bundle stores the
    record in the manifest rather than trusting the crate's own sidecar.
    """
    crate = Path(directory)
    if record is None:
        sidecar = crate / "rust_export.json"
        if not sidecar.is_file():
            raise RustExportError(f"{crate} has no rust_export.json to verify against")
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []
    for name, expected in sorted((record.get("files") or {}).items()):
        target = crate / name
        if not target.is_file():
            raise RustExportError(f"rust export file missing: {name}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise RustExportError(
                f"rust export checksum mismatch for {name}: recorded {expected}, "
                f"file hashes to {actual}"
            )
        checks.append({"path": name, "sha256": actual, "bytes": target.stat().st_size})
    return {"verified": True, "path": str(crate), "files": checks}
