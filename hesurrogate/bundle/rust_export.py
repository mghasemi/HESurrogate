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

The crate shape was also **built and executed** by the maintainer with a Rust toolchain
(see ``docs/guides/interoperability.md`` for the measured run and the exact requirements):

* ``concrete``/``concrete-macro`` 2.10.1-rc1 use ``#![feature(file_lock)]``, so the build
  needs nightly Rust or ``RUSTC_BOOTSTRAP=1`` — a plain stable rustc rejects it (E0554);
* the generated ``Cargo.toml`` pins ``cxx`` exactly, because the prebuilt
  ``libConcreteRust.so`` exports un-hashed cxxbridge symbols while newer cxx crates
  prefix them with a bridge hash and the proc macro then fails to load;
* ``libConcreteRust.so`` is downloaded by concrete's build script; it needs OpenSSL
  headers (``curl`` -> ``openssl-sys``) and the crate's ``build.rs`` links the OpenMP
  runtime (``-lomp``) plus an rpath, reading concrete's ``DEP_CONCRETE_BUILD_DIR``;
* ``server.zip`` is copied into the crate with ``composition_rules.json`` normalised from
  ``null`` to ``[]`` (concrete-macro deserialises it as a list and panics on ``null``);
  both digests are recorded.

Regenerating a crate does **not** compile it: ``cargo build`` in the consumer's
environment is still the gate, and the generated README says what was and was not verified.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

__all__ = [
    "RustExportError",
    "MLIR_EXPORT_FILES",
    "CONCRETE_RUST_CRATE_VERSION",
    "CONCRETE_RUST_CXX_VERSION",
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

#: ``cxx`` version to pin in the generated ``Cargo.toml``.
#: Measured: ``concrete 2.10.1-rc1``'s ``libConcreteRust.so`` exports un-hashed
#: ``concrete_rust$cxxbridge1$CompilationOptions$set_p_error``-style symbols, while
#: newer cxx releases (1.0.2xx) prefix every symbol with a bridge hash
#: (``concrete_rust$cxxbridge1$206$...``). The proc-macro dylib then fails to load
#: (``can't find crate for concrete_macro``) or the final link fails. ``1.0.156`` is
#: what ``concrete-macro 2.10.1-rc1``'s own ``Cargo.lock`` uses.
CONCRETE_RUST_CXX_VERSION = "1.0.156"

#: Element types concrete-macro generates for ``Tensor<T>``, keyed by
#: ``(rawInfo.integerPrecision, rawInfo.isSigned)`` (see its ``generation.rs``).
_RUST_TENSOR_TYPES = {
    (8, True): "i8",
    (8, False): "u8",
    (16, True): "i16",
    (16, False): "u16",
    (32, True): "i32",
    (32, False): "u32",
    (64, True): "i64",
    (64, False): "u64",
}

_RUST_KEYWORDS = frozenset(
    {
        "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false",
        "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut",
        "pub", "ref", "return", "self", "Self", "static", "struct", "super", "trait",
        "true", "type", "unsafe", "use", "where", "while", "async", "await", "dyn",
    }
)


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


def _port_summary(spec: dict[str, Any]) -> dict[str, Any]:
    """One circuit input/output summary, including the fields concrete-macro types from.

    ``concrete-macro`` picks the generated ``Tensor<T>`` element type from
    ``rawInfo.integerPrecision`` / ``rawInfo.isSigned`` (8/16/32/64 bits, signed or not),
    *not* from the quantisation width in ``typeInfo``. Those two fields are what the
    generated ``main.rs`` must use, so they travel in the summary.
    """
    raw = spec.get("rawInfo") or {}
    precision = raw.get("integerPrecision")
    signed = raw.get("isSigned")
    return {
        "shape": _abstract_shape(spec),
        "integer_width": _encoding_width(spec),
        "integer_precision": None if precision is None else int(precision),
        "signed": None if signed is None else bool(signed),
    }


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
                "inputs": [_port_summary(spec) for spec in circuit.get("inputs") or []],
                "outputs": [_port_summary(spec) for spec in circuit.get("outputs") or []],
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
    its functions under the same name (``format_ident!`` in ``generation.rs``), so the
    name is used verbatim when it is already a legal Rust identifier. Rust keywords and
    non-identifier names cannot be addressed by path and are reported instead.
    """
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "f_" + cleaned
    return cleaned


def _is_rust_ident(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)) and name not in _RUST_KEYWORDS


def _rust_tensor_type(
    port: dict[str, Any], function: str, direction: str, index: int
) -> str:
    """The ``Tensor<T>`` element type concrete-macro generates for one circuit port.

    ``concrete-macro`` matches ``(rawInfo.integerPrecision, rawInfo.isSigned)`` over
    ``i8/u8/i16/u16/i32/u32/i64/u64`` and panics (``unreachable!``) for anything else, so
    a port outside that set is refused here with a clear message instead of failing inside
    the proc macro.
    """
    key = (port.get("integer_precision"), bool(port.get("signed")))
    if key not in _RUST_TENSOR_TYPES:
        raise RustExportError(
            f"function {function!r} {direction} {index} has integerPrecision="
            f"{port.get('integer_precision')!r}, isSigned={port.get('signed')!r}; "
            "concrete-macro only generates Tensor<..> types for 8/16/32/64-bit integer "
            "ports (8/16/32/64, signed or unsigned)"
        )
    return _RUST_TENSOR_TYPES[key]


def _tensor_expr(shape: list[int] | None, rust_type: str) -> str:
    dims_shape = [max(int(dim), 1) for dim in (shape or [1])]
    total = 1
    for dim in dims_shape:
        total *= dim
    dims = ", ".join(str(dim) for dim in dims_shape)
    return f"Tensor::new(vec![0{rust_type}; {total}], vec![{dims}])"


def _cargo_toml(crate_name: str, concrete_version: str, cxx_version: str) -> str:
    return f"""[package]
name = "{crate_name}"
version = "0.1.0"
edition = "2021"
build = "build.rs"

# The MLIR inside server.zip is re-compiled by concrete-macro at build time, so the Rust
# crates and the concrete-python wheel that produced the artifact must be the same
# toolchain family. Pin exactly; do not widen these to `^`.
[dependencies]
concrete = "={concrete_version}"
concrete-macro = "={concrete_version}"
# Measured: the prebuilt libConcreteRust.so of {concrete_version} exports un-hashed
# cxxbridge symbols, while newer cxx crates prefix them with a bridge hash and the
# proc-macro dylib then fails to load ("can't find crate for concrete_macro").
# {cxx_version} is what concrete-macro {concrete_version}'s own lockfile uses.
cxx = "={cxx_version}"
"""


def _build_rs() -> str:
    return """// Generated by hesurrogate.bundle.rust_export — do not edit by hand.
//
// Links the OpenMP runtime the compiled circuit needs and makes concrete's downloaded
// binaries findable at run time. `concrete` declares `links = "concrete"` and exports its
// artifact directory as cargo metadata `build_dir`; cargo passes that to this build script
// as DEP_CONCRETE_BUILD_DIR.

fn main() {
    let dir = std::env::var("DEP_CONCRETE_BUILD_DIR").unwrap_or_else(|_| {
        panic!(
            concat!(
                "DEP_CONCRETE_BUILD_DIR is not set: is `concrete` a direct dependency ",
                "built by cargo? Try `cargo clean -p concrete && cargo build`."
            )
        )
    });
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=omp");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    println!("cargo:rerun-if-env-changed=DEP_CONCRETE_BUILD_DIR");
}
"""


def _main_rs(summary: dict[str, Any]) -> str:
    """The generated ``src/main.rs``.

    Key generation, then one client/server call pair per function with the input tensors
    built from the artifact's *abstract* shapes and the element types concrete-macro
    derives from ``rawInfo``. The generated API is concrete-macro's beta API; the arity
    rule below mirrors its ``generation.rs``: a single input/output is a bare value, two
    or more are a tuple, and ``process_outputs`` always takes one argument per output.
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
        "    concrete_macro::from_concrete_python_export_zip!(\"server.zip\");",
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
        "    let server_keyset = keyset.get_server();",
    ]
    for index, fn in enumerate(summary["functions"]):
        name = str(fn["name"])
        inputs = fn.get("inputs") or []
        outputs = fn.get("outputs") or []
        lines.append("")
        lines.append(
            f"    // function `{name}`: {len(inputs)} input(s), {len(outputs)} output(s)"
        )
        if not _is_rust_ident(name):
            lines.append(
                f"    // `{name}` is not a legal Rust path segment; resolve the generated "
                "path with `cargo doc --open`."
            )
            continue
        if not inputs or not outputs:
            raise RustExportError(
                f"function {name!r} has {len(inputs)} input(s) and {len(outputs)} "
                "output(s); the generated example handles circuits with at least one "
                "input and one output"
            )
        client = f"client_{index}"
        server = f"server_{index}"
        lines += [
            f"    let encryption_csprng_{index} =",
            "        concrete::common::EncryptionCsprng::new(0u128);",
            f"    let mut {client} =",
            f"        precompile::client::{name}::ClientFunction::new("
            f"&client_keyset, encryption_csprng_{index});",
        ]
        arg_names: list[str] = []
        for port_index, port in enumerate(inputs):
            rust_type = _rust_tensor_type(port, name, "input", port_index)
            argument = f"input_{index}_{port_index}"
            lines.append(f"    let {argument} = {_tensor_expr(port.get('shape'), rust_type)};")
            arg_names.append(argument)
        lines.append(f"    let mut {server} = precompile::server::{name}::ServerFunction::new();")
        if len(arg_names) == 1:
            lines.append(
                f"    let encrypted_input_{index} = {client}.prepare_inputs({arg_names[0]});"
            )
            invoke_args = [f"encrypted_input_{index}"]
        else:
            closers = ", ".join(f"encrypted_input_{index}_{j}" for j in range(len(arg_names)))
            lines.append(
                f"    let ({closers}) = {client}.prepare_inputs({', '.join(arg_names)});"
            )
            invoke_args = [f"encrypted_input_{index}_{j}" for j in range(len(arg_names))]
        encrypted_outputs = [
            f"encrypted_output_{index}_{j}" if len(outputs) > 1 else f"encrypted_output_{index}"
            for j in range(len(outputs))
        ]
        invoke_call = (
            f"    let {'(' if len(outputs) > 1 else ''}"
            f"{', '.join(encrypted_outputs)}{')' if len(outputs) > 1 else ''} = "
            f"{server}.invoke(&server_keyset, {', '.join(invoke_args)});"
        )
        lines.append(invoke_call)
        result_name = f"result_{index}"
        if len(outputs) == 1:
            lines.append(
                f"    let {result_name} = {client}.process_outputs({encrypted_outputs[0]});"
            )
            lines.append(
                f'    println!("{name}: dims {{:?}} values {{:?}}", '
                f"{result_name}.dimensions(), {result_name}.values());"
            )
        else:
            lines.append(
                f"    let {result_name} = {client}.process_outputs("
                f"{', '.join(encrypted_outputs)});"
            )
            for output_index in range(len(outputs)):
                lines.append(
                    f'    println!("{name}[{output_index}]: dims {{:?}} values {{:?}}", '
                    f"{result_name}.{output_index}.dimensions(), "
                    f"{result_name}.{output_index}.values());"
                )
    lines += ["}", ""]
    return "\n".join(lines)


def _readme(
    summary: dict[str, Any],
    crate_name: str,
    concrete_version: str,
    cxx_version: str,
    source_sha: str,
    copy_sha: str,
    adaptations: list[dict[str, str]],
) -> str:
    funcs = ", ".join(f"`{fn['name']}`" for fn in summary["functions"]) or "(none)"
    adaptation_lines = [
        f"- `{item['file']}`: {item['change']} — {item['reason']}" for item in adaptations
    ]
    adaptation_text = (
        "\n".join(adaptation_lines)
        or "- (none: the copied `server.zip` is byte-identical to the bundle's artifact)"
    )
    return f"""# {crate_name} — Rust server for a HESurrogate circuit

Generated from `server.zip` by `hesurrogate.bundle.rust_export`. The circuit is carried as
**MLIR**: `concrete-macro` re-compiles it when this crate is built, which is what makes the
artifact portable rather than bound to one host architecture.

## What is in here

| File | Role |
| :--- | :--- |
| `server.zip` | MLIR export copied from the bundle (SHA-256 `{copy_sha}`) |
| `Cargo.toml` | `concrete`/`concrete-macro` `={concrete_version}`, `cxx = "={cxx_version}"` |
| `build.rs` | OpenMP link + rpath to concrete's downloaded binaries |
| `src/main.rs` | keygen + client/server call pair per function for {funcs} |
| `rust_export.json` | digests and provenance |

Carried over from the Python artifact:

* functions: {funcs}
* concrete-python that produced it: {summary['versions'].get('concrete-python')}
* concrete-ml that produced it: {summary['versions'].get('concrete-ml')}
* simulated circuit: {summary['is_simulated']}
* TFHE-rs radix ciphertexts: {summary['tfhers']}
* `circuit.mlir` SHA-256: `{summary['mlir_sha256']}`
* bundle artifact `server.zip` SHA-256: `{source_sha}`

## Build

```bash
cargo build --release
cargo run --release
```

Measured requirements for this crate shape (`concrete = "={concrete_version}"`, linux/x86_64):

* **Nightly Rust** (or `RUSTC_BOOTSTRAP=1` on stable): `concrete` and `concrete-macro`
  {concrete_version} use `#![feature(file_lock)]`; stable rustc rejects it with E0554
  (`rustup toolchain install nightly`, then `cargo +nightly build`).
* **OpenSSL development headers**: concrete's build script depends on `curl` ->
  `openssl-sys`. Install `libssl-dev` or set `OPENSSL_DIR` to an OpenSSL prefix.
* **Network**: cargo fetches the crates and concrete's build script downloads the
  `cpu-binaries-linux-x86_64.zip` asset of release v{concrete_version} from GitHub.
* `cxx` is pinned to `={cxx_version}` because `libConcreteRust.so` exports un-hashed
  cxxbridge symbols while newer cxx crates prefix them with a bridge hash; the proc-macro
  dylib then fails to load ("can't find crate for concrete_macro").
* `build.rs` reads concrete's `DEP_CONCRETE_BUILD_DIR`, links `-lomp` and adds the rpath
  the runtime needs to find `libConcreteRust.so`.

## `server.zip` adaptation

{adaptation_text}

## What was verified, and what was not

The generator only writes the crate; it does not build it. HESurrogate's benchmark
(`benchmarks/p7_rust_export.py`, results in `docs/guides/interoperability.md`) builds and
runs this crate shape with the requirements above and compares its decrypted output with
the Python simulation over a fixed input set — that is evidence for one configuration, not
a proof of bit-exactness. A `cargo build` in your environment is still the gate.

A successful build and run proves the artifact is a valid MLIR export and that a Rust
process can carry concrete keys, encrypt with `prepare_inputs`, evaluate with
`ServerFunction::invoke` and decrypt with `process_outputs`.
"""


def _write_adapted_server_zip(source: Path, destination: Path) -> list[dict[str, str]]:
    """Copy *source* to *destination*, normalising ``composition_rules.json`` ``null``.

    concrete-python's ``via_mlir`` save writes ``json.dumps(None)`` (``null``) when a circuit
    has no composition rules, while ``concrete-macro`` 2.10.1-rc1 deserialises that member as
    ``Vec<serde_json::Value>`` and panics on ``null``. The bundle's own ``server.zip`` is
    never modified — only this crate-local copy, and both digests are recorded.
    """
    adaptations: list[dict[str, str]] = []
    with (
        zipfile.ZipFile(source) as zin,
        zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "composition_rules.json" and data.strip() == b"null":
                data = b"[]"
                adaptations.append(
                    {
                        "file": "composition_rules.json",
                        "change": "null -> []",
                        "reason": (
                            "concrete-macro 2.10.1-rc1 deserialises the member as a list "
                            "and panics on null (a circuit with no composition rules)"
                        ),
                    }
                )
            zout.writestr(item, data)
    return adaptations


def export_rust_crate(
    server_zip: str | Path,
    out_dir: str | Path,
    *,
    crate_name: str = "he_server",
    concrete_version: str = CONCRETE_RUST_CRATE_VERSION,
    cxx_version: str = CONCRETE_RUST_CXX_VERSION,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write a buildable-shape Rust crate around an MLIR-exported ``server.zip``.

    Args:
        server_zip: ``server.zip`` path, or a bundle directory containing one.
        out_dir: Destination directory for the crate.
        crate_name: Cargo package name.
        concrete_version: Exact ``concrete``/``concrete-macro`` crate version.
        cxx_version: Exact ``cxx`` pin written into ``Cargo.toml`` (the ABI of the prebuilt
            ``libConcreteRust.so`` requires the un-hashed bridge symbols).
        overwrite: Replace an existing destination directory.

    Returns:
        A JSON-safe provenance record: the crate name, the crate pins, the MLIR digest and
        the SHA-256 of every generated file (paths relative to ``out_dir``). The bundle
        stores this record in its manifest, so a Rust artifact can be verified like any
        other artifact.

    Raises:
        RustExportError: When ``server.zip`` is not an MLIR export, when a circuit port
            has an integer type concrete-macro cannot generate, or when the destination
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

    source_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    files: dict[str, str] = {
        "Cargo.toml": _cargo_toml(crate_name, concrete_version, cxx_version),
        "build.rs": _build_rs(),
        "src/main.rs": _main_rs(summary),
    }
    for name, text in files.items():
        (destination / name).write_text(text, encoding="utf-8")
    adaptations = _write_adapted_server_zip(archive, destination / "server.zip")
    copy_sha = hashlib.sha256((destination / "server.zip").read_bytes()).hexdigest()
    files["README.md"] = _readme(
        summary, crate_name, concrete_version, cxx_version, source_sha, copy_sha, adaptations
    )
    (destination / "README.md").write_text(files["README.md"], encoding="utf-8")

    recorded = {
        name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
        for name in sorted([*files, "server.zip"])
    }
    record: dict[str, Any] = {
        "crate_name": crate_name,
        "concrete_version": concrete_version,
        "cxx_version": cxx_version,
        "export": "mlir",
        "source_server_zip_sha256": source_sha,
        "server_zip_sha256": copy_sha,
        "mlir_sha256": summary["mlir_sha256"],
        "functions": [fn["name"] for fn in summary["functions"]],
        "files": recorded,
        "known_adaptations": adaptations,
        "compiled_by_hesurrogate": False,
        "known_gaps": [
            "the generator writes but does not build the crate: `cargo build` in the "
            "consumer's environment is still the gate (nightly Rust or RUSTC_BOOTSTRAP=1, "
            "OpenSSL headers, crates.io access; see the crate README)",
            "concrete-macro's generated API is beta; the generated main.rs follows "
            "concrete-macro 2.10.1-rc1's naming and single-vs-tuple arity rules",
            "no Rust-vs-simulation comparison is recorded by the generator; the project's "
            "benchmark does one run over a fixed input set, which is evidence rather than "
            "a bit-exactness proof",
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
