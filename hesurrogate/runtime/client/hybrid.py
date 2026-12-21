"""Hybrid client: the non-remote parts of the model live here, the segments do not.

A hybrid client differs from :class:`hesurrogate.runtime.client.HEModelClient` in what it
holds: the model with its designated segments replaced by remote placeholders. Concrete's
export stores what remains, so the client owns the *non-remote* weights — the remote
segments' weights are server-side by construction.

Consequence, measured: a loaded client **cannot** run a full forward on its own, not even
in ``fhe="disable"``, because the remote segments have no weights. Every full inference
needs the hybrid runtime; concrete's ``init_fhe_client`` downloads each segment's
``client.zip`` (`/list_shapes`, `/get_client`) and uploads evaluation keys (`/add_key`)
before the first remote call. That runtime is P6.2b.2.

Boundary: features and the private key never leave this object.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hesurrogate.bundle.hybrid_bundle import (
    HybridBundleError,
    load_hybrid_client_model,
    verify_hybrid_bundle,
)

__all__ = ["HybridClient", "HybridClientError", "load_hybrid_client"]


class HybridClientError(RuntimeError):
    """The hybrid client was asked for a mode it cannot serve yet."""


@dataclass
class HybridClient:
    """Client-side hybrid model loaded from a bundle.

    Args:
        hybrid: The ``HybridFHEModel`` built around the client model.
        modules: Remote module names from the manifest.
        model_name: Concrete model name (must match the server side).
        model_version: Bundle version.
        server_remote_address: Hybrid runtime address; required for any full forward.
        path_to_clients, path_to_keys: Local directories concrete uses to cache the
            downloaded ``client.zip`` files and the private key set.
    """

    hybrid: Any
    modules: list[str]
    model_name: str
    model_version: str | None = None
    server_remote_address: str | None = None
    path_to_clients: Path | None = None
    path_to_keys: Path | None = None
    _initialised: bool = field(default=False, repr=False)

    @property
    def model(self) -> Any:
        """The wrapped client model (remote segments are placeholders)."""
        return self.hybrid.model

    def _require_torch(self):
        import torch

        return torch

    def init_remote(self) -> None:
        """Point every remote module at the runtime and initialise concrete's clients.

        Raises:
            HybridClientError: Without ``server_remote_address`` (no runtime configured) or
                when concrete's client initialisation fails (server missing/mismatched).
        """
        if not self.server_remote_address:
            raise HybridClientError(
                "a full hybrid forward needs server_remote_address: the remote segments' "
                "weights are server-side, and concrete's init_client downloads each "
                "segment's client.zip and uploads keys. Run "
                "hesurrogate.runtime.server.hybrid.create_hybrid_app and point at it."
            )
        for module in self.hybrid.remote_modules.values():
            module.server_remote_address = self.server_remote_address
        self.hybrid.server_remote_address = self.server_remote_address
        # concrete's init_fhe_client only calls mkdir(exist_ok=True) — no parents — so the
        # cache and key directories must exist (and their parents) before it runs.
        for path in (self.path_to_clients, self.path_to_keys):
            if path is not None:
                Path(path).mkdir(parents=True, exist_ok=True)
        try:
            self.hybrid.init_client(
                path_to_clients=self.path_to_clients, path_to_keys=self.path_to_keys
            )
        except Exception as error:  # surface the server's reason, never a bare assert
            raise HybridClientError(f"hybrid client initialisation failed: {error}") from error
        self._initialised = True
        for module in self.hybrid.remote_modules.values():
            from concrete.ml.torch.hybrid_model import HybridFHEMode

            module.fhe_local_mode = HybridFHEMode.REMOTE

    def forward(self, X: Any, *, fhe: str = "remote") -> np.ndarray:
        """Raw model output for a batch.

        The client's only executable mode is ``"remote"``: the segment circuits live on
        the server, and the client model has neither the remote weights (``disable``) nor
        the private quantised modules (``simulate``). ``"execute"`` is accepted as an alias
        for the same call so a caller can state the claim explicitly.

        Args:
            X: Raw features.
            fhe: ``"remote"`` or ``"execute"`` (alias). ``"disable"``/``"simulate"`` raise.
        """
        if fhe not in ("remote", "execute", "disable", "simulate"):
            raise HybridClientError(f"fhe must be 'remote' or 'execute'; got {fhe!r}")
        if fhe in ("disable", "simulate"):
            raise HybridClientError(
                f"fhe={fhe!r} is not available on a bundle-loaded hybrid client: the remote "
                "segments' weights are server-side and only the server holds the compiled "
                "circuits. Use fhe='remote' (the encrypted path)."
            )
        if not self._initialised:
            self.init_remote()
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
            raise HybridClientError("features must be a finite 2-D matrix")
        torch = self._require_torch()
        with torch.no_grad():
            # HybridFHEModel.forward defaults to fhe="disable" and resets every module's
            # mode, so the remote mode must be named explicitly on every call.
            output = self.hybrid.forward(
                torch.tensor(matrix, dtype=torch.float32), fhe="remote"
            )
        return np.asarray(output.detach().cpu().numpy(), dtype=np.float64)

    def predict_proba(self, X: Any, *, mode: str = "remote") -> np.ndarray:
        """Class probabilities, softmax over the model's logits."""
        logits = self.forward(X, fhe=mode)
        if logits.ndim == 1:
            logits = logits.reshape(-1, 1)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"HybridClient({self.model_name}@{self.model_version}, modules={self.modules}, "
            f"remote={'yes' if self._initialised else 'no'})"
        )


def load_hybrid_client(
    bundle_path: str | Path,
    model: Any,
    *,
    server_remote_address: str | None = None,
    path_to_clients: str | Path | None = None,
    path_to_keys: str | Path | None = None,
    verify: bool = True,
) -> HybridClient:
    """Load a hybrid bundle's client model and return a :class:`HybridClient`.

    Args:
        bundle_path: ``.hybridbundle`` directory.
        model: A ``torch.nn.Module`` with the bundle's architecture. It is mutated:
            designated submodules become remote placeholders (as concrete does).
        server_remote_address: Hybrid runtime address for inference.
        path_to_clients: Cache dir for downloaded ``client.zip`` files (defaults to a
            sibling ``<bundle>.clients`` directory, never inside the bundle).
        path_to_keys: Private-key directory (defaults to ``<bundle>.client-keys``).
        verify: Verify checksums and the absence of full weights (default).

    Returns:
        A :class:`HybridClient`; inference requires the runtime unless the caller only
        inspects the loaded structure.

    Raises:
        HybridBundleError: On a failed verification or an architecture mismatch.
    """
    directory = Path(bundle_path)
    if verify:
        verify_hybrid_bundle(directory)
    loaded = load_hybrid_client_model(directory, model, verify=False)
    module_names = loaded["modules"] or []
    if not module_names:
        raise HybridBundleError("the bundle manifest lists no hybrid modules")
    clients_dir = (
        Path(path_to_clients)
        if path_to_clients is not None
        else directory.with_name(f"{directory.name}.clients")
    )
    keys_dir = (
        Path(path_to_keys)
        if path_to_keys is not None
        else directory.with_name(f"{directory.name}.client-keys")
    )
    for path in (clients_dir, keys_dir):
        if path.resolve() == directory.resolve() or directory in path.resolve().parents:
            raise HybridBundleError(
                "client caches and keys must live outside the bundle: a bundle is immutable "
                "and its checksums would stop matching once files are written into it"
            )
    return HybridClient(
        hybrid=loaded["hybrid"],
        modules=module_names,
        model_name=str(loaded["model_name"] or "model"),
        model_version=loaded["model_version"],
        server_remote_address=server_remote_address,
        path_to_clients=clients_dir,
        path_to_keys=keys_dir,
    )