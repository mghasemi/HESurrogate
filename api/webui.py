"""Static UI serving for the control plane: the built React SPA or the legacy dashboard.

Client-facing side of the FHE boundary: this module serves HTML/CSS/JS assets only. It
never reads datasets, models or keys — every data-bearing route is under ``/api`` and is
registered before the SPA catch-all.

Resolution order in :func:`register_webui`:

1. ``webui_dir`` argument — a single ``index.html`` file (used by tests and the
   Phase-6 static dashboard); served at ``/``.
2. ``webui/dist/index.html`` — the Vite production build (``npm run build``); served as a
   single-page app with an ``index.html`` fallback for client-side routes.
3. ``webui/legacy/index.html`` — the Phase-6 single-file dashboard, kept until the React
   pages replace it.

Anything under ``/api`` that reaches the catch-all is a 404 in the standard error envelope,
never ``index.html``.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIST = REPO_ROOT / "webui" / "dist"
DEFAULT_LEGACY = REPO_ROOT / "webui" / "legacy" / "index.html"


def register_webui(
    app: FastAPI,
    *,
    webui_dir: str | Path | None = None,
    webui_dist: str | Path | None = None,
) -> str:
    """Register the UI routes on ``app`` and return the mode served.

    Args:
        app: The FastAPI application. Must already have all ``/api`` routes registered.
        webui_dir: Optional path to a single ``index.html`` file; when given it is served
            at ``/`` regardless of whether a SPA build exists.
        webui_dist: Optional Vite build directory; defaults to ``webui/dist`` in the repo.

    Returns:
        ``"file"`` (explicit ``webui_dir``), ``"spa"`` (built SPA), ``"legacy"`` (the
        Phase-6 static dashboard), or ``"missing"`` (nothing to serve; ``/`` answers 404).
    """
    if webui_dir is not None:
        index_html = Path(webui_dir)

        @app.get("/", include_in_schema=False)
        def dashboard() -> FileResponse:
            if not index_html.is_file():
                raise HTTPException(status_code=404, detail=f"webui not found at {index_html}")
            return FileResponse(index_html, media_type="text/html")

        return "file"

    dist = Path(webui_dist) if webui_dist is not None else DEFAULT_DIST
    dist_index = dist / "index.html"
    if dist_index.is_file():
        root = dist.resolve()

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            """Serve a built asset, or ``index.html`` for client-side routes."""
            if path == "api" or path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            candidate = (root / path).resolve()
            if path and candidate.is_file() and (candidate == root or root in candidate.parents):
                return FileResponse(candidate)
            return FileResponse(dist_index)

        return "spa"

    if DEFAULT_LEGACY.is_file():

        @app.get("/", include_in_schema=False)
        def dashboard() -> FileResponse:
            return FileResponse(DEFAULT_LEGACY, media_type="text/html")

        return "legacy"

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        raise HTTPException(status_code=404, detail=f"webui not found at {DEFAULT_LEGACY}")

    return "missing"
