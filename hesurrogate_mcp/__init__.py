"""MCP server exposing HESurrogate search, diagnostics and compilation status.

Phase 6.3. Tools live in :mod:`hesurrogate_mcp.server` and need the ``mcp>=2`` extra:
``pip install 'hesurrogate[mcp]'``. Nothing is imported here at package-import time, so
``import hesurrogate_mcp`` works without the SDK.
"""

__all__ = ["server"]

_SERVER = "hesurrogate_mcp.server"


def __getattr__(name: str):
    if name == "server":
        from importlib import import_module

        return import_module(_SERVER).server
    raise AttributeError(name)
