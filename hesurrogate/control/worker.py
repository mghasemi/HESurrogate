"""Run compilation-bearing work in a spawned child process.

concrete-python 2.10.0 keeps its tracing state in a thread-local initialised in a
process's **main thread**. Compiling from any other thread raises::

    AttributeError: '_thread._local' object has no attribute 'stack'

Measured on this stack with a plain ``ThreadPoolExecutor`` task that calls
``SplitFHEPipeline.compile`` — the same failure the MCP server hit from anyio's worker
thread. Web handlers (Starlette runs sync endpoints in a thread pool) and MCP tools are
worker threads, so every call that can compile hops to a process whose *main* thread does
it. The child also keeps the event loop free while a search runs.

The helper is deliberately one-process-per-call: a persistent pool would keep a large
torch/concrete import and circuit state alive between experiments, and the control plane
runs at most one experiment per request.
"""

from __future__ import annotations

import multiprocessing
import queue as queue_module
from collections.abc import Callable
from typing import Any

__all__ = ["DEFAULT_TIMEOUT_SECONDS", "SubprocessError", "run_in_subprocess"]

#: How long a child may run before it is terminated.
DEFAULT_TIMEOUT_SECONDS = 1800.0


class SubprocessError(RuntimeError):
    """A child process raised; ``error_type`` keeps the original class name."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type
        self.message = message


def _worker(function: Callable[..., Any], args: tuple, kwargs: dict, channel: Any) -> None:
    try:
        channel.put(("ok", function(*args, **kwargs)))
    except BaseException as error:  # report, never crash the parent silently
        channel.put(("error", (type(error).__name__, str(error))))


def run_in_subprocess(
    function: Callable[..., Any],
    *args: Any,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    **kwargs: Any,
) -> Any:
    """Call ``function(*args, **kwargs)`` in a spawned child process and return its result.

    Args:
        function: A module-level callable (it is pickled by reference, so it must be
            importable in the child).
        *args: Picklable positional arguments.
        timeout: Seconds before the child is terminated.

    Returns:
        The child's return value (must be picklable).

    Raises:
        TimeoutError: When the child exceeds ``timeout``; it is terminated first.
        RuntimeError: When the child raises (the message names the original exception)
            or dies without reporting (exit code is included).
    """
    context = multiprocessing.get_context("spawn")
    channel = context.Queue(maxsize=1)
    process = context.Process(target=_worker, args=(function, args, kwargs, channel))
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.terminate()
        process.join(5)
        raise TimeoutError(
            f"{getattr(function, '__name__', function)} exceeded {timeout:.0f}s in a child "
            "process and was terminated"
        )
    try:
        status, payload = channel.get(timeout=10)
    except queue_module.Empty:
        raise RuntimeError(
            f"{getattr(function, '__name__', function)} died in a child process "
            f"(exit code {process.exitcode}) without reporting a result"
        ) from None
    finally:
        channel.close()
    if status == "error":
        error_type, message = payload
        raise SubprocessError(error_type, message)
    return payload
