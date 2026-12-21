"""Why compilation hops to a process: concrete's tracer is main-thread local."""

from __future__ import annotations

import concurrent.futures
import json

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from hesurrogate.adapters.catalog import get_fhe_estimator
from hesurrogate.control.experiments import ExperimentSpec
from hesurrogate.control.worker import SubprocessError, run_in_subprocess
from hesurrogate.core.split import SplitFHEPipeline


def _compile_in_this_thread() -> bool:
    rng = np.random.default_rng(0)
    n = 20
    X = np.vstack([rng.normal(0, 1, (n, 3)), rng.normal(2.0, 1, (n, 3))])
    y = np.array([0] * n + [1] * n)
    pipeline = SplitFHEPipeline(
        [
            ("scaler", StandardScaler()),
            ("estimator", get_fhe_estimator("LogisticRegression", n_bits=4, max_iter=100)),
        ]
    ).fit(X, y)
    pipeline.compile(X)
    return pipeline.is_compiled


def test_compiling_in_a_worker_thread_is_refused_by_concrete():
    """Pins the measured failure that forces every compile onto a process main thread."""
    assert _compile_in_this_thread() is True  # main thread works
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_compile_in_this_thread)
        with pytest.raises(AttributeError, match="has no attribute 'stack'"):
            future.result()


def test_process_hop_returns_picklable_results():
    assert run_in_subprocess(json.dumps, {"a": 1}, timeout=120) == '{"a": 1}'


def test_process_hop_preserves_the_error_type():
    with pytest.raises(SubprocessError) as caught:
        run_in_subprocess(ExperimentSpec.from_payload, {"estimator": "nope"}, timeout=120)
    assert caught.value.error_type == "ValueError"
    assert "catalogue" in caught.value.message


def test_process_hop_reports_a_timeout():
    import time

    with pytest.raises(TimeoutError, match="terminated"):
        run_in_subprocess(time.sleep, 3, timeout=0.2)
