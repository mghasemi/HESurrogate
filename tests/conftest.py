"""Shared pytest configuration.

The test suite runs from a source checkout, so the repository root is put on
``sys.path`` explicitly. That keeps ``import hesurrogate`` working even when the
package has not been installed (``pip install -e .``) into the active
environment, which is the normal state of a throwaway CI container.
"""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
