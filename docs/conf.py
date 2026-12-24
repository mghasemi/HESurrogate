"""Sphinx configuration for HESurrogate (Read the Docs compatible).

Build locally with::

    env -u PYTHONPATH ./.venv/bin/python -m pip install -r ../requirements-docs.txt
    env -u PYTHONPATH ./.venv/bin/python -m sphinx -b html -W --keep-going . _build/html

``-W`` is the point: the documentation is part of the build gate, so a docstring that
stops rendering or a page missing from a toctree fails CI rather than rotting quietly.

Two deliberate choices:

* **MyST, not reStructuredText, for prose.** The guide pages are Markdown and
  are written to be read on their own (in the repo, in a PR). MyST renders them
  unchanged, so there is one source per page and no conversion step to drift.
* **The FHE stack is mocked when absent.** ``import hesurrogate`` does not import
  ``concrete``, ``torch`` or ``brevitas`` (enforced by CI), so autodoc needs only the
  import surface in ``requirements-docs.txt``. Anything missing is mocked here instead
  of forcing a 2 GB x86-only wheel into every Read the Docs build.
"""

from __future__ import annotations

import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    # Read the Docs installs the requirements but not the package itself; import it
    # from the checkout so autodoc always documents the working tree.
    sys.path.insert(0, str(ROOT))

try:
    from hesurrogate import __version__ as project_version
except Exception:  # pragma: no cover - a broken package must not break the docs build
    project_version = "0.0.0"

project = "HESurrogate"
author = "Mehdi Ghasemi"
copyright = "2026, Mehdi Ghasemi"
version = ".".join(project_version.split(".")[:2])
release = project_version

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# --------------------------------------------------------------------- autodoc
autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "member-order": "bysource",
    "exclude-members": "__dict__,__weakref__,__module__,__annotations__",
}
autodoc_inherit_docstrings = True
autodoc_class_signature = "separated"
add_module_names = False

# Docstrings use Google style (Args/Returns/Raises/Attributes); napoleon converts them.
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True
# Attribute names in this codebase end with an underscore (``pipeline_``, ``fhe_mode_``).
# Rendered as a definition list, reST reads that trailing underscore as a *reference*
# and fails with "Unknown target name". :ivar: fields avoid the ambiguity.
napoleon_use_ivar = True
napoleon_preprocess_types = False

autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
typehints_fully_qualified = False

# Modules the package imports lazily: mock them only when they are genuinely missing,
# so a full local environment documents real types and a bare Read the Docs build
# still renders every signature.
_LAZY_BACKENDS = (
    "concrete",
    "concrete.fhe",
    "concrete.ml",
    "concrete.ml.torch",
    "concrete.ml.deployment",
    "torch",
    "brevitas",
    "onnx",
    "onnxruntime",
    "xgboost",
)


def _missing(module: str) -> bool:
    try:
        return find_spec(module) is None
    except (ImportError, ModuleNotFoundError, ValueError):
        return True


autodoc_mock_imports = [module for module in _LAZY_BACKENDS if _missing(module)]

# ----------------------------------------------------------------------- MyST
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "attrs_inline",
    "tasklist",
    "dollarmath",  # the project writes mathematics as $...$ / $$...$$
]
myst_heading_anchors = 3
myst_gfm_only = False

# ------------------------------------------------------------------ intersphinx
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
}

# --------------------------------------------------------------------- warnings
suppress_warnings = [
    # Autosummary regenerates the same stub on every build; the note adds nothing.
    "myst.header",
]

# ------------------------------------------------------------------------- HTML
html_theme = "sphinx_rtd_theme"
html_theme_options = {
    "navigation_depth": 4,
    "collapse_navigation": False,
    "sticky_navigation": True,
    "titles_only": False,
}
html_static_path: list[str] = ["_static"]
html_logo = "_static/brand/logo-light.svg"
html_favicon = "_static/brand/favicon.svg"
html_title = f"HESurrogate {release}"
html_short_title = "HESurrogate"
htmlhelp_basename = "HESurrogatedoc"
copybutton_prompt_text = "$ "

# ------------------------------------------------------------------ link checking
linkcheck_ignore = [
    r"http://192\.168\.\d+\.\d+.*",  # local LAN host, unreachable off-LAN
]
nitpicky = False
