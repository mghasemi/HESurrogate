"""Markdown / LaTeX / PDF / ZIP explainability report.

The report carries the Phase 5 claim discipline: every diagnostic records the
execution mode that produced it, failures are *entries*, not exceptions, and
"not applicable by design" is kept separate from "failed". A reader can therefore
tell a broken diagnostic from one that cannot exist under FHE.

The report is assembled from the other Phase 5 modules; it computes nothing itself
and imports ``matplotlib``/``lualatex`` only when asked for a figure or a PDF.

Boundary: figures and tables describe ``fhe="simulate"`` predictions. The only
plaintext numbers are the fidelity report's reference column, labelled as such.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hesurrogate.explain._data import feature_names, jsonable, n_rows
from hesurrogate.explain.ale import accumulated_local_effects
from hesurrogate.explain.conformal import (
    split_conformal_prediction_sets,
    split_conformal_regression_interval,
)
from hesurrogate.explain.fidelity import FHEFidelityReport, circuit_statistics, fhe_fidelity_report
from hesurrogate.explain.importance import (
    LocalExplanation,
    PartialDependence,
    PermutationImportance,
    local_explanations,
    partial_dependence,
    permutation_importance,
)
from hesurrogate.explain.nested import NestedCVResult, nested_cv_score
from hesurrogate.explain.predictor import as_predictor
from hesurrogate.explain.sensitivity import SensitivityResult, sensitivity_indices

__all__ = ["DiagnosticEntry", "ExplainabilityReport", "build_report"]

_STATUSES = ("ok", "failed", "by_design")


@dataclass
class DiagnosticEntry:
    """One diagnostic's outcome inside a report.

    Attributes:
        name: Stable identifier (``"fidelity"``, ``"permutation_importance"`` …).
        status: ``"ok"``, ``"failed"`` or ``"by_design"``.
        detail: One sentence a reader needs — the mode, or why it is absent.
        payload: The result object (dataclass, list or dict); JSON-safe on export.
    """

    name: str
    status: str
    detail: str = ""
    payload: Any = None

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ValueError(f"status must be one of {_STATUSES}; got {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "payload": jsonable(self.payload),
        }


def _tex(text: Any) -> str:
    """Escape a value for LaTeX text mode."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in str(text))


def _tex_table(headers: list[str], rows: list[list[Any]], caption: str | None = None) -> str:
    columns = "l" + "r" * (len(headers) - 1)
    lines = [r"\begin{longtable}{" + columns + "}", r"\toprule"]
    lines.append(" & ".join(_tex(header) for header in headers) + r" \\")
    lines += [r"\midrule", r"\endhead"]
    for row in rows:
        lines.append(" & ".join(_tex(value) for value in row) + r" \\")
    lines += [r"\bottomrule", r"\end{longtable}"]
    if caption:
        lines.insert(0, r"\noindent\textbf{" + _tex(caption) + "}\\")
    return "\n".join(lines)


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(
        ":---" if position == 0 else "---:" for position in range(len(headers))) + " |"]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


class ExplainabilityReport:
    """A collection of diagnostics plus the FHE configuration they describe.

    Args:
        title: Document title.
        mode: Execution mode the diagnostics used (``"simulate"`` normally).
        fhe: ``{"summary": ..., "circuit": ...}``; missing keys render as "not
            compiled".
        limitations: Statements that must travel with the numbers.
        model_label: Short model identifier for the header.
    """

    def __init__(
        self,
        *,
        title: str = "HESurrogate explainability report",
        mode: str = "simulate",
        fhe: dict[str, Any] | None = None,
        limitations: list[str] | None = None,
        model_label: str = "",
    ) -> None:
        self.title = title
        self.mode = mode
        self.fhe = fhe or {}
        self.limitations = list(limitations or [])
        self.model_label = model_label
        self.entries: list[DiagnosticEntry] = []

    # ------------------------------------------------------------------ entries
    def add(self, name: str, status: str, detail: str = "", payload: Any = None) -> None:
        """Append one diagnostic outcome."""
        self.entries.append(DiagnosticEntry(name=name, status=status, detail=detail,
                                            payload=payload))

    def get(self, name: str) -> DiagnosticEntry | None:
        """First entry with this name, if any."""
        return next((entry for entry in self.entries if entry.name == name), None)

    @property
    def counts(self) -> dict[str, int]:
        """Status counts, with the two names the plan requires spelled out."""
        ok = sum(1 for entry in self.entries if entry.status == "ok")
        failed = sum(1 for entry in self.entries if entry.status == "failed")
        by_design = sum(1 for entry in self.entries if entry.status == "by_design")
        return {
            "ok": ok,
            "failed": failed,
            "by_design": by_design,
            "diagnostic_failures": failed,
            "diagnostics_not_applicable": by_design,
        }

    # ------------------------------------------------------------------ export
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe structured report."""
        return {
            "title": self.title,
            "model": self.model_label,
            "mode": self.mode,
            "fhe": jsonable(self.fhe),
            "counts": self.counts,
            "diagnostics": [entry.to_dict() for entry in self.entries],
            "limitations": self.limitations,
        }

    def _fhe_rows(self) -> list[list[Any]]:
        summary = self.fhe.get("summary") or {}
        circuit = self.fhe.get("circuit") or {}
        rows: list[list[Any]] = [
            ["estimator", summary.get("estimator", "—")],
            ["task", summary.get("task", self._task_label())],
            ["execution mode", self.mode],
            ["n_bits", summary.get("n_bits", "—")],
            ["p_error", summary.get("p_error", "—")],
            ["max integer bit width", circuit.get("maximum_integer_bit_width", "—")],
            ["programmable bootstraps", circuit.get("programmable_bootstrap_count", "—")],
            ["key switches", circuit.get("key_switch_count", "—")],
            ["circuit complexity", circuit.get("complexity", "—")],
            ["calibration rows", summary.get("calibration_n_rows", "—")],
            ["calibration fingerprint", str(summary.get("calibration_fingerprint", "—"))[:16]],
        ]
        return rows

    def _task_label(self) -> str:
        fidelity = self.get("fidelity")
        if fidelity and isinstance(fidelity.payload, FHEFidelityReport):
            return fidelity.payload.task
        return "—"

    def to_markdown(self) -> str:
        """Render the report as Markdown with an FHE-configuration section."""
        lines = [f"# {self.title}", ""]
        if self.model_label:
            lines += [f"Model: `{self.model_label}`", ""]
        lines += [
            "> Every diagnostic below reads the **simulated** circuit "
            "(`fhe=\"simulate\"`): the quantised op-graph replayed by the concrete "
            "Virtual Library. No number here is an encrypted execution.",
            "",
            "## FHE configuration & limitations",
            "",
            _markdown_table(["field", "value"], self._fhe_rows()),
            "",
        ]
        for item in self.limitations:
            lines.append(f"* {item}")
        lines += ["", "## Diagnostics", ""]
        counts = self.counts
        lines += [
            _markdown_table(
                ["diagnostic", "status", "detail"],
                [[f"`{entry.name}`", entry.status, entry.detail] for entry in self.entries],
            ),
            "",
            f"`{counts['ok']}` ok · `{counts['diagnostic_failures']}` failed · "
            f"`{counts['diagnostics_not_applicable']}` not applicable (by design).",
            "",
        ]

        sections = [
            ("fidelity", "Fidelity: clear vs simulated"),
            ("permutation_importance", "Permutation importance"),
            ("partial_dependence", "Partial dependence / ICE"),
            ("ale", "Accumulated local effects"),
            ("local_explanations", "Row-level explanations"),
            ("sensitivity", "Global sensitivity"),
            ("conformal", "Conformal uncertainty"),
            ("nested_cv", "Nested cross-validation"),
        ]
        for name, heading in sections:
            entry = self.get(name)
            if entry is None or entry.status == "by_design":
                continue
            lines += [f"## {heading}", ""]
            if entry.status == "failed":
                lines += [f"Not produced: {entry.detail}", ""]
                continue
            payload = entry.payload
            if isinstance(payload, dict):
                payload = payload.get("result")
            if isinstance(payload, list):
                for item in payload:
                    lines += [item.to_markdown() if hasattr(item, "to_markdown") else str(item), ""]
            elif hasattr(payload, "to_markdown"):
                lines += [payload.to_markdown(), ""]
            elif payload is not None:
                lines += [f"```json\n{json.dumps(jsonable(payload), indent=2)}\n```", ""]
        lines += [
            "---",
            "",
            "Generated by HESurrogate Phase 5. Simulation is not encryption: a "
            "`model.compile()` return or a `fhe=\"simulate\"` number is not evidence of "
            "cryptographic correctness. Encrypted execution is verified separately by "
            "the Phase 3 release gate.",
        ]
        return "\n".join(lines)

    def to_latex(self, figures: dict[str, str] | None = None) -> str:
        """Render a standalone LaTeX document (compilable with ``lualatex``)."""
        lines = [
            r"\documentclass[11pt]{article}",
            r"\usepackage[margin=2.5cm]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{longtable}",
            r"\usepackage{hyperref}",
            r"\usepackage{graphicx}",
            r"\usepackage{fontspec}",
            r"\begin{document}",
            r"\section*{" + _tex(self.title) + "}",
        ]
        if self.model_label:
            lines += [r"\noindent Model: \texttt{" + _tex(self.model_label) + r"}\\", ""]
        lines += [
            r"\noindent\textbf{Claim.} Every diagnostic below reads the simulated "
            r"circuit (\texttt{fhe=\"simulate\"}), not an encrypted execution.",
            "",
            r"\subsection*{FHE configuration and limitations}",
            _tex_table(["field", "value"], self._fhe_rows()),
            r"\begin{itemize}",
        ]
        lines += [r"\item " + _tex(item) for item in self.limitations]
        lines += [
            r"\end{itemize}",
            r"\subsection*{Diagnostics}",
            _tex_table(
                ["diagnostic", "status", "detail"],
                [[entry.name, entry.status, entry.detail] for entry in self.entries],
            ),
            "",
        ]

        fidelity = self.get("fidelity")
        if fidelity and fidelity.status == "ok" and isinstance(
            fidelity.payload, FHEFidelityReport
        ):
            report = fidelity.payload
            rows = [[
                "reference model", report.reference
            ]]
            if "agreement" in report.predictions:
                rows.append(["prediction agreement",
                             f"{report.predictions['agreement']:.4f}"])
            else:
                rows.append(["relative mean |delta|",
                             f"{report.predictions['relative_mae']:.6g}"])
            if report.classification:
                rows += [[key, f"{value:.6g}"] for key, value in report.classification.items()]
            if report.regression:
                rows += [[key, f"{value:.6g}"] for key, value in report.regression.items()]
            lines += [r"\subsection*{Fidelity: clear vs simulated}",
                      _tex_table(["metric", "value"], rows), ""]

        importance = self.get("permutation_importance")
        if importance and importance.status == "ok" and isinstance(
            importance.payload, PermutationImportance
        ):
            rows = [[row["feature"], f"{row['importance_mean']:.6g}",
                     f"{row['importance_std']:.6g}"] for row in importance.payload.rows]
            lines += [
                r"\subsection*{Permutation importance}",
                _tex_table(["feature", "importance", "std"], rows), "",
            ]

        ale = self.get("ale")
        if ale and ale.status == "ok" and isinstance(ale.payload, list):
            for curve in ale.payload:
                rows = [[f"{value:.6g}", f"{effect:.6g}", rows_count]
                        for value, effect, rows_count in zip(
                        curve.grid, curve.ale, [0] + curve.counts, strict=True)]
                lines += [
                    r"\subsection*{ALE: \texttt{" + _tex(curve.feature) + "}}",
                    _tex_table(["value", "ALE", "rows"], rows), "",
                ]

        sensitivity = self.get("sensitivity")
        if sensitivity and sensitivity.status == "ok" and isinstance(
            sensitivity.payload, SensitivityResult
        ):
            columns = list(sensitivity.payload.indices)
            rows = [
                [name] + [f"{sensitivity.payload.indices[key][position]:.6g}"
                          for key in columns]
                for position, name in enumerate(sensitivity.payload.names)
            ]
            lines += [
                r"\subsection*{Global sensitivity}",
                _tex_table(["feature"] + columns, rows), "",
            ]

        conformal = self.get("conformal")
        if conformal and conformal.status == "ok":
            payload = conformal.payload
            if hasattr(payload, "threshold"):
                label, value = "nonconformity threshold", payload.threshold
            else:
                label, value = "residual quantile", payload.quantile
            lines += [
                r"\subsection*{Conformal uncertainty}",
                _tex_table(
                    ["quantity", "value"],
                    [
                        ["alpha", f"{payload.alpha:.3f}"],
                        ["calibration rows", payload.n_calibration],
                        ["quantile level", f"{payload.q_level:.6g}"],
                        [label, f"{value:.6g}"],
                        ["in-sample coverage", f"{payload.empirical_coverage:.4f}"],
                    ],
                ),
                "",
            ]

        nested = self.get("nested_cv")
        if nested and nested.status == "ok" and isinstance(nested.payload, NestedCVResult):
            rows = [
                [fold["fold"], f"{fold['score']:.6g}"] for fold in nested.payload.folds
            ]
            lines += [
                r"\subsection*{Nested cross-validation}",
                _tex_table(["fold", nested.payload.scoring], rows), "",
            ]

        for name, path in (figures or {}).items():
            lines += [
                r"\subsection*{" + _tex(name.replace("_", " ")) + "}",
                r"\begin{center}\includegraphics[width=0.85\linewidth]{" + path + "}",
                r"\end{center}",
            ]
        lines += [r"\end{document}", ""]
        return "\n".join(lines)

    # -------------------------------------------------------------------- files
    def _render_figures(self, directory: Path) -> dict[str, str]:
        """Write PNG figures for the payloads that have one; empty on failure."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ModuleNotFoundError:
            self.add("figures", "by_design",
                     "matplotlib is not installed; install `hesurrogate[extras]` for figures.")
            return {}

        figures = directory / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        written: dict[str, str] = {}
        importance = self.get("permutation_importance")
        if importance and importance.status == "ok" and isinstance(
            importance.payload, PermutationImportance
        ):
            rows = importance.payload.rows[:15][::-1]
            figure, axis = plt.subplots(figsize=(8, max(2.5, 0.32 * len(rows))))
            axis.barh([row["feature"] for row in rows],
                      [row["importance_mean"] for row in rows],
                      xerr=[row["importance_std"] for row in rows])
            axis.set(xlabel=f"{importance.payload.scoring} drop when shuffled",
                     title=f"Permutation importance (mode: {importance.payload.mode})")
            axis.axvline(0.0, color="black", linewidth=1)
            axis.grid(axis="x", alpha=0.25)
            figure.tight_layout()
            path = figures / "permutation_importance.png"
            figure.savefig(path, dpi=140)
            plt.close(figure)
            written["permutation_importance"] = f"figures/{path.name}"

        ale = self.get("ale")
        if ale and ale.status == "ok" and isinstance(ale.payload, list) and ale.payload:
            figure, axis = plt.subplots(figsize=(8, 3.2))
            for curve in ale.payload[:6]:
                axis.plot(curve.grid, curve.ale, marker="o", markersize=3, label=curve.feature)
            axis.set(xlabel="feature value", ylabel="ALE (centred)",
                     title=f"Accumulated local effects (mode: {ale.payload[0].mode})")
            axis.legend(fontsize=8)
            axis.grid(alpha=0.25)
            figure.tight_layout()
            path = figures / "ale.png"
            figure.savefig(path, dpi=140)
            plt.close(figure)
            written["ale"] = f"figures/{path.name}"
        return written

    def save(
        self,
        directory: str | Path,
        *,
        pdf: bool = False,
        figures: bool = True,
        overwrite: bool = False,
    ) -> dict[str, str]:
        """Write the report bundle and return the paths that were produced.

        Args:
            directory: Target directory (created if absent). An existing non-empty
                directory is refused unless ``overwrite=True``.
            pdf: Compile ``report.tex`` with ``lualatex``. Raises if the binary is
                missing rather than silently shipping a Markdown-only "PDF report".
            figures: Render PNG figures (``matplotlib``; recorded as by-design when
                it is missing).
            overwrite: Allow writing into a non-empty directory.

        Returns:
            ``{"markdown", "json", "latex", "zip", "pdf"?, "figure:<name>"…}`` as
            strings; the ``pdf`` key is absent when it was not requested.

        Raises:
            FileExistsError: Directory exists, is non-empty, and ``overwrite=False``.
            RuntimeError: ``pdf=True`` but no ``lualatex`` on ``PATH``.
        """
        target = Path(directory)
        if target.exists() and any(target.iterdir()) and not overwrite:
            raise FileExistsError(
                f"{target} is not empty; pass overwrite=True to replace the report files."
            )
        target.mkdir(parents=True, exist_ok=True)

        paths: dict[str, str] = {}
        rendered: dict[str, str] = {}
        if figures:
            rendered = self._render_figures(target)

        markdown_path = target / "report.md"
        markdown_path.write_text(self.to_markdown(), encoding="utf-8")
        paths["markdown"] = str(markdown_path)

        json_path = target / "report.json"
        json_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        paths["json"] = str(json_path)

        latex_path = target / "report.tex"
        latex_path.write_text(self.to_latex(figures=rendered), encoding="utf-8")
        paths["latex"] = str(latex_path)

        if pdf:
            binary = shutil.which("lualatex")
            if binary is None:
                raise RuntimeError(
                    "pdf=True needs lualatex on PATH. Install a TeX Live distribution, or "
                    "call save(..., pdf=False) and compile report.tex yourself."
                )
            with tempfile.TemporaryDirectory(dir=target, prefix=".latex-") as build:
                completed = subprocess.run(
                    [binary, "-interaction=nonstopmode", "-halt-on-error",
                     "-output-directory", build, latex_path.name],
                    capture_output=True, text=True, check=False, cwd=target,
                )
                produced = Path(build) / "report.pdf"
                if completed.returncode != 0 or not produced.exists():
                    raise RuntimeError(
                        "lualatex failed to build report.pdf:\n"
                        + (completed.stdout[-2000:] + completed.stderr[-2000:])
                    )
                shutil.copy2(produced, target / "report.pdf")
            paths["pdf"] = str(target / "report.pdf")

        for name, relative in rendered.items():
            paths[f"figure:{name}"] = str(target / relative)

        zip_path = target / "report.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(target.rglob("*")):
                if path.is_file() and path != zip_path:
                    archive.write(path, path.relative_to(target))
        paths["zip"] = str(zip_path)
        return paths

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        counts = self.counts
        return (
            f"ExplainabilityReport({len(self.entries)} diagnostics, "
            f"{counts['ok']} ok, {counts['diagnostic_failures']} failed)"
        )


def _failure_detail(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def build_report(
    model: Any,
    X: Any,
    y: Any = None,
    *,
    title: str = "HESurrogate explainability report",
    task: str | None = None,
    max_rows: int | None = 500,
    importance: bool = True,
    importance_features: Any = None,
    pdp_features: Any = None,
    ale_features: Any = None,
    pdp_grid: int = 25,
    bins: int = 20,
    local_rows: int = 1,
    sensitivity: str | bool | None = None,
    sensitivity_samples: int = 128,
    conformal: bool | tuple[Any, Any] = False,
    alpha: float = 0.1,
    nested: dict[str, Any] | None = None,
    random_state: int = 0,
) -> ExplainabilityReport:
    """Run the Phase 5 diagnostics and assemble one report.

    Args:
        model: Fitted, compiled pipeline / predictor / bundle.
        X: Raw client-side reference features.
        y: Targets (enables importance, accuracy and conformal diagnostics).
        title: Document title.
        task: Optional classifier/regressor override.
        max_rows: Deterministic row cap for the reference set (``None`` = all).
        importance: Run permutation importance (needs ``y``).
        importance_features: Feature subset for importance.
        pdp_features: Feature subset for PDP; default: first two ranked features.
        ale_features: Feature subset for ALE; default: same as PDP.
        pdp_grid: PDP grid resolution.
        bins: ALE bins.
        local_rows: Rows to explain individually (0 disables).
        sensitivity: ``"sobol"``, ``"morris"``, ``"delta"``, ``True`` (=Sobol) or
            ``None``/``False``.
        sensitivity_samples: SALib base sample size.
        conformal: ``True`` for a deterministic 50/50 split of ``X``, or an explicit
            ``(X_calibration, y_calibration)`` pair, or ``False``.
        alpha: Conformal miscoverage.
        nested: Keyword arguments for
            :func:`~hesurrogate.explain.nested.nested_cv_score` (must include
            ``pipeline_factory``), evaluated on ``X``/``y``.
        random_state: Seed for the row cap and every stochastic diagnostic.

    Returns:
        An :class:`ExplainabilityReport`; every diagnostic failure is recorded as an
        entry rather than raised, so one broken diagnostic does not discard the rest.
    """
    predictor = as_predictor(model, task=task)
    pipeline = predictor.pipeline
    report = ExplainabilityReport(
        title=title,
        mode=predictor.mode,
        model_label=type(pipeline.fhe_estimator).__name__,
    )
    reference, _ = _rows(X, max_rows, random_state)
    names = feature_names(reference, np.shape(reference)[1])

    try:
        fidelity = fhe_fidelity_report(pipeline, reference, y, task=predictor.task)
        report.fhe = {
            "summary": {**fidelity.fhe["summary"], "task": fidelity.task},
            "circuit": fidelity.fhe["circuit"],
        }
        report.limitations = fidelity.limitations
        report.add("fidelity", "ok", "clear vs simulated, mode `simulate`", fidelity)
    except Exception as error:  # a report must still describe the model
        report.fhe = {"summary": predictor.fhe_summary(), "circuit": circuit_statistics(pipeline)}
        report.limitations = [f"Fidelity report failed: {_failure_detail(error)}"]
        report.add("fidelity", "failed", _failure_detail(error))

    ranked: list[str] = list(names[:2])
    if importance and y is None:
        report.add("permutation_importance", "by_design",
                   "no targets were supplied; permutation importance needs y.")
    elif importance:
        try:
            result = permutation_importance(
                pipeline, reference, y, features=importance_features,
                random_state=random_state, task=predictor.task,
            )
            report.add("permutation_importance", "ok",
                       f"scoring `{result.scoring}`, mode `{result.mode}`", result)
            ranked = [row["feature"] for row in result.rows[:2]]
        except Exception as error:
            report.add("permutation_importance", "failed", _failure_detail(error))

    pdp_targets = pdp_features if pdp_features is not None else ranked
    pdp_results: list[PartialDependence] = []
    for feature in pdp_targets:
        try:
            pdp_results.append(
                partial_dependence(pipeline, reference, feature, grid_resolution=pdp_grid,
                                   kind="average", task=predictor.task)
            )
        except Exception as error:
            report.add("partial_dependence", "failed",
                       f"{feature}: {_failure_detail(error)}")
            break
    else:
        if pdp_results:
            report.add("partial_dependence", "ok", f"{len(pdp_results)} feature(s)",
                       pdp_results)
    if not pdp_targets:
        report.add("partial_dependence", "by_design", "no numeric feature to profile.")

    ale_targets = ale_features if ale_features is not None else ranked
    try:
        curves = accumulated_local_effects(pipeline, reference, ale_targets, bins=bins,
                                          task=predictor.task)
        report.add("ale", "ok", f"{len(curves)} feature(s), mode `{curves[0].mode}`",
                   curves)
    except Exception as error:
        report.add("ale", "failed", _failure_detail(error))

    if local_rows:
        try:
            explanations: list[LocalExplanation] = local_explanations(
                pipeline, reference, rows=list(range(min(int(local_rows), n_rows(reference)))),
                top_k=8, random_state=random_state, task=predictor.task,
            )
            report.add("local_explanations", "ok",
                       f"{len(explanations)} row(s), occlusion attribution", explanations)
        except Exception as error:
            report.add("local_explanations", "failed", _failure_detail(error))
    else:
        report.add("local_explanations", "by_design", "local_rows=0.")

    if sensitivity:
        method = "sobol" if sensitivity is True else str(sensitivity)
        try:
            result = sensitivity_indices(
                pipeline, reference, method=method, n_samples=sensitivity_samples,
                random_state=random_state, task=predictor.task,
            )
            report.add("sensitivity", "ok", f"{method}, mode `{result.mode}`", result)
        except ImportError as error:
            report.add("sensitivity", "by_design", str(error))
        except Exception as error:
            report.add("sensitivity", "failed", _failure_detail(error))
    else:
        report.add("sensitivity", "by_design",
                   "not requested; SALib is an optional extra and Sobol/Morris/δ "
                   "sampling costs n_samples × (features + 2) simulated predictions.")

    if conformal:
        try:
            if isinstance(conformal, tuple):
                X_calibration, y_calibration = conformal
            elif y is None:
                raise ValueError("conformal calibration needs y.")
            else:
                split = n_rows(reference) // 2
                X_calibration, y_calibration = _take(reference, slice(None, split)), np.asarray(y)[
                    :split]
            if predictor.task == "classifier":
                result = split_conformal_prediction_sets(
                    pipeline, X_calibration, y_calibration, alpha=alpha, task=predictor.task)
                detail = "LAC prediction sets"
            else:
                result = split_conformal_regression_interval(
                    pipeline, X_calibration, y_calibration, alpha=alpha, task=predictor.task)
                detail = "absolute-residual intervals"
            report.add("conformal", "ok", f"{detail}, mode `{result.mode}`", result)
        except Exception as error:
            report.add("conformal", "failed", _failure_detail(error))
    else:
        report.add("conformal", "by_design", "not requested (conformal=False).")

    if nested:
        spec = dict(nested)
        if "pipeline_factory" not in spec:
            report.add("nested_cv", "failed",
                       "nested needs pipeline_factory in its spec.")
        else:
            try:
                result = nested_cv_score(
                    X=X,
                    y=y,
                    random_state=random_state,
                    strict=False,
                    **spec,
                )
                report.add("nested_cv", "ok",
                           f"{result.scoring}, {result.n_compilations} compilations",
                           result)
            except Exception as error:
                report.add("nested_cv", "failed", _failure_detail(error))
    else:
        report.add("nested_cv", "by_design",
                   "not requested; nested CV recompiles every candidate in every fold.")
    return report


def _rows(X: Any, max_rows: int | None, random_state: int):
    from hesurrogate.explain._data import subsample_rows

    return subsample_rows(X, max_rows, np.random.default_rng(random_state))


def _take(X: Any, index: Any):
    return X.iloc[index] if hasattr(X, "iloc") else np.asarray(X)[index]
