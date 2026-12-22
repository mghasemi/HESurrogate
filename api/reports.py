"""Render and compile reports using the HESurrogate document style."""

import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path

logger = logging.getLogger(__name__)
_TEMPLATE = Path(__file__).parent / "report_template"
_DETAIL_PREVIEW_LIMIT = 50
_TEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "≤": r"\ensuremath{\leq}",
    "≥": r"\ensuremath{\geq}",
    "χ": r"\ensuremath{\chi}",
    "δ": r"\ensuremath{\delta}",
    "Δ": r"\ensuremath{\Delta}",
    "±": r"\ensuremath{\pm}",
    "∞": r"\ensuremath{\infty}",
    "≈": r"\ensuremath{\approx}",
    "×": r"\ensuremath{\times}",
}


class ReportCompilationError(RuntimeError):
    """A report could not be compiled by the local LaTeX installation."""


def _escape(text: str) -> str:
    return "".join(
        _TEX_SPECIAL.get(char, char) if char.isprintable() else " " for char in str(text)
    )


def _table_cells(line):
    return [
        cell.strip().replace(r"\|", "|").replace(r"\\", "\\").replace("`", "")
        for cell in re.split(r"(?<!\\)\|", line.strip()[1:-1])
    ]


def _table_value(value):
    scientific = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)", value)
    if scientific:
        return (
            r"\ensuremath{"
            + scientific.group(1)
            + r"\times 10^{"
            + str(int(scientific.group(2)))
            + "}}"
        )
    return _escape(value).replace(r"\_", r"\_\allowbreak{}")


def _markdown_latex(markdown, inserts=None):
    body = []
    lines = markdown.splitlines()
    section = None
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or re.fullmatch(r"[| :\-]+", line):
            continue
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            section = line[3:]
            body.append(r"\section{" + _escape(section) + "}")
            body.extend((inserts or {}).get((section, None), []))
        elif line.startswith("### "):
            subsection = line[4:]
            body.append(r"\subsection{" + _escape(subsection) + "}")
            body.extend((inserts or {}).get((section, subsection), []))
        elif line.startswith("|") and line.endswith("|"):
            table = [_table_cells(line)]
            while index < len(lines) and lines[index].strip().startswith("|"):
                next_line = lines[index].strip()
                index += 1
                if not re.fullmatch(r"[| :\-]+", next_line):
                    table.append(_table_cells(next_line))
            count = len(table[0])
            body.append(
                r"\begin{longtblr}[entry=none,label=none]{width=\linewidth,colspec={"
                + " ".join("X[l]" for _ in range(count))
                + r"},rowhead=1,hline{1,Z}={0.9pt,skInk},hline{2}={0.5pt,skInk},"
                r"hline{3-Z}={0.4pt,skHair!80},row{1}={bg=skFaint,font=\bfseries}}"
            )
            for row in table:
                # The producer supplies rectangular tables; keeping extra cells
                # joined avoids malformed LaTeX for arbitrary Markdown input.
                cells = row[: count - 1] + [" | ".join(row[count - 1 :])]
                cells += [""] * (count - len(cells))
                body.append(" & ".join(_table_value(cell) for cell in cells) + r" \\")
            body.append(r"\end{longtblr}")
        else:
            line = line.replace("`", "")
            body.append(r"\noindent " + _escape(line) + r"\par\smallskip")
    return body


def figure_latex(name, caption):
    return [
        r"\begin{figure}[H]",
        r"\centering",
        r"\includegraphics[width=\linewidth,height=0.70\textheight,keepaspectratio]{" + name + "}",
        r"\caption{" + _escape(caption) + "}",
        r"\end{figure}",
    ]


def _detail_table(headers, rows, *, field_values=False):
    if field_values:
        weights = [3, 7]
    elif headers[0] == "Index":
        weights = [1] + [3] * (len(headers) - 1)
    else:
        weights = [1] * len(headers)
    columns = " ".join(
        r"p{\dimexpr %.6f\linewidth-2\tabcolsep\relax}" % (weight / sum(weights))
        for weight in weights
    )
    header = (
        r"\rowcolor{skTealTint}"
        + " & ".join(
            r"\textbf{\textcolor{skTealInk}{" + _table_value(str(value)) + "}}" for value in headers
        )
        + r" \\"
    )
    lines = [
        r"\begingroup\small" if field_values else r"\begingroup\footnotesize",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\begin{longtable}{" + columns + "}",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for row in rows:
        lines.append(" & ".join(_table_value(str(value)) for value in row) + r" \\")
    lines.extend([r"\end{longtable}", r"\endgroup"])
    return lines


def _detail_indices(length):
    if length <= _DETAIL_PREVIEW_LIMIT:
        return range(length)
    half = _DETAIL_PREVIEW_LIMIT // 2
    return [*range(half), *range(length - half, length)]


def _detail_preview_note(length):
    half = _DETAIL_PREVIEW_LIMIT // 2
    return (
        r"\noindent Showing the first %d and last %d of %d entries. "
        r"Complete values are in \texttt{results.json} in the source ZIP.\par"
        % (half, half, length)
    )


def _detail_scalar(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _detail_heading(path):
    return r"\par\medskip\noindent\textcolor{skTealInk}{\textbf{" + _escape(path) + r"}}\par"


def _detail_value(value, path):
    """Render diagnostic values in breakable tables, previewing large collections."""
    lines = [_detail_heading(path)]
    if isinstance(value, dict):
        if not value:
            return lines + [r"\noindent \{\}\par"]
        keys = list(value)
        if len(keys) > _DETAIL_PREVIEW_LIMIT:
            lines.append(_detail_preview_note(len(keys)))
        rows = []
        nested = []
        arrays = []
        for index in _detail_indices(len(keys)):
            key = keys[index]
            item = value[key]
            if (
                isinstance(item, list)
                and item
                and all(not isinstance(entry, (dict, list, str)) for entry in item)
            ):
                arrays.append((key, item))
            elif isinstance(item, (dict, list)) or (isinstance(item, str) and len(item) > 160):
                nested.append((key, item))
            else:
                rows.append([key, _detail_scalar(item)])
        if rows:
            lines.extend(_detail_table(["Field", "Value"], rows, field_values=True))
        if len(arrays) > 1:
            lines.extend(
                [
                    _detail_heading(path + " / indexed arrays"),
                    r"\noindent Arrays are aligned by index only; absent entries are marked "
                    r"``not present'' and are distinct from null values.\par",
                ]
            )
            for start in range(0, len(arrays), 3):
                group = arrays[start : start + 3]
                length = max(len(array) for _, array in group)
                if length > _DETAIL_PREVIEW_LIMIT:
                    lines.append(_detail_preview_note(length))
                table_rows = [
                    [index]
                    + [
                        _detail_scalar(array[index]) if index < len(array) else "not present"
                        for _, array in group
                    ]
                    for index in _detail_indices(length)
                ]
                lines.extend(_detail_table(["Index"] + [key for key, _ in group], table_rows))
        else:
            nested.extend(arrays)
        for key, item in nested:
            lines.extend(_detail_value(item, path + " / " + str(key)))
    elif isinstance(value, list):
        if not value:
            return lines + [r"\noindent []\par"]
        indices = _detail_indices(len(value))
        entries = [(index, value[index]) for index in indices]
        if len(value) > _DETAIL_PREVIEW_LIMIT:
            lines.append(_detail_preview_note(len(value)))
        if all(isinstance(item, dict) and item for _, item in entries):
            keys = list(dict.fromkeys(key for _, item in entries for key in item))
            if len(keys) <= 5 and all(
                not isinstance(entry, (dict, list)) and len(_detail_scalar(entry)) <= 100
                for _, item in entries
                for entry in item.values()
            ):
                rows = [
                    [index]
                    + [_detail_scalar(item[key]) if key in item else "not present" for key in keys]
                    for index, item in entries
                ]
                return lines + _detail_table(["Index"] + keys, rows)
        if path.endswith(" / limitations") and all(isinstance(item, str) for _, item in entries):
            lines.append(r"\begin{sknote}[Limitations]")
            for index, item in entries:
                lines.append(r"\noindent\textbf{" + str(index) + r".} " + _escape(item) + r"\par")
            return lines + [r"\end{sknote}"]
        if all(
            not isinstance(item, (dict, list)) and len(_detail_scalar(item)) <= 100
            for _, item in entries
        ):
            return lines + _detail_table(
                ["Index", "Value"],
                [[index, _detail_scalar(item)] for index, item in entries],
                field_values=True,
            )
        for index, item in entries:
            lines.extend(_detail_value(item, "%s [%d]" % (path, index)))
    else:
        lines.append(r"\noindent " + _escape(_detail_scalar(value)) + r"\par")
    return lines


def explain_appendix_latex(models):
    """Present model diagnostics as grouped tables and readable notes."""
    body = []
    for model in models:
        body.append(r"\section{Model: " + _escape(model["model_version"]) + "}")
        for name, result in model["diagnostics"].items():
            body.append(r"\subsection{" + _escape(name) + "}")
            body.extend(_detail_value(result, "Diagnostic details"))
    return body


def report_latex(
    markdown: str,
    task: str,
    title: str,
    subtitle: str,
    generated_at: str,
    *,
    inserts=None,
    appendix_latex=None,
) -> str:
    """Translate report Markdown to a branded LaTeX document."""
    body = _markdown_latex(markdown, inserts)
    if appendix_latex:
        body.extend(
            [
                r"\clearpage",
                r"\appendix",
                r"\section*{Detailed diagnostic output}",
                r"\addcontentsline{toc}{section}{Detailed diagnostic output}",
            ]
        )
        body.extend(appendix_latex)
    return "\n".join(
        [
            r"\documentclass[11pt,letterpaper]{article}",
            r"\usepackage{sk}",
            r"\usepackage{longtable,colortbl}",
            r"\skdoctype{Report}",
            r"\sktitle[HESurrogate]{" + _escape(title) + "}",
            r"\sksubtitle{" + _escape(subtitle) + "}",
            r"\skclient{" + _escape(task) + "}",
            r"\skauthor{HESurrogate}",
            r"\skversion{Generated report}",
            r"\skdate{" + _escape(generated_at) + "}",
            r"\begin{document}",
            r"\skcover",
            r"\tableofcontents",
            r"\clearpage",
            r"\sloppy",
            r"\begin{sknote}[Reading this report]",
            r"Figures are descriptive summaries, not evidence of causal effects. "
            r"Figure labels may be shortened. Refer to the tables, diagnostic limitations and "
            r"captions for scope and exclusions.",
            r"\end{sknote}",
            *body,
            r"\end{document}",
            "",
        ]
    )


def eda_latex(
    markdown: str, task: str, partition: str, generated_at: str, *, figures=None, sensitivity=None
) -> str:
    figures = figures or {}
    inserts = {
        ("Missingness", None): [
            r"\[ \text{Missing percentage}_j = 100\,\frac{n_{\mathrm{missing},j}}{n_{\mathrm{rows}}}"
            r"\quad (n_{\mathrm{rows}}>0) \]",
        ],
        ("Distributions", None): [
            r"\[ \operatorname{IQR} = Q_{0.75} - Q_{0.25} \]",
        ],
    }
    for section, name, caption in (
        (
            "Missingness",
            "figures/eda-missingness.pdf",
            "Highest missingness, up to 12 columns, using the full partition. Shortened labels end in an ellipsis.",
        ),
        (
            "Target composition",
            "figures/eda-target.pdf",
            "Target class counts over the full partition; at most 10 classes from the bounded composition are shown.",
        ),
        (
            "Distributions",
            "figures/eda-distributions.pdf",
            "First six numeric feature summaries from the profiled sample. Boxes show quartiles and median; whiskers show the sample minimum and maximum, not outlier fences. Each feature has its own scale.",
        ),
        (
            "Associations",
            "figures/eda-target-pearson.pdf",
            "Feature-target Pearson correlations on the profiled sample, up to 12 features ranked by absolute association. These describe association, not model importance or sensitivity.",
        ),
        (
            "Associations",
            "figures/eda-target-correlation-ratio.pdf",
            "Feature-target correlation ratios on the profiled sample, up to 12 features ranked by association. These describe association, not model importance or sensitivity.",
        ),
        (
            "Associations",
            "figures/eda-target-cramers-v.pdf",
            "Feature-target Cramer's V on the profiled sample, up to 12 features ranked by association. These describe association, not model importance or sensitivity.",
        ),
        (
            "Associations",
            "figures/eda-correlation.pdf",
            "Pearson correlations for up to 10 numeric features on the profiled sample, selected by strongest absolute pairwise correlation. Each pair uses its available rows; grey cells are unavailable or outside the capped pair list. Categorical and mixed pairs are excluded.",
        ),
        (
            "Associations",
            "figures/eda-sensitivity.pdf",
            "Sensitivity weights from the latest matching completed sensitivity job, up to 12 features ranked by absolute weight. Values describe a surrogate over generated input ranges, not feature-target correlation or causal effects.",
        ),
    ):
        if name in figures:
            inserts.setdefault((section, None), []).extend(figure_latex(name, caption))
    association_notes = inserts.setdefault(("Associations", None), [])
    if any(
        "figures/eda-target-" in name
        or name
        in {
            "figures/eda-correlation.pdf",
            "figures/eda-sensitivity.pdf",
        }
        for name in figures
    ):
        association_notes.append(
            r"\noindent Heatmap cell labels are rounded to two significant digits.\par"
        )
    if "figures/eda-correlation.pdf" not in figures:
        association_notes.append(
            r"\noindent No Pearson correlation heatmap is available for this partition.\par"
        )
    if sensitivity:
        protocol = sensitivity["evaluation_protocol"]
        excluded = ", ".join(item["column"] for item in protocol["excluded_columns"]) or "none"
        detail = (
            "Method: {}; job: {}; submitted: {}; partition: {}; "
            "dataset fingerprint: {}; rows used: {}; rows dropped: {}; excluded columns: {}.".format(
                sensitivity["method"],
                sensitivity["job_id"],
                sensitivity["created_at"],
                protocol["train_partition"],
                protocol["train_fingerprint"],
                protocol["row_count"],
                protocol["rows_dropped"],
                excluded,
            )
        )
        if "figures/eda-sensitivity.pdf" not in figures:
            detail += " No finite sensitivity weights are available to plot."
        association_notes.extend(
            [r"\begin{sknote}[Sensitivity provenance]", _escape(detail), r"\end{sknote}"]
        )
    else:
        association_notes.extend(
            [
                r"\begin{sknote}[Sensitivity unavailable]",
                r"No completed sensitivity job matches this partition, dataset fingerprint and active features. "
                r"Run sensitivity analysis for this partition to include its heatmap.",
                r"\end{sknote}",
            ]
        )
    return report_latex(
        markdown,
        task,
        "Statistical and Exploratory Data Analysis",
        f"Dataset {task}; partition {partition}",
        generated_at,
        inserts=inserts,
    )


def _cohort_cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "—"
        if value != 0.0 and (abs(value) < 1e-4 or abs(value) >= 1e5):
            return f"{value:.3e}"
        text = f"{value:.4f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


def _cohort_md_cell(value) -> str:
    return _cohort_cell(value).replace("|", r"\|").replace("\n", " ").strip()


def _cohort_md_table(headers, rows) -> str:
    def render_row(cells):
        return "| " + " | ".join(_cohort_md_cell(cell) for cell in cells) + " |"

    lines = [render_row(headers), "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend(render_row(row) for row in rows)
    return "\n".join(lines)


def cohort_markdown_report(payload, *, max_rows: int = 25) -> str:
    """Render a cohort EDA payload as a deterministic, self-contained Markdown report.

    The payload is the single source: the same dictionary renders to Markdown, JSON
    and the LaTeX/ZIP/PDF exports. The renderer never reads a clock — it echoes
    ``payload["generated_at"]`` — so re-rendering an identical payload is byte
    identical. Every section repeats its declared scope and the run limits, and the
    Claims and limitations section states what the report does *not* establish.
    """
    generated_at = str(payload.get("generated_at") or "")
    datasets = [str(name) for name in (payload.get("datasets") or [])]
    marginal = payload.get("marginal") or {}
    schema = payload.get("schema") or {}
    provenance = payload.get("provenance") or {}
    marginal_provenance = provenance.get("marginal") or {}
    quoted = ", ".join(f"`{name}`" for name in datasets)
    lines: list[str] = []
    lines.append(f"# Cohort EDA report — `{payload.get('task_name')}`")
    lines.append("")
    lines.append(f"- Generated: {generated_at} (UTC)")
    lines.append(f"- Datasets (in declaration order): {quoted}")
    lines.append(
        f"- Reference baseline: `{payload.get('reference')}`; target: `{payload.get('target')}`"
    )
    lines.append(
        f"- Correction: {marginal.get('correction')} at alpha "
        f"{_cohort_cell(marginal.get('alpha'))}; pairwise family size "
        f"{marginal.get('family_size')}; omnibus family size "
        f"{marginal.get('omnibus_family_size')}"
    )
    lines.append(
        "- Mode: plaintext client-side EDA; no model was trained, compiled or executed and "
        "no FHE/encrypted claim is implied."
    )
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    overview = payload.get("overview") or schema.get("overview") or []
    if overview:
        lines.append(
            _cohort_md_table(
                ["Dataset", "Rows", "Columns", "Duplicate rows", "Duplicate rate", "Schema hash"],
                [
                    [
                        f"`{row.get('dataset')}`",
                        row.get("rows"),
                        row.get("columns"),
                        row.get("duplicate_rows"),
                        row.get("duplicate_rate"),
                        str(row.get("schema_hash") or "")[:12],
                    ]
                    for row in overview[:max_rows]
                ],
            )
        )
    else:
        lines.append("No overview rows are available.")
    lines.append("")
    lines.append("## Schema")
    lines.append("")
    columns = schema.get("columns") or {}
    lines.append(
        f"- Common columns: {len(columns.get('common') or [])}; union: "
        f"{len(columns.get('union') or [])}."
    )
    for name in datasets:
        only = (columns.get("only") or {}).get(name) or []
        joined_only = ", ".join(only) if only else "none"
        lines.append(f"- Columns only in `{name}`: {joined_only}.")
    mismatches = schema.get("type_mismatches") or []
    if mismatches:
        lines.append("")
        lines.append("### Type mismatches")
        lines.append("")
        lines.append(
            _cohort_md_table(
                ["Column", "Kinds"],
                [
                    [
                        f"`{row.get('column')}`",
                        ", ".join(
                            f"{name}={_cohort_cell((row.get('types') or {}).get(name))}"
                            for name in datasets
                        ),
                    ]
                    for row in mismatches[:max_rows]
                ],
            )
        )
    missingness = schema.get("missingness") or []
    if missingness:
        lines.append("")
        lines.append("### Missingness")
        lines.append("")
        header = ["Column", "Role"] + [f"Missing `{name}`" for name in datasets]
        lines.append(
            _cohort_md_table(
                header,
                [
                    [
                        f"`{row.get('column')}`",
                        row.get("role"),
                        *[(row.get("datasets") or {}).get(name) for name in datasets],
                    ]
                    for row in missingness[:max_rows]
                ],
            )
        )
    target_block = schema.get("target") or {}
    composition = target_block.get("composition") or {}
    if target_block.get("column"):
        lines.append("")
        lines.append("### Target composition")
        lines.append("")
        composition_rows = []
        for name in datasets:
            block = composition.get(name)
            variation = (target_block.get("total_variation") or {}).get(name)
            if block is None:
                composition_rows.append([f"`{name}`", "absent", "—", "—", variation])
                continue
            shares = ", ".join(
                f"{label}: {_cohort_cell(share)}"
                for label, share in (block.get("shares") or {}).items()
            )
            composition_rows.append(
                [
                    f"`{name}`",
                    block.get("n"),
                    block.get("n_unique"),
                    shares,
                    variation,
                ]
            )
        lines.append(
            _cohort_md_table(
                ["Dataset", "Rows", "Classes", "Class shares", "Total variation vs reference"],
                composition_rows[:max_rows],
            )
        )
    ranges = schema.get("numeric_ranges") or []
    if ranges:
        lines.append("")
        lines.append("### Numeric ranges (FHE input brackets)")
        lines.append("")
        range_rows = []
        for entry in ranges[:max_rows]:
            for name in datasets:
                summary = (entry.get("datasets") or {}).get(name) or {}
                range_rows.append(
                    [
                        f"`{entry.get('column')}`",
                        f"`{name}`",
                        summary.get("count"),
                        summary.get("min"),
                        summary.get("max"),
                        (entry.get("outside_reference_share") or {}).get(name),
                    ]
                )
        lines.append(
            _cohort_md_table(
                ["Column", "Dataset", "Finite n", "Min", "Max", "Outside reference bracket"],
                range_rows[:max_rows],
            )
        )
    lines.append("")
    lines.append("## Marginal comparison")
    lines.append("")
    omnibus = marginal.get("omnibus") or []
    if omnibus:
        lines.append("### Omnibus tests")
        lines.append("")
        lines.append(
            _cohort_md_table(
                [
                    "Column",
                    "Kind",
                    "Test",
                    "Statistic",
                    "df",
                    "p",
                    "q",
                    "Effect",
                    "Significant",
                    "Reason",
                ],
                [
                    [
                        f"`{row.get('column')}`",
                        row.get("kind"),
                        row.get("test"),
                        row.get("statistic"),
                        row.get("df"),
                        row.get("raw_p"),
                        row.get("q_value"),
                        row.get("effect"),
                        row.get("significant"),
                        row.get("reason") or "",
                    ]
                    for row in omnibus[:max_rows]
                ],
            )
        )
    matrix_rows = (marginal.get("pairwise") or {}).get("matrix") or []
    if matrix_rows:
        lines.append("")
        lines.append("### Pairwise summary matrix")
        lines.append("")
        lines.append(
            "Cells show `flagged features / significant features` for the pair; the "
            "diagonal is self (no comparison)."
        )
        lines.append("")
        matrix_table = []
        for row in matrix_rows:
            cells = row.get("cells") or []
            matrix_table.append(
                [
                    f"`{row.get('dataset')}`",
                    *[
                        f"{cell.get('flagged_features')} / {cell.get('significant_features')}"
                        for cell in cells
                    ],
                ]
            )
        lines.append(
            _cohort_md_table(
                ["Dataset"] + [f"`{name}`" for name in datasets], matrix_table
            )
        )
    features = marginal.get("features") or []
    if features:
        lines.append("")
        lines.append("### Features across pairs")
        lines.append("")
        lines.append(
            _cohort_md_table(
                [
                    "Column",
                    "Kind",
                    "Flagged pairs",
                    "Max effect",
                    "Measure",
                    "Omnibus q",
                    "Flags",
                    "Reason",
                ],
                [
                    [
                        f"`{row.get('column')}`",
                        row.get("kind"),
                        row.get("flagged_pairs"),
                        row.get("max_effect"),
                        row.get("max_effect_measure"),
                        row.get("omnibus_q_value"),
                        ", ".join(row.get("flags") or []),
                        row.get("reason") or "",
                    ]
                    for row in features[:max_rows]
                ],
            )
        )
    flags = marginal.get("flags") or []
    if flags:
        lines.append("")
        lines.append("### Flagged pairs")
        lines.append("")
        lines.append(
            _cohort_md_table(
                ["Column", "Reference", "Current", "Flags"],
                [
                    [
                        f"`{row.get('column')}`",
                        f"`{row.get('reference')}`",
                        f"`{row.get('current')}`",
                        ", ".join(row.get("flags") or []),
                    ]
                    for row in flags[:max_rows]
                ],
            )
        )
    else:
        lines.append("")
        lines.append("No effect-size flags were raised.")
    lines.append("")
    joint = payload.get("joint")
    if joint:
        lines.append("## Joint structure")
        lines.append("")
        correlations = joint.get("correlations") or []
        if correlations:
            lines.append("### Correlation-structure tests")
            lines.append("")
            lines.append(
                _cohort_md_table(
                    [
                        "Reference",
                        "Current",
                        "n (ref/cur)",
                        "Frobenius",
                        "Max abs diff",
                        "p",
                        "Reason",
                    ],
                    [
                        [
                            f"`{row.get('reference')}`",
                            f"`{row.get('current')}`",
                            f"{row.get('n_reference')}/{row.get('n_current')}",
                            row.get("frobenius"),
                            row.get("max_abs_difference"),
                            row.get("raw_p"),
                            row.get("reason") or "",
                        ]
                        for row in correlations[:max_rows]
                    ],
                )
            )
        distances = joint.get("distance") or []
        if distances:
            lines.append("")
            lines.append("### Energy distance and RBF-MMD tests")
            lines.append("")
            lines.append(
                _cohort_md_table(
                    [
                        "Reference",
                        "Current",
                        "Energy",
                        "Energy p",
                        "MMD2",
                        "Bandwidth",
                        "MMD p",
                        "Reason",
                    ],
                    [
                        [
                            f"`{row.get('reference')}`",
                            f"`{row.get('current')}`",
                            (row.get("energy") or {}).get("statistic"),
                            (row.get("energy") or {}).get("raw_p"),
                            (row.get("mmd") or {}).get("statistic"),
                            (row.get("mmd") or {}).get("bandwidth"),
                            (row.get("mmd") or {}).get("raw_p"),
                            row.get("reason") or "",
                        ]
                        for row in distances[:max_rows]
                    ],
                )
            )
        permanova = joint.get("permanova") or {}
        lines.append("")
        lines.append("### PERMANOVA")
        lines.append("")
        lines.append(
            f"- Distance: {permanova.get('distance') or 'not available'}; datasets: "
            f"{permanova.get('n_datasets')}; rows: {permanova.get('n_total')}"
        )
        lines.append(
            f"- Statistic: {_cohort_cell(permanova.get('statistic'))}; df: "
            f"{permanova.get('df_between')}/{permanova.get('df_within')}; p: "
            f"{_cohort_cell(permanova.get('raw_p'))}; permutations: "
            f"{permanova.get('n_permutations')}; reason: {permanova.get('reason') or 'none'}"
        )
        if permanova.get("features"):
            features_text = ", ".join(f"`{column}`" for column in permanova["features"])
            lines.append(f"- Features: {features_text}")
        lines.append(
            "- PERMANOVA tests distance-geometry centroid differences and is not a pure "
            "covariance test."
        )
        pca = joint.get("pca") or {}
        lines.append("")
        lines.append("### Joint PCA")
        lines.append("")
        if pca.get("reason") is None:
            ratios = ", ".join(
                _cohort_cell(value) for value in (pca.get("explained_variance_ratio") or [])
            )
            lines.append(
                f"- Components: {pca.get('n_components')}; explained variance ratio: {ratios}"
            )
            pca_features = ", ".join(
                f"`{column}`" for column in (pca.get("features") or [])
            ) or "none"
            lines.append(f"- Features: {pca_features}")
        else:
            lines.append(f"- Not available: {pca.get('reason')}")
        lines.append("")
    support = payload.get("support")
    if support:
        lines.append("## Support and novelty")
        lines.append("")
        entries = support.get("support") or []
        if entries:
            lines.append(
                _cohort_md_table(
                    [
                        "Source",
                        "Target",
                        "Features",
                        "k",
                        "Outside rate",
                        "Source NN p95",
                        "Target median",
                        "kNN mean median",
                        "Reason",
                    ],
                    [
                        [
                            f"`{row.get('source')}`",
                            f"`{row.get('target')}`",
                            len(row.get("features") or []),
                            row.get("k"),
                            row.get("outside_rate"),
                            row.get("source_nn_p95"),
                            (row.get("target_to_source_quantiles") or {}).get("median"),
                            (row.get("target_knn_mean_quantiles") or {}).get("median"),
                            row.get("reason") or "",
                        ]
                        for row in entries[:max_rows]
                    ],
                )
            )
        else:
            lines.append("No support entries are available.")
        lines.append("")
    linkage = payload.get("linkage")
    if linkage:
        lines.append("## Linkage")
        lines.append("")
        lines.append(
            f"- Pair: `{linkage.get('left')}` (left) to `{linkage.get('right')}` (right)."
        )
        keys = linkage.get("keys") or {}
        dependencies = keys.get("inclusion_dependencies") or []
        if dependencies:
            lines.append("")
            lines.append("### Inclusion dependencies")
            lines.append("")
            lines.append(
                _cohort_md_table(
                    ["Child", "Parent", "Coverage", "Orphans", "Cardinality", "Jaccard"],
                    [
                        [
                            f"`{row.get('child_side')}.{row.get('child_column')}`",
                            f"`{row.get('parent_side')}.{row.get('parent_column')}`",
                            row.get("coverage"),
                            row.get("orphan_rows"),
                            row.get("cardinality"),
                            row.get("jaccard"),
                        ]
                        for row in dependencies[:max_rows]
                    ],
                )
            )
        renamed = keys.get("renamed_columns") or []
        if renamed:
            lines.append("")
            lines.append("### Renamed-column proposals")
            lines.append("")
            lines.append(
                _cohort_md_table(
                    [
                        "Left column",
                        "Right column",
                        "Name similarity",
                        "Value overlap",
                        "Reason",
                    ],
                    [
                        [
                            f"`{row.get('left_column')}`",
                            f"`{row.get('right_column')}`",
                            row.get("name_similarity"),
                            row.get("value_overlap"),
                            row.get("reason"),
                        ]
                        for row in renamed[:max_rows]
                    ],
                )
            )
        join = linkage.get("join")
        if join:
            left_block = join.get("left") or {}
            right_block = join.get("right") or {}
            fan = join.get("fan_out") or {}
            lines.append("")
            lines.append("### Exact join diagnostics")
            lines.append("")
            lines.append(
                f"- Joined rows: {join.get('joined_rows')}; cardinality: "
                f"{join.get('cardinality')}; left matched/unmatched: "
                f"{left_block.get('matched_rows')}/{left_block.get('unmatched_rows')}; "
                f"right matched/unmatched: "
                f"{right_block.get('matched_rows')}/{right_block.get('unmatched_rows')}"
            )
            lines.append(
                f"- Fan-out: max right rows per left row "
                f"{fan.get('max_right_rows_per_left_row')}; one-to-one: "
                f"{_cohort_cell(fan.get('one_to_one'))}"
            )
            conflicts = join.get("conflict_matrix") or []
            if conflicts:
                lines.append("")
                lines.append(
                    _cohort_md_table(
                        [
                            "Column",
                            "Comparable",
                            "Agree",
                            "Conflict",
                            "Agreement rate",
                            "Null mismatch",
                        ],
                        [
                            [
                                f"`{row.get('column')}`",
                                row.get("comparable_rows"),
                                row.get("agree_rows"),
                                row.get("conflict_rows"),
                                row.get("agree_rate"),
                                row.get("null_mismatch_rows"),
                            ]
                            for row in conflicts[:max_rows]
                        ],
                    )
                )
            leakage = join.get("leakage") or {}
            if leakage.get("flagged_columns"):
                lines.append("")
                lines.append(
                    _cohort_md_table(
                        ["Side", "Column", "Leakage reason"],
                        [
                            [
                                row.get("side"),
                                f"`{row.get('column')}`",
                                row.get("reason"),
                            ]
                            for row in leakage["flagged_columns"][:max_rows]
                        ],
                    )
                )
        lines.append("")
    lines.append("## Claims and limitations")
    lines.append("")
    lines.append(
        "- Plaintext, client-side development-time EDA only: no model was trained, "
        "compiled or executed, and no FHE/encrypted claim is made."
    )
    lines.append(
        "- A non-significant omnibus or pairwise test is not evidence of equality; "
        "the distributions need explicit equivalence bounds (e.g. TOST)."
    )
    lines.append(
        f"- Pairwise marginal p-values are corrected as one family (method: "
        f"{marginal.get('correction')}; family size: {marginal.get('family_size')}); "
        "omnibus and joint tests are separate families and joint pairwise p-values are "
        "uncorrected."
    )
    lines.append(
        "- Flags combine pre-registered effect-size thresholds with bootstrap CIs where "
        "available; PSI uses thresholds without a CI and is descriptive."
    )
    lines.append(
        "- PERMANOVA is a distance-geometry centroid test and can react to dispersion; "
        "it is not a pure covariance-equality test."
    )
    lines.append(
        "- Support rates describe feature-space overlap on complete-case rows and are "
        "sensitive to the row cap and scaling."
    )
    if linkage:
        lines.append(
            "- Linkage heuristics flag candidates for review; a high match rate does not "
            "validate a join semantically, and fuzzy/probabilistic record linkage is not "
            "included."
        )
    lines.append(
        "- Row and feature caps are recorded in Provenance; columns with too few finite "
        "values or too many levels are reported as reasons, not tested."
    )
    lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append(f"- Generated: {generated_at} (UTC)")
    lines.append(
        f"- Task: `{payload.get('task_name')}`; datasets: {quoted}; reference: "
        f"`{payload.get('reference')}`; target: `{payload.get('target')}`"
    )
    lines.append(
        f"- Seed: {marginal_provenance.get('seed', '—')}; max_rows: "
        f"{marginal_provenance.get('max_rows', '—')}; max_columns: "
        f"{marginal_provenance.get('max_columns', '—')}; bootstrap: "
        f"{marginal_provenance.get('bootstrap', '—')}; mc_reps: "
        f"{marginal_provenance.get('mc_reps', '—')}"
    )
    lines.append(
        f"- Pairwise family size: {marginal.get('family_size')}; omnibus family size: "
        f"{marginal.get('omnibus_family_size')}; PSI bins from reference deciles"
    )
    schema_provenance = schema.get("provenance") or {}
    lines.append(
        f"- Schema provenance: reference `{schema_provenance.get('reference')}`; mode "
        f"{schema_provenance.get('mode')}"
    )
    if joint:
        joint_provenance = joint.get("provenance") or {}
        lines.append(
            f"- Joint provenance: seed {joint_provenance.get('seed')}; permutations "
            f"{joint_provenance.get('n_permutations')}; kernel_max_rows "
            f"{joint_provenance.get('kernel_max_rows')}; row_cap "
            f"{joint_provenance.get('row_cap')}"
        )
    if support:
        support_provenance = support.get("provenance") or {}
        lines.append(
            f"- Support provenance: seed {support_provenance.get('seed')}; k "
            f"{support_provenance.get('k')}; max_support_rows "
            f"{support_provenance.get('max_support_rows')}; row_cap "
            f"{support_provenance.get('row_cap')}"
        )
    lines.append(
        f"- Payload timestamps: schema {schema_provenance.get('generated_at', '—')}; "
        f"marginal {marginal_provenance.get('generated_at', '—')}"
    )
    return "\n".join(lines) + "\n"


def cohort_eda_latex(markdown: str, task: str, generated_at: str, *, figures=None) -> str:
    """Wrap the cohort Markdown report in the branded LaTeX document with figures."""
    figures = figures or {}
    inserts = {}
    for section, name, caption in (
        (
            "Marginal comparison",
            "figures/cohort-pairwise-matrix.pdf",
            "Pairwise summary matrix: flagged and significant feature counts for every dataset pair; the diagonal is self.",
        ),
        (
            "Marginal comparison",
            "figures/cohort-top-effects.pdf",
            "Top features by maximum absolute pairwise effect (Cliff's delta for numeric, the larger of total variation and Cramer's V for categorical), up to ten features.",
        ),
        (
            "Joint structure",
            "figures/cohort-pca.pdf",
            "Joint PCA scores on pooled-standardized common numeric features (up to two components, capped rows per dataset).",
        ),
    ):
        if name in figures:
            inserts.setdefault((section, None), []).extend(figure_latex(name, caption))
    inserts.setdefault(("Marginal comparison", None), []).insert(
        0,
        r"\begin{sknote}[Multiplicity]"
        r"Pairwise marginal p-values are adjusted as one family across every feature and pair; "
        r"omnibus tests and joint permutation tests are separate families and joint pairwise "
        r"p-values are reported raw. A non-significant test is not evidence of equality."
        r"\end{sknote}",
    )
    return report_latex(
        markdown,
        task,
        "Multi-Dataset Cohort EDA",
        f"Task {task}",
        generated_at,
        inserts=inserts,
    )


def _figure_paths(figures):
    for name, content in (figures or {}).items():
        if not re.fullmatch(r"figures/[a-z0-9-]+\.pdf", name):
            raise ValueError(f"Invalid report figure path: {name!r}")
        yield name, content


def source_archive(
    source: str, markdown: str, *, data_json: str | None = None, figures=None
) -> bytes:
    """Package the report source and its style assets without retaining data."""
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as output:
        output.writestr("report.tex", source)
        output.writestr("report.md", markdown)
        if data_json is not None:
            output.writestr("results.json", data_json)
        for name, content in _figure_paths(figures):
            output.writestr(name, content)
        output.writestr(
            "README.txt",
            "Build report.tex twice with LuaLaTeX. The HESurrogate style requires "
            "Inter, Inter Display, and Fira Mono or Fira Code; Libertinus Math or "
            "Latin Modern Math; the TeX packages used by sk.sty; and longtable and colortbl.\n",
        )
        for name in ("sk.sty", "sk-brand.sty", "logo/sk-mark.tikz", "logo/cover-surface.tikz"):
            output.write(_TEMPLATE / name, name)
    return archive.getvalue()


def compile_report(source: str, *, figures=None) -> bytes:
    """Compile a PDF in a temporary directory, without retaining report data."""
    executable = shutil.which("lualatex")
    if executable is None:
        raise ReportCompilationError("LuaLaTeX is not installed or is not on PATH.")
    with tempfile.TemporaryDirectory(prefix="hesurrogate-report-") as directory:
        root = Path(directory)
        shutil.copytree(_TEMPLATE, root, dirs_exist_ok=True)
        (root / "report.tex").write_text(source, encoding="utf-8")
        for name, content in _figure_paths(figures):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        command = [
            executable,
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "report.tex",
        ]
        try:
            for _ in range(2):
                result = subprocess.run(
                    command,
                    cwd=root,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "TEXMFVAR": str(root / "texmf-var")},
                    timeout=120,
                    check=False,
                )
                if result.returncode:
                    logger.error(
                        "LaTeX report compilation failed: %s",
                        result.stdout.decode("utf-8", "replace")[-8000:],
                    )
                    raise ReportCompilationError("LaTeX compilation failed; check the server logs.")
        except subprocess.TimeoutExpired as exc:
            raise ReportCompilationError("LaTeX compilation timed out.") from exc
        return (root / "report.pdf").read_bytes()
