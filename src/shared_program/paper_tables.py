"""Format evaluation results into CSV, TSV, LaTeX, and Markdown publication tables.

Escapes LaTeX symbols, formats point estimates and paired bootstrap confidence
intervals, and exports side-by-side main benchmark comparisons, clinical sentinel
assimilation curves, intra-protein site divergence strata, and per-cohort
breakdowns. Ensures transparent, reproducible reporting of baseline and model
performance across tumor, normal, perturbation, and spatial assays.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


MAIN_TABLE_COLUMNS: List[str] = [
    "section",
    "dataset_or_holdout",
    "benchmark_item",
    "metric_type",
    "n_units",
    "n_features",
    "F0",
    "v1",
    "v2",
    "diff_v2_minus_v1",
    "ci95_v2_minus_v1",
    "diff_v2_minus_F0",
    "ci95_v2_minus_F0",
    "notes",
]

_TEX_ESCAPE_MAP: Dict[str, str] = {
    "\\": "\\textbackslash{}",
    "&": "\\&",
    "%": "\\%",
    "$": "\\$",
    "#": "\\#",
    "_": "\\_",
    "{": "\\{",
    "}": "\\}",
    "~": "\\textasciitilde{}",
    "^": "\\textasciicircum{}",
    "\u2212": "-",
    "\u2265": "$\\ge$",
    "\u2264": "$\\le$",
    "\u0394": "$\\Delta$",
}
_TEX_ESCAPE_RE = re.compile("|".join(re.escape(key) for key in _TEX_ESCAPE_MAP))


def _is_finite_num(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def fmt_num(v: Any, digits: int = 4, signed: bool = False) -> str:
    if not _is_finite_num(v):
        return "NA"
    fv = float(v)
    return f"{fv:+.{digits}f}" if signed else f"{fv:.{digits}f}"


def fmt_ci(lo: Any, hi: Any, digits: int = 4) -> str:
    if not (_is_finite_num(lo) and _is_finite_num(hi)):
        return "NA"
    return f"[{float(lo):+.{digits}f}, {float(hi):+.{digits}f}]"


def _tex_escape(val: Any) -> str:
    text = "" if val is None else str(val)
    return _TEX_ESCAPE_RE.sub(lambda match: _TEX_ESCAPE_MAP[match.group(0)], text)


def _fmt_main_metric_cell(val: Any) -> str:
    if _is_finite_num(val):
        return fmt_num(val, 4)
    if val is None or isinstance(val, (float, np.floating)):
        return "NA"
    return _tex_escape(val)


def make_main_row(
    *,
    section: str,
    dataset_or_holdout: str,
    benchmark_item: str,
    metric_type: str,
    n_units: int | str,
    n_features: int | str,
    f0: Any,
    v1: Any,
    v2: Any,
    v2_minus_v1_lo: Any = None,
    v2_minus_v1_hi: Any = None,
    v2_minus_f0_lo: Any = None,
    v2_minus_f0_hi: Any = None,
    diff_v2_v1_override: Any = None,
    diff_v2_f0_override: Any = None,
    notes: str = "",
    digits: int = 4,
) -> Dict[str, Any]:
    diff_v1 = (
        float(diff_v2_v1_override)
        if _is_finite_num(diff_v2_v1_override)
        else ((float(v2) - float(v1)) if (_is_finite_num(v2) and _is_finite_num(v1)) else float("nan"))
    )
    diff_f0 = (
        float(diff_v2_f0_override)
        if _is_finite_num(diff_v2_f0_override)
        else ((float(v2) - float(f0)) if (_is_finite_num(v2) and _is_finite_num(f0)) else float("nan"))
    )
    return {
        "section": section,
        "dataset_or_holdout": dataset_or_holdout,
        "benchmark_item": benchmark_item,
        "metric_type": metric_type,
        "n_units": n_units,
        "n_features": n_features,
        "F0": round(float(f0), digits) if _is_finite_num(f0) else "NA",
        "v1": round(float(v1), digits) if _is_finite_num(v1) else "NA",
        "v2": round(float(v2), digits) if _is_finite_num(v2) else "NA",
        "diff_v2_minus_v1": round(diff_v1, digits) if _is_finite_num(diff_v1) else "NA",
        "ci95_v2_minus_v1": fmt_ci(v2_minus_v1_lo, v2_minus_v1_hi, digits=digits),
        "diff_v2_minus_F0": round(diff_f0, digits) if _is_finite_num(diff_f0) else "NA",
        "ci95_v2_minus_F0": fmt_ci(v2_minus_f0_lo, v2_minus_f0_hi, digits=digits),
        "ci95_v2_minus_v1_lo": round(float(v2_minus_v1_lo), digits) if _is_finite_num(v2_minus_v1_lo) else "NA",
        "ci95_v2_minus_v1_hi": round(float(v2_minus_v1_hi), digits) if _is_finite_num(v2_minus_v1_hi) else "NA",
        "ci95_v2_minus_F0_lo": round(float(v2_minus_f0_lo), digits) if _is_finite_num(v2_minus_f0_lo) else "NA",
        "ci95_v2_minus_F0_hi": round(float(v2_minus_f0_hi), digits) if _is_finite_num(v2_minus_f0_hi) else "NA",
        "notes": notes,
    }


def _write_markdown_table(path: Path, title: str, subtitle: str, df: pd.DataFrame, cols: Sequence[str]) -> None:
    lines = [f"# {title}", ""]
    if subtitle:
        lines.extend([subtitle, ""])
    use_cols = [col for col in cols if col in df.columns]
    if df.empty or not use_cols:
        lines.append("_No rows generated._")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    header = "| " + " | ".join(use_cols) + " |"
    sep = "| " + " | ".join("---" for _ in use_cols) + " |"
    lines.extend([header, sep])
    for _, row in df[use_cols].iterrows():
        cells = []
        for col in use_cols:
            val = row[col]
            if isinstance(val, (float, np.floating)):
                cell_str = fmt_num(val, digits=4, signed=col.startswith("diff_"))
            elif val is None:
                cell_str = "NA"
            else:
                cell_str = str(val)
            cells.append(cell_str.replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_latex_main_table(path: Path, caption: str, label: str, df: pd.DataFrame) -> None:
    lines = [
        "% Auto-generated by shared_program/paper_tables.py (2,000 paired bootstrap draws)",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{llrrccccc}",
        "\\toprule",
        "Dataset / Holdout & Benchmark Metric & $N_{\\text{unit}}$ & $N_{\\text{feat}}$ & $F_0$ & $v1$ & $v2$ & $\\Delta(v2-v1)$ [95\\% CI] & $\\Delta(v2-F_0)$ [95\\% CI] \\\\",
        "\\midrule",
    ]
    if df.empty:
        lines.append("\\multicolumn{9}{c}{\\textit{No rows generated.}} \\\\")
    else:
        prev_sec: Optional[str] = None
        for _, row in df.iterrows():
            sec = str(row.get("section", ""))
            if prev_sec is not None and sec != prev_sec:
                lines.append("\\midrule")
            prev_sec = sec
            ds_lbl = _tex_escape(row.get("dataset_or_holdout", ""))
            bm_lbl = _tex_escape(row.get("benchmark_item", ""))
            nu = _tex_escape(row.get("n_units", ""))
            nf = _tex_escape(row.get("n_features", ""))
            f0_s = _fmt_main_metric_cell(row.get("F0", "NA"))
            v1_s = _fmt_main_metric_cell(row.get("v1", "NA"))
            v2_s = _fmt_main_metric_cell(row.get("v2", "NA"))

            dv1 = fmt_num(row.get("diff_v2_minus_v1"), 4, signed=True) if _is_finite_num(row.get("diff_v2_minus_v1")) else "NA"
            civ1 = str(row.get("ci95_v2_minus_v1", "NA"))
            col_dv1 = f"{dv1} {_tex_escape(civ1)}" if dv1 != "NA" else "NA"

            df0 = fmt_num(row.get("diff_v2_minus_F0"), 4, signed=True) if _is_finite_num(row.get("diff_v2_minus_F0")) else "NA"
            cif0 = str(row.get("ci95_v2_minus_F0", "NA"))
            col_df0 = f"{df0} {_tex_escape(cif0)}" if df0 != "NA" else "NA"

            lines.append(f"{ds_lbl} & {bm_lbl} & {nu} & {nf} & {f0_s} & {v1_s} & \\textbf{{{v2_s}}} & {col_dv1} & {col_df0} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_latex_generic_table(path: Path, caption: str, label: str, df: pd.DataFrame, cols: Sequence[str]) -> None:
    use_cols = [col for col in cols if col in df.columns]
    header_cols = use_cols if use_cols else (list(cols) if cols else ["status"])
    align = "l" * min(2, len(header_cols)) + "c" * max(0, len(header_cols) - 2)
    lines = [
        "% Auto-generated by shared_program/paper_tables.py",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(_tex_escape(col) for col in header_cols) + " \\\\",
        "\\midrule",
    ]
    if df.empty or not use_cols:
        lines.append(f"\\multicolumn{{{len(header_cols)}}}{{c}}{{\\textit{{No rows generated.}}}} \\\\")
    else:
        for _, row in df[use_cols].iterrows():
            vals = []
            for col in use_cols:
                val = row[col]
                if isinstance(val, (float, np.floating)):
                    vals.append(fmt_num(val, 4, signed=col.startswith("diff_")))
                elif val is None:
                    vals.append("NA")
                else:
                    vals.append(_tex_escape(val))
            lines.append(" & ".join(vals) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_table_quad(
    out_dir: Path,
    stem: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    display_cols: Sequence[str],
    title: str,
    subtitle: str,
    latex_caption: str,
    latex_label: str,
    is_main_table: bool = False,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(rows))
    csv_p = out_dir / f"{stem}.csv"
    tsv_p = out_dir / f"{stem}.tsv"
    tex_p = out_dir / f"{stem}.tex"
    md_p = out_dir / f"{stem}.md"

    df.to_csv(csv_p, index=False)
    df.to_csv(tsv_p, sep="\t", index=False)
    if is_main_table:
        _write_latex_main_table(tex_p, latex_caption, latex_label, df)
    else:
        _write_latex_generic_table(tex_p, latex_caption, latex_label, df, display_cols)
    _write_markdown_table(md_p, title, subtitle, df, display_cols)
    return {
        "csv": str(csv_p),
        "tsv": str(tsv_p),
        "tex": str(tex_p),
        "md": str(md_p),
    }


def generate_all_paper_tables(
    out_dir: Path,
    *,
    mode_tag: str,
    main_rows: Sequence[Mapping[str, Any]],
    sentinel_rows: Sequence[Mapping[str, Any]],
    divergence_rows: Sequence[Mapping[str, Any]],
    per_cohort_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, str]]:
    """Write all 4 publication table suites in CSV, TSV, LaTeX, and Markdown formats."""
    is_subset_check = mode_tag != "full_evaluation"
    title_suffix = "SubsetCheck Stand-Ins" if is_subset_check else "Final Holdout Evaluation"
    caption_suffix = (
        "SubsetCheck on Unlocked Stand-Ins"
        if is_subset_check
        else "One-Shot Final Evaluation on Four Holdouts"
    )

    sentinel_cols = [
        "dataset", "panel_type", "k_sentinels", "eval_scope",
        "n_patients", "n_eval_sites",
        "F0", "v1", "v2",
        "diff_v2_minus_v1", "ci95_v2_minus_v1",
        "diff_v2_minus_F0", "ci95_v2_minus_F0",
        "r_relative_row_demeaned_v2", "r_uncentered_cosine_v2", "locked_sentinel_sites",
    ]
    div_cols = [
        "dataset", "stratum_id", "stratum_description", "metric_mode",
        "n_units", "n_sites_or_parents",
        "F0", "v1", "v2",
        "diff_v2_minus_v1", "ci95_v2_minus_v1",
        "diff_v2_minus_F0", "ci95_v2_minus_F0",
    ]
    cohort_cols = [
        "suite", "stratum", "cohort_or_item", "sub_metric",
        "n_units", "n_features", "ood_gate",
        "F0", "v1", "v2",
        "diff_v2_minus_v1", "ci95_v2_minus_v1",
        "diff_v2_minus_F0", "ci95_v2_minus_F0",
        "extra_info",
    ]

    paths: Dict[str, Dict[str, str]] = {}
    paths["main_table"] = export_table_quad(
        out_dir,
        "PAPER_MAIN_TABLE",
        main_rows,
        display_cols=MAIN_TABLE_COLUMNS,
        title=f"SCP2000 v2 Main Benchmark Table -- {title_suffix}",
        subtitle=(
            "Side-by-side comparison of `F0`, `v1`, and `v2` across all holdouts, "
            "reporting `v2 - v1` and `v2 - F0` 2,000-draw paired bootstrap 95% confidence intervals."
        ),
        latex_caption=f"SCP2000 v2 Main Benchmark Table ({caption_suffix}): Side-by-side comparison of F0, v1, and v2 with 2,000-draw paired bootstrap 95% confidence intervals.",
        latex_label="tab:scp2000_v2_main",
        is_main_table=True,
    )
    paths["sentinel_curve"] = export_table_quad(
        out_dir,
        "PAPER_SENTINEL_ASSIMILATION_CURVE",
        sentinel_rows,
        display_cols=sentinel_cols,
        title=f"Clinical Sentinel Phosphosite Assimilation Curve (`k = 0, 3, 6, 12, 20`) -- {title_suffix}",
        subtitle="FIT-locked sentinel panel evaluated across all non-sentinel sites and parent-protein-disjoint sites.",
        latex_caption=f"Clinical Sentinel Phosphosite Assimilation Curve (k = 0, 3, 6, 12, 20; FIT-locked panel, {caption_suffix}).",
        latex_label="tab:scp2000_v2_sentinel_curve",
        is_main_table=False,
    )
    paths["divergence_6strata"] = export_table_quad(
        out_dir,
        "PAPER_DIVERGENCE_6STRATA_TABLE",
        divergence_rows,
        display_cols=div_cols,
        title=f"Unseen Phosphosites (`S1_without_F` / `S2_without_F`) and Six Divergence Strata -- {title_suffix}",
        subtitle="Evaluation of unseen phosphosites and all six intra-protein site divergence strata for `F0`, `v1`, and `v2`.",
        latex_caption=f"Unseen Phosphosites (S1/S2 without F) and Six Intra-Protein Site Divergence Strata ({caption_suffix}).",
        latex_label="tab:scp2000_v2_divergence_6strata",
        is_main_table=False,
    )
    paths["per_cohort_breakdown"] = export_table_quad(
        out_dir,
        "PAPER_PER_COHORT_BREAKDOWN",
        per_cohort_rows,
        display_cols=cohort_cols,
        title=f"Per-Cohort, Per-Pathway, and Per-Panel Breakdown -- {title_suffix}",
        subtitle="Granular breakdown across CPTAC studies, external adult and pediatric OOD cohorts, NAT and paired Tumor-NAT cohorts, perturbation pathways, and spatial panels.",
        latex_caption=f"Per-Cohort, Per-Pathway, and Per-Panel Granular Breakdown ({caption_suffix}).",
        latex_label="tab:scp2000_v2_per_cohort",
        is_main_table=False,
    )
    return paths
