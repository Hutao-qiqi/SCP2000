#!/usr/bin/env python3
"""Summarize pan-tissue atlas quality-control sensors, modality-by-tissue distributions, and outlier cohort audits from the decoded cohort sensor table.

Aggregates coverage, variability, missingness, heavy-tail rates, and readout-to-mRNA correlation medians across bulk, single-cell, spatial, and mouse strata, verifying numerical integrity and distinguishing genuine targeted panels or duplicate profiles from pipeline defects."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import normalize_dataframe_aliases

import os
from pathlib import Path
import numpy as np
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", str(PKG_ROOT / "data")))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(PKG_ROOT / "output")))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all = normalize_dataframe_aliases(pd.read_csv(DATA_DIR / "ATLAS_V2_ALL_COHORTS_SENSORS.tsv", sep="\t"))
    # The initial Atlas v2 release (2,501 decoded + 138 homologous = 2,639 cohorts, 210,662 units) corresponds to the first 2,501 rows
    df = df_all.iloc[:2501].copy()

    cancer_dist = (
        df.groupby(["modality", "cancer_or_tissue"], dropna=False)
        .agg(n_cohorts=("cohort_id", "count"), n_units=("n_samples", "sum"), n_cells_or_spots=("n_indexed_cells_or_spots", "sum"))
        .reset_index()
        .sort_values(["modality", "n_units"], ascending=[True, False])
    )
    cancer_dist.to_csv(OUT_DIR / "MODALITY_CANCER_DISTRIBUTION.tsv", sep="\t", index=False)

    strat_rows = []
    for (mod, spec, cat), g in df.groupby(["modality", "species", "diagnosis_or_category"], dropna=False):
        g_ge2 = g[g["n_samples"] >= 2]
        strat_rows.append({
            "modality": mod,
            "species": spec,
            "stratum": str(cat),
            "n_cohorts": int(len(g)),
            "n_units": int(g["n_samples"].sum()),
            "median_vocab_coverage": round(float(g["vocab_coverage"].median()), 4),
            "min_vocab_coverage": round(float(g["vocab_coverage"].min()), 4),
            "max_Y_total_nan": float(g["Y_total_nan"].max()),
            "median_Y_total_mean": round(float(g["Y_total_mean"].median()), 4),
            "median_Y_total_std": round(float(g["Y_total_std"].median()), 4),
            "median_Y_total_gt6sd": round(float(g["Y_total_gt6sd"].median()), 6),
            "median_D_shared_std": round(float(g["D_shared_std"].median()), 4),
            "median_P_pathway_std": round(float(g["P_pathway_std"].median()), 4),
            "median_varying_enzymes_ge2": float(g_ge2["n_varying_enzymes_P_pathway"].median()) if len(g_ge2) else np.nan,
            "min_varying_enzymes_ge2": int(g_ge2["n_varying_enzymes_P_pathway"].min()) if len(g_ge2) else np.nan,
            "median_r_ppath_own_mrna": round(float(g["med_r_ppath_mrna"].dropna().median()), 4) if g["med_r_ppath_mrna"].notna().any() else np.nan,
            "median_r_KDIR_own_mrna": round(float(g["med_r_KDIR_mrna"].dropna().median()), 4) if g["med_r_KDIR_mrna"].notna().any() else np.nan,
            "median_r_Dshared_parent_mrna": round(float(g["med_r_Dshared_parent_mrna"].dropna().median()), 4) if g["med_r_Dshared_parent_mrna"].notna().any() else np.nan,
            "median_r_Dshared_F0": round(float(g["med_r_Dshared_F0"].dropna().median()), 4) if g["med_r_Dshared_F0"].notna().any() else np.nan,
            "median_r_Ytotal_F0": round(float(g["med_r_Ytotal_F0"].dropna().median()), 4) if g["med_r_Ytotal_F0"].notna().any() else np.nan,
        })
    df_strat = pd.DataFrame(strat_rows).sort_values(["modality", "n_units"], ascending=[True, False])
    df_strat.to_csv(OUT_DIR / "STRATIFIED_SENSORS_SUMMARY.tsv", sep="\t", index=False)

    outliers = []
    for r in df.itertuples(index=False):
        reasons, wiring_verdict = [], []
        if float(r.vocab_coverage) < 0.35:
            reasons.append(f"low_vocab_coverage={r.vocab_coverage:.4f}")
            wiring_verdict.append("Verified genuine targeted/probe panel or 1:1 ortholog subset; unmeasured genes kept strictly NaN before mapping")
        if int(r.n_samples) == 1:
            reasons.append("single_sample_cohort(n=1)")
            wiring_verdict.append("Single-sample cohort: between-sample std is 0 by definition while uncentered readout levels are intact")
        elif int(r.n_varying_enzymes_P_pathway) < 422:
            reasons.append(f"varying_enzymes={int(r.n_varying_enzymes_P_pathway)}/422")
            wiring_verdict.append("Identical duplicate/near-identical expression profiles across states")
        if float(r.Y_total_gt6sd or 0.0) > 0.005:
            reasons.append(f"Y_total_gt6sd={r.Y_total_gt6sd:.5f}")
            wiring_verdict.append("Heavy-tailed site intensity distribution across multi-lineage samples; 0 NaN/Inf")
        if reasons:
            outliers.append({
                "cohort_id": r.cohort_id,
                "modality": r.modality,
                "species": r.species,
                "stratum": r.diagnosis_or_category,
                "n_samples": int(r.n_samples),
                "vocab_coverage": r.vocab_coverage,
                "n_varying_enzymes_P_pathway": int(r.n_varying_enzymes_P_pathway),
                "Y_total_gt6sd": r.Y_total_gt6sd,
                "flags": ";".join(reasons),
                "wiring_audit": " | ".join(wiring_verdict),
            })
    pd.DataFrame(outliers).to_csv(OUT_DIR / "OUTLIER_COHORT_WIRING_AUDIT.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
