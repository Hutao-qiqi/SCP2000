#!/usr/bin/env python3
"""Project the four spatial phospho-ecotype kinase signatures onto TCGA primary tumors and fit
cancer-type and clinical-stage stratified Breslow Cox proportional hazards models adjusted for
matched kinase mRNA expression. Reports hazard ratios, confidence intervals, likelihood-ratio
statistics, concordance-index deltas, and Benjamini-Hochberg adjusted probabilities linking
spatial signaling states to patient survival.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import h5py
import numpy as np
import pandas as pd
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parents[4]
for _p in (str(_REPO_ROOT / "analyses/_shared"), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_stratified_cox import fit_stratified_cox_fast


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


ECO_DEFS: List[tuple[str, List[str]]] = [
    ("Eco1_Proliferative_Malignant", ["CDK1", "CDK2", "CHEK1", "AURKB", "AURKA", "PLK1"]),
    ("Eco2_RTK_Epithelial_Remodeling", ["ERBB2", "EGFR", "FGFR1", "MET"]),
    ("Eco3_Immune_Cytotoxic_Niche", ["LCK", "ZAP70", "SYK", "JAK2"]),
    ("Eco4_Stromal_Angio_CAF_Niche", ["PTK2", "ROCK1", "MYLK", "PDGFRB", "PDGFRA", "TGFBR2"]),
]


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(arr[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum(1.0, ranked * float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = np.clip(adj[inv], 0.0, 1.0)
    return out


def _zscore_within_strata(vec: np.ndarray, strata: np.ndarray) -> np.ndarray:
    out = np.full(len(vec), np.nan, dtype=np.float64)
    for st in np.unique(strata):
        m = (strata == st) & np.isfinite(vec)
        if int(m.sum()) < 3:
            continue
        v = vec[m]
        sd = float(np.std(v, ddof=1))
        out[m] = (v - float(np.mean(v))) / (sd if sd > 1e-8 else 1.0)
    return out


def compute_tcga_ecotype_survival(
    tcga_clin_tsv: Path,
    atlas_h5: Path,
    enz_ref_tsv: Path,
    out_tsv: Path,
) -> pd.DataFrame:
    tcga = pd.read_csv(tcga_clin_tsv, sep="\t")
    emap = pd.read_csv(enz_ref_tsv, sep="\t")
    hgnc = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    h_idx = {}
    for i, g in enumerate(hgnc):
        h_idx.setdefault(g, i)

    with h5py.File(atlas_h5, "r") as hm:
        if "global_row" in tcga.columns:
            rows_global = tcga["global_row"].to_numpy(dtype=np.int64)
            yk = np.asarray(hm["Y_KSEA_422"][:], dtype=np.float64)[rows_global]
            mz = np.asarray(hm["mRNA_z_422"][:], dtype=np.float64)[rows_global]
        else:
            yk = np.asarray(hm["Y_KSEA_422"][:], dtype=np.float64)
            mz = np.asarray(hm["mRNA_z_422"][:], dtype=np.float64)
            assert len(yk) == len(tcga), f"Row count mismatch between {atlas_h5} ({len(yk)}) and {tcga_clin_tsv} ({len(tcga)})"

    cancer_col = "cancer_code" if "cancer_code" in tcga.columns else ("cancer_type" if "cancer_type" in tcga.columns else None)
    if cancer_col is not None:
        cancer_arr = tcga[cancer_col].fillna("UNK").astype(str).to_numpy()
    else:
        cancer_arr = np.full(len(tcga), "PANCAN", dtype=str)

    # Build clinical strata (cancer_code x stage x grade when available)
    strata_parts = [cancer_arr]
    if "stage_major" in tcga.columns:
        strata_parts.append(tcga["stage_major"].fillna("Unstaged").replace("", "Unstaged").astype(str).to_numpy())
    if "grade_num" in tcga.columns:
        strata_parts.append(tcga["grade_num"].fillna(-1).astype(int).astype(str).to_numpy())
    strata_key = np.array(["|".join(vals) for vals in zip(*strata_parts)], dtype=str)

    # Optional continuous clinical covariates (age, sex_male)
    clin_cov_cols: List[np.ndarray] = []
    if "age" in tcga.columns:
        age_v = pd.to_numeric(tcga["age"], errors="coerce").to_numpy(dtype=np.float64)
        if np.isfinite(age_v).mean() >= 0.80:
            age_v = np.where(np.isfinite(age_v), age_v, float(np.nanmedian(age_v)))
            clin_cov_cols.append((age_v - np.mean(age_v)) / max(float(np.std(age_v)), 1e-8))
    if "sex" in tcga.columns:
        sex_s = tcga["sex"].astype(str).str.upper()
        if sex_s.isin(["M", "F", "MALE", "FEMALE"]).mean() >= 0.80:
            clin_cov_cols.append(sex_s.isin(["M", "MALE"]).astype(np.float64).to_numpy())

    # Compute matched phospho KSEA & mRNA scores for all 4 spatial ecotypes
    eco_p_scores: Dict[str, np.ndarray] = {}
    eco_m_scores: Dict[str, np.ndarray] = {}
    for eco_nm, kins in ECO_DEFS:
        idxs = [h_idx[k] for k in kins if k in h_idx]
        if not idxs:
            raise ValueError(f"No kinases found in reference for {eco_nm}: {kins}")
        p_raw = np.nanmean(yk[:, idxs], axis=1)
        m_raw = np.nanmean(mz[:, idxs], axis=1)
        eco_p_scores[eco_nm] = _zscore_within_strata(p_raw, cancer_arr)
        eco_m_scores[eco_nm] = _zscore_within_strata(m_raw, cancer_arr)

    endpoints = []
    for ep, tc, ec in [
        ("OS", "OS_months", "OS_event"),
        ("PFI", "PFI_months", "PFI_event"),
        ("DSS", "DSS_months", "DSS_event"),
    ]:
        if tc in tcga.columns and ec in tcga.columns:
            endpoints.append((ep, tc, ec))
    if not endpoints:
        raise ValueError(f"No survival endpoint columns (OS_months/OS_event, PFI_months/PFI_event) found in {tcga_clin_tsv}")

    rows: List[Dict[str, Any]] = []
    for ep, tc, ec in endpoints:
        t_all = pd.to_numeric(tcga[tc], errors="coerce").to_numpy(dtype=np.float64)
        e_all = pd.to_numeric(tcga[ec], errors="coerce").to_numpy(dtype=np.float64)
        # Common complete-case patient mask across all 4 ecotypes so n_patients is consistent across rows
        ok_ep = np.isfinite(t_all) & np.isfinite(e_all) & (t_all > 0.0)
        for eco_nm, _ in ECO_DEFS:
            ok_ep &= np.isfinite(eco_p_scores[eco_nm]) & np.isfinite(eco_m_scores[eco_nm])
        n_pat = int(ok_ep.sum())
        n_ev = int(e_all[ok_ep].sum())
        n_ct = int(len(set(cancer_arr[ok_ep].tolist())))
        if n_pat < 30 or n_ev < 10:
            continue

        t_v = t_all[ok_ep]
        e_v = e_all[ok_ep].astype(np.int32)
        st_v = strata_key[ok_ep]
        cov_mat = np.column_stack([c[ok_ep] for c in clin_cov_cols]) if clin_cov_cols else np.empty((n_pat, 0), dtype=np.float64)

        ep_rows: List[Dict[str, Any]] = []
        for eco_nm, _ in ECO_DEFS:
            xp = eco_p_scores[eco_nm][ok_ep]
            xm = eco_m_scores[eco_nm][ok_ep]

            X_p = np.column_stack([xp, cov_mat]) if cov_mat.shape[1] else xp[:, None]
            X_m = np.column_stack([xm, cov_mat]) if cov_mat.shape[1] else xm[:, None]
            X_pm = np.column_stack([xp, xm, cov_mat]) if cov_mat.shape[1] else np.column_stack([xp, xm])

            f_p = fit_stratified_cox_fast(t_v, e_v, X_p, strata=st_v, compute_cindex=True)
            f_m = fit_stratified_cox_fast(t_v, e_v, X_m, strata=st_v, compute_cindex=True)
            f_pm = fit_stratified_cox_fast(t_v, e_v, X_pm, strata=st_v, compute_cindex=True)

            bp_u, sep_u, pp_u = float(f_p["beta"][0]), float(f_p["se"][0]), float(f_p["p"][0])
            bm_u, pm_u = float(f_m["beta"][0]), float(f_m["p"][0])
            bp_a, sep_a, pp_a = float(f_pm["beta"][0]), float(f_pm["se"][0]), float(f_pm["p"][0])
            bm_a, pm_a = float(f_pm["beta"][1]), float(f_pm["p"][1])

            lrt_stat = max(0.0, 2.0 * (float(f_pm["ll"]) - float(f_m["ll"])))
            lrt_p = float(stats.chi2.sf(lrt_stat, df=1))

            ep_rows.append({
                "endpoint": ep,
                "ecotype": eco_nm,
                "n_patients": n_pat,
                "n_events": n_ev,
                "n_cancer_types": n_ct,
                "phospho_HR_unadj": round(math.exp(bp_u), 4),
                "phospho_ci95_lo_unadj": round(math.exp(bp_u - 1.959964 * sep_u), 4),
                "phospho_ci95_hi_unadj": round(math.exp(bp_u + 1.959964 * sep_u), 4),
                "phospho_p_unadj": pp_u,
                "mRNA_HR_unadj": round(math.exp(bm_u), 4),
                "mRNA_p_unadj": pm_u,
                "phospho_HR_adj_mRNA": round(math.exp(bp_a), 4),
                "phospho_ci95_lo_adj_mRNA": round(math.exp(bp_a - 1.959964 * sep_a), 4),
                "phospho_ci95_hi_adj_mRNA": round(math.exp(bp_a + 1.959964 * sep_a), 4),
                "phospho_p_adj_mRNA": pp_a,
                "mRNA_HR_adj_phospho": round(math.exp(bm_a), 4),
                "mRNA_p_adj_phospho": pm_a,
                "c_index_phospho_plus_mRNA": round(float(f_pm["c_index"]), 4),
                "c_index_mRNA_only": round(float(f_m["c_index"]), 4),
                "delta_c_index": round(float(f_pm["c_index"]) - float(f_m["c_index"]), 4),
                "lrt_chi2_phospho_over_mRNA": round(lrt_stat, 4),
                "lrt_p_phospho_over_mRNA": lrt_p,
            })

        df_ep = pd.DataFrame(ep_rows)
        df_ep["phospho_bh_fdr_q_adj_mRNA"] = np.round(bh_fdr(df_ep["phospho_p_adj_mRNA"].to_numpy()), 6)
        df_ep["lrt_bh_fdr_q"] = np.round(bh_fdr(df_ep["lrt_p_phospho_over_mRNA"].to_numpy()), 6)
        rows.extend(df_ep.to_dict("records"))

    df_out = pd.DataFrame(rows)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_tsv, sep="\t", index=False)
    print(f"[TABLE3_TCGA Survival -> {out_tsv}] ({len(df_out)} rows)")
    print(df_out[["endpoint", "ecotype", "n_patients", "n_events", "phospho_HR_adj_mRNA", "phospho_p_adj_mRNA", "phospho_bh_fdr_q_adj_mRNA", "delta_c_index"]].to_string(index=False))
    return df_out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = _scp2000_raw_cohorts_root()
    repo_root = Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description="Generate TABLE3_TCGA_ECOTYPE_SURVIVAL.tsv via cancer-stratified Cox regression.")
    ap.add_argument("--tcga-clin", type=Path, default=next((c for c in [
        Path(os.environ.get("REPRO_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "tcga_primary_clinical_survival.tsv",
        root / "experiments/bulk/atlas_programs/tcga_primary_clinical_survival.tsv",
        repo_root / "analyses/fig1_atlas_benchmarks/signaling_programs_tcga/data/tcga_primary_clinical_survival.tsv",
        root / "release/repro_20261130/11_signaling_programs_and_tcga_survival/data/tcga_primary_clinical_survival.tsv",
    ] if c.is_file()), root / "experiments/bulk/atlas_programs/tcga_primary_clinical_survival.tsv"), help="TCGA primary clinical survival TSV")
    ap.add_argument("--atlas-h5", type=Path, default=next((c for c in [Path(os.environ.get("REPRO_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))) / "atlas_210662_matrices.h5", root / "experiments/bulk/atlas_programs/atlas_210662_matrices.h5", repo_root / "analyses/fig1_atlas_benchmarks/signaling_programs_tcga/data/atlas_210662_matrices.h5", root / "release/repro_20261130/11_signaling_programs_and_tcga_survival/data/atlas_210662_matrices.h5"] if c.is_file()), root / "experiments/bulk/atlas_programs/atlas_210662_matrices.h5"), help="Atlas v2 KSEA + mRNA HDF5 matrix")
    ap.add_argument("--enz-ref", type=Path, default=repo_root / "src/shared_program/kinase_hgnc_reference.tsv", help="422-kinase HGNC reference TSV")
    ap.add_argument("--out-tsv", type=Path, default=Path(__file__).resolve().parents[1] / "output/tables/TABLE3_TCGA_ECOTYPE_SURVIVAL.tsv", help="Output TABLE3_TCGA survival TSV")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    compute_tcga_ecotype_survival(args.tcga_clin, args.atlas_h5, args.enz_ref, args.out_tsv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
