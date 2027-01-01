#!/usr/bin/env python3
"""Run multivariable stratified Cox survival analyses and nested likelihood-ratio tests across TCGA pan-cancer and per-cancer cohorts and the JAVELIN Renal 101 trial.

Compares predicted signaling activity, matched kinase mRNA, and substrate protein abundance head to head, reporting conditional hazard ratios and mRNA-matched survival contrasts to isolate post-transcriptional prognostic signal."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_reference_file

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"

import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats

warnings.filterwarnings("ignore")

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_ROOT = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
WORK_CACHE = OUT_ROOT / "_work_cache"
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
ENZ_MAP_TSV = resolve_reference_file("kinase_hgnc_reference.tsv", DATA_DIR)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_stratified_cox import fit_stratified_cox_fast


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1, dtype=np.float64)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1.0)
    out[ok] = tmp
    return out


def conditional_sd(y: np.ndarray, Z: np.ndarray) -> float:
    """Compute SD of residual of y projected orthogonal to [1, Z] (pure scale scalar > 0 for conditional HR reporting)."""
    A = np.column_stack([np.ones(len(y)), Z])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    return max(float(np.std(res, ddof=1)), 1e-6)


def nested_cox_full(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    target_col: str,
    clin_covs: Sequence[str],
    mrna_col: str,
    f0_col: str,
    strata_cols: Optional[Sequence[str]] = None,
    compute_cindex: bool = True,
) -> Dict[str, Any]:
    """Fit:
      1) Clinical + PredActivity (marginal clinical-adjusted HR per 1 SD & C-index)
      2) Clinical + mRNA (head-to-head mRNA HR per 1 SD & C-index)
      3) Clinical + F0 (head-to-head F0 HR per 1 SD & C-index)
      4) Base = [Clinical + mRNA + F0] vs Full = [Clinical + mRNA + F0 + PredActivity]:
         exact nested LRT chi2, LRT p, delta C-index, AND conditional-SD HR (per 1 SD of PredActivity | mRNA, F0)!
    """
    s_cols = list(strata_cols) if strata_cols else []
    req = [time_col, event_col, target_col, mrna_col, f0_col] + list(clin_covs) + s_cols
    sub = df[req].dropna().copy()
    sub = sub[(sub[time_col] > 0) & (sub[event_col].isin([0, 1]))]
    n = len(sub)
    ev = int(sub[event_col].sum())
    if n < 35 or ev < 14:
        return {"valid": False, "n": n, "events": ev}

    t_arr = sub[time_col].to_numpy(dtype=np.float64)
    e_arr = sub[event_col].to_numpy(dtype=np.int32)
    st_arr = sub[s_cols].astype(str).agg("__".join, axis=1).to_numpy(dtype=str) if s_cols else None

    x_e = sub[target_col].to_numpy(dtype=np.float64)
    x_m = sub[mrna_col].to_numpy(dtype=np.float64)
    x_f = sub[f0_col].to_numpy(dtype=np.float64)
    sd_e, sd_m, sd_f = float(np.std(x_e, ddof=1)), float(np.std(x_m, ddof=1)), float(np.std(x_f, ddof=1))
    if sd_e < 1e-7:
        return {"valid": False, "n": n, "events": ev}

    clin_mats = []
    for c in clin_covs:
        vc = sub[c].to_numpy(dtype=np.float64)
        sdc = float(np.std(vc, ddof=1))
        if sdc > 1e-7:
            clin_mats.append(vc / sdc if len(np.unique(vc)) > 2 else vc)

    # Head-to-head clinical-adjusted single-readout models
    Xe_clin = np.column_stack([x_e / sd_e] + clin_mats) if clin_mats else (x_e / sd_e)[:, None]
    me_clin = fit_stratified_cox_fast(t_arr, e_arr, Xe_clin, strata=st_arr, compute_cindex=compute_cindex)
    hr_clin_e = math.exp(float(me_clin["beta"][0])) if me_clin["converged"] else np.nan
    p_clin_e = float(me_clin["p"][0]) if me_clin["converged"] else np.nan
    c_clin_e = float(me_clin["c_index"]) if me_clin["converged"] else np.nan

    if sd_m > 1e-7:
        Xm_clin = np.column_stack([x_m / sd_m] + clin_mats) if clin_mats else (x_m / sd_m)[:, None]
        mm_clin = fit_stratified_cox_fast(t_arr, e_arr, Xm_clin, strata=st_arr, compute_cindex=compute_cindex)
        hr_clin_m = math.exp(float(mm_clin["beta"][0])) if mm_clin["converged"] else np.nan
        p_clin_m = float(mm_clin["p"][0]) if mm_clin["converged"] else np.nan
        c_clin_m = float(mm_clin["c_index"]) if mm_clin["converged"] else np.nan
    else:
        hr_clin_m, p_clin_m, c_clin_m = np.nan, np.nan, np.nan

    if sd_f > 1e-7:
        Xf_clin = np.column_stack([x_f / sd_f] + clin_mats) if clin_mats else (x_f / sd_f)[:, None]
        mf_clin = fit_stratified_cox_fast(t_arr, e_arr, Xf_clin, strata=st_arr, compute_cindex=compute_cindex)
        hr_clin_f = math.exp(float(mf_clin["beta"][0])) if mf_clin["converged"] else np.nan
        p_clin_f = float(mf_clin["p"][0]) if mf_clin["converged"] else np.nan
        c_clin_f = float(mf_clin["c_index"]) if mf_clin["converged"] else np.nan
    else:
        hr_clin_f, p_clin_f, c_clin_f = np.nan, np.nan, np.nan

    # Nested joint model: Base = [Clinical + mRNA + F0] vs Full = [Clinical + mRNA + F0 + PredActivity]
    mf_cols = []
    raw_mf = []
    if sd_m > 1e-7:
        mf_cols.append(x_m / sd_m)
        raw_mf.append(x_m)
    if sd_f > 1e-7:
        mf_cols.append(x_f / sd_f)
        raw_mf.append(x_f)

    sd_cond = conditional_sd(x_e, np.column_stack(raw_mf)) if raw_mf else sd_e
    xe_cond_scaled = x_e / sd_cond  # Positive scalar unit = 1 conditional SD (ZERO mean subtraction!)

    base_all = clin_mats + mf_cols
    X0 = np.column_stack(base_all)
    X1 = np.column_stack([xe_cond_scaled] + base_all)

    m0 = fit_stratified_cox_fast(t_arr, e_arr, X0, strata=st_arr, compute_cindex=compute_cindex)
    m1 = fit_stratified_cox_fast(t_arr, e_arr, X1, strata=st_arr, compute_cindex=compute_cindex)
    if not (m0["converged"] and m1["converged"]):
        return {"valid": False, "n": n, "events": ev}

    lrt_chi2 = max(0.0, 2.0 * float(m1["ll"] - m0["ll"]))
    lrt_p = float(stats.chi2.sf(lrt_chi2, df=1))
    b1, se1 = float(m1["beta"][0]), float(m1["se"][0])
    hr_cond = math.exp(b1)
    ci_lo = math.exp(b1 - 1.959964 * se1)
    ci_hi = math.exp(b1 + 1.959964 * se1)

    c0 = float(m0["c_index"]) if compute_cindex else np.nan
    c1 = float(m1["c_index"]) if compute_cindex else np.nan

    return {
        "valid": True,
        "n": n,
        "events": ev,
        "clin_adj_hr_pred": round(hr_clin_e, 4),
        "clin_adj_p_pred": p_clin_e,
        "clin_adj_c_pred": round(c_clin_e, 4) if math.isfinite(c_clin_e) else np.nan,
        "clin_adj_hr_mrna": round(hr_clin_m, 4) if math.isfinite(hr_clin_m) else np.nan,
        "clin_adj_p_mrna": p_clin_m,
        "clin_adj_c_mrna": round(c_clin_m, 4) if math.isfinite(c_clin_m) else np.nan,
        "clin_adj_hr_f0": round(hr_clin_f, 4) if math.isfinite(hr_clin_f) else np.nan,
        "clin_adj_p_f0": p_clin_f,
        "clin_adj_c_f0": round(c_clin_f, 4) if math.isfinite(c_clin_f) else np.nan,
        "joint_hr_per_cond_sd": round(hr_cond, 4),
        "joint_ci95_lo": round(ci_lo, 4),
        "joint_ci95_hi": round(ci_hi, 4),
        "joint_wald_p": float(m1["p"][0]),
        "lrt_chi2_beyond_clin_mrna_f0": round(lrt_chi2, 3),
        "lrt_p_beyond_clin_mrna_f0": lrt_p,
        "c_index_clin_mrna_f0": round(c0, 4) if math.isfinite(c0) else np.nan,
        "c_index_full": round(c1, 4) if math.isfinite(c1) else np.nan,
        "delta_c_index": round(c1 - c0, 4) if (math.isfinite(c0) and math.isfinite(c1)) else np.nan,
    }


def km_two_group_summary(df: pd.DataFrame, time_col: str, event_col: str, high_mask: np.ndarray) -> Dict[str, Any]:
    t = df[time_col].to_numpy(dtype=np.float64)
    e = df[event_col].to_numpy(dtype=np.float64)
    h = high_mask.astype(np.float64)
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0.0, 1.0]) & np.isfinite(h)
    t, e, h = t[ok], e[ok].astype(np.int32), h[ok]
    hi, lo = (h == 1.0), (h == 0.0)
    if hi.sum() < 10 or lo.sum() < 10 or (e[hi].sum() + e[lo].sum()) < 8:
        return {"valid": False}
    km_hi = KaplanMeierFitter().fit(t[hi], e[hi])
    km_lo = KaplanMeierFitter().fit(t[lo], e[lo])
    med_hi = float(km_hi.median_survival_time_)
    med_lo = float(km_lo.median_survival_time_)
    lr = logrank_test(t[hi], t[lo], event_observed_A=e[hi], event_observed_B=e[lo])
    cph = fit_stratified_cox_fast(t, e, h[:, None], strata=None, l2_reg=1e-7, compute_cindex=False)
    b0, se0 = float(cph["beta"][0]), float(cph["se"][0])
    return {
        "valid": True,
        "n_high": int(hi.sum()),
        "events_high": int(e[hi].sum()),
        "median_high_months": round(med_hi, 2) if math.isfinite(med_hi) else np.inf,
        "n_low": int(lo.sum()),
        "events_low": int(e[lo].sum()),
        "median_low_months": round(med_lo, 2) if math.isfinite(med_lo) else np.inf,
        "hr_high_vs_low": round(math.exp(b0), 4),
        "ci95_lo": round(math.exp(b0 - 1.959964 * se0), 4),
        "ci95_hi": round(math.exp(b0 + 1.959964 * se0), 4),
        "logrank_p": float(lr.p_value),
    }


def mrna_matched_decile_split(pred_vec: np.ndarray, mrna_vec: np.ndarray, n_bins: int = 10) -> np.ndarray:
    q = min(n_bins, max(2, len(mrna_vec) // 20))
    bins = pd.qcut(mrna_vec, q=q, labels=False, duplicates="drop")
    high = np.zeros(len(pred_vec), dtype=bool)
    for b in np.unique(bins):
        sel = np.flatnonzero(bins == b)
        med = np.median(pred_vec[sel])
        high[sel] = pred_vec[sel] > med
    return high


def main() -> int:
    t0 = time.time()
    emap = pd.read_csv(ENZ_MAP_TSV, sep="\t")
    hgnc = emap["hgnc_symbol"].astype(str).tolist()
    kdir_nm = emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"].astype(str).tolist()
    h_to_j = {h: i for i, h in enumerate(hgnc)}
    for i, en in enumerate(kdir_nm):
        h_to_j[en] = i

    tcga = pd.read_csv(DATA_DIR / "tcga_primary_clinical_survival.tsv", sep="\t")
    rows_global = tcga["global_row"].to_numpy(dtype=np.int64)

    with h5py.File(DATA_DIR / "atlas_210662_matrices.h5", "r") as hm:
        E_tcga = np.asarray(hm["Y_KSEA_422"][:], dtype=np.float32)[rows_global]
        mRNA_tcga = np.asarray(hm["mRNA_z_422"][:], dtype=np.float32)[rows_global]
        F0_tcga = np.asarray(hm["F0_sub_422"][:], dtype=np.float32)[rows_global]

    with h5py.File(WORK_CACHE / "atlas_and_clinical_program_scores.h5", "r") as hp:
        prog_zh = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_zh"][:]]
        prog_en = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_en"][:]]
        S_E = np.asarray(hp["atlas_S_KDIR"][:], dtype=np.float32)[rows_global]
        S_M = np.asarray(hp["atlas_S_mRNA_z"][:], dtype=np.float32)[rows_global]
        S_F = np.asarray(hp["atlas_S_F0_sub"][:], dtype=np.float32)[rows_global]

    with h5py.File(DATA_DIR / "tcga_9359_key_sites_ytotal_f0.h5", "r") as hs:
        site_labels = [x.decode() if isinstance(x, bytes) else str(x) for x in hs["site_labels"][:]]
        site_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in hs["site_genes"][:]]
        Y_sites = np.asarray(hs["Y_total"][:], dtype=np.float32)
        F0_sites = np.asarray(hs["F0"][:], dtype=np.float32)
        M_sites = np.asarray(hs["parent_mRNA_z"][:], dtype=np.float32)

    tcga["sex_male"] = np.where(tcga["sex"].isin(["M", "F"]), (tcga["sex"] == "M").astype(float), np.nan)
    tcga["stage_stratum"] = tcga["stage_major"].fillna("Unstaged").replace("", "Unstaged")
    tcga["grade_stratum"] = tcga["grade_num"].fillna(-1).astype(int).astype(str)
    stage_num_map = {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0}
    tcga["stage_num"] = tcga["stage_major"].map(stage_num_map)
    for st in ("II", "III", "IV"):
        tcga[f"stage_is_{st}"] = np.where(tcga["stage_num"].notna(), (tcga["stage_major"] == st).astype(float), np.nan)

    for j in range(8):
        tcga[f"SP{j+1}_KDIR"] = S_E[:, j]
        tcga[f"SP{j+1}_mRNA"] = S_M[:, j]
        tcga[f"SP{j+1}_F0"] = S_F[:, j]

    # 1. Enrich TABLE2A (Pan-Cancer Multivariable Cox with Conditional-SD HR & Head-to-Head mRNA/F0)
    pancan_rows = []
    staged_df = tcga[tcga["stage_num"].notna()].copy()
    for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
        for j in range(8):
            pid = f"SP{j+1}"
            r_all = nested_cox_full(
                tcga, t_col, e_col, f"{pid}_KDIR", ["age", "sex_male"], f"{pid}_mRNA", f"{pid}_F0",
                strata_cols=["cancer_code", "stage_stratum", "grade_stratum"], compute_cindex=True,
            )
            r_st = nested_cox_full(
                staged_df, t_col, e_col, f"{pid}_KDIR", ["age", "sex_male", "stage_is_II", "stage_is_III", "stage_is_IV"],
                f"{pid}_mRNA", f"{pid}_F0", strata_cols=["cancer_code", "grade_stratum"], compute_cindex=True,
            )
            if r_all["valid"]:
                pancan_rows.append({
                    "endpoint": ep_name,
                    "program_id": pid,
                    "program_name_zh": prog_zh[j],
                    "program_name_en": prog_en[j],
                    "all_n": r_all["n"],
                    "all_events": r_all["events"],
                    "clin_adj_hr_pred": r_all["clin_adj_hr_pred"],
                    "clin_adj_p_pred": r_all["clin_adj_p_pred"],
                    "clin_adj_hr_mrna": r_all["clin_adj_hr_mrna"],
                    "clin_adj_hr_f0": r_all["clin_adj_hr_f0"],
                    "all_joint_hr_per_cond_sd": r_all["joint_hr_per_cond_sd"],
                    "all_joint_ci95_lo": r_all["joint_ci95_lo"],
                    "all_joint_ci95_hi": r_all["joint_ci95_hi"],
                    "all_lrt_chi2": r_all["lrt_chi2_beyond_clin_mrna_f0"],
                    "all_lrt_p": r_all["lrt_p_beyond_clin_mrna_f0"],
                    "all_delta_c": r_all["delta_c_index"],
                    "staged_n": r_st.get("n", np.nan),
                    "staged_events": r_st.get("events", np.nan),
                    "staged_joint_hr_per_cond_sd": r_st.get("joint_hr_per_cond_sd", np.nan),
                    "staged_joint_ci95_lo": r_st.get("joint_ci95_lo", np.nan),
                    "staged_joint_ci95_hi": r_st.get("joint_ci95_hi", np.nan),
                    "staged_lrt_chi2": r_st.get("lrt_chi2_beyond_clin_mrna_f0", np.nan),
                    "staged_lrt_p": r_st.get("lrt_p_beyond_clin_mrna_f0", np.nan),
                    "staged_delta_c": r_st.get("delta_c_index", np.nan),
                })
    df_2a = pd.DataFrame(pancan_rows)
    for ep in ("OS", "PFI"):
        m_ep = df_2a["endpoint"] == ep
        df_2a.loc[m_ep, "staged_fdr"] = bh_fdr(df_2a.loc[m_ep, "staged_lrt_p"])
    df_2a.to_csv(OUT_ROOT / "tables/TABLE2A_TCGA_PANCANCER_MULTIVARIABLE_COX.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Saved TABLE2A:")
    print(df_2a[["endpoint", "program_id", "clin_adj_hr_pred", "clin_adj_p_pred", "staged_joint_hr_per_cond_sd", "staged_joint_ci95_lo", "staged_joint_ci95_hi", "staged_lrt_chi2", "staged_lrt_p", "staged_delta_c"]].to_string(index=False), flush=True)

    # 2. Enrich TABLE2B (Per-Cancer Multivariable Cox with Conditional-SD HR & Head-to-Head mRNA/F0)
    cancer_markers = {
        "KIRC": ["mut_VHL", "mut_PBRM1", "mut_BAP1", "mut_SETD2"],
        "LUAD": ["mut_EGFR", "mut_KRAS", "mut_STK11", "mut_TP53"],
        "LGG": ["mut_IDH1_2", "mut_TP53"],
        "GBM": ["mut_IDH1_2", "mut_EGFR", "mut_PTEN", "mut_TP53"],
        "BRCA": ["mut_PIK3CA", "mut_TP53"],
        "LIHC": ["mut_TP53", "mut_CTNNB1"],
        "PAAD": ["mut_KRAS", "mut_TP53", "mut_CDKN2A"],
        "COAD": ["mut_APC", "mut_KRAS", "mut_BRAF", "mut_TP53"],
        "SKCM": ["mut_BRAF", "mut_PTEN"],
        "THCA": ["mut_BRAF"],
        "BLCA": ["mut_TP53", "mut_PIK3CA", "mut_RB1"],
        "HNSC": ["mut_TP53", "mut_PIK3CA"],
        "UCEC": ["mut_PTEN", "mut_PIK3CA", "mut_TP53"],
        "LAML": ["mut_FLT3", "mut_NPM1", "mut_IDH1_2", "mut_TP53"],
    }
    pc_rows = []
    for cc, cdf in tcga.groupby("cancer_code"):
        if len(cdf) < 60:
            continue
        for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
            vep = cdf[cdf[t_col].notna() & cdf[e_col].isin([0, 1])]
            if len(vep) < 60 or vep[e_col].sum() < 18:
                continue
            covs = ["age"]
            if vep["sex_male"].nunique() > 1:
                covs.append("sex_male")
            if vep["stage_num"].notna().sum() >= 45 and vep["stage_num"].nunique() >= 2:
                covs.append("stage_num")
            if vep["grade_num"].notna().sum() >= 45 and vep["grade_num"].nunique() >= 2:
                covs.append("grade_num")
            extra_m = [m for m in cancer_markers.get(cc, []) if vep[m].notna().mean() >= 0.8 and vep[m].std() > 0.05]
            covs_full = covs + extra_m
            for j in range(8):
                pid = f"SP{j+1}"
                r = nested_cox_full(vep, t_col, e_col, f"{pid}_KDIR", covs_full, f"{pid}_mRNA", f"{pid}_F0", compute_cindex=True)
                if r["valid"]:
                    pc_rows.append({
                        "cancer_code": cc,
                        "endpoint": ep_name,
                        "program_id": pid,
                        "program_name_zh": prog_zh[j],
                        "program_name_en": prog_en[j],
                        "covariates_controlled": "+".join(covs_full + ["mRNA", "F0"]),
                        **{k: r[k] for k in (
                            "n", "events", "clin_adj_hr_pred", "clin_adj_p_pred", "clin_adj_c_pred",
                            "clin_adj_c_mrna", "clin_adj_c_f0", "joint_hr_per_cond_sd", "joint_ci95_lo", "joint_ci95_hi",
                            "lrt_chi2_beyond_clin_mrna_f0", "lrt_p_beyond_clin_mrna_f0",
                            "c_index_clin_mrna_f0", "c_index_full", "delta_c_index"
                        )},
                    })
    df_2b = pd.DataFrame(pc_rows).sort_values("lrt_p_beyond_clin_mrna_f0")
    df_2b["fdr_bh"] = bh_fdr(df_2b["lrt_p_beyond_clin_mrna_f0"])
    df_2b.to_csv(OUT_ROOT / "tables/TABLE2B_TCGA_PER_CANCER_PROGRAM_COX.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Saved TABLE2B (top 15):")
    print(df_2b.head(15)[["cancer_code", "endpoint", "program_id", "n", "events", "joint_hr_per_cond_sd", "joint_ci95_lo", "joint_ci95_hi", "lrt_chi2_beyond_clin_mrna_f0", "lrt_p_beyond_clin_mrna_f0", "delta_c_index", "covariates_controlled"]].to_string(index=False), flush=True)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
