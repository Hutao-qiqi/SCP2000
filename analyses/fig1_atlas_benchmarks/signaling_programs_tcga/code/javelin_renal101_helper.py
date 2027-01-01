#!/usr/bin/env python3
"""Execute survival and treatment-selection validation across TCGA primary tumors and the JAVELIN Renal 101 renal cell carcinoma trial.

Fits Kaplan-Meier contrasts, log-rank tests, and nested stratified Cox models with Benjamini-Hochberg false-discovery control for overall survival, progression-free interval, and combination-therapy versus sunitinib outcomes, supporting biomarker evaluation beyond transcriptomic signatures."""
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

import json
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


def km_two_group_summary(
    df: pd.DataFrame, time_col: str, event_col: str, high_mask: np.ndarray
) -> Dict[str, Any]:
    t = df[time_col].to_numpy(dtype=np.float64)
    e = df[event_col].to_numpy(dtype=np.float64)
    h = high_mask.astype(np.float64)
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0.0, 1.0]) & np.isfinite(h)
    t, e, h = t[ok], e[ok].astype(np.int32), h[ok]
    hi = h == 1.0
    lo = h == 0.0
    if hi.sum() < 10 or lo.sum() < 10 or (e[hi].sum() + e[lo].sum()) < 8:
        return {"valid": False}

    km_hi = KaplanMeierFitter().fit(t[hi], e[hi])
    km_lo = KaplanMeierFitter().fit(t[lo], e[lo])
    med_hi = float(km_hi.median_survival_time_)
    med_lo = float(km_lo.median_survival_time_)
    lr = logrank_test(t[hi], t[lo], event_observed_A=e[hi], event_observed_B=e[lo])

    cph = fit_stratified_cox_fast(t, e, h[:, None], strata=None, l2_reg=1e-7, compute_cindex=False)
    if not cph["converged"]:
        return {"valid": False}
    b0, se0 = float(cph["beta"][0]), float(cph["se"][0])
    hr = math.exp(b0)
    ci_l = math.exp(b0 - 1.959964 * se0)
    ci_h = math.exp(b0 + 1.959964 * se0)

    return {
        "valid": True,
        "n_high": int(hi.sum()),
        "events_high": int(e[hi].sum()),
        "median_high_months": round(med_hi, 2) if math.isfinite(med_hi) else np.inf,
        "n_low": int(lo.sum()),
        "events_low": int(e[lo].sum()),
        "median_low_months": round(med_lo, 2) if math.isfinite(med_lo) else np.inf,
        "hr_high_vs_low": round(hr, 4),
        "ci95_lo": round(ci_l, 4),
        "ci95_hi": round(ci_h, 4),
        "logrank_p": float(lr.p_value),
        "cox_p": float(cph["p"][0]),
    }


def nested_cox_eval(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    target_col: str,
    base_covs: Sequence[str],
    strata_cols: Optional[Sequence[str]] = None,
    l2_reg: float = 1e-5,
) -> Dict[str, Any]:
    s_cols = list(strata_cols) if strata_cols else []
    req = [time_col, event_col, target_col] + list(base_covs) + s_cols
    sub = df[req].dropna().copy()
    sub = sub[(sub[time_col] > 0) & (sub[event_col].isin([0, 1]))]
    n = len(sub)
    ev = int(sub[event_col].sum())
    if n < 30 or ev < 12:
        return {"valid": False, "n": n, "events": ev}

    x_tgt = sub[target_col].to_numpy(dtype=np.float64)
    sd_t = float(np.std(x_tgt, ddof=1))
    if sd_t < 1e-7:
        return {"valid": False, "n": n, "events": ev}
    x_tgt_s = x_tgt / sd_t  # positive scalar unit change (per 1 SD), ZERO mean centering!

    base_arrays = []
    for c in base_covs:
        vc = sub[c].to_numpy(dtype=np.float64)
        sdc = float(np.std(vc, ddof=1))
        if sdc > 1e-7:
            base_arrays.append(vc / sdc if len(np.unique(vc)) > 2 else vc)

    t_arr = sub[time_col].to_numpy(dtype=np.float64)
    e_arr = sub[event_col].to_numpy(dtype=np.int32)
    if s_cols:
        st_arr = sub[s_cols].astype(str).agg("__".join, axis=1).to_numpy(dtype=str)
    else:
        st_arr = None

    X1 = np.column_stack([x_tgt_s] + base_arrays) if base_arrays else x_tgt_s[:, None]
    m1 = fit_stratified_cox_fast(t_arr, e_arr, X1, strata=st_arr, l2_reg=l2_reg, compute_cindex=True)
    if not m1["converged"]:
        return {"valid": False, "n": n, "events": ev}

    if base_arrays:
        X0 = np.column_stack(base_arrays)
        m0 = fit_stratified_cox_fast(t_arr, e_arr, X0, strata=st_arr, l2_reg=l2_reg, compute_cindex=True)
        if not m0["converged"]:
            return {"valid": False, "n": n, "events": ev}
        lrt_chi2 = max(0.0, 2.0 * float(m1["ll"] - m0["ll"]))
        c0 = float(m0["c_index"])
    else:
        m0_null = fit_stratified_cox_fast(t_arr, e_arr, np.zeros((n, 1)), strata=st_arr, l2_reg=1.0, max_iter=1, compute_cindex=False)
        lrt_chi2 = max(0.0, 2.0 * float(m1["ll"] - m0_null["ll"]))
        c0 = 0.5

    lrt_p = float(stats.chi2.sf(lrt_chi2, df=1))
    b_t, se_t = float(m1["beta"][0]), float(m1["se"][0])
    hr = math.exp(b_t)
    ci_l = math.exp(b_t - 1.959964 * se_t)
    ci_h = math.exp(b_t + 1.959964 * se_t)
    c1 = float(m1["c_index"])

    return {
        "valid": True,
        "n": n,
        "events": ev,
        "hr_per_sd": round(hr, 4),
        "ci95_lo": round(ci_l, 4),
        "ci95_hi": round(ci_h, 4),
        "wald_p": float(m1["p"][0]),
        "lrt_chi2": round(lrt_chi2, 3),
        "lrt_p": lrt_p,
        "c_index_base": round(c0, 4),
        "c_index_full": round(c1, 4),
        "delta_c_index": round(c1 - c0, 4),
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


def run_tcga_survival_analysis() -> Dict[str, Any]:
    t0 = time.time()
    emap = pd.read_csv(ENZ_MAP_TSV, sep="\t")
    hgnc = emap["hgnc_symbol"].astype(str).tolist()
    h_to_j = {h: i for i, h in enumerate(hgnc)}

    tcga = pd.read_csv((OUT_ROOT / "cache/tcga_primary_clinical_survival.tsv" if (OUT_ROOT / "cache/tcga_primary_clinical_survival.tsv").is_file() else DATA_DIR / "tcga_primary_clinical_survival.tsv"), sep="\t")
    rows_global = tcga["global_row"].to_numpy(dtype=np.int64)

    with h5py.File((OUT_ROOT / "cache/atlas_210662_matrices.h5" if (OUT_ROOT / "cache/atlas_210662_matrices.h5").is_file() else DATA_DIR / "atlas_210662_matrices.h5"), "r") as hm:
        _e_key = "Y_KSEA_422" if "Y_KSEA_422" in hm else "P_pathway"
        E_tcga = np.asarray(read_archive(hm, _e_key)[:], dtype=np.float32)[rows_global]
        mRNA_tcga = np.asarray(hm["mRNA_z_422"][:], dtype=np.float32)[rows_global]
        F0_tcga = np.asarray(hm["F0_sub_422"][:], dtype=np.float32)[rows_global]

    with h5py.File(WORK_CACHE / "atlas_and_clinical_program_scores.h5", "r") as hp:
        prog_zh = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_zh"][:]]
        prog_en = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_en"][:]]
        S_E = np.asarray(hp["atlas_S_KDIR"][:], dtype=np.float32)[rows_global]
        S_M = np.asarray(hp["atlas_S_mRNA_z"][:], dtype=np.float32)[rows_global]
        S_F = np.asarray(hp["atlas_S_F0_sub"][:], dtype=np.float32)[rows_global]

    with h5py.File((OUT_ROOT / "cache/tcga_9359_key_sites_ytotal_f0.h5" if (OUT_ROOT / "cache/tcga_9359_key_sites_ytotal_f0.h5").is_file() else DATA_DIR / "tcga_9359_key_sites_ytotal_f0.h5"), "r") as hs:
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

    # 1. Pan-Cancer Multivariable Cox (OS and PFI)
    pancan_rows = []
    staged_df = tcga[tcga["stage_num"].notna()].copy()
    staged_mut_df = staged_df[staged_df["wes_sequenced"] == 1].copy()

    for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
        for j in range(8):
            pid = f"SP{j+1}"
            res_all = nested_cox_eval(
                tcga, t_col, e_col, f"{pid}_KDIR",
                base_covs=["age", "sex_male", f"{pid}_mRNA", f"{pid}_F0"],
                strata_cols=["cancer_code", "stage_stratum", "grade_stratum"],
            )
            res_staged = nested_cox_eval(
                staged_df, t_col, e_col, f"{pid}_KDIR",
                base_covs=["age", "sex_male", "stage_is_II", "stage_is_III", "stage_is_IV", f"{pid}_mRNA", f"{pid}_F0"],
                strata_cols=["cancer_code", "grade_stratum"],
            )
            res_mut = nested_cox_eval(
                staged_mut_df, t_col, e_col, f"{pid}_KDIR",
                base_covs=["age", "sex_male", "stage_is_II", "stage_is_III", "stage_is_IV",
                           "mut_TP53", "mut_KRAS", "mut_PIK3CA", "mut_BAP1", f"{pid}_mRNA", f"{pid}_F0"],
                strata_cols=["cancer_code", "grade_stratum"],
            )
            if res_all["valid"]:
                pancan_rows.append({
                    "endpoint": ep_name,
                    "program_id": pid,
                    "program_name_zh": prog_zh[j],
                    "program_name_en": prog_en[j],
                    "all_tumors_n": res_all["n"],
                    "all_tumors_events": res_all["events"],
                    "all_hr_per_sd": res_all["hr_per_sd"],
                    "all_ci95_lo": res_all["ci95_lo"],
                    "all_ci95_hi": res_all["ci95_hi"],
                    "all_lrt_chi2": res_all["lrt_chi2"],
                    "all_lrt_p": res_all["lrt_p"],
                    "all_c_base": res_all["c_index_base"],
                    "all_c_full": res_all["c_index_full"],
                    "all_delta_c": res_all["delta_c_index"],
                    "staged_n": res_staged.get("n", np.nan),
                    "staged_events": res_staged.get("events", np.nan),
                    "staged_hr_per_sd": res_staged.get("hr_per_sd", np.nan),
                    "staged_ci95_lo": res_staged.get("ci95_lo", np.nan),
                    "staged_ci95_hi": res_staged.get("ci95_hi", np.nan),
                    "staged_lrt_chi2": res_staged.get("lrt_chi2", np.nan),
                    "staged_lrt_p": res_staged.get("lrt_p", np.nan),
                    "staged_delta_c": res_staged.get("delta_c_index", np.nan),
                    "plus_drivers_hr_per_sd": res_mut.get("hr_per_sd", np.nan),
                    "plus_drivers_lrt_p": res_mut.get("lrt_p", np.nan),
                })

    df_pancan = pd.DataFrame(pancan_rows)
    for ep in ("OS", "PFI"):
        m_ep = df_pancan["endpoint"] == ep
        df_pancan.loc[m_ep, "all_fdr"] = bh_fdr(df_pancan.loc[m_ep, "all_lrt_p"])
    df_pancan.to_csv(OUT_ROOT / "tables/TABLE2A_TCGA_PANCANCER_MULTIVARIABLE_COX.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] === TABLE2A: TCGA Pan-Cancer Multivariable Cox ===", flush=True)
    print(df_pancan[["endpoint", "program_id", "program_name_zh", "all_tumors_n", "all_hr_per_sd", "all_ci95_lo", "all_ci95_hi", "all_lrt_chi2", "all_lrt_p", "all_delta_c", "staged_hr_per_sd", "staged_lrt_p"]].to_string(index=False), flush=True)

    # 2. Per-Cancer Multivariable Cox across all 33 TCGA Cancers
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

    percancer_prog_rows = []
    for cc, cdf in tcga.groupby("cancer_code"):
        if len(cdf) < 60:
            continue
        for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
            valid_ep = cdf[cdf[t_col].notna() & cdf[e_col].isin([0, 1])]
            if len(valid_ep) < 60 or valid_ep[e_col].sum() < 18:
                continue
            covs = ["age"]
            if valid_ep["sex_male"].nunique() > 1:
                covs.append("sex_male")
            if valid_ep["stage_num"].notna().sum() >= 45 and valid_ep["stage_num"].nunique() >= 2:
                covs.append("stage_num")
            if valid_ep["grade_num"].notna().sum() >= 45 and valid_ep["grade_num"].nunique() >= 2:
                covs.append("grade_num")
            extra_m = [m for m in cancer_markers.get(cc, []) if valid_ep[m].notna().mean() >= 0.8 and valid_ep[m].std() > 0.05]
            covs_full = covs + extra_m

            for j in range(8):
                pid = f"SP{j+1}"
                r = nested_cox_eval(
                    valid_ep, t_col, e_col, f"{pid}_KDIR",
                    base_covs=covs_full + [f"{pid}_mRNA", f"{pid}_F0"],
                )
                if r["valid"]:
                    percancer_prog_rows.append({
                        "cancer_code": cc,
                        "endpoint": ep_name,
                        "program_id": pid,
                        "program_name_zh": prog_zh[j],
                        "program_name_en": prog_en[j],
                        "covariates_controlled": "+".join(covs_full + ["mRNA", "F0"]),
                        **{k: r[k] for k in ("n", "events", "hr_per_sd", "ci95_lo", "ci95_hi", "wald_p", "lrt_chi2", "lrt_p", "c_index_base", "c_index_full", "delta_c_index")},
                    })

    df_pc_prog = pd.DataFrame(percancer_prog_rows).sort_values("lrt_p")
    df_pc_prog["fdr_bh"] = bh_fdr(df_pc_prog["lrt_p"])
    df_pc_prog.to_csv(OUT_ROOT / "tables/TABLE2B_TCGA_PER_CANCER_PROGRAM_COX.tsv", sep="\t", index=False)
    print(f"\n[{time.time()-t0:.1f}s] === TABLE2B: Top 20 Per-Cancer Multivariable Signaling Program Survival Hits ===", flush=True)
    print(df_pc_prog.head(20)[["cancer_code", "endpoint", "program_id", "n", "events", "hr_per_sd", "ci95_lo", "ci95_hi", "lrt_chi2", "lrt_p", "delta_c_index", "covariates_controlled"]].to_string(index=False), flush=True)

    # 3. Druggable Single-Kinase (K_direct) & Key Site Phosphorylation (Y_total) Pan-Cancer Screen
    druggable_kinases = [
        "CDK1", "CDK2", "CDK4", "CDK6", "AURKA", "AURKB", "PLK1", "CHEK1", "WEE1", "TTK", "BUB1", "MELK",
        "LCK", "ZAP70", "ITK", "JAK1", "JAK2", "JAK3", "BTK", "SYK",
        "EGFR", "ERBB2", "MET", "KDR", "FLT1", "FGFR1", "FGFR2", "FGFR3", "PDGFRB", "KIT", "FLT3", "AXL", "CSF1R", "TEK", "RET", "ALK",
        "RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "SRC", "PTK2", "ABL1",
        "AKT1", "AKT2", "MTOR", "RPS6KB1", "PRKAA1", "PRKAA2", "STK11",
        "ROCK1", "PAK1", "PAK2", "LIMK1", "TGFBR2", "ACVR1", "IRAK1", "RIPK1", "RIPK2",
    ]
    kin_rows = []
    base_sub = tcga[["cancer_code", "stage_stratum", "grade_stratum", "age", "sex_male", "OS_months", "OS_event", "PFI_months", "PFI_event"]].copy()
    for kh in druggable_kinases:
        if kh not in h_to_j:
            continue
        j = h_to_j[kh]
        base_sub["kin_E"] = E_tcga[:, j]
        base_sub["kin_M"] = mRNA_tcga[:, j]
        base_sub["kin_F"] = F0_tcga[:, j]
        for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
            r = nested_cox_eval(
                base_sub, t_col, e_col, "kin_E",
                base_covs=["age", "sex_male", "kin_M", "kin_F"],
                strata_cols=["cancer_code", "stage_stratum", "grade_stratum"],
            )
            if r["valid"]:
                kin_rows.append({
                    "readout_type": "Predicted_Kinase_Activity",
                    "feature": kh,
                    "endpoint": ep_name,
                    **{k: r[k] for k in ("n", "events", "hr_per_sd", "ci95_lo", "ci95_hi", "lrt_chi2", "lrt_p", "c_index_base", "c_index_full", "delta_c_index")},
                })

    # Canonical phosphosites on Y_total controlling for exact site F0 + parent gene mRNA + Stage + Grade + Age + Sex
    for idx_s, sl in enumerate(site_labels):
        base_sub["site_Y"] = Y_sites[:, idx_s]
        base_sub["site_F0"] = F0_sites[:, idx_s]
        base_sub["site_M"] = M_sites[:, idx_s]
        for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
            r = nested_cox_eval(
                base_sub, t_col, e_col, "site_Y",
                base_covs=["age", "sex_male", "site_M", "site_F0"],
                strata_cols=["cancer_code", "stage_stratum", "grade_stratum"],
            )
            if r["valid"]:
                kin_rows.append({
                    "readout_type": "Predicted_Phosphosite_Level",
                    "feature": sl,
                    "endpoint": ep_name,
                    **{k: r[k] for k in ("n", "events", "hr_per_sd", "ci95_lo", "ci95_hi", "lrt_chi2", "lrt_p", "c_index_base", "c_index_full", "delta_c_index")},
                })

    df_kin_site = pd.DataFrame(kin_rows).sort_values("lrt_p")
    df_kin_site["fdr_bh"] = bh_fdr(df_kin_site["lrt_p"])
    df_kin_site.to_csv(OUT_ROOT / "tables/TABLE2C_TCGA_DRUGGABLE_KINASE_AND_SITE_INCREMENTAL_COX.tsv", sep="\t", index=False)
    print(f"\n[{time.time()-t0:.1f}s] === TABLE2C: Top 22 Druggable Kinases & Phosphosites Incremental over Stage + Grade + Age + Sex + mRNA + F0 ===", flush=True)
    print(df_kin_site.head(22)[["readout_type", "feature", "endpoint", "n", "events", "hr_per_sd", "ci95_lo", "ci95_hi", "lrt_chi2", "lrt_p", "delta_c_index"]].to_string(index=False), flush=True)

    # 4. Same-Stage & Zero-mRNA-Difference Median Survival Contrasts (Programs + Top Druggable Kinases)
    strat_km_rows = []
    # Add top druggable kinases into tcga frame for clinical stratified survival checks
    for kh in ("CDK1", "AURKA", "PLK1", "LCK", "ZAP70", "SRC", "EGFR", "MET", "KDR", "AKT1", "MAPK1", "PRKAA2"):
        j = h_to_j[kh]
        tcga[f"KIN_{kh}_KDIR"] = E_tcga[:, j]
        tcga[f"KIN_{kh}_mRNA"] = mRNA_tcga[:, j]
        tcga[f"KIN_{kh}_F0"] = F0_tcga[:, j]

    features_to_check = [(f"SP{j+1}", prog_zh[j], f"SP{j+1}_KDIR", f"SP{j+1}_mRNA") for j in range(8)] + [
        (f"KIN_{kh}", f"{kh} ", f"KIN_{kh}_KDIR", f"KIN_{kh}_mRNA")
        for kh in ("CDK1", "AURKA", "PLK1", "LCK", "ZAP70", "SRC", "EGFR", "MET", "KDR", "AKT1")
    ]

    cohorts_to_check = [("PanCancer", None)] + [(cc, cc) for cc in ["KIRC", "LUAD", "LIHC", "KIRP", "MESO", "PAAD", "BLCA", "HNSC", "SKCM", "BRCA", "STAD"]]
    for label_c, cc_filter in cohorts_to_check:
        base_c = tcga if cc_filter is None else tcga[tcga["cancer_code"] == cc_filter]
        if len(base_c) < 60:
            continue
        for st_filter in ["I", "II", "III", "IV", "I_II", "III_IV"]:
            if st_filter == "I_II":
                sub_st = base_c[base_c["stage_major"].isin(["I", "II"])]
            elif st_filter == "III_IV":
                sub_st = base_c[base_c["stage_major"].isin(["III", "IV"])]
            else:
                sub_st = base_c[base_c["stage_major"] == st_filter]
            if len(sub_st) < 55:
                continue
            for fid, fname_zh, ecol, mcol in features_to_check:
                if label_c == "PanCancer" and st_filter in ("I_II", "III_IV"):
                    continue
                for ep_nm, tc_c, ec_c in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
                    sub = sub_st[sub_st[tc_c].notna() & sub_st[ec_c].isin([0, 1]) & sub_st[ecol].notna() & sub_st[mcol].notna()]
                    if len(sub) < 55 or sub[ec_c].sum() < 18:
                        continue
                    e_arr = sub[ecol].to_numpy(dtype=np.float64)
                    m_arr = sub[mcol].to_numpy(dtype=np.float64)
                    hi_raw = e_arr > np.median(e_arr)
                    hi_mm = mrna_matched_decile_split(e_arr, m_arr, n_bins=8)
                    km_mm = km_two_group_summary(sub, tc_c, ec_c, hi_mm)
                    if not km_mm["valid"]:
                        continue
                    if label_c != "PanCancer" and km_mm["logrank_p"] > 0.025:
                        continue
                    if label_c == "PanCancer" and km_mm["logrank_p"] > 0.05:
                        continue
                    km_raw = km_two_group_summary(sub, tc_c, ec_c, hi_raw)
                    if not km_raw["valid"]:
                        continue
                    m_hi, m_lo = m_arr[hi_mm], m_arr[~hi_mm]
                    sp_m = math.sqrt(((len(m_hi)-1)*m_hi.var(ddof=1) + (len(m_lo)-1)*m_lo.var(ddof=1)) / max(len(m_hi)+len(m_lo)-2, 1))
                    mrna_d = (m_hi.mean() - m_lo.mean()) / max(sp_m, 1e-8)
                    _, mrna_p = stats.mannwhitneyu(m_hi, m_lo, alternative="two-sided")

                    strat_km_rows.append({
                        "cohort": label_c,
                        "stage_stratum": st_filter,
                        "endpoint": ep_nm,
                        "feature_id": fid,
                        "feature_name_zh": fname_zh,
                        "n_total": len(sub),
                        "events_total": int(sub[ec_c].sum()),
                        "same_stage_med_high_months": km_raw["median_high_months"],
                        "same_stage_med_low_months": km_raw["median_low_months"],
                        "same_stage_hr": km_raw["hr_high_vs_low"],
                        "same_stage_ci95_lo": km_raw["ci95_lo"],
                        "same_stage_ci95_hi": km_raw["ci95_hi"],
                        "same_stage_logrank_p": km_raw["logrank_p"],
                        "mrna_matched_mrna_cohens_d": round(mrna_d, 4),
                        "mrna_matched_mrna_mwu_p": round(float(mrna_p), 4),
                        "mrna_matched_med_high_months": km_mm["median_high_months"],
                        "mrna_matched_med_low_months": km_mm["median_low_months"],
                        "mrna_matched_hr": km_mm["hr_high_vs_low"],
                        "mrna_matched_ci95_lo": km_mm["ci95_lo"],
                        "mrna_matched_ci95_hi": km_mm["ci95_hi"],
                        "mrna_matched_logrank_p": km_mm["logrank_p"],
                    })

    df_strat_km = pd.DataFrame(strat_km_rows).sort_values("mrna_matched_logrank_p")
    df_strat_km.to_csv(OUT_ROOT / "tables/TABLE2D_TCGA_SAME_STAGE_AND_MRNA_INVARIANT_MEDIAN_SURVIVAL.tsv", sep="\t", index=False)
    print(f"\n[{time.time()-t0:.1f}s] === TABLE2D: Top 25 Same-Stage & Zero-mRNA-Difference Median Survival Contrasts ===", flush=True)
    print(df_strat_km.head(25)[["cohort", "stage_stratum", "endpoint", "feature_id", "n_total", "mrna_matched_mrna_cohens_d", "mrna_matched_mrna_mwu_p", "mrna_matched_med_high_months", "mrna_matched_med_low_months", "mrna_matched_hr", "mrna_matched_logrank_p"]].to_string(index=False), flush=True)

    return {"elapsed_tcga_s": round(time.time() - t0, 2)}


def run_javelin_renal101_analysis() -> Dict[str, Any]:
    t0 = time.time()
    emap = pd.read_csv(ENZ_MAP_TSV, sep="\t")
    hgnc = emap["hgnc_symbol"].astype(str).tolist()
    kdir_nm = emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"].astype(str).tolist()
    h_to_j = {h: i for i, h in enumerate(hgnc)}
    for i, en in enumerate(kdir_nm):
        h_to_j[en] = i

    pt = pd.read_csv(DATA_DIR / "javelin_726_clinical_and_signatures.tsv", sep="\t")
    with h5py.File(DATA_DIR / "javelin_v2_decoded.h5", "r") as hj:
        site_keys = [x.decode() if isinstance(x, bytes) else str(x) for x in hj["site_keys"][:]]
        _bulk_key = "Y_KSEA_422" if "Y_KSEA_422" in hj else "P_pathway"
        _mal_key = "compartment_malignant/Y_KSEA_422" if "compartment_malignant/Y_KSEA_422" in hj else "compartment_malignant/P_pathway"
        _tnk_key = "compartment_tnk/Y_KSEA_422" if "compartment_tnk/Y_KSEA_422" in hj else "compartment_tnk/P_pathway"
        E_bulk = np.asarray(read_archive(hj, _bulk_key)[:], dtype=np.float32)
        Y_bulk = np.asarray(hj["Y_total"][:], dtype=np.float32)
        F0_33k = np.asarray(hj["F0"][:], dtype=np.float32)
        M_bulk = np.asarray(hj["mrna_z_422"][:], dtype=np.float32)
        E_mal = np.asarray(read_archive(hj, _mal_key)[:], dtype=np.float32)
        E_tnk = np.asarray(read_archive(hj, _tnk_key)[:], dtype=np.float32)
        M_mal = np.asarray(hj["compartment_malignant/mrna_z_422"][:], dtype=np.float32)
        M_tnk = np.asarray(hj["compartment_tnk/mrna_z_422"][:], dtype=np.float32)

    with h5py.File(WORK_CACHE / "atlas_and_clinical_program_scores.h5", "r") as hp:
        prog_zh = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_zh"][:]]
        prog_en = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_en"][:]]
        F0_422 = np.asarray(hp["javelin_F0_sub_422"][:], dtype=np.float32)
        S_E_bulk = np.asarray(hp["javelin_S_KDIR_bulk"][:], dtype=np.float32)
        S_M_bulk = np.asarray(hp["javelin_S_mRNA_bulk"][:], dtype=np.float32)
        S_F_bulk = np.asarray(hp["javelin_S_F0_bulk"][:], dtype=np.float32)
        S_E_mal = np.asarray(hp["javelin_S_KDIR_malignant"][:], dtype=np.float32)
        S_E_tnk = np.asarray(hp["javelin_S_KDIR_tnk"][:], dtype=np.float32)
        S_M_mal = np.asarray(hp["javelin_S_mRNA_malignant"][:], dtype=np.float32)
        S_M_tnk = np.asarray(hp["javelin_S_mRNA_tnk"][:], dtype=np.float32)

    pt["sex_male"] = (pt["SEX"] == "M").astype(float)
    pt["pdl1_pos"] = np.where(pt["PDL1FL"].isin(["Y", "N"]), (pt["PDL1FL"] == "Y").astype(float), np.nan)
    pt["motzer_immuno26"] = pt["motzer_B9991003_Javelin_Renal_101_genes26"]
    pt["motzer_angio26"] = pt["motzer_B9991003_rc3_Angiogenesis"]

    def eval_jav_biomarker(name: str, category: str, vec: np.ndarray, mrna_ctrl: Optional[np.ndarray] = None, f0_ctrl: Optional[np.ndarray] = None) -> Dict[str, Any]:
        d = pt[["pfs_months", "pfs_event", "arm_indicator", "AGE", "sex_male", "motzer_immuno26", "motzer_angio26"]].copy()
        d["x"] = vec
        if mrna_ctrl is not None:
            d["m_ctrl"] = mrna_ctrl
        if f0_ctrl is not None:
            d["f_ctrl"] = f0_ctrl
        d = d.dropna(subset=["pfs_months", "pfs_event", "arm_indicator", "x"])
        sd_x = float(d["x"].std(ddof=1))
        if sd_x < 1e-7:
            return {}
        d["xs"] = d["x"] / sd_x
        d["ix"] = d["xs"] * d["arm_indicator"]

        aa = d[d["arm_indicator"] == 1]
        su = d[d["arm_indicator"] == 0]

        maa = fit_stratified_cox_fast(aa["pfs_months"].values, aa["pfs_event"].values, aa[["xs"]].values, compute_cindex=False)
        msu = fit_stratified_cox_fast(su["pfs_months"].values, su["pfs_event"].values, su[["xs"]].values, compute_cindex=False)
        mint = fit_stratified_cox_fast(d["pfs_months"].values, d["pfs_event"].values, d[["arm_indicator", "xs", "ix"]].values, compute_cindex=False)

        km_aa = km_two_group_summary(aa, "pfs_months", "pfs_event", (aa["x"] > aa["x"].median()).to_numpy())
        km_su = km_two_group_summary(su, "pfs_months", "pfs_event", (su["x"] > su["x"].median()).to_numpy())

        ctrl_cols = ["AGE", "sex_male", "motzer_immuno26", "motzer_angio26"]
        if mrna_ctrl is not None and "m_ctrl" in d.columns and d["m_ctrl"].notna().sum() > 600:
            ctrl_cols.append("m_ctrl")
        if f0_ctrl is not None and "f_ctrl" in d.columns and d["f_ctrl"].notna().sum() > 600:
            ctrl_cols.append("f_ctrl")

        inc_aa = nested_cox_eval(aa, "pfs_months", "pfs_event", "x", ctrl_cols)
        inc_su = nested_cox_eval(su, "pfs_months", "pfs_event", "x", ctrl_cols)

        b_aa, s_aa = float(maa["beta"][0]), float(maa["se"][0])
        b_su, s_su = float(msu["beta"][0]), float(msu["se"][0])
        b_in, s_in = float(mint["beta"][2]), float(mint["se"][2])

        return {
            "category": category,
            "biomarker": name,
            "n_total": len(d),
            "ave_axi_n": len(aa),
            "ave_axi_hr_per_sd": round(math.exp(b_aa), 4),
            "ave_axi_ci95_lo": round(math.exp(b_aa - 1.959964 * s_aa), 4),
            "ave_axi_ci95_hi": round(math.exp(b_aa + 1.959964 * s_aa), 4),
            "ave_axi_p": float(maa["p"][0]),
            "ave_axi_med_high_m": km_aa.get("median_high_months", np.nan),
            "ave_axi_med_low_m": km_aa.get("median_low_months", np.nan),
            "sunitinib_n": len(su),
            "sunitinib_hr_per_sd": round(math.exp(b_su), 4),
            "sunitinib_ci95_lo": round(math.exp(b_su - 1.959964 * s_su), 4),
            "sunitinib_ci95_hi": round(math.exp(b_su + 1.959964 * s_su), 4),
            "sunitinib_p": float(msu["p"][0]),
            "sunitinib_med_high_m": km_su.get("median_high_months", np.nan),
            "sunitinib_med_low_m": km_su.get("median_low_months", np.nan),
            "interaction_hr": round(math.exp(b_in), 4),
            "interaction_ci95_lo": round(math.exp(b_in - 1.959964 * s_in), 4),
            "interaction_ci95_hi": round(math.exp(b_in + 1.959964 * s_in), 4),
            "interaction_p": float(mint["p"][2]),
            "inc_over_motzer_mrna_f0_ave_axi_lrt_chi2": inc_aa.get("lrt_chi2", np.nan),
            "inc_over_motzer_mrna_f0_ave_axi_lrt_p": inc_aa.get("lrt_p", np.nan),
            "inc_over_motzer_mrna_f0_ave_axi_delta_c": inc_aa.get("delta_c_index", np.nan),
            "inc_over_motzer_mrna_f0_sunitinib_lrt_chi2": inc_su.get("lrt_chi2", np.nan),
            "inc_over_motzer_mrna_f0_sunitinib_lrt_p": inc_su.get("lrt_p", np.nan),
            "inc_over_motzer_mrna_f0_sunitinib_delta_c": inc_su.get("delta_c_index", np.nan),
        }

    jav_rows = []
    jav_rows.append(eval_jav_biomarker("Motzer_2020_JAVELIN_Immuno_26_Signature", "Published_Gene_Signature", pt["motzer_immuno26"].to_numpy()))
    jav_rows.append(eval_jav_biomarker("Motzer_2020_JAVELIN_Angio_26_Signature", "Published_Gene_Signature", pt["motzer_angio26"].to_numpy()))
    jav_rows.append(eval_jav_biomarker("IMmotion150_Teff_Signature", "Published_Gene_Signature", pt["motzer_MCDERMOTT_TEFF"].to_numpy()))
    jav_rows.append(eval_jav_biomarker("IMmotion150_Angio_Signature", "Published_Gene_Signature", pt["motzer_MCDERMOTT_ANGIO"].to_numpy()))
    jav_rows.append(eval_jav_biomarker("IMmotion150_Myeloid_Inflammation_Signature", "Published_Gene_Signature", pt["motzer_MCDERMOTT_MYELOID_INFLAMMATION"].to_numpy()))
    jav_rows.append(eval_jav_biomarker("Merck_18Gene_T_Cell_Inflamed_GEP", "Published_Gene_Signature", pt["motzer_Tcell_inflammed_GEP_MERCK"].to_numpy()))

    for j in range(8):
        pid = f"SP{j+1}"
        jav_rows.append(eval_jav_biomarker(f"{pid}_{prog_en[j]}_PredActivity_Bulk", "Signaling_Program_PredActivity", S_E_bulk[:, j], S_M_bulk[:, j], S_F_bulk[:, j]))
        jav_rows.append(eval_jav_biomarker(f"{pid}_{prog_en[j]}_mRNA_Control_Bulk", "Signaling_Program_mRNA_Control", S_M_bulk[:, j]))
        jav_rows.append(eval_jav_biomarker(f"{pid}_{prog_en[j]}_F0_Control_Bulk", "Signaling_Program_F0_Control", S_F_bulk[:, j]))
        jav_rows.append(eval_jav_biomarker(f"{pid}_{prog_en[j]}_PredActivity_TumorCompartment", "Signaling_Program_TumorCompartment", S_E_mal[:, j], S_M_mal[:, j], S_F_bulk[:, j]))
        jav_rows.append(eval_jav_biomarker(f"{pid}_{prog_en[j]}_PredActivity_TNKCompartment", "Signaling_Program_TNKCompartment", S_E_tnk[:, j], S_M_tnk[:, j], S_F_bulk[:, j]))

    rcc_kinases = [
        "KDR", "FLT1", "TEK", "FGFR1", "FGFR3", "PDGFRB", "MET", "AXL", "CSF1R",
        "ITK", "LCK", "ZAP70", "PTK2B", "MAP4K1", "JAK3",
        "IRAK1", "RIPK2", "LIMK1_TYR", "CDC25C", "CDK1", "PLK1", "NEK2", "PKMYT1", "MELK", "CDK16", "MOS", "DCLK2", "ACVR1", "TGFBR2",
    ]
    for kn in rcc_kinases:
        if kn not in h_to_j:
            continue
        j = h_to_j[kn]
        disp_n = hgnc[j] if kn != "LIMK1_TYR" else "LIMK1"
        jav_rows.append(eval_jav_biomarker(f"{disp_n}_PredActivity_Bulk", "Kinase_PredActivity_Bulk", E_bulk[:, j], M_bulk[:, j], F0_422[:, j]))
        jav_rows.append(eval_jav_biomarker(f"{disp_n}_PredActivity_TumorCompartment", "Kinase_PredActivity_TumorCompartment", E_mal[:, j], M_mal[:, j], F0_422[:, j]))
        jav_rows.append(eval_jav_biomarker(f"{disp_n}_mRNA_Control_Bulk", "Kinase_mRNA_Control", M_bulk[:, j]))
        jav_rows.append(eval_jav_biomarker(f"{disp_n}_F0_Control_Bulk", "Kinase_F0_Control", F0_422[:, j]))

    s_genes = [str(x) for x in np.load(DATA_DIR / "f0_site_metadata_33101.npz", allow_pickle=False)["gene_symbols"]]
    rcc_site_genes = {"KDR", "FLT1", "TEK", "ITK", "LCK", "ZAP70", "CD247", "STAT1", "CDK1", "RB1", "CDC25C", "IRAK1", "LIMK1", "FGFR1"}
    site_hits = []
    for idx_s, (sk, sg) in enumerate(zip(site_keys, s_genes)):
        if sg in rcc_site_genes:
            res_lbl = f"{sg}:{sk.split(':')[1]}"
            m_col = h_to_j.get(sg, -1)
            m_ctrl = M_bulk[:, m_col] if m_col >= 0 else None
            r_s = eval_jav_biomarker(f"{res_lbl}_PredPhospho", "Phosphosite_PredTotal", Y_bulk[:, idx_s], m_ctrl, F0_33k[:, idx_s])
            if r_s and (r_s["ave_axi_p"] < 0.02 or r_s["sunitinib_p"] < 1e-4 or r_s["interaction_p"] < 0.01):
                site_hits.append((min(r_s["ave_axi_p"], r_s["sunitinib_p"], r_s["interaction_p"]), r_s, idx_s, res_lbl))
    site_hits.sort(key=lambda x: x[0])
    for _, r_s, idx_s, res_lbl in site_hits[:15]:
        jav_rows.append(r_s)
        jav_rows.append(eval_jav_biomarker(f"{res_lbl}_F0_Control", "Phosphosite_F0_Control", F0_33k[:, idx_s]))

    df_jav = pd.DataFrame([r for r in jav_rows if r])
    if not df_jav.empty and "interaction_p" in df_jav.columns:
        df_jav["fdr_q"] = bh_fdr(df_jav["interaction_p"])
    df_jav.to_csv(OUT_ROOT / "tables/TABLE3A_JAVELIN_726_ARM_PFS_AND_INTERACTION.tsv", sep="\t", index=False)

    print(f"\n[{time.time()-t0:.1f}s] === TABLE3A: JAVELIN Renal 101 Top Treatment x Signaling Interactions ===", flush=True)
    print(df_jav.sort_values("interaction_p").head(24)[["category", "biomarker", "ave_axi_hr_per_sd", "ave_axi_p", "sunitinib_hr_per_sd", "sunitinib_p", "interaction_hr", "interaction_p", "inc_over_motzer_mrna_f0_sunitinib_lrt_p"]].to_string(index=False), flush=True)

    # 2. Clinical Treatment Selection Stratification
    j_kdr, j_flt1, j_tek = h_to_j["KDR"], h_to_j["FLT1"], h_to_j["TEK"]
    j_irak1, j_ripk2 = h_to_j["IRAK1"], h_to_j["RIPK2"]
    j_itk, j_lck, j_zap70 = h_to_j["ITK"], h_to_j["LCK"], h_to_j["ZAP70"]

    vegfr_E_mal = (E_mal[:, j_kdr] + E_mal[:, j_flt1] + E_mal[:, j_tek]) / 3.0
    vegfr_E_bulk = (E_bulk[:, j_kdr] + E_bulk[:, j_flt1] + E_bulk[:, j_tek]) / 3.0
    vegfr_M_bulk = np.nanmean(M_bulk[:, [j_kdr, j_flt1, j_tek]], axis=1)
    vegfr_F_bulk = np.nanmean(F0_422[:, [j_kdr, j_flt1, j_tek]], axis=1)

    tx_sel_E = ((E_bulk[:, j_itk] + E_bulk[:, j_lck] + E_bulk[:, j_zap70] + E_bulk[:, j_irak1] + E_bulk[:, j_ripk2]) / 5.0) - vegfr_E_mal
    tx_sel_E_bulkonly = ((E_bulk[:, j_itk] + E_bulk[:, j_lck] + E_bulk[:, j_zap70] + E_bulk[:, j_irak1] + E_bulk[:, j_ripk2]) / 5.0) - vegfr_E_bulk
    tx_sel_M = np.nanmean(M_bulk[:, [j_itk, j_lck, j_zap70, j_irak1, j_ripk2]], axis=1) - vegfr_M_bulk
    tx_sel_F = np.nanmean(F0_422[:, [j_itk, j_lck, j_zap70, j_irak1, j_ripk2]], axis=1) - vegfr_F_bulk
    motzer_comb = (pt["motzer_immuno26"] / pt["motzer_immuno26"].std() - pt["motzer_angio26"] / pt["motzer_angio26"].std()).to_numpy()

    strat_tx_rows = []
    for idx_name, score_vec, m_ctrl, f_ctrl in [
        ("VEGFR_Endothelial_RTK_PredActivity_Low_vs_High (KDR/FLT1/TEK, Tumor)", -vegfr_E_mal, -vegfr_M_bulk, -vegfr_F_bulk),
        ("VEGFR_Endothelial_RTK_PredActivity_Low_vs_High (KDR/FLT1/TEK, Bulk)", -vegfr_E_bulk, -vegfr_M_bulk, -vegfr_F_bulk),
        ("VEGFR_Endothelial_RTK_mRNA_Control_Low_vs_High", -vegfr_M_bulk, None, None),
        ("VEGFR_Endothelial_RTK_F0_Control_Low_vs_High", -vegfr_F_bulk, None, None),
        ("RCC_Immuno_Inflammatory_vs_VEGFR_PredActivity_Index", tx_sel_E, tx_sel_M, tx_sel_F),
        ("RCC_Immuno_Inflammatory_vs_VEGFR_PredActivity_BulkOnly", tx_sel_E_bulkonly, tx_sel_M, tx_sel_F),
        ("RCC_Immuno_Inflammatory_vs_VEGFR_mRNA_Control", tx_sel_M, None, None),
        ("RCC_Immuno_Inflammatory_vs_VEGFR_F0_Control", tx_sel_F, None, None),
        ("Published_Motzer_2020_Immuno26_minus_Angio26", motzer_comb, None, None),
        ("Published_Motzer_2020_Immuno26_Alone", pt["motzer_immuno26"].to_numpy(), None, None),
        ("Published_Motzer_2020_Angio26_Inverted", -pt["motzer_angio26"].to_numpy(), None, None),
    ]:
        d = pt[["sample_id", "pfs_months", "pfs_event", "arm_indicator", "AGE", "sex_male", "motzer_immuno26", "motzer_angio26"]].copy()
        d["s"] = score_vec
        if m_ctrl is not None:
            d["mc_raw"] = m_ctrl
        if f_ctrl is not None:
            d["fc_raw"] = f_ctrl
        d = d.dropna(subset=["pfs_months", "pfs_event", "arm_indicator", "s"]).copy()
        d["ss"] = d["s"] / float(d["s"].std(ddof=1))
        d["ix"] = d["ss"] * d["arm_indicator"]

        mi_unadj = fit_stratified_cox_fast(d["pfs_months"].values, d["pfs_event"].values, d[["arm_indicator", "ss", "ix"]].values, compute_cindex=False)
        p_int_unadj = float(mi_unadj["p"][2])
        hr_int_unadj = math.exp(float(mi_unadj["beta"][2]))

        # Nested LRT for interaction term beyond [Motzer Immuno26 + arm*Immuno26 + Motzer Angio26 + arm*Angio26 + Age + Sex + mRNA + arm*mRNA + F0]
        d_adj = d.copy()
        d_adj["imm_s"] = d_adj["motzer_immuno26"] / float(d_adj["motzer_immuno26"].std(ddof=1))
        d_adj["ang_s"] = d_adj["motzer_angio26"] / float(d_adj["motzer_angio26"].std(ddof=1))
        d_adj["ix_imm"] = d_adj["imm_s"] * d_adj["arm_indicator"]
        d_adj["ix_ang"] = d_adj["ang_s"] * d_adj["arm_indicator"]
        base_int_cols = ["arm_indicator", "ss", "AGE", "sex_male", "imm_s", "ang_s", "ix_imm", "ix_ang"]
        if m_ctrl is not None:
            mc_vals = d_adj["mc_raw"].to_numpy(dtype=float)
            mc_fin = mc_vals[np.isfinite(mc_vals)]
            mc_sd = float(np.std(mc_fin, ddof=1)) if len(mc_fin) >= 2 else 0.0
            if mc_sd > 0.0:
                d_adj["mc"] = d_adj["mc_raw"] / mc_sd
                d_adj["ix_mc"] = d_adj["mc"] * d_adj["arm_indicator"]
                base_int_cols.extend(["mc", "ix_mc"])
        if f_ctrl is not None:
            fc_vals = d_adj["fc_raw"].to_numpy(dtype=float)
            fc_fin = fc_vals[np.isfinite(fc_vals)]
            fc_sd = float(np.std(fc_fin, ddof=1)) if len(fc_fin) >= 2 else 0.0
            if fc_sd > 0.0:
                d_adj["fc"] = d_adj["fc_raw"] / fc_sd
                base_int_cols.append("fc")

        d_adj_clean = d_adj.dropna(subset=["pfs_months", "pfs_event", "ix"] + base_int_cols)
        m0_i = fit_stratified_cox_fast(d_adj_clean["pfs_months"].values, d_adj_clean["pfs_event"].values, d_adj_clean[base_int_cols].values, compute_cindex=False)
        m1_i = fit_stratified_cox_fast(d_adj_clean["pfs_months"].values, d_adj_clean["pfs_event"].values, d_adj_clean[["ix"] + base_int_cols].values, compute_cindex=False)
        lrt_int_over_motzer = max(0.0, 2.0 * float(m1_i["ll"] - m0_i["ll"])) if (m0_i["converged"] and m1_i["converged"]) else np.nan
        p_int_over_motzer = float(stats.chi2.sf(lrt_int_over_motzer, df=1)) if math.isfinite(lrt_int_over_motzer) else np.nan

        med_s = float(d["s"].median())
        for grp_tag, mask_g in [("Combo_Benefit_Group (>= median)", d["s"] >= med_s), ("Monotherapy_Sufficient_Group (< median)", d["s"] < med_s)]:
            sub_g = d[mask_g].copy()
            km_res = km_two_group_summary(sub_g, "pfs_months", "pfs_event", (sub_g["arm_indicator"] == 1).to_numpy())
            strat_tx_rows.append({
                "selector": idx_name,
                "patient_stratum": grp_tag,
                "n_patients": len(sub_g),
                "ave_axi_n": km_res.get("n_high", 0),
                "ave_axi_events": km_res.get("events_high", 0),
                "ave_axi_median_pfs_months": km_res.get("median_high_months", np.nan),
                "sunitinib_n": km_res.get("n_low", 0),
                "sunitinib_events": km_res.get("events_low", 0),
                "sunitinib_median_pfs_months": km_res.get("median_low_months", np.nan),
                "hr_ave_axi_vs_sunitinib": km_res.get("hr_high_vs_low", np.nan),
                "ci95_lo": km_res.get("ci95_lo", np.nan),
                "ci95_hi": km_res.get("ci95_hi", np.nan),
                "logrank_p": km_res.get("logrank_p", np.nan),
                "continuous_interaction_hr": round(hr_int_unadj, 4),
                "continuous_interaction_p": p_int_unadj,
                "incremental_interaction_over_motzer_mrna_f0_lrt_chi2": round(lrt_int_over_motzer, 3) if math.isfinite(lrt_int_over_motzer) else np.nan,
                "incremental_interaction_over_motzer_mrna_f0_p": p_int_over_motzer,
            })

    df_tx = pd.DataFrame(strat_tx_rows)
    if not df_tx.empty and "continuous_interaction_p" in df_tx.columns:
        df_tx["fdr_q"] = bh_fdr(df_tx["continuous_interaction_p"])
    df_tx.to_csv(OUT_ROOT / "tables/TABLE3B_JAVELIN_TREATMENT_SELECTION_STRATIFICATION.tsv", sep="\t", index=False)
    print(f"\n[{time.time()-t0:.1f}s] === TABLE3B: JAVELIN Treatment Selection Stratification ===", flush=True)
    print(df_tx[["selector", "patient_stratum", "n_patients", "ave_axi_median_pfs_months", "sunitinib_median_pfs_months", "hr_ave_axi_vs_sunitinib", "logrank_p", "continuous_interaction_p", "incremental_interaction_over_motzer_mrna_f0_p"]].to_string(index=False), flush=True)

    # 3. Dissecting Rapid Progression Within Motzer 26-Gene Immuno-High Patients on Avelumab+Axitinib
    med_imm26 = float(pt["motzer_immuno26"].median())
    imm_hi_aa = pt[(pt["arm_indicator"] == 1) & (pt["motzer_immuno26"] >= med_imm26)].copy()
    idx_ih_aa = imm_hi_aa.index.to_numpy(dtype=np.int64)

    j_fgfr1, j_acvr1, j_mos, j_cdc25c, j_cdk1 = h_to_j["FGFR1"], h_to_j["ACVR1"], h_to_j["MOS"], h_to_j["CDC25C"], h_to_j["CDK1"]
    escape_candidates = [
        ("SP1_Mitotic_CellCycle_TumorCompartment", S_E_mal[idx_ih_aa, 0], S_M_mal[idx_ih_aa, 0], S_F_bulk[idx_ih_aa, 0]),
        ("Tumor_Escape_Kinases (CDC25C/CDK1/FGFR1/ACVR1/MOS) PredActivity",
         np.mean(E_mal[idx_ih_aa][:, [j_cdc25c, j_cdk1, j_fgfr1, j_acvr1, j_mos]], axis=1),
         np.nanmean(M_bulk[idx_ih_aa][:, [j_cdc25c, j_cdk1, j_fgfr1, j_acvr1, j_mos]], axis=1),
         np.nanmean(F0_422[idx_ih_aa][:, [j_cdc25c, j_cdk1, j_fgfr1, j_acvr1, j_mos]], axis=1)),
        ("Tumor_Escape_minus_TNK_TCR_Activation (Escape - LCK/ZAP70/ITK)",
         np.mean(E_mal[idx_ih_aa][:, [j_cdc25c, j_cdk1, j_fgfr1, j_acvr1, j_mos]], axis=1)
         - np.mean(E_bulk[idx_ih_aa][:, [j_lck, j_zap70, j_itk]], axis=1),
         np.nanmean(M_bulk[idx_ih_aa][:, [j_cdc25c, j_cdk1, j_fgfr1, j_acvr1, j_mos]], axis=1)
         - np.nanmean(M_bulk[idx_ih_aa][:, [j_lck, j_zap70, j_itk]], axis=1),
         np.nanmean(F0_422[idx_ih_aa][:, [j_cdc25c, j_cdk1, j_fgfr1, j_acvr1, j_mos]], axis=1)
         - np.nanmean(F0_422[idx_ih_aa][:, [j_lck, j_zap70, j_itk]], axis=1)),
        ("TNK_TCR_Effector_Deficit (-mean LCK/ZAP70/ITK PredActivity)",
         -np.mean(E_bulk[idx_ih_aa][:, [j_lck, j_zap70, j_itk]], axis=1),
         -np.nanmean(M_bulk[idx_ih_aa][:, [j_lck, j_zap70, j_itk]], axis=1),
         -np.nanmean(F0_422[idx_ih_aa][:, [j_lck, j_zap70, j_itk]], axis=1)),
        ("CDC25C_TumorCompartment_PredActivity", E_mal[idx_ih_aa, j_cdc25c], M_bulk[idx_ih_aa, j_cdc25c], F0_422[idx_ih_aa, j_cdc25c]),
        ("FGFR1_TumorCompartment_PredActivity", E_mal[idx_ih_aa, j_fgfr1], M_bulk[idx_ih_aa, j_fgfr1], F0_422[idx_ih_aa, j_fgfr1]),
        ("MOS_MAPK_PredActivity", E_bulk[idx_ih_aa, j_mos], M_bulk[idx_ih_aa, j_mos], F0_422[idx_ih_aa, j_mos]),
        ("ACVR1_BMP_TGFb_Receptor_PredActivity", E_bulk[idx_ih_aa, j_acvr1], M_bulk[idx_ih_aa, j_acvr1], F0_422[idx_ih_aa, j_acvr1]),
    ]

    imm_hi_rows = []
    for nm, v_e, v_m, v_f in escape_candidates:
        df_sub = imm_hi_aa[["pfs_months", "pfs_event", "AGE", "sex_male", "motzer_immuno26", "motzer_angio26"]].copy()
        df_sub["pred_e"] = v_e
        df_sub["ctrl_m"] = v_m
        df_sub["ctrl_f"] = v_f
        r_inc = nested_cox_eval(df_sub, "pfs_months", "pfs_event", "pred_e", ["AGE", "sex_male", "motzer_immuno26", "motzer_angio26", "ctrl_m", "ctrl_f"])
        r_m_only = nested_cox_eval(df_sub, "pfs_months", "pfs_event", "ctrl_m", ["AGE", "sex_male", "motzer_immuno26", "motzer_angio26"])
        km_sub = km_two_group_summary(df_sub, "pfs_months", "pfs_event", (df_sub["pred_e"] > df_sub["pred_e"].median()).to_numpy())
        if r_inc["valid"] and km_sub["valid"]:
            imm_hi_rows.append({
                "mechanism_axis": nm,
                "n_immuno26_high_ave_axi": r_inc["n"],
                "events": r_inc["events"],
                "median_pfs_high_risk_months": km_sub["median_high_months"],
                "median_pfs_low_risk_months": km_sub["median_low_months"],
                "km_hr_high_vs_low": km_sub["hr_high_vs_low"],
                "km_logrank_p": km_sub["logrank_p"],
                "adj_hr_per_sd_beyond_immuno26_mrna_f0": r_inc["hr_per_sd"],
                "adj_ci95_lo": r_inc["ci95_lo"],
                "adj_ci95_hi": r_inc["ci95_hi"],
                "lrt_chi2_beyond_immuno26_mrna_f0": r_inc["lrt_chi2"],
                "lrt_p_beyond_immuno26_mrna_f0": r_inc["lrt_p"],
                "delta_c_beyond_immuno26_mrna_f0": r_inc["delta_c_index"],
                "mrna_control_alone_lrt_p": r_m_only.get("lrt_p", np.nan),
            })

    df_imm_hi = pd.DataFrame(imm_hi_rows)
    if not df_imm_hi.empty and "lrt_p_beyond_immuno26_mrna_f0" in df_imm_hi.columns:
        df_imm_hi["fdr_q"] = bh_fdr(df_imm_hi["lrt_p_beyond_immuno26_mrna_f0"])
    df_imm_hi.to_csv(OUT_ROOT / "tables/TABLE3C_JAVELIN_IMMUNO26_HIGH_RAPID_PROGRESSION_DISSECTION.tsv", sep="\t", index=False)
    print(f"\n[{time.time()-t0:.1f}s] === TABLE3C: Rapid Progression Dissection Within Motzer Immuno26-High Patients ===", flush=True)
    print(df_imm_hi.to_string(index=False), flush=True)

    pt_out = pt[["sample_id", "arm_label", "arm_indicator", "pfs_months", "pfs_event", "AGE", "SEX", "PDL1FL", "motzer_immuno26", "motzer_angio26"]].copy()
    pt_out["VEGFR_RTK_PredActivity_Tumor"] = vegfr_E_mal
    pt_out["VEGFR_RTK_PredActivity_Bulk"] = vegfr_E_bulk
    pt_out["VEGFR_RTK_mRNA_Bulk"] = vegfr_M_bulk
    pt_out["VEGFR_RTK_F0_Bulk"] = vegfr_F_bulk
    pt_out["RCC_Treatment_Selection_PredActivity"] = tx_sel_E
    pt_out["RCC_Treatment_Selection_mRNA"] = tx_sel_M
    pt_out["RCC_Treatment_Selection_F0"] = tx_sel_F
    pt_out["Tumor_Escape_minus_TCR_PredActivity"] = (
        np.mean(E_mal[:, [j_cdc25c, j_cdk1, j_fgfr1, j_acvr1, j_mos]], axis=1)
        - np.mean(E_bulk[:, [j_lck, j_zap70, j_itk]], axis=1)
    )
    for j in range(8):
        pt_out[f"SP{j+1}_PredActivity_Bulk"] = S_E_bulk[:, j]
        pt_out[f"SP{j+1}_PredActivity_Tumor"] = S_E_mal[:, j]
        pt_out[f"SP{j+1}_PredActivity_TNK"] = S_E_tnk[:, j]
    pt_out["FGFR1_PredActivity_Tumor"] = E_mal[:, j_fgfr1]
    pt_out.to_csv(WORK_CACHE / "javelin_726_plotting_scores.tsv", sep="\t", index=False)

    return {"elapsed_javelin_s": round(time.time() - t0, 2)}


def main() -> int:
    r1 = run_tcga_survival_analysis()
    r2 = run_javelin_renal101_analysis()
    print("Step 4 Done:", {**r1, **r2}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
