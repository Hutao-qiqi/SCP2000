#!/usr/bin/env python3
"""Performs clinical-only adjusted multivariable Cox regression benchmarking in TCGA across overall survival and progression-free intervals, pan-cancer and per cancer type. Adjusts for cancer-type stratification, stage, grade, age, and sex while comparing predicted signaling program activities, key kinases, and phosphosites head-to-head against matched mRNA expression by hazard ratio, likelihood-ratio test, and concordance gain."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"

import math
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
(EXP_DIR / "tables").mkdir(parents=True, exist_ok=True)
ENZ_MAP_TSV = resolve_reference_file("kinase_hgnc_reference.tsv", DATA_DIR)

_SHARED_DIR = str(Path(__file__).resolve().parents[3] / "_shared")
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)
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


def head_to_head_clinical_cox(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    pred_col: str,
    mrna_col: str,
    clin_covs: Sequence[str],
    strata_cols: Optional[Sequence[str]] = None,
    compute_cindex: bool = True,
) -> Dict[str, Any]:
    """Fit on the EXACT same complete-case patient set:
      - Base Model M0: Pure Clinical Variables [clin_covs] + strata [strata_cols]
      - Model M_pred:  Pure Clinical Variables + Predicted Activity (per 1 SD, zero centering)
      - Model M_mrna:  Pure Clinical Variables + Matched mRNA Expression (per 1 SD, zero centering)
    """
    s_cols = list(strata_cols) if strata_cols else []
    req = [time_col, event_col, pred_col, mrna_col] + list(clin_covs) + s_cols
    sub = df[req].dropna().copy()
    sub = sub[(sub[time_col] > 0) & (sub[event_col].isin([0, 1]))]
    n = len(sub)
    ev = int(sub[event_col].sum())
    if n < 35 or ev < 14:
        return {"valid": False, "n": n, "events": ev}

    t_arr = sub[time_col].to_numpy(dtype=np.float64)
    e_arr = sub[event_col].to_numpy(dtype=np.int32)
    st_arr = sub[s_cols].astype(str).agg("__".join, axis=1).to_numpy(dtype=str) if s_cols else None

    xp = sub[pred_col].to_numpy(dtype=np.float64)
    xm = sub[mrna_col].to_numpy(dtype=np.float64)
    sdp, sdm = float(np.std(xp, ddof=1)), float(np.std(xm, ddof=1))
    if sdp < 1e-7 or sdm < 1e-7:
        return {"valid": False, "n": n, "events": ev}

    clin_mats = []
    for c in clin_covs:
        vc = sub[c].to_numpy(dtype=np.float64)
        sdc = float(np.std(vc, ddof=1))
        if sdc > 1e-7:
            clin_mats.append(vc / sdc if len(np.unique(vc)) > 2 else vc)

    if clin_mats:
        X0 = np.column_stack(clin_mats)
        m0 = fit_stratified_cox_fast(t_arr, e_arr, X0, strata=st_arr, compute_cindex=compute_cindex)
        if not m0["converged"]:
            return {"valid": False, "n": n, "events": ev}
        ll0 = float(m0["ll"])
        c0 = float(m0["c_index"]) if compute_cindex else np.nan
    else:
        m0 = fit_stratified_cox_fast(t_arr, e_arr, np.zeros((n, 1)), strata=st_arr, l2_reg=1.0, max_iter=1, compute_cindex=False)
        ll0 = float(m0["ll"])
        c0 = 0.5

    Xp = np.column_stack([xp / sdp] + clin_mats) if clin_mats else (xp / sdp)[:, None]
    Xm = np.column_stack([xm / sdm] + clin_mats) if clin_mats else (xm / sdm)[:, None]
    mp = fit_stratified_cox_fast(t_arr, e_arr, Xp, strata=st_arr, compute_cindex=compute_cindex)
    mm = fit_stratified_cox_fast(t_arr, e_arr, Xm, strata=st_arr, compute_cindex=compute_cindex)
    if not (mp["converged"] and mm["converged"]):
        return {"valid": False, "n": n, "events": ev}

    bp, sep = float(mp["beta"][0]), float(mp["se"][0])
    bm, sem = float(mm["beta"][0]), float(mm["se"][0])
    lrt_p_chi2 = max(0.0, 2.0 * (float(mp["ll"]) - ll0))
    lrt_m_chi2 = max(0.0, 2.0 * (float(mm["ll"]) - ll0))
    cp = float(mp["c_index"]) if compute_cindex else np.nan
    cm = float(mm["c_index"]) if compute_cindex else np.nan

    return {
        "valid": True,
        "n": n,
        "events": ev,
        "clinical_base_c_index": round(c0, 4) if math.isfinite(c0) else np.nan,
        # Predicted signaling activity (clinical-adjusted only)
        "pred_hr_per_sd": round(math.exp(bp), 4),
        "pred_ci95_lo": round(math.exp(bp - 1.959964 * sep), 4),
        "pred_ci95_hi": round(math.exp(bp + 1.959964 * sep), 4),
        "pred_wald_p": float(mp["p"][0]),
        "pred_lrt_chi2": round(lrt_p_chi2, 3),
        "pred_lrt_p": float(stats.chi2.sf(lrt_p_chi2, df=1)),
        "pred_c_index": round(cp, 4) if math.isfinite(cp) else np.nan,
        "pred_delta_c_over_clinical": round(cp - c0, 4) if (math.isfinite(cp) and math.isfinite(c0)) else np.nan,
        # Matched mRNA expression (clinical-adjusted only, side-by-side)
        "mrna_hr_per_sd": round(math.exp(bm), 4),
        "mrna_ci95_lo": round(math.exp(bm - 1.959964 * sem), 4),
        "mrna_ci95_hi": round(math.exp(bm + 1.959964 * sem), 4),
        "mrna_wald_p": float(mm["p"][0]),
        "mrna_lrt_chi2": round(lrt_m_chi2, 3),
        "mrna_lrt_p": float(stats.chi2.sf(lrt_m_chi2, df=1)),
        "mrna_c_index": round(cm, 4) if math.isfinite(cm) else np.nan,
        "mrna_delta_c_over_clinical": round(cm - c0, 4) if (math.isfinite(cm) and math.isfinite(c0)) else np.nan,
        "pred_minus_mrna_delta_c": round(cp - cm, 4) if (math.isfinite(cp) and math.isfinite(cm)) else np.nan,
    }


def main() -> int:
    t0 = time.time()
    emap = pd.read_csv(ENZ_MAP_TSV, sep="\t")
    hgnc = emap["hgnc_symbol"].astype(str).tolist()
    kdir_nm = emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"].astype(str).tolist()
    h_to_j = {h: i for i, h in enumerate(hgnc)}
    for i, en in enumerate(kdir_nm):
        h_to_j[en] = i

    tcga = pd.read_csv(DATA_DIR / "tcga_primary_clinical_survival.tsv", sep="\t")
    with h5py.File(DATA_DIR / "tcga_9359_program_and_enzyme_slice.h5", "r") as hp:
        E_tcga = np.asarray(hp["E_tcga"][:], dtype=np.float32)
        mRNA_tcga = np.asarray(hp["mRNA_tcga"][:], dtype=np.float32)
        prog_zh = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_zh"][:]]
        prog_en = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_en"][:]]
        S_Pred = np.asarray(hp["S_Pred"][:], dtype=np.float32)
        S_mRNA = np.asarray(hp["S_mRNA"][:], dtype=np.float32)

    with h5py.File(DATA_DIR / "tcga_9359_key_sites_ytotal_f0.h5", "r") as hs:
        site_labels = [x.decode() if isinstance(x, bytes) else str(x) for x in hs["site_labels"][:]]
        Y_sites = np.asarray(hs["Y_total"][:], dtype=np.float32)
        M_sites = np.asarray(hs["parent_mRNA_z"][:], dtype=np.float32)

    tcga["sex_male"] = np.where(tcga["sex"].isin(["M", "F"]), (tcga["sex"] == "M").astype(float), np.nan)
    tcga["stage_stratum"] = tcga["stage_major"].fillna("Unstaged").replace("", "Unstaged")
    tcga["grade_stratum"] = tcga["grade_num"].fillna(-1).astype(int).astype(str)
    stage_num_map = {"I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0}
    tcga["stage_num"] = tcga["stage_major"].map(stage_num_map)
    for st in ("II", "III", "IV"):
        tcga[f"stage_is_{st}"] = np.where(tcga["stage_num"].notna(), (tcga["stage_major"] == st).astype(float), np.nan)

    for j in range(8):
        tcga[f"SP{j+1}_Pred"] = S_Pred[:, j]
        tcga[f"SP{j+1}_mRNA"] = S_mRNA[:, j]

    staged_df = tcga[tcga["stage_num"].notna()].copy()

    # 1. TABLE 4A (and Task 5 TABLE2E): Pan-Cancer Clinical-Only Adjusted Side-by-Side Pred vs mRNA (All Primary Tumors + AJCC-Staged Cohort)
    pancan_rows = []
    for cohort_scope, sub_df, c_covs, st_cols in [
        ("All_Primary_Tumors (Stratified by Cancer Type + AJCC Stage + Histologic Grade)", tcga, ["age", "sex_male"], ["cancer_code", "stage_stratum", "grade_stratum"]),
        ("AJCC_Staged_Primary_Tumors (Adjusted for Stage II/III/IV + Age + Sex; Stratified by Cancer Type + Grade)", staged_df, ["age", "sex_male", "stage_is_II", "stage_is_III", "stage_is_IV"], ["cancer_code", "grade_stratum"]),
    ]:
        for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
            ep_block = []
            for j in range(8):
                pid = f"SP{j+1}"
                r = head_to_head_clinical_cox(
                    sub_df, t_col, e_col, f"{pid}_Pred", f"{pid}_mRNA", c_covs, strata_cols=st_cols, compute_cindex=True
                )
                if r["valid"]:
                    ep_block.append({
                        "analysis_population": cohort_scope,
                        "endpoint": ep_name,
                        "program_id": pid,
                        "program_name_zh": prog_zh[j],
                        "program_name_en": prog_en[j],
                        **{k: v for k, v in r.items() if k != "valid"},
                    })
            df_blk = pd.DataFrame(ep_block)
            df_blk["pred_fdr_bh"] = bh_fdr(df_blk["pred_lrt_p"])
            df_blk["mrna_fdr_bh"] = bh_fdr(df_blk["mrna_lrt_p"])
            pancan_rows.append(df_blk)

    df_4a = pd.concat(pancan_rows, ignore_index=True)
    out_4a = EXP_DIR / "tables/TABLE4A_TCGA_PANCANCER_CLINICAL_ADJUSTED_HEAD_TO_HEAD_PRED_VS_MRNA.tsv"
    df_4a.to_csv(out_4a, sep="\t", index=False)

    # 2. TABLE 4B: Per-Cancer Clinical-Only Adjusted Side-by-Side Pred vs mRNA Across All Eligible TCGA Cancer Types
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
            for j in range(8):
                pid = f"SP{j+1}"
                r = head_to_head_clinical_cox(vep, t_col, e_col, f"{pid}_Pred", f"{pid}_mRNA", covs, strata_cols=None, compute_cindex=True)
                if r["valid"]:
                    pc_rows.append({
                        "cancer_code": cc,
                        "endpoint": ep_name,
                        "program_id": pid,
                        "program_name_zh": prog_zh[j],
                        "program_name_en": prog_en[j],
                        "clinical_covariates_controlled": "+".join(covs),
                        **{k: v for k, v in r.items() if k != "valid"},
                    })

    df_4b = pd.DataFrame(pc_rows).sort_values("pred_lrt_p")
    df_4b["pred_fdr_bh"] = bh_fdr(df_4b["pred_lrt_p"])
    df_4b["mrna_fdr_bh"] = bh_fdr(df_4b["mrna_lrt_p"])
    df_4b.to_csv(EXP_DIR / "tables/TABLE4B_TCGA_PER_CANCER_CLINICAL_ADJUSTED_HEAD_TO_HEAD_PRED_VS_MRNA.tsv", sep="\t", index=False)

    # 3. TABLE 4C: Key Druggable Kinases & Flagship Phosphosites (incl. RPS6KB1:S447, LIMK1, CDK1, AURKA, PLK1, LCK, SRC, AKT1, KDR)
    ks_rows = []
    base_sub = tcga[["cancer_code", "stage_stratum", "grade_stratum", "age", "sex_male", "OS_months", "OS_event", "PFI_months", "PFI_event"]].copy()
    key_kinases = ["CDK1", "AURKA", "PLK1", "LCK", "ZAP70", "ITK", "SRC", "EGFR", "ERBB2", "MET", "KDR", "FLT1", "TEK", "FGFR1", "AKT1", "MTOR", "RPS6KB1", "LIMK1_TYR", "ROCK1", "IRAK1", "STK11"]
    for kh in key_kinases:
        if kh not in h_to_j:
            continue
        j = h_to_j[kh]
        disp = "LIMK1" if kh == "LIMK1_TYR" else hgnc[j]
        base_sub["f_p"], base_sub["f_m"] = E_tcga[:, j], mRNA_tcga[:, j]
        for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
            r = head_to_head_clinical_cox(base_sub, t_col, e_col, "f_p", "f_m", ["age", "sex_male"], strata_cols=["cancer_code", "stage_stratum", "grade_stratum"], compute_cindex=True)
            if r["valid"]:
                ks_rows.append({"feature_category": "Predicted Kinase Activity vs Kinase mRNA", "feature": disp, "endpoint": ep_name, **{k: v for k, v in r.items() if k != "valid"}})

    s_map = {sl: i for i, sl in enumerate(site_labels)}
    for sl_cand in site_labels:
        if any(sl_cand.startswith(p) for p in ("RPS6KB1:S447", "RPS6KB1:", "RB1:", "CDK1:", "AKT1:", "MAPK1:", "MAPK3:", "EGFR:", "ERBB2:", "STAT1:", "STAT3:", "SRC:", "LCK:")):
            idx_s = s_map[sl_cand]
            base_sub["f_p"], base_sub["f_m"] = Y_sites[:, idx_s], M_sites[:, idx_s]
            for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
                r = head_to_head_clinical_cox(base_sub, t_col, e_col, "f_p", "f_m", ["age", "sex_male"], strata_cols=["cancer_code", "stage_stratum", "grade_stratum"], compute_cindex=True)
                if r["valid"]:
                    ks_rows.append({"feature_category": "Predicted Phosphosite Level vs Parent Gene mRNA", "feature": sl_cand, "endpoint": ep_name, **{k: v for k, v in r.items() if k != "valid"}})

    df_4c = pd.DataFrame(ks_rows).sort_values("pred_lrt_p")
    df_4c["pred_fdr_bh"] = bh_fdr(df_4c["pred_lrt_p"])
    df_4c["mrna_fdr_bh"] = bh_fdr(df_4c["mrna_lrt_p"])
    df_4c.to_csv(EXP_DIR / "tables/TABLE4C_TCGA_KEY_KINASES_SITES_CLINICAL_ADJUSTED_HEAD_TO_HEAD.tsv", sep="\t", index=False)

    print(f"[Step3 TCGA Head-to-Head] Completed in {time.time()-t0:.1f}s!")
    print("\n=== TABLE 4A / TABLE 2E: PAN-CANCER CLINICAL-ADJUSTED HEAD-TO-HEAD (PREDICTED vs mRNA) ===")
    cols_4a = ["analysis_population", "endpoint", "program_id", "n", "events", "clinical_base_c_index",
               "pred_hr_per_sd", "pred_ci95_lo", "pred_ci95_hi", "pred_lrt_p", "pred_c_index", "pred_delta_c_over_clinical",
               "mrna_hr_per_sd", "mrna_ci95_lo", "mrna_ci95_hi", "mrna_lrt_p", "mrna_c_index", "mrna_delta_c_over_clinical"]
    print(df_4a[cols_4a].to_string(index=False))

    print("\n=== TABLE 4B TOP 20 PER-CANCER CLINICAL-ADJUSTED HEAD-TO-HEAD ===")
    print(df_4b.head(20)[["cancer_code", "endpoint", "program_id", "n", "events", "pred_hr_per_sd", "pred_lrt_p", "pred_delta_c_over_clinical", "mrna_hr_per_sd", "mrna_lrt_p", "mrna_delta_c_over_clinical", "pred_minus_mrna_delta_c"]].to_string(index=False))

    print("\n=== TABLE 4C TOP 18 KEY KINASES & PHOSPHOSITES CLINICAL-ADJUSTED HEAD-TO-HEAD ===")
    print(df_4c.head(18)[["feature_category", "feature", "endpoint", "n", "pred_hr_per_sd", "pred_lrt_p", "pred_delta_c_over_clinical", "mrna_hr_per_sd", "mrna_lrt_p", "mrna_delta_c_over_clinical", "pred_minus_mrna_delta_c"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
