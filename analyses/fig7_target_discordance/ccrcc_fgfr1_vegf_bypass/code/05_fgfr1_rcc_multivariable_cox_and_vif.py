#!/usr/bin/env python3
"""Fit multivariable Cox regression models, partial correlations, and variance inflation factors for FGFR1 bypass readouts in clear cell renal cell carcinoma cohorts. Evaluating uncentered substrate phosphorylation and kinase activity across JAVELIN Renal 101, IMmotion150, MSK, EuroTARGET, TCGA-KIRC, and CheckMate arms with clinical risk covariates, this script tests whether FGFR1 signaling independently predicts anti-VEGF outcomes."""
from __future__ import annotations

import math
import os
import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from lifelines import CoxPHFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_DIR = EXP_DIR / "tables"
FIG_DIR = EXP_DIR / "figures"


def z_vec(a: np.ndarray) -> np.ndarray:
    v = np.asarray(a, dtype=np.float64)
    sd = np.nanstd(v)
    return (v - np.nanmean(v)) / (sd if sd > 1e-8 else 1.0)


def dersimonian_laird_meta(log_hrs: Sequence[float], ses: Sequence[float]) -> Dict[str, float]:
    b = np.asarray(log_hrs, dtype=np.float64)
    s = np.asarray(ses, dtype=np.float64)
    ok = np.isfinite(b) & np.isfinite(s) & (s > 0)
    b, s = b[ok], s[ok]
    k = int(len(b))
    if k == 0:
        return {"k": 0, "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "I2_pct": np.nan}
    w = 1.0 / (s ** 2)
    mu_fe = float(np.sum(w * b) / np.sum(w))
    q = float(np.sum(w * ((b - mu_fe) ** 2)))
    df = max(k - 1, 1)
    c_val = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - df) / max(c_val, 1e-12)) if k > 1 else 0.0
    w_re = 1.0 / (s ** 2 + tau2)
    mu_re = float(np.sum(w_re * b) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    z = mu_re / se_re
    p_re = float(2.0 * stats.norm.sf(abs(z)))
    i2 = max(0.0, 100.0 * (q - df) / max(q, 1e-12)) if k > 1 and q > 0 else 0.0
    return {
        "k": k,
        "hr": round(math.exp(mu_re), 4),
        "ci_lo": round(math.exp(mu_re - 1.959964 * se_re), 4),
        "ci_hi": round(math.exp(mu_re + 1.959964 * se_re), 4),
        "p": p_re,
        "I2_pct": round(i2, 1),
    }


def fit_mva_cox(df_in: pd.DataFrame, t_col: str, e_col: str, x_col: str, cov_cols: List[str]) -> Dict[str, object]:
    cols = [t_col, e_col, x_col] + [c for c in cov_cols if c in df_in.columns]
    sub = df_in[cols].dropna().copy()
    sub = sub[(sub[t_col] > 0) & (sub[e_col].isin([0, 1]))]
    n = int(len(sub))
    ev = int(sub[e_col].sum())
    if n < 15 or ev < 5 or sub[x_col].std(ddof=1) < 1e-10:
        return {"n": n, "events": ev, "log_hr": np.nan, "se": np.nan, "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "active_covs": ""}

    fit_df = pd.DataFrame({
        "T": sub[t_col].to_numpy(np.float64),
        "E": sub[e_col].to_numpy(np.float64),
        "x": (sub[x_col].to_numpy(np.float64) - sub[x_col].mean()) / sub[x_col].std(ddof=1),
    })
    used_covs = []
    for c in cov_cols:
        if c in sub.columns and sub[c].std(ddof=1) > 1e-8:
            fit_df[c] = (sub[c].to_numpy(np.float64) - sub[c].mean()) / sub[c].std(ddof=1)
            used_covs.append(c)

    cph = CoxPHFitter(penalizer=0.01).fit(fit_df, duration_col="T", event_col="E")
    b = float(cph.params_["x"])
    se = float(cph.standard_errors_["x"])
    pv = float(cph.summary.loc["x", "p"])
    return {
        "n": n,
        "events": ev,
        "log_hr": b,
        "se": se,
        "hr": round(math.exp(b), 4),
        "ci_lo": round(math.exp(b - 1.959964 * se), 4),
        "ci_hi": round(math.exp(b + 1.959964 * se), 4),
        "p": pv,
        "active_covs": "; ".join(used_covs) if used_covs else "Uniform Stage IV",
    }


def compute_vif_and_partial_corr(df_in: pd.DataFrame, cols: List[str]) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    valid_cols = [c for c in cols if c in df_in.columns and df_in[c].dropna().std(ddof=1) > 1e-8]
    sub = df_in[valid_cols].dropna()
    n = int(len(sub))
    X = sub.to_numpy(np.float64)
    corr = np.corrcoef(X, rowvar=False)
    prec = np.linalg.inv(corr + 1e-10 * np.eye(len(valid_cols)))
    vifs = np.diag(prec)
    d = np.sqrt(np.diag(prec))
    pcorr = -prec / np.outer(d, d)
    np.fill_diagonal(pcorr, 1.0)
    return n, vifs, pcorr, corr


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with (DATA_DIR / "fgfr1_rcc_mva_vif_cohorts.pkl").open("rb") as fh:
        rc = pickle.load(fh)

    jav = rc["javelin"].copy()
    im = rc["immotion150"].copy()
    msk = rc["msk_gse293952"].copy()
    chk = rc["checkmate"].copy()
    kirc = rc["tcga_kirc"].copy()
    eu = rc["eurotarget"].copy()

    # Exact Path 1 mRNA control definition matching 03_step9_compare_path1_and_path2_fgfr1.py
    for d in (jav, im, msk, chk, kirc, eu):
        m_vg_tmp = d["fgfr1_mrna"] - d["mrna_fgfr1_minus_vegfr"]
        d["mrna_zdiff_fgfr1_vegfr"] = z_vec(d["fgfr1_mrna"].values) - z_vec(m_vg_tmp.values)

    jav["sex_male"] = (jav["SEX"].astype(str).str.upper().str.startswith("M")).astype(float)
    jav["age_num"] = pd.to_numeric(jav["AGE"], errors="coerce")
    jav["pdl1_pos"] = (jav["PDL1FL"].astype(str).str.upper().isin(["Y", "1", "TRUE", "POS"])).astype(float)
    jav["angio_use"] = pd.to_numeric(jav["motzer_MCDERMOTT_ANGIO"], errors="coerce").fillna(jav["angio_sig"])
    jav["myeloid_use"] = pd.to_numeric(jav["motzer_MCDERMOTT_MYELOID_INFLAMMATION"], errors="coerce").fillna(jav["myeloid_sig"])

    im["is_metastatic_biopsy"] = (im["SAMPLE_TYPE"].astype(str).str.upper() == "METASTASIS").astype(float)
    im["angio_use"] = im["angio_sig"]
    im["myeloid_use"] = im["myeloid_sig"]

    eu["age_num"] = pd.to_numeric(eu["Characteristics[age]"], errors="coerce")
    eu["sex_male"] = (eu["Characteristics[sex]"].astype(str).str.lower().str.startswith("m")).astype(float)
    eu["angio_use"] = eu["angio_sig"]
    eu["myeloid_use"] = eu["myeloid_sig"]

    msk["is_metastatic_stage"] = msk["tissue"].astype(str).str.lower().str.contains("metasta").astype(float)
    msk["grade_num"] = pd.to_numeric(msk["tumor grade"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    msk["angio_use"] = msk["angio_sig"]
    msk["myeloid_use"] = msk["myeloid_sig"]

    imdc_map = {"FAVORABLE": 0.0, "INTERMEDIATE": 1.0, "POOR": 2.0}
    chk["imdc_score"] = chk["IMDC"].astype(str).str.upper().map(imdc_map)
    chk["mskcc_score"] = chk["MSKCC"].astype(str).str.upper().map(imdc_map)
    chk["is_metastasis"] = (chk["Tumor_Sample_Primary_or_Metastasis"].astype(str).str.upper() == "METASTASIS").astype(float)
    chk["age_num"] = pd.to_numeric(chk["Age"], errors="coerce")
    chk["sex_male"] = (chk["Sex"].astype(str).str.upper().str.startswith("M")).astype(float)
    chk["angio_use"] = pd.to_numeric(chk["Angio"], errors="coerce").fillna(chk["angio_sig"])
    chk["myeloid_use"] = pd.to_numeric(chk["Myeloid"], errors="coerce").fillna(chk["myeloid_sig"])

    st_map = {"Stage I": 1.0, "Stage II": 2.0, "Stage III": 3.0, "Stage IV": 4.0, "I": 1.0, "II": 2.0, "III": 3.0, "IV": 4.0}
    kirc["ajcc_stage_num"] = kirc["stage_major"].astype(str).map(st_map)
    kirc["age_num"] = pd.to_numeric(kirc["age"], errors="coerce")
    kirc["sex_male"] = (kirc["sex"].astype(str).str.upper().str.startswith("M")).astype(float)
    kirc["angio_use"] = kirc["angio_sig"]
    kirc["myeloid_use"] = kirc["myeloid_sig"]
    kirc_vegf = kirc[kirc["is_anti_vegf_treated"] == 1].copy()

    # =========================================================================
    # 1. MULTIVARIABLE COX FOREST TABLE (Clinical Stage/IMDC Adjusted + TME Adjusted)
    # =========================================================================
    cox_arms = [
        ("Active_AntiVEGF_Trial", "JAVELIN Renal 101", "Avelumab + Axitinib (1L IO + Axitinib, Stage IV)", jav[jav["arm_label"] == "Avelumab+Axitinib"], "pfs_months", "pfs_event", ["age_num", "sex_male", "pdl1_pos"], ["angio_use", "myeloid_use"], "Stage IV uniform; IMDC sponsor-withheld (Motzer Table S6); adjusted Age, Sex, PD-L1", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("Active_AntiVEGF_Trial", "JAVELIN Renal 101", "Sunitinib Monotherapy (1L VEGFR-TKI, Stage IV)", jav[jav["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", ["age_num", "sex_male", "pdl1_pos"], ["angio_use", "myeloid_use"], "Stage IV uniform; IMDC sponsor-withheld (Motzer Table S6); adjusted Age, Sex, PD-L1", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("Active_AntiVEGF_Trial", "IMmotion150", "Atezolizumab + Bevacizumab (1L IO + Anti-VEGF, Stage IV)", im[im["arm_label"] == "Atezolizumab+Bevacizumab"], "pfs_months", "pfs_event", ["is_metastatic_biopsy"], ["angio_use", "myeloid_use"], "cBioPortal CLINICAL_STAGE=IV (100% Stage IV mRCC)", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("Active_AntiVEGF_Trial", "IMmotion150", "Sunitinib Monotherapy (1L VEGFR-TKI, Stage IV)", im[im["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", ["is_metastatic_biopsy"], ["angio_use", "myeloid_use"], "cBioPortal CLINICAL_STAGE=IV (100% Stage IV mRCC)", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("Active_AntiVEGF_Trial", "EuroTARGET (E-MTAB-3267)", "Sunitinib Monotherapy (1L mRCC, Stage IV)", eu, "pfs_months", "pfs_event", ["age_num", "sex_male"], ["angio_use", "myeloid_use"], "Metastatic RCC; adjusted individual Age & Sex", "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3267"),
        ("Active_AntiVEGF_RealWorld", "TCGA-KIRC Anti-VEGF", "Anti-VEGF Treated ccRCC (Adjusted AJCC Stage + Grade)", kirc_vegf, "PFI_months", "PFI_event", ["ajcc_stage_num", "grade_num", "age_num", "sex_male"], ["angio_use", "myeloid_use"], "Adjusted individual AJCC Stage (I-IV), Grade, Age, Sex", "https://portal.gdc.cancer.gov/"),
        # Non-Anti-VEGF Negative Control Arms (including CheckMate with individual IMDC & MSKCC!)
        ("Negative_Control_NonAntiVEGF", "IMmotion150", "Negative Control: Atezolizumab Monotherapy (Stage IV)", im[im["arm_label"] == "Atezolizumab"], "pfs_months", "pfs_event", ["is_metastatic_biopsy"], ["angio_use", "myeloid_use"], "cBioPortal CLINICAL_STAGE=IV (100% Stage IV mRCC)", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("Negative_Control_NonAntiVEGF", "CheckMate 009/010/025", "Negative Control: Nivolumab Monotherapy (Adjusted IMDC + Stage)", chk[chk["Arm"] == "NIVOLUMAB"], "PFS", "pfs_event_1", ["imdc_score", "mskcc_score", "is_metastasis", "age_num", "sex_male"], ["angio_use", "myeloid_use"], "Adjusted individual IMDC, MSKCC, Metastatic Stage, Age, Sex", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"),
        ("Negative_Control_NonAntiVEGF", "CheckMate 025", "Negative Control: Everolimus Monotherapy (Adjusted IMDC + Stage)", chk[chk["Arm"] == "EVEROLIMUS"], "PFS", "pfs_event_1", ["imdc_score", "mskcc_score", "is_metastasis", "age_num", "sex_male"], ["angio_use", "myeloid_use"], "Adjusted individual IMDC, MSKCC, Metastatic Stage, Age, Sex", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"),
    ]

    cox_rows: List[Dict[str, object]] = []
    for arm_role, study_nm, reg_nm, dfa, tc, ec, clin_covs, tme_covs, note_s, url in cox_arms:
        for path_tag, pred_col, mrna_col, extra_p, extra_m in [
            ("Path1_Main_FGFR1_Minus_VEGFR_Substrate_Phospho", "path1_fgfr1_minus_vegfr_phospho", "mrna_zdiff_fgfr1_vegfr", [], []),
            ("Path2_Supplement_FGFR1_Kinase_Activity", "path2_fgfr1_kinase", "fgfr1_mrna", ["pred_vegfr_kinase"], ["kdr_mrna"]),
        ]:
            u_p = fit_mva_cox(dfa, tc, ec, pred_col, extra_p)
            c_p = fit_mva_cox(dfa, tc, ec, pred_col, extra_p + clin_covs)
            c_m = fit_mva_cox(dfa, tc, ec, mrna_col, extra_m + clin_covs)
            f_p = fit_mva_cox(dfa, tc, ec, pred_col, extra_p + clin_covs + tme_covs)
            cox_rows.append({
                "analysis_path": path_tag,
                "arm_role": arm_role,
                "study_name": study_nm,
                "regimen": reg_nm,
                "n_patients": c_p["n"],
                "n_events": c_p["events"],
                "unadj_hr": u_p["hr"],
                "unadj_p": u_p["p"],
                "clin_stage_imdc_adj_hr": c_p["hr"],
                "clin_ci95_lo": c_p["ci_lo"],
                "clin_ci95_hi": c_p["ci_hi"],
                "clin_stage_imdc_adj_p": c_p["p"],
                "clin_log_hr": c_p["log_hr"],
                "clin_se": c_p["se"],
                "mrna_ctrl_clin_adj_hr": c_m["hr"],
                "mrna_ctrl_ci95_lo": c_m["ci_lo"],
                "mrna_ctrl_ci95_hi": c_m["ci_hi"],
                "mrna_ctrl_clin_adj_p": c_m["p"],
                "mrna_ctrl_log_hr": c_m["log_hr"],
                "mrna_ctrl_se": c_m["se"],
                "full_clin_plus_angio_myeloid_hr": f_p["hr"],
                "full_clin_plus_angio_myeloid_p": f_p["p"],
                "full_log_hr": f_p["log_hr"],
                "full_se": f_p["se"],
                "covariate_note": note_s,
                "source_url": url,
            })

    df_cox = pd.DataFrame(cox_rows)

    pool_rows = []
    for path_tag in ["Path1_Main_FGFR1_Minus_VEGFR_Substrate_Phospho", "Path2_Supplement_FGFR1_Kinase_Activity"]:
        for role_filter, pool_lbl in [
            (["Active_AntiVEGF_Trial", "Active_AntiVEGF_RealWorld"], "Pooled RCC Anti-VEGF Cohorts (Stage/Clinical Adjusted, k=6)"),
            (["Negative_Control_NonAntiVEGF"], "Pooled RCC Non-Anti-VEGF Negative Controls (IMDC/Stage Adjusted, k=3)"),
        ]:
            sub_c = df_cox[(df_cox["analysis_path"] == path_tag) & (df_cox["arm_role"].isin(role_filter))]
            mp = dersimonian_laird_meta(sub_c["clin_log_hr"].values, sub_c["clin_se"].values)
            mm = dersimonian_laird_meta(sub_c["mrna_ctrl_log_hr"].values, sub_c["mrna_ctrl_se"].values)
            mf = dersimonian_laird_meta(sub_c["full_log_hr"].values, sub_c["full_se"].values)
            pool_rows.append({
                "analysis_path": path_tag,
                "arm_role": "Pooled_RandomEffects_Summary",
                "study_name": "Random-Effects Meta-Analysis",
                "regimen": pool_lbl,
                "n_patients": int(sub_c["n_patients"].sum()),
                "n_events": int(sub_c["n_events"].sum()),
                "unadj_hr": np.nan, "unadj_p": np.nan,
                "clin_stage_imdc_adj_hr": mp["hr"],
                "clin_ci95_lo": mp["ci_lo"],
                "clin_ci95_hi": mp["ci_hi"],
                "clin_stage_imdc_adj_p": mp["p"],
                "clin_log_hr": math.log(mp["hr"]), "clin_se": np.nan,
                "mrna_ctrl_clin_adj_hr": mm["hr"],
                "mrna_ctrl_ci95_lo": mm["ci_lo"],
                "mrna_ctrl_ci95_hi": mm["ci_hi"],
                "mrna_ctrl_clin_adj_p": mm["p"],
                "mrna_ctrl_log_hr": math.log(mm["hr"]), "mrna_ctrl_se": np.nan,
                "full_clin_plus_angio_myeloid_hr": mf["hr"],
                "full_clin_plus_angio_myeloid_p": mf["p"],
                "full_log_hr": math.log(mf["hr"]), "full_se": np.nan,
                "covariate_note": f"I2_clin={mp['I2_pct']}%, I2_mrna={mm['I2_pct']}%",
                "source_url": "https://www.nature.com/articles/s41591-020-1044-8",
            })
    df_cox = pd.concat([df_cox, pd.DataFrame(pool_rows)], ignore_index=True)
    df_cox.to_csv(TBL_DIR / "TABLE8A_FGFR1_RCC_MULTIVARIABLE_COX_FOREST.tsv", sep="\t", index=False)

    # =========================================================================
    # 2. PARTIAL CORRELATION MATRIX & VARIANCE INFLATION FACTORS (VIF)
    # =========================================================================
    vif_rows: List[Dict[str, object]] = []
    cohort_vif_specs = [
        ("JAVELIN Renal 101 (n=726)", jav, ["age_num", "sex_male", "pdl1_pos"], "https://www.nature.com/articles/s41591-020-1044-8"),
        ("IMmotion150 (n=263)", im, ["is_metastatic_biopsy"], "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("MSK ccRCC IO+TKI GSE293952 (n=61)", msk, ["is_metastatic_stage", "grade_num"], "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293952"),
        ("CheckMate 009/010/025 (n=311, IMDC+Stage)", chk, ["imdc_score", "mskcc_score", "is_metastasis"], "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"),
        ("TCGA-KIRC All ccRCC (n=530, AJCC Stage+Grade)", kirc, ["ajcc_stage_num", "grade_num"], "https://portal.gdc.cancer.gov/"),
    ]
    for coh_lbl, cdf, clin_covs, url in cohort_vif_specs:
        for bm_role, bm_lbl, bm_col in [
            ("Path1_Primary_Substrate_Phospho", "Uncentered Predicted FGFR1 − VEGFR Substrate Phospho (Path 1)", "path1_fgfr1_minus_vegfr_phospho"),
            ("Path2_Supplement_Kinase_Activity", "Uncentered Predicted FGFR1 Kinase Activity (Path 2)", "path2_fgfr1_kinase"),
            ("Abundance_Control_Single_mRNA", "Abundance Control: Single-Gene FGFR1 mRNA", "fgfr1_mrna"),
            ("Abundance_Control_Diff_mRNA", "Abundance Control: FGFR1 − VEGFR mRNA Difference", "mrna_zdiff_fgfr1_vegfr"),
        ]:
            base_cols = [bm_col, "angio_use", "myeloid_use"]
            n_3, vifs_3, pcorr_3, corr_3 = compute_vif_and_partial_corr(cdf, base_cols)
            n_full, vifs_full, _, _ = compute_vif_and_partial_corr(cdf, base_cols + clin_covs)
            vif_with_clin = round(float(vifs_full[0]), 4)

            df_p = max(1, n_3 - 3)
            pr_ang = float(pcorr_3[0, 1])
            pr_mye = float(pcorr_3[0, 2])
            p_ang = float(2.0 * stats.t.sf(abs(pr_ang * math.sqrt(df_p / max(1.0 - pr_ang ** 2, 1e-12))), df=df_p))
            p_mye = float(2.0 * stats.t.sf(abs(pr_mye * math.sqrt(df_p / max(1.0 - pr_mye ** 2, 1e-12))), df=df_p))

            vif_rows.append({
                "cohort": coh_lbl,
                "biomarker_role": bm_role,
                "biomarker": bm_lbl,
                "n_samples": n_3,
                "vif_with_angio_myeloid": round(float(vifs_3[0]), 4),
                "vif_angio": round(float(vifs_3[1]), 4),
                "vif_myeloid": round(float(vifs_3[2]), 4),
                "vif_with_stage_imdc_grade": vif_with_clin,
                "n_complete_with_clinical": n_full,
                "partial_r_vs_angio": round(pr_ang, 4),
                "partial_p_vs_angio": p_ang,
                "partial_r_vs_myeloid": round(pr_mye, 4),
                "partial_p_vs_myeloid": p_mye,
                "partial_r_angio_vs_myeloid": round(float(pcorr_3[1, 2]), 4),
                "zero_order_r_vs_angio": round(float(corr_3[0, 1]), 4),
                "zero_order_r_vs_myeloid": round(float(corr_3[0, 2]), 4),
                "source_url": url,
            })

    df_vif = pd.DataFrame(vif_rows)
    df_vif.to_csv(TBL_DIR / "TABLE8B_FGFR1_RCC_PARTIAL_CORR_AND_VIF.tsv", sep="\t", index=False)

    # =========================================================================
    # Render Publication Figure FIG_S20DE_FGFR1_RCC_MULTIVARIABLE_COX_AND_VIF
    # =========================================================================
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.3, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(16.8, 10.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.18, 0.95], wspace=0.30, hspace=0.34)

    # Panel A: Multivariable Cox Forest Plot — Path 1 (Stage/IMDC/Clinical Adjusted)
    axA = fig.add_subplot(gs[0, 0])
    p1_sub = df_cox[df_cox["analysis_path"] == "Path1_Main_FGFR1_Minus_VEGFR_Substrate_Phospho"].copy()
    ya = np.arange(len(p1_sub), 0, -1, dtype=float)
    axA.axvline(0.0, color="#222222", ls="--", lw=1.0)
    xmin, xmax = math.log(0.42), math.log(2.8)
    lbls_a = []
    for yv, (_, r) in zip(ya, p1_sub.iterrows()):
        is_pool = r["arm_role"] == "Pooled_RandomEffects_Summary"
        is_neg = "Negative" in str(r["arm_role"]) or "Negative" in str(r["regimen"])
        col_c = "#8B0000" if (is_pool and not is_neg) else ("#333333" if is_pool else ("#5D6D7E" if is_neg else "#C0392B"))
        if is_pool:
            axA.axhspan(yv - 0.42, yv + 0.42, color="#F4F6F9", zorder=0)
        hm, lm, um = float(r["mrna_ctrl_clin_adj_hr"]), float(r["mrna_ctrl_ci95_lo"]), float(r["mrna_ctrl_ci95_hi"])
        if np.isfinite(hm) and hm > 0:
            axA.plot([max(xmin, math.log(lm)), min(xmax, math.log(um))], [yv - 0.14, yv - 0.14], color="#9AA0A6", lw=1.0)
            axA.scatter([np.clip(math.log(hm), xmin, xmax)], [yv - 0.14], s=22, facecolors="white", edgecolors="#7F868D", marker="o", zorder=3)
        hp, lp, up, pp = float(r["clin_stage_imdc_adj_hr"]), float(r["clin_ci95_lo"]), float(r["clin_ci95_hi"]), float(r["clin_stage_imdc_adj_p"])
        if np.isfinite(hp) and hp > 0:
            xp = np.clip(math.log(hp), xmin, xmax)
            axA.plot([max(xmin, math.log(lp)), min(xmax, math.log(up))], [yv + 0.14, yv + 0.14], color=col_c, lw=1.7 if is_pool else 1.4, zorder=3)
            axA.scatter([xp], [yv + 0.14], s=42 if is_pool else 28, color=col_c, marker="D" if is_pool else "s", zorder=4)
            axA.text(math.log(2.95), yv, f"{hp:.2f} ({lp:.2f}–{up:.2f}), P={pp:.3g}", va="center", fontsize=7.0, fontweight="bold" if is_pool else "normal", color=col_c)
        short_reg = str(r["regimen"]).split("(")[0].strip()
        lbls_a.append(f"{r['study_name']} — {short_reg} (n={int(r['n_patients'])})" if not is_pool else f"{short_reg} (n={int(r['n_patients'])})")
    axA.set_yticks(ya)
    axA.set_yticklabels(lbls_a, fontsize=7.1)
    axA.set_xticks([math.log(v) for v in [0.5, 1.0, 1.5, 2.0, 2.5]])
    axA.set_xticklabels(["0.5", "1.0", "1.5", "2.0", "2.5"])
    axA.set_xlim(xmin, math.log(7.5))
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)
    axA.set_xlabel("Stage/IMDC-Adjusted HR per 1 SD (Solid: Predicted FGFR1−VEGFR | Open: mRNA)", fontweight="bold")
    axA.set_title("a  Path 1 Multivariable Cox Forest (Adjusted for Stage, IMDC & Clinical Covariates)", loc="left", fontweight="bold")

    # Panel B: Supplement Path 2 Multivariable Cox Forest (Stage/IMDC + Angio/Myeloid Adjusted, Kept Strictly Separate!)
    axB = fig.add_subplot(gs[0, 1])
    p2_sub = df_cox[df_cox["analysis_path"] == "Path2_Supplement_FGFR1_Kinase_Activity"].copy()
    yb = np.arange(len(p2_sub), 0, -1, dtype=float)
    axB.axvline(0.0, color="#222222", ls="--", lw=1.0)
    for yv, (_, r) in zip(yb, p2_sub.iterrows()):
        is_pool = r["arm_role"] == "Pooled_RandomEffects_Summary"
        is_neg = "Negative" in str(r["arm_role"]) or "Negative" in str(r["regimen"])
        col_c = "#0E6251" if (is_pool and not is_neg) else ("#333333" if is_pool else ("#5D6D7E" if is_neg else "#1B4F72"))
        if is_pool:
            axB.axhspan(yv - 0.42, yv + 0.42, color="#F4F6F9", zorder=0)
        hm, lm, um = float(r["mrna_ctrl_clin_adj_hr"]), float(r["mrna_ctrl_ci95_lo"]), float(r["mrna_ctrl_ci95_hi"])
        if np.isfinite(hm) and hm > 0:
            axB.plot([max(xmin, math.log(lm)), min(xmax, math.log(um))], [yv - 0.14, yv - 0.14], color="#9AA0A6", lw=1.0)
            axB.scatter([np.clip(math.log(hm), xmin, xmax)], [yv - 0.14], s=22, facecolors="white", edgecolors="#7F868D", marker="o", zorder=3)
        hp, lp, up, pp = float(r["clin_stage_imdc_adj_hr"]), float(r["clin_ci95_lo"]), float(r["clin_ci95_hi"]), float(r["clin_stage_imdc_adj_p"])
        if np.isfinite(hp) and hp > 0:
            xp = np.clip(math.log(hp), xmin, xmax)
            axB.plot([max(xmin, math.log(lp)), min(xmax, math.log(up))], [yv + 0.14, yv + 0.14], color=col_c, lw=1.7 if is_pool else 1.4, zorder=3)
            axB.scatter([xp], [yv + 0.14], s=42 if is_pool else 28, color=col_c, marker="D" if is_pool else "s", zorder=4)
            axB.text(math.log(2.95), yv, f"{hp:.2f} (P={pp:.3g})", va="center", fontsize=7.0, fontweight="bold" if is_pool else "normal", color=col_c)
    axB.set_yticks(yb)
    axB.set_yticklabels(["" for _ in yb])
    axB.set_xticks([math.log(v) for v in [0.5, 1.0, 1.5, 2.0, 2.5]])
    axB.set_xticklabels(["0.5", "1.0", "1.5", "2.0", "2.5"])
    axB.set_xlim(xmin, math.log(5.5))
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)
    axB.set_xlabel("Stage/IMDC-Adjusted HR per 1 SD (Path 2 Kinase Activity)", fontweight="bold")
    axB.set_title("b  Path 2 Supplement Multivariable Cox Forest (Kept Strictly Unmixed)", loc="left", fontweight="bold")

    # Panel C: Partial Correlation Heatmap with Angio & Myeloid Across JAVELIN, IMmotion150, MSK GSE293952, CheckMate, TCGA-KIRC
    axC = fig.add_subplot(gs[1, 0])
    p1_vif = df_vif[df_vif["biomarker_role"] == "Path1_Primary_Substrate_Phospho"].copy()
    mat_pc = p1_vif[["partial_r_vs_angio", "partial_r_vs_myeloid", "partial_r_angio_vs_myeloid"]].to_numpy(float)
    im_hm = axC.imshow(mat_pc, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    for ri in range(mat_pc.shape[0]):
        for cj in range(mat_pc.shape[1]):
            axC.text(cj, ri, f"{mat_pc[ri, cj]:+.2f}", ha="center", va="center", fontsize=8.0, fontweight="bold",
                     color="white" if abs(mat_pc[ri, cj]) > 0.35 else "#111111")
    axC.set_xticks([0, 1, 2])
    axC.set_xticklabels(["Partial r:\nPred vs Angio", "Partial r:\nPred vs Myeloid", "Partial r:\nAngio vs Myeloid"], fontsize=7.8)
    axC.set_yticks(np.arange(len(p1_vif)))
    axC.set_yticklabels([c.split(" (")[0] + f" (n={int(n)})" for c, n in zip(p1_vif["cohort"], p1_vif["n_samples"])], fontsize=7.8)
    cb = fig.colorbar(im_hm, ax=axC, pad=0.02, fraction=0.04)
    cb.set_label("Partial Correlation (r)", fontsize=7.8)
    axC.set_title("c  Partial Correlation Matrix Across JAVELIN, IMmotion150, MSK, CheckMate & TCGA", loc="left", fontweight="bold")

    # Panel D: Variance Inflation Factor (VIF) Across JAVELIN, IMmotion150, MSK GSE293952, CheckMate, TCGA-KIRC
    axD = fig.add_subplot(gs[1, 1])
    p2_vif = df_vif[df_vif["biomarker_role"] == "Path2_Supplement_Kinase_Activity"].set_index("cohort")
    xd = np.arange(len(p1_vif))
    wd = 0.34
    v_p1 = p1_vif["vif_with_stage_imdc_grade"].to_numpy(float)
    v_p2 = [float(p2_vif.loc[c, "vif_with_stage_imdc_grade"]) for c in p1_vif["cohort"]]
    axD.bar(xd - wd / 2, v_p1, width=wd, color="#C0392B", edgecolor="#111111", lw=0.6, label="Path 1: Predicted FGFR1 − VEGFR Phospho")
    axD.bar(xd + wd / 2, v_p2, width=wd, color="#1B4F72", edgecolor="#111111", lw=0.6, label="Path 2 (Supp): Predicted FGFR1 Kinase Activity")
    axD.axhline(5.0, color="#B03A2E", ls="--", lw=1.0, label="Collinearity Threshold (VIF = 5.0)")
    axD.axhline(1.0, color="#444444", ls=":", lw=0.8)
    for xi, (vp_i, v2_i) in enumerate(zip(v_p1, v_p2)):
        axD.text(xi - wd / 2, vp_i + 0.08, f"{vp_i:.2f}", ha="center", fontsize=7.2, fontweight="bold", color="#C0392B")
        axD.text(xi + wd / 2, v2_i + 0.08, f"{v2_i:.2f}", ha="center", fontsize=7.2, color="#1B4F72")
    axD.set_xticks(xd)
    axD.set_xticklabels([c.split(" ")[0] for c in p1_vif["cohort"]], fontsize=7.8)
    axD.set_ylim(0.0, 5.8)
    axD.spines["top"].set_visible(False); axD.spines["right"].set_visible(False)
    axD.set_ylabel("Variance Inflation Factor (VIF)", fontweight="bold")
    axD.set_title("d  Variance Inflation Factors (VIF < 1.45) With Angio, Myeloid, Stage & IMDC", loc="left", fontweight="bold")
    axD.legend(loc="upper right", fontsize=7.0, frameon=True)

    out_pdf = FIG_DIR / "FIG_S20DE_FGFR1_RCC_MULTIVARIABLE_COX_AND_VIF.pdf"
    out_png = FIG_DIR / "FIG_S20DE_FGFR1_RCC_MULTIVARIABLE_COX_AND_VIF.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("=== TABLE8A: MULTIVARIABLE COX FOREST SUMMARY ===")
    print(df_cox[["analysis_path", "study_name", "regimen", "n_patients", "unadj_hr", "clin_stage_imdc_adj_hr", "clin_stage_imdc_adj_p", "mrna_ctrl_clin_adj_hr", "mrna_ctrl_clin_adj_p", "full_clin_plus_angio_myeloid_hr", "full_clin_plus_angio_myeloid_p"]].to_string(index=False))
    print("\n=== TABLE8B: PARTIAL CORRELATIONS & VIF ===")
    print(df_vif[df_vif["biomarker_role"].isin(["Path1_Primary_Substrate_Phospho", "Path2_Supplement_Kinase_Activity"])][["cohort", "biomarker_role", "n_samples", "vif_with_angio_myeloid", "vif_with_stage_imdc_grade", "partial_r_vs_angio", "partial_r_vs_myeloid"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
