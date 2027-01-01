#!/usr/bin/env python3
"""Evaluates predicted angiogenic signaling and matched mRNA signatures for predicting bevacizumab benefit in the randomized ICON7 ovarian cancer trial (n=380 overall; n=359 manuscript subtype cohort). Computes arm-stratified Kaplan-Meier estimates and Cox progression hazard ratios to test cross-cancer generalization of VEGFR pathway-based anti-angiogenic treatment selection beyond renal cell carcinoma."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive
import os, math, sys, warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import h5py
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats
warnings.filterwarnings('ignore')
PKG_ROOT = Path(os.environ.get('REPRO_PKG_ROOT', Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get('REPRO_DATA_DIR', PKG_ROOT / 'data'))
EXP_DIR = Path(os.environ.get('REPRO_OUT_DIR', PKG_ROOT / 'output'))
(EXP_DIR / 'tables').mkdir(parents=True, exist_ok=True)
(EXP_DIR / '_work_cache').mkdir(parents=True, exist_ok=True)
_SHARED_DIR = str(Path(__file__).resolve().parents[3] / "_shared")
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)
from fast_stratified_cox import fit_stratified_cox_fast

JAVELIN_LOCKED_ABS_CUTPOINT_BULK = 0.5144305

MOTZER_ANGIO_26 = [
    "NRARP", "RAMP2", "ARHGEF15", "VIP", "NRXN3", "KDR", "SMAD6", "KCNAB1", "CALCRL",
    "NOTCH4", "AQP1", "RAMP3", "TEK", "FLT1", "GATA2", "CACNB2", "ECSCR", "GJA5",
    "ENPP2", "CASQ2", "PTPRB", "TBX2", "ATP1A2", "CD34", "HEY2", "EDNRB",
]
IMMOTION_ANGIO_6 = ["VEGFA", "KDR", "ESM1", "PECAM1", "ANGPTL4", "CD34"]


def km_and_cox_regimen(t: np.ndarray, e: np.ndarray, a: np.ndarray) -> Dict[str, Any]:
    t1 = a == 1
    t0 = a == 0
    if t1.sum() < 5 or t0.sum() < 5:
        return {"n_total": int(len(t))}
    med1 = float(KaplanMeierFitter().fit(t[t1], e[t1]).median_survival_time_)
    med0 = float(KaplanMeierFitter().fit(t[t0], e[t0]).median_survival_time_)
    lr_p = float(logrank_test(t[t1], t[t0], event_observed_A=e[t1], event_observed_B=e[t0]).p_value)
    c = fit_stratified_cox_fast(t, e, a[:, None].astype(float), compute_cindex=True)
    b, se = float(c["beta"][0]), float(c["se"][0])
    return {
        "n_total": int(len(t)),
        "events_total": int(e.sum()),
        "n_bevacizumab": int(t1.sum()),
        "events_bevacizumab": int(e[t1].sum()),
        "median_bevacizumab_months": round(med1, 2) if math.isfinite(med1) else np.inf,
        "n_chemo_alone": int(t0.sum()),
        "events_chemo_alone": int(e[t0].sum()),
        "median_chemo_alone_months": round(med0, 2) if math.isfinite(med0) else np.inf,
        "median_gain_months": round(med1 - med0, 2) if (math.isfinite(med1) and math.isfinite(med0)) else np.nan,
        "hr_bevacizumab_vs_chemo": round(math.exp(b), 4),
        "ci95_lo": round(math.exp(b - 1.959964 * se), 4),
        "ci95_hi": round(math.exp(b + 1.959964 * se), 4),
        "logrank_p": lr_p,
        "wald_p": float(c["p"][0]),
        "c_index": round(float(c["c_index"]), 4),
        "log_hr": b,
        "se_log_hr": se,
    }


def eval_icon7_selector(
    t: np.ndarray,
    e: np.ndarray,
    a: np.ndarray,
    raw_score: np.ndarray,
    clin_cov: Optional[np.ndarray] = None,
    cutpoint: Optional[float] = None,
    low_is_bev_benefit: bool = True,
) -> Dict[str, Any]:
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0, 1]) & np.isin(a, [0, 1]) & np.isfinite(raw_score)
    if clin_cov is not None:
        ok = ok & np.isfinite(clin_cov).all(axis=1)
    t, e, a, x = t[ok].astype(float), e[ok].astype(int), a[ok].astype(float), raw_score[ok].astype(float)
    cov = clin_cov[ok].astype(float) if clin_cov is not None else None

    cut_val = float(np.median(x)) if cutpoint is None else float(cutpoint)
    if cutpoint is None:
        bev_grp = (x < cut_val) if low_is_bev_benefit else (x >= cut_val)
    else:
        bev_grp = (x <= cut_val) if low_is_bev_benefit else (x >= cut_val)

    s_dir = -x if low_is_bev_benefit else x
    ss = s_dir / max(np.std(s_dir, ddof=1), 1e-8)

    X_int = np.column_stack([a, ss, ss * a]) if cov is None else np.column_stack([a, ss, ss * a, cov])
    X_noint = np.column_stack([a, ss]) if cov is None else np.column_stack([a, ss, cov])
    mi = fit_stratified_cox_fast(t, e, X_int, compute_cindex=True)
    m0 = fit_stratified_cox_fast(t, e, X_noint, compute_cindex=False)
    lrt_p = float(stats.chi2.sf(max(0.0, 2.0 * float(mi["ll"] - m0["ll"])), df=1))

    gb = bev_grp.astype(float)
    Xb_int = np.column_stack([a, gb, gb * a]) if cov is None else np.column_stack([a, gb, gb * a, cov])
    Xb_0 = np.column_stack([a, gb]) if cov is None else np.column_stack([a, gb, cov])
    mb = fit_stratified_cox_fast(t, e, Xb_int, compute_cindex=True)
    mb0 = fit_stratified_cox_fast(t, e, Xb_0, compute_cindex=False)
    bin_lrt_p = float(stats.chi2.sf(max(0.0, 2.0 * float(mb["ll"] - mb0["ll"])), df=1))

    st_bev = km_and_cox_regimen(t[bev_grp], e[bev_grp], a[bev_grp])
    st_oth = km_and_cox_regimen(t[~bev_grp], e[~bev_grp], a[~bev_grp])

    return {
        "n_total": int(len(t)),
        "events_total": int(e.sum()),
        "cutpoint_value": round(cut_val, 5),
        "cont_regimen_diff_hr": round(math.exp(float(mi["beta"][2])), 4),
        "cont_regimen_diff_ci95_lo": round(math.exp(float(mi["beta"][2]) - 1.959964 * float(mi["se"][2])), 4),
        "cont_regimen_diff_ci95_hi": round(math.exp(float(mi["beta"][2]) + 1.959964 * float(mi["se"][2])), 4),
        "cont_regimen_diff_wald_p": float(mi["p"][2]),
        "cont_regimen_diff_lrt_p": lrt_p,
        "group_regimen_diff_hr": round(math.exp(float(mb["beta"][2])), 4),
        "group_regimen_diff_wald_p": float(mb["p"][2]),
        "group_regimen_diff_lrt_p": bin_lrt_p,
        "c_index": round(float(mi["c_index"]), 4),
        "bevacizumab_recommended_group": st_bev,
        "chemo_sufficient_group": st_oth,
    }


def main() -> int:
    clin = pd.read_csv(DATA_DIR / "icon7_380_clinical.tsv", sep="\t")
    m_ctrl = dict(np.load(DATA_DIR / "icon7_380_mrna_controls.npz", allow_pickle=False))
    vocab = [str(g) for g in m_ctrl["vocab"]]
    v2j = {g: i for i, g in enumerate(vocab)}
    R_raw = m_ctrl["raw_log2_mapped"].astype(np.float64)
    R_fitz = m_ctrl["fit_z"].astype(np.float64)

    with h5py.File(DATA_DIR / "clinical_trials_decoded_v2.h5", "r") as ht:
        hgnc = [x.decode() if isinstance(x, bytes) else str(x) for x in ht["hgnc_symbols"][:]]
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in ht["icon7_380/sample_ids"][:]]
        KDIR = np.asarray(read_archive(ht, "icon7_380/K_direct")[:], dtype=np.float64)
        Etr = np.asarray(read_archive(ht, "icon7_380/P_pathway")[:], dtype=np.float64)
        Ytot_kdr = np.asarray(ht["icon7_380/Y_total_kdr_flt1_tek"][:], dtype=np.float64)
        vegfr_y133 = np.asarray(ht["icon7_380/VEGFR_PredPhospho_133k_vec"][:], dtype=np.float64)

    assert sids == clin["sample_id"].tolist(), "Sample order mismatch!"
    h2j = {h: i for i, h in enumerate(hgnc)}
    vegfr_kdir = vegfr_y133
    vegfr_ppath = np.mean(Etr[:, [h2j["KDR"], h2j["FLT1"], h2j["TEK"]]], axis=1)
    vegfr_ytot = np.mean(Ytot_kdr, axis=1) if Ytot_kdr.shape[1] > 0 else vegfr_kdir
    vegfr_mrna_raw = np.nanmean(R_raw[:, [v2j["KDR"], v2j["FLT1"], v2j["TEK"]]], axis=1)
    vegfr_mrna_fitz = np.nanmean(R_fitz[:, [v2j["KDR"], v2j["FLT1"], v2j["TEK"]]], axis=1)
    motzer26_idx = [v2j[g] for g in MOTZER_ANGIO_26 if g in v2j and np.isfinite(R_raw[:, v2j[g]]).any()]
    imm6_idx = [v2j[g] for g in IMMOTION_ANGIO_6 if g in v2j and np.isfinite(R_raw[:, v2j[g]]).any()]
    motzer26_mrna = np.nanmean(R_raw[:, motzer26_idx], axis=1)
    imm6_mrna = np.nanmean(R_raw[:, imm6_idx], axis=1)

    clin_scores = clin.copy()
    clin_scores["VEGFR_PredActivity_Bulk"] = vegfr_kdir
    clin_scores["VEGFR_PredPhospho_Sites"] = vegfr_ytot
    clin_scores["VEGFR_mRNA_raw"] = vegfr_mrna_raw
    clin_scores["VEGFR_mRNA_fitz"] = vegfr_mrna_fitz
    clin_scores["Motzer_Angio26_mRNA"] = motzer26_mrna
    clin_scores["IMmotion_Angio6_mRNA"] = imm6_mrna
    clin_scores["VEGFR_PredPhospho_133k"] = vegfr_y133
    clin_scores.to_csv(EXP_DIR / "_work_cache/icon7_380_replication_scores.tsv", sep="\t", index=False)

    cov_age = clin["age"].fillna(clin["age"].median()).to_numpy(float)
    cov_stage = clin["figo_stage"].isin(["III", "IV"]).to_numpy(float)
    cov_subopt = (clin["debulking_status"] == "SUB-OPTIMAL").to_numpy(float)
    cov_mat = np.column_stack([(cov_age - cov_age.mean()) / cov_age.std(), cov_stage, cov_subopt])

    rows_main = []
    for cohort_label, m_sub in [
        ("ICON7 All Randomized Tumors (n=380)", np.ones(len(clin), dtype=bool)),
        ("ICON7 Primary Manuscript Subtype Cohort (n=359, Kommoss 2017)", (clin["manuscript_analysis359"] == 1).to_numpy()),
    ]:
        for ep_label, t_col, e_col in [("PFS", "pfs_months", "pfs_event"), ("OS", "os_months", "os_event")]:
            t_v = clin.loc[m_sub, t_col].to_numpy(float)
            e_v = clin.loc[m_sub, e_col].to_numpy(int)
            a_v = clin.loc[m_sub, "bevacizumab_arm"].to_numpy(float)
            cov_v = cov_mat[m_sub]

            ov = km_and_cox_regimen(t_v, e_v, a_v)
            rows_main.append({
                "cohort_scope": cohort_label,
                "endpoint": ep_label,
                "biomarker": "Unstratified Overall Cohort",
                "cutpoint_rule": "All Patients",
                "cutpoint_value": np.nan,
                "bev_benefit_group_label": "All Patients",
                "bev_benefit_n": ov["n_total"],
                "bev_benefit_med_bev_mo": ov["median_bevacizumab_months"],
                "bev_benefit_med_chemo_mo": ov["median_chemo_alone_months"],
                "bev_benefit_gain_mo": ov["median_gain_months"],
                "bev_benefit_hr": ov["hr_bevacizumab_vs_chemo"],
                "bev_benefit_ci95_lo": ov["ci95_lo"],
                "bev_benefit_ci95_hi": ov["ci95_hi"],
                "bev_benefit_logrank_p": ov["logrank_p"],
                "other_group_label": "-",
                "other_n": 0,
                "other_med_bev_mo": np.nan,
                "other_med_chemo_mo": np.nan,
                "other_gain_mo": np.nan,
                "other_hr": np.nan,
                "other_ci95_lo": np.nan,
                "other_ci95_hi": np.nan,
                "other_logrank_p": np.nan,
                "continuous_regimen_diff_hr": np.nan,
                "continuous_regimen_diff_p": np.nan,
                "group_regimen_diff_p": np.nan,
                "clin_adj_cont_regimen_diff_p": np.nan,
                "clin_adj_group_regimen_diff_p": np.nan,
                "model_c_index": ov["c_index"],
            })

            for b_name, sc_full, cut_override, low_is_bev, grp1_lbl, grp2_lbl in [
                ("v2 Predicted KDR/FLT1/TEK Kinase Activity (JAVELIN Locked Formula & 50% Median Cut)", vegfr_kdir, None, True,
                 "Low Predicted KDR/FLT1/TEK Activity (<=Median)", "High Predicted KDR/FLT1/TEK Activity (>Median)"),
                ("v2 Predicted KDR/FLT1/TEK Kinase Activity (JAVELIN Numeric Cutpoint = 0.5144)", vegfr_kdir, JAVELIN_LOCKED_ABS_CUTPOINT_BULK, True,
                 "Low Predicted KDR/FLT1/TEK Activity (<=0.5144)", "High Predicted KDR/FLT1/TEK Activity (>0.5144)"),
                ("v2 Predicted KDR/FLT1/TEK Phosphosites (Y_total, 50% Median Cut)", vegfr_ytot, None, True,
                 "Low Predicted KDR/FLT1/TEK Phosphorylation", "High Predicted KDR/FLT1/TEK Phosphorylation"),
                ("Matched KDR/FLT1/TEK mRNA Expression (50% Median Cut)", vegfr_mrna_raw, None, True,
                 "Low KDR/FLT1/TEK mRNA (<=Median)", "High KDR/FLT1/TEK mRNA (>Median)"),
                ("Motzer 26-Gene Angiogenesis mRNA Signature (50% Median Cut)", motzer26_mrna, None, True,
                 "Low Motzer Angio-26 mRNA", "High Motzer Angio-26 mRNA"),
                ("IMmotion 6-Gene Angiogenesis mRNA Signature (50% Median Cut)", imm6_mrna, None, True,
                 "Low IMmotion Angio-6 mRNA", "High IMmotion Angio-6 mRNA"),
            ]:
                r_unadj = eval_icon7_selector(t_v, e_v, a_v, sc_full[m_sub], clin_cov=None, cutpoint=cut_override, low_is_bev_benefit=low_is_bev)
                r_adj = eval_icon7_selector(t_v, e_v, a_v, sc_full[m_sub], clin_cov=cov_v, cutpoint=cut_override, low_is_bev_benefit=low_is_bev)
                g1 = r_unadj["bevacizumab_recommended_group"]
                g2 = r_unadj["chemo_sufficient_group"]
                rows_main.append({
                    "cohort_scope": cohort_label,
                    "endpoint": ep_label,
                    "biomarker": b_name,
                    "cutpoint_rule": "JAVELIN_Numeric_0.5144" if cut_override is not None else "50pct_Median_Locked",
                    "cutpoint_value": r_unadj["cutpoint_value"],
                    "bev_benefit_group_label": grp1_lbl,
                    "bev_benefit_n": g1.get("n_total", 0),
                    "bev_benefit_med_bev_mo": g1.get("median_bevacizumab_months", np.nan),
                    "bev_benefit_med_chemo_mo": g1.get("median_chemo_alone_months", np.nan),
                    "bev_benefit_gain_mo": g1.get("median_gain_months", np.nan),
                    "bev_benefit_hr": g1.get("hr_bevacizumab_vs_chemo", np.nan),
                    "bev_benefit_ci95_lo": g1.get("ci95_lo", np.nan),
                    "bev_benefit_ci95_hi": g1.get("ci95_hi", np.nan),
                    "bev_benefit_logrank_p": g1.get("logrank_p", np.nan),
                    "other_group_label": grp2_lbl,
                    "other_n": g2.get("n_total", 0),
                    "other_med_bev_mo": g2.get("median_bevacizumab_months", np.nan),
                    "other_med_chemo_mo": g2.get("median_chemo_alone_months", np.nan),
                    "other_gain_mo": g2.get("median_gain_months", np.nan),
                    "other_hr": g2.get("hr_bevacizumab_vs_chemo", np.nan),
                    "other_ci95_lo": g2.get("ci95_lo", np.nan),
                    "other_ci95_hi": g2.get("ci95_hi", np.nan),
                    "other_logrank_p": g2.get("logrank_p", np.nan),
                    "continuous_regimen_diff_hr": r_unadj["cont_regimen_diff_hr"],
                    "continuous_regimen_diff_p": r_unadj["cont_regimen_diff_wald_p"],
                    "group_regimen_diff_p": r_unadj["group_regimen_diff_wald_p"],
                    "clin_adj_cont_regimen_diff_p": r_adj["cont_regimen_diff_wald_p"],
                    "clin_adj_group_regimen_diff_p": r_adj["group_regimen_diff_wald_p"],
                    "model_c_index": r_unadj["c_index"],
                })

            sub_str = clin.loc[m_sub, "t1_cluster_name"].astype(str).to_numpy()
            for st_title, m_pos, g1_l, g2_l in [
                ("ICON7 Published Subtype: Proliferative vs Other 3 Subtypes (Kommoss 2017)",
                 (sub_str == "proliferative").astype(float), "Proliferative Subtype", "Non-Proliferative Subtypes"),
                ("ICON7 Published Subtypes: Proliferative + Mesenchymal vs Immunoreactive + Differentiated",
                 np.isin(sub_str, ["proliferative", "mesenchymal"]).astype(float), "Proliferative + Mesenchymal", "Immunoreactive + Differentiated"),
            ]:
                rb_u = eval_icon7_selector(t_v, e_v, a_v, m_pos, clin_cov=None, cutpoint=0.5, low_is_bev_benefit=False)
                rb_a = eval_icon7_selector(t_v, e_v, a_v, m_pos, clin_cov=cov_v, cutpoint=0.5, low_is_bev_benefit=False)
                g1 = rb_u["bevacizumab_recommended_group"]
                g2 = rb_u["chemo_sufficient_group"]
                rows_main.append({
                    "cohort_scope": cohort_label,
                    "endpoint": ep_label,
                    "biomarker": st_title,
                    "cutpoint_rule": "Published_ICON7_Classifier",
                    "cutpoint_value": 0.5,
                    "bev_benefit_group_label": g1_l,
                    "bev_benefit_n": g1.get("n_total", 0),
                    "bev_benefit_med_bev_mo": g1.get("median_bevacizumab_months", np.nan),
                    "bev_benefit_med_chemo_mo": g1.get("median_chemo_alone_months", np.nan),
                    "bev_benefit_gain_mo": g1.get("median_gain_months", np.nan),
                    "bev_benefit_hr": g1.get("hr_bevacizumab_vs_chemo", np.nan),
                    "bev_benefit_ci95_lo": g1.get("ci95_lo", np.nan),
                    "bev_benefit_ci95_hi": g1.get("ci95_hi", np.nan),
                    "bev_benefit_logrank_p": g1.get("logrank_p", np.nan),
                    "other_group_label": g2_l,
                    "other_n": g2.get("n_total", 0),
                    "other_med_bev_mo": g2.get("median_bevacizumab_months", np.nan),
                    "other_med_chemo_mo": g2.get("median_chemo_alone_months", np.nan),
                    "other_gain_mo": g2.get("median_gain_months", np.nan),
                    "other_hr": g2.get("hr_bevacizumab_vs_chemo", np.nan),
                    "other_ci95_lo": g2.get("ci95_lo", np.nan),
                    "other_ci95_hi": g2.get("ci95_hi", np.nan),
                    "other_logrank_p": g2.get("logrank_p", np.nan),
                    "continuous_regimen_diff_hr": rb_u["group_regimen_diff_hr"],
                    "continuous_regimen_diff_p": rb_u["group_regimen_diff_wald_p"],
                    "group_regimen_diff_p": rb_u["group_regimen_diff_wald_p"],
                    "clin_adj_cont_regimen_diff_p": rb_a["group_regimen_diff_wald_p"],
                    "clin_adj_group_regimen_diff_p": rb_a["group_regimen_diff_wald_p"],
                    "model_c_index": rb_u["c_index"],
                })

    df_main = pd.DataFrame(rows_main)
    df_main.to_csv(EXP_DIR / "tables/TABLE5A_ICON7_OVARIAN_BEVACIZUMAB_REPLICATION.tsv", sep="\t", index=False)

    sub_rows = []
    for cohort_label, m_sub in [
        ("ICON7 All Randomized Tumors (n=380)", np.ones(len(clin), dtype=bool)),
        ("ICON7 Primary Manuscript Cohort (n=359)", (clin["manuscript_analysis359"] == 1).to_numpy()),
    ]:
        for ep_label, t_col, e_col in [("PFS", "pfs_months", "pfs_event"), ("OS", "os_months", "os_event")]:
            for st_nm in ("proliferative", "mesenchymal", "immunoreactive", "differentiated"):
                msk = m_sub & (clin["t1_cluster_name"] == st_nm).to_numpy()
                st_res = km_and_cox_regimen(
                    clin.loc[msk, t_col].to_numpy(float),
                    clin.loc[msk, e_col].to_numpy(int),
                    clin.loc[msk, "bevacizumab_arm"].to_numpy(float),
                )
                sub_rows.append({
                    "cohort_scope": cohort_label,
                    "endpoint": ep_label,
                    "icon7_molecular_subtype": st_nm,
                    "mean_vegfr_pred_activity": round(float(vegfr_kdir[msk].mean()), 4),
                    "mean_vegfr_mrna_log2": round(float(vegfr_mrna_raw[msk].mean()), 4),
                    **st_res,
                })
    df_sub = pd.DataFrame(sub_rows)
    df_sub.to_csv(EXP_DIR / "tables/TABLE5B_ICON7_PUBLISHED_4SUBTYPES_BREAKDOWN.tsv", sep="\t", index=False)

    print("\n=== 2. ICON7 MAIN REPLICATION TABLE (PFS & OS) ===")
    cols_p = [
        "cohort_scope", "endpoint", "biomarker",
        "bev_benefit_n", "bev_benefit_med_bev_mo", "bev_benefit_med_chemo_mo", "bev_benefit_hr", "bev_benefit_logrank_p",
        "other_n", "other_med_bev_mo", "other_med_chemo_mo", "other_hr", "other_logrank_p",
        "continuous_regimen_diff_p", "group_regimen_diff_p", "clin_adj_cont_regimen_diff_p"
    ]
    print(df_main[cols_p].to_string(index=False))

    print("\n=== 3. ICON7 PUBLISHED 4 MOLECULAR SUBTYPES BREAKDOWN ===")
    print(df_sub[["cohort_scope", "endpoint", "icon7_molecular_subtype", "n_total", "mean_vegfr_pred_activity",
                  "median_bevacizumab_months", "median_chemo_alone_months", "hr_bevacizumab_vs_chemo", "logrank_p"]].to_string(index=False))

    print("\n=== 4. CONDITIONAL INDEPENDENCE BEYOND mRNA AND ICON7 PUBLISHED SUBTYPES ===")
    for cohort_label, m_sub in [
        ("n=380", np.ones(len(clin), dtype=bool)),
        ("n=359", (clin["manuscript_analysis359"] == 1).to_numpy()),
    ]:
        for ep_label, t_col, e_col in [("PFS", "pfs_months", "pfs_event"), ("OS", "os_months", "os_event")]:
            t_v = clin.loc[m_sub, t_col].to_numpy(float)
            e_v = clin.loc[m_sub, e_col].to_numpy(int)
            a_v = clin.loc[m_sub, "bevacizumab_arm"].to_numpy(float)
            sv = (-vegfr_kdir[m_sub]) / np.std(vegfr_kdir[m_sub], ddof=1)
            sm = (-vegfr_mrna_raw[m_sub]) / np.std(vegfr_mrna_raw[m_sub], ddof=1)
            d_sub = pd.get_dummies(clin.loc[m_sub, "t1_cluster_name"], drop_first=True).to_numpy(float)
            d_sub_int = d_sub * a_v[:, None]

            X_full_m = np.column_stack([a_v, sm, sm * a_v, sv, sv * a_v])
            mf_m = fit_stratified_cox_fast(t_v, e_v, X_full_m, compute_cindex=False)
            p_beyond_mrna = float(mf_m["p"][4])

            X_full_s = np.column_stack([a_v, d_sub, d_sub_int, sv, sv * a_v])
            mf_s = fit_stratified_cox_fast(t_v, e_v, X_full_s, compute_cindex=False)
            p_beyond_subtypes = float(mf_s["p"][-1])
            print(f"  [{cohort_label} {ep_label}] v2 KDR/FLT1/TEK regimen-diff p beyond mRNA*arm = {p_beyond_mrna:.4g} | beyond ICON7 4 subtypes*arm = {p_beyond_subtypes:.4g}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
