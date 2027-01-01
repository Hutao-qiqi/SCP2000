#!/usr/bin/env python3
"""Prepares Figure 6 data tables from archived clinical evaluation sources across renal cell carcinoma and breast cancer cohorts. Computes Kaplan-Meier survival curves, Cox treatment-interaction hazard ratios, RECIST response stacks, I-SPY2 multi-arm response and mutual-information benchmarks, multi-omics validation matrices, and immunohistochemistry summaries to evaluate treatment-stratification performance of inferred phosphorylation states across randomized trials."""
from __future__ import annotations

import math
import os
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
STUDIO = FS_ROOT
FIG_DIR = HERE
DATA_DIR = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("FS_FIG", "Fig6")
if str(HERE.parent / "_lib") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs
DATA_DIR.mkdir(parents=True, exist_ok=True)
os.environ["FS_FIG"] = "Fig6"
fs.apply(out_dir=str(OUT_DIR))

# Semantic color palette
C_RED = "#D11F43"       # Combination / pCR / SCP2000 / CF6-high / Nivolumab
C_BLUE = "#2961C9"      # Sunitinib / Motzer / CF6-low / Everolimus
C_SLATE = "#64748B"     # Non-pCR / neutral
C_GRAY = "#8595A8"      # Reference baselines
C_TEAL = "#0D9488"      # Vascular module
C_AMBER = "#D97706"     # Bypass module
C_CORAL = "#E87A72"     # PR in RECIST
C_MIST = "#CBD5E1"      # SD in RECIST
C_DARK = "#334155"      # PD in RECIST
C_POS = "#C94F50"       # Positive r
C_NEG = "#386AB0"       # Negative r


def _norm_minus(val: object) -> str:
    return str(val).replace("\u2212", "-")


def zscore_1d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    mu = np.nanmean(a)
    sd = np.nanstd(a)
    if not np.isfinite(sd) or sd <= 1e-12:
        return np.zeros_like(a)
    return (a - mu) / sd


def km_curve(times: np.ndarray, events: np.ndarray):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    valid = np.isfinite(t) & np.isfinite(e)
    t, e = t[valid], e[valid]
    order = np.argsort(t)
    t, e = t[order], e[order]
    n = len(t)
    if n == 0:
        return np.array([0.0]), np.array([1.0]), np.array([1.0]), np.array([1.0]), np.array([], dtype=float)
    uniq_t = np.unique(t)
    ts = [0.0]
    sv = [1.0]
    lo = [1.0]
    hi = [1.0]
    cens_t = []
    s = 1.0
    var_sum = 0.0
    at_risk = n
    for ut in uniq_t:
        mask = t == ut
        d = int(np.sum(e[mask] == 1))
        c = int(np.sum(e[mask] == 0))
        if d > 0 and at_risk > 0:
            s *= (1.0 - d / at_risk)
            if at_risk > d:
                var_sum += d / (at_risk * (at_risk - d))
            se = s * math.sqrt(max(var_sum, 0.0))
            ts.append(float(ut))
            sv.append(float(s))
            lo.append(float(max(0.0, s - 1.96 * se)))
            hi.append(float(min(1.0, s + 1.96 * se)))
        if c > 0:
            cens_t.extend([float(ut)] * c)
        at_risk -= (d + c)
    if ts[-1] < float(uniq_t[-1]):
        ts.append(float(uniq_t[-1]))
        sv.append(sv[-1])
        lo.append(lo[-1])
        hi.append(hi[-1])
    return np.array(ts), np.array(sv), np.array(lo), np.array(hi), np.array(cens_t)


def live_hr_logrank(df: pd.DataFrame, arm_col: str, t_col: str, e_col: str):
    from fast_stratified_cox import fit_stratified_cox_fast
    from lifelines.statistics import logrank_test
    sub = df[[arm_col, t_col, e_col]].dropna().copy()
    sub[arm_col] = sub[arm_col].astype(float)
    sub[t_col] = sub[t_col].astype(float)
    sub[e_col] = sub[e_col].astype(int)
    res_cox = fit_stratified_cox_fast(
        sub[t_col].to_numpy(float),
        sub[e_col].to_numpy(int),
        sub[[arm_col]].to_numpy(float),
        l2_reg=1e-6,
    )
    hr = float(res_cox["hr"][0]) if "hr" in res_cox else float(np.exp(res_cox["beta"][0]))
    g1 = sub[sub[arm_col] == 1]
    g0 = sub[sub[arm_col] == 0]
    lr = logrank_test(g1[t_col], g0[t_col], event_observed_A=g1[e_col], event_observed_B=g0[e_col])
    return hr, float(lr.p_value)


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 1e-4:
        exp = int(math.floor(math.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        return f"{mant:.1f}×10{str(exp).translate(sup_map)}"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"


# ------------------------------------------------------------------------------
# Load Fig6 tables via fs.table
# ------------------------------------------------------------------------------
t_hero5k = fs.table("Fig6a_Hero_JAVELIN_726x5Kinase")
t_jav_pt = fs.table("Fig6a_JAVELIN_726_Patients")
t_jav_cv = fs.table("Fig6a_JAVELIN_CV_Selection")
t_umap_a = fs.table("Fig6a_UMAP")
t_sun_meta = fs.table("Fig6b_Sunitinib_514_Meta")
t_ncox = fs.table("Fig6d_5Level_Nested_Cox")
t_jcox = fs.table("Fig6d_JAVELIN_Joint_Cox")
t_ispy_arm = fs.table("Fig6e_ISPY2_11_TargetedArms")
t_ispy_rea = fs.table("Fig6f_ISPY2_Reallocation")
t_ispy_pt = fs.table("Fig6g_ISPY2_987_PerPatient")
t_cf6_h = fs.table("Fig6h_CST_CF6_FourLayer_Dissection")
t_clin_pt = fs.table("Fig6_Clinical_Patient_Stratification")
t_s17_rct = fs.table("FigS17ab_RCT_Summary")
_n_cv_check = len(t_jav_cv) + len(t_umap_a)


# ==============================================================================
# PANEL B — JAVELIN Renal 101 (n = 726) 14-Row Multi-Track Patient Heatmap
# ==============================================================================
jav_cf8 = t_clin_pt[t_clin_pt["record_type"] == "JAVELIN_CF8_SCATTER"][["sample_id", "score_secondary"]].rename(
    columns={"score_secondary": "CF8_score"}
)
jav = (
    t_jav_pt.merge(t_hero5k, on="sample_id", how="inner")
    .merge(t_umap_a[["sample_id", "oof_combo_pref"]], on="sample_id", how="inner")
    .merge(jav_cf8, on="sample_id", how="left")
)
jav["score_5k"] = zscore_1d(jav["ImmInf_minus_VEGFR_PredActivity"].to_numpy(float))
# Sort by 5-fold CV OOF group (High = 1 first, Low = 0 second), then by continuous score within group
jav = jav.sort_values(["oof_combo_pref", "score_5k"], ascending=[False, False]).reset_index(drop=True)
jav["col_idx"] = np.arange(1, len(jav) + 1)
n_oof_hi = int((jav["oof_combo_pref"].to_numpy(int) == 1).sum())

# 14 functional rows grouped into 4 biological modules
b_row_spec = [
    ("LCK",            "LCK_ownsite_mean",          "Immune",   C_RED),
    ("IRAK1",          "IRAK1_ownsite_mean",        "Immune",   C_RED),
    ("RIPK2",          "RIPK2_ownsite_mean",        "Immune",   C_RED),
    ("TCR signaling",  "TCR_Kinase_PredActivity",   "Immune",   C_RED),
    ("KDR",            "KDR_ownsite_mean",          "Vascular", C_TEAL),
    ("FLT1",           "FLT1_ownsite_mean",         "Vascular", C_TEAL),
    ("Tumor VEGFR",    "VEGFR_PredActivity_Tumor",  "Vascular", C_TEAL),
    ("Bulk VEGFR",     "VEGFR_PredActivity_Bulk",   "Vascular", C_TEAL),
    ("Tumor FGFR1",    "FGFR1_PredActivity_Tumor",  "Bypass",   C_AMBER),
    ("Bulk FGFR1",     "FGFR1_PredActivity_Bulk",   "Bypass",   C_AMBER),
    ("Teff RNA",       "IMmotion_Teff5",            "RNA",      C_SLATE),
    ("Angio RNA",      "IMmotion_Angio6",           "RNA",      C_SLATE),
    ("Motzer-26",      "Motzer_Angio26",            "RNA",      C_SLATE),
    ("CF8 state",      "CF8_score",                 "RNA",      C_SLATE),
]

b_rows = []
for r_lbl, col_nm, mod_nm, mod_col in b_row_spec:
    vals = np.clip(zscore_1d(jav[col_nm].to_numpy(float)), -2.5, 2.5)
    for ci, v in zip(jav["col_idx"].to_numpy(int), vals):
        b_rows.append(dict(row=r_lbl, col=f"P{ci:03d}", col_idx=ci, value=round(float(v), 4), module=mod_nm, mod_color=mod_col))
pd.DataFrame(b_rows).to_csv(DATA_DIR / "B_javelin_726_heatmap.tsv", sep="\t", index=False)

b_meta = pd.DataFrame({
    "col_idx": jav["col_idx"].to_numpy(int),
    "oof_combo_pref": jav["oof_combo_pref"].to_numpy(int),
    "n_oof_hi": n_oof_hi,
    "score_5k": np.round(jav["score_5k"].to_numpy(float), 4),
    "arm_ind": jav["arm_indicator"].to_numpy(int),
    "pfs_months": np.round(jav["pfs_months"].to_numpy(float), 3),
    "pfs_event": jav["pfs_event"].to_numpy(int),
})
b_meta.to_csv(DATA_DIR / "B_javelin_726_meta.tsv", sep="\t", index=False)

# Panel B left sub-panel: treatment-interaction log2(HR) across the 5 component kinases + combined score
from fast_stratified_cox import fit_stratified_cox_fast as _fit_cox_b
_ln2 = math.log(2.0)
_t_jav = jav["pfs_months"].to_numpy(float)
_e_jav = jav["pfs_event"].to_numpy(int)
_a_jav = jav["arm_indicator"].to_numpy(float)
b_comp_rows = []
for _lbl_k, _col_k, _col_hex, _is_dia in [
    ("LCK",               "LCK_ownsite_mean",   C_RED,  0),
    ("IRAK1",             "IRAK1_ownsite_mean", C_RED,  0),
    ("RIPK2",             "RIPK2_ownsite_mean", C_RED,  0),
    ("KDR",               "KDR_ownsite_mean",   C_TEAL, 0),
    ("FLT1",              "FLT1_ownsite_mean",  C_TEAL, 0),
    ("Five-kinase score", "score_5k",           C_RED,  1),
]:
    _z_k = zscore_1d(jav[_col_k].to_numpy(float))
    _ok = np.isfinite(_t_jav) & np.isfinite(_e_jav) & np.isfinite(_a_jav) & np.isfinite(_z_k)
    _X_k = np.column_stack([_a_jav[_ok], _z_k[_ok], _z_k[_ok] * _a_jav[_ok]])
    _res_k = _fit_cox_b(_t_jav[_ok], _e_jav[_ok], _X_k, l2_reg=1e-6, compute_cindex=False)
    _beta_k = float(_res_k["beta"][2])
    _se_k = float(_res_k["se"][2])
    b_comp_rows.append(dict(
        label=_lbl_k,
        log2_hr=round(_beta_k / _ln2, 4),
        lo=round((_beta_k - 1.959964 * _se_k) / _ln2, 4),
        hi=round((_beta_k + 1.959964 * _se_k) / _ln2, 4),
        color=_col_hex,
        is_diamond=_is_dia,
    ))
pd.DataFrame(b_comp_rows).to_csv(DATA_DIR / "B_kinase_components.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL C — 2x2 Cross-Trial PFS KM Matrix (JAVELIN 5-fold OOF + IMmotion150)
# ==============================================================================
jav_hi = jav[jav["oof_combo_pref"].to_numpy(int) == 1]
jav_lo = jav[jav["oof_combo_pref"].to_numpy(int) == 0]
hr_j_hi, p_j_hi = live_hr_logrank(jav_hi, "arm_indicator", "pfs_months", "pfs_event")
hr_j_lo, p_j_lo = live_hr_logrank(jav_lo, "arm_indicator", "pfs_months", "pfs_event")

imm_pt = t_clin_pt[t_clin_pt["record_type"] == "IMMOTION150_PT"].copy()
med_imm = float(imm_pt["score_primary"].median())
imm_hi = imm_pt[imm_pt["score_primary"] >= med_imm]
imm_lo = imm_pt[imm_pt["score_primary"] < med_imm]
hr_i_hi, p_i_hi = live_hr_logrank(imm_hi, "arm_ind", "time_months", "event")
hr_i_lo, p_i_lo = live_hr_logrank(imm_lo, "arm_ind", "time_months", "event")

c_rows = []
for trial_nm, sub_df, arm_c, t_c, e_c, strat_nm, hr_v, p_v, tmax in [
    ("JAVELIN Renal 101", jav_hi, "arm_indicator", "pfs_months", "pfs_event", "High score", hr_j_hi, p_j_hi, 18.0),
    ("JAVELIN Renal 101", jav_lo, "arm_indicator", "pfs_months", "pfs_event", "Low score",  hr_j_lo, p_j_lo, 18.0),
    ("IMmotion150",       imm_hi, "arm_ind",       "time_months", "event",    "High score", hr_i_hi, p_i_hi, 24.0),
    ("IMmotion150",       imm_lo, "arm_ind",       "time_months", "event",    "Low score",  hr_i_lo, p_i_lo, 24.0),
]:
    n_tot = len(sub_df)
    fac_c = f"{trial_nm} - {strat_nm}"
    for av, g_nm, g_col in [(1, "Combination", C_RED), (0, "Sunitinib", C_BLUE)]:
        sa = sub_df[sub_df[arm_c] == av]
        ts, sv, lo, hi, cens = km_curve(sa[t_c].to_numpy(float), sa[e_c].to_numpy(int))
        for ti, si, li, hii in zip(ts, sv, lo, hi):
            c_rows.append(dict(
                facet=fac_c, trial=trial_nm, stratum=strat_nm, group=g_nm, color=g_col,
                time=round(float(ti), 4), surv=round(float(si), 4),
                surv_ci_lo=round(float(li), 4), surv_ci_hi=round(float(hii), 4),
                is_cens=0, n_stratum=n_tot, cohort_cox_hr=round(hr_v, 3), cohort_logrank_p_str=fmt_p(p_v), tmax=tmax,
            ))
        for ct in cens:
            idx = int(np.searchsorted(ts, ct, side="right")) - 1
            idx = max(0, min(idx, len(sv) - 1))
            c_rows.append(dict(
                facet=fac_c, trial=trial_nm, stratum=strat_nm, group=g_nm, color=g_col,
                time=round(float(ct), 4), surv=round(float(sv[idx]), 4),
                surv_ci_lo=np.nan, surv_ci_hi=np.nan,
                is_cens=1, n_stratum=n_tot, cohort_cox_hr=round(hr_v, 3), cohort_logrank_p_str=fmt_p(p_v), tmax=tmax,
            ))
pd.DataFrame(c_rows).to_csv(DATA_DIR / "C_2rct_km_matrix.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL D — IMmotion150 RECIST 4-Category Stacked Bar (CR / PR / SD / PD)
# ==============================================================================
resp_order = [
    ("Complete Response",   "CR", C_RED),
    ("Partial Response",    "PR", C_CORAL),
    ("Stable Disease",      "SD", C_MIST),
    ("Progressive Disease", "PD", C_DARK),
]
valid_resp = [r[0] for r in resp_order]
d_rows = []
for strat_lbl, sub_i in [("High score", imm_hi), ("Low score", imm_lo)]:
    for av, arm_lbl in [(1, "Comb."), (0, "Sun.")]:
        sa = sub_i[(sub_i["arm_ind"] == av) & (sub_i["stratum"].isin(valid_resp))]
        tot = max(len(sa), 1)
        orr = float(sa["stratum"].isin(["Complete Response", "Partial Response"]).sum()) / tot * 100.0
        for raw_r, short_r, col_r in resp_order:
            pct = float((sa["stratum"] == raw_r).sum()) / tot * 100.0
            d_rows.append(dict(
                stratum=strat_lbl, sample=f"{strat_lbl}|{arm_lbl}", arm=arm_lbl,
                state=short_r, value=round(pct, 2), color=col_r, n=tot, orr=round(orr, 1),
            ))
pd.DataFrame(d_rows).to_csv(DATA_DIR / "D_immotion_recist.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL E — THE ONLY Main Forest Plot: Cross-Trial Treatment Interaction HR
# ==============================================================================
def jc_row(tpat: str, mpat: str, ipat: str):
    m = (
        t_jcox["trial"].map(_norm_minus).str.contains(_norm_minus(tpat), regex=False)
        & t_jcox["model_specification"].map(_norm_minus).str.contains(_norm_minus(mpat), regex=False)
        & t_jcox["interaction_term"].map(_norm_minus).str.contains(_norm_minus(ipat), regex=False)
    )
    return t_jcox[m].iloc[0]


def nc_row(tpat: str, bpat: str):
    m = (
        t_ncox["trial"].map(_norm_minus).str.contains(_norm_minus(tpat), regex=False)
        & t_ncox["biomarker"].map(_norm_minus).str.contains(_norm_minus(bpat), regex=False)
    )
    return t_ncox[m].iloc[0]


rw_jav = t_s17_rct[
    t_s17_rct["trial"].astype(str).str.startswith("JAVELIN")
    & (t_s17_rct["n_patients"] == 726)
    & (t_s17_rct["endpoint"] == "PFS")
    & (t_s17_rct["cutpoint_rule"] == "Cohort_50pct_Median")
    & (t_s17_rct["biomarker_key"] == "ImmInf_minus_VEGFR_PredActivity")
].iloc[0]
rw_imm = t_s17_rct[
    t_s17_rct["trial"].astype(str).str.startswith("IMmotion150")
    & (t_s17_rct["n_patients"] == 177)
    & (t_s17_rct["endpoint"] == "PFS")
    & (t_s17_rct["cutpoint_rule"] == "Cohort_50pct_Median")
    & (t_s17_rct["biomarker_key"] == "ImmInf_minus_VEGFR_PredActivity")
].iloc[0]
combo_meta = t_sun_meta[t_sun_meta["pooled_analysis"].astype(str).str.contains("Combination", regex=False)].set_index("biomarker_key")
rw_pool = combo_meta.loc["ImmInf_minus_VEGFR_PredActivity"]
rw_nc_jav = nc_row("JAVELIN", "Immuno-minus-VEGFR")
rw_nc_imm = nc_row("IMmotion150", "Immuno-minus-VEGFR")
rw_jnt_scp = jc_row("Pooled RCC RCTs", "Joint_HeadToHead", "Arm x SCP2000")
rw_jnt_mot = jc_row("Pooled RCC RCTs", "Joint_HeadToHead", "Arm x Published_Motzer")

e_rows = [
    dict(label="JAVELIN Renal 101", section="Primary", method="SCP2000", is_diamond=0,
         estimate=float(rw_jav["regimen_selection_hr"]), lo=float(rw_jav["regimen_selection_ci95_lo"]),
         hi=float(rw_jav["regimen_selection_ci95_hi"]), color=C_RED),
    dict(label="IMmotion150", section="Primary", method="SCP2000", is_diamond=0,
         estimate=float(rw_imm["regimen_selection_hr"]), lo=float(rw_imm["regimen_selection_ci95_lo"]),
         hi=float(rw_imm["regimen_selection_ci95_hi"]), color=C_RED),
    dict(label=f"Pooled (n = {int(rw_pool['n_patients_total'])})", section="Primary", method="SCP2000", is_diamond=1,
         estimate=float(rw_pool["pooled_hr"]), lo=float(rw_pool["ci95_lo"]),
         hi=float(rw_pool["ci95_hi"]), color=C_RED),
    dict(label="Clinical + RNA (JAV)", section="Adjusted", method="SCP2000", is_diamond=0,
         estimate=float(rw_nc_jav["interaction_hr"]), lo=float(rw_nc_jav["interaction_ci95_lo"]),
         hi=float(rw_nc_jav["interaction_ci95_hi"]), color=C_RED),
    dict(label="Clinical + RNA (IMM)", section="Adjusted", method="SCP2000", is_diamond=0,
         estimate=float(rw_nc_imm["interaction_hr"]), lo=float(rw_nc_imm["interaction_ci95_lo"]),
         hi=float(rw_nc_imm["interaction_ci95_hi"]), color=C_RED),
    dict(label="Joint model", section="Adjusted", method="SCP2000", is_diamond=0,
         estimate=float(rw_jnt_scp["interaction_hr_per_sd"]), lo=float(rw_jnt_scp["ci95_lo"]),
         hi=float(rw_jnt_scp["ci95_hi"]), color=C_RED),
    dict(label="Joint model", section="Adjusted", method="Motzer", is_diamond=0,
         estimate=float(rw_jnt_mot["interaction_hr_per_sd"]), lo=float(rw_jnt_mot["ci95_lo"]),
         hi=float(rw_jnt_mot["ci95_hi"]), color=C_BLUE),
]
df_e_out = pd.DataFrame(e_rows)
df_e_out["item"] = df_e_out["label"]
df_e_out["hr"] = df_e_out["estimate"]
df_e_out["ci_lo"] = df_e_out["lo"]
df_e_out["ci_hi"] = df_e_out["hi"]
df_e_out.to_csv(DATA_DIR / "E_interaction_forest.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL F — I-SPY2 (n = 987, 12 Arms including Paclitaxel) Patient Box + Scatter
# ==============================================================================
ispy = t_ispy_pt.copy()
ispy["arm12"] = ispy["arm"].replace({"Paclitaxel + AMG 386 + Trastuzumab": "Paclitaxel + AMG 386"})
arms11_df = t_ispy_arm[t_ispy_arm["row_scope"].astype(str).str.startswith("Primary_11")].copy()


def lookup_arm(afull: str):
    afull_n = _norm_minus(afull)
    arm_ids_n = arms11_df["arm_id"].map(_norm_minus)
    if afull_n == "Paclitaxel":
        hit = t_ispy_arm[t_ispy_arm["row_scope"].astype(str).str.contains("Standard_Chemotherapy", regex=False)]
    elif "MK-2206 + Trastuzumab" in afull_n:
        hit = arms11_df[arm_ids_n.str.contains("MK-2206 + Trastuzumab", regex=False)]
    elif afull_n == "Paclitaxel + MK-2206":
        hit = arms11_df[arm_ids_n.str.contains("HER2-Negative", regex=False)]
    else:
        hit = arms11_df[arm_ids_n == afull_n]
    return hit.iloc[0]


arms_spec_f = [
    ("T-DM1 + Pertuzumab",                    "T-DM1 + P",       "HER2"),
    ("Paclitaxel + Pertuzumab + Trastuzumab", "Pertuzumab",      "HER2"),
    ("Paclitaxel + Neratinib",                "Neratinib",       "HER2"),
    ("Paclitaxel + Trastuzumab",              "Trastuzumab",     "HER2"),
    ("Paclitaxel + Pembrolizumab",            "Pembrolizumab",   "PD-1"),
    ("Paclitaxel + ABT 888 + Carboplatin",    "Veliparib",       "PARP"),
    ("Paclitaxel + MK-2206 + Trastuzumab",    "MK-2206 (HER2+)", "Other"),
    ("Paclitaxel + MK-2206",                  "MK-2206 (HER2-)", "Other"),
    ("Paclitaxel + Ganitumab",                "Ganitumab",       "Other"),
    ("Paclitaxel + AMG 386",                  "Trebananib",      "Other"),
    ("Paclitaxel + Ganetespib",               "Ganetespib",      "Other"),
    ("Paclitaxel",                            "Paclitaxel",      "Control"),
]

f_rows = []
for afull, ashort, acat in arms_spec_f:
    rw = lookup_arm(afull)
    auc_v = float(rw["v2_auroc"])
    auc_lo = float(rw["v2_auroc_ci95_lo"])
    auc_hi = float(rw["v2_auroc_ci95_hi"])
    sub_a = ispy[ispy["arm12"] == afull].copy()
    z_a = zscore_1d(sub_a["y_pred_v2_score"].to_numpy(float))
    pcr_a = sub_a["y_true_pcr"].to_numpy(int)
    for zi, pi in zip(z_a, pcr_a):
        sg = "pCR" if pi == 1 else "Non-pCR"
        f_rows.append(dict(
            group=ashort, subgroup=sg, value=round(float(zi), 4),
            color=C_RED if pi == 1 else C_SLATE,
            group_cat=acat, is_control=1 if afull == "Paclitaxel" else 0,
            top_val=round(auc_v, 4), top_lo=round(auc_lo, 4), top_hi=round(auc_hi, 4),
        ))
pd.DataFrame(f_rows).to_csv(DATA_DIR / "F_ispy2_12arms_box.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL G — Multi-Layer Drug Response Matrix (All 11 Targeted Arms in Fig 6F order x 4 Layers)
# ==============================================================================
g_arm_map = [
    ("T-DM1 + Pertuzumab",                    "T-DM1 + P"),
    ("Paclitaxel + Pertuzumab + Trastuzumab", "Pertuzumab"),
    ("Paclitaxel + Neratinib",                "Neratinib"),
    ("Paclitaxel + Trastuzumab",              "Trastuzumab"),
    ("Paclitaxel + Pembrolizumab",            "Pembrolizumab"),
    ("Paclitaxel + ABT 888 + Carboplatin",    "Veliparib"),
    ("Paclitaxel + MK-2206 + Trastuzumab",    "MK-2206 (HER2+)"),
    ("Paclitaxel + MK-2206",                  "MK-2206 (HER2-)"),
    ("Paclitaxel + Ganitumab",                "Ganitumab"),
    ("Paclitaxel + AMG 386",                  "Trebananib"),
    ("Paclitaxel + Ganetespib",               "Ganetespib"),
]
g_cols = [
    ("mRNA",     "target_mrna_auroc"),
    ("Phospho",  "v2_auroc"),
    ("Reversal", "cmap_phosphosite_reversal_auroc"),
    ("Combined", "unified_target_plus_cmap_v2_auroc"),
]
g_rows = []
for afull, ashort in g_arm_map:
    rw = lookup_arm(afull)
    for c_lbl, c_key in g_cols:
        raw_v = rw[c_key]
        val = np.nan if pd.isna(raw_v) else round(float(raw_v), 6)
        g_rows.append(dict(row=ashort, col=c_lbl, value=val))
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_drug_response_matrix.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL H — Twin-Column Benchmark: CMI | Subtype (bits) + Estimated pCR (%)
# ==============================================================================
rea_map = [
    ("Y_total Unified",  "SCP2000",        C_RED),
    ("Pure Y_total",     "Target phospho", C_BLUE),
    ("LCM-RPPA",         "LCM-RPPA",       C_TEAL),
    ("Ridge",            "Ridge",          C_GRAY),
    ("ssGSEA",           "ssGSEA",         C_GRAY),
    ("PROGENy",          "PROGENy",        C_GRAY),
    ("Substrate",        "Substrate RNA",  C_GRAY),
    ("Random",           "Random",         C_GRAY),
]
h_rows = []
for pat, lbl, col in rea_map:
    hit = t_ispy_rea[t_ispy_rea["method"].map(_norm_minus).str.contains(_norm_minus(pat), case=False, regex=False)]
    if hit.empty:
        continue
    rw = hit.iloc[0]
    row_obs_pcr = float(rw["observed_trial_pcr_pct"]) if ("observed_trial_pcr_pct" in rw.index and pd.notna(rw["observed_trial_pcr_pct"])) else np.nan
    h_rows.append(dict(
        facet="ISPY2", group=lbl, item=lbl, subgroup="CMI", method="CMI",
        value=round(float(rw["weighted_mean_CMI_bits_given_HR_HER2_PAM50"]), 5),
        cmi_bits=round(float(rw["weighted_mean_CMI_bits_given_HR_HER2_PAM50"]), 5),
        pcr_pct=round(float(rw["reallocated_DR_AIPW_pcr_pct"]), 2),
        ci_lo=round(float(rw["DR_AIPW_pcr_ci95_lo"]), 2),
        ci_hi=round(float(rw["DR_AIPW_pcr_ci95_hi"]), 2),
        obs_pcr=round(row_obs_pcr, 2) if np.isfinite(row_obs_pcr) else np.nan,
        color=col,
    ))
pd.DataFrame(h_rows).to_csv(DATA_DIR / "H_cmi_pcr_benchmark.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL I — 2-Cohort CF6 Validation Matrix (CPTAC n=793 MS + CheckMate n=311)
# ==============================================================================
i_rows = []
cptac_order = [
    ("CST_CF6_MS_Protein", "MS protein"),
    ("CST_CF6_Y_MS",       "MS phospho"),
    ("CST_CF6_D_MS",       "Adjusted phospho"),
    ("CST_CF6_mRNA",       "Substrate RNA"),
    ("CST_CF6_F0",         "Predicted protein"),
]
h_cpt = t_cf6_h[t_cf6_h["subpanel"] == "H1_CPTAC_MS"].set_index("item_key")
for k, lbl in cptac_order:
    rw = h_cpt.loc[k]
    i_rows.append(dict(block="CPTAC (n = 793)", subblock="MS", row=lbl, col="CF6 r", value=round(float(rw["value"]), 4), p_val=float(rw["p_val"])))

cm_mol_order = [
    ("PSMD3_CCT6A", "Proteasome/CCT"),
    ("mTORC1_UPR",  "mTORC1/UPR"),
    ("TRIM28_S14",  "TRIM28 S14"),
    ("MDH2_T235",   "MDH2 T235"),
]
h_mol = t_cf6_h[t_cf6_h["subpanel"] == "H1_MOLECULAR"].set_index("item_key")
for k, lbl in cm_mol_order:
    rw = h_mol.loc[k]
    i_rows.append(dict(block="CheckMate (n = 311)", subblock="Mol", row=lbl, col="CF6 r", value=round(float(rw["value"]), 4), p_val=float(rw["p_val"])))

cm_cell_order = [
    ("T_Exhausted",            "Exhausted T"),
    ("M2_TAM_Suppressive",     "M2 TAM"),
    ("Treg",                   "Treg"),
    ("CD8_Cytotoxic_T",        "Cytotoxic CD8"),
    ("myCAF_Matrix",           "Fibroblasts"),
    ("Pericyte_VSMC",          "Pericytes"),
    ("Endothelial_Tip_Mature", "Endothelial"),
]
h_cel = t_cf6_h[t_cf6_h["subpanel"] == "H3_CM025_12CELLS"].set_index("item_key")
for k, lbl in cm_cell_order:
    rw = h_cel.loc[k]
    i_rows.append(dict(block="CheckMate (n = 311)", subblock="Cell", row=lbl, col="CF6 r", value=round(float(rw["value"]), 4), p_val=float(rw["p_val"])))
pd.DataFrame(i_rows).to_csv(DATA_DIR / "I_cf6_multiomics_matrix.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL J — JAVELIN Renal 101 IHC Shaded IQR Boxes (CF6-low vs CF6-high)
# ==============================================================================
ihc_df = t_cf6_h[t_cf6_h["subpanel"] == "H2_JAVELIN_IHC"].copy()
j_map = [
    ("CD8 Tumor Center",    "CD8⁺\nCenter"),
    ("CD8 Invasive Margin", "CD8⁺\nMargin"),
    ("PD-L1+ Immune (%)",   "PD-L1⁺\nImmune"),
]
j_rows = []
for raw_lbl, short_lbl in j_map:
    for grp_tag, sg, col in [("_Low", "CF6-low", C_BLUE), ("_High", "CF6-high", C_RED)]:
        rw = ihc_df[(ihc_df["label"] == raw_lbl) & (ihc_df["item_key"].str.endswith(grp_tag))].iloc[0]
        j_rows.append(dict(
            facet="JAVELIN", group=short_lbl, item=short_lbl, subgroup=sg, method=sg, value=round(float(rw["value"]), 4),
            iqr_lo=round(float(rw["ci_lo"]), 4), iqr_hi=round(float(rw["ci_hi"]), 4),
            p_val=float(rw["p_val"]), n=int(rw["n"]), color=col,
        ))
pd.DataFrame(j_rows).to_csv(DATA_DIR / "J_javelin_ihc.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL K — CheckMate (n = 311) 2x2 IFNG x CF6 OS Kaplan-Meier Matrix
# ==============================================================================
cm_pt = t_clin_pt[t_clin_pt["record_type"] == "CHECKMATE311_PT"].copy()
med_cf6 = float(cm_pt["score_primary"].median())
med_ifng = float(cm_pt["score_secondary"].median())
cm_pt["cf6_hi"] = cm_pt["score_primary"] >= med_cf6
cm_pt["ifng_hi"] = cm_pt["score_secondary"] >= med_ifng

h4_os = t_cf6_h[t_cf6_h["subpanel"] == "H4_CM025_2X2_OS"].set_index("item_key")
q_int = float(t_cf6_h[t_cf6_h["subpanel"] == "H4_CM025_INT"].iloc[0]["q_val"])

k_quads = [
    ("IFNG-low",  "CF6-low",  False, False, "Cold_CF6_Low"),
    ("IFNG-high", "CF6-low",  True,  False, "Hot_CF6_Low"),
    ("IFNG-low",  "CF6-high", False, True,  "Cold_CF6_High"),
    ("IFNG-high", "CF6-high", True,  True,  "Hot_CF6_High"),
]
k_rows = []
for ifng_lbl, cf6_lbl, ih, ch, h4_key in k_quads:
    sub = cm_pt[(cm_pt["ifng_hi"] == ih) & (cm_pt["cf6_hi"] == ch)]
    rw_s = h4_os.loc[h4_key]
    hr_v = float(rw_s["value"])
    p_v = float(rw_s["p_val"])
    n_q = int(rw_s["n"])
    fac_k = f"{ifng_lbl} / {cf6_lbl}"
    for av, g_nm, g_col in [(1, "Nivolumab", C_RED), (0, "Everolimus", C_BLUE)]:
        sa = sub[sub["arm_ind"] == av]
        ts, sv, lo, hi, cens = km_curve(sa["time_months"].to_numpy(float), sa["event"].to_numpy(int))
        for ti, si, li, hii in zip(ts, sv, lo, hi):
            k_rows.append(dict(
                facet=fac_k, ifng=ifng_lbl, cf6=cf6_lbl, group=g_nm, color=g_col,
                time=round(float(ti), 4), surv=round(float(si), 4),
                surv_ci_lo=round(float(li), 4), surv_ci_hi=round(float(hii), 4),
                is_cens=0, n_quad=n_q, cohort_cox_hr=round(hr_v, 2), cohort_logrank_p_str=fmt_p(p_v), q_int=round(q_int, 4),
            ))
        for ct in cens:
            idx = int(np.searchsorted(ts, ct, side="right")) - 1
            idx = max(0, min(idx, len(sv) - 1))
            k_rows.append(dict(
                facet=fac_k, ifng=ifng_lbl, cf6=cf6_lbl, group=g_nm, color=g_col,
                time=round(float(ct), 4), surv=round(float(sv[idx]), 4),
                surv_ci_lo=np.nan, surv_ci_hi=np.nan,
                is_cens=1, n_quad=n_q, cohort_cox_hr=round(hr_v, 2), cohort_logrank_p_str=fmt_p(p_v), q_int=round(q_int, 4),
            ))
pd.DataFrame(k_rows).to_csv(DATA_DIR / "K_checkmate_2x2_km.tsv", sep="\t", index=False)

# Stage optional companion 22-factor CF6 screen TSV when unpacked in Source Data roots
_cf6_dst = DATA_DIR / "I_cf6_22factors_screen.tsv"
if not _cf6_dst.is_file():
    _cf6_src = fs._resolve_registered_data_file(
        "I_cf6_22factors_screen.tsv",
        fs._resolve_panels_tsv(),
        figure="Fig6",
        data_filename="I_cf6_22factors_screen.tsv",
        panel_id="I_cf6_22factors_screen",
    )
    if not _cf6_src.is_file():
        for _env_k in ("SCP2000_SOURCE_DATA_ROOT", "FS_PANELS_ROOT", "REPRO_DATA_DIR", "SCP2000_DATA_ROOT"):
            _ev = os.path.expandvars(os.environ.get(_env_k, "").strip())
            if not _ev:
                continue
            _rt = Path(_ev).expanduser().resolve()
            for _sub in (_rt / "curated_panels", _rt / "Fig6" / "data", _rt / "figures" / "Fig6" / "data", _rt):
                if not _sub.is_dir():
                    continue
                for _nm in ("Fig6_I_I_cf6_22factors_screen.tsv", "Fig6_I_cf6_22factors_screen.tsv", "I_cf6_22factors_screen.tsv"):
                    _cand = _sub / _nm
                    if _cand.is_file():
                        _cf6_src = _cand
                        break
                if _cf6_src.is_file():
                    break
            if _cf6_src.is_file():
                break
    if _cf6_src.is_file() and _cf6_src.resolve() != _cf6_dst.resolve():
        shutil.copy2(_cf6_src, _cf6_dst)

fs.write_used_tables(str(OUT_DIR))

print("Fig6 prep.py complete.")
