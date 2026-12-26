#!/usr/bin/env python3
"""Prepare Supplementary Figure 21 data tables for anti-VEGF meta-analysis and spatial FLT4 signaling.

Builds 18-cohort and leave-one-out meta-analysis forests, multivariable Cox and collinearity diagnostics, non-VEGF negative controls, logistic-regression Sorafenib estimates, histology-inferred KIRC survival curves, intra-slide niche ridgelines, Visium distance profiles, and 145 paired endothelial comparisons. These analyses assess robustness and spatial specificity of angiogenic resistance markers.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("FS_FIG", "FigS21")
HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
D.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs
import cima

fs.apply(out_dir=str(OUT_DIR))

POS_RED = "#E8625C"
NEG_BLUE = "#4A90C8"
NS_GREY = "#9E9E9E"
CAT7 = list(cima.CATEGORY[:7])

GRP_COLS = {
    "Pure": CAT7[0],
    "Chemo": CAT7[1],
    "RCC": CAT7[2],
    "Ctrl": fs.G2,
    "FGFRi": NEG_BLUE,
    "Pooled": POS_RED,
}

# Explicitly read ALL 8 active PANELS.tsv tables for FigS21 + companion PDXE per-model table
t_pool = fs.table("FigS21c_Pooled_Summary")
t_per = fs.table("FigS21ci_PerCohort_18_7")
t_vif = fs.table("FigS21d_RCC_VIF_Clean")
t_mcox = fs.table("FigS21e_6RCC_MultiVar_Cox")
t_loo = fs.table("FigS21f_18Cohort_LOO_4Site")
t_pdxe_sum = fs.table("FigS21gh_PDXE_InVivo")
t_sel = fs.table("FigS21i_IC50_Selectivity")
t_dep = fs.table("FigS8h_DepMap_493_CRISPR")
t_pm63 = fs.table("Fig7f_PDXE_Infigratinib_PerModel")
t_storm_pt = fs.table("Fig7h_STORM_PerPatient")


def fmt_p_short(p: float) -> str:
    if not np.isfinite(p):
        return "–"
    p = float(p)
    if p >= 0.10:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}".rstrip("0").rstrip(".")
    p = max(p, 1e-16)
    e = int(math.floor(math.log10(p)))
    m = p / (10 ** e)
    sup = str(e).replace("-", "⁻").translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m:.1f}×10{sup}"


def valence_col(hr: float, p: float) -> str:
    if np.isfinite(p) and p < 0.05:
        return POS_RED if hr > 1.0 else NEG_BLUE
    return NS_GREY


def _short_18(rw) -> str:
    sn = str(rw["study_name"])
    rg = str(rw["regimen"])
    if sn == "TCGA-COAD/READ":
        return "TCGA-CRC"
    if sn.startswith("TCGA-"):
        return sn
    if "IMmotion150" in sn:
        return "IMmotion150 Sun." if "Sunitinib" in rg else ("IMmotion150 Bev." if "Bevacizumab" in rg else "IMmotion150 Atezo.")
    if "JAVELIN" in sn:
        return "JAVELIN Sun." if "Sunitinib" in rg else "JAVELIN Ave.+Axi."
    if "EuroTARGET" in sn:
        return "EuroTARGET Sun."
    if "ICON7" in sn:
        return "ICON7 Bev." if "Bevacizumab" in rg else "ICON7 Chemo."
    if "CheckMate 009" in sn:
        return "CheckMate Nivo."
    if "CheckMate 025" in sn:
        return "CheckMate Evero."
    if "GSE104645" in sn:
        return "GSE104645 Bev." if "Bevacizumab" in rg else ("GSE104645 Cetux." if "Cetuximab" in rg else "GSE104645 Chemo.")
    if "GSE72970" in sn:
        return "GSE72970 Bev." if "Bevacizumab" in rg else "GSE72970 Chemo."
    if "GSE79671" in sn:
        return "GSE79671 Bev."
    if "Yamauchi" in sn:
        return "Yamauchi Lenva."
    return sn

meta: dict[str, dict] = {}

# ==============================================================================
# Panel A: All 18 Anti-VEGF Cohorts + 3 Pooled Summary Strata (21 rows)
# ==============================================================================
df_18 = pd.concat([
    t_per[t_per["group_code"].isin(["A1_Pure", "A2_Pure"])].sort_values("fgfr1_4site_hr_per_sd", ascending=False),
    t_per[t_per["group_code"].isin(["A1_Chemo", "A2_Chemo"])].sort_values("fgfr1_4site_hr_per_sd", ascending=False),
], ignore_index=True)

rows_a = []
for _, rw in df_18.iterrows():
    hr_v, pv = float(rw["fgfr1_4site_hr_per_sd"]), float(rw["fgfr1_4site_p"])
    is_pure = str(rw["group_code"]).endswith("Pure")
    rows_a.append({
        "item": _short_18(rw),
        "nev": f"{int(rw['n_patients'])}/{int(rw['n_events'])}",
        "hr": hr_v, "lo": float(rw["fgfr1_4site_ci95_lo"]), "hi": float(rw["fgfr1_4site_ci95_hi"]),
        "p_val": pv, "p_text": fmt_p_short(pv),
        "color": valence_col(hr_v, pv), "pool": 0,
        "gcol": GRP_COLS["Pure"] if is_pure else GRP_COLS["Chemo"],
    })

r_sun3 = t_pool[t_pool["cohort_stratum"].str.contains("Sunitinib")].iloc[0]
r_pure9 = t_pool[t_pool["cohort_stratum"].str.contains("Pure_9")].iloc[0]
r_all18 = t_pool[t_pool["k_cohorts"] == 18].iloc[0]
for plbl, prw in [("1L Sunitinib (3)", r_sun3), ("Pure anti-VEGF (9)", r_pure9), ("All 18 cohorts", r_all18)]:
    hr_v, pv = float(prw["fgfr1_4site_re_hr"]), float(prw["fgfr1_4site_re_p"])
    rows_a.append({
        "item": plbl, "nev": f"{int(prw['n_patients'])}/{int(prw['n_events'])}",
        "hr": hr_v, "lo": float(prw["fgfr1_4site_re_ci95_lo"]), "hi": float(prw["fgfr1_4site_re_ci95_hi"]),
        "p_val": pv, "p_text": fmt_p_short(pv),
        "color": valence_col(hr_v, pv), "pool": 1, "gcol": GRP_COLS["Pooled"],
    })
pd.DataFrame(rows_a).to_csv(D / "A_forest.tsv", sep="	", index=False)
meta["data/A_forest.tsv"] = {
    "title": "",
}

# ==============================================================================
# Panel B: 18-Cohort Leave-One-Cohort-Out Sensitivity Meta-Analysis (19 rows)
# ==============================================================================
def _short_loo(s: str) -> str:
    if s.startswith("NONE"):
        return "All 18 included"
    s = s.replace("JAVELIN Renal 101 — ", "− JAVELIN ").replace("IMmotion150 — ", "− IMmotion ")
    s = s.replace("Avelumab + Axitinib", "Ave.+Axi.").replace("Atezolizumab + Bevacizumab", "Bev.").replace("Sunitinib", "Sun.")
    s = s.replace("Bevacizumab + Carboplatin/Paclitaxel", "Bev.").replace("1st-Line Bevacizumab + Chemo", "Bev.")
    s = s.replace("Bevacizumab Combination", "Bev.").replace("Anti-VEGF", "VEGF")
    s = s.replace("EuroTARGET (E-MTAB-3267)", "EuroTARGET").replace("ICON7 (GSE140082)", "ICON7")
    s = s.replace("GSE104645 (Okita 2018)", "GSE104645").replace("GSE72970 (Del Rio 2017)", "GSE72970")
    s = s.replace("GSE79671 (Urup 2017)", "GSE79671").replace("TCGA-COAD/READ", "TCGA-CRC")
    if not s.startswith("− "):
        s = "− " + s.replace(" — ", " ").strip()
    return s


rows_b = []
for idx_l, rw in t_loo.iterrows():
    hr_v, pv = float(rw["fgfr1_4site_re_hr"]), float(rw["fgfr1_4site_re_p"])
    lbl_l = _short_loo(str(rw["omitted_cohort"]))
    is_ch = any(k in lbl_l for k in ("Bev.", "ICON7", "GSE", "CRC", "GBM", "OV"))
    gc_b = GRP_COLS["Pooled"] if idx_l == 0 else (GRP_COLS["Chemo"] if is_ch else GRP_COLS["Pure"])
    rows_b.append({
        "item": lbl_l, "nev": f"{int(rw['remaining_n_patients'])}/{int(rw['remaining_n_events'])}",
        "hr": hr_v, "lo": float(rw["fgfr1_4site_re_ci95_lo"]), "hi": float(rw["fgfr1_4site_re_ci95_hi"]),
        "p_val": pv, "p_text": fmt_p_short(pv),
        "color": valence_col(hr_v, pv), "pool": int(idx_l == 0), "gcol": gc_b,
    })
pd.DataFrame(rows_b).to_csv(D / "B_forest.tsv", sep="	", index=False)
min_re_loo = float(t_loo.iloc[1:]["fgfr1_4site_re_hr"].min())
max_re_loo = float(t_loo.iloc[1:]["fgfr1_4site_re_hr"].max())
meta["data/B_forest.tsv"] = {
    "title": "",
}

# ==============================================================================
# Panel C: Complete ccRCC Multivariable Cox & VIF Collinearity Diagnostics (15 rows)
# ==============================================================================
m_base = t_mcox[t_mcox["analysis_model"] == "Locked_133k_FGFR1_4Site_Receptor_Mean"]
m_vadj = t_mcox[t_mcox["analysis_model"] == "Locked_133k_FGFR1_4Site_Adj_VEGFR_5Site"]


def _mc_arm(df_m, study_kw: str, reg_kw: str = ""):
    m = df_m[df_m["study_name"].astype(str).str.contains(study_kw, case=False)]
    if reg_kw:
        m = m[m["regimen"].astype(str).str.contains(reg_kw, case=False)]
    return m.iloc[0]


r_jav_sun = _mc_arm(m_base, "JAVELIN", "Sunitinib")
r_im_sun = _mc_arm(m_base, "IMmotion", "Sunitinib")
r_euro = _mc_arm(m_base, "EuroTARGET")
r_tcga_k = _mc_arm(m_base, "TCGA")
r_jav_axi = _mc_arm(m_base, "JAVELIN", "Axitinib|Avelumab")
r_im_bev = _mc_arm(m_base, "IMmotion", "Bevacizumab")

r_p6_clin = m_base[m_base["n_patients"] == 1008].iloc[0]
r_p5_clin = m_base[m_base["n_patients"] == 956].iloc[0]
r_p6_vegf = m_vadj[m_vadj["n_patients"] == 1008].iloc[0]
r_p5_vegf = m_vadj[m_vadj["n_patients"] == 956].iloc[0]
r_ctrl3 = m_base[m_base["n_patients"] == 330].iloc[0]

# Exact DerSimonian-Laird 6-arm random-effects 95% CI from per-arm full_log_hr and full_se
_sub6_v = m_vadj[m_vadj["arm_role"].astype(str).str.startswith("Active_AntiVEGF")]
_yi6 = _sub6_v["full_log_hr"].to_numpy(float)
_se6 = _sub6_v["full_se"].to_numpy(float)
_wi6 = 1.0 / np.maximum(_se6 ** 2, 1e-12)
_yfe6 = float(np.sum(_wi6 * _yi6) / np.sum(_wi6))
_q6 = float(np.sum(_wi6 * ((_yi6 - _yfe6) ** 2)))
_cdl6 = float(np.sum(_wi6) - np.sum(_wi6 ** 2) / np.sum(_wi6))
_tau2_6 = max(0.0, (_q6 - (len(_yi6) - 1)) / max(_cdl6, 1e-12))
_wire6 = 1.0 / (_se6 ** 2 + _tau2_6)
am_lhr = float(np.sum(_wire6 * _yi6) / np.sum(_wire6))
am_se = math.sqrt(1.0 / float(np.sum(_wire6)))
am_hr = math.exp(am_lhr)
am_p = float(r_p6_vegf["full_clin_plus_angio_myeloid_p"])
am_lo, am_hi = math.exp(am_lhr - 1.959964 * am_se), math.exp(am_lhr + 1.959964 * am_se)

rows_c = []
for lbl_c, rw_c, is_p, gc_c in [
    ("JAVELIN Sun.", r_jav_sun, 0, GRP_COLS["RCC"]),
    ("IMmotion150 Sun.", r_im_sun, 0, GRP_COLS["RCC"]),
    ("EuroTARGET Sun.", r_euro, 0, GRP_COLS["RCC"]),
    ("TCGA-KIRC VEGF", r_tcga_k, 0, GRP_COLS["RCC"]),
    ("JAVELIN Ave.+Axi.", r_jav_axi, 0, GRP_COLS["Pure"]),
    ("IMmotion150 Bev.", r_im_bev, 0, GRP_COLS["Pure"]),
    ("6-arm clin. adj.", r_p6_clin, 1, GRP_COLS["Pooled"]),
    ("5-RCT clin. adj.", r_p5_clin, 1, GRP_COLS["Pooled"]),
    ("6-arm VEGFR adj.", r_p6_vegf, 1, GRP_COLS["Pooled"]),
    ("5-RCT VEGFR adj.", r_p5_vegf, 1, GRP_COLS["Pooled"]),
]:
    hr_v, pv = float(rw_c["clin_stage_imdc_adj_hr"]), float(rw_c["clin_stage_imdc_adj_p"])
    rows_c.append({
        "item": lbl_c, "nev": f"{int(rw_c['n_patients'])}/{int(rw_c['n_events'])}",
        "hr": hr_v, "lo": float(rw_c["clin_ci95_lo"]), "hi": float(rw_c["clin_ci95_hi"]),
        "p_val": pv, "p_text": fmt_p_short(pv),
        "color": valence_col(hr_v, pv), "pool": is_p, "gcol": gc_c,
    })

rows_c.append({
    "item": "6-arm TME adj.", "nev": f"{int(r_p6_vegf['n_patients'])}/{int(r_p6_vegf['n_events'])}",
    "hr": am_hr, "lo": am_lo, "hi": am_hi, "p_val": am_p, "p_text": fmt_p_short(am_p),
    "color": valence_col(am_hr, am_p), "pool": 1, "gcol": GRP_COLS["Pooled"],
})
rows_c.append({
    "item": "Bulk FGFR1 mRNA", "nev": f"{int(r_p6_clin['n_patients'])}/{int(r_p6_clin['n_events'])}",
    "hr": float(r_p6_clin["fgfr1_mrna_clin_adj_hr"]), "lo": float(r_p6_clin["fgfr1_mrna_ci95_lo"]), "hi": float(r_p6_clin["fgfr1_mrna_ci95_hi"]),
    "p_val": float(r_p6_clin["fgfr1_mrna_clin_adj_p"]), "p_text": fmt_p_short(float(r_p6_clin["fgfr1_mrna_clin_adj_p"])),
    "color": valence_col(float(r_p6_clin["fgfr1_mrna_clin_adj_hr"]), float(r_p6_clin["fgfr1_mrna_clin_adj_p"])),
    "pool": 0, "gcol": GRP_COLS["Chemo"],
})
for lbl_nc, rw_nc in [
    ("CM Nivo. ctrl", _mc_arm(m_base, "CheckMate 009")),
    ("CM Evero. ctrl", _mc_arm(m_base, "CheckMate 025", "Everolimus")),
    ("3-ctrl pooled", r_ctrl3),
]:
    hr_v, pv = float(rw_nc["clin_stage_imdc_adj_hr"]), float(rw_nc["clin_stage_imdc_adj_p"])
    rows_c.append({
        "item": lbl_nc, "nev": f"{int(rw_nc['n_patients'])}/{int(rw_nc['n_events'])}",
        "hr": hr_v, "lo": float(rw_nc["clin_ci95_lo"]), "hi": float(rw_nc["clin_ci95_hi"]),
        "p_val": pv, "p_text": fmt_p_short(pv),
        "color": valence_col(hr_v, pv), "pool": int(lbl_nc == "3-ctrl pooled"), "gcol": GRP_COLS["Ctrl"],
    })
pd.DataFrame(rows_c).to_csv(D / "C_forest.tsv", sep="	", index=False)

vif_4s = t_vif[t_vif["biomarker_role"] == "Locked_133k_FGFR1_4Site"]
min_vif = float(vif_4s["vif_with_angio_myeloid"].min())
max_vif = float(vif_4s["vif_with_angio_myeloid"].max())
tot_rcc_n = int(r_p6_clin["n_patients"]) + int(r_ctrl3["n_patients"])
meta["data/C_forest.tsv"] = {
    "title": "",
}

# ==============================================================================
# Panel D: 7 Non-VEGF Controls + Trial Subsets + Selectivity / PDXE / DepMap Boundary (14 rows)
# ==============================================================================
df_neg7 = t_per[t_per["group_code"] == "C_Neg"].copy()
df_lenv = t_per[t_per["group_code"] == "B_FGFR"].iloc[0]
r_neg_pool = t_pool[t_pool["k_cohorts"] == 7].iloc[0]
r_prosp9 = t_pool[t_pool["cohort_stratum"].str.contains("Prospective_9")].iloc[0]
r_prcc5 = t_pool[t_pool["cohort_stratum"].str.contains("Prospective_5")].iloc[0]
r_chemo9 = t_pool[t_pool["cohort_stratum"].str.contains("ChemoCombo_9")].iloc[0]

rows_d = []
for _, rw in df_neg7.iterrows():
    hr_v, pv = float(rw["fgfr1_4site_hr_per_sd"]), float(rw["fgfr1_4site_p"])
    rows_d.append({
        "item": _short_18(rw), "nev": f"{int(rw['n_patients'])}/{int(rw['n_events'])}",
        "hr": hr_v, "lo": float(rw["fgfr1_4site_ci95_lo"]), "hi": float(rw["fgfr1_4site_ci95_hi"]),
        "p_val": pv, "p_text": fmt_p_short(pv),
        "color": valence_col(hr_v, pv), "pool": 0, "gcol": GRP_COLS["Ctrl"],
    })

rows_d.append({
    "item": "Pooled 7 ctrls", "nev": f"{int(r_neg_pool['n_patients'])}/{int(r_neg_pool['n_events'])}",
    "hr": float(r_neg_pool["fgfr1_4site_re_hr"]), "lo": float(r_neg_pool["fgfr1_4site_re_ci95_lo"]), "hi": float(r_neg_pool["fgfr1_4site_re_ci95_hi"]),
    "p_val": float(r_neg_pool["fgfr1_4site_re_p"]), "p_text": fmt_p_short(float(r_neg_pool["fgfr1_4site_re_p"])),
    "color": NS_GREY, "pool": 1, "gcol": GRP_COLS["Ctrl"],
})

for plbl_d, prw_d, gc_d in [
    ("Prosp. 9 RCTs", r_prosp9, GRP_COLS["Pooled"]),
    ("Prosp. 5 ccRCC", r_prcc5, GRP_COLS["Pooled"]),
    ("Bev.+chemo (9)", r_chemo9, GRP_COLS["Chemo"]),
]:
    hr_v, pv = float(prw_d["fgfr1_4site_re_hr"]), float(prw_d["fgfr1_4site_re_p"])
    rows_d.append({
        "item": plbl_d, "nev": f"{int(prw_d['n_patients'])}/{int(prw_d['n_events'])}",
        "hr": hr_v, "lo": float(prw_d["fgfr1_4site_re_ci95_lo"]), "hi": float(prw_d["fgfr1_4site_re_ci95_hi"]),
        "p_val": pv, "p_text": fmt_p_short(pv),
        "color": valence_col(hr_v, pv), "pool": 1, "gcol": gc_d,
    })

# Exact logistic MLE 95% CI from per-patient STORM Sorafenib table (n = 67, ddof = 1)
r_storm = t_sel[t_sel["regimen_and_cohort"].str.contains("Sorafenib")].iloc[0]
_sor = t_storm_pt[t_storm_pt["arm_label"] == "Sorafenib"].copy()
_x_sor = (_sor["pred_bypass_score"].to_numpy(float) - float(_sor["pred_bypass_score"].mean())) / max(float(_sor["pred_bypass_score"].std(ddof=1)), 1e-12)
_y_sor = _sor["non_responder"].to_numpy(float)
_X_mat = np.column_stack([np.ones(len(_x_sor)), _x_sor])
_beta = np.zeros(2, dtype=float)
for _ in range(25):
    _p_hat = 1.0 / (1.0 + np.exp(-np.clip(_X_mat @ _beta, -30.0, 30.0)))
    _w_hat = np.maximum(_p_hat * (1.0 - _p_hat), 1e-12)
    _H = (_X_mat.T * _w_hat) @ _X_mat
    _g = _X_mat.T @ (_y_sor - _p_hat)
    _step = np.linalg.solve(_H, _g)
    _beta += _step
    if float(np.max(np.abs(_step))) < 1e-10:
        break
_p_hat = 1.0 / (1.0 + np.exp(-np.clip(_X_mat @ _beta, -30.0, 30.0)))
_cov_b = np.linalg.inv((_X_mat.T * np.maximum(_p_hat * (1.0 - _p_hat), 1e-12)) @ _X_mat)
st_lhr = float(_beta[1])
st_se = math.sqrt(float(_cov_b[1, 1]))
st_or = math.exp(st_lhr)
st_p = float(2.0 * stats.norm.sf(abs(st_lhr / max(st_se, 1e-12))))
rows_d.append({
    "item": "STORM Sorafenib", "nev": f"{int(r_storm['n_patients_or_models'])}/{int(_y_sor.sum())}",
    "hr": st_or, "lo": math.exp(st_lhr - 1.959964 * st_se), "hi": math.exp(st_lhr + 1.959964 * st_se),
    "p_val": st_p, "p_text": fmt_p_short(st_p),
    "color": POS_RED, "pool": 0, "gcol": GRP_COLS["Pure"],
})

hr_lv, pv_lv = float(df_lenv["fgfr1_4site_hr_per_sd"]), float(df_lenv["fgfr1_4site_p"])
rows_d.append({
    "item": "Yamauchi Lenva.", "nev": f"{int(df_lenv['n_patients'])}/{int(df_lenv['n_events'])}",
    "hr": hr_lv, "lo": float(df_lenv["fgfr1_4site_ci95_lo"]), "hi": float(df_lenv["fgfr1_4site_ci95_hi"]),
    "p_val": pv_lv, "p_text": fmt_p_short(pv_lv),
    "color": valence_col(hr_lv, pv_lv), "pool": 0, "gcol": GRP_COLS["FGFRi"],
})

r_inf_v = t_sel[t_sel["regimen_and_cohort"].str.contains("Vehicle-Controlled")].iloc[0]
r_pdxe_cr = t_pdxe_sum[t_pdxe_sum["pdx_cohort_and_test"].str.contains("CR/PR")].iloc[0]
r_dep_fg = t_dep[(t_dep["n_lines"] == 493) & (t_dep["readout_role"] == "Path1_Primary_Uncentered_Substrate_Phospho") & (t_dep["crispr_gene"] == "FGFR1")].iloc[0]
n_reg63 = int((t_pm63["growth_angle_deg"].to_numpy(float) <= 0.0).sum())
rows_d.append({
    "item": "PDXE Infigratinib", "nev": f"{int(r_inf_v['n_patients_or_models'])}/{n_reg63}",
    "hr": float(t_pm63["veh_or_per_sd"].iloc[0]), "lo": float(t_pm63["veh_or_ci95_lo"].iloc[0]), "hi": float(t_pm63["veh_or_ci95_hi"].iloc[0]),
    "p_val": float(r_inf_v["fgfr1_4site_survival_p"]), "p_text": fmt_p_short(float(r_inf_v["fgfr1_4site_survival_p"])),
    "color": NEG_BLUE, "pool": 1, "gcol": GRP_COLS["FGFRi"], "cr_auc": float(r_pdxe_cr["pred_fgfr1_auroc"]), "dep_rho": float(r_dep_fg["spearman_rho"]),
})
pd.DataFrame(rows_d).to_csv(D / "D_forest.tsv", sep="	", index=False)

cr_auc = float(r_pdxe_cr["pred_fgfr1_auroc"])
dep_rho = float(r_dep_fg["spearman_rho"])
meta["data/D_forest.tsv"] = {
    "title": "",
}

# === ZERO-SHOT FLT4/VEGFR3 H&E, INTRA-SLIDE, VISIUM DISTANCE & 145-PAIR SC PANELS (E, F, G, H, I) ===
from lifelines import CoxPHFitter as _CoxPH

t_kirc507  = fs.table("FigS21j_FLT4_KIRC_507_HE")
t_pan288   = fs.table("FigS21k_FLT4_PanTCGA_288_HE")
t_niche513 = fs.table("FigS21l_FLT4_HE_513_Niches")
t_sum513   = fs.table("FigS21m_FLT4_HE_513_Summary")
t_tile3    = fs.table("FigS21n_FLT4_HE_Tile_Spatial")
t_dist5    = fs.table("FigS21o_FLT4_Visium_DistCross")
t_sc145    = fs.table("FigS21p_FLT4_SC_145Pairs_EC")

def _zscore_1d(v):
    a = np.asarray(v, dtype=float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)

# Panel E: TCGA-KIRC n=507 H&E-only vs Bulk RNA-seq p-Y1230/Y1231 scatter
_xk = _zscore_1d(t_kirc507["bk_ptyr"])
_yk = _zscore_1d(t_kirc507["he_ptyr"])
_gr = pd.to_numeric(t_kirc507["grade_num"], errors="coerce").fillna(2.5).to_numpy(float)
_grp = np.where(_gr >= 3.0, "Grade 3-4", "Grade 1-2")
_col = np.where(_gr >= 3.0, "#1F6F78", "#D6453E")
pd.DataFrame({"x": _xk, "y": _yk, "group": _grp, "color": _col}).to_csv(D / "E_he_fidelity.tsv", sep="	", index=False)

# Panel F: Deduplicated TCGA-KIRC OS/PFI/DSS ONLY (Pan-TCGA 288 moved exclusively to main Fig 7G)
rows_f = []
t_kirc507 = t_kirc507.copy()
t_kirc507["he_ptyr_z"] = _yk
for lbl, tcol, ecol in [
    ("KIRC OS",  "OS_months",  "OS_event"),
    ("KIRC PFI", "PFI_months", "PFI_event"),
    ("KIRC DSS", "DSS_months", "DSS_event"),
]:
    s = t_kirc507[[tcol, ecol, "he_ptyr_z"]].dropna()
    s = s[s[tcol] > 0]
    c = _CoxPH().fit(s, duration_col=tcol, event_col=ecol)
    hr = float(np.exp(c.params_["he_ptyr_z"]))
    lo = float(np.exp(c.confidence_intervals_.loc["he_ptyr_z"].iloc[0]))
    hi = float(np.exp(c.confidence_intervals_.loc["he_ptyr_z"].iloc[1]))
    pv = float(c.summary.loc["he_ptyr_z", "p"])
    rows_f.append({
        "item": lbl, "nev": f"{len(s)}/{int(s[ecol].sum())}",
        "hr": hr, "lo": lo, "hi": hi, "p_val": pv, "p_text": fmt_p_short(pv),
        "color": NEG_BLUE, "pool": 0, "gcol": NEG_BLUE,
        "n_pan288_ref": int(len(t_pan288)),
        "n_niches_513": int(len(t_niche513)),
        "n_tiles_3slides": int(len(t_tile3)),
        "d_max_513": float(t_sum513["paired_cohens_d"].max()),
    })
pd.DataFrame(rows_f).to_csv(D / "F_he_antivegf.tsv", sep="	", index=False)

# Panel I left: 5-slide ccRCC Visium spatial distance crossover from lymphatic foci (0 to 799 um)
i_dist_rows = []
for r in t_dist5.itertuples():
    xl = f"{int(round(float(r.distance_from_lec_um)))}"
    for gnm, mcol, scol, col, ls in [
        ("mRNA",  "flt4_mrna_mean_z",   "flt4_mrna_se",   "#1F6F78", "--"),
        ("p-Y",   "p_y1230_31_mean_z",  "p_y1230_31_se",  "#D6453E", "-"),
        ("TipEC", "tip_ec_rna_mean_z",  "tip_ec_rna_se",  "#E08A2E", ":"),
    ]:
        mv = float(getattr(r, mcol))
        sv = float(getattr(r, scol))
        i_dist_rows.append({
            "facet": "Visium dist. (µm)", "facet_color": "#E2E8F0",
            "group": gnm, "x": xl, "y": mv, "lo": mv - 1.96 * sv, "hi": mv + 1.96 * sv,
            "color": col, "ls": ls,
        })
pd.DataFrame(i_dist_rows).to_csv(D / "I_visium_dist.tsv", sep="	", index=False)

# Panel I right: 145 matched blood-EC vs lymphatic-EC pairs across 23 scRNA datasets & 44 tissues
# Show standardized paired shift (Blood-EC - Lymph-EC, Cohen's d) so mRNA and phospho share a common scale
def _paired_d(arr):
    a = np.asarray(arr, dtype=float)
    return float(np.mean(a) / max(float(np.std(a, ddof=1)), 1e-12))

i_sc_rows = [
    {"facet": "RNA", "method": "BEC−LEC", "value": _paired_d(t_sc145["delta_flt4_log2"]), "color": "#1F6F78"},
    {"facet": "pY",  "method": "BEC−LEC", "value": _paired_d(t_sc145["delta_py1230_31"]), "color": "#D6453E"},
    {"facet": "6s",  "method": "BEC−LEC", "value": _paired_d(t_sc145["delta_pvegfr3_6"]), "color": "#2B6CB0"},
]
pd.DataFrame(i_sc_rows).to_csv(D / "I_sc145_ec.tsv", sep="	", index=False)

# Panel G: 100% native vector ridgeline for 513 TCGA-KIRC H&E intra-slide compartments (6 major n=339-513 niches)
NICHE_ORDER = [
    ("Endothelial_Perivascular",     "Perivasc. EC", "#D95A4E"),
    ("CAF_Juxtatumoral_Interface",   "CAF juxta.",   "#D48A3B"),
    ("CAF_Distal_Stroma",            "CAF distal",   "#E5B278"),
    ("Malignant_Invasive_Interface", "Malig. inv.",  "#2F6EA6"),
    ("Immune_Infiltrating_Interface","Imm. infilt.", "#1F9A8A"),
    ("Immune_Distal_Aggregate",      "Imm. distal",  "#94A3B8"),
]
g_rg_rows = []
for raw_n, lbl_n, col_n in NICHE_ORDER:
    vals_n = t_niche513.loc[t_niche513["niche_name"] == raw_n, "p_Y1230_31"].dropna().to_numpy(float)
    for vz in vals_n:
        g_rg_rows.append({
            "row": lbl_n,
            "group": "Niche",
            "value": float(np.clip(vz, -0.78, 0.78)),
            "color": col_n,
        })
pd.DataFrame(g_rg_rows).to_csv(D / "G_he_513_ridge.tsv", sep="	", index=False)

meta["data/E_he_fidelity.tsv"] = {"title": ""}
meta["data/G_he_513_ridge.tsv"] = {"title": ""}
meta["data/F_he_antivegf.tsv"] = {"title": ""}
meta["data/I_visium_dist.tsv"] = {"title": ""}
meta["data/I_sc145_ec.tsv"] = {}

(D / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("Prepared FigS21 A-I tables and PANEL_META.json successfully.")
