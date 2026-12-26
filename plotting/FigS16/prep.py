#!/usr/bin/env python3
"""Prepare Supplementary Figure 16 data tables for nested trial survival, decision curves, and drug screens.

Generates nested multivariable Cox interaction bars, cutpoint sweeps, ICON7 and CheckMate Kaplan-Meier curves, pooled meta-analysis forests, false-discovery benchmarks, multi-omic decoding bubbles, pan-ICI response bars, synthetic-lethal volcanoes, and decision-curve analyses. These tables quantify clinical utility and mechanistic grounding beyond transcriptomic baselines.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR = HERE / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
for _old_f in DATA_DIR.glob("*.tsv"):
    if not _old_f.is_symlink():
        _old_f.unlink()

os.environ.setdefault("FS_FIG", "FigS16")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs  # noqa: E402

t_ncox = fs.table("FigS17bc_5Level_NestedCox")
t_sub = fs.table("FigS17deghij_Subgroups_RMST")
t_meta = fs.table("FigS7gh_RCT_Survival_Meta")
t_icon7 = fs.table("FigS7i_ICON7_Bevacizumab")
t_ic_pt = fs.table("Fig6c_ICON7_380_PerPatient")
t_ic_sub = fs.table("Fig6c_ICON7_Kommoss_4Subtypes")
t_umap_c = fs.table("Fig6c_UMAP")
t_ici = fs.table("FigS7j_ICI_Monotherapy_LCK")
t_fgfr1_18 = fs.table("Fig7e_18Cohorts_Pooled")
t_s16e = fs.table("FigS16e_CST_vs_20PC_RNA_HeadToHead")
t_s16f = fs.table("FigS16f_CST_CF6_Decoding_and_MultivarCox")
t_s16gh = fs.table("FigS16gh_PanICI_CMS_SLI_and_DrugRescue")
t_volc = fs.table("FigS16h_CCLE_CMS_Rescue_Volcano")
t_dca_s16 = fs.table("FigS16j_Decision_Curve_DCA")
t_cf6_4l = fs.table("Fig6h_CST_CF6_FourLayer_Dissection")
t_clin_pt = fs.table("Fig6_Clinical_Patient_Stratification")

C_CRIMSON = "#D6453E"
C_CORAL   = "#E57A73"
C_TEAL    = "#1F9D8B"
C_COBALT  = "#2B6CB0"
C_AMBER   = "#E08A2E"
C_SLATE   = "#64748B"
C_GRAY    = "#94A3B8"
C_MIST    = "#CBD5E1"
C_LIGHT   = "#E2E8F0"
C_HDR     = "#EEF2F6"


def fmt_p_short(p: float) -> str:
    """Format nominal two-sided P value for individual cohort panels (multi-signature BH-FDR is in E1_cst_vs_20pc_fdr.tsv)."""
    if not np.isfinite(p):
        return ""
    p = float(p)
    if p >= 0.10:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}".rstrip("0").rstrip(".")
    p = max(p, 1e-16)
    e = int(math.floor(math.log10(p)))
    m = p / (10 ** e)
    sup = str(e).replace("-", "\u207b").translate(str.maketrans("0123456789", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"))
    return f"{m:.1f}\u00d710{sup}"


def fmt_p_bound(p: float) -> str:
    p = float(p)
    if p >= 0.01:
        return f"P={p:.2f}"
    if p >= 0.001:
        return f"P={p:.3f}".rstrip("0").rstrip(".")
    e = int(math.ceil(math.log10(max(p, 1e-16))))
    sup = str(e).replace("-", "\u207b").translate(str.maketrans("0123456789", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"))
    return f"P<10{sup}"


def km_step_rows(sub_df: pd.DataFrame, grp_col: str, t_col: str, e_col: str,
                 facet_lbl: str, facet_col: str, facet_stat: str,
                 grp_specs: list[tuple[int, str, str, str]], shade_gain: int) -> list[dict]:
    out = []
    for g_val, g_lbl, col_g, ls_g in grp_specs:
        d_a = sub_df[sub_df[grp_col] == g_val].copy()
        t = d_a[t_col].to_numpy(float)
        e = d_a[e_col].to_numpy(int)
        order = np.argsort(t)
        t, e = t[order], e[order]
        s = float(np.mean(t >= 0.0)) if len(t) else 1.0
        out.append(dict(
            facet=facet_lbl, facet_color=facet_col, facet_stat=facet_stat,
            shade_gain=shade_gain, group=g_lbl, time=0.0, surv=s,
            lo=s, hi=s, censor=0, color=col_g, ls=ls_g,
        ))
        gw_sum = 0.0
        for ti in np.unique(t):
            n_risk = int(np.sum(t >= ti))
            d_i = int(np.sum((t == ti) & (e == 1)))
            c_i = int(np.sum((t == ti) & (e == 0)))
            if n_risk > 0 and d_i > 0:
                s = s * (1.0 - d_i / n_risk)
                if n_risk > d_i:
                    gw_sum += d_i / (n_risk * (n_risk - d_i))
            se = s * math.sqrt(max(gw_sum, 0.0))
            out.append(dict(
                facet=facet_lbl, facet_color=facet_col, facet_stat=facet_stat,
                shade_gain=shade_gain, group=g_lbl, time=float(ti), surv=float(s),
                lo=float(np.clip(s - 1.96 * se, 0.0, 1.0)),
                hi=float(np.clip(s + 1.96 * se, 0.0, 1.0)),
                censor=1 if (c_i > 0 and d_i == 0) else 0, color=col_g, ls=ls_g,
            ))
    return out


# ==============================================================================
# PANEL A — 5-Level Nested Multivariable Cox (M4) Hazard Ratio (non-negative bars, ref_y = 1.0)
# ==============================================================================
def ncox_lookup(trial_kw: str, bio_kw: str):
    m = (
        t_ncox["trial"].astype(str).str.contains(trial_kw, case=False, regex=False)
        & t_ncox["biomarker"].astype(str).str.contains(bio_kw, case=False, regex=False)
    )
    rw = t_ncox[m].iloc[0]
    return float(rw["interaction_hr"]), float(rw["lrt_p_M4_interaction"]), int(rw["n"])


a_specs = [
    ("JAVELIN", "Immuno-minus-VEGFR", [
        ("Permuted", "Arm-Permuted",        C_LIGHT),
        ("PROGENy",  "Immune (JAK-STAT",    C_MIST),
        ("Hallmark", "IFNg/Inflammatory",   C_GRAY),
        ("VEGFR",    "Low VEGFR Receptor",  C_COBALT),
        ("SCP2000",  "Immuno-minus-VEGFR",  C_CRIMSON),
    ]),
    ("IMmotion150", "Immuno-minus-VEGFR", [
        ("Permuted", "Arm-Permuted",        C_LIGHT),
        ("PROGENy",  "Immune (JAK-STAT",    C_MIST),
        ("Hallmark", "IFNg/Inflammatory",   C_GRAY),
        ("VEGFR",    "Low VEGFR Receptor",  C_COBALT),
        ("SCP2000",  "Immuno-minus-VEGFR",  C_CRIMSON),
    ]),
    ("CheckMate 025", "TCR Site Phosphorylation", [
        ("Permuted", "VEGFR Site Phospho",       C_LIGHT),
        ("VEGFR",    "LCK Pred-Phospho KSEA",    C_COBALT),
        ("SCP2000",  "TCR Site Phosphorylation", C_CRIMSON),
    ]),
]
rows_a = []
for base_nm, own_kw, m_list in a_specs:
    tk = "CheckMate" if "CheckMate" in base_nm else base_nm
    own_hr, own_p, own_n = ncox_lookup(tk, own_kw)
    fac_lbl = f"{base_nm} (n={own_n})\nHR={own_hr:.2f} · {fmt_p_bound(own_p)}"
    for m_lbl, bio_kw, m_col in m_list:
        hr_v, _, _ = ncox_lookup(tk, bio_kw)
        rows_a.append(dict(
            facet=fac_lbl, method=m_lbl, value=round(hr_v, 4),
            color=m_col, label=m_lbl, bracket_vs="", star="",
        ))
pd.DataFrame(rows_a).to_csv(DATA_DIR / "A_nested_m4_bars.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL B — Continuous P20–P80 Cutpoint Sweep (B1) & H&E Purity / Metastatic Median PFS (B2)
# ==============================================================================
sweep = t_sub[t_sub["subpanel"].astype(str).str.contains("Cutpoint_Sweep", regex=False)].copy()
rows_b1 = []
for coh_kw, g_lbl, g_col in [
    ("JAVELIN",     "JAVELIN",     C_CRIMSON),
    ("IMmotion150", "IMmotion",    C_COBALT),
    ("ICON7",       "ICON7",       C_TEAL),
]:
    sc = sweep[sweep["cohort"].astype(str).str.contains(coh_kw, regex=False)].copy()
    pts = []
    for _, rw in sc.iterrows():
        m_p = re.search(r"P(\d+)", str(rw["stratum_or_test"]))
        if m_p:
            pts.append((int(m_p.group(1)), float(rw["estimate"]), float(rw["ci95_lo"]), float(rw["ci95_hi"])))
    pts.sort(key=lambda z: z[0])
    for px, est, lo, hi in pts:
        rows_b1.append(dict(
            facet="P20–P80 (n=726/177/380)", group=g_lbl, x=float(px), y=est,
            lo=(lo if g_lbl == "JAVELIN" else np.nan),
            hi=(hi if g_lbl == "JAVELIN" else np.nan),
            color=g_col, ls="-", facet_color=C_HDR,
        ))
pd.DataFrame(rows_b1).to_csv(DATA_DIR / "B1_cutpoint_sweep.tsv", sep="\t", index=False)

sub_m = t_clin_pt[t_clin_pt["record_type"].isin(["JAVELIN_SUBGROUP_MPFS", "IMMOTION_SUBGROUP_MPFS"])].copy()


def sub_hr_p(kw: str) -> tuple[float, float]:
    hit = t_sub[t_sub["stratum_or_test"].astype(str).str.contains(kw, case=False, regex=False)].iloc[0]
    return float(hit["estimate"]), float(hit["p_value"])


rows_b2 = []
for raw_s, disp_s, kw_s in [
    ("PD-L1+",      "PD-L1+",        "JAVELIN_PDL1_Positive"),
    ("Low purity",  "Low purity",    "Low_HE_Tumor_Purity"),
    ("Mid purity",  "Medium purity", "Middle_HE_Tumor_Purity"),
    ("High purity", "High purity",   "High_HE_Tumor_Purity"),
    ("EMT-hi",      "High EMT",      "HighEMT"),
    ("Met. biopsy", "Metastatic",    "Metastasis_Specimen"),
]:
    sf = sub_m[sub_m["stratum"] == raw_s]
    if len(sf) >= 2:
        r_sun = sf[sf["arm_ind"] == 0].iloc[0]
        r_cmb = sf[sf["arm_ind"] == 1].iloc[0]
        n_b2 = int(r_sun["event"]) + int(r_cmb["event"])
        hr_b2, p_b2 = sub_hr_p(kw_s)
        fac_b2 = f"{disp_s} ({n_b2})"
        rows_b2.append(dict(facet=fac_b2, method="Sunitinib",   value=float(r_sun["time_months"]), color=C_COBALT,  label="Sunitinib",   bracket_vs="", star=""))
        rows_b2.append(dict(facet=fac_b2, method="Combination", value=float(r_cmb["time_months"]), color=C_CRIMSON, label="Combination", bracket_vs="", star=""))
pd.DataFrame(rows_b2).to_csv(DATA_DIR / "B2_purity_met_mpfs.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL C — ICON7 Ovarian Stratified Bevacizumab KM Curves (C1) & 95% CI HR Forest (C2)
# ==============================================================================
def ic7_lookup(scope_kw: str, ep: str, bio_kw: str):
    m = (
        t_icon7["cohort_scope"].astype(str).str.contains(scope_kw, case=False, regex=False)
        & (t_icon7["endpoint"] == ep)
        & t_icon7["biomarker"].astype(str).str.contains(bio_kw, case=False, regex=False)
    )
    return t_icon7[m].iloc[0]


ic_merged = t_umap_c.merge(t_ic_pt[["sample_id", "treatment", "final_pfstm", "final_pfsid"]], on="sample_id", how="inner")
ic_cut = float(ic_merged["VEGFR_PredPhospho_133k"].median())
ic_r50 = ic7_lookup("n=380", "PFS", "133k Catalogue, 50% Median Cut")
hr_ic_lo, p_ic_lo = float(ic_r50["bev_benefit_hr"]), float(ic_r50["bev_benefit_logrank_p"])
hr_ic_hi, p_ic_hi = float(ic_r50["other_hr"]), float(ic_r50["other_logrank_p"])
kom_prolif_row = t_ic_sub[(t_ic_sub["endpoint"] == "PFS") & (t_ic_sub["icon7_molecular_subtype"] == "proliferative")].iloc[0]
_kom_prolif_hr = float(kom_prolif_row["hr_bevacizumab_vs_chemo"])

ic_lo_df = ic_merged[ic_merged["VEGFR_PredPhospho_133k"] <= ic_cut].copy()
ic_hi_df = ic_merged[ic_merged["VEGFR_PredPhospho_133k"] > ic_cut].copy()
ic_lo_df["t_clip"] = np.minimum(ic_lo_df["pfs_months"].to_numpy(float), 30.0)
ic_hi_df["t_clip"] = np.minimum(ic_hi_df["pfs_months"].to_numpy(float), 30.0)

rows_c1 = []
rows_c1 += km_step_rows(
    ic_lo_df, "bevacizumab_arm", "t_clip", "pfs_event",
    "Low VEGFR", C_HDR,
    f"n = {len(ic_lo_df)}\nHR = {hr_ic_lo:.2f}\nP = {fmt_p_short(p_ic_lo)}",
    [(1, "Bevacizumab", C_TEAL, "-"), (0, "Chemotherapy", C_AMBER, "--")], 1,
)
rows_c1 += km_step_rows(
    ic_hi_df, "bevacizumab_arm", "t_clip", "pfs_event",
    "High VEGFR", C_HDR,
    f"n = {len(ic_hi_df)}\nHR = {hr_ic_hi:.2f}\nP = {fmt_p_short(p_ic_hi)}",
    [(1, "Bevacizumab", C_TEAL, "-"), (0, "Chemotherapy", C_AMBER, "--")], 0,
)
df_c1_km = pd.DataFrame(rows_c1)
df_c1_km["kom_prolif_hr"] = _kom_prolif_hr
df_c1_km.to_csv(DATA_DIR / "C1_icon7_km.tsv", sep="\t", index=False)

c2_specs = [
    ("Proliferative", "n=380", "PFS", "Proliferative vs Other 3",      C_TEAL),
    ("SCP2000",       "n=380", "PFS", "133k Catalogue, 50% Median Cut", C_CRIMSON),
    ("Kommoss",       "n=359", "PFS", "133k Catalogue, 50% Median Cut", C_CRIMSON),
    ("High-risk PFS", "n=380", "PFS", "Proliferative + Mesenchymal",    C_TEAL),
    ("SCP2000 OS",    "n=380", "OS",  "133k Catalogue, 50% Median Cut", C_CORAL),
    ("VEGFR mRNA",    "n=380", "PFS", "Matched KDR/FLT1/TEK mRNA",      C_SLATE),
    ("Motzer-26",     "n=380", "PFS", "Motzer 26-Gene Angiogenesis",    C_SLATE),
    ("Angio-6 RNA",   "n=380", "PFS", "IMmotion 6-Gene Angiogenesis",   C_GRAY),
]
rows_c2 = []
for lbl, sc_kw, ep_c, b_kw, col in c2_specs:
    rw = ic7_lookup(sc_kw, ep_c, b_kw)
    pv = float(rw["bev_benefit_logrank_p"])
    rows_c2.append(dict(
        item=lbl,
        hr=float(rw["bev_benefit_hr"]),
        lo=float(rw["bev_benefit_ci95_lo"]),
        hi=float(rw["bev_benefit_ci95_hi"]),
        p_val=pv, p_text=fmt_p_short(pv),
        color=col,
    ))
pd.DataFrame(rows_c2).to_csv(DATA_DIR / "C2_icon7_baselines.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL D - Sunitinib 514 & CheckMate 025 Stratified KM (D1) + Pooled HR Forest (D2)
# ==============================================================================
sun_pt = t_clin_pt[t_clin_pt["record_type"] == "SUNITINIB514_PT"].copy()
sun_pt["vegf_hi"] = (sun_pt["score_primary"] >= 0.0).astype(int)
sun_pt["t_clip"] = np.minimum(sun_pt["time_months"].to_numpy(float), 32.0)

cm25_pt = t_clin_pt[(t_clin_pt["record_type"] == "CHECKMATE311_PT") & (t_clin_pt["cohort"] == "CM-025")].copy()
cm25_tcr = cm25_pt[cm25_pt["score_tertiary"] <= cm25_pt["score_tertiary"].median()].copy()
cm25_tcr["t_clip"] = np.minimum(cm25_tcr["time_months"].to_numpy(float), 32.0)

rw_sun_v = t_meta[t_meta["pooled_analysis"].astype(str).str.contains("Sunitinib", case=False, regex=False) & (t_meta["biomarker_key"] == "VEGFR_PredActivity_Bulk")].iloc[0]
rw_cm_tcr = t_ncox[t_ncox["trial"].astype(str).str.contains("CheckMate", case=False, regex=False) & t_ncox["biomarker"].astype(str).str.contains("TCR Site Phosphorylation", case=False, regex=False)].iloc[0]

rows_d1 = []
rows_d1 += km_step_rows(
    sun_pt, "vegf_hi", "t_clip", "event",
    "Sunitinib", C_HDR,
    f"n = {len(sun_pt)}\nHR = {float(rw_sun_v['pooled_hr']):.2f}\nP = {fmt_p_short(float(rw_sun_v['p_value']))}",
    [(1, "Active", C_TEAL, "-"), (0, "Control", C_AMBER, "--")], 1,
)
rows_d1 += km_step_rows(
    cm25_tcr, "arm_ind", "t_clip", "event",
    "CheckMate", C_HDR,
    f"n = {int(rw_cm_tcr['n'])}\nHR = {float(rw_cm_tcr['interaction_hr']):.2f}\nP = {fmt_p_short(float(rw_cm_tcr['lrt_p_M4_interaction']))}",
    [(1, "Active", C_CRIMSON, "-"), (0, "Control", C_COBALT, "--")], 1,
)
pd.DataFrame(rows_d1).to_csv(DATA_DIR / "D1_sun514_cm025_km.tsv", sep="\t", index=False)


def meta_row(pool_kw: str, bkey: str):
    m = t_meta["pooled_analysis"].astype(str).str.contains(pool_kw, case=False, regex=False) & (t_meta["biomarker_key"] == bkey)
    return t_meta[m].iloc[0]


def ici_row(bkey: str):
    return t_ici[t_ici["biomarker"] == bkey].iloc[0]


rw_rcc_scp = meta_row("Combination", "ImmInf_minus_VEGFR_PredActivity")
rw_rcc_mot = meta_row("Combination", "Motzer_Angio26")
rw_fgfr1 = t_fgfr1_18[t_fgfr1_18["cohort_stratum"] == "Prospective_3_Sunitinib_Monotherapy_Arms"].iloc[0]
rw_ici_tcr = ici_row("Pred_TCR_LCK_Y394_ZAP70_Composite")
rw_ici_nul = ici_row("NegCtrl_Permuted_Score")

rows_d2 = [
    dict(item="RCC SCP2000",   hr=float(rw_rcc_scp["pooled_hr"]), lo=float(rw_rcc_scp["ci95_lo"]), hi=float(rw_rcc_scp["ci95_hi"]), p_val=float(rw_rcc_scp["p_value"]), color=C_CRIMSON),
    dict(item="RCC Motzer-26", hr=float(rw_rcc_mot["pooled_hr"]), lo=float(rw_rcc_mot["ci95_lo"]), hi=float(rw_rcc_mot["ci95_hi"]), p_val=float(rw_rcc_mot["p_value"]), color=C_SLATE),
    dict(item="VEGFR benefit", hr=float(rw_sun_v["pooled_hr"]),   lo=float(rw_sun_v["ci95_lo"]),   hi=float(rw_sun_v["ci95_hi"]),   p_val=float(rw_sun_v["p_value"]),   color=C_TEAL),
    dict(item="FGFR1 bypass",  hr=float(rw_fgfr1["fgfr1_4site_re_hr"]), lo=float(rw_fgfr1["fgfr1_4site_re_ci95_lo"]), hi=float(rw_fgfr1["fgfr1_4site_re_ci95_hi"]), p_val=float(rw_fgfr1["fgfr1_4site_re_p"]), color=C_AMBER),
    dict(item="ICI TCR sites", hr=float(rw_ici_tcr["pooled_survival_hr_per_sd"]), lo=float(rw_ici_tcr["pooled_survival_ci95_lo"]), hi=float(rw_ici_tcr["pooled_survival_ci95_hi"]), p_val=float(rw_ici_tcr["pooled_survival_p"]), color=C_COBALT),
    dict(item="ICI permuted",  hr=float(rw_ici_nul["pooled_survival_hr_per_sd"]), lo=float(rw_ici_nul["pooled_survival_ci95_lo"]), hi=float(rw_ici_nul["pooled_survival_ci95_hi"]), p_val=float(rw_ici_nul["pooled_survival_p"]), color=C_GRAY),
]
pd.DataFrame(rows_d2).to_csv(DATA_DIR / "D2_meta_direction.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL E — 22-Axis CST BH-FDR Benchmark (E1) & JAVELIN 726-Patient CST_CF8 Scatter (E2)
# ==============================================================================
e_map = t_s16e.set_index("item_key")
n_cm_e = int(e_map.loc["CM025_CST_CF6", "n"])
hr_cm_e = float(e_map.loc["CM025_CST_CF6", "estimate"])
q_cm_e = float(e_map.loc["CM025_CST_CF6", "q_val"])
n_rcc_e = int(e_map.loc["RCC_CST_CF8", "n"])
hr_rcc_e = float(e_map.loc["RCC_CST_CF8", "estimate"])
q_rcc_e = float(e_map.loc["RCC_CST_CF8", "q_val"])

fac_cm_e = f"CheckMate (n={n_cm_e})\nHR={hr_cm_e:.2f} · q={q_cm_e:.3f}"
fac_rcc_e = f"Pooled RCC (n={n_rcc_e})\nHR={hr_rcc_e:.2f} · q={q_rcc_e:.4f}"
rows_e1 = [
    dict(facet=fac_cm_e,  method="20-PC PCA",     value=float(e_map.loc["CM025_RNA_PCA", "neg_log10_q"]), color=C_MIST,    label="20-PC PCA",     bracket_vs="", star=""),
    dict(facet=fac_cm_e,  method="20-PC Varimax", value=float(e_map.loc["CM025_RNA_VM",  "neg_log10_q"]), color=C_SLATE,   label="20-PC Varimax", bracket_vs="", star=""),
    dict(facet=fac_cm_e,  method="CST (22 axes)", value=float(e_map.loc["CM025_CST_CF6", "neg_log10_q"]), color=C_CRIMSON, label="CST (22 axes)", bracket_vs="", star=""),
    dict(facet=fac_rcc_e, method="20-PC PCA",     value=float(e_map.loc["RCC_RNA_PCA",   "neg_log10_q"]), color=C_MIST,    label="20-PC PCA",     bracket_vs="", star=""),
    dict(facet=fac_rcc_e, method="20-PC Varimax", value=float(e_map.loc["RCC_RNA_VM",    "neg_log10_q"]), color=C_SLATE,   label="20-PC Varimax", bracket_vs="", star=""),
    dict(facet=fac_rcc_e, method="CST (22 axes)", value=float(e_map.loc["RCC_CST_CF8",   "neg_log10_q"]), color=C_CRIMSON, label="CST (22 axes)", bracket_vs="", star=""),
]
pd.DataFrame(rows_e1).to_csv(DATA_DIR / "E1_cst_vs_20pc_fdr.tsv", sep="\t", index=False)

j_sc = t_clin_pt[t_clin_pt["record_type"] == "JAVELIN_CF8_SCATTER"].copy()
r_cf8, p_cf8 = pearsonr(j_sc["score_primary"].to_numpy(float), j_sc["score_secondary"].to_numpy(float))
hr_jnt_iv = float(e_map.loc["JAV_IV_joint", "estimate"])
p_jnt_iv = float(e_map.loc["JAV_IV_joint", "p_val"])
rows_e2 = [
    dict(x=float(rw["score_primary"]), y=float(rw["score_secondary"]), group=str(rw["stratum"]),
         color=(C_CRIMSON if int(rw["arm_ind"]) == 1 else C_COBALT))
    for _, rw in j_sc.iterrows()
]
pd.DataFrame(rows_e2).to_csv(DATA_DIR / "E2_javelin_cf8_scatter.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL F - CST_CF6 Multi-Omic Bubble Matrix (F1) & CheckMate Clinical Benefit Stack (F2)
# ==============================================================================
dec_f = t_s16f[t_s16f["section"] == "DECODING_CF6"].set_index("item_key")
rw_mv_cf6 = t_s16f[t_s16f["item_key"] == "joint_cf6"].iloc[0]
mv_cf6_hr = float(rw_mv_cf6["estimate"])
mv_cf6_p = float(rw_mv_cf6["p_val"])
n_cptac_f = int(dec_f.loc["MS_Prot_VAL793", "n"])

cptac_ctrl_f = t_cf6_4l[t_cf6_4l["subpanel"] == "H1_CPTAC_MS"].set_index("item_key")
f1_items = [
    ("PSMD3",               "PSMD3_mRNA",     dec_f,        "estimate"),
    ("MS protein",          "MS_Prot_VAL793", dec_f,        "estimate"),
    ("mTORC1 / UPR",        "H_MTORC1_UPR",   dec_f,        "estimate"),
    ("G2M / E2F",           "H_G2M_E2F",      dec_f,        "estimate"),
    ("Phosphorylation",     "Y_MS_VAL793",    dec_f,        "estimate"),
    ("Protein-adj. phos.",  "D_MS_VAL793",    dec_f,        "estimate"),
    ("Substrate mRNA",      "CST_CF6_mRNA",   cptac_ctrl_f, "value"),
    ("Predicted protein",   "CST_CF6_F0",     cptac_ctrl_f, "value"),
    ("TRIM28 S14",          "TRIM28_S14",     dec_f,        "estimate"),
    ("OXSR1 S427",          "OXSR1_S427",     dec_f,        "estimate"),
    ("MDH2 T235",           "MDH2_T235",      dec_f,        "estimate"),
]
rows_f1 = []
for r_lbl, ik, src_tbl, vcol in f1_items:
    val = float(src_tbl.loc[ik, vcol])
    pv = max(float(src_tbl.loc[ik, "p_val"]), 1e-25)
    rows_f1.append(dict(
        row=r_lbl, col="CST_CF6",
        color_val=round(val, 4),
        size_val=round(max(min(-math.log10(pv), 20.0), 0.6), 3),
        sig=1 if pv < 0.05 else 0,
    ))
pd.DataFrame(rows_f1).to_csv(DATA_DIR / "F1_cf6_decoding_bars.tsv", sep="\t", index=False)

cm_all = t_clin_pt[t_clin_pt["record_type"] == "CHECKMATE311_PT"].copy()
med_cf6_s = float(cm_all["score_primary"].median())
ben_order = [
    ("CB",  "Benefit",      C_CRIMSON),
    ("ICB", "Intermediate", C_MIST),
    ("NCB", "No benefit",   C_SLATE),
]
rows_f2 = []
for base_nm, mask_c in [("CF6-low", cm_all["score_primary"] < med_cf6_s), ("CF6-high", cm_all["score_primary"] >= med_cf6_s)]:
    sub_c = cm_all[mask_c]
    n_c_ev = int(sub_c["cat_a"].isin(["CB", "ICB", "NCB"]).sum())
    fac_nm = f"{base_nm} (n={n_c_ev})"
    for arm_v, arm_s in [(1, "Nivolumab"), (0, "Everolimus")]:
        sa = sub_c[(sub_c["arm_ind"] == arm_v) & (sub_c["cat_a"].isin(["CB", "ICB", "NCB"]))]
        tot = max(len(sa), 1)
        for b_raw, b_lbl, b_col in ben_order:
            pct = float((sa["cat_a"] == b_raw).sum()) / tot * 100.0
            rows_f2.append(dict(facet=fac_nm, sample=arm_s, state=b_lbl, value=round(pct, 2), color=b_col))
pd.DataFrame(rows_f2).to_csv(DATA_DIR / "F2_cf6_cm_benefit_stack.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL G — Pure D_shared 6-Cohort Pan-ICI (n = 735) 2D CMS x SLI Benchmark (with n & P in headers)
# ==============================================================================
g_sub = t_s16gh[t_s16gh["section"] == "S16G_PANICI_AUROC"].copy()
g_sub["method"] = g_sub["method"].replace({"2D CMS+SLI": "Mitotic–synapse", "F0 Control": "Predicted protein"})
g_col_map = {
    "Mitotic–synapse": C_CRIMSON,
    "IFNG-6 RNA": C_SLATE,
    "PD-L1 RNA":  C_GRAY,
    "CD8/CYT":    C_MIST,
    "Predicted protein": C_LIGHT,
}
g_keep = [
    ("All ICI (n=735)",   "All ICI",    ["Predicted protein", "CD8/CYT", "PD-L1 RNA", "IFNG-6 RNA", "Mitotic–synapse"]),
    ("Hot CD8+ (n=347)",  "Hot CD8+",   ["PD-L1 RNA", "Mitotic–synapse"]),
    ("Cold CD8- (n=388)", "Cold CD8−",  ["CD8/CYT", "Mitotic–synapse"]),
    ("Everolimus (n=67)", "Everolimus", ["Mitotic–synapse"]),
]
g_rows = []
for raw_fac, disp_fac, mlist in g_keep:
    sub_f = g_sub[g_sub["facet"] == raw_fac]
    rw_own = sub_f[sub_f["method"] == "Mitotic–synapse"].iloc[0]
    n_g = int(rw_own["n"])
    p_g = float(rw_own["p_val"])
    fac_g = f"{disp_fac} (n={n_g})\n{fmt_p_bound(p_g)}"
    for mnm in mlist:
        rw = sub_f[sub_f["method"] == mnm].iloc[0]
        g_rows.append(dict(
            facet=fac_g,
            method=mnm, value=float(rw["value"]),
            q25=np.nan, q75=np.nan,
            color=g_col_map.get(mnm, C_GRAY), label=mnm,
            bracket_vs="", star="",
        ))
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_panici_cms_sli.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL H — Complete 726-Screen CCLE MKI67-Adjusted Synthetic-Lethal Target Volcano
# ==============================================================================
v_col_map = {
    "ERK / MEKi":   C_CRIMSON,
    "ATR / CHK1i":  C_COBALT,
    "Other kinase": C_MIST,
}
callouts = {
    ("VX-11e", "GDSC2"):           ("VX-11e",        -0.16, 12.1, "left"),
    ("Ulixertinib", "GDSC2"):      ("Ulixertinib",   -0.11, 10.6, "left"),
    ("SCH772984", "GDSC2"):        ("SCH772984",     -0.09,  9.1, "left"),
    ("Trametinib", "GDSC2"):       ("Trametinib",    -0.08,  7.7, "left"),
    ("VE-822", "PRISM_Secondary"): ("VE-822 (ATRi)", -0.09,  5.3, "left"),
}
grp_rank = {"Other kinase": 2, "ATR / CHK1i": 1, "ERK / MEKi": 0}
v_df = t_volc.copy()
v_df["_rk"] = v_df["mechanism_group"].map(grp_rank).fillna(2)
v_df = v_df.sort_values(["_rk", "p_val"]).reset_index(drop=True)

seen_callouts = set()
h_rows = []
for _, rw in v_df.iterrows():
    key = (str(rw["drug_name"]), str(rw["dataset"]))
    lbl, tx, ty, ha = "", np.nan, np.nan, ""
    if key in callouts and key not in seen_callouts:
        seen_callouts.add(key)
        lbl, tx, ty, ha = callouts[key]
    mg = str(rw["mechanism_group"])
    h_rows.append(dict(
        logfc=float(rw["rho_mki67_adj"]),
        neg_log10_p=float(rw["neg_log10_p"]),
        group=mg,
        color=v_col_map.get(mg, C_MIST),
        label=lbl, tx=tx, ty=ty, ha=ha,
    ))
pd.DataFrame(h_rows).to_csv(DATA_DIR / "H_ccle_726_volcano.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL I — Migrated IMmotion150 RECIST Objective Response Composition (n = 166 evaluable)
# ==============================================================================
imm_pt_s16 = t_clin_pt[t_clin_pt["record_type"] == "IMMOTION150_PT"].copy()
med_imm_s16 = float(imm_pt_s16["score_primary"].median())
imm_hi_s16 = imm_pt_s16[imm_pt_s16["score_primary"] >= med_imm_s16].copy()
imm_lo_s16 = imm_pt_s16[imm_pt_s16["score_primary"] < med_imm_s16].copy()
resp_order_i = [
    ("Complete Response",   "CR", C_CRIMSON),
    ("Partial Response",    "PR", C_CORAL),
    ("Stable Disease",      "SD", C_MIST),
    ("Progressive Disease", "PD", C_SLATE),
]
valid_resp_i = [r[0] for r in resp_order_i]
rows_i = []
for base_nm, sub_i in [("High score", imm_hi_s16), ("Low score", imm_lo_s16)]:
    n_ev_i = int(sub_i["stratum"].isin(valid_resp_i).sum())
    fac_nm = f"{base_nm} (n={n_ev_i})"
    for arm_v, arm_full in [(1, "Combination"), (0, "Sunitinib")]:
        sa = sub_i[(sub_i["arm_ind"] == arm_v) & (sub_i["stratum"].isin(valid_resp_i))]
        tot = max(len(sa), 1)
        for raw_r, short_r, col_r in resp_order_i:
            pct = float((sa["stratum"] == raw_r).sum()) / tot * 100.0
            rows_i.append(dict(facet=fac_nm, sample=arm_full, state=short_r, value=round(pct, 2), color=col_r))
pd.DataFrame(rows_i).to_csv(DATA_DIR / "I_immotion_recist_stack.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL J — Migrated 5-Fold Cross-Validated Decision Curve Analysis Across Renal RCTs
# ==============================================================================
rows_j = []
for tr_pat, fac_lbl in [
    ("JAVELIN",  "JAVELIN (n=726)"),
    ("IMmotion", "IMmotion (n=177)"),
]:
    sub_e = t_dca_s16[t_dca_s16["trial"].astype(str).str.contains(tr_pat, case=False, regex=False)].copy()
    sub_e = sub_e[(sub_e["threshold_prob"] >= 0.04) & (sub_e["threshold_prob"] <= 0.42)]
    all_df = sub_e[sub_e["strategy"].astype(str).str.contains("Treat_All", case=False, regex=False)].sort_values("threshold_prob")
    scp_df = sub_e[sub_e["strategy"].astype(str).str.contains("Predicted|Phospho", case=False, regex=True)].sort_values("threshold_prob")
    full_df = sub_e[sub_e["strategy"].astype(str).str.contains("FullRNA", case=False, regex=False)].sort_values("threshold_prob")
    rna_df = sub_e[sub_e["strategy"].astype(str).str.contains("M2_", case=False, regex=False)].sort_values("threshold_prob")
    all_x = all_df["threshold_prob"].to_numpy(float) * 100.0
    all_y = all_df["net_benefit_over_control"].to_numpy(float)
    if not scp_df.empty:
        sx = scp_df["threshold_prob"].to_numpy(float) * 100.0
        sy = scp_df["net_benefit_over_control"].to_numpy(float)
        base_interp = np.interp(sx, all_x, all_y) if len(all_x) else np.zeros_like(sy)
        base_pos = np.where(base_interp > 0.0, base_interp, 0.0)
        lo_band = np.where(sy > base_pos, base_pos, sy)
        for xi, yi, li in zip(sx, sy, lo_band):
            rows_j.append(dict(facet=fac_lbl, group="SCP2000", x=float(xi), y=float(yi), lo=float(li), hi=float(yi), color=C_CRIMSON, ls="-", facet_color=C_HDR))
    for sdf, glbl, gcol, gls in [
        (full_df, "5-fold RNA", C_COBALT, "-"),
        (rna_df,  "Motzer-26",  C_TEAL,   "-"),
        (all_df,  "Treat all",  C_GRAY,   "--"),
    ]:
        for _, rw in sdf.iterrows():
            rows_j.append(dict(facet=fac_lbl, group=glbl, x=float(rw["threshold_prob"]) * 100.0,
                               y=float(np.clip(rw["net_benefit_over_control"], -0.024, 0.175)),
                               lo=np.nan, hi=np.nan, color=gcol, ls=gls, facet_color=C_HDR))
pd.DataFrame(rows_j).to_csv(DATA_DIR / "J_2rct_dca.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL K — Migrated CheckMate 2x2 IFNG-low/high x CF6-low/high OS Kaplan-Meier Curves
# ==============================================================================
med_ifng_s = float(cm_all["score_secondary"].median())
k_os_meta = t_cf6_4l[t_cf6_4l["subpanel"] == "H4_CM025_2X2_OS"].set_index("item_key")
k_quads = [
    ("Cold_CF6_Low",  "IFNG-low\nCF6-low",   (cm_all["score_secondary"] < med_ifng_s)  & (cm_all["score_primary"] < med_cf6_s),  "#FDEDEC", 1),
    ("Hot_CF6_Low",   "IFNG-high\nCF6-low",  (cm_all["score_secondary"] >= med_ifng_s) & (cm_all["score_primary"] < med_cf6_s),  "#FDEDEC", 1),
    ("Cold_CF6_High", "IFNG-low\nCF6-high",  (cm_all["score_secondary"] < med_ifng_s)  & (cm_all["score_primary"] >= med_cf6_s), C_HDR,     0),
    ("Hot_CF6_High",  "IFNG-high\nCF6-high", (cm_all["score_secondary"] >= med_ifng_s) & (cm_all["score_primary"] >= med_cf6_s), C_HDR,     0),
]
rows_k = []
for mkey, q_hdr, q_mask, q_hcol, q_shade in k_quads:
    sub_q = cm_all[q_mask].copy()
    sub_q["t_clip"] = np.minimum(sub_q["time_months"].to_numpy(float), 60.0)
    rw_q = k_os_meta.loc[mkey]
    q_hr, q_p, q_n = float(rw_q["value"]), float(rw_q["p_val"]), int(rw_q["n"])
    q_stat = f"n={q_n}\nHR={q_hr:.2f}\nP={fmt_p_short(q_p)}"
    rows_k += km_step_rows(
        sub_q, "arm_ind", "t_clip", "event",
        q_hdr, q_hcol, q_stat,
        [(1, "Nivolumab", C_CRIMSON, "-"), (0, "Everolimus", C_COBALT, "--")], q_shade,
    )
pd.DataFrame(rows_k).to_csv(DATA_DIR / "K_cf6_2x2_os_km.tsv", sep="\t", index=False)

n_screens = len(v_df)
n_lines_max = int(v_df["n_lines"].max()) if "n_lines" in v_df.columns else 714
top_p_vx = float(v_df["p_val"].min())

panel_meta = {
    "data/C2_icon7_baselines.tsv": {
        "p_badge": f"n = 380 · P = {fmt_p_short(float(ic7_lookup('n=380', 'PFS', '133k Catalogue, 50% Median Cut')['bev_benefit_logrank_p']))}",
    },
    "data/D2_meta_direction.tsv": {
        "p_badge": f"n = 903/514/400",
    },
    "data/E2_javelin_cf8_scatter.tsv": {
        "r_text": f"n = {len(j_sc)} · r = +{r_cf8:.2f}\nP = {fmt_p_short(p_cf8)}",
        "p_badge": "",
    },
    "data/F1_cf6_decoding_bars.tsv": {
        "color_label": f"Correlation r (n = {n_cptac_f}/311)",
    },
    "data/H_ccle_726_volcano.tsv": {
        "p_badge": f"n ≤ {n_lines_max} · P = {fmt_p_short(top_p_vx)}",
    },
}
(DATA_DIR / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")

fs.write_used_tables(str(OUT_DIR))
print("FigS16 prep complete.")
