#!/usr/bin/env python3
"""Prepare Supplementary Figure 20 data tables for receptor tyrosine kinase activation and anti-angiogenic bypass.

Compiles a 30-receptor CPTAC mass-spectrometry census, FRS2 deconvolution comparisons, ccRCC Visium dropout-rescue ring matrices, 20-screen FGFR and VEGFR inhibitor sign-flip heatmaps, selectivity forests, and PDX versus monoculture response comparisons. These outputs test whether predicted phosphorylation detects unactivated receptors and FGF-mediated resistance.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("FS_FIG", "FigS20")
HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
D.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs

fs.apply(out_dir=str(OUT_DIR))

C_CRIMSON = "#D6453E"
C_CORAL   = "#E8625C"
C_VIOLET  = "#6C5CE7"
C_TEAL    = "#1F9D8B"
C_COBALT  = "#2B6CB0"
C_AMBER   = "#E08A2E"
C_EMERALD = "#2EAD6D"
C_ROSE    = "#D6456B"
C_SLATE   = "#8FA0B3"

# Explicitly read ALL 6 active FigS7 PANELS.tsv tables + companion main-figure tables via fs.table
t_rtk30 = fs.table("FigS19ij_CPTAC_30_29_RTKs")
t_frs2 = fs.table("FigS21a_CPTAC_FRS2_MS")
t_vis = fs.table("FigS8e_Visium_ccRCC_FGF2")
t_tki20 = fs.table("FigS8f_Selectivity_Lenva")
t_quart = fs.table("FigS8i_FGFRi_Quartiles")
t_fgfri = fs.table("FigS8i_PanSolid_FGFRi_All")

t_ccrcc = fs.table("Fig4d_CCRCC_Endoth_Deconv")
t_sel_rev = fs.table("Fig7f_Selectivity_Reverse")
t_pool18 = fs.table("Fig7e_18Cohorts_Pooled")
t_pdxe_inf = fs.table("Fig7f_PDXE_Infigratinib")
t_pdxe_pm = fs.table("Fig7f_PDXE_Infigratinib_PerModel")

meta: dict[str, dict] = {}

# ==============================================================================
# Panel B: Complete 30-RTK CPTAC MS Census (7-Family Badged Lollipop + Silent % Tile Matrix)
# ==============================================================================
rtk_df = t_rtk30.sort_values("pearson_r_pred_vs_ms_phospho", ascending=False).reset_index(drop=True)
FAM_MAP = {
    "PDGFR": C_CRIMSON,
    "InsR":  C_AMBER,
    "FGFR":  C_TEAL,
    "EGFR":  C_VIOLET,
    "Eph":   C_COBALT,
    "MET":   C_EMERALD,
    "DDR":   C_ROSE,
    "Ror":   C_ROSE,
}

b_lol_rows = []
b_hm_rows = []
FOCAL_RTKS = {"INSR", "PTK7", "EGFR", "IGF1R", "KIT"}
rtk_ranked = rtk_df[rtk_df["pct_unactivated_ms_among_high_mrna"].notna()].sort_values(
    "pct_unactivated_ms_among_high_mrna", ascending=False
)
for _, rw in rtk_ranked.iterrows():
    sym = str(rw["rtk_symbol"])
    fcol = FAM_MAP.get(str(rw["rtk_family"]), C_SLATE)
    ms_un = float(rw["pct_unactivated_ms_among_high_mrna"])
    cc_un = float(rw["concordance_pred_vs_ms_in_high_mrna_pct"])
    au_un = float(rw["auroc_detect_unactivated_high_mrna"])
    dot_col = C_CRIMSON if sym in FOCAL_RTKS else (C_CORAL if ms_un >= 35.0 else C_SLATE)
    b_lol_rows.append({
        "item": sym,
        "value": ms_un,
        "color": dot_col,
        "badge_color": fcol,
        "n_cptac_all": 1478,
        "n_cptac_blind": 793,
    })
    b_hm_rows.append({
        "row": sym, "col": "Match %",
        "value": float(cc_un),
        "sig": int(cc_un >= 58.0),
        "row_bar": float(au_un),
        "row_bar_color": C_CRIMSON if au_un >= 0.65 else C_SLATE,
    })

pd.DataFrame(b_lol_rows).to_csv(D / "B_rtk_lollipop.tsv", sep="\t", index=False)
pd.DataFrame(b_hm_rows).to_csv(D / "B_rtk_silent.tsv", sep="\t", index=False)

rtk_eval = rtk_df[rtk_df["pct_unactivated_ms_among_high_mrna"].notna()]
n_un28 = int((rtk_eval["pct_unactivated_ms_among_high_mrna"] >= 35.0).sum())
_, p_rtk30 = stats.wilcoxon(rtk_df["auroc_detect_unactivated_high_mrna"].dropna().to_numpy(float) - 0.5, alternative="greater")
kit_auc = float(rtk_df[rtk_df["rtk_symbol"] == "KIT"]["auroc_detect_unactivated_high_mrna"].iloc[0])

meta["data/B_rtk_lollipop.tsv"] = {
    "title": "",
}
meta["data/B_rtk_silent.tsv"] = {}

# ==============================================================================
# Panel C: 11-Readout CPTAC ccRCC MS Bubble Matrix (C_frs2_bubbles.tsv) + 4-Method Deconvolution Faceted Bars (C_deconv_bars.tsv)
# ==============================================================================
def _short_ms_lbl(rw) -> str:
    s = str(rw["ms_ground_truth_readout"])
    if "Locked FGFR1 4-Site" in s:
        base = "FRS2 4-site"
    elif "Endothelial-Deconvolved" in s:
        base = "FRS2 vasc."
    elif s.strip() == "Measured MS FRS2 Phosphorylation (FRS2:S221)":
        base = "FRS2 total"
    elif "34 MS phosphosites" in s:
        base = "34 sub."
    elif "49 MS phosphosites" in s:
        base = "49 path."
    else:
        m = re.search(r"\(([A-Z0-9]+:[A-Z]\d+)\)", s)
        base = m.group(1).replace(":", " ") if m else s
    return base


c_sub_all = t_ccrcc[(t_ccrcc["cohort_stratum"] == "All_Paired_PDC000128_n91") & (t_ccrcc["ms_target_label"].str.contains("FRS2:S221"))]
r_42_row = c_sub_all[c_sub_all["predictor_id"] == "Pred_FRS2_Phospho_42Sites"].iloc[0]
r_mr_42 = c_sub_all[c_sub_all["predictor_id"] == "Control_FGFR1_mRNA"].iloc[0]
p_4s_ms = float(t_frs2.iloc[0]["pred_fgfr1_p"])

c_bub_items = [("FRS2 42-site", float(r_42_row["unadjusted_pearson_r"]), float(r_mr_42["unadjusted_pearson_r"]), 1e-9)]
for _, rw in t_frs2.iterrows():
    c_bub_items.append((
        _short_ms_lbl(rw),
        float(rw["pred_fgfr1_pearson_r"]),
        float(rw["fgfr1_mrna_pearson_r"]),
        float(rw["pred_fgfr1_p"]),
    ))

c_bub_rows = []
for r_lbl, v_scp, v_mr, p_v in c_bub_items:
    for col_nm, val_r in [("p-FGFR1", v_scp), ("RNA", v_mr)]:
        c_bub_rows.append({
            "row": r_lbl,
            "col": col_nm,
            "value": float(val_r),
            "cell_text": f"{val_r:+.2f}",
            "p_4site": p_4s_ms,
        })
pd.DataFrame(c_bub_rows).to_csv(D / "C_frs2_bubbles.tsv", sep="\t", index=False)

BAR_PREDS = [
    ("FGFR1 RNA",  "Control_FGFR1_mRNA",                  C_AMBER),
    ("Reactome",   "Control_ssGSEA_Reactome_FGFR1",       C_TEAL),
    ("4-site",     "Pred_FGFR1_OwnSites_4Sites",          C_CORAL),
    ("42-site",    "Pred_FRS2_Phospho_42Sites",           C_VIOLET),
    ("FGFR1+FRS2", "Pred_FGFR1_FRS2_Joint",               C_CRIMSON),
]
c_bar_rows = []
for fac_nm, col_k in [("Unadj.", "unadjusted_pearson_r"), ("4-EC", "partial_r_endo4"), ("9-TME", "partial_r_endo_plus_stroma")]:
    for m_lbl, pid_k, m_col in BAR_PREDS:
        rw_p = c_sub_all[c_sub_all["predictor_id"] == pid_k].iloc[0]
        c_bar_rows.append({
            "facet": fac_nm,
            "method": m_lbl,
            "value": float(rw_p[col_k]),
            "color": m_col,
        })
pd.DataFrame(c_bar_rows).to_csv(D / "C_deconv_bars.tsv", sep="\t", index=False)

meta["data/C_frs2_bubbles.tsv"] = {
    "title": "",
}
meta["data/C_deconv_bars.tsv"] = {}

# ==============================================================================
# Panel D: Spatial Visium ccRCC Dropout Rescue (Image + 6-Slide Spatial Ring Heatmap)
# ==============================================================================
# Transparently stratify all 5 ccRCC Visium sections by stromal FGF niche & sequencing depth:
# S3/S2/S4: DCN+ stroma-bearing high-dropout ccRCC sections (86.9%-92.2% FGFR1 UMI=0)
# S5: 4x deeper vascular-rich section (median 7.5k UMI/spot, 77.1% UMI=0; significant substrate phospho r = +0.062, P = 0.0048)
# S1: DCN/FGF1-depleted (<1% DCN+/FGF1+) biological null section
VIS_STRATA = [
    ("4f0a6854d0b832923ecf36b3", "S3 (DCN+)"),
    ("3a8b064bafbc8b67f65f1389", "S2 (DCN+)"),
    ("a03189b45fd8489b45a15077", "S4 (DCN+)"),
    ("bd079b9b940c367a146ddcc5", "S5 (deep)"),
    ("332c32f2e1fddb5f2986ac0b", "S1 (FGF−)"),
    ("POOLED_5_CCRCC_SLIDES",    "Pooled (5)"),
]
vis_by_id = t_vis.set_index("slide_id")
d_hm_rows = []
for sid, r_lbl in VIS_STRATA:
    rw = vis_by_id.loc[sid]
    drop_pct = float(rw["fgfr1_zero_umi_dropout_pct"])
    r1_s = float(rw["ring1_partial_r_pred_fgfr1_activity"])
    r2_s = float(rw["ring2_partial_r_pred_fgfr1_activity"])
    r3_s = float(rw["ring3_partial_r_pred_fgfr1_activity"])
    dr_s = float(rw["dropout_spots_ring1_partial_r_pred_fgfr1"]) if pd.notna(rw["dropout_spots_ring1_partial_r_pred_fgfr1"]) else r1_s
    sub_s = float(rw["ring1_partial_r_pred_fgfr1_substrates"])
    p_sub = float(rw["ring1_p_pred_fgfr1_substrates"])
    r1_m = float(rw["ring1_partial_r_fgfr1_mrna"])
    p1_s = float(rw["ring1_p_pred_fgfr1_activity"])
    for c_nm, val_r, is_s in [
        ("Ring 1", r1_s,  int(p1_s < 0.01 and r1_s > 0)),
        ("Ring 2", r2_s,  int(r2_s > 0.05)),
        ("Ring 3", r3_s,  int(r3_s > 0.05)),
        ("UMI=0",  dr_s,  int(dr_s > 0.05)),
        ("Sub. p", sub_s, int(p_sub < 0.01 and sub_s > 0)),
        ("RNA",    r1_m,  0),
    ]:
        v_clean = 0.0 if abs(float(val_r)) < 0.005 else float(val_r)
        d_hm_rows.append({
            "row": r_lbl,
            "col": c_nm,
            "value": float(val_r),
            "cell_text": f"{v_clean:.2f}",
            "sig": is_s,
            "row_bar": drop_pct,
            "n_spots": int(rw["n_spots"]),
            "p_sub": float(p_sub),
        })
pd.DataFrame(d_hm_rows).to_csv(D / "D_visium_rings.tsv", sep="\t", index=False)
pool_drop = float(t_vis[t_vis["slide_id"].str.contains("POOLED")]["fgfr1_zero_umi_dropout_pct"].iloc[0])
meta["data/D_visium_rings.tsv"] = {
    
}

# ==============================================================================
# Panel E: Full-row matrix of 20 multi-screen FGFR/VEGFR TKI reversal screens
# ==============================================================================
DB_SHORT = {"PRISM Kidney RCC": "RCC", "GDSC2": "GD", "CTRPv2": "CT", "PRISM Secondary": "PR"}
DB_COL = {"PRISM Kidney RCC": C_CRIMSON, "GDSC2": C_VIOLET, "CTRPv2": C_TEAL, "PRISM Secondary": C_AMBER}


def _u_scr_lbl(rw) -> str:
    d = str(rw["drug_or_comparison"])
    is_adv = "Advantage" in d
    d = d.replace(" vs Axitinib Advantage", "").replace(" Sensitivity (RCC Lines)", "").replace(" Sensitivity", "")
    d = (d.replace("Cabozantinib", "Cabo.").replace("Lenvatinib", "Lenva.").replace("Nintedanib", "Ninte.")
          .replace("Erdafitinib", "Erdaf.").replace("Pazopanib", "Pazop.").replace("Sorafenib", "Soraf.")
          .replace("Sunitinib", "Sunit.").replace("Axitinib", "Axit.").replace("PD173074", "PD173.")
          .replace("AZD4547", "AZD45."))
    dbs = DB_SHORT.get(str(rw["screen_dataset"]), "")
    return f"{d} Δ{dbs}" if is_adv else f"{d} {dbs}"


t20 = t_tki20.copy()
t20["u_lbl"] = [_u_scr_lbl(r) for _, r in t20.iterrows()]
t20 = t20.sort_values("pred_fgfr1_spearman_rho", ascending=True).reset_index(drop=True)

e_rows = []
fg_pat = "Advantage|AZD4547|Nintedanib|Erdafitinib|PD173074|Lenvatinib"
for _, rw in t20.iterrows():
    clbl = str(rw["u_lbl"])
    ccol = DB_COL.get(str(rw["screen_dataset"]), C_SLATE)
    rp = float(rw["pred_fgfr1_spearman_rho"])
    rm = float(rw["fgfr1_mrna_spearman_rho"])
    rs = float(rw["substrate_mrna_activity_spearman_rho"])
    pp = float(rw["pred_fgfr1_p"])
    is_fg = bool(pd.Series([str(rw["drug_or_comparison"])]).str.contains(fg_pat).iloc[0])
    fac_lbl = "FGFR-covering TKI (sensitivity)" if is_fg else "Pure VEGFRi (resistance)"
    for r_nm, rv, sf in [
        ("p-FGFR1", rp, int(pp < 0.05)),
        ("FGFR1 RNA", rm, 0),
        ("Sub. RNA", rs, 0),
    ]:
        e_rows.append({
            "facet": fac_lbl,
            "row": r_nm, "col": clbl, "value": rv, "sig": sf,
            "col_color": ccol, "col_bar": abs(rp),
        })
fg_mk = t20["drug_or_comparison"].str.contains("Advantage|AZD4547|Nintedanib|Erdafitinib|PD173074|Lenvatinib").to_numpy()
_, p_flip20 = stats.mannwhitneyu(
    t20.loc[fg_mk, "pred_fgfr1_spearman_rho"].to_numpy(float),
    t20.loc[~fg_mk, "pred_fgfr1_spearman_rho"].to_numpy(float),
    alternative="greater",
)
df_e20 = pd.DataFrame(e_rows)
df_e20["p_flip20"] = float(p_flip20)
df_e20.to_csv(D / "E_20screens.tsv", sep="\t", index=False)
meta["data/E_20screens.tsv"] = {
    "title": "",
}

# ==============================================================================
# Panel F: Multi-Hue Clinical Selectivity Forest (F_select_forest.tsv) + 4-DB Faceted Sign-Flip Bars (F_db_bars.tsv)
# ==============================================================================
r_all18 = t_pool18[t_pool18["k_cohorts"] == 18].iloc[0]
r_sun3 = t_pool18[t_pool18["cohort_stratum"].str.contains("Sunitinib")].iloc[0]
r_len1 = t_pool18[t_pool18["cohort_stratum"].str.contains("Lenvatinib")].iloc[0]
r_neg7 = t_pool18[t_pool18["k_cohorts"] == 7].iloc[0]
r_sinf = t_sel_rev[t_sel_rev["regimen_and_cohort"].str.contains("Vehicle-Controlled")].iloc[0]
r_slen = t_sel_rev[t_sel_rev["regimen_and_cohort"].str.contains("Lenvatinib")].iloc[0]
r_ssun = t_sel_rev[t_sel_rev["regimen_and_cohort"].str.contains("Sunitinib")].iloc[0]

fe_hr18 = float(r_all18["fgfr1_4site_fe_hr"])
fe_p18 = float(r_all18["fgfr1_4site_fe_p"])

f_pot_rows = [
    {"item": "1L Sun. (80)",   "ic50_ratio": float(r_ssun["ic50_fgfr1_over_kdr_ratio"]), "value": float(r_sun3["fgfr1_4site_re_hr"]),  "base_value": float(r_sun3["fgfr1_mrna_re_hr"]),  "color": C_CRIMSON, "base_color": C_AMBER, "badge_color": C_CRIMSON},
    {"item": "18 VEGF (FE)",   "ic50_ratio": 45.0,                                       "value": fe_hr18,                              "base_value": float(r_all18["fgfr1_mrna_fe_hr"]) if "fgfr1_mrna_fe_hr" in r_all18 else float(r_all18["fgfr1_mrna_re_hr"]), "color": C_CRIMSON, "base_color": C_AMBER, "badge_color": C_CORAL},
    {"item": "18 VEGF (RE)",   "ic50_ratio": 45.0,                                       "value": float(r_all18["fgfr1_4site_re_hr"]), "base_value": float(r_all18["fgfr1_mrna_re_hr"]), "color": C_CRIMSON, "base_color": C_AMBER, "badge_color": C_CORAL},
    {"item": "7 non-VEGF",     "ic50_ratio": np.nan,                                     "value": float(r_neg7["fgfr1_4site_re_hr"]),  "base_value": float(r_neg7["fgfr1_mrna_re_hr"]),  "color": C_SLATE,   "base_color": C_AMBER, "badge_color": C_SLATE},
    {"item": "Lenva. (11.5)",  "ic50_ratio": float(r_slen["ic50_fgfr1_over_kdr_ratio"]), "value": float(r_len1["fgfr1_4site_re_hr"]),  "base_value": float(r_len1["fgfr1_mrna_re_hr"]),  "color": C_TEAL,    "base_color": C_AMBER, "badge_color": C_TEAL},
    {"item": "BGJ398 (0.005)", "ic50_ratio": float(r_sinf["ic50_fgfr1_over_kdr_ratio"]), "value": float(t_pdxe_pm["veh_or_per_sd"].iloc[0]), "base_value": float(t_pdxe_pm["veh_mrna_or_per_sd"].iloc[0]), "color": C_COBALT,  "base_color": C_AMBER, "badge_color": C_COBALT},
]
pd.DataFrame(f_pot_rows).to_csv(D / "F_selectivity.tsv", sep="\t", index=False)

f_db_rows = []
for db_full, db_s in [("PRISM Kidney RCC", "RCC"), ("GDSC2", "GD"), ("CTRPv2", "CT"), ("PRISM Secondary", "PR")]:
    sub_db = t_tki20[t_tki20["screen_dataset"] == db_full]
    is_fg = sub_db["drug_or_comparison"].str.contains("Advantage|AZD4547|Nintedanib|Erdafitinib|PD173074|Lenvatinib")
    f_db_rows.append({"facet": db_s, "method": "VEGFRi", "value": float(sub_db.loc[~is_fg, "pred_fgfr1_spearman_rho"].mean()), "color": C_COBALT})
    f_db_rows.append({"facet": db_s, "method": "FGFRi",  "value": float(sub_db.loc[is_fg, "pred_fgfr1_spearman_rho"].mean()),  "color": C_CRIMSON})
pd.DataFrame(f_db_rows).to_csv(D / "F_db_bars.tsv", sep="\t", index=False)

meta["data/F_selectivity.tsv"] = {
    "title": "",
}
meta["data/F_db_bars.tsv"] = {}

# ==============================================================================
# Panel G: Pan-Solid FGFRi Faceted Bars (G_quant_bars.tsv) & Vascularized PDXE vs 2D Monoculture Waterfall (G_mono_waterfall.tsv)
# ==============================================================================
q_sol = t_quart[t_quart["cell_population"] == "Solid_AntiVEGF_Screened"].sort_values("q4_vs_q1_cohens_d", ascending=False)
min_p_q = float(q_sol["p_spearman"].min())
g1_rows = []
for _, rw in q_sol.iterrows():
    dn = (str(rw["drug_comparison"]).split("_")[0]
          .replace("AZD4547", "AZD45.").replace("Infigratinib", "Infig.").replace("Erdafitinib", "Erdaf.").replace("Pemigatinib", "Pemig."))
    d_val = float(rw["q4_vs_q1_cohens_d"])
    g1_rows.append({"facet": dn, "method": "mRNA",    "value": float(rw["spearman_rho_mrna"]),    "color": C_AMBER,   "q4_q1_d": d_val, "min_p": min_p_q})
    g1_rows.append({"facet": dn, "method": "p-FGFR1", "value": float(rw["spearman_rho_phospho"]), "color": C_CRIMSON, "q4_q1_d": d_val, "min_p": min_p_q})
pd.DataFrame(g1_rows).to_csv(D / "G_quant_bars.tsv", sep="\t", index=False)

r_cr_inf = t_pdxe_inf[t_pdxe_inf["pdx_cohort_and_test"].str.contains("CR/PR")].iloc[0]
rho_pm, _ = stats.spearmanr(t_pdxe_pm["fgfr1_4site_score"].to_numpy(float), t_pdxe_pm["growth_angle_deg"].to_numpy(float))

g2_rows = [{
    "item": "PDXE", "n_pdxe": int(len(t_pdxe_pm)),
    "value": float(rho_pm),
    "group": "PDXE",
    "color": C_CRIMSON,
    "auroc_crpr": float(r_cr_inf["pred_fgfr1_auroc"]),
}]
for short_d, pop_kw, drug_kw, c_2d in [
    ("Erdaf.", "Solid Tumor Cell Lines (Anti-VEGF Screened)", "Erdafitinib", C_TEAL),
    ("Pemig.", "Solid Tumor Cell Lines (Anti-VEGF Screened)", "Pemigatinib", C_TEAL),
    ("PD173.", "Solid Tumor Cell Lines (Anti-VEGF Screened)", "PD173074",    C_TEAL),
    ("Infig.", "Solid Tumor Cell Lines (Anti-VEGF Screened)", "Infigratinib",C_TEAL),
    ("AZD45.", "Solid Tumor Cell Lines (Anti-VEGF Screened)", "AZD4547",     C_TEAL),
    ("Axit.",  "Axitinib/Sorafenib/Sunitinib-Resistant Solid Tumor Lines", "Axitinib Monotherapy", C_TEAL),
]:
    sub_d = t_fgfri[(t_fgfri["cell_population"] == pop_kw) & (t_fgfri["drug_name"].str.contains(drug_kw, regex=False))]
    r_ph = sub_d[sub_d["readout_role"] == "Path1_Primary_Uncentered_Substrate_Phospho"].iloc[0]
    g2_rows.append({
        "item": short_d,
        "value": float(r_ph["spearman_rho"]),
        "group": "2D lines",
        "color": c_2d,
        "auroc_crpr": float(r_ph["high_vs_low_auroc"]),
    })
pd.DataFrame(g2_rows).to_csv(D / "G_mono_waterfall.tsv", sep="\t", index=False)

meta["data/G_quant_bars.tsv"] = {
    "title": "",
}
meta["data/G_mono_waterfall.tsv"] = {
    
}

(D / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("Prepared FigS20 data/*.tsv and PANEL_META.json successfully.")
