#!/usr/bin/env python3
"""Prepare Supplementary Figure 18 data tables for receptor signaling decoupling in breast cancer and wild-type EGFR.

Formats proteomic and RPPA correlation bars, pure malignant epithelial state comparisons, hormone-receptor-positive Ganitumab survival forests, Visium spatial correlations, ten PDX regimen summaries, 20 anti-IGF1R cell-line screens, and EGFR-wild-type CRISPR or ligand volcanoes. These outputs evaluate post-transcriptional receptor activation beyond transcript abundance.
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
from scipy import stats

os.environ.setdefault("FS_FIG", "FigS18")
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

C_CRIMSON = "#D6453E"
C_CORAL   = "#E8625C"
C_VIOLET  = "#6C5CE7"
C_TEAL    = "#1F9D8B"
C_COBALT  = "#2B6CB0"
C_AMBER   = "#E08A2E"
C_EMERALD = "#2EAD6D"
C_ROSE    = "#D6456B"
C_SLATE   = "#8FA0B3"

# Explicitly read ALL 13 active FigS19 tables + 2 registered I-SPY2 per-patient tables for pure HR+ de-confounding
t_brca = fs.table("FigS19abc_CPTAC_TCGA_BRCA")
t_ispy = fs.table("FigS19d_ISPY2_Ganitumab")
t_rppa3 = fs.table("FigS19e_ISPY2_3Way_RPPA")
t_quad = fs.table("FigS19e_ISPY2_Quadrants")
t_ccle20 = fs.table("FigS19f_20_CellLine_Screens")
t_pdx10 = fs.table("FigS19g_10_PDXE_InVivo")
t_sc744 = fs.table("FigS19h_Breast_744_Full")
t_sc8 = fs.table("FigS19h_Breast_744_scRNA")
t_vis11 = fs.table("FigS19h_Visium_11Slides")
t_crispr = fs.table("FigS19_EGFR_WT_CRISPR_Chain")
t_potency = fs.table("FigS19_EGFR_WT_DrugPotency")
t_ligand = fs.table("FigS19_EGFR_WT_LigandEnrichment")
t_egfr_rppa = fs.table("FigS19_EGFR_WT_RPPA_Validation")

t7a_pt = fs.table("Fig7a_ISPY2_Ganitumab_PerPatient")
t6g_ispy = fs.table("Fig6g_ISPY2_987_PerPatient")

meta: dict[str, dict] = {}

# ==============================================================================
# Panel B: 6 CPTAC/LCM-RPPA Ground-Truth Faceted Bars (B_brca_bars.tsv) + 8-Lineage Bubble Matrix (B_sc8_bubbles.tsv)
# ==============================================================================
BRCA_IDXS = [("BRCA\nMS", 0), ("Blind\nMS", 2), ("I-SPY2\n(735)", 4), ("I-SPY2\n(221)", 5)]
min_p_brca = float(t_brca["p_v2_vs_measured"].min())
b_ms_rows = []
for lbl_b, r_i in BRCA_IDXS:
    rw = t_brca.iloc[r_i]
    b_ms_rows.append({"facet": lbl_b, "method": "mRNA",    "value": float(rw["pearson_r_igf1r_mrna_vs_measured_signaling"]), "color": C_AMBER,   "min_p": min_p_brca})
    b_ms_rows.append({"facet": lbl_b, "method": "p-IGF1R", "value": float(rw["pearson_r_v2_pred_vs_measured_signaling"]),    "color": C_CRIMSON, "min_p": min_p_brca})
pd.DataFrame(b_ms_rows).to_csv(D / "B_brca_bars.tsv", sep="\t", index=False)

# Pure malignant tumor epithelium strictly de-confounded of all 609 immune/CAF/endothelial TME states (n = 135: 68 ER+ luminal vs 67 ER- basal)
epi_sc8 = t_sc8[t_sc8["cell_state_category"].astype(str).str.contains("Epithelial")].copy()
er_row = epi_sc8[epi_sc8["cell_state_category"].str.contains("ER\\+ Luminal")].iloc[0]
ern_row = epi_sc8[epi_sc8["cell_state_category"].str.contains("ER- Basal")].iloc[0]
n_epi_sc8 = int(epi_sc8["n_states"].sum())

epi_135 = t_sc744[t_sc744["cell_state_category"].astype(str).str.contains("Epithelial")].copy().reset_index(drop=True)
epi_135["is_er"] = epi_135["cell_state_category"].astype(str).str.contains("ER\\+ Luminal")
med_igf_pos = float(epi_135.loc[epi_135["is_er"], "igf1r_mrna_level"].median())
med_igf_neg = float(epi_135.loc[~epi_135["is_er"], "igf1r_mrna_level"].median())
epi_135["epi_stratum"] = [
    ("ER+ RNA-hi" if float(rw["igf1r_mrna_level"]) >= med_igf_pos else "ER+ RNA-lo")
    if bool(rw["is_er"]) else
    ("ER- RNA-hi" if float(rw["igf1r_mrna_level"]) >= med_igf_neg else "ER- RNA-lo")
    for _, rw in epi_135.iterrows()
]

MOD_EPI_COLS = [
    ("ESR1",  "esr1_mrna_level"),
    ("IGF1R", "igf1r_mrna_level"),
    ("p-AKT", "v2_predicted_akt_substrate_phosphorylation"),
    ("p-IGF1R", "v2_predicted_igf1r_signaling_activity"),
]
z_epi_df = epi_135[["epi_stratum"]].copy()
for cnm, col_k in MOD_EPI_COLS:
    arr_e = epi_135[col_k].to_numpy(float)
    z_epi_df[cnm] = (arr_e - float(arr_e.mean())) / max(float(arr_e.std()), 1e-8)

STRATA_ORD = ["ER+ RNA-hi", "ER+ RNA-lo", "ER- RNA-lo", "ER- RNA-hi"]
grp_means = z_epi_df.groupby("epi_stratum", observed=False)[[c for c, _ in MOD_EPI_COLS]].mean().loc[STRATA_ORD]
grp_cnts = z_epi_df.groupby("epi_stratum", observed=False).size().loc[STRATA_ORD]

b_bub_rows = []
for s_lbl in STRATA_ORD:
    for cnm, _ in MOD_EPI_COLS:
        zv = float(grp_means.loc[s_lbl, cnm])
        b_bub_rows.append({
            "row": s_lbl,
            "col": cnm,
            "value": zv,
            "cell_text": f"{zv:+.2f}",
            "n_stratum": int(grp_cnts.loc[s_lbl]),
            "n_epi_total": n_epi_sc8,
        })
pd.DataFrame(b_bub_rows).to_csv(D / "B_sc8_bubbles.tsv", sep="\t", index=False)

meta["data/B_brca_bars.tsv"] = {
    "title": "",
}
meta["data/B_sc8_bubbles.tsv"] = {
    
}

# ==============================================================================
# Panel C: Pure Malignant Tumor Epithelial States (n = 135: 68 ER+ Luminal vs 67 ER- Basal, Zero TME Confounding)
# ==============================================================================
r_epi, p_epi = stats.pearsonr(
    epi_135["igf1r_mrna_level"].to_numpy(float),
    epi_135["v2_predicted_igf1r_signaling_activity"].to_numpy(float),
)
er_only = epi_135[epi_135["is_er"]]
r_er68, p_er68 = stats.pearsonr(
    er_only["igf1r_mrna_level"].to_numpy(float),
    er_only["v2_predicted_igf1r_signaling_activity"].to_numpy(float),
)
n_er68 = int(epi_135["is_er"].sum())
n_ern67 = int((~epi_135["is_er"]).sum())

c_df = pd.DataFrame({
    "x": epi_135["igf1r_mrna_level"].to_numpy(float),
    "y": epi_135["v2_predicted_igf1r_signaling_activity"].to_numpy(float),
    "group": np.where(epi_135["is_er"].to_numpy(bool), "ER+ epi.", "ER- epi."),
    "color": np.where(epi_135["is_er"].to_numpy(bool), C_AMBER, C_CRIMSON),
    "r_mrna_vs_scp": float(r_epi),
    "r_within_er_pos": float(r_er68),
    "p_within_er_pos": float(p_er68),
    "n_er_luminal": n_er68,
    "n_er_basal": n_ern67,
    "er_mrna_mean": float(er_row["mean_igf1r_mrna"]),
    "er_scp_mean": float(er_row["mean_v2_igf1r_signaling"]),
    "ern_scp_mean": float(ern_row["mean_v2_igf1r_signaling"]),
})
c_df.to_csv(D / "C_sc744.tsv", sep="\t", index=False)
meta["data/C_sc744.tsv"] = {
    "title": "",
    "r_text": f"r = {float(r_epi):+.2f} (ER+ {float(r_er68):+.2f})",
    "p_badge": cima.fmt_p(float(p_epi)),
}

# ==============================================================================
# Panel E: Dense Clinical Forest (dense_table=True) — Pure HR+ (n=58) vs Full Arm I-SPY2 Ganitumab (E_ispy2.tsv)
# ==============================================================================
t7a_j = t7a_pt.copy()
t7a_j["_pid"] = t7a_j["patient_id"].astype(str).str.extract(r"(\d+)")[0]
t6g_j = t6g_ispy.copy()
t6g_j["_pid"] = t6g_j["patient_id"].astype(str).str.extract(r"(\d+)")[0]
m_gan = t7a_j.merge(t6g_j[["_pid", "hr"]].drop_duplicates("_pid"), on="_pid", how="left")
m_hr = m_gan[m_gan["hr"] == 1].copy()


def _auc_ci(y_true: np.ndarray, sc: np.ndarray) -> tuple[float, float, float, float]:
    yb = np.asarray(y_true, dtype=int)
    sv = np.asarray(sc, dtype=float)
    ok = np.isfinite(sv)
    yb, sv = yb[ok], sv[ok]
    n1, n0 = int((yb == 1).sum()), int((yb == 0).sum())
    u_st, pv = stats.mannwhitneyu(sv[yb == 1], sv[yb == 0], alternative="two-sided")
    auc = float(u_st / max(n1 * n0, 1))
    q1 = auc / max(2.0 - auc, 1e-6)
    q2 = 2.0 * auc * auc / max(1.0 + auc, 1e-6)
    se = math.sqrt(max((auc * (1.0 - auc) + (n1 - 1) * (q1 - auc * auc) + (n0 - 1) * (q2 - auc * auc)) / max(n1 * n0, 1), 1e-6))
    return auc, max(0.05, auc - 1.96 * se), min(0.99, auc + 1.96 * se), float(pv)


hr_s_auc, hr_s_lo, hr_s_hi, hr_s_p = _auc_ci(m_hr["pcr"], m_hr["scp2000_score"])
hr_p_auc, hr_p_lo, hr_p_hi, hr_p_p = _auc_ci(m_hr["pcr"], m_hr["rppa_pigf1r"])
hr_m_auc, hr_m_lo, hr_m_hi, hr_m_p = _auc_ci(m_hr["pcr"], m_hr["igf1r_mrna_log2"])
_sl_hr, _ic_hr = np.polyfit(m_hr["igf1r_mrna_log2"].to_numpy(float), m_hr["scp2000_score"].to_numpy(float), 1)
_res_hr = m_hr["scp2000_score"].to_numpy(float) - (_sl_hr * m_hr["igf1r_mrna_log2"].to_numpy(float) + _ic_hr)
hr_ra_auc, hr_ra_lo, hr_ra_hi, hr_ra_p = _auc_ci(m_hr["pcr"], _res_hr)

e_rows = [
    {"item": "HR+ RPPA",     "nev": str(int(m_hr["rppa_pigf1r"].notna().sum())), "hr": hr_p_auc,  "lo": hr_p_lo,  "hi": hr_p_hi,  "p_val": hr_p_p,  "p_text": cima.fmt_p(hr_p_p).replace("P = ", ""),  "color": C_VIOLET,  "pool": 0, "gcol": C_CRIMSON},
    {"item": "HR+ adjusted", "nev": str(len(m_hr)),                               "hr": hr_ra_auc, "lo": hr_ra_lo, "hi": hr_ra_hi, "p_val": hr_ra_p, "p_text": cima.fmt_p(hr_ra_p).replace("P = ", ""), "color": C_CRIMSON, "pool": 1, "gcol": C_CRIMSON},
    {"item": "HR+ Pred. p-IGF1R",      "nev": str(len(m_hr)),                               "hr": hr_s_auc,  "lo": hr_s_lo,  "hi": hr_s_hi,  "p_val": hr_s_p,  "p_text": cima.fmt_p(hr_s_p).replace("P = ", ""),  "color": C_CRIMSON, "pool": 1, "gcol": C_CRIMSON},
    {"item": "HR+ mRNA",     "nev": str(len(m_hr)),                               "hr": hr_m_auc,  "lo": hr_m_lo,  "hi": hr_m_hi,  "p_val": hr_m_p,  "p_text": cima.fmt_p(hr_m_p).replace("P = ", ""),  "color": C_AMBER,   "pool": 0, "gcol": C_CRIMSON},
]
ISPY_SEL = [
    (0, "All Pred. p-IGF1R",        "106", C_CRIMSON, 1, C_TEAL),
    (8, "All RPPA p-IGF1R",    "102", C_VIOLET,  0, C_TEAL),
    (2, "Stoichiometry", "106", C_TEAL,    0, C_TEAL),
    (9, "All p-IRS1",     "100", C_VIOLET,  0, C_TEAL),
    (1, "Paclitaxel arm",   "179", C_SLATE,   0, C_SLATE),
    (7, "Total IGF1R",    "102", C_SLATE,   0, C_SLATE),
    (5, "All mRNA",       "106", C_AMBER,   0, C_AMBER),
    (4, "IGF1R/INSR",     "106", C_AMBER,   0, C_AMBER),
]
for ridx, ilbl, inev, icol, ipool, igcol in ISPY_SEL:
    rw = t_ispy.iloc[ridx]
    pv = float(rw["mann_whitney_p"])
    e_rows.append({
        "item": ilbl,
        "nev": inev,
        "hr": float(rw["auroc"]),
        "lo": float(rw["auroc_ci95_low"]),
        "hi": float(rw["auroc_ci95_high"]),
        "p_val": pv,
        "p_text": cima.fmt_p(pv).replace("P = ", ""),
        "color": icol,
        "pool": ipool,
        "gcol": igcol,
    })
pd.DataFrame(e_rows).to_csv(D / "E_ispy2.tsv", sep="\t", index=False)
meta["data/E_ispy2.tsv"] = {
    "title": "",
}

# ==============================================================================
# Panel F: 3-Way LCM-RPPA & pCR Quadrants (F_rppa_quad.tsv) + 11 Visium Slides Faceted Bars (F_visium_bars.tsv)
# ==============================================================================
rppa_all = t_rppa3[t_rppa3["cohort"].str.contains("All Arms")]
RPPA_TARGETS = [
    ("p-IGF1R", "p-IGF1R"),
    ("p-IRS1", "p-IRS1"),
    ("p-AKT S473", "S473"),
    ("p-AKT T308", "T308"),
    ("p-mTOR", "S2448"),
]
f_hm_rows = []
for r_lbl, kw_p in RPPA_TARGETS:
    sub_p = rppa_all[rppa_all["epithelial_phosphoprotein"].str.contains(kw_p, regex=False)]
    r_sc = sub_p[sub_p["role"] == "SCP2000_ExactSite_Uncentered"].iloc[0]
    r_sg = sub_p[sub_p["role"] == "SCP2000_Signaling_Uncentered"].iloc[0]
    r_mr = sub_p[sub_p["role"] == "Transcript_Control_IGF1R_mRNA"].iloc[0]
    best_sc = r_sc if float(r_sc["spearman_rho"]) >= float(r_sg["spearman_rho"]) else r_sg
    for c_nm, rw_m in [("p-IGF1R", best_sc), ("RNA", r_mr)]:
        f_hm_rows.append({
            "row": r_lbl, "col": c_nm,
            "value": float(rw_m["spearman_rho"]),
            "q_hh_pcr": float(t_quad[(t_quad["arm"].str.contains("Ganitumab")) & (t_quad["three_way_scheme"].str.startswith("Uncentered")) & (t_quad["quadrant"].str.contains("High Bulk & High"))]["pcr_rate_pct"].iloc[0]), "q_ll_pcr": float(t_quad[(t_quad["arm"].str.contains("Ganitumab")) & (t_quad["three_way_scheme"].str.startswith("Uncentered")) & (t_quad["quadrant"].str.contains("Low Bulk & Low"))]["pcr_rate_pct"].iloc[0]),
        })
q_gan_s = t_quad[(t_quad["arm"].str.contains("Ganitumab")) & (t_quad["three_way_scheme"].str.startswith("Uncentered"))]
q_hh_pct = float(q_gan_s[q_gan_s["quadrant"].str.contains("High Bulk & High")]["pcr_rate_pct"].iloc[0])
q_ll_pct = float(q_gan_s[q_gan_s["quadrant"].str.contains("Low Bulk & Low")]["pcr_rate_pct"].iloc[0])
pd.DataFrame(f_hm_rows).to_csv(D / "F_rppa_quad.tsv", sep="\t", index=False)

vis_er = t_vis11.sort_values("esr1_pos_spot_pct", ascending=False).head(4).copy()
f_vis_rows = []
for _, rw in vis_er.iterrows():
    sl = (str(rw["slide_label"]).replace("Fig2_Breast_", "Br").replace("IDC_Visium_", "IDC")
          .replace("ILC_Visium_", "ILC").replace("Breast_Visium_", "Br"))
    f_vis_rows.append({"facet": sl, "method": "RNA", "value": float(rw["pearson_r_esr1_vs_igf1r_mrna"]), "color": C_AMBER})
    f_vis_rows.append({"facet": sl, "method": "p-IGF1R", "value": float(rw["pearson_r_esr1_vs_v2_signaling"]), "color": C_CRIMSON})
f_vis_rows.append({"facet": f"All {len(t_vis11)}", "method": "RNA", "value": float(t_vis11["pearson_r_esr1_vs_igf1r_mrna"].mean()), "color": C_AMBER})
f_vis_rows.append({"facet": f"All {len(t_vis11)}", "method": "p-IGF1R", "value": float(t_vis11["pearson_r_esr1_vs_v2_signaling"].mean()), "color": C_CRIMSON})
pd.DataFrame(f_vis_rows).to_csv(D / "F_visium_bars.tsv", sep="\t", index=False)

meta["data/F_rppa_quad.tsv"] = {
    "title": "",
    
}
meta["data/F_visium_bars.tsv"] = {}

# ==============================================================================
# Panel G: ALL 10 Preclinical PDXE/PDMR Regimens (Including Negative Figitumumab, Repository-Badged)
# ==============================================================================
def _short_pdx10(s: str) -> str:
    b = re.sub(r"\s*\([^)]*\)", "", str(s)).strip()
    if "/" in b:
        b = b.split("/")[0].strip()
    return (b.replace("LFW527 + Everolimus", "LFW+Eve")
             .replace("LFW527 + Binimetinib", "LFW+Bini"))


pdx_ord = t_pdx10.sort_values("v2_spearman_rho", ascending=False).reset_index(drop=True)
g_rows = []
for _, rw in pdx_ord.iterrows():
    v_rho = float(rw["v2_spearman_rho"])
    reg_s = str(rw["regimen"])
    is_pdmr = reg_s.startswith(("Ipatasertib", "Sapanisertib", "Afuresertib", "Copanlisib"))
    g_rows.append({
        "item": _short_pdx10(reg_s), "n_models": int(rw["n_pdx_models"]),
        "value": v_rho,
        "base_value": float(rw["igf1r_mrna_spearman_rho"]),
        "color": C_CRIMSON if v_rho > 0 else C_SLATE,
        "base_color": C_AMBER,
        "badge_color": (C_TEAL if is_pdmr else C_VIOLET) if v_rho > 0 else C_SLATE,
    })
med_pdx_s = float(t_pdx10["v2_spearman_rho"].median())
med_pdx_m = float(t_pdx10["igf1r_mrna_spearman_rho"].median())
_, p_wil10 = stats.wilcoxon(t_pdx10["v2_spearman_rho"].to_numpy(float), t_pdx10["igf1r_mrna_spearman_rho"].to_numpy(float), alternative="two-sided")
g_rows.append({
    "item": "10-PDX median", "n_models": int(t_pdx10["n_pdx_models"].sum()),
    "value": med_pdx_s,
    "base_value": med_pdx_m,
    "color": C_CRIMSON,
    "base_color": C_AMBER,
    "badge_color": C_CRIMSON,
})
pd.DataFrame(g_rows).to_csv(D / "G_pdx10.tsv", sep="\t", index=False)
meta["data/G_pdx10.tsv"] = {
    "title": "",
    "p_badge": cima.fmt_p(float(p_wil10)),
}

# ==============================================================================
# Panel H: All 20 In Vitro Anti-IGF1R Cell-Line Screens Colored by Screening Database (H_ccle20.tsv)
# ==============================================================================
_, p_ccle20 = stats.wilcoxon(t_ccle20["v2_spearman_rho"].to_numpy(float), t_ccle20["igf1r_mrna_spearman_rho"].to_numpy(float), alternative="greater")
h_rows = []
CALL_H = {
    "GSK1904529A": (-0.16, 0.29, "left"),
    "IGFR_3801":   (-0.16, 0.22, "left"),
}
labeled_h = set()
for _, rw in t_ccle20.sort_values("v2_spearman_rho", ascending=False).iterrows():
    dn = str(rw["drug_name"])
    db_raw = str(rw.get("dataset", rw.get("screen_source", rw.get("database", "")))).upper()
    if "GDSC" in db_raw:
        cat_db, col_db = "GDSC", C_VIOLET
    elif "CTRP" in db_raw:
        cat_db, col_db = "CTRP", C_TEAL
    elif "PRISM" in db_raw:
        cat_db, col_db = "PRISM", C_CRIMSON
    else:
        vy_t, vx_t = float(rw["v2_spearman_rho"]), float(rw["igf1r_mrna_spearman_rho"])
        cat_db, col_db = ("p-IGF1R", C_CRIMSON) if vy_t > vx_t else ("RNA", C_AMBER)
    vx, vy = float(rw["igf1r_mrna_spearman_rho"]), float(rw["v2_spearman_rho"])
    lbl_h, tx_h, ty_h, ha_h = "", np.nan, np.nan, "left"
    if dn in CALL_H and dn not in labeled_h:
        labeled_h.add(dn)
        lbl_h = dn.replace("IGFR_3801", "BMS-754807")
        tx_h, ty_h, ha_h = CALL_H[dn]
    h_rows.append({
        "x": vx, "y": vy, "category": cat_db,
        "color": col_db,
        "label": lbl_h, "tx": tx_h, "ty": ty_h, "ha": ha_h,
    })
pd.DataFrame(h_rows).to_csv(D / "H_ccle20.tsv", sep="\t", index=False)
n_win20 = int((t_ccle20["v2_spearman_rho"] > t_ccle20["igf1r_mrna_spearman_rho"]).sum())
meta["data/H_ccle20.tsv"] = {
    "title": "",
    "p_badge": cima.fmt_p(float(p_ccle20)),
}

# ==============================================================================
# Panel I: EGFR/ERBB2-WT Ligand & CRISPR Enrichment Volcano (I_volcano.tsv)
# ==============================================================================
CALL_I = {
    ("EGFR_HER", "AREG"): (0.20, 31.0, "left"),
    ("EGFR_HER", "TGFA"): (0.20, 26.0, "left"),
    ("EGFR_HER", "EGFR"): (-0.61, 13.0, "left"),
    ("SFK", "ZEB1"):      (-0.61, 26.5, "left"),
}
i_rows = []
for _, rw in t_ligand.iterrows():
    mod_s, gn_s, lyr_s = str(rw["module"]), str(rw["gene"]), str(rw["layer"])
    rx = float(rw["rho_score"])
    nlp = min(34.0, -math.log10(max(float(rw["mwu_p"]), 1e-34)))
    if lyr_s == "dep" and rx < -0.15 and nlp >= 3.0:
        grp_i, col_i = "CRISPR", C_COBALT
    elif rx > 0.15 and nlp >= 3.0:
        grp_i, col_i = "Ligand", C_CRIMSON
    else:
        grp_i, col_i = "Other", C_SLATE
    lbl_i, tx_i, ty_i, ha_i = "", np.nan, np.nan, "center"
    if (mod_s, gn_s) in CALL_I and ((gn_s != "EGFR") or lyr_s == "dep"):
        lbl_i = gn_s
        tx_i, ty_i, ha_i = CALL_I[(mod_s, gn_s)]
    i_rows.append({
        "logfc": rx, "neg_log10_p": nlp, "group": grp_i, "color": col_i,
        "label": lbl_i, "tx": tx_i, "ty": ty_i, "ha": ha_i, "hi_dep_pct": float(t_crispr[(t_crispr["module"] == "EGFR_HER") & (t_crispr["dep_gene"] == "EGFR") & (t_crispr["drug"] == "sapitinib")]["frac_dep_lt_m05_high"].iloc[0] * 100.0), "lo_dep_pct": float(t_crispr[(t_crispr["module"] == "EGFR_HER") & (t_crispr["dep_gene"] == "EGFR") & (t_crispr["drug"] == "sapitinib")]["frac_dep_lt_m05_rest"].iloc[0] * 100.0),
    })
pd.DataFrame(i_rows).to_csv(D / "I_volcano.tsv", sep="\t", index=False)
r_egfr_dep = t_crispr[(t_crispr["module"] == "EGFR_HER") & (t_crispr["dep_gene"] == "EGFR") & (t_crispr["drug"] == "sapitinib")].iloc[0]
hi_dep_pct = float(r_egfr_dep["frac_dep_lt_m05_high"]) * 100.0
lo_dep_pct = float(r_egfr_dep["frac_dep_lt_m05_rest"]) * 100.0
meta["data/I_volcano.tsv"] = {
    "title": "",
    "p_badge": cima.fmt_p(float(r_egfr_dep["fisher_p_dep_lt_m05"])),
}

# ==============================================================================
# Panel J: 8 GDSC2 EGFR/SFK TKIs 2-Row Faceted Bars (J_potency_bars.tsv) + CCLE/MCLP RPPA Bubble Matrix (J_rppa_bubbles.tsv)
# ==============================================================================
DRUGS_8 = [
    ("sapitinib",   "Sapitinib",   0),
    ("dasatinib",   "Dasatinib",   0),
    ("erlotinib",   "Erlotinib",   0),
    ("lapatinib",   "Lapatinib",   0),
    ("gefitinib",   "Gefitinib",   1),
    ("bosutinib",   "Bosutinib",   1),
    ("afatinib",    "Afatinib",    1),
    ("osimertinib", "Osimertinib", 1),
]
p_sap = float(t_potency[(t_potency["drug"] == "sapitinib") & (t_potency["score_method"] == "SCP2000_091c6ea2_Y_total")]["mwu_p_twosided"].iloc[0])
p_das = float(t_potency[(t_potency["drug"] == "dasatinib") & (t_potency["score_method"] == "SCP2000_091c6ea2_Y_total")]["mwu_p_twosided"].iloc[0])

j1_rows = []
for dg, d_short, f_row in DRUGS_8:
    sub_dg = t_potency[t_potency["drug"] == dg]
    r_y = sub_dg[sub_dg["score_method"] == "SCP2000_091c6ea2_Y_total"].iloc[0]
    r_m = sub_dg[sub_dg["score_method"] == "Target_Kinase_mRNA"].iloc[0]
    j1_rows.append({"facet": d_short, "facet_row": f_row, "method": "mRNA",    "value": float(r_m["delta_lnIC50_other_minus_high"]), "color": C_AMBER,   "p_sap": p_sap, "p_das": p_das})
    j1_rows.append({"facet": d_short, "facet_row": f_row, "method": "p-EGFR", "value": float(r_y["delta_lnIC50_other_minus_high"]), "color": C_CRIMSON, "p_sap": p_sap, "p_das": p_das})
pd.DataFrame(j1_rows).to_csv(D / "J_potency_bars.tsv", sep="\t", index=False)

RPPA_SEL_J = [
    ("CCLE_RPPA", "HER2_pY1248_Caution", "HER2 Y1248"),
    ("CCLE_RPPA", "Shc_pY317",           "SHC Y317"),
    ("MCLP_RPPA", "HER2_pY1248",         "MCLP HER2"),
    ("CCLE_RPPA", "EGFR_pY1068_Caution", "EGFR Y1068"),
    ("MCLP_RPPA", "EGFR_pY1068",         "MCLP EGFR"),
    ("CCLE_RPPA", "MEK1_pS217_S221",     "MEK1 S217"),
    ("CCLE_RPPA", "MAPK_pT202_Y204",     "ERK T202"),
    ("CCLE_RPPA", "Src_pY527",           "SRC Y527"),
]
j2_rows = []
for pnl_k, ab_k, short_ab in RPPA_SEL_J:
    rw_ab = t_egfr_rppa[(t_egfr_rppa["panel"] == pnl_k) & (t_egfr_rppa["antibody"] == ab_k)].iloc[0]
    v_raw = float(rw_ab["rho_091c6ea2_Y"])
    v_adj = float(rw_ab["partial_rho_adj_mRNA"])
    for c_nm, v_r in [("Unadjusted", v_raw), ("Adjusted", v_adj)]:
        j2_rows.append({
            "row": short_ab,
            "col": c_nm,
            "value": float(v_r),
            "cell_text": f"{v_r:+.2f}",
        })
pd.DataFrame(j2_rows).to_csv(D / "J_rppa_bubbles.tsv", sep="\t", index=False)

meta["data/J_potency_bars.tsv"] = {
    "title": "",
}
meta["data/J_rppa_bubbles.tsv"] = {}

(D / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("Prepared FigS18 data/*.tsv and PANEL_META.json successfully.")
