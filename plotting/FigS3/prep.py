#!/usr/bin/env python3
"""Prepare plotting tables and panel metadata for Supplementary Figure S3.

Loads cross-PTM specificity, paired-organ and cell-line benchmarks, clinical RPPA
phosphosite evaluations, kinase-substrate activity analyses, and AlphaFold dark-kinome
co-regulation tables, exporting TSV files and PANEL_META.json. Quantifies whether
predicted phosphorylation reflects kinase catalysis beyond parent protein abundance
and characterizes orphan kinases across structural families.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
D.mkdir(parents=True, exist_ok=True)
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS3")
sys.path.insert(0, str(HERE.parent / "_lib"))
import bar_master as bm  # noqa: E402
import fs_tokens as fs  # noqa: E402

fs.apply(out_dir=str(OUT_DIR))

# Unified Fig1 / Fig2 / FigS2 / FigS3 palette (all lum >= 50, zero black)
OWNC    = bm.SCP2000_OWN
CORAL_C = "#E8625C"
WARM_C  = "#F08A5D"
MS_C    = bm.SCP2000_MS
TEAL_C  = "#3E91A4"
BLUE_C  = "#5A9EE0"
KNOWN_C = "#7DA2C8"
PURP_C  = "#8C9CE3"
APRI_C  = "#E4B16A"
F0_C    = "#C49A74"
MINT_C  = "#68B088"
MRNA_C  = "#D8D8D8"
SLATE_C = "#94A3B8"

_SUP_P = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_p(pv: float) -> str:
    """Format nominal two-sided P value (float64 underflow < 1e-300 reported as P < 10⁻³⁰⁰; multi-hypothesis FDR uses fdr_q)."""
    if pv is None or not np.isfinite(pv) or pv < 0.0:
        return "P = NA"
    if pv < 1e-300:
        return "P < 10⁻³⁰⁰"
    if pv < 1e-3:
        exp = int(math.floor(math.log10(pv)))
        mant = pv / (10.0 ** exp)
        if round(mant, 1) >= 10.0:
            exp += 1
            mant = pv / (10.0 ** exp)
        return f"P = {mant:.1f} × 10{str(exp).translate(_SUP_P)}"
    return f"P = {pv:.3f}"


def put(name: str, recs: list[dict]):
    pd.DataFrame(recs).to_csv(D / name, sep="\t", index=False)
    print(f"wrote {name} ({len(recs)} rows)")


# 1. Load FigS3 tables via fs.table()
t_ptm     = fs.table("FigS10j_CrossPTM_SemiR")
t_frej    = fs.table("FigS10e_Frejno_CellLine")
t_rppa    = fs.table("FigS10_Full133k_RPPA_PerSite")
t_rsum    = fs.table("FigS10_Full133k_RPPA_Summary")
t_k159    = fs.table("FigS10c_159Kinases_KSEA")
t_y20     = fs.table("FigS10c_DREAM_Yang2020_Complex_vs_Metabolic")
t_afk_kin = fs.table("FigS3d_AFK_241Kinases_PerKinase")
t_afk_sum = fs.table("FigS3d_AFK_DarkKinome_Summary")
t_afk_cor = fs.table("FigS3d_AFK_TransProtein_CoReg")
t_afk_dis = fs.table("FigS3d_AFK_Top3_Disambiguation")

# ==============================================================================
# Panel A: Cross-PTM chemical specificity (10 cohorts) + Paired-organ & cell-line suites
# ==============================================================================
ptm_ok = t_ptm.dropna(subset=["SCP_D_phospho_adjProt", "SCP_D_otherPTM_adjProt"]).reset_index(drop=True)
PTM_SHORT = {
    "LSCC_UBIQ": "LSCC", "LUAD_CONF_UBIQ": "LUAD", "SKCM_UBIQ": "SKCM",
    "CCRCC_GLYCO": "KIRC", "PDAC_GLYCO": "PDAC", "SKCM_GLYCO": "SKCM",
}
recs_a1 = []
for _, r in ptm_ok.iterrows():
    c_raw = str(r["cohort"])
    c = PTM_SHORT.get(c_raw, c_raw)
    pnl = str(r["panel"])
    tag = "Ac" if "Acetyl" in pnl else ("Gly" if "Glyco" in pnl or "GLYCO" in c_raw else "Ub")
    fac = f"{c}\n({tag})"
    v_ot = float(r["SCP_D_otherPTM_adjProt"])
    v_ph = float(r["SCP_D_phospho_adjProt"])
    recs_a1 += [
        dict(facet=fac, method="other_ptm", label="Ac / Ub / Gly", color=MRNA_C, value=v_ot),
        dict(facet=fac, method="phospho",   label="Phospho",       color=OWNC,   value=v_ph),
    ]
put("A_crossptm.tsv", recs_a1)

f_sub = t_frej[(t_frej["site_stratum"] == "All_Sites_100pct") & (t_frej["evaluation_axis"] == "Per_Site")]
suites = [
    ("CPTAC_Paired_6Organs_Samples (n=394)",     "6-Organ\n(394)"),
    ("CPTAC_Paired_6Organs_DonorLog2FC (n=197)", "Donor LFC\n(197)"),
    ("nsmb33_All_Lines (n=22)",                  "NSMB\n(22)"),
    ("nsmb33_HELD45_Only (n=8)",                 "NSMB held\n(8)"),
    ("frejno2020_All_Lines (n=81)",              "Frejno\n(81)"),
    ("frejno2020_HELD45_Only (n=22)",            "Frejno held\n(22)"),
]
m_spec = [
    ("Parent_Gene_mRNA",             "mRNA",          MRNA_C),
    ("RNA_Predicted_Parent_Protein", "Predicted protein", F0_C),
    ("MS_Protein_Measured",          "MS protein",    MS_C),
    ("SCP2000_v2",                   "SCP2000",       OWNC),
]
recs_a2 = []
for ds, flab in suites:
    sub = f_sub[f_sub["dataset"] == ds].set_index("method_id")
    for mid, mlab, mcol in m_spec:
        if mid in sub.index and pd.notna(sub.loc[mid, "pearson_median"]):
            vm = float(sub.loc[mid, "pearson_median"])
            vq1 = float(sub.loc[mid, "pearson_q25"]) if pd.notna(sub.loc[mid, "pearson_q25"]) else np.nan
            vq3 = float(sub.loc[mid, "pearson_q75"]) if pd.notna(sub.loc[mid, "pearson_q75"]) else np.nan
            recs_a2.append(dict(facet=flab, method=("SCP2000" if mid == "SCP2000_v2" else mid), label=mlab, color=mcol, value=vm, q25=vq1, q75=vq3))
put("A_paired_cells.tsv", recs_a2)

# ==============================================================================
# Panel B: Full 133k clinical RPPA switches across five pathways (52 sites)
# ==============================================================================
rp = t_rppa[t_rppa["paired_4method_pan_n10"] == 1].copy()
rsum_pan = t_rsum[t_rsum["setting"] == "Full133k_PanCancer_Paired4Method_minN10"].set_index("method_id")
win_rppa = float(rsum_pan.loc["Parent_Gene_mRNA", "scp2000_win_rate_pct"])

MAPK_G = {"MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "MAPK9", "MAPK14", "ARAF", "RPS6KA1", "PEA15"}
PI3K_G = {"AKT1", "AKT2", "AKT3", "AKT1/2/3", "AKT1S1", "EIF4EBP1", "RPS6", "TSC2", "PDPK1", "GSK3B", "FOXO3", "PRKAA1", "PRKAA2", "ACACA"}
RTK_G  = {"EGFR", "PTPN11", "SHC1", "PRKCD"}
STAT_G = {"STAT3", "STAT5A", "STAT5B", "SRC", "FYN", "LYN", "YES1"}


def rppa_cat(gs: str) -> str:
    g = str(gs).split(":")[0]
    if g in MAPK_G: return "MAPK / ERK"
    if g in PI3K_G: return "PI3K / AKT / mTOR"
    if g in RTK_G:  return "RTK / Adaptor"
    if g in STAT_G: return "JAK-STAT / Src"
    return "Cell cycle"


rp["pathway"] = [rppa_cat(gs) for gs in rp["gene_site"]]
PW_ORDER = [
    ("MAPK / ERK",        TEAL_C),
    ("PI3K / AKT / mTOR", BLUE_C),
    ("RTK / Adaptor",     PURP_C),
    ("JAK-STAT / Src",    APRI_C),
    ("Cell cycle",        MINT_C),
]
recs_b = []
for row_idx, (col_r, tag) in enumerate([("r_pan_SCP2000_v2", "SCP2000"), ("r_pan_Parent_Gene_mRNA", "mRNA")]):
    for pw_name, pw_col in PW_ORDER:
        sub = rp[rp["pathway"] == pw_name].sort_values("r_pan_SCP2000_v2", ascending=False)
        for _, r in sub.iterrows():
            gs = str(r["gene_site"])
            vr = float(r[col_r])
            recs_b.append(dict(
                facet=f"{pw_name} ({len(sub)}) · {tag}",
                facet_row=row_idx,
                method=gs,
                label=gs.replace("AKT1/2/3:T308/309/305", "AKT1-3 T308").replace(":", " "),
                color=(pw_col if row_idx == 0 else MRNA_C),
                value=vr,
            ))
put("B_rppa52.tsv", recs_b)

# ==============================================================================
# Panel C: All 159 human kinases KSEA + CORUM complexes vs metabolic enzymes
# ==============================================================================
def kin_group(k: str) -> str:
    u = str(k).upper()
    if u.startswith("CDK") or u in {"CDC7", "GSK3A", "GSK3B", "DYRK1A", "DYRK1B", "DYRK2", "CLK1", "CLK2", "HIPK2", "SRPK1", "SRPK2"}:
        return "CMGC-CDK"
    if u.startswith(("MAPK", "MAP2K", "MAP3K", "MAP4K", "PAK", "STK", "TAOK")):
        return "MAPK / STE"
    if u.startswith(("AKT", "RPS6K", "PRKC", "PRKA", "PKN", "ROCK", "SGK", "PDPK", "GRK", "MTOR", "DMPK", "LATS", "NDR")):
        return "AGC"
    if u in {"EGFR", "ERBB2", "ERBB4", "INSR", "IGF1R", "MET", "FGFR1", "FGFR2", "FGFR3", "KDR", "FLT1", "FLT3", "KIT", "PDGFRA", "PDGFRB", "RET", "ALK", "AXL", "SRC", "FYN", "LYN", "YES1", "LCK", "HCK", "BLK", "FGR", "ABL1", "ABL2", "JAK1", "JAK2", "JAK3", "TYK2", "SYK", "BTK", "PTK2", "PTK2B", "CSK", "EPHA2", "EPHB2", "TEC", "ZAP70", "FER", "FES"} or u.startswith(("EPH", "FGFR", "NTRK")):
        return "TK"
    if u.startswith(("CAMK", "CHEK", "MARK", "NUAK", "PRKD", "PRKAA", "MELK", "PIM", "DAPK", "MYLK", "PHKG", "SIK", "BRSK", "STK11", "AMPK")):
        return "CAMK"
    return "Other"


kdf = t_k159.copy()
kdf["family"] = [kin_group(k) for k in kdf["kinase"]]
recs_c1 = []
p_all_k = float(sp_stats.wilcoxon(kdf["r_pred_vs_meas"], kdf["r_mrna_vs_meas"]).pvalue)
groups_c1 = [("All 159", kdf, p_all_k)]
for fam in ["CMGC-CDK", "MAPK / STE", "AGC", "TK", "CAMK", "Other"]:
    sub = kdf[kdf["family"] == fam]
    if len(sub) >= 3:
        pf = float(sp_stats.wilcoxon(sub["r_pred_vs_meas"], sub["r_mrna_vs_meas"]).pvalue)
        groups_c1.append((fam, sub, pf))
for flab, sub, pv in groups_c1:
    fac = f"{flab}\n(n = {len(sub)})"
    m_mr, q1_mr, q3_mr = float(sub["r_mrna_vs_meas"].median()), float(sub["r_mrna_vs_meas"].quantile(0.25)), float(sub["r_mrna_vs_meas"].quantile(0.75))
    m_sc, q1_sc, q3_sc = float(sub["r_pred_vs_meas"].median()), float(sub["r_pred_vs_meas"].quantile(0.25)), float(sub["r_pred_vs_meas"].quantile(0.75))
    st_s = bm.stars(pv)
    recs_c1.append(dict(facet=fac, method="mrna", label="Substrate mRNA", color=MRNA_C, value=m_mr, q25=q1_mr, q75=q3_mr))
    recs_c1.append(dict(facet=fac, method="scp",  label="SCP2000",        color=OWNC,   value=m_sc, q25=q1_sc, q75=q3_sc, bracket_vs="mrna", star=st_s))
put("C_kinases159.tsv", recs_c1)

y_m1 = t_y20[t_y20["centering_protocol"] == "M1_Uncentered_Primary"].copy()
y_strata = [
    ("Metabolic_Pathways_NonComplex_Enzymes", "Metabolic"),
    ("Core_Signaling_Kinases_and_Substrates", "Signaling"),
    ("CORUM4_Multisubunit_Complexes_All",     "CORUM all"),
    ("CORUM4_Housekeeping_Machinery",         "Core complex"),
]
recs_c2 = []
for prefix, slab in y_strata:
    r = y_m1[y_m1["functional_stratum"].str.startswith(prefix)].iloc[0]
    fac = f"{slab}\n({int(r['n_evaluable_sites']):,})"
    v_mr = float(r["Parent_mRNA_median_r"])
    v_f0 = float(r["Predicted_Parent_F0_median_r"])
    v_ms = float(r["Measured_MS_Protein_median_r"])
    v_sc = float(r["SCP2000_Ytotal_median_r"])
    recs_c2 += [
        dict(facet=fac, method="mrna", label="Parent mRNA",   color=MRNA_C, value=v_mr),
        dict(facet=fac, method="f0",   label="Predicted protein", color=F0_C,   value=v_f0),
        dict(facet=fac, method="ms",   label="MS protein",    color=MS_C,   value=v_ms),
        dict(facet=fac, method="scp",  label="SCP2000",       color=OWNC,   value=v_sc),
    ]
put("C_corum_metabolic.tsv", recs_c2)

# ==============================================================================
# Panel D1: 241 AFK orphan-substrate kinases across 8 families (121 unlocked dark kinases)
# ==============================================================================
FAM8_ORDER = ["AGC", "CAMK", "CMGC", "STE", "TKL", "CK1", "Atypical", "Other"]
CALLOUT_LABEL_XY_POS = {
    "GRK7":    ("GRK3/6/7",  -0.12, 0.82, "left"),
    "DCLK1":   ("DCLK1",      2.15, 0.82, "left"),
    "IRAK1":   ("IRAK1",      3.95, 0.82, "left"),
    "MAST4":   ("MAST4",     -0.48, 0.69, "left"),
    "CDK11A":  ("CDK11A",     2.25, 0.69, "left"),
    "CSNK1G1": ("CSNK1G1/2",  4.70, 0.69, "left"),
}

k241 = t_afk_kin.copy()
k241["is_dark"] = k241["is_dark_absent_from_159_lit_KSEA"].astype(str).str.lower() == "true"

recs_d1 = []
for fam_g in FAM8_ORDER:
    f_rows = k241[k241["kinase_group"] == fam_g]
    for is_dk, sg_lbl, sg_col in [(False, "Known", KNOWN_C), (True, "Dark", CORAL_C)]:
        sub_k = f_rows[f_rows["is_dark"] == is_dk]
        for _, rw in sub_k.iterrows():
            vr = float(rw["r_SCP2000_Ytotal_x_AFK"])
            hgnc = str(rw["kinase_hgnc"])
            lbl_txt, tx_v, ty_v, ha_v = "", np.nan, np.nan, ""
            if is_dk and hgnc in CALLOUT_LABEL_XY_POS:
                lbl_txt, tx_v, ty_v, ha_v = CALLOUT_LABEL_XY_POS[hgnc]
            recs_d1.append(dict(
                group=fam_g, subgroup=sg_lbl, value=vr, color=sg_col,
                label=lbl_txt, tx=tx_v, ty=ty_v, ha=ha_v,
            ))

dk_only = k241[k241["is_dark"]]
for grp_lbl, col_nm, sg_lbl, sg_col in [
    ("Dark total", "r_SCP2000_Ytotal_x_AFK",   "Dark",     CORAL_C),
    ("Stoichiometry", "r_PureStoich_Dshared_x_AFK", "Dark", WARM_C),
    ("Predicted protein", "r_F0_ParentProt_x_AFK", "Controls", F0_C),
    ("Kinase mRNA", "r_Kinase_Own_mRNA",      "Controls", SLATE_C),
]:
    for _, rw in dk_only.iterrows():
        if pd.notna(rw[col_nm]):
            vr = float(rw[col_nm])
            recs_d1.append(dict(
                group=grp_lbl, subgroup=sg_lbl, value=vr, color=sg_col,
                label="", tx=np.nan, ty=np.nan, ha="",
            ))
put("D1_afk_dark121_families.tsv", recs_d1)

dk_sum_row = t_afk_sum[t_afk_sum["kinase_stratum"].str.startswith("Dark_Understudied_Kinases")].iloc[0]
n_dark_k   = int(dk_sum_row["n_kinases"])
med_dark_y = float(dk_sum_row["r_SCP2000_Y_x_AFK_median"])
med_dark_d = float(dk_sum_row["r_PureStoich_D_x_AFK_median"])
p_d1_mrna  = float(dk_sum_row["wilcoxon_p_SCP2000_vs_Own_mRNA"])
n_all_k    = int(len(k241))
n_pos_k    = int((k241["r_SCP2000_Ytotal_x_AFK"] > 0.0).sum())

# ==============================================================================
# Panel D2: Blind VAL-793 trans-protein pure-stoichiometry co-regulation on AFK dark substrates
# ==============================================================================
r_cor = t_afk_cor[t_afk_cor["domain"] == "1E_VAL793_Blind_Patient_WetLab_MS"].iloc[0]
d2_specs = [
    ("SCP2000\n+ AlphaFold Kinome",  "median_effect_AFK3D_SCP2000_Dshared", CORAL_C, 26.0),
    ("1D PSSM",        "ctrl_1DPSSM_median",                  BLUE_C,  19.0),
    ("Static\nAlphaFold Kinome",  "ctrl_OffGroupKinase_median",          PURP_C,  19.0),
    ("RSA random",     "ctrl_RSANull_median",                 SLATE_C, 18.0),
    ("Substrate mRNA", "ctrl_SubmRNA_median",                 MRNA_C,  18.0),
    ("Predicted protein",  "ctrl_ParentF0_median",                F0_C,    18.0),
]
recs_d2 = []
for m_lbl, c_nm, m_col, sz_v in d2_specs:
    vm = float(r_cor[c_nm])
    recs_d2.append(dict(item=m_lbl, value=vm, color=m_col, size=sz_v, val_text=f"{vm:.3f}"))
put("D2_afk_trans_coreg.tsv", recs_d2)
p_d2_vs_afk = float(r_cor["two_sided_p_vs_OffGroupKinase"])

# ==============================================================================
# Panel D3: Upstream kinase Top-3 disambiguation accuracy across VAL-793, GEO-85, decryptM
# ==============================================================================
d3_blocks = [
    ("2B_VAL793_Blind_WetLab_MS_Cohort_Disambiguation",            "Held-out\nMS"),
    ("2A_GEO85_Direct_SerThr_Inhibitors_Top12_Disambiguation",     "85-drug\nGEO"),
    ("2A_decryptM_WetLab_MS_x_ChemicalDrug_RNA_Top12_Disambiguation", "decryptM\nMS"),
]
d3_methods = [
    ("4_AFK_3D_x_Parent_Protein_F0_PureDark", "afk_f0",     "AlphaFold Kinome × Protein",      F0_C),
    ("1_Static_AFK_3D_Only (Context-Blind)",  "static_afk", "Static\nAlphaFold Kinome",    PURP_C),
    ("3_AFK_3D_x_Candidate_Kinase_mRNA",      "afk_mrna",   "AlphaFold Kinome × mRNA",    MRNA_C),
    ("5_AFK_3D_x_SCP2000_Dynamic_PureDark",   "scp_afk",    "AlphaFold Kinome × SCP2000", OWNC),
]
recs_d3 = []
for blk_id, fac_lbl in d3_blocks:
    b_sub = t_afk_dis[t_afk_dis["benchmark_block"] == blk_id].set_index("method")
    for raw_m, m_id, m_lbl, m_col in d3_methods:
        rw = b_sub.loc[raw_m]
        vt3 = float(rw["top3_accuracy_pct"])
        rec = dict(facet=fac_lbl, method=m_id, label=m_lbl, color=m_col, value=vt3)
        if m_id == "scp_afk" and pd.notna(rw["two_sided_p_vs_Static_AFK"]):
            pv = float(rw["two_sided_p_vs_Static_AFK"])
            if pv < 0.05:
                st_s = bm.stars(pv)
                pass
        recs_d3.append(rec)
put("D3_afk_top3_attrib.tsv", recs_d3)

b_title = "Clinical RPPA phosphosite switches across five pathways"
d1_title = "Dark-kinome activity across 8 families"
panel_meta = {
    "data/B_rppa52.tsv": {"title": b_title},
    "data/D1_afk_dark121_families.tsv": {"title": d1_title, "p_badge": fmt_p(p_d1_mrna)},
    "data/D2_afk_trans_coreg.tsv": {"p_badge": fmt_p(p_d2_vs_afk)},
}
(D / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS3 (A-C + AFK D1-D3) prep complete.")
