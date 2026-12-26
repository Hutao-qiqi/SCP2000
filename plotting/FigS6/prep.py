"""Prepare plotting tables and panel metadata for Supplementary Figure S6.

Loads cross-screen edge concordance, null calibration, ZCA whitening complex
benchmarks, Tahoe mechanism-of-action and dual-drug screens, decryptM dose-response
potency tables, phosphatase cohorts, published claim splits, and non-kinase controls,
exporting TSV files and PANEL_META.json. Assesses statistical calibration, signaling
complex recovery, pharmacological potency fidelity, and specificity against negative controls.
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

os.environ.setdefault("FS_FIG", "FigS6")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs

fs.apply(out_dir=str(OUT_DIR))

COL_SCP = "#E8625C"
COL_CRIMSON = "#D6453E"
COL_TEAL = "#1F9D8B"
COL_COBALT = "#2B6CB0"
COL_VIOLET = "#6C5CE7"
COL_AMBER = "#E08A2E"
COL_MRNA = "#F5A05A"
COL_SLATE = "#64748B"
COL_BASE = "#94A3B8"
COL_LITE = "#CBD5E1"

_SUP_P = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

def is_true(val) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")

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

t_cross_edges = fs.table("FigS6a_CrossScreen_Edges")
t_calib = fs.table("FigS3c_CrossScreen_Calib")
t_zca_gls = fs.table("Fig2e_ZCA_CORUM_GLS")
t_zca_lam = fs.table("FigS3b_ZCA_Lambda_Sweep")

t_tah18 = fs.table("FigS3i_Tahoe_18MoA")
t_dual = fs.table("FigS3j_DualDrug_Nomin")

t_decm_sum = fs.table("FigS6c_decryptM_13Series_Summary")
t_decm_152 = fs.table("Fig2f_decryptM_152_Conds")
t_pec50 = fs.table("FigS12ab_decryptM_pEC50")
t_phos189 = fs.table("FigS3d_Phosphatase_189")

t_claims_s = fs.table("Fig2f_28Studies_94Claims")
t_claims_clean = fs.table("Fig2b_94Claims_ZeroOverlap_Split")
t_nonkin = fs.table("FigS12i_NonKinase_Sec")

EDGE_COL_MAP = {
    "Concordant down": ("Down",     COL_COBALT, 0),
    "Concordant up":   ("Up",       COL_CRIMSON, 1),
    "Discordant":      ("Flip", COL_LITE, 2),
}
a1_rows = []
for _, rw in t_cross_edges.iterrows():
    eg_lbl, eg_col, eg_ord = EDGE_COL_MAP.get(str(rw["edge_group"]), ("Flip", COL_LITE, 2))
    a1_rows.append(dict(_ord=eg_ord, x=float(rw["ess_z"]), y=float(rw["gwps_z"]), group=eg_lbl, color=eg_col))
pd.DataFrame(a1_rows).sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).to_csv(
    D / "A1_cross_screen_scatter.tsv", sep="\t", index=False
)

r_null = t_calib[t_calib["metric_group"].str.contains("Null_Calibration")].iloc[0]
r_site_c = t_calib[t_calib["readout"].str.contains("Phospho_Stoichiometry_33101", regex=False)].iloc[0]
r_ksea_c = t_calib[t_calib["readout"].str.contains("Standard_Phospho_Stoichiometry_KSEA", regex=False) & t_calib["metric_group"].str.contains("CrossScreen")].iloc[0]
r_coess = t_calib[t_calib["metric_group"].str.contains("CoEssentiality")].iloc[0]

a2_null_rows = [
    dict(item="GWPS null SD",     value=float(r_null["primary_stat"]),      base_value=float(r_null["control_stat"]),   color=COL_CRIMSON, base_color=COL_MRNA),
    dict(item="Essential null SD",value=float(r_null["secondary_stat_1"]),  base_value=float(r_null["control_stat"]),   color=COL_CRIMSON, base_color=COL_MRNA),
    dict(item="RPE1 null SD",     value=float(r_null["secondary_stat_2"]),  base_value=float(r_null["control_stat"]),   color=COL_CRIMSON, base_color=COL_MRNA),
    dict(item="Site edge r",      value=float(r_site_c["primary_stat"]),    base_value=float(r_site_c["control_stat"]), color=COL_CRIMSON, base_color=COL_MRNA),
    dict(item="KSEA edge r",      value=float(r_ksea_c["primary_stat"]),    base_value=float(r_ksea_c["control_stat"]), color=COL_CRIMSON, base_color=COL_MRNA),
    dict(item="Co-essentiality",  value=float(r_coess["primary_stat"]),     base_value=float(r_coess["control_stat"]),  color=COL_CRIMSON, base_color=COL_MRNA),
]
pd.DataFrame(a2_null_rows).to_csv(D / "A2_null_calib_lollipop.tsv", sep="\t", index=False)

def _zca_val(df_z: pd.DataFrame, bench_kw: str, meth_kw: str) -> float:
    m = df_z["benchmark_and_stratum"].astype(str).str.contains(bench_kw, regex=False) & df_z["method"].astype(str).str.contains(meth_kw, regex=False)
    sub = df_z[m]
    if not len(sub):
        raise KeyError(f"Missing ZCA row: {bench_kw} / {meth_kw}")
    return float(sub["auroc"].iloc[0])

ess_sub = t_zca_gls[t_zca_gls["screen"].astype(str).str.contains("Essential")]
gw_sub = t_zca_gls[t_zca_gls["screen"].astype(str).str.contains("GWPS")]

a3_rows = [
    dict(facet="Essential\nCORUM", method="prot_base", label="Protein", color=COL_BASE,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__All_Essential_Genes", "Parent_Protein_F0")),
    dict(facet="Essential\nCORUM", method="kin_rna", label="mRNA", color=COL_AMBER,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__All_Essential_Genes", "Kinase_mRNA")),
    dict(facet="Essential\nCORUM", method="ksea_st", label="KSEA", color=COL_COBALT,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__All_Essential_Genes", "KSEA_Stoichiometry")),
    dict(facet="Essential\nCORUM", method="scp_zca", label="SCP2000", color=COL_CRIMSON,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__All_Essential_Genes", "D_shared_33101")),
    dict(facet="Essential\nSIGNOR", method="prot_base", label="Protein", color=COL_BASE,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__SIGNOR_Signaling_Genes", "Parent_Protein_F0")),
    dict(facet="Essential\nSIGNOR", method="kin_rna", label="mRNA", color=COL_AMBER,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__SIGNOR_Signaling_Genes", "Kinase_mRNA")),
    dict(facet="Essential\nSIGNOR", method="ksea_st", label="KSEA", color=COL_COBALT,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__SIGNOR_Signaling_Genes", "KSEA_Stoichiometry")),
    dict(facet="Essential\nSIGNOR", method="scp_zca", label="SCP2000", color=COL_CRIMSON,
         value=_zca_val(ess_sub, "CORUM_All_Complexes__SIGNOR_Signaling_Genes", "D_shared_33101")),
    dict(facet="GWPS\nCORUM", method="kin_rna", label="mRNA", color=COL_AMBER,
         value=_zca_val(gw_sub, "CORUM_All_Complexes__All_Essential_Genes", "GWPS_Full_Transcriptome")),
    dict(facet="GWPS\nCORUM", method="scp_zca", label="SCP2000", color=COL_CRIMSON,
         value=_zca_val(gw_sub, "CORUM_All_Complexes__All_Essential_Genes", "GWPS_D_shared")),
]
pd.DataFrame(a3_rows).to_csv(D / "A3_zca_samescreen.tsv", sep="\t", index=False)

pure_lam = t_zca_lam[t_zca_lam["benchmark"] == "CORUM_NonHousekeeping_Signaling_Complexes__Signaling_Responsive_Genes"].copy()
pure_lam["lam_num"] = pd.to_numeric(pure_lam["lambda"], errors="coerce")
pure_lam = pure_lam[pure_lam["lam_num"].isin([0.01, 0.1, 0.25, 1.0, 10.0])].sort_values("lam_num")
a4_rows = []
for mk, mlbl, mcol, mmk, mls in [
    ("D_shared_33101",    "SCP2000",     COL_CRIMSON, "o", "-"),
    ("Y_total",           "Total site",  COL_VIOLET,  "s", "-"),
    ("Kinase_mRNA",       "Kinase mRNA", COL_AMBER,   "^", "--"),
    ("Full_Transcriptome","Full mRNA",   COL_COBALT,  "D", ":"),
]:
    sm = pure_lam[pure_lam["method"] == mk]
    for _, rw in sm.iterrows():
        a4_rows.append(dict(
            group=mlbl, x=f"{float(rw['lam_num']):g}", mean=float(rw["auroc"]),
            color=mcol, marker=mmk, ls=mls,
        ))
pd.DataFrame(a4_rows).to_csv(D / "A4_zca_lambda_sweep.tsv", sep="\t", index=False)

MOA_SIG_MAP = {
    "JAK inhibitor":           ("JAK",           "Kinase", COL_CRIMSON),
    "MEK1/2 inhibitor":        ("MEK1/2",        "Kinase", COL_CRIMSON),
    "mTOR inhibitor":          ("mTOR",          "Kinase", COL_CRIMSON),
    "RAF inhibitor":           ("RAF",           "Kinase", COL_CRIMSON),
    "PI3K/AKT inhibitor":      ("PI3K/AKT",      "Kinase", COL_CRIMSON),
    "RAS pathway inhibitor":   ("RAS",           "Kinase", COL_CRIMSON),
    "Aurora/PLK inhibitor":    ("Aurora/PLK",    "Kinase", COL_CRIMSON),
    "CDK4/6 inhibitor":        ("CDK4/6",        "Kinase", COL_CRIMSON),
    "HDAC inhibitor":          ("HDAC",          "Stress", COL_COBALT),
    "Topoisomerase inhibitor": ("Topoisomerase", "Stress", COL_COBALT),
    "Microtubule inhibitor":   ("Microtubule",   "Stress", COL_COBALT),
    "Proteasome inhibitor":    ("Proteasome",    "Stress", COL_COBALT),
}
CAT_RANK_ORDER = {"Kinase": 0, "Stress": 1}

tah_exp = t_tah18[t_tah18["mechanism_class"].isin(MOA_SIG_MAP)].copy()
tah_exp["moa_short"] = tah_exp["mechanism_class"].map(lambda s: MOA_SIG_MAP[str(s)][0])
tah_exp["moa_cat"] = tah_exp["mechanism_class"].map(lambda s: MOA_SIG_MAP[str(s)][1])
tah_exp["moa_gcol"] = tah_exp["mechanism_class"].map(lambda s: MOA_SIG_MAP[str(s)][2])
tah_exp["cat_rank"] = tah_exp["moa_cat"].map(CAT_RANK_ORDER)
tah_exp = tah_exp.sort_values(["cat_rank", "AUROC_33k_Combo"], ascending=[True, False]).reset_index(drop=True)

READOUT_SPECS_B1 = [
    ("SCP2000 combo",     "AUROC_33k_Combo",     COL_CRIMSON),
    ("SCP2000 catalytic", "AUROC_33k_Dshared",   COL_SCP),
    ("SCP2000 total",     "AUROC_33k_Ytotal",    COL_SCP),
    ("Parent protein",    "AUROC_ParentProtein", COL_SLATE),
    ("mRNA CMap",         "AUROC_RNACMap",       COL_BASE),
]
b1_rows = []
for r_lbl, c_key, r_col in READOUT_SPECS_B1:
    med_r = float(tah_exp[c_key].median())
    for _, rw in tah_exp.iterrows():
        vv = float(rw[c_key])
        b1_rows.append(dict(
            row=r_lbl, col=str(rw["moa_short"]),
            size_val=max((vv - 0.42) * 100.0, 6.0), color_val=vv,
            col_group=str(rw["moa_cat"]), col_group_color=str(rw["moa_gcol"]),
            row_bar=med_r, row_bar_color=r_col,
            sig=int(r_lbl.startswith("SCP2000") and vv >= 0.80),
        ))
pd.DataFrame(b1_rows).to_csv(D / "B1_tahoe_18moa_bubbles.tsv", sep="\t", index=False)

dual_top5 = t_dual.drop_duplicates(subset=["primary_monotherapy"], keep="first").reset_index(drop=True)
b2_rows = []
for _, rw in dual_top5.iterrows():
    mono = str(rw["primary_monotherapy"]).strip()
    rtk = str(rw["top_reactivated_feedback_RTK"]).strip()
    rlbl = f"{mono} ({rtk})"
    prim_z = float(rw["primary_downstream_KSEA"])
    reb_z = float(rw["monotherapy_feedback_RTK_KSEA"])
    rev_z = float(rw["partner_on_feedback_RTK_KSEA"])
    rev_delta = float(reb_z - rev_z)
    rb_col = COL_CRIMSON if rev_delta >= 2.5 else COL_SCP
    for c_lbl, fac_nm, vv, ax_col in [
        ("Primary", "24 h drug", prim_z, COL_COBALT),
        ("Rebound", "24 h drug", reb_z,  COL_CRIMSON),
        ("+RTKi",   "Dual",      rev_z,  COL_TEAL),
    ]:
        b2_rows.append(dict(
            row=rlbl, col=c_lbl, facet=fac_nm, value=vv,
            col_color=ax_col, row_bar=rev_delta, row_bar_color=rb_col,
        ))
pd.DataFrame(b2_rows).to_csv(D / "B2_rtk_rebound_div.tsv", sep="\t", index=False)

prim_sum = t_decm_sum[t_decm_sum["is_primary_pair"].apply(is_true)].copy()
prim_152 = t_decm_152[t_decm_152["is_primary_pair"].apply(is_true)].copy()

DOSE_BINS = [
    ("10 nM",  1e-8, "<100 nM",  COL_BASE),
    ("30 nM",  3e-8, "<100 nM",  COL_BASE),
    ("100 nM", 1e-7, "≥100 nM",  COL_CRIMSON),
    ("1 µM",   1e-6, "≥100 nM",  COL_CRIMSON),
    ("10 µM",  1e-5, "≥100 nM",  COL_CRIMSON),
]
prim_sum = prim_sum.sort_values("kinase_AUROC_v2", ascending=False).reset_index(drop=True)
dup_drugs = set(prim_sum["decryptm_drug"][prim_sum["decryptm_drug"].duplicated()])

c1_rows = []
for _, srw in prim_sum.iterrows():
    dk, ct = str(srw["decryptm_drug"]), str(srw["decryptm_cell_type"])
    dk_clean = "MK-2206" if dk == "MK2206" else ("AZD-8055" if dk == "AZD8055" else dk)
    rlbl = f"{dk_clean} ({ct})" if dk in dup_drugs else dk_clean
    act_auc = float(srw["kinase_AUROC_v2"])
    sub_dc = prim_152[(prim_152["decryptm_drug"] == dk) & (prim_152["decryptm_cell_type"] == ct)]
    for d_lbl, d_mol, d_grp, d_gcol in DOSE_BINS:
        m_d = np.abs(np.log10(sub_dc["dose_molar"].to_numpy(float)) - math.log10(d_mol)) < 0.28
        vals_d = sub_dc.loc[m_d, "kinase_AUROC_v2"].dropna().to_numpy(float)
        val_cell = float(np.mean(vals_d)) if len(vals_d) else act_auc
        n_q = sub_dc.loc[m_d, "n_quantified_sites"].dropna().to_numpy(float)
        n_reg = sub_dc.loc[m_d, "n_regulated_sites_05"].dropna().to_numpy(float)
        reg_frac = float(100.0 * np.sum(n_reg) / max(np.sum(n_q), 1.0)) if len(n_q) else float(100.0 * srw["n_regulated_sites_05"] / max(float(srw["n_quantified_sites"]), 1.0))
        c1_rows.append(dict(
            row=rlbl, col=d_lbl, size_val=reg_frac, color_val=val_cell,
            col_group=d_grp, col_group_color=d_gcol,
            row_bar=act_auc, row_bar_color=COL_CRIMSON if act_auc >= 0.70 else COL_SLATE,
            sig=int(d_mol >= 1e-7 and val_cell >= 0.72),
        ))

decm_s13_row = t_decm_sum[t_decm_sum["row_type"] == "SUMMARY_MEDIAN_13_DRUG_SERIES"].iloc[0]
mrna_med13 = float(decm_s13_row["kinase_AUROC_mRNA"])
for d_lbl, d_mol, d_grp, d_gcol in DOSE_BINS:
    m_d = np.abs(np.log10(prim_152["dose_molar"].to_numpy(float)) - math.log10(d_mol)) < 0.28
    vm_d = prim_152.loc[m_d, "kinase_AUROC_mRNA"].dropna().to_numpy(float)
    val_m = float(np.median(vm_d)) if len(vm_d) else mrna_med13
    n_q = prim_152.loc[m_d, "n_quantified_sites"].dropna().to_numpy(float)
    n_reg = prim_152.loc[m_d, "n_regulated_sites_05"].dropna().to_numpy(float)
    reg_frac_m = float(100.0 * np.sum(n_reg) / max(np.sum(n_q), 1.0)) if len(n_q) else 5.0
    c1_rows.append(dict(
        row="Target mRNA", col=d_lbl, size_val=reg_frac_m, color_val=val_m,
        col_group=d_grp, col_group_color=d_gcol,
        row_bar=mrna_med13, row_bar_color=COL_LITE, sig=0,
    ))
pd.DataFrame(c1_rows).to_csv(D / "C1_decryptm_13series_bubbles.tsv", sep="\t", index=False)

pec_sub = t_pec50[(t_pec50["cell_line_split"] == "ALL_EXPS") & (t_pec50["parent_scope"] == "All_HeldOut_Parent_CV")].dropna(
    subset=["auroc_v2_basis_r64", "auroc_f0_basis_r24"]
).copy()
CALLOUT_XY_POS_C2 = {}
c2_rows = []
labeled_c2 = set()
for _, rw in pec_sub.iterrows():
    xv = float(rw["auroc_f0_basis_r24"])
    yv = float(rw["auroc_v2_basis_r64"])
    cat_p, col_p, ord_p = ("SCP2000", COL_CRIMSON, 0) if yv > xv else ("Protein", COL_LITE, 1)
    dnm = str(rw["drug"]).strip()
    lbl_s, tx_v, ty_v, ha_s = "", np.nan, np.nan, "left"
    if dnm in CALLOUT_XY_POS_C2 and dnm not in labeled_c2:
        labeled_c2.add(dnm)
        lbl_s = dnm
        tx_v, ty_v, ha_s = CALLOUT_XY_POS_C2[dnm]
    c2_rows.append(dict(_ord=ord_p, x=xv, y=yv, category=cat_p, color=col_p, label=lbl_s, tx=tx_v, ty=ty_v, ha=ha_s))
pd.DataFrame(c2_rows).sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).to_csv(D / "C2_decryptm_potency_quadrant.tsv", sep="\t", index=False)
p_pec50_wilc = float(sp_stats.wilcoxon(pec_sub["auroc_v2_basis_r64"].to_numpy(float) - pec_sub["auroc_f0_basis_r24"].to_numpy(float), alternative="two-sided").pvalue)

PH_ROWS = [
    ("PPP2R1A",      "Named_Highlight: PPP2R1A (", COL_CRIMSON),
    ("PTEN",         "Named_Highlight: PTEN",      COL_SCP),
    ("Catalytic",    "Direct_Subunit",             COL_VIOLET),
    ("PP1 / PP2A",   "PP1_PP2A",                   COL_TEAL),
    ("All subunits", "All_189",                    COL_BASE),
    ("DUSP / PTP",   "DUSP_PTP",                   "#6B8CAE"),
    ("Kinases",      "Positive_Bidirectional",     COL_COBALT),
]
d_rows = []
for r_lbl, pref, _ in PH_ROWS:
    rw = t_phos189[t_phos189["perturbation_group"].str.startswith(pref)].iloc[0]
    d_rows.append(dict(
        item=r_lbl,
        value=float(rw["substrate_upregulated_pct_Dshared"]),
        base_value=float(rw["ctrl_F0_upregulated_pct"]),
        color=COL_COBALT if r_lbl == "Kinases" else COL_CRIMSON,
        base_color=COL_MRNA,
    ))
pd.DataFrame(d_rows).to_csv(D / "D_phosphatase_189_lollipop.tsv", sep="\t", index=False)

M_ORDER_E1 = [
    ("scp2000",       "SCP2000",    COL_CRIMSON),
    ("ssgsea",        "ssGSEA",     COL_SLATE),
    ("loso_ridge",    "LOSO Ridge", COL_BASE),
    ("sub_mrna_ksea", "mRNA KSEA",  COL_BASE),
    ("progeny",       "PROGENy",    COL_BASE),
]
cl_clean_idx = t_claims_clean.set_index(["stratum", "method_key"])
cl_full_idx = t_claims_s.set_index(["stratum", "method_key"])

COL_SPECS_E1 = [
    ("External", "Blind",      COL_TEAL,   "clean", "Strictly_Zero_Overlap_External_24",          "replication_rate"),
    ("Controls", "Blind",      COL_TEAL,   "clean", "Negative_Control_Specificity_15",            "replication_rate"),
    ("All (94)", "28 studies", COL_COBALT, "clean", "All_Evaluable_94",                           "replication_rate"),
    ("Site",     "28 studies", COL_COBALT, "full",  "Readout_Predicted_Phosphorylation_Level_40", "replication_rate"),
    ("Kinase",   "28 studies", COL_COBALT, "full",  "Readout_Predicted_Kinase_Activity_54",       "replication_rate"),
]
e1_rows = []
for mk, mlbl, mcol in M_ORDER_E1:
    vals_m = []
    for _, _, _, src_t, st_k, col_k in COL_SPECS_E1:
        idx_df = cl_clean_idx if src_t == "clean" else cl_full_idx
        vals_m.append(float(idx_df.loc[(st_k, mk), col_k]) * 100.0)
    ov_m = float(np.nanmean(vals_m))
    for (c_nm, fac_nm, c_col, _, _, _), vv in zip(COL_SPECS_E1, vals_m):
        e1_rows.append(dict(
            row=mlbl, col=c_nm, facet=fac_nm, value=vv,
            col_color=c_col, row_bar=ov_m, row_bar_color=mcol,
        ))
pd.DataFrame(e1_rows).to_csv(D / "E1_claims_scorecard_tile.tsv", sep="\t", index=False)

nk_tah = t_nonkin[t_nonkin["atlas"] == "Tahoe-100M"].set_index("drug_class")

E2_ROWS = [
    ("Proteasome",    "Proteasome_Inhibitors",                  COL_CRIMSON),
    ("Microtubule",   "Microtubule_Inhibitors",                 COL_CRIMSON),
    ("HDAC",          "HDAC_Inhibitors",                        COL_SCP),
    ("Topoisomerase", "Topoisomerase_DNA_Synthesis_Inhibitors", COL_SCP),
    ("PARP control",  "PosCtrl_PARP_Inhibitors",                COL_COBALT),
    ("Non-oncology",  "NegCtrl_NonOncology_COX_Receptor_Drugs", COL_BASE),
]
E2_COLS = [
    ("ATM",    "ATM_KSEA",    "Stress / DDR", COL_CRIMSON),
    ("ATR",    "ATR_KSEA",    "Stress / DDR", COL_CRIMSON),
    ("MAPK14", "MAPK14_KSEA", "Stress / DDR", COL_CRIMSON),
    ("CDK1",   "CDK1_KSEA",   "Mitotic",      COL_COBALT),
    ("CHEK1",  "CHEK1_KSEA",  "Mitotic",      COL_COBALT),
    ("PLK1",   "PLK1_KSEA",   "Mitotic",      COL_COBALT),
    ("AURKB",  "AURKB_KSEA",  "Mitotic",      COL_COBALT),
]
e2_rows = []
for r_lbl, r_key, r_col in E2_ROWS:
    rw = nk_tah.loc[r_key]
    r_vals = [float(rw[ck]) for _, ck, _, _ in E2_COLS]
    pk_abs = float(np.max(np.abs(r_vals)))
    for (c_lbl, c_key, cg_nm, cg_col), vv in zip(E2_COLS, r_vals):
        e2_rows.append(dict(
            row=r_lbl, col=c_lbl,
            size_val=max(abs(vv) * 14.0, 8.0), color_val=vv,
            col_group=cg_nm, col_group_color=cg_col,
            row_bar=pk_abs, row_bar_color=r_col,
            sig=int(abs(vv) >= 2.2),
        ))
pd.DataFrame(e2_rows).to_csv(D / "E2_nonkinase_controls_dots.tsv", sep="\t", index=False)

MONO_PAL_F1 = {
    "Everolimus":  COL_AMBER,
    "Dabrafenib":  COL_VIOLET,
    "Trametinib":  COL_TEAL,
    "Binimetinib": COL_COBALT,
    "Alpelisib":   "#5C768D",
}
RTK_PAL_F = {
    "ERBB2": COL_CRIMSON,
    "MET":   COL_VIOLET,
    "FGFR2": COL_TEAL,
}
f1_agg = t_dual.groupby(["primary_monotherapy", "top_reactivated_feedback_RTK"], as_index=False)["predicted_dual_blockade_synergy_index"].sum()
f1_rows = []
for mono_nm in ["Everolimus", "Dabrafenib", "Trametinib", "Binimetinib", "Alpelisib"]:
    for rtk_nm in ["ERBB2", "MET", "FGFR2"]:
        sub_m = f1_agg[(f1_agg["primary_monotherapy"] == mono_nm) & (f1_agg["top_reactivated_feedback_RTK"] == rtk_nm)]
        if len(sub_m):
            f1_rows.append(dict(
                source=mono_nm, target=rtk_nm,
                value=float(sub_m["predicted_dual_blockade_synergy_index"].iloc[0]),
                source_color=MONO_PAL_F1.get(mono_nm, COL_COBALT),
                target_color=RTK_PAL_F.get(rtk_nm, COL_CRIMSON),
            ))
pd.DataFrame(f1_rows).to_csv(D / "F1_rtk_rebound_alluvial.tsv", sep="\t", index=False)

f2_rows = []
for _, rw in t_dual.iloc[[0, 1, 2, 3, 4, 6, 8]].iterrows():
    d_full = str(rw["primary_monotherapy"]).split()[0].strip()
    p_full = str(rw["nominated_partner_RTK_inhibitor"]).split()[0].strip()
    f2_rows.append(dict(
        item=f"{d_full} + {p_full}",
        value=float(rw["partner_on_feedback_RTK_KSEA"]),
        base_value=float(rw["monotherapy_feedback_RTK_KSEA"]),
        color=COL_CRIMSON,
        base_color=COL_MRNA,
    ))
pd.DataFrame(f2_rows).to_csv(D / "F2_dual_drug_reversal.tsv", sep="\t", index=False)

r_rep_val = float(r_site_c["primary_stat"])
conc_rep_val = float(r_site_c["direction_concordance_pct"])
n_edges_rep = int(r_site_c["n_units_or_pairs"])

panel_meta = {
    "data/A1_cross_screen_scatter.tsv": {
        "r_text": f"r = {r_rep_val:.3f} ({conc_rep_val:.1f}%)",
        "p_badge": f"n = {n_edges_rep:,}",
    },
    "data/C2_decryptm_potency_quadrant.tsv": {
        "p_badge": fmt_p(p_pec50_wilc),
    },
}
(D / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS6 prep.py complete.")
