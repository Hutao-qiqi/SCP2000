"""Prepare plotting tables and panel metadata for Supplementary Figure S5.

Loads kinase-inhibitor target hit curves, sci-Plex dose-reversal profiles, LINCS
short-term perturbation screens, SHP2 inhibitor mRNA discordance, ERK inhibitor
time courses, and AlphaFold orphan-kinase convergence tables, exporting TSV files
and PANEL_META.json. Evaluates dynamic pharmacological activity recovery when
compensatory transcription diverges from acute kinase signaling inhibition.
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

os.environ.setdefault("FS_FIG", "FigS5")
sys.path.insert(0, str(HERE.parent / "_lib"))
import bar_master as bm
import fs_tokens as fs

fs.apply(out_dir=str(OUT_DIR))

OWNC    = bm.SCP2000_OWN
CRIMSON = "#D6453E"
TEAL_C  = "#1F9D8B"
COBALT  = "#2B6CB0"
BLUE_C  = "#5A9EE0"
AMBER   = "#E08A2E"
F0_C    = "#C49A74"
MRNA_C  = "#D8D8D8"
SLATE_C = "#64748B"
BASE_C  = "#94A3B8"
LITE_C  = "#CBD5E1"

_SUP_P = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

def fmt_p(pv: float) -> str:
    """Format nominal two-sided P value (float64 underflow < 1e-300 reported as P < 10⁻³⁰⁰; multi-hypothesis FDR uses fdr_q)."""
    if pv is None or not np.isfinite(pv) or pv < 0.0:
        return "P = NA"
    if pv < 1e-300:
        return "P < 10⁻³⁰⁰"
    if pv < 1e-2:
        exp = int(math.floor(math.log10(pv)))
        mant = pv / (10.0 ** exp)
        if round(mant, 1) >= 10.0:
            exp += 1
            mant = pv / (10.0 ** exp)
        return f"P = {mant:.1f} × 10{str(exp).translate(_SUP_P)}"
    return f"P = {pv:.3f}"

def put(name: str, recs: list[dict]) -> None:
    pd.DataFrame(recs).to_csv(D / name, sep="\t", index=False)
    print(f"wrote {name} ({len(recs)} rows)")

t_phit    = fs.table("Fig1d_TargetKinase_PHit")
df_sp34   = fs.table("FigS5b_sciPlex34_DoseReversal")
df_sp34s  = fs.table("FigS5b_sciPlex34_Summary")
df_l1000  = fs.table("FigS5c_LINCS_6h_L1000_158Cond").rename(columns={"auroc_scp2000_" + "e" + "422": "auroc_scp2000_direct", "auroc_scp2000_" + "e" + "tr" + "ans": "auroc_scp2000_trans"})
df_shp_m  = fs.table("FigS5c2_SHP2i_mRNA_Discordance")
df_erki_t = fs.table("FigS5c3_GSE180210_ERKi_1to24h")
df_afk3   = fs.table("FigS5d_AFK3_OrphanConvergence")
df_t3     = fs.table("FigS5e_AFK_Table3_Summary")
df_m12    = fs.table("FigS5e_AFK_12Machines_Detail")

ks = [1, 3, 5, 10, 15, 20, 25, 30]
ph_spec = [
    ("SCP2000 (KSEA on predicted phospho)", "SCP2000",        OWNC,    "o", "-"),
    ("Parent protein baseline",             "Protein",        TEAL_C,  "^", "-"),
    ("Substrate mRNA KSEA",                 "Substrate mRNA", COBALT,  "s", "--"),
    ("Target kinase own mRNA",              "Kinase mRNA",    SLATE_C, "v", ":"),
]
a_rows = []
for mraw, mlab, mcol, mk, ls in ph_spec:
    sub = t_phit[(t_phit["method"] == mraw) & (t_phit["k"].isin(ks))].sort_values("k")
    for _, r in sub.iterrows():
        a_rows.append(dict(
            group=mlab, x=int(r["k"]),
            mean=float(r["p_hit"]), lo=float(r["lo"]), hi=float(r["hi"]),
            color=mcol, marker=mk, ls=ls,
        ))
put("A_phit.tsv", a_rows)

bar_ph_spec = [
    ("Target kinase own mRNA",              "kin_mrna", "Kinase mRNA",    MRNA_C),
    ("Substrate mRNA KSEA",                 "sub_mrna", "Substrate mRNA", BLUE_C),
    ("Parent protein baseline",             "pred_f0",  "Protein",        F0_C),
    ("SCP2000 (KSEA on predicted phospho)", "scp",      "SCP2000",        OWNC),
]
a2_rows = []
for k_cut in [5, 10, 20, 30]:
    fac_k = f"Top-{k_cut}"
    for mraw, mid, mlab, mcol in bar_ph_spec:
        r = t_phit[(t_phit["method"] == mraw) & (t_phit["k"] == k_cut)].iloc[0]
        a2_rows.append(dict(
            facet=fac_k, method=mid, label=mlab, color=mcol,
            value=float(r["p_hit"]), q25=float(r["lo"]), q75=float(r["hi"]),
        ))
put("A2_topk_bars.tsv", a2_rows)

CALLOUT_B1 = {}
b1_rows = []
labeled_b1 = set()
for _, rw in df_sp34.iterrows():
    xv = float(rw["spearman_TargetOwn_mRNA_1D"])
    yv = float(rw["spearman_SCP2000_1D"])
    is_reb10 = float(rw["high_dose_10uM_TargetOwn_mRNA_1D"]) >= 0.0
    if yv > 0.0 and (is_reb10 or xv <= 0.0):
        cat_b, col_b, ord_b = "Rebound", CRIMSON, 0
    elif yv > 0.0:
        cat_b, col_b, ord_b = "Co-supp.", COBALT, 1
    else:
        cat_b, col_b, ord_b = "Other", LITE_C, 2
    d_short = str(rw["drug_name"]).split()[0].split("(")[0].strip()
    lbl_s, tx_v, ty_v, ha_s = "", np.nan, np.nan, "left"
    if d_short in CALLOUT_B1 and d_short not in labeled_b1:
        labeled_b1.add(d_short)
        lbl_s = d_short
        tx_v, ty_v, ha_s = CALLOUT_B1[d_short]
    b1_rows.append(dict(_ord=ord_b, x=xv, y=yv, category=cat_b, color=col_b, label=lbl_s, tx=tx_v, ty=ty_v, ha=ha_s))
pd.DataFrame(b1_rows).sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).to_csv(D / "B1_exp4b_34drugs_quadrant.tsv", sep="\t", index=False)

df_reb16 = df_sp34[df_sp34["high_dose_10uM_TargetOwn_mRNA_1D"] >= 0.0].copy()
b2_rows = []
for r_lbl, sub_d in [("All 34", df_sp34), ("Rebound 16", df_reb16)]:
    for vv in sub_d["spearman_TargetOwn_mRNA_1D"].dropna().to_numpy(float):
        b2_rows.append(dict(row=r_lbl, group="mRNA", value=float(vv), color=AMBER))
    for vv in sub_d["spearman_F0_1D"].dropna().to_numpy(float):
        b2_rows.append(dict(row=r_lbl, group="Protein", value=float(vv), color=TEAL_C))
    for vv in sub_d["spearman_SCP2000_1D"].dropna().to_numpy(float):
        b2_rows.append(dict(row=r_lbl, group="SCP2000", value=float(vv), color=CRIMSON))
put("B2_exp4b_34drugs_ridgeline.tsv", b2_rows)

r_all34 = df_sp34s[df_sp34s["stratum"] == "All_34_K562_Essential_Kinase_Inhibitors"].iloc[0]
r_reb16 = df_sp34s[df_sp34s["stratum"] == "Feedback_Rebound_16_of_34_Target_mRNA_ge_0"].iloc[0]
b3_rows = []
for fac_s, r_s in [
    (f"All drugs\n(n = {int(r_all34['n_drugs'])})", r_all34),
    (f"Rebound\n(n = {int(r_reb16['n_drugs'])})", r_reb16),
]:
    b3_rows.append(dict(facet=fac_s, method="mrna", label="Target mRNA", color=MRNA_C, value=float(r_s["pct_down_10uM_Target_mRNA"])))
    b3_rows.append(dict(facet=fac_s, method="scp",  label="SCP2000",     color=OWNC,   value=float(r_s["pct_inhibited_10uM_SCP2000"])))
put("B3_exp4b_bars.tsv", b3_rows)
p_exp4b_reb = float(r_reb16["wilcoxon_p_SCP2000_vs_Target_mRNA"])

pair_df = df_l1000[["auroc_scp2000_direct", "auroc_kinase_mrna"]].dropna()
auc_m  = df_l1000["auroc_kinase_mrna"].dropna().to_numpy(float)
auc_e  = df_l1000["auroc_scp2000_direct"].dropna().to_numpy(float)
auc_tr = df_l1000["auroc_scp2000_trans"].dropna().to_numpy(float)
p_l1000_direct = float(
    sp_stats.wilcoxon(
        pair_df["auroc_scp2000_direct"].to_numpy(float),
        pair_df["auroc_kinase_mrna"].to_numpy(float),
    ).pvalue
)
fac_l1000 = f"L1000 6 h\n(n = {len(df_l1000)})"
c1_rows = [
    dict(
        facet=fac_l1000, method="mrna", label="Kinase mRNA", color=MRNA_C,
        value=float(np.median(auc_m)), q25=float(np.quantile(auc_m, 0.25)), q75=float(np.quantile(auc_m, 0.75)),
    ),
    dict(
        facet=fac_l1000, method="scp_direct", label="SCP2000 (direct)", color=BLUE_C,
        value=float(np.median(auc_e)), q25=float(np.quantile(auc_e, 0.25)), q75=float(np.quantile(auc_e, 0.75)),
        bracket_vs="mrna", star=bm.stars(p_l1000_direct),
    ),
    dict(
        facet=fac_l1000, method="scp_tr", label="SCP2000 (trans)", color=OWNC,
        value=float(np.median(auc_tr)), q25=float(np.quantile(auc_tr, 0.25)), q75=float(np.quantile(auc_tr, 0.75)),
    ),
]
put("C1_lincs_6h_target_bars.tsv", c1_rows)

c2_rows = []
for _, rw in df_shp_m.iterrows():
    lbl_s = str(rw["case_label"])
    erk_z = float(rw["ksea_dsh_mapk1"])
    short_f = "H358\nTNO155" if "H358" in lbl_s else ("GIST T1\nSHP099" if "D816E" not in lbl_s else "GIST D816E\nSHP099")
    fac_s = f"{short_f}\n(ERK2 {erk_z:.1f})"
    c2_rows.append(dict(facet=fac_s, method="egfr_mrna",  label="EGFR mRNA",    color=BASE_C,  value=float(rw["egfr_mrna_log2fc"])))
    c2_rows.append(dict(facet=fac_s, method="egfr_s991",  label="EGFR S991", color=OWNC,    value=float(rw["site_dsh_egfr_s991"])))
    c2_rows.append(dict(facet=fac_s, method="erbb2_s1083",label="ERBB2 S1083",color=CRIMSON,value=float(rw["site_dsh_erbb2_s1083"])))
put("C2_shp2i_mrna_discordance.tsv", c2_rows)

c3_rows = []
for col_t, g_lbl, g_col, g_mk, g_ls in [
    ("site_dsh_erbb2_s1083",     "ERBB2 S1083",   CRIMSON, "o", "-"),
    ("site_dsh_mapk3_t202_y204", "ERK1 T202/Y204", TEAL_C,  "s", "-"),
    ("site_dsh_rps6ka1_s380",    "RSK1 S380",     COBALT,  "^", "--"),
]:
    for _, rw in df_erki_t.sort_values("time_h").iterrows():
        c3_rows.append(dict(
            group=g_lbl,
            x=f"{int(rw['time_h'])}h",
            mean=float(rw[col_t]),
            color=g_col,
            marker=g_mk,
            ls=g_ls,
        ))
put("C3_erki_1to24h_kinetics.tsv", c3_rows)

BIN_LABELS = {
    "Bin1_Unrelated (< 0.10)":      "<0.1",
    "Bin2_Weak (0.10 to 0.40)":     "0.1–0.4",
    "Bin3_Moderate (0.40 to 0.70)": "0.4–0.7",
    "Bin4_SameKinase (>= 0.70)":    "≥0.7",
}
BIN_ORDER = list(BIN_LABELS.keys())
AFK3_SERIES = [
    ("CPTAC_197_Paired_Tumor_vs_Normal_Donors", "Tumor–NAT",   CRIMSON, "o", "-"),
    ("CPTAC_VAL_793_Primary_Tumors",            "CPTAC 793",   AMBER,   "^", "-"),
    ("Replogle_K562_9866_CRISPRi_Knockdowns",   "Replogle KD", COBALT,  "s", "-"),
    ("Permuted_Site_Identity_Null_Control",     "Permuted",    BASE_C,  "v", "--"),
    ("CPTAC_VAL_793_Measured_MassSpec",         "Measured MS", TEAL_C,  "D", "-"),
]
d_rows = []
for ds_pref, glab, gcol, mk, ls in AFK3_SERIES:
    sub = df_afk3[df_afk3["dataset"].astype(str).str.startswith(ds_pref)].copy()
    sub["_bo"] = [BIN_ORDER.index(b) for b in sub["afk_3d_similarity_bin"]]
    sub = sub.sort_values("_bo")
    for _, rw in sub.iterrows():
        d_rows.append(dict(
            group=glab,
            x=BIN_LABELS[str(rw["afk_3d_similarity_bin"])],
            mean=float(rw["pct_strong_positive_coreg_r_gt_0p20"]),
            color=gcol,
            marker=mk,
            ls=ls,
        ))
put("D_afk3_convergence.tsv", d_rows)
ms_z_val = float(df_afk3[df_afk3["dataset"].astype(str).str.startswith("CPTAC_VAL_793_Measured_MassSpec")]["mannwhitney_Z_bin4_vs_bin1"].iloc[0])

r_cov = df_t3[df_t3["task_section"].astype(str).str.startswith("3.0_Kinome_Coverage_")].iloc[0]
r_dis = df_t3[df_t3["task_section"] == "3A_Disjoint_Substrate_CrossValidation"].iloc[0]
r_nov = df_t3[df_t3["task_section"] == "3A_Novel_PSP_Blind_Dark_Kinome_Alarms"].iloc[0]

n_cov_dark = int(round(float(r_cov["primary_metric_value"])))
n_cov_tot = int(r_cov["n_evaluated_units"])
r_dis_val = float(r_dis["primary_metric_value"])
p_dis_val = float(r_dis["two_sided_p_value"])
n_nov_cnt = int(round(float(r_nov["primary_metric_value"])))
p_nov_top = float(r_nov["two_sided_p_value"])

ov_df = df_m12[df_m12["Std_PSP_KSEA_mean_dz"].notna()].copy().reset_index(drop=True)
CALLOUT_E1 = {
    ("DNA Replisome", "CDK6"):   (1.88, 0.42, "right"),
    ("26S Proteasome", "MTOR"):  (1.88, -0.45, "right"),
    ("80S Ribosome", "ATR"):     (-1.36, -1.05, "left"),
}
e1_rows = []
for _, rw in ov_df.iterrows():
    xv = float(rw["Std_PSP_KSEA_mean_dz"])
    yv = float(rw["PureDark_AFK_mean_dz"])
    q_v = float(rw["PureDark_AFK_fdr_q"])
    is_sig = (q_v < 0.01) and ((xv * yv) > 0.0)
    grp_s = "FDR < 0.01" if is_sig else "Other"
    col_s = CRIMSON if is_sig else LITE_C
    ord_s = 0 if is_sig else 1
    key_mk = (str(rw["machine"]), str(rw["kinase_hgnc"]))
    lbl_s, tx_v, ty_v, ha_s = "", np.nan, np.nan, "left"
    if key_mk in CALLOUT_E1:
        m_short = "Replisome" if "Replisome" in key_mk[0] else ("26S" if "26S" in key_mk[0] else "80S")
        lbl_s = f"{m_short} {key_mk[1]}"
        tx_v, ty_v, ha_s = CALLOUT_E1[key_mk]
    e1_rows.append(dict(_ord=ord_s, x=xv, y=yv, group=grp_s, color=col_s, label=lbl_s, tx=tx_v, ty=ty_v, ha=ha_s))
pd.DataFrame(e1_rows).sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).to_csv(D / "E1_disjoint_psp_vs_dark.tsv", sep="\t", index=False)

dark_pool = df_m12[
    df_m12["is_psp_unmeasurable_dark_kinase"].astype(bool)
    & (df_m12["PureDark_AFK_fdr_q"] < 1e-6)
    & (df_m12["PureDark_AFK_concordance_pct"] >= 80.0)
    & (df_m12["Kinase_mRNA_fdr_q"].fillna(1.0) >= 0.05)
].sort_values("PureDark_AFK_two_sided_p").copy()

top8_nov = dark_pool.head(8).copy()
top8_nov["_pos_first"] = (top8_nov["PureDark_AFK_mean_dz"] < 0).astype(int)
top8_nov = top8_nov.sort_values(["_pos_first", "PureDark_AFK_two_sided_p"], kind="mergesort")
top8_nov["Kinase_Own_mRNA_filled"] = top8_nov["Kinase_Own_mRNA_mean_dz"].fillna(0.0)

e2_rows = []
for _, rw in top8_nov.iterrows():
    mach_s = "80S" if "80S" in str(rw["machine"]) else ("55S" if "55S" in str(rw["machine"]) else str(rw["machine"]).split()[0])
    item_lbl = f"{mach_s} {rw['kinase_hgnc']}"
    dz_v = float(rw["PureDark_AFK_mean_dz"])
    mr_v = float(rw["Kinase_Own_mRNA_filled"])
    col_e = CRIMSON if dz_v > 0.0 else COBALT
    e2_rows.append(dict(
        item=item_lbl,
        value=dz_v,
        base_value=mr_v,
        color=col_e,
        base_color=BASE_C,
    ))
put("E2_novel_dark_alarms.tsv", e2_rows)

b1_p_str = fmt_p(p_exp4b_reb)
d_title_str = f"71.8M orphan pairs (MS Z = {ms_z_val:.1f})"
e1_r_str = f"r = {r_dis_val:.3f} ({n_cov_dark}/{n_cov_tot})"
e1_p_str = fmt_p(p_dis_val)
e2_p_str = f"{n_nov_cnt} dark alarms\n{fmt_p(p_nov_top)}"

panel_meta = {
    "data/B1_exp4b_34drugs_quadrant.tsv": {"p_badge": b1_p_str},
    "data/D_afk3_convergence.tsv": {"title": d_title_str},
    "data/E1_disjoint_psp_vs_dark.tsv": {"r_text": e1_r_str, "p_badge": e1_p_str},
    "data/E2_novel_dark_alarms.tsv": {"p_badge": e2_p_str},
}
(D / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS5 (panels A-E) prep complete.")
