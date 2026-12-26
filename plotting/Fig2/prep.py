"""Prepares tabular panel inputs and dynamic metadata for Figure 2 from archived evaluation tables without plotting. Integrates Perturb-seq gene-by-substrate pairs, acute mass spectrometry and pure-RNA kinetic readouts, decryptM dose-response curves, cross-modal spectra, sci-Plex drug perturbations, complex subunit alarms, escape funnels, drug-combination forests, and AlphaFold structural scores to support perturbation-level mechanistic benchmarking."""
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

os.environ.setdefault("FS_FIG", "Fig2")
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
COL_DARK_SLATE = "#475569"
COL_BASE = "#94A3B8"
COL_LITE = "#CBD5E1"

def is_true(val) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")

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

t_pmat = fs.table("Fig2c_PerturbSeq_GeneBySubstrate_Matrix")
t_pairs1680 = fs.table("Fig2a_Day6_1680_Pairs")

t_b1_ms = fs.table("Fig2b1_AcuteMS_Vertical3Tier")
t_b2a_4h = fs.table("Fig2b2a_PureRNA_4h_KSEA_Dsh")
t_b2b_24h = fs.table("Fig2b2b_PureRNA_24h_ERKi_SiteDD")
t_decm_152 = fs.table("Fig2f_decryptM_152_Conds")
t_claims_s = fs.table("Fig2f_28Studies_94Claims")
t_claims_clean = fs.table("Fig2b_94Claims_ZeroOverlap_Split")

t_cm_cont = fs.table("Fig2c_CrossModal_2D_PC1_Contour")
t_cm_spec = fs.table("Fig2c_CrossModal_Spectrum_k8")

t_sciplex = fs.table("Fig2g_sciPlex3_DrugToCRISPRi")
t_sp188 = fs.table("Fig2d_sciPlex3_188Drugs_PerDrug")
t_sp188.to_csv(D / "Fig2d_sciPlex3_188Drugs_PerDrug.tsv", sep="\t", index=False)

t_sub529 = fs.table("Fig2e_529Subunits_14Kinases")
t_mac12 = fs.table("Fig2e_12Machines_Kinase_Alarm")

t_fun_sum = fs.table("Fig2f_Escape_Funnel_Summary")
t_fun_spec = fs.table("Fig2f_Escape_Funnel_Spectrum")
t_fun_allu = fs.table("Fig2f_Escape_Funnel_Alluvial")

t_dc1795 = fs.table("Fig2g_Rebound_DrugComb_1795")
t_af24 = fs.table("Fig2h_AF3_24Complexes_5Seed")

kin_p = t_pmat[t_pmat["enzyme_class"] == "Essential_Kinase_KD"].copy()
pho_p = t_pmat[t_pmat["enzyme_class"] == "Phosphatase_Brake_KD"].copy()
p_bidir = float(sp_stats.mannwhitneyu(kin_p["pred_delta_z_Dshared"], pho_p["pred_delta_z_Dshared"]).pvalue)

a1_rows = []
for kn in ["CDK7", "AURKB", "CHEK1", "WEE1"]:
    ksub = t_pairs1680[t_pairs1680["kinase"] == kn]
    for _, prw in ksub.iterrows():
        a1_rows.append(dict(group=kn, subgroup="Protein", value=float(prw["z_f0"]), color=COL_BASE))
        a1_rows.append(dict(group=kn, subgroup="SCP2000", value=float(prw["z_dshared"]), color=COL_CRIMSON))

for _, prw in t_pairs1680.iterrows():
    a1_rows.append(dict(group="Kinases", subgroup="Protein", value=float(prw["z_f0"]), color=COL_BASE))
    a1_rows.append(dict(group="Kinases", subgroup="SCP2000", value=float(prw["z_dshared"]), color=COL_CRIMSON))

for pn, plbl in [("PPP2R1A", "PPP2R1A"), ("PTEN", "PTEN")]:
    psub = pho_p[pho_p["knockdown_gene"] == pn]
    for _, prw in psub.iterrows():
        a1_rows.append(dict(group=plbl, subgroup="Protein", value=float(prw["ctrl_F0_delta_z"]), color=COL_BASE))
        a1_rows.append(dict(group=plbl, subgroup="SCP2000", value=float(prw["pred_delta_z_Dshared"]), color=COL_CRIMSON))

for _, prw in pho_p.iterrows():
    a1_rows.append(dict(group="Phos.", subgroup="Protein", value=float(prw["ctrl_F0_delta_z"]), color=COL_BASE))
    a1_rows.append(dict(group="Phos.", subgroup="SCP2000", value=float(prw["pred_delta_z_Dshared"]), color=COL_CRIMSON))

pd.DataFrame(a1_rows).to_csv(D / "A1_bidirectional_crispri_box.tsv", sep="\t", index=False)

NODE_STYLE = {
    "Upstream":   ("up",   "EGFR/ERBB2", COL_CRIMSON),
    "Midstream":  ("mid",  "ERK1/2",     COL_TEAL),
    "Downstream": ("down", "RSK1",       COL_COBALT),
}

b1_ms_rows = []
for tier_k, fac_lbl in [
    ("EGFRi", "EGFRi"),
    ("SHP2i", "SHP2i"),
    ("ERKi",  "ERKi"),
]:
    sub_t = t_b1_ms[t_b1_ms["tier"] == tier_k]
    for nlev in ["Upstream", "Midstream", "Downstream"]:
        rw = sub_t[sub_t["node_level"] == nlev].iloc[0]
        mid, mlab, mcol = NODE_STYLE[nlev]
        b1_ms_rows.append(dict(
            facet=fac_lbl, method=mid, label=mlab, color=mcol,
            value=float(rw["ms_log2fc"]),
        ))
pd.DataFrame(b1_ms_rows).to_csv(D / "B1_acute_ms_vertical.tsv", sep="\t", index=False)

b2a_rows = []
for tier_k, fac_lbl in [
    ("EGFRi", "EGFRi"),
    ("SHP2i", "SHP2i"),
    ("SOS1i", "SOS1i"),
]:
    sub_t = t_b2a_4h[t_b2a_4h["tier"] == tier_k]
    for nlev in ["Upstream", "Midstream", "Downstream"]:
        rw = sub_t[sub_t["node_level"] == nlev].iloc[0]
        mid, mlab, mcol = NODE_STYLE[nlev]
        b2a_rows.append(dict(
            facet=fac_lbl, method=mid, label=mlab, color=mcol,
            value=float(rw["value"]),
        ))
pd.DataFrame(b2a_rows).to_csv(D / "B2a_pure_rna_4h_ksea.tsv", sep="\t", index=False)

b2b_rows = []
for nlev in ["Upstream", "Midstream", "Downstream"]:
    rw = t_b2b_24h[t_b2b_24h["node_level"] == nlev].iloc[0]
    mid, mlab, mcol = NODE_STYLE[nlev]
    b2b_rows.append(dict(
        facet="ERKi", method=mid, label=mlab, color=mcol,
        value=float(rw["site_dsh"]),
    ))
pd.DataFrame(b2b_rows).to_csv(D / "B2b_pure_rna_24h_erki.tsv", sep="\t", index=False)

prim_152 = t_decm_152[t_decm_152["is_primary_pair"].apply(is_true)].copy()
CURVE_DOSES = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
DRUG_4 = [
    ("Dasatinib",  "Dasatinib",  COL_CRIMSON, "o", "-"),
    ("Pictilisib", "Pictilisib", COL_AMBER,   "s", "-"),
    ("MK2206",     "MK-2206",    COL_COBALT,  "^", "-"),
    ("PD325901",   "PD325901",   COL_TEAL,    "D", "-"),
]
b3_rows = []
for dk, dlbl, dcol, dmk, dls in DRUG_4:
    sub_d = prim_152[prim_152["decryptm_drug"] == dk]
    for dm in CURVE_DOSES:
        lx = round(math.log10(dm), 1)
        m_d = np.abs(np.log10(sub_d["dose_molar"].to_numpy(float)) - lx) < 0.28
        vv = sub_d.loc[m_d, "kinase_AUROC_v2"].dropna().to_numpy(float)
        if len(vv):
            b3_rows.append(dict(group=dlbl, x=lx, mean=float(np.mean(vv)),
                                lo=np.nan, hi=np.nan, color=dcol, marker=dmk, ls=dls, filled=1))

for dm in CURVE_DOSES:
    lx = round(math.log10(dm), 1)
    m_all = np.abs(np.log10(prim_152["dose_molar"].to_numpy(float)) - lx) < 0.28
    vm = prim_152.loc[m_all, "kinase_AUROC_mRNA"].dropna().to_numpy(float)
    if len(vm):
        q25_m, q75_m = np.percentile(vm, [25, 75])
        b3_rows.append(dict(group="mRNA", x=lx, mean=float(np.median(vm)),
                            lo=float(q25_m), hi=float(q75_m), color=COL_SLATE, marker="o", ls="--", filled=0))
pd.DataFrame(b3_rows).to_csv(D / "B3_decryptm_4curves.tsv", sep="\t", index=False)

f_bar_rows = []
for m_lbl, m_key, m_col in [
    ("PROGENy", "progeny", COL_BASE),
    ("ssGSEA",  "ssgsea",  COL_AMBER),
    ("SCP2000", "scp2000", COL_CRIMSON),
]:
    sub_m = t_claims_s[t_claims_s["method_key"] == m_key]
    for _, rw_c in sub_m.iterrows():
        f_bar_rows.append(dict(
            claim_stratum=str(rw_c["stratum"]) if "stratum" in rw_c.index else str(rw_c.get("claim_stratum", "")),
            group=m_lbl,
            subgroup=m_lbl,
            value=round(100.0 * float(rw_c["replication_rate"]), 2),
            color=m_col,
        ))
    sub_z = t_claims_clean[t_claims_clean["method_key"] == m_key]
    for _, rw_z in sub_z.iterrows():
        if str(rw_z["stratum"]) == "Strictly_Zero_Overlap_External_24":
            f_bar_rows.append(dict(
                claim_stratum=str(rw_z["stratum"]),
                group=m_lbl,
                subgroup=m_lbl,
                value=round(100.0 * float(rw_z["replication_rate"]), 2),
                color=m_col,
            ))
pd.DataFrame(f_bar_rows).to_csv(D / "F_94claims_rep_bars.tsv", sep="\t", index=False)

c1_clean = t_cm_cont.copy()
c1_clean["space"] = c1_clean["space"].astype(str).str.replace("\u2212", "-", regex=False).replace({
    "Total Y (+F0)":   "Total phospho",
    "Pure D = Y - F0": "Catalytic phospho",
})
c1_clean.to_csv(D / "C1_crossmodal_contour.tsv", sep="\t", index=False)

c2_clean = t_cm_spec.copy()
c2_clean["group"] = c2_clean["group"].replace({
    "Pure D (33k)":  "Catalytic",
    "404 kinases":   "Kinases",
    "Total Y (+F0)": "Total",
    "mRNA (7.8k)":   "mRNA",
})
c2_clean.to_csv(D / "C2_crossmodal_spectrum_k8.tsv", sep="\t", index=False)

sp72 = t_sp188[
    (t_sp188["eval_status"] == "EVALUATED_K562_ESSENTIAL_TARGET")
    & t_sp188["AUROC_v2_33k_K562Essential"].notna()
    & t_sp188["AUROC_RNACMap_K562Essential"].notna()
].copy()
sp72["clean_drug"] = sp72["product_name"].astype(str).map(lambda s: (s.split("(")[0].strip() or s.strip()).split()[0])
sp34 = sp72[sp72["is_kinase_target"].apply(is_true)].copy()

CALLOUT_D1 = {}
labeled_d1 = set()
d1_rows = []
for _, rw in sp34.sort_values("AUROC_v2_33k_K562Essential", ascending=False).iterrows():
    xv = float(rw["AUROC_RNACMap_K562Essential"])
    yv = float(rw["AUROC_v2_33k_K562Essential"])
    cat_d, col_d, ord_d = ("SCP2000", COL_CRIMSON, 0) if yv > xv else ("mRNA", COL_LITE, 1)
    dnm = str(rw["clean_drug"])
    lbl_s, tx_v, ty_v, ha_s = "", np.nan, np.nan, "left"
    if dnm in CALLOUT_D1 and dnm not in labeled_d1 and yv > xv:
        labeled_d1.add(dnm)
        lbl_s = dnm
        tx_v, ty_v, ha_s = CALLOUT_D1[dnm]
    d1_rows.append(dict(_ord=ord_d, x=xv, y=yv, category=cat_d, color=col_d, label=lbl_s, tx=tx_v, ty=ty_v, ha=ha_s))
pd.DataFrame(d1_rows).sort_values("_ord", kind="mergesort").drop(columns=["_ord"]).to_csv(D / "D1_sciplex34_quadrant.tsv", sep="\t", index=False)

d2_rows = []
for g_lbl, sub_sp in [
    ("Kinase drugs", sp34),
    ("All drugs",    sp72),
]:
    for sg_lbl, col_nm, sg_col in [
        ("mRNA",    "AUROC_RNACMap_K562Essential",       COL_AMBER),
        ("Protein", "AUROC_ParentProtein_K562Essential", COL_COBALT),
        ("SCP2000", "AUROC_v2_33k_K562Essential",        COL_CRIMSON),
    ]:
        for vv in sub_sp[col_nm].dropna().to_numpy(float):
            d2_rows.append(dict(
                group=g_lbl, subgroup=sg_lbl, value=float(vv),
                color=sg_col,
            ))
pd.DataFrame(d2_rows).to_csv(D / "D2_sciplex_box_summary.tsv", sep="\t", index=False)
ref_auroc = float(t_sciplex.loc[t_sciplex["role"] == "MAIN_BENCHMARK", "AUROC_Predicted_Phosphorylation_33k"].iloc[0])
if abs(float(sp34["AUROC_v2_33k_K562Essential"].median()) - ref_auroc) >= 1e-3:
    raise ValueError("K562 essentiality median AUROC mismatch against reference summary")
p_sp34 = float(sp_stats.wilcoxon(
    sp34["AUROC_v2_33k_K562Essential"].to_numpy(float),
    sp34["AUROC_RNACMap_K562Essential"].to_numpy(float),
    alternative="two-sided",
).pvalue)

e1_clean = t_sub529.copy()
e1_clean["module"] = e1_clean["module"].replace({"CellCycle": "Cell cycle"})
e1_clean.to_csv(D / "E1_529subunits_heatmap.tsv", sep="\t", index=False)

MOD_NORM_MAP = {
    "Ribotoxic / ISR":    "Ribotoxic",
    "Ribotoxic":          "Ribotoxic",
    "Autophagy / Death":  "Autophagy",
    "Autophagy":          "Autophagy",
    "Stress / Metabolic": "Metabolic",
    "Metabolic":          "Metabolic",
    "Cell-cycle Arrest":  "Cell cycle",
    "CellCycle":          "Cell cycle",
    "Cell cycle":         "Cell cycle",
}
MOD_COLOR_MAP = {
    "Ribotoxic":  COL_CRIMSON,
    "Autophagy":  COL_VIOLET,
    "Metabolic":  COL_AMBER,
    "Cell cycle": COL_COBALT,
}
UNIFIED_14_KIN = [
    "TAOK3", "IRAK1", "JAK1", "EIF2AK1", "MKNK2",
    "PINK1", "ULK1", "MAP3K11", "RIPK3",
    "WNK4", "MAP3K15",
    "TTK", "PLK4", "SRPK1",
]
sub_m14 = t_mac12[t_mac12["kinase"].isin(UNIFIED_14_KIN)].copy()
sub_m14["kinase"] = pd.Categorical(sub_m14["kinase"], categories=UNIFIED_14_KIN, ordered=True)
sub_m14 = sub_m14.sort_values(["row_label", "kinase"], kind="mergesort")
mac_order = list(dict.fromkeys(t_mac12["row_label"]))
e2_rows = []
for rlbl in mac_order:
    gdf = sub_m14[sub_m14["row_label"] == rlbl].set_index("kinase")
    for kn in UNIFIED_14_KIN:
        rw = gdf.loc[kn]
        cg_raw = str(rw["col_group"])
        cg_lbl = MOD_NORM_MAP.get(cg_raw, cg_raw)
        e2_rows.append(dict(
            row=rlbl.split(" (")[0],
            col=kn,
            size_val=float(rw["concordance_pct"]),
            color_val=float(rw["mean_dz"]),
            col_group=cg_lbl,
            col_group_color=MOD_COLOR_MAP.get(cg_lbl, COL_COBALT),
            sig=int(rw["sig_fdr05"]),
            row_bar=float(rw["peak_abs_dz"]),
            row_bar_color=COL_CRIMSON if float(rw["peak_abs_dz"]) >= 1.5 else COL_COBALT,
        ))
pd.DataFrame(e2_rows).to_csv(D / "E2_12machines_dotplot.tsv", sep="\t", index=False)

FUN_STYLE = [
    ("Kinases",   COL_CRIMSON, "o", "-",  1, "24 h Kinase KSEA"),
    ("Catalytic", COL_COBALT,  "s", "-",  1, "24 h Pure D (33k)"),
    ("Total",     COL_AMBER,   "^", "--", 0, "24 h Total Y (+F0)"),
    ("mRNA",      COL_SLATE,   "D", "--", 0, "24 h Raw mRNA"),
]
f1_rows = []
for dlbl, rcol, rmk, rls, rfill, raw_k in FUN_STYLE:
    sub_fs = t_fun_spec[t_fun_spec["regime"] == raw_k].sort_values("mode_k")
    for _, srw in sub_fs.iterrows():
        f1_rows.append(dict(
            group=dlbl, x=int(srw["mode_k"]), mean=float(srw["cum_var_pct"]),
            color=rcol, marker=rmk, ls=rls, filled=int(rfill),
        ))
pd.DataFrame(f1_rows).to_csv(D / "F1_escape_funnel_spectrum.tsv", sep="\t", index=False)

MOA_PAL_F2 = {
    "EGFR":   COL_COBALT,
    "KRAS":   COL_TEAL,
    "MEK":    COL_CRIMSON,
    "mTOR":   COL_AMBER,
    "CDK4/6": COL_VIOLET,
}
MOA_MAP_F2 = [
    ("EGFR/ERBBi", "EGFR"),
    ("KRAS/RASi",  "KRAS"),
    ("MEK/RAFi",   "MEK"),
    ("PI3K/mTORi", "mTOR"),
    ("CDK4/6i",    "CDK4/6"),
]
HUB_MAP_F2 = [
    ("Chromatin",    "Chrom.",  COL_COBALT),
    ("Stress/DDR",   "Stress",  COL_TEAL),
    ("NF-κB/Metab.", "NF-κB",   COL_AMBER),
    ("FOXO",         "FOXO",    COL_CRIMSON),
]
f2_rows = []
for sc_raw, sc_short in MOA_MAP_F2:
    for tc_raw, tc_short, tc_col in HUB_MAP_F2:
        sub_a = t_fun_allu[(t_fun_allu["src_moa"] == sc_raw) & (t_fun_allu["escape_hub"] == tc_raw)]
        if len(sub_a):
            f2_rows.append(dict(
                source=sc_short, target=tc_short,
                value=float(sub_a["total_cell_line_hits"].iloc[0]),
                source_color=MOA_PAL_F2[sc_short], target_color=tc_col,
            ))
pd.DataFrame(f2_rows).to_csv(D / "F2_escape_funnel_alluvial.tsv", sep="\t", index=False)

def mean_ci95_determin(arr: np.ndarray) -> tuple[float, float, float]:
    mu = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    z95 = float(sp_stats.norm.ppf(0.975))
    return mu, mu - z95 * se, mu + z95 * se

def fmt_p_col(pv: float) -> str:
    if pv is None or not np.isfinite(pv) or pv < 0.0:
        return "NA"
    if pv < 1e-300:
        return "<1e-300"
    if pv < 1e-3:
        exp = int(math.floor(math.log10(pv)))
        mant = pv / (10.0 ** exp)
        return f"{mant:.1f}e{exp}"
    return f"{pv:.3f}"

hit_p = t_dc1795["direct_rebound_kinase_blockade"].apply(is_true)
hit_m = t_dc1795["base1_kmrna_direct_hit"].apply(is_true)
hit_g = t_dc1795["base2_progeny_direct_hit"].apply(is_true)
rest_neither = (~hit_p) & (~hit_m)

G_GROUPS = [
    ("SCP2000 only (130)", hit_p & (~hit_m), rest_neither, COL_CRIMSON,    False),
    ("SCP2000 all (426)",  hit_p,            rest_neither, COL_SCP,        False),
    ("Both (296)",         hit_p & hit_m,    rest_neither, COL_AMBER,      False),
    ("mRNA only (247)",    (~hit_p) & hit_m, rest_neither, COL_BASE,       False),
    ("mRNA all (543)",     hit_m,            rest_neither, COL_SLATE,      False),
    ("PROGENy (240)",      hit_g,            rest_neither, COL_BASE,       False),
    ("Neither (1,122)",    rest_neither,     rest_neither, COL_DARK_SLATE, True),
]
g_rows = []
for g_lbl, msk_g, msk_ref, g_col, is_ref_r in G_GROUPS:
    for ep_nm, col_s in [("Bliss", "synergy_bliss"), ("ZIP", "synergy_zip")]:
        arr_g = t_dc1795.loc[msk_g, col_s].dropna().to_numpy(float)
        arr_ref = t_dc1795.loc[msk_ref, col_s].dropna().to_numpy(float)
        mu, lo, hi = mean_ci95_determin(arr_g)
        pv_row = float(sp_stats.mannwhitneyu(arr_g, arr_ref, alternative="two-sided").pvalue) if len(arr_ref) else 1.0
        ptxt_s = "ref." if is_ref_r else fmt_p_col(pv_row)
        g_rows.append(dict(endpoint=ep_nm, item=g_lbl, hr=mu, lo=lo, hi=hi, color=g_col, p_val=pv_row, p_text=ptxt_s))
pd.DataFrame(g_rows).to_csv(D / "G_drugcomb_dual_forest.tsv", sep="\t", index=False)

REBOUND_8_CIDS = [
    "d01_dnmt3b_s98_ywhaz",
    "n03_prkaa1_s496_ywhaz",
    "n01_tfeb_s466_ywhaz",
    "d04_nfia_s300_ywhaz",
    "u14_stat5a_s780_ywhaz",
    "n09_dnmt1_s154_pin1",
    "n10_brca1_s1191_pin1",
    "d06_dnmt3a_s75_pin1",
]
af_sub8 = t_af24.set_index("case_id").loc[REBOUND_8_CIDS].reset_index()
H1_CALLOUTS = {
    "d01_dnmt3b_s98_ywhaz": ("DNMT3B S98*", 0.52, 0.88, "left"),
    "n03_prkaa1_s496_ywhaz": ("AMPK1 S496", 0.08, 0.86, "left"),
    "d04_nfia_s300_ywhaz": ("NFIA S300*", 0.50, 0.72, "left"),
    "d06_dnmt3a_s75_pin1": ("DNMT3A S75*", 0.44, 0.44, "left"),
}
h1_rows = []
for _, rw in af_sub8.iterrows():
    cid_a = str(rw["case_id"])
    lbl_a, tx_a, ty_a, ha_a = H1_CALLOUTS.get(cid_a, ("", np.nan, np.nan, "left"))
    is_dark = cid_a.startswith("d0")
    h1_rows.append(dict(
        x=round(float(rw["iptm_wt_mean"]), 4),
        y=round(float(rw["iptm_ptm_mean"]), 4),
        category="Dark" if is_dark else "Known",
        color=COL_CRIMSON if is_dark else COL_AMBER,
        label=lbl_a, tx=tx_a, ty=ty_a, ha=ha_a,
    ))
pd.DataFrame(h1_rows).to_csv(D / "H1_af3_iptm_lollipop.tsv", sep="\t", index=False)

keff_d = float(t_fun_sum.loc[t_fun_sum["regime"] == "24 h Pure D (33k)", "k_eff_pr"].iloc[0])
keff_y = float(t_fun_sum.loc[t_fun_sum["regime"] == "24 h Total Y (+F0)", "k_eff_pr"].iloc[0])

panel_meta = {
    "data/A1_bidirectional_crispri_box.tsv": {
        "p_badge": fmt_p(p_bidir),
    },
    "data/D1_sciplex34_quadrant.tsv": {
        "p_badge": fmt_p(p_sp34),
    },
    "data/E1_529subunits_heatmap.tsv": {
        "track_labels": ["Complex", "Depletion", "Active sites"],
        "track_legend": [
            ["Ribosome",     "#D6453E"],
            ["Mediator",     "#6C5CE7"],
            ["Integrator",   "#9F7AEA"],
            ["Pol II",       "#C084FC"],
            ["Proteasome",   "#E08A2E"],
            ["V-ATPase",     "#F6AD55"],
            ["Initiation",   "#F28B82"],
            ["Spliceosome",  "#60A5FA"],
            ["Replisome",    "#2B6CB0"],
            ["Chaperonin",   "#B7791F"],
            ["Mitoribosome", "#1F9D8B"],
            ["OXPHOS",       "#68D391"],
        ],
    },
}
(D / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print(f"Final Fig2 prep.py complete (k_eff {keff_y:.2f}->{keff_d:.2f}).")
