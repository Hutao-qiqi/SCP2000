#!/usr/bin/env python3
"""Prepare plotting tables and panel metadata for Supplementary Figure S9.

Loads multi-stratum wiring controls, blind active-site scatter data, substrate-library
and paralog benchmarks, copy-number and tumor-suppressor dosage decompositions,
dark-kinome cross-validation, DepMap, BeatAML, MEK-inhibitor, genomic-instability,
and PARP-inhibitor sensitivity tables, exporting TSV files and PANEL_META.json. Evaluates
genotype-to-signaling translation, pathway buffering, and therapeutic stratification across cancers.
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

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR = HERE / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS9")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs  # noqa: E402

C_CRIM = "#D64550"
C_TEAL = "#1F9D8B"
C_VIOL = "#6C5CE7"
C_AMB = "#E08A2E"
C_BLUE = "#2B6CB0"
C_CYAN = "#0E7490"
C_SLATE = "#64748B"
C_GRAY = "#94A3B8"

t_wire = fs.table("FigS13ab_Wiring_Controls")
t_4lib = fs.table("FigS13c_4Substr_Libraries")
t_tsg_bi = fs.table("FigS13fg_TSG_Biallelic")
t_dep77 = fs.table("FigS13h_DepMap_77Drugs")
t_parpi_sens = fs.table("FigS9i_PARPi_Clinical_Sensitivity")
t_ddr_plat = fs.table("FigS13ij_DDR_OV_BRCA_Plat")
t_main_tbl = fs.table("FigS4ab_Driver_MainTable")
t_lin_spec = fs.table("FigS4cd_TCGA_LineageSpec")
t_sil_sum = fs.table("FigS4d_mRNASilent_MS_Sum")
t_par_ord = fs.table("FigS4e_Paralog_Ordering")
t_cnv_amp = fs.table("FigS4g_CNV_Amp_Decomp")
t_baml_13 = fs.table("FigS4h_BeatAML_13TKI")
t_baml_quiz = fs.table("FigS4h_BeatAML_FLT3_Quiz")
t_instab = fs.table("FigS4i_GenomicInstab_DDR")
t_comut_ms = fs.table("FigS4j_KRAS_CoMut_MS")
t_meki = fs.table("FigS4j_MEKi_Sensitivity")
t_blind = fs.table("FigS9a_Blind793_1358Pairs")
t_par_path = fs.table("FigS9b_Paralog_PerPathway")
t_tsg_pertumor = fs.table("FigS9d_TSG_Dosage_PerTumor")
t_dk_xval = fs.table("FigS9e_CPTAC_MS_CrossVal_Sum")
t_dk_golden = fs.table("FigS9e_LUAD_STK11_AMPK_Golden")


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return ""
    pv = float(p)
    if pv >= 0.10:
        return f"{pv:.2f}"
    if pv >= 0.001:
        return f"{pv:.3f}".rstrip("0").rstrip(".")
    if pv < 1e-30:
        return "<10⁻³⁰"
    e = int(math.floor(math.log10(pv)))
    m = pv / (10 ** e)
    sup = str(e).replace("-", "⁻").translate(
        str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    )
    return f"{m:.1f}×10{sup}"


def auroc_logit_ci(auc: float, n_pos: int, n_tot: int):
    n1 = float(max(n_pos, 1))
    n2 = float(max(n_tot - n_pos, 1))
    a = float(np.clip(auc, 0.01, 0.99))
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    var_a = (a * (1.0 - a) + (n1 - 1.0) * (q1 - a * a) + (n2 - 1.0) * (q2 - a * a)) / (n1 * n2)
    se_a = math.sqrt(max(var_a, 1e-6))
    lg = math.log(a / (1.0 - a))
    se_lg = se_a / (a * (1.0 - a))
    lo = 1.0 / (1.0 + math.exp(-(lg - 1.96 * se_lg)))
    hi = 1.0 / (1.0 + math.exp(-(lg + 1.96 * se_lg)))
    return lo, hi


def cohen_d_se(d_val: float, n0: int, n1: int) -> float:
    a = float(max(n0, 2))
    b = float(max(n1, 2))
    return math.sqrt((a + b) / (a * b) + (d_val * d_val) / (2.0 * (a + b)))


# ==============================================================================
# PANEL A1 (7x7 multi-stratum controls; unmeasured = NaN -> '—') & A2 (Blind VAL-793 active-MS scatter)
# ==============================================================================
def _wiring_pearson(split_s: str, strat_s: str, meth_s: str) -> float:
    m = (
        t_wire["cptac_split"].astype(str).str.contains(split_s, regex=False)
        & t_wire["evaluation_stratum"].astype(str).str.contains(strat_s, regex=False)
        & t_wire["method"].astype(str).str.contains(meth_s, regex=False)
    )
    return float(t_wire.loc[m, "pearson_r"].iloc[0])


def _main_table_median(ds_s: str, meth_s: str) -> float:
    m = (
        t_main_tbl["dataset"].astype(str).str.contains(ds_s, regex=False)
        & t_main_tbl["method"].astype(str).str.contains(meth_s, regex=False)
    )
    return float(t_main_tbl.loc[m, "within_state_pearson_med"].iloc[0])


def _silent_ms_pearson(meth_s: str) -> float:
    m = (
        t_sil_sum["evaluation_stratum"].astype(str).str.contains("Method_Agnostic_Within_CPTAC_mRNASilent_MS_Truth", regex=False)
        & t_sil_sum["method"].astype(str).str.contains(meth_s, regex=False)
    )
    return float(t_sil_sum.loc[m, "covered_pearson_r_vs_ms"].iloc[0])


a1_specs = [
    ("SCP2000", [
        ("States", _main_table_median("TranscriptomicStates", "SCP2000 v2")),
        ("Organs", _main_table_median("DonorLog2FC", "SCP2000 v2")),
        ("All", _wiring_pearson("NonFIT_1268", "All_Measured", "SCP2000 v2")),
        ("Active", _wiring_pearson("NonFIT_1268", "Active_Measured", "SCP2000 v2")),
        ("Blind", _wiring_pearson("VAL_793", "All_Measured", "SCP2000 v2")),
        ("Hits", _wiring_pearson("VAL_793", "Active_Measured", "SCP2000 v2")),
        ("Silent", _silent_ms_pearson("SCP2000_v2")),
    ]),
    ("MS prot", [
        ("States", _main_table_median("TranscriptomicStates", "measured parent protein")),
        ("Organs", _main_table_median("DonorLog2FC", "measured parent protein")),
        ("All", _wiring_pearson("NonFIT_1268", "All_Measured", "measured parent protein")),
        ("Active", _wiring_pearson("NonFIT_1268", "Active_Measured", "measured parent protein")),
        ("Blind", _wiring_pearson("VAL_793", "All_Measured", "measured parent protein")),
        ("Hits", _wiring_pearson("VAL_793", "Active_Measured", "measured parent protein")),
        ("Silent", np.nan),
    ]),
    ("Pred prot", [
        ("States", _main_table_median("TranscriptomicStates", "RNA-predicted parent")),
        ("Organs", _main_table_median("DonorLog2FC", "RNA-predicted parent")),
        ("All", _wiring_pearson("NonFIT_1268", "All_Measured", "RNA-predicted parent")),
        ("Active", _wiring_pearson("NonFIT_1268", "Active_Measured", "RNA-predicted parent")),
        ("Blind", _wiring_pearson("VAL_793", "All_Measured", "RNA-predicted parent")),
        ("Hits", _wiring_pearson("VAL_793", "Active_Measured", "RNA-predicted parent")),
        ("Silent", np.nan),
    ]),
    ("Sub mRNA", [
        ("States", _main_table_median("TranscriptomicStates", "substrate-gene mRNA")),
        ("Organs", _main_table_median("DonorLog2FC", "substrate-gene mRNA")),
        ("All", _wiring_pearson("NonFIT_1268", "All_Measured", "substrate-gene mRNA")),
        ("Active", _wiring_pearson("NonFIT_1268", "Active_Measured", "substrate-gene mRNA")),
        ("Blind", _wiring_pearson("VAL_793", "All_Measured", "substrate-gene mRNA")),
        ("Hits", _wiring_pearson("VAL_793", "Active_Measured", "substrate-gene mRNA")),
        ("Silent", np.nan),
    ]),
    ("Kinase RNA", [
        ("States", np.nan),
        ("Organs", np.nan),
        ("All", _wiring_pearson("NonFIT_1268", "All_Measured", "Kinase own mRNA")),
        ("Active", _wiring_pearson("NonFIT_1268", "Active_Measured", "Kinase own mRNA")),
        ("Blind", _wiring_pearson("VAL_793", "All_Measured", "Kinase own mRNA")),
        ("Hits", _wiring_pearson("VAL_793", "Active_Measured", "Kinase own mRNA")),
        ("Silent", _silent_ms_pearson("Kinase_Own_mRNA")),
    ]),
    ("KEGG", [
        ("States", np.nan),
        ("Organs", np.nan),
        ("All", _wiring_pearson("NonFIT_1268", "All_Measured", "ssGSEA (KEGG")),
        ("Active", _wiring_pearson("NonFIT_1268", "Active_Measured", "ssGSEA (KEGG")),
        ("Blind", _wiring_pearson("VAL_793", "All_Measured", "ssGSEA (KEGG")),
        ("Hits", _wiring_pearson("VAL_793", "Active_Measured", "ssGSEA (KEGG")),
        ("Silent", _silent_ms_pearson("ssGSEA_KEGG")),
    ]),
    ("PROGENy", [
        ("States", np.nan),
        ("Organs", np.nan),
        ("All", _wiring_pearson("NonFIT_1268", "All_Measured", "PROGENy")),
        ("Active", _wiring_pearson("NonFIT_1268", "Active_Measured", "PROGENy")),
        ("Blind", _wiring_pearson("VAL_793", "All_Measured", "PROGENy")),
        ("Hits", _wiring_pearson("VAL_793", "Active_Measured", "PROGENy")),
        ("Silent", _silent_ms_pearson("PROGENy_14Pathways_MLM")),
    ]),
]
a1_rows = []
for r_nm, cells in a1_specs:
    for c_nm, v in cells:
        a1_rows.append(dict(row=r_nm, col=c_nm, value=v))
pd.DataFrame(a1_rows).to_csv(DATA_DIR / "A1_wiring_controls_heatmap.tsv", sep="\t", index=False)

# A2: Empirically MS-active blind pairs in VAL-793 (n=151, |d_MS| >= 0.40, P_MS < 0.05)
b_src = t_blind.dropna(subset=["d_measured_ms", "d_scp2000"]).copy()
b_act = b_src[(b_src["d_measured_ms"].abs() >= 0.40) & (b_src["p_measured_ms"] < 0.05)].copy()
is_same_a2 = (b_act["d_measured_ms"] * b_act["d_scp2000"]) > 0
b_act["category"] = np.where(is_same_a2, "Concord.", "Disc.")
b_act["color"] = np.where(is_same_a2, "#E8625C", C_SLATE)
b_act["ord"] = np.where(is_same_a2, 1, 0)
b_act = b_act.sort_values("ord").reset_index(drop=True)
b_act["label"] = ""
b_act["tx"] = np.nan
b_act["ty"] = np.nan
b_act["ha"] = "center"
for dg_c, kn_c, tx_c, ty_c in [
    ("FBXW7", "CDK6", 0.72, 1.54),
    ("PTEN", "PRKDC", -0.95, -0.45),
]:
    hit_c = b_act[(b_act["category"] == "Concord.") & (b_act["driver_gene"] == dg_c) & (b_act["kinase"] == kn_c)]
    if len(hit_c):
        ic = hit_c.index[0]
        b_act.loc[ic, "label"] = f"{dg_c}→{kn_c}"
        b_act.loc[ic, "tx"] = tx_c
        b_act.loc[ic, "ty"] = ty_c
a2_out = pd.DataFrame({
    "x": b_act["d_measured_ms"].astype(float),
    "y": b_act["d_scp2000"].astype(float),
    "category": b_act["category"],
    "color": b_act["color"],
    "label": b_act["label"],
    "tx": b_act["tx"],
    "ty": b_act["ty"],
    "ha": b_act["ha"],
})
a2_out.to_csv(DATA_DIR / "A2_blind793_active_scatter.tsv", sep="\t", index=False)
r_793_act = _wiring_pearson("VAL_793", "Active_Measured", "SCP2000 v2")
conc_793_pct = 100.0 * float(is_same_a2.mean())

# ==============================================================================
# PANEL B1 (4 substrate libraries, 2x2) & B2 (51 signaling pathways paralog ordering waterfall)
# ==============================================================================
b1_rows = []
for flbl, f_row, lkey in [
    ("PSP", 0, "PhosphoSitePlus"),
    ("SIGNOR", 0, "SIGNOR"),
    ("OmniPath", 1, "OmniPath"),
    ("Cantley", 1, "Cantley_Motif_Atlas"),
]:
    rw = t_4lib[(t_4lib["substrate_library"] == lkey) & (t_4lib["cptac_scope"] == "CPTAC_AllSequenced") & (t_4lib["evaluation_set"] == "All_Driver_Kinase_Pairs")].iloc[0]
    b1_rows.append(dict(facet=flbl, facet_row=f_row, method="sub_mrna", label="Sub. RNA", color=C_AMB, value=float(rw["r_Substrate_mRNA_KSEA_vs_MS"])))
    b1_rows.append(dict(facet=flbl, facet_row=f_row, method="ms_prot", label="MS prot.", color=C_VIOL, value=float(rw["r_MS_ParentProtein_KSEA_vs_MS"])))
    b1_rows.append(dict(facet=flbl, facet_row=f_row, method="scp", label="SCP2000", color=C_CRIM, value=float(rw["r_PredPhospho_KSEA_vs_MS"])))
pd.DataFrame(b1_rows).to_csv(DATA_DIR / "B1_4libraries_bars.tsv", sep="\t", index=False)

par_sub_s9 = t_par_ord[t_par_ord["cptac_split"].astype(str).str.contains("NonFIT_1268", regex=False)]
par_scp_s9 = par_sub_s9[par_sub_s9["method"].str.contains("SCP2000")]
par_r_min = float(par_scp_s9["pearson_r_effector_delta_vs_ms"].min())
par_r_max = float(par_scp_s9["pearson_r_effector_delta_vs_ms"].max())

lib_col_map = {"Hallmark": C_CRIM, "Reactome": C_TEAL, "PROGENy": C_VIOL, "KEGG": C_BLUE}
pp_sorted = t_par_path.sort_values("acc_scp2000", ascending=False).reset_index(drop=True)
b2_rows = [
    dict(item=f"P{idx_p+1:02d}_{prw['library']}", value=float(prw["acc_scp2000"]),
         group=str(prw["library"]), color=lib_col_map.get(str(prw["library"]), C_BLUE))
    for idx_p, prw in pp_sorted.iterrows()
]
pd.DataFrame(b2_rows).to_csv(DATA_DIR / "B2_paralog_51pathways_waterfall.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL C1 & C2: CNV amplification decomposition & point-mutation vs CNA concordance
# ==============================================================================
c1_rows = []
for _, crw in t_cnv_amp.iterrows():
    gn = "Null" if "Permuted" in str(crw["gene"]) else str(crw["gene"])
    f0_v = float(crw["tcga_delta_F0_parent_protein"])
    st_v = float(crw["tcga_delta_Y_total"]) - f0_v
    c1_rows.append(dict(sample=gn, state="Protein", value=f0_v, color=C_BLUE))
    c1_rows.append(dict(sample=gn, state="Phospho.", value=st_v, color=C_CRIM))
pd.DataFrame(c1_rows).to_csv(DATA_DIR / "C1_cnv_amp_stacked.tsv", sep="\t", index=False)

ls_piv = t_lin_spec.pivot_table(
    index=["cancer_type", "driver_gene", "kinase"],
    columns="alteration_mode",
    values="cohens_d_ksea_protein_normalized",
).dropna().reset_index()
lin_pal = {"LUAD": C_CRIM, "BRCA": C_VIOL, "COAD": C_TEAL, "UCEC": C_AMB, "GBM": C_BLUE}
c2_out = pd.DataFrame({
    "x": ls_piv["Somatic_Mutation_Plus_CNA"].astype(float),
    "y": ls_piv["Somatic_Mutation_Only"].astype(float),
    "group": ls_piv["cancer_type"].astype(str),
    "color": ls_piv["cancer_type"].astype(str).map(lambda c: lin_pal.get(c, C_CYAN)),
})
c2_out.to_csv(DATA_DIR / "C2_mut_only_vs_cna_scatter.tsv", sep="\t", index=False)
r_c2, p_c2 = stats.pearsonr(c2_out["x"], c2_out["y"])

# ==============================================================================
# PANEL D1 (5-TSG TCGA & measured-MS CPTAC +-1.96 SE 95% CI) + D2 (Single-cohort KRAS co-mutations)
# ==============================================================================
tsg_order = ["RB1", "TSC1/2", "STK11", "PTEN", "NF1"]
tsg_pal = {"RB1": C_CRIM, "TSC1/2": C_VIOL, "STK11": C_BLUE, "PTEN": C_AMB, "NF1": C_TEAL}
tsg_raw_map = {"RB1": "RB1", "TSC1/2": "TSC1_TSC2", "STK11": "STK11", "PTEN": "PTEN", "NF1": "NF1"}

d1_rows = []
for tg in tsg_order:
    sub_t = t_tsg_pertumor[t_tsg_pertumor["tsg"] == tg]
    d1_rows.append(dict(facet="TCGA (8,409)", group=tg, x="WT", y=0.0, lo=0.0, hi=0.0,
                        color=tsg_pal[tg], ls="-", facet_color="#D9E8FB"))
    for tnum, xlbl in [(1, "1-hit"), (2, "2-hit")]:
        vals = sub_t.loc[sub_t["tier_num"] == tnum, "shift_sd"].dropna().to_numpy(float)
        mu = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        d1_rows.append(dict(facet="TCGA (8,409)", group=tg, x=xlbl, y=mu,
                            lo=mu - 1.96 * se, hi=mu + 1.96 * se,
                            color=tsg_pal[tg], ls="-", facet_color="#D9E8FB"))

for tg in tsg_order:
    raw_t = tsg_raw_map[tg]
    cpt_ms = t_tsg_bi[
        t_tsg_bi["cohort"].astype(str).str.contains("CPTAC", regex=False)
        & (t_tsg_bi["tsg"] == raw_t)
        & (t_tsg_bi["method_category"] == "Measured_MS_Positive_Benchmark")
        & t_tsg_bi["readout"].astype(str).str.contains("Measured MS KSEA", regex=False)
    ].iloc[0]
    sgn_row = -1.0 if "DOWN" in str(cpt_ms["expected_direction"]).upper() else 1.0
    n0 = int(cpt_ms["n_WT"])
    n1 = int(cpt_ms["n_Monoallelic"])
    n2 = int(cpt_ms["n_Biallelic"])
    d1_ms = sgn_row * float(cpt_ms["d_Monoallelic_vs_WT"])
    d2_ms = sgn_row * float(cpt_ms["d_Biallelic_vs_WT"])
    se1_ms = cohen_d_se(d1_ms, n0, n1)
    se2_ms = cohen_d_se(d2_ms, n0, n2)

    d1_rows.append(dict(facet="CPTAC MS", group=tg, x="WT", y=0.0, lo=0.0, hi=0.0,
                        color=tsg_pal[tg], ls="-", facet_color="#E8E1FA"))
    d1_rows.append(dict(facet="CPTAC MS", group=tg, x="1-hit", y=d1_ms,
                        lo=d1_ms - 1.96 * se1_ms, hi=d1_ms + 1.96 * se1_ms,
                        color=tsg_pal[tg], ls="-", facet_color="#E8E1FA"))
    d1_rows.append(dict(facet="CPTAC MS", group=tg, x="2-hit", y=d2_ms,
                        lo=d2_ms - 1.96 * se2_ms, hi=d2_ms + 1.96 * se2_ms,
                        color=tsg_pal[tg], ls="-", facet_color="#E8E1FA"))
pd.DataFrame(d1_rows).to_csv(DATA_DIR / "D1_tsg_dosage_line_ci.tsv", sep="\t", index=False)

comut_single_cohort = [
    ("CPTAC +STK11", "CPTAC_LUAD", "KRAS+STK11 vs KRAS-only"),
    ("CPTAC +STK11/P53", "CPTAC_LUAD", "KRAS+STK11 vs KRAS+TP53"),
    ("TCGA +STK11", "TCGA_LUAD", "KRAS+STK11 vs KRAS-only"),
    ("TCGA +KEAP1", "TCGA_LUAD", "KRAS+KEAP1 vs KRAS-only"),
    ("COAD +TP53", "TCGA_COAD_READ", "KRAS+TP53 vs KRAS-only"),
]
d2_rows = []
for rlbl, coh_k, ctr_k in comut_single_cohort:
    sub_cm = t_comut_ms[(t_comut_ms["cohort"] == coh_k) & (t_comut_ms["contrast"] == ctr_k)]
    for clbl, mcat, ax_pat in [
        ("SCP", "PredPhospho_KSEA_Primary", "AMPK"),
        ("MS", "Measured_MS_Positive_Benchmark", "AMPK"),
        ("mRNA", "RNA_Pathway_Baseline", "Substrate-mRNA KSEA: AMPK"),
    ]:
        hit = sub_cm[(sub_cm["method_category"] == mcat) & sub_cm["readout_or_axis"].astype(str).str.contains(ax_pat, regex=False)]
        val_c = float(hit["cohens_d"].iloc[0]) if len(hit) else np.nan
        d2_rows.append(dict(row=rlbl, col=clbl, value=val_c))
pd.DataFrame(d2_rows).to_csv(DATA_DIR / "D2_kras_comut_singlecohort_heatmap.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL E1 (121-dark-kinome CPTAC D_MS cross-validation) + E2 (All 15 LUAD STK11->AMPK/CAMKL kinases)
# ==============================================================================
e1_specs = [
    ("MS-active (90)", "Empirical_MS_Active_Pairs"),
    ("Global FDR (28)", "GlobalFamFDR_lt_0p05"),
    ("FamFDR (72)", "Significant_Z_AFK_Hits_FamFDR_lt_0p05"),
    ("All (1,256)", "All_Evaluated_Pairs_ParalogDedup"),
]
e1_rows = []
for fac_e, pat_e in e1_specs:
    rw = t_dk_xval[t_dk_xval["stratum"].astype(str).str.contains(pat_e, regex=False)].iloc[0]
    e1_rows.append(dict(facet=fac_e, method="own_rna", label="Own RNA", color=C_AMB,
                        value=float(rw["Own_mRNA_vs_DMS_sign_concordance_pct"])))
    e1_rows.append(dict(facet=fac_e, method="scp", label="SCP2000", color=C_CRIM,
                        value=float(rw["Z_AFK_Dshared_vs_DMS_sign_concordance_pct"])))
pd.DataFrame(e1_rows).to_csv(DATA_DIR / "E1_dark_kinome_ms_crossval_bars.tsv", sep="\t", index=False)

g_tcga = t_dk_golden[t_dk_golden["dataset"].astype(str).str.contains("TCGA", regex=False)].sort_values("cohens_d_Z_AFK_Dshared", ascending=True)
g_cptac = t_dk_golden[t_dk_golden["dataset"] == "CPTAC_LUAD_All_WES"].set_index("dark_kinase")
e2_rows = []
for _, grw in g_tcga.iterrows():
    kn_g = str(grw["dark_kinase"])
    p_tcga_g = float(grw["adj_p_Z_AFK_Dshared"]) if pd.notna(grw["adj_p_Z_AFK_Dshared"]) else 1.0
    p_rna_g = float(grw["welch_p_Own_mRNA"]) if pd.notna(grw["welch_p_Own_mRNA"]) else 1.0
    dms_v = float(g_cptac.loc[kn_g, "ms_cohens_d_D_MS"]) if (kn_g in g_cptac.index and pd.notna(g_cptac.loc[kn_g, "ms_cohens_d_D_MS"])) else np.nan
    p_dms_g = float(g_cptac.loc[kn_g, "ms_welch_p_D_MS"]) if (kn_g in g_cptac.index and pd.notna(g_cptac.loc[kn_g, "ms_welch_p_D_MS"])) else 1.0
    e2_rows.append(dict(row="TCGA SCP", col=kn_g, value=float(grw["cohens_d_Z_AFK_Dshared"]),
                        sig=1 if p_tcga_g < 0.05 else 0))
    e2_rows.append(dict(row="CPTAC MS", col=kn_g, value=dms_v,
                        sig=1 if p_dms_g < 0.05 else 0))
    e2_rows.append(dict(row="Own RNA", col=kn_g, value=float(grw["cohens_d_Own_mRNA"]),
                        sig=1 if p_rna_g < 0.05 else 0))
pd.DataFrame(e2_rows).to_csv(DATA_DIR / "E2_luad_stk11_15ampk_heatmap.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL F1 & F2: 62 evaluable unseen DepMap drugs & LUAD MEKi sensitivity
# ==============================================================================
dep_clean = t_dep77.dropna(subset=["spearman_kinase_mRNA", "spearman_v2_KSEA_protNorm"]).copy()
scp_win = dep_clean["spearman_v2_KSEA_protNorm"].astype(float) > dep_clean["spearman_kinase_mRNA"].astype(float)
dep_clean["category"] = np.where(scp_win, "SCP>RNA", "Other")
dep_clean["color"] = np.where(scp_win, "#E8625C", "#CBD5E1")
dep_clean["ord"] = np.where(scp_win, 1, 0)
dep_clean = dep_clean.sort_values("ord").reset_index(drop=True)
dep_clean["label"] = ""
dep_clean["tx"] = np.nan
dep_clean["ty"] = np.nan
dep_clean["ha"] = "center"
for cmp_k, disp_c, tx_e, ty_e in [
    ("RO-3306", "RO-3306", -0.22, 0.42),
    ("TRAMETINIB", "Trametinib", -0.25, 0.22),
]:
    hc = dep_clean[dep_clean["compound_name"].astype(str).str.upper() == cmp_k]
    if len(hc):
        ii = hc.index[0]
        dep_clean.loc[ii, "label"] = disp_c
        dep_clean.loc[ii, "tx"] = tx_e
        dep_clean.loc[ii, "ty"] = ty_e
f1_out = pd.DataFrame({
    "x": dep_clean["spearman_kinase_mRNA"].astype(float),
    "y": dep_clean["spearman_v2_KSEA_protNorm"].astype(float),
    "category": dep_clean["category"],
    "color": dep_clean["color"],
    "label": dep_clean["label"],
    "tx": dep_clean["tx"],
    "ty": dep_clean["ty"],
    "ha": dep_clean["ha"],
})
f1_out.to_csv(DATA_DIR / "F1_depmap77_scatter.tsv", sep="\t", index=False)

f2_rows = []
for drg, disp_d in [
    ("pd0325901", "PD0325901"),
    ("trametinib", "Trametinib"),
    ("refametinib", "Refametinib"),
    ("selumetinib", "Selumetinib"),
    ("NegCtrl_olaparib", "Olaparib"),
]:
    s_wt = t_meki[(t_meki["drug"] == drg) & t_meki["contrast"].str.contains("KRAS-Mut vs KRAS-WT", regex=False)].iloc[0]
    s_stk = t_meki[(t_meki["drug"] == drg) & t_meki["contrast"].str.contains("KRAS+STK11 vs KRAS-only", regex=False)].iloc[0]
    f2_rows.append(dict(
        item=disp_d,
        value=float(s_wt["cohens_d_potency"]),
        base_value=float(s_stk["cohens_d_potency"]),
        color="#E8625C",
        base_color="#F5A05A",
    ))
pd.DataFrame(f2_rows).to_csv(DATA_DIR / "F2_luad_meki_lollipop.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL G1 & G2: BeatAML 4-modality PTRC MS & genotypes
# ==============================================================================
g1_rows = []
b13_s = t_baml_13.sort_values("ptrc_spearman_v2_133k_phospho", ascending=False)
for _, rw in b13_s.iterrows():
    inh = str(rw["inhibitor"]).split(" (")[0]
    g1_rows.append(dict(row=inh, col="SCP", value=float(rw["ptrc_spearman_v2_133k_phospho"]),
                        sig=1 if float(rw["ptrc_p_v2_133k"]) < 0.05 else 0))
    g1_rows.append(dict(row=inh, col="RNA", value=float(rw["ptrc_spearman_target_mRNA"]), sig=0))
    ms_v = float(rw["ptrc_spearman_measured_CPTAC_MS"]) if pd.notna(rw["ptrc_spearman_measured_CPTAC_MS"]) else np.nan
    prg_v = float(rw["ptrc_spearman_progeny_mlm500"]) if pd.notna(rw["ptrc_spearman_progeny_mlm500"]) else np.nan
    g1_rows.append(dict(row=inh, col="MS", value=ms_v, sig=0))
    g1_rows.append(dict(row=inh, col="PRG", value=prg_v, sig=0))
pd.DataFrame(g1_rows).to_csv(DATA_DIR / "G1_beataml_ptrc_heatmap.tsv", sep="\t", index=False)

g2_rows = []
for _, grw in t_baml_quiz.iterrows():
    glbl = f"{str(grw['genotype']).replace('_', '-')}→{str(grw['target_kinase'])}"
    g2_rows.append(dict(
        item=glbl,
        value=float(grw["cohens_d_ex_vivo_sensitivity"]),
        base_value=float(grw["cohens_d_kinase_mrna"]),
        color="#E8625C",
        base_color="#F5A05A",
    ))
pd.DataFrame(g2_rows).to_csv(DATA_DIR / "G2_beataml_genotype_lollipop.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL H1 & H2: Genomic instability scars & GDSC1/2 HRD PARPi AUROC heatmap
# ==============================================================================
inst_sub = t_instab[t_instab["panel"] == "FigS3i_Instability_DDR"].copy()
kin_col_h1 = {"ATR": C_CRIM, "ATM": C_BLUE, "WEE1": C_TEAL}
h1_raw = []
for scar_key, scar_lbl in [
    ("HRD_Genomic_Scar_Score", "HRD"),
    ("PosCtrl_Replication_Stress_Score_RPS", "RPS"),
    ("Chromosome_Aneuploidy_Score", "Aneupl."),
    ("Log10_Nonsynonymous_TMB", "TMB"),
    ("PosCtrl_TP53_Mutant_vs_WT", "TP53"),
    ("MSI_High_vs_MSS_in_GI_UCEC", "MSI-H"),
]:
    for kin_key, kin_lbl in [("ATR-CHEK1", "ATR"), ("ATM-CHEK2", "ATM"), ("WEE1", "WEE1")]:
        hit = inst_sub[inst_sub["item"].astype(str).str.contains(scar_key, regex=False) & inst_sub["item"].astype(str).str.contains(kin_key, regex=False)]
        val_g = float(hit["metric_1"].iloc[0]) if len(hit) else np.nan
        h1_raw.append((f"{scar_lbl}·{kin_lbl}", val_g, kin_lbl, kin_col_h1[kin_lbl]))
h1_raw.sort(key=lambda x: x[1], reverse=True)
h1_rows = [
    dict(item=it, value=v, group=kl, color=cl, callout=it if idx == 0 else "")
    for idx, (it, v, kl, cl) in enumerate(h1_raw)
]
pd.DataFrame(h1_rows).to_csv(DATA_DIR / "H1_genomic_instab_waterfall.tsv", sep="\t", index=False)

h2_piv = t_ddr_plat.groupby(["drug", "feature"], as_index=False)["auroc_median_potency"].max()
h2_rows = []
for drg in ["olaparib", "talazoparib", "veliparib", "rucaparib", "niraparib", "cisplatin"]:
    d_sub = h2_piv[h2_piv["drug"] == drg]
    max_auc = float(d_sub["auroc_median_potency"].max()) if len(d_sub) else np.nan
    for fk, fl in [("ATM", "ATM"), ("ATR", "ATR"), ("CHEK1", "CHK1"), ("CHEK2", "CHK2"), ("DDR_5Kinase_Mean", "5-DDR")]:
        hit = d_sub[d_sub["feature"] == fk]
        av = float(hit["auroc_median_potency"].iloc[0]) if len(hit) else np.nan
        h2_rows.append(dict(
            row=drg.capitalize(),
            col=fl,
            value=av,
            row_bar=max_auc,
            row_bar_color=C_SLATE,
        ))
pd.DataFrame(h2_rows).to_csv(DATA_DIR / "H2_gdsc_hrd_parpi_heatmap.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL I: Full I-SPY2 intra-HRD+ & transcriptional/null/RPPA benchmark forest plot
# ==============================================================================
i_specs = [
    ("Olaparib", "Intra-HRD+", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", "Olap. HRD+ DDR", C_CRIM),
    ("Olaparib", "Intra-HRD+", "Full-Transcriptome Logistic Regression", "Olap. HRD+ 5f-RNA", C_SLATE),
    ("Olaparib", "Intra-HRD+", "Official I-SPY2 PARPi7", "Olap. HRD+ PARPi7", C_VIOL),
    ("Olaparib", "All Olaparib", "Unrelated Endothelial Receptor Phosphorylation", "Olap. KDR null", C_GRAY),
    ("Veliparib", "Intra-HRD+", "CHEK1 Predicted Site Phosphorylation (Y_total)", "Veli. HRD+ CHEK1", C_TEAL),
    ("Veliparib", "Intra-HRD+", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", "Veli. HRD+ DDR", C_BLUE),
    ("Veliparib", "Intra-HRD+", "Full-Transcriptome Logistic Regression", "Veli. HRD+ 5f-RNA", C_SLATE),
    ("Veliparib", "Intra-HRD+", "Substrate-mRNA KSEA: 5-Kinase DDR", "Veli. HRD+ mRNA", C_AMB),
    ("Veliparib", "Intra-HRD+", "Paired LCM-RPPA Measured CHK1_S345", "Veli. LCM-RPPA", C_VIOL),
]
i_rows = []
for coh_i, st_i, bio_i, disp_i, col_i in i_specs:
    rw = t_parpi_sens[
        t_parpi_sens["cohort"].astype(str).str.contains(coh_i, regex=False)
        & t_parpi_sens["stratum"].astype(str).str.contains(st_i, regex=False)
        & t_parpi_sens["biomarker"].astype(str).str.contains(bio_i, regex=False)
    ].iloc[0]
    auc_i = float(rw["auroc_pcr"])
    pv_i = float(rw["mannwhitney_p"])
    lo_i, hi_i = auroc_logit_ci(auc_i, int(rw["n_pcr"]), int(rw["n_patients"]))
    i_rows.append(dict(
        item=disp_i,
        hr=auc_i,
        lo=lo_i,
        hi=hi_i,
        p_val=pv_i,
        p_text=fmt_p(pv_i),
        color=col_i,
    ))
pd.DataFrame(i_rows).to_csv(DATA_DIR / "I_intra_hrd_parpi_forest.tsv", sep="\t", index=False)

med_dep_scp = float(f1_out["y"].median())
med_dep_rna = float(f1_out["x"].median())
panel_meta = {
    "data/A2_blind793_active_scatter.tsv": {
        "p_badge": f"r = {r_793_act:.2f} ({conc_793_pct:.0f}%)",
    },
    "data/B2_paralog_51pathways_waterfall.tsv": {
        "p_badge": f"r = {par_r_min:.2f}–{par_r_max:.2f}",
    },
    "data/C2_mut_only_vs_cna_scatter.tsv": {
        "r_text": f"r = {r_c2:.3f}",
        "p_badge": f"P = {fmt_p(p_c2)}",
    },
    "data/F1_depmap77_scatter.tsv": {
        "p_badge": f"Med. ρ: {med_dep_scp:+.2f} vs {med_dep_rna:+.2f}".replace("-", "−"),
    },
}
(DATA_DIR / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")

fs.write_used_tables(str(OUT_DIR))
print("FigS9 prep complete: 21 tables processed.")
