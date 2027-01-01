#!/usr/bin/env python3
"""Prepares Figure 3 data tables and dynamic metadata from archived evaluation sources across driver-to-kinase matrices, matched TCGA primary tumors, sibling-kinase divergence benchmarks, KRAS dependency profiles, CTNNB1 structural and cis-variant cascades, dark-kinome synthetic lethality screens, BeatAML ex vivo drug potency, and I-SPY2 clinical PARP-inhibitor responses. This organizes evidence connecting transcriptional alterations to actionable kinase dependencies."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR = HERE / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "Fig3")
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
C_MIST = "#CBD5E1"

t_boxed = fs.table("Fig3a_Boxed_PerTumor")
t_five = fs.table("Fig3a_Five_Key_Examples")
t_blind = fs.table("Fig3b_Blind793_1358Pairs")
t_raf_braf = fs.table("Fig3b_KRAS_RAF1_vs_BRAF")
t_par_ord = fs.table("Fig3b_Paralog_Ordering")
t_silent_cat = fs.table("Fig3b_TCGA_mRNASilent_Cat")
t_af3_inv = fs.table("Fig3c_AF3_Complex_Inventory")
t_ct_337 = fs.table("Fig3c_CTNNB1_337Tumors_SCP2000_MS")
t_ct_ms = fs.table("Fig3c_CTNNB1_PerTumor_MS")
t_ct_cis = fs.table("Fig3c_CTNNB1_Exon3_CisVariants")
t_ct_3way = fs.table("Fig3c_CTNNB1_ThreeWay_Summary")
t_baml_9tki = fs.table("Fig3e_BeatAML_ExVivo_9TKI")
t_baml_geno = fs.table("Fig3e_BeatAML_Genotype_Loop")
t_kras_crispr = fs.table("Fig3e_KRAS_CRISPR_CellLines")
t_dk_joint = fs.table("Fig3e_TSG_DarkKinome_Joint")
t_dk_crispr = fs.table("Fig3f_DarkKinase_CRISPR_SL")
t_parpi_clin = fs.table("Fig3f_HRD_PARPi_Clinical")
t_baml_flt3_pp = fs.table("Fig3g_BeatAML_FLT3_PerPatient")
t_ispy_pp = fs.table("Fig3h_ISPY2_PARPi_PerPatient")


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


# ==============================================================================
# PANEL A1: Labeled 4-pathway mRNA-silent driver->kinase matrix (1-to-1 matched with A2)
# ==============================================================================
drivers_a = ["EGFR", "KRAS", "NRAS", "NF1", "BRAF", "PIK3CA", "PTEN", "STK11", "TP53"]
driver_grp_map = {
    "EGFR": ("RTK/RAS", "#D6453E"),
    "KRAS": ("RTK/RAS", "#D6453E"),
    "NRAS": ("RTK/RAS", "#D6453E"),
    "NF1": ("RTK/RAS", "#D6453E"),
    "BRAF": ("RTK/RAS", "#D6453E"),
    "PIK3CA": ("PI3K", "#6C5CE7"),
    "PTEN": ("PI3K", "#6C5CE7"),
    "STK11": ("LKB1", "#E08A2E"),
    "TP53": ("TP53", "#2B6CB0"),
}
kinases_a = [
    "MAP2K1", "MAPK1", "RAF1",
    "MTOR", "AKT1", "AKT2", "CDK6", "CDK2", "RPS6KB2",
    "STK38", "MARK1", "NEK9", "CAMKK1", "ATR",
]

sc_mut = t_silent_cat[t_silent_cat["alteration_mode"] == "Somatic_Mutation_Only"].copy()
sc_sil = sc_mut[sc_mut["cohens_d_kinase_mrna"].abs() < 0.30].copy()

blind_sig_pairs = set(
    zip(
        t_blind.loc[(t_blind["p_measured_ms"] < 0.05) & ((t_blind["d_measured_ms"] * t_blind["d_scp2000"]) > 0), "driver_gene"],
        t_blind.loc[(t_blind["p_measured_ms"] < 0.05) & ((t_blind["d_measured_ms"] * t_blind["d_scp2000"]) > 0), "kinase"],
    )
) | set(zip(t_five["driver_mutation"], t_five["target_kinase"]))

a1_cell_map = {}
row_peak_abs = {}
for kn in kinases_a:
    pk = 0.0
    for drv in drivers_a:
        sub_kd = sc_sil[(sc_sil["kinase"] == kn) & (sc_sil["driver_gene"] == drv)].copy()
        if sub_kd.empty:
            sub_kd = sc_mut[(sc_mut["kinase"] == kn) & (sc_mut["driver_gene"] == drv)].copy()
        if len(sub_kd):
            sig_kd = sub_kd[sub_kd["fdr_ksea_protein_normalized"] < 0.05].copy()
            pool_kd = sig_kd if len(sig_kd) else sub_kd
            pool_kd["abs_d"] = pool_kd["cohens_d_ksea_protein_normalized"].abs()
            top_rw = pool_kd.sort_values(["abs_d", "fdr_ksea_protein_normalized"], ascending=[False, True]).iloc[0]
            d_val = float(top_rw["cohens_d_ksea_protein_normalized"])
            fdr_v = float(np.clip(top_rw["fdr_ksea_protein_normalized"], 1e-18, 1.0))
        else:
            d_val = 0.0
            fdr_v = 1.0
        pk = max(pk, abs(d_val))
        a1_cell_map[(kn, drv)] = (d_val, fdr_v)
    row_peak_abs[kn] = min(pk, 1.75)

a1_rows = []
for kn in kinases_a:
    for drv in drivers_a:
        d_val, fdr_v = a1_cell_map[(kn, drv)]
        neg_log_q = float(np.clip(-math.log10(fdr_v), 0.30, 16.0))
        is_ms_hit = 1 if ((drv, kn) in blind_sig_pairs and fdr_v < 0.05) else 0
        g_nm, g_col = driver_grp_map[drv]
        a1_rows.append(dict(
            row=kn,
            col=drv,
            size_val=neg_log_q,
            color_val=float(np.clip(d_val, -1.50, 1.50)),
            col_group=g_nm,
            col_group_color=g_col,
            sig=is_ms_hit,
            row_bar=float(row_peak_abs[kn]),
            row_bar_color=C_SLATE,
        ))
pd.DataFrame(a1_rows).to_csv(DATA_DIR / "A1_silent_driver_bubbles.tsv", sep="\t", index=False)

# ==============================================================================
# PANEL A2: 2,930 TCGA primary tumors across 7 matched A1 driver-effector pairs
# ==============================================================================
pair_specs_a2 = [
    ("EGFR · MAP2K1", "EGFR·MAP2K1", "Up", C_CRIM, 1.0),
    ("PIK3CA · CDK6", "PIK3CA·CDK6", "Up", C_CRIM, 1.0),
    ("STK11 · STK38", "STK11·STK38", "Down", C_BLUE, -1.0),
    ("PTEN · MARK1", "PTEN·MARK1", "Down", C_BLUE, -1.0),
    ("KRAS · NEK9", "KRAS·NEK9", "Down", C_BLUE, -1.0),
    ("TP53 · CAMKK1", "TP53·CAMKK1", "Down", C_BLUE, -1.0),
    ("BRAF · RPS6KB2", "BRAF·RPS6KB2", "Down", C_BLUE, -1.0),
]
a2_parts = []
aligned_mut_vals = []
aligned_wt_vals = []
for raw_pair, g_short, g_cat, c_cat, sgn_dir in pair_specs_a2:
    psub = t_boxed[t_boxed["pair_label"] == raw_pair].copy()
    y_bin = (psub["genotype"] == "Mutant").astype(int).to_numpy()
    z_val = psub["ksea_wt_z"].astype(float).to_numpy()
    auc_g = float(roc_auc_score(y_bin, sgn_dir * z_val))
    lo_g, hi_g = auroc_logit_ci(auc_g, int(y_bin.sum()), int(len(y_bin)))
    aligned_mut_vals.extend((sgn_dir * psub.loc[psub["genotype"] == "Mutant", "ksea_wt_z"].astype(float)).tolist())
    aligned_wt_vals.extend((sgn_dir * psub.loc[psub["genotype"] == "WT", "ksea_wt_z"].astype(float)).tolist())
    for sg_raw, sg_lbl, sg_col in [("WT", "WT", C_SLATE), ("Mutant", "Mut", c_cat)]:
        ss = psub[psub["genotype"] == sg_raw]
        for v_z in ss["ksea_wt_z"].astype(float):
            a2_parts.append(dict(
                group=g_short,
                subgroup=sg_lbl,
                value=float(np.clip(v_z, -3.5, 4.4)),
                color=sg_col,
                group_cat=g_cat,
                cat_color=c_cat,
                top_val=auc_g,
                top_lo=lo_g,
                top_hi=hi_g,
            ))
pd.DataFrame(a2_parts).to_csv(DATA_DIR / "A2_pertumor_box_hero.tsv", sep="\t", index=False)
_, p_a2 = stats.mannwhitneyu(aligned_mut_vals, aligned_wt_vals, alternative="two-sided")


# ==============================================================================
# PANEL B: Intra-pathway sibling-kinase divergence (B1 2x2) & KRAS RAF1-BRAF CRISPR (B2)
# ==============================================================================
par_sub = t_par_ord[t_par_ord["cptac_split"].astype(str).str.contains("NonFIT_1268", regex=False)].copy()
b1_lib_specs = [
    ("Hallmark", 0, "Same_Hallmark_Set", "ssGSEA_MSigDB_Hallmark"),
    ("Reactome", 0, "Same_Reactome_Pathway", "ssGSEA_Reactome_Signaling"),
    ("PROGENy", 1, "Same_PROGENy_Pathway", "PROGENy_14Pathways_MLM_Top500"),
    ("KEGG", 1, "Same_KEGG_Pathway", "ssGSEA_KEGG_Signaling"),
]
b1_rows = []
for fac_lbl, _, pdef_k, own_path_meth in b1_lib_specs:
    ps = par_sub[par_sub["shared_pathway_definition"] == pdef_k]
    acc_path = float(ps.loc[ps["method"] == own_path_meth, "pairwise_effector_ordering_accuracy_pct"].iloc[0])
    acc_krna = float(ps.loc[ps["method"] == "Kinase_Own_mRNA", "pairwise_effector_ordering_accuracy_pct"].iloc[0])
    acc_scp = float(ps.loc[ps["method"].str.contains("SCP2000"), "pairwise_effector_ordering_accuracy_pct"].iloc[0])
    b1_rows.extend([
        dict(group="SCP2000", x=fac_lbl, mean=round(acc_scp, 2), color=C_CRIM, ls="-", filled=1),
        dict(group="Kinase RNA", x=fac_lbl, mean=round(acc_krna, 2), color=C_AMB, ls="--", filled=0),
        dict(group="Pathway", x=fac_lbl, mean=round(acc_path, 2), color=C_GRAY, ls=":", filled=0),
    ])
pd.DataFrame(b1_rows).to_csv(DATA_DIR / "B1_paralog_4libraries_bars.tsv", sep="\t", index=False)

rb_all = t_raf_braf[t_raf_braf["stratum"] == "All_Profiled_CellLines"].iloc[0]
d_raf_braf = float(rb_all["cohens_d_crispr_RAF1_minus_BRAF"])

b2_rows = []
for _, rw in t_kras_crispr.iterrows():
    is_k = str(rw["genotype"]) != "WT"
    g_nm = "KRAS" if is_k else "WT"
    b2_rows.append(dict(row=g_nm, group=g_nm, value=float(rw["crispr_raf1_minus_braf"]),
                        color=C_TEAL if is_k else C_SLATE))
b2_rows.sort(key=lambda z: 0 if z["row"] == "KRAS" else 1)
pd.DataFrame(b2_rows).to_csv(DATA_DIR / "B2_kras_raf1_ridgeline.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL C: Spacious 88.5 mm PyMOL 3.1 AF3 Relay (C1) + Clean 337-Tumor Biological Cascade (C2)
# ==============================================================================
def _af3_row(cid: str):
    return t_af3_inv[t_af3_inv["case_id"] == cid].iloc[0]


rw_wt = _af3_row("b3_01_ctnnb1_degron_btrc__wt_pS33pS37")
rw_d32 = _af3_row("b3_01_ctnnb1_degron_btrc__d32y_pS33pS37")
rw_g34 = _af3_row("b3_01_ctnnb1_degron_btrc__g34r_pS33pS37")
rw_cis = t_ct_3way[t_ct_3way["readout"].astype(str).str.contains("Cis Degron Shift at S33_S37", regex=False)].iloc[0]
cis_delta_val = float(rw_cis["mutant_mean"])
ms_prot_med = float(t_ct_ms.loc[(t_ct_ms["readout"].astype(str).str.contains("Protein", case=False)) & (t_ct_ms["genotype"] == "Mutant"), "delta_log2"].median())

c1_meta_path = DATA_DIR / "C1_af3_meta.json"
c1_meta_path.write_text(json.dumps({
    "wt_unp": str(rw_wt["iptm_unphos_mean5_sd"]).split("±")[0],
    "wt_iptm": str(rw_wt["iptm_phospho_mean5_sd"]).split("±")[0],
    "wt_pae": str(rw_wt["min_pae_unphos_to_phospho_A"]).split("->")[-1].strip(),
    "d32y_unp": str(rw_d32["iptm_unphos_mean5_sd"]).split("±")[0],
    "d32y_iptm": str(rw_d32["iptm_phospho_mean5_sd"]).split("±")[0],
    "d32y_pae": str(rw_d32["min_pae_unphos_to_phospho_A"]).split("->")[-1].strip(),
    "g34r_unp": str(rw_g34["iptm_unphos_mean5_sd"]).split("±")[0],
    "g34r_phos": str(rw_g34["iptm_phospho_mean5_sd"]).split("±")[0],
    "cis_degron": f"{cis_delta_val:.2f}".replace("-", "−"),
    "ms_prot_med": f"{ms_prot_med:.2f}",
}, indent=2, ensure_ascii=False), encoding="utf-8")
_f3_builder = FS_ROOT / "special/fig3_unit/build_fig3_special.py"
if _f3_builder.is_file():
    subprocess.run([sys.executable, str(_f3_builder), "--mode", "fig3c", "--meta", str(c1_meta_path)], check=True)

# C2: All 20 patient CTNNB1 exon-3 somatic variants cis ΔDcis typing (4 acceptor residues [12 variants] + 8 individual D32/G34 flanking variants)
sites_c2 = ["S33", "S37", "T41", "S45", "S552", "S675"]
cv_sub = t_ct_cis[t_ct_cis["target_site"].isin(sites_c2)].copy()
cv_sub["var_short"] = cv_sub["variant"].astype(str).str.replace("CTNNB1_", "", regex=False)
var_acc_map = cv_sub.groupby("var_short")["is_direct_acceptor_loss"].max()

c2_cis_rows = []
n_acc_c2 = 0
for pos_p, res_lbl in [(33, "S33"), (37, "S37"), (41, "T41"), (45, "S45")]:
    acc_vars = [v for v, a in var_acc_map.items() if a == 1 and int(cv_sub.loc[cv_sub["var_short"] == v, "mut_pos"].iloc[0]) == pos_p]
    psub = cv_sub[cv_sub["var_short"].isin(acc_vars)]
    rlbl = f"{res_lbl} ({len(acc_vars)})"
    deg_drop = float(psub[psub["target_site"].isin(["S33", "S37", "T41", "S45"])].groupby("target_site")["delta_D_cis_091c6ea2"].mean().abs().max())
    n_acc_c2 += 1
    for st in sites_c2:
        st_sub = psub[psub["target_site"] == st]
        c2_cis_rows.append(dict(
            row=rlbl,
            col=st,
            value=float(st_sub["delta_D_cis_091c6ea2"].mean()),
            sig=1 if int(st_sub["is_direct_acceptor_loss"].max()) == 1 else 0,
            row_bar=deg_drop,
        ))

flank_vars = [v for v, a in var_acc_map.items() if a == 0]
flank_rank = (
    cv_sub[cv_sub["var_short"].isin(flank_vars) & cv_sub["target_site"].isin(["S33", "S37", "T41", "S45"])]
    .groupby("var_short", as_index=False)
    .agg(pos=("mut_pos", "first"), drop=("delta_D_cis_091c6ea2", lambda s: float(s.abs().max())))
    .sort_values(["drop", "pos"], ascending=[False, True])
)
for vn in flank_rank["var_short"].tolist():
    vsub = cv_sub[cv_sub["var_short"] == vn]
    deg_drop = float(vsub.loc[vsub["target_site"].isin(["S33", "S37", "T41", "S45"]), "delta_D_cis_091c6ea2"].abs().max())
    for st in sites_c2:
        srw = vsub[vsub["target_site"] == st].iloc[0]
        c2_cis_rows.append(dict(
            row=vn,
            col=st,
            value=float(srw["delta_D_cis_091c6ea2"]),
            sig=0,
            row_bar=deg_drop,
        ))
pd.DataFrame(c2_cis_rows).to_csv(DATA_DIR / "C2_ctnnb1_20variants_cis.tsv", sep="\t", index=False)

# C3: 337 CPTAC tumors biological cascade (BTRC escape -> beta-catenin accumulation -> Wnt activation)
ct_sorted = t_ct_337.copy()
ct_sorted["is_mut"] = (ct_sorted["genotype"] == "Mutant").astype(int)
ct_sorted = ct_sorted.sort_values(["is_mut", "delta_vs_wt_pred_F_Fnew_mean"], ascending=[True, True]).reset_index(drop=True)
n_wt_ct = int((ct_sorted["is_mut"] == 0).sum())

study_color_map = {
    "PDC000149": C_BLUE, "PDC000490": C_TEAL, "PDC000126": C_CRIM, "PDC000441": C_VIOL, "PDC000615": C_AMB,
}

c3_layers = [
    ("CTNNB1 mRNA", "delta_vs_wt_obs_CTNNB1_mRNA_z", "RNA", C_SLATE),
    ("β-cat. (SCP F0)", "delta_vs_wt_pred_F_Fnew_mean", "Prot.", C_TEAL),
    ("β-cat. (MS)", "ms_delta_Protein_log2", "Prot.", C_TEAL),
    ("pS675 (SCP)", "delta_vs_wt_pred_Y_total_S675", "C-tail", C_CRIM),
    ("pS675 (MS)", "ms_delta_S675_total_log2", "C-tail", C_CRIM),
    ("pS552 (SCP)", "delta_vs_wt_pred_Y_total_S552", "C-tail", C_CRIM),
    ("pS675 stoich. (D)", "delta_vs_wt_pred_D_total_S675", "Wnt", C_CYAN),
    ("Wnt target RNA", "delta_vs_wt_obs_Wnt5_canon_mRNA_mean_z", "Wnt", C_CYAN),
]

col_ids = [f"T{idx:03d}" for idx in range(len(ct_sorted))]
t1_cols = [C_MIST if rw["is_mut"] == 0 else (C_CRIM if rw["split"] == "DEV_475_HeldOut" else C_AMB) for _, rw in ct_sorted.iterrows()]
t2_cols = [study_color_map.get(str(rw["study"]), C_SLATE) for _, rw in ct_sorted.iterrows()]
sc_vals = ct_sorted["delta_vs_wt_pred_F_Fnew_mean"].fillna(0.0).to_numpy(float)
sc_sd = float(np.nanstd(sc_vals)) if float(np.nanstd(sc_vals)) > 0 else 1.0
sc_z = np.clip(sc_vals / sc_sd, -2.4, 2.6)

c3_rows = []
for r_lbl, c_key, mod_nm, mod_col in c3_layers:
    raw_v = ct_sorted[c_key].to_numpy(float)
    wt_sd = float(np.nanstd(raw_v[:n_wt_ct]))
    denom = wt_sd if (np.isfinite(wt_sd) and wt_sd > 1e-4) else float(np.nanstd(raw_v))
    z_arr = np.clip(np.nan_to_num(raw_v / denom, nan=0.0), -1.85, 1.85)
    for j in range(len(ct_sorted)):
        c3_rows.append(dict(
            row=r_lbl, col=col_ids[j], value=float(z_arr[j]),
            module=mod_nm, module_color=mod_col, score_val=float(sc_z[j]),
            track_1=t1_cols[j], track_2=t2_cols[j],
        ))
pd.DataFrame(c3_rows).to_csv(DATA_DIR / "C3_ctnnb1_337_onco_heatmap.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL D: Volcano (D1: 121-dark-kinome discovery) + Bubble Matrix (D2: 3-cohort & MS vs RNA)
# ==============================================================================
dk_scan = t_dk_joint[
    (t_dk_joint["is_dark_121"] == True)  # noqa: E712
    & t_dk_joint["adj_beta_Z_AFK_Dshared_TCGA"].notna()
    & t_dk_joint["adj_p_Z_AFK_Dshared_TCGA"].notna()
].copy()
# Paralog-lead scan + ensure LUAD STK11 AMPK flagship sensors are visible in the discovery plot
is_ampk_hero = (dk_scan["cancer_type"] == "LUAD") & (dk_scan["driver_gene"] == "STK11") & dk_scan["dark_kinase"].isin(["SIK1", "SIK2", "MARK1", "ULK1"])
dk_vol = dk_scan[(dk_scan["is_paralog_cluster_lead"] == True) | is_ampk_hero].copy()  # noqa: E712
dk_vol["logfc"] = np.clip(dk_vol["adj_beta_Z_AFK_Dshared_TCGA"].astype(float), -1.12, 1.12)
dk_vol["neg_log10_p"] = np.clip(-np.log10(np.clip(dk_vol["adj_p_Z_AFK_Dshared_TCGA"].astype(float), 1e-17, 1.0)), 0.0, 17.0)
dk_vol["label"] = ""
dk_vol["tx"] = np.nan
dk_vol["ty"] = np.nan
dk_vol["ha"] = "center"

d1_callouts = [
    ("LUAD", "STK11", "ULK1", "STK11·ULK1", -0.70, 24.3, "center"),
    ("LUAD", "TP53", "SMG1", "TP53·SMG1", 0.70, 22.3, "center"),
    ("LUAD", "STK11", "MARK1", "STK11·MARK1", -0.70, 20.4, "center"),
    ("LUAD", "STK11", "HIPK3", "STK11·HIPK3", 0.72, 18.5, "center"),
]
for ct_v, drv_v, dk_v, lbl_v, tx_v, ty_v, ha_v in d1_callouts:
    hit_v = dk_vol[(dk_vol["cancer_type"] == ct_v) & (dk_vol["driver_gene"] == drv_v) & (dk_vol["dark_kinase"] == dk_v)]
    if len(hit_v):
        iv = hit_v.index[0]
        dk_vol.loc[iv, "label"] = lbl_v
        dk_vol.loc[iv, "tx"] = tx_v
        dk_vol.loc[iv, "ty"] = ty_v
        dk_vol.loc[iv, "ha"] = ha_v

dk_vol[["logfc", "neg_log10_p", "label", "tx", "ty", "ha"]].to_csv(DATA_DIR / "D1_dark_kinome_volcano.tsv", sep="\t", index=False)

# D2: 10 3-cohort-concordant pairs (<= 11 char row names to prevent left clipping)
d2_specs = [
    ("LUAD", "STK11", "SIK1", "STK11·SIK1", C_BLUE),
    ("LUAD", "STK11", "SIK2", "STK11·SIK2", C_BLUE),
    ("LUAD", "STK11", "MARK1", "STK11·MARK1", C_BLUE),
    ("LUAD", "STK11", "ULK1", "STK11·ULK1", C_BLUE),
    ("LUAD", "STK11", "HIPK3", "STK11·HIPK3", C_CRIM),
    ("LUAD", "TP53", "SMG1", "TP53·SMG1", C_CRIM),
    ("HNSC", "TP53", "ULK3", "TP53·ULK3", C_CRIM),
    ("KIRC", "BAP1", "CAMK1D", "BAP1·CAMK1D", C_CRIM),
    ("KIRC", "PBRM1", "IRAK1", "PBRM1·IRAK1", C_CRIM),
    ("PAAD", "SMAD4", "HIPK4", "SMAD4·HIPK4", C_CRIM),
]
d2_rows = []
for ct_e, drv_e, dk_e, r_lbl, rb_col in d2_specs:
    rw = t_dk_joint[
        (t_dk_joint["cancer_type"] == ct_e)
        & (t_dk_joint["driver_gene"] == drv_e)
        & (t_dk_joint["dark_kinase"] == dk_e)
    ].iloc[0]
    v_tcga = float(rw["adj_beta_Z_AFK_Dshared_TCGA"])
    p_tcga = float(rw["adj_p_Z_AFK_Dshared_TCGA"])
    v_cptac = float(rw["adj_beta_Z_AFK_Dshared_CPTAC"])
    p_cptac = float(rw["adj_p_Z_AFK_Dshared_CPTAC"]) if pd.notna(rw["adj_p_Z_AFK_Dshared_CPTAC"]) else 1.0
    v_dms = float(rw["ms_cohens_d_D_MS"])
    p_dms = float(rw["ms_welch_p_D_MS"])
    v_mrna = float(rw["cohens_d_Own_mRNA_CPTAC"])
    p_mrna = float(rw["welch_p_Own_mRNA_CPTAC"]) if pd.notna(rw["welch_p_Own_mRNA_CPTAC"]) else 1.0
    ms_abs = min(abs(v_dms), 1.05)
    for c_nm, cv, pv, is_cat in [
        ("TCGA SCP", v_tcga, p_tcga, True),
        ("CPTAC SCP", v_cptac, p_cptac, True),
        ("CPTAC MS", v_dms, p_dms, True),
        ("Own RNA", v_mrna, p_mrna, False),
    ]:
        d2_rows.append(dict(
            row=r_lbl,
            col=c_nm,
            size_val=float(np.clip(abs(cv), 0.12, 0.95)),
            color_val=float(np.clip(cv, -0.92, 0.92)),
            sig=1 if (is_cat and pv < 0.05) else 0,
            row_bar=float(ms_abs),
            row_bar_color=rb_col,
        ))
pd.DataFrame(d2_rows).to_csv(DATA_DIR / "D2_tsg_dark_kinome_bubbles.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL E: Bezier Alluvial (E1: TSG -> SL kinase modules) + Quadrant Scatter (E2: 1,208 CRISPR lines)
# ==============================================================================
uniq_crispr = []
for (drv, dk), grp in t_dk_crispr.groupby(["driver_gene", "dark_kinase"]):
    best_item = None
    best_p = 2.0
    for _, r in grp.iterrows():
        lp = float(r["lineage_synthetic_lethality_p"]) if pd.notna(r["lineage_synthetic_lethality_p"]) else 1.0
        pp = float(r["pancan_lineage_mRNA_adj_SL_p"]) if pd.notna(r["pancan_lineage_mRNA_adj_SL_p"]) else 1.0
        ld = float(r["lineage_synthetic_lethality_d"]) if pd.notna(r["lineage_synthetic_lethality_d"]) else np.nan
        pd_v = float(r["pancan_lineage_mRNA_adj_SL_beta"]) if pd.notna(r["pancan_lineage_mRNA_adj_SL_beta"]) else np.nan
        if np.isfinite(ld) and lp < pp and lp < best_p:
            best_p = lp
            best_item = dict(drv=str(drv), dk=str(dk), sl=ld, p=lp, rna=float(r["lineage_own_mRNA_d"]))
        elif np.isfinite(pd_v) and pp <= lp and pp < best_p:
            best_p = pp
            best_item = dict(drv=str(drv), dk=str(dk), sl=pd_v, p=pp, rna=float(r["pancan_own_mRNA_d"]))
    if best_item is not None and np.isfinite(best_item["sl"]) and np.isfinite(best_item["rna"]):
        uniq_crispr.append(best_item)
df_uc = pd.DataFrame(uniq_crispr)

# E1: Alluvial ribbon network from non-kinase TSGs to validated synthetic-lethal dark-kinase classes (SL > 0.18, P < 0.05)
sl_hits_df = df_uc[(df_uc["sl"] > 0.18) & (df_uc["p"] < 0.05)].copy()


def _dk_mod(dk_nm: str) -> str:
    if dk_nm in ("MAP3K11", "MAP3K20", "MAP4K1", "MAP4K3", "TAOK2"):
        return "MAP3K"
    if dk_nm in ("TTBK2", "NEK9", "CSNK2A3", "SBK1"):
        return "TTBK"
    if dk_nm in ("SIK3", "SIK2", "MARK1", "NIM1K"):
        return "SIK"
    if dk_nm in ("MYLK2", "LATS2", "STK26", "ACVR1"):
        return "LATS"
    return "ULK"


tsg_col_e1 = {"TP53": C_CRIM, "BAP1": C_VIOL, "CTNNB1": C_TEAL, "PBRM1": C_BLUE, "SMAD4": C_AMB}
mod_col_e1 = {"MAP3K": "#334155", "TTBK": "#4E6E81", "SIK": "#5F8D4E", "LATS": "#0F766E", "ULK": "#7C6F64"}

sl_hits_df["dk_mod"] = sl_hits_df["dk"].map(_dk_mod)
e1_agg = sl_hits_df.groupby(["drv", "dk_mod"], as_index=False)["sl"].sum()
tsg_ord_e1 = ["TP53", "BAP1", "CTNNB1", "PBRM1", "SMAD4"]
mod_ord_e1 = ["MAP3K", "TTBK", "SIK", "LATS", "ULK"]
e1_agg["s_ord"] = e1_agg["drv"].map(lambda x: tsg_ord_e1.index(x) if x in tsg_ord_e1 else 9)
e1_agg["t_ord"] = e1_agg["dk_mod"].map(lambda x: mod_ord_e1.index(x) if x in mod_ord_e1 else 9)
e1_agg = e1_agg.sort_values(["s_ord", "t_ord"])
e1_out = pd.DataFrame({
    "source": e1_agg["drv"],
    "target": e1_agg["dk_mod"],
    "value": e1_agg["sl"].astype(float),
    "source_color": e1_agg["drv"].map(lambda x: tsg_col_e1.get(x, C_SLATE)),
    "target_color": e1_agg["dk_mod"].map(lambda x: mod_col_e1.get(x, C_SLATE)),
})
e1_out.to_csv(DATA_DIR / "E1_tsg_sl_alluvial.tsv", sep="\t", index=False)

# E2: 254 unique compensatory dark-kinase candidates across 1,208 DepMap CRISPR lines (RNA shift vs CRISPR SL)
is_sl_sig = (df_uc["sl"] > 0.18) & (df_uc["p"] < 0.05)
df_uc["x"] = np.clip(df_uc["rna"].astype(float), -1.45, 1.15)
df_uc["y"] = np.clip(df_uc["sl"].astype(float), -0.72, 1.05)
df_uc["category"] = np.where(is_sl_sig, "SL hit", "Other")
df_uc["color"] = np.where(is_sl_sig, "#E8625C", C_MIST)
df_uc["ord"] = np.where(is_sl_sig, 1, 0)
df_uc = df_uc.sort_values("ord").reset_index(drop=True)
df_uc["label"] = ""
df_uc["tx"] = np.nan
df_uc["ty"] = np.nan
df_uc["ha"] = "center"

e2_callouts = [
    ("PBRM1", "SIK3", "PBRM1·SIK3", -2.22, 1.30, "left"),
    ("TP53", "MAP3K11", "TP53·MAP3K11", 2.45, 1.12, "right"),
    ("BAP1", "PASK", "BAP1·PASK", -2.22, 0.68, "left"),
    ("CTNNB1", "MYLK2", "CTNNB1·MYLK2", 2.45, -0.32, "right"),
]
for drv_q, dk_q, lbl_q, tx_q, ty_q, ha_q in e2_callouts:
    hq = df_uc[(df_uc["drv"] == drv_q) & (df_uc["dk"] == dk_q)]
    if len(hq):
        iq = hq.index[0]
        df_uc.loc[iq, "label"] = lbl_q
        df_uc.loc[iq, "tx"] = tx_q
        df_uc.loc[iq, "ty"] = ty_q
        df_uc.loc[iq, "ha"] = ha_q

df_uc[["x", "y", "category", "color", "label", "tx", "ty", "ha"]].to_csv(DATA_DIR / "E2_crispr_vs_rna_scatter.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL F: BeatAML primary patient AML TKI potency (F1) & FLT3-ITD quizartinib response (F2)
# ==============================================================================
baml_sorted = t_baml_9tki.sort_values("full_spearman_v2_133k_phospho", ascending=False).reset_index(drop=True)
baml_callouts = {
    "Selumetinib": ("Selumetinib", -0.08, 0.50, "left"),
    "Trametinib": ("Trametinib", -0.08, 0.40, "left"),
    "Quizartinib": ("Quizartinib", 0.22, 0.14, "left"),
}
f1_rows = []
for _, rw in baml_sorted.iterrows():
    inh_full = str(rw["inhibitor"]).split(" (")[0].strip()
    xm = float(rw["full_spearman_target_mRNA"])
    ys = float(rw["full_spearman_v2_133k_phospho"])
    lbl_b, tx_b, ty_b, ha_b = baml_callouts.get(inh_full, ("", np.nan, np.nan, "left"))
    f1_rows.append(dict(
        x=round(xm, 4), y=round(ys, 4),
        category="SCP2000", color=C_CRIM,
        label=lbl_b, tx=tx_b, ty=ty_b, ha=ha_b,
    ))
pd.DataFrame(f1_rows).to_csv(DATA_DIR / "F1_beataml_9tki_lollipop.tsv", sep="\t", index=False)

p_flt3_quiz = float(t_baml_geno.loc[(t_baml_geno["genotype"] == "FLT3_ITD") & (t_baml_geno["target_kinase"] == "FLT3"), "p_ex_vivo_sensitivity"].iloc[0])
f2_grp = t_baml_flt3_pp["genotype"].replace({"Mutant": "FLT3-ITD", "WT": "WT"})
f2_out = pd.DataFrame({
    "row": f2_grp, "group": f2_grp,
    "value": t_baml_flt3_pp["quizartinib_wt_z"].astype(float),
    "color": np.where(t_baml_flt3_pp["genotype"] == "Mutant", C_BLUE, C_SLATE),
}).sort_values("row")
f2_out.to_csv(DATA_DIR / "F2_flt3_quiz_ridgeline.tsv", sep="\t", index=False)


# ==============================================================================
# PANEL G: I-SPY2 clinical PARPi pCR rates (G1), intra-HRD+ vs RPPA forest (G2), & spacious 142-patient ROC (G3)
# ==============================================================================
def _clin_row(coh_sub: str, strat_sub: str, bio_sub: str):
    m = (
        t_parpi_clin["cohort"].astype(str).str.contains(coh_sub, regex=False)
        & t_parpi_clin["stratum"].astype(str).str.contains(strat_sub, regex=False)
        & t_parpi_clin["biomarker"].astype(str).str.contains(bio_sub, regex=False)
    )
    return t_parpi_clin[m].iloc[0]


g1_specs = [
    ("Olaparib", "Olaparib", "All Olaparib", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)"),
    ("Veliparib", "Veliparib", "All Veliparib", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)"),
    ("HRD+ Olaparib", "Olaparib", "Intra-HRD+", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)"),
    ("HRD+ Veliparib", "Veliparib", "Intra-HRD+", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)"),
]
g1_rows = []
for fac_g, coh_g, st_g, bio_g in g1_specs:
    rw = _clin_row(coh_g, st_g, bio_g)
    g1_rows.extend([
        dict(group="High DDR", x=fac_g, mean=round(float(rw["high_pcr_pct"]), 2), color=C_CRIM, ls="-", filled=1),
        dict(group="Low DDR", x=fac_g, mean=round(float(rw["low_pcr_pct"]), 2), color=C_GRAY, ls="--", filled=0),
    ])
pd.DataFrame(g1_rows).to_csv(DATA_DIR / "G1_ispy2_pcr_rate_bars.tsv", sep="\t", index=False)

g2_specs = [
    ("Olaparib DDR", "Olaparib", "All Olaparib", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", C_CRIM),
    ("PARPi7 signature", "Olaparib", "All Olaparib", "Official I-SPY2 PARPi7", C_VIOL),
    ("DDR mRNA", "Olaparib", "All Olaparib", "Substrate-mRNA KSEA: 5-Kinase DDR", C_AMB),
    ("Veliparib DDR", "Veliparib", "All Veliparib", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", C_BLUE),
    ("HRD+ CHEK1", "Veliparib", "Intra-HRD+", "CHEK1 Predicted Site Phosphorylation (Y_total)", C_TEAL),
    ("HRD+ DDR", "Veliparib", "Intra-HRD+", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", C_BLUE),
    ("LCM-RPPA", "Veliparib", "Intra-HRD+", "Paired LCM-RPPA Measured CHK1_S345", C_GRAY),
]
g2_rows = []
for lbl, coh_s, st_s, bio_s, col_h in g2_specs:
    rw = _clin_row(coh_s, st_s, bio_s)
    auc_v = float(rw["auroc_pcr"])
    pv = float(rw["mannwhitney_p"])
    lo_v, hi_v = auroc_logit_ci(auc_v, int(rw["n_pcr"]), int(rw["n_patients"]))
    g2_rows.append(dict(item=lbl, hr=auc_v, lo=lo_v, hi=hi_v, p_val=pv, p_text=fmt_p(pv), color=col_h))
pd.DataFrame(g2_rows).to_csv(DATA_DIR / "G2_ispy2_parpi_forest.tsv", sep="\t", index=False)

g3_rows = []
for arm_filter, m_base, col_roc, ls_roc in [
    ("Olaparib", "Olaparib", C_CRIM, "-"),
    ("Veliparib", "Veliparib", C_BLUE, "-"),
    ("", "Combined", C_TEAL, "--"),
]:
    sub_p = t_ispy_pp[t_ispy_pp["arm"].astype(str).str.contains(arm_filter, regex=False)] if arm_filter else t_ispy_pp
    yb = (sub_p["response"] == "pCR").astype(int).to_numpy()
    sc = sub_p["ddr_score_z"].astype(float).to_numpy()
    auc_emp = float(roc_auc_score(yb, sc))
    fpr_a, tpr_a, _ = roc_curve(yb, sc)
    for fx, ty in zip(fpr_a, tpr_a):
        g3_rows.append(dict(method=f"{m_base} {auc_emp:.2f}", fpr=float(fx), tpr=float(ty), color=col_roc, ls=ls_roc))
pd.DataFrame(g3_rows).to_csv(DATA_DIR / "G3_ispy2_142patients_roc.tsv", sep="\t", index=False)

n_sl_hits = int(is_sl_sig.sum())
panel_meta = {
    "data/A2_pertumor_box_hero.tsv": {
        "p_badge": f"P {fmt_p(p_a2)}" if fmt_p(p_a2).startswith("<") else f"P = {fmt_p(p_a2)}",
    },
    "data/B2_kras_raf1_ridgeline.tsv": {
        "p_badge": f"d = {d_raf_braf:.2f}",
    },
    "data/C3_ctnnb1_337_onco_heatmap.tsv": {
        "cut_col_idx": n_wt_ct,
        "track_labels": ["Exon-3", "Cohort"],
        "track_legend": [["WT (304)", C_MIST], ["Held-out Mut", C_CRIM], ["Ref. Mut", C_AMB]],
        "score_label": "β-cat. Δ",
    },
    "data/E1_tsg_sl_alluvial.tsv": {
        "footer_stat": f"{n_sl_hits} CRISPR SL pairs",
    },
    "data/F1_beataml_9tki_lollipop.tsv": {},
    "data/F2_flt3_quiz_ridgeline.tsv": {
        "p_badge": f"P = {fmt_p(p_flt3_quiz)}",
    },
}
(DATA_DIR / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")

fs.write_used_tables(str(OUT_DIR))
print("Fig3 prep complete: 19 tables processed.")
