#!/usr/bin/env python3
"""Prepare Supplementary Figure 22 data tables for latent geometry, dropout recovery, and virtual-cell benchmarks.

Exports cumulative variance spectra, matched-dimension kinase activity curves, frozen RNA foundation-model comparisons, Jacobian attribution energies, eight kinase signaling-program correlations, dropout and narrow-panel recovery curves, cross-domain subspace overlaps, and perturbation proteomics evaluations. These analyses characterize the dimensionality and transferability of learned signaling representations.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("FS_FIG", "FigS22")
HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
D.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs

fs.apply(out_dir=str(OUT_DIR))

COL_SCP = "#C63D43"
COL_SCP_ALT = "#D97757"
COL_BLUE = "#3B6E8C"
COL_TEAL = "#6495AD"
COL_SLATE = "#7A8E9E"
COL_LIGHT = "#9DB0BE"
COL_PALE = "#CBD5E1"

t_spec = fs.table("FigS22b_SingularSpectrum")
t_kcurve = fs.table("FigS22c_MatchedDimCurve")
t_fnd = fs.table("FigS22c_FoundationModels")
t_jac = fs.table("FigS22d_CumulativeJacobian")
t_mod = fs.table("FigS22d_SignalingModules")
t_drop = fs.table("FigS22e_DropoutRecovery")
t_pan = fs.table("FigS22e_NarrowPanels")
t_dom = fs.table("FigS22f_CrossDomainSubspace")
t_pvc = fs.table("FigS22f_PerturbAndVirtualCell")

# ==============================================================================
# Panel B: Cumulative variance explained across rank k
# ==============================================================================
b_specs = [
    ("CPTAC_VAL_567_Blind_Tumors", "Decoded_Protein_Adjusted_Phosphorylation", "Catalytic phospho", COL_SCP, "-", "o"),
    ("Tahoe_379_Drug_Perturbations", "SCP2000_Decoded_Signaling_33101", "Drug signaling", COL_SCP_ALT, "-", "s"),
    ("CPTAC_VAL_567_Blind_Tumors", "SCP2000_Core_Program_64", "SCP2000 64-D", COL_BLUE, "-", "^"),
    ("CPTAC_VAL_567_Blind_Tumors", "Proteome_Abundance_Space", "Proteome", COL_TEAL, "--", "D"),
    ("CPTAC_VAL_567_Blind_Tumors", "Coding_Transcriptome_18655", "Tumor mRNA", COL_SLATE, "--", "v"),
]
b_ks = [1, 2, 4, 8, 16, 32, 64]
rows_b = []
for coh, rep, lbl, col_hex, ls_str, mk in b_specs:
    sub = t_spec[(t_spec["cohort"] == coh) & (t_spec["representation"] == rep) & (t_spec["rank_k"].isin(b_ks))].sort_values("rank_k")
    for _, rw in sub.iterrows():
        xv = int(rw["rank_k"])
        yv = float(rw["cum_var_explained_frac"])
        rows_b.append({"group": lbl, "x": xv, "mean": yv, "color": col_hex, "ls": ls_str, "marker": mk})
pd.DataFrame(rows_b).to_csv(D / "B_spectrum.tsv", sep="\t", index=False)

# ==============================================================================
# Panel C: Matched-dimension k curve (left) + frozen RNA foundation models (right)
# ==============================================================================
c_specs = [
    ("SCP2000_Joint_Signaling_Space", "SCP2000", COL_SCP, "-", "o"),
    ("Proteome_Supervised_PCA", "Proteome", COL_BLUE, "-", "s"),
    ("Curated_Regulon_Pathway_PCA", "Pathway", COL_TEAL, "--", "^"),
    ("Unsupervised_Transcriptome_PCA", "RNA PCA", COL_SLATE, "--", "D"),
]
c_ks = [4, 8, 16, 32, 64, 160]
rows_ck = []
for rep, lbl, col_hex, ls_str, mk in c_specs:
    sub = t_kcurve[(t_kcurve["representation"] == rep) & (t_kcurve["dim_k"].isin(c_ks))].sort_values("dim_k")
    for _, rw in sub.iterrows():
        xv = int(rw["dim_k"])
        yv = float(rw["kinhub_159_catalytic_ksea_r"])
        rows_ck.append({"group": lbl, "x": xv, "mean": yv, "color": col_hex, "ls": ls_str, "marker": mk})
pd.DataFrame(rows_ck).to_csv(D / "C_matched_k.tsv", sep="\t", index=False)

fnd_specs = [
    ("scGPT-Human_CLS (Official Frozen, Shared K562)", "scGPT", COL_PALE),
    ("scVI_NB_VAE_128D (Unsupervised Deep RNA Generative Model, 0 MS Labels)", "scVI", COL_LIGHT),
    ("Geneformer-V2-104M_CLS (Official Frozen, Shared K562, Equal-2048)", "GF-V2", COL_SLATE),
    ("Geneformer-V1-10M_MeanPool (Official Frozen, Shared K562)", "GF-V1", COL_TEAL),
    ("mRNA_PCA_256", "RNA PCA", COL_BLUE),
    ("SCP2000_091c6ea2_Emb256Only (256-D Catalytic Encoder)", "SCP2000", COL_SCP),
]
rows_cf = []
for fac_lbl, col_nm in [("Kinase", "kinase_drugs_median_AUROC"), ("All drugs", "all_drugs_median_AUROC")]:
    for raw_rep, m_lbl, col_hex in fnd_specs:
        sub = t_fnd[t_fnd["representation"] == raw_rep]
        if len(sub):
            yv = float(sub.iloc[0][col_nm])
            rows_cf.append({"facet": fac_lbl, "method": m_lbl, "value": yv, "color": col_hex})
pd.DataFrame(rows_cf).to_csv(D / "C_foundation.tsv", sep="\t", index=False)

# ==============================================================================
# Panel D: White-box Jacobian cumulative attribution (left) + 8 kinase modules (right)
# ==============================================================================
d_pcts = [1, 10, 20, 40, 75, 100]
rows_dj = []
for _, rw in t_jac[t_jac["top_gene_pct"].isin(d_pcts)].sort_values("top_gene_pct").iterrows():
    xv = int(rw["top_gene_pct"])
    yv = float(rw["cum_latent_jacobian_energy_pct"])
    rows_dj.append({"group": "Encoder", "x": xv, "mean": yv, "color": COL_SCP, "ls": "-", "marker": "o"})
pd.DataFrame(rows_dj).to_csv(D / "D_jacobian.tsv", sep="\t", index=False)

mod_label_map = {
    "Proteostasis_Casein_Kinase": "Proteostasis",
    "Cell_Cycle_Mitosis": "Cell cycle",
    "PI3K_AKT_mTOR_Growth": "PI3K/AKT",
    "MAPK_ERK_Cascade": "MAPK/ERK",
    "Second_Messenger_PKA_PKC": "PKA/PKC",
    "JAK_STAT_Immune_Cytokine": "JAK/STAT",
    "Focal_Adhesion_Cytoskeleton": "Adhesion",
    "DNA_Damage_Checkpoint": "Checkpoint",
}
t_mod_sorted = t_mod.sort_values("scp2000_32d_catalytic_r", ascending=False)
rows_dm = []
for _, rw in t_mod_sorted.iterrows():
    fac_lbl = mod_label_map.get(str(rw["signaling_module"]), str(rw["signaling_module"]))
    for m_lbl, col_nm, col_hex in [
        ("mRNA", "module_kinase_mrna_mean_r", COL_PALE),
        ("RNA PCA", "unsupervised_rna_pca_32d_r", COL_TEAL),
        ("SCP2000", "scp2000_32d_catalytic_r", COL_SCP),
    ]:
        yv = float(rw[col_nm])
        rows_dm.append({"facet": fac_lbl, "method": m_lbl, "value": yv, "color": col_hex})
pd.DataFrame(rows_dm).to_csv(D / "D_modules.tsv", sep="\t", index=False)

# ==============================================================================
# Panel E: Random gene dropout recovery (left) + commercial narrow panels (right)
# ==============================================================================
e_rates = [0.0, 0.2, 0.5, 0.7, 0.9, 0.95]
e_specs = [
    ("scp2000_all_32686_uncentered_r", "SCP2000", COL_SCP, "-", "o"),
    ("scp2000_decoupled_uncentered_r", "Decoupled", COL_SCP_ALT, "-", "s"),
    ("ppca_imputed_parent_mrna_all_uncentered_r", "PPCA mRNA", COL_BLUE, "--", "^"),
    ("raw_masked_parent_mrna_all_uncentered_r", "Raw mRNA", COL_LIGHT, "--", "v"),
]
t_drop_sub = t_drop[t_drop["dropout_rate"].isin(e_rates)].sort_values("dropout_rate")
rows_ed = []
for col_nm, lbl, col_hex, ls_str, mk in e_specs:
    for _, rw in t_drop_sub.iterrows():
        xv = int(round(float(rw["dropout_rate"]) * 100.0))
        yv = float(rw[col_nm])
        rows_ed.append({"group": lbl, "x": xv, "mean": yv, "color": col_hex, "ls": ls_str, "marker": mk})
pd.DataFrame(rows_ed).to_csv(D / "E_dropout.tsv", sep="\t", index=False)

pan_specs = [
    ("Broad_LINCS_L1000_978", "L1000"),
    ("NanoString_PanCancer_770", "PanCan."),
    ("10x_Xenium_Tumor_FFPE_480", "X480"),
    ("10x_Xenium_MultiTissue_377", "X377"),
]
rows_ep = []
for pid, fac_lbl in pan_specs:
    sub = t_pan[t_pan["panel_id"] == pid]
    if len(sub):
        rw = sub.iloc[0]
        v_mrna = float(rw["ppca_imputed_offchip_mrna_uncentered_r"])
        v_scp = float(rw["scp2000_offchip_sites_uncentered_r"])
        rows_ep.append({"facet": fac_lbl, "method": "PPCA mRNA", "value": v_mrna, "color": COL_LIGHT})
        rows_ep.append({"facet": fac_lbl, "method": "SCP2000", "value": v_scp, "color": COL_SCP})
pd.DataFrame(rows_ep).to_csv(D / "E_panels.tsv", sep="\t", index=False)

# ==============================================================================
# Panel F: Cross-domain 32-D subspace + BenchmarKIN/Hijazi MS + Virtual-cell plug-in
# ==============================================================================
dom_specs = [
    ("Blind_CPTAC_VAL_567_31Cohorts", "CPTAC"),
    ("Blind_APOLLO_EXT_106_ExternalTumors", "APOLLO"),
    ("Tahoe_100M_379_DrugPerturbations", "Tahoe"),
]
t_dom32 = t_dom[t_dom["subspace_dim_k"] == 32]
rows_fs = []
for raw_dom, fac_lbl in dom_specs:
    sub = t_dom32[t_dom32["target_domain"] == raw_dom]
    if len(sub):
        rw = sub.iloc[0]
        v_rna = float(rw["raw_transcriptome_pca_subspace_overlap"])
        v_scp = float(rw["scp2000_subspace_overlap"])
        rows_fs.append({"facet": fac_lbl, "method": "RNA PCA", "value": v_rna, "color": COL_LIGHT})
        rows_fs.append({"facet": fac_lbl, "method": "SCP2000", "value": v_scp, "color": COL_SCP})
pd.DataFrame(rows_fs).to_csv(D / "F_subspace.tsv", sep="\t", index=False)

rows_fp = []
for raw_task, fac_lbl in [
    ("BenchmarKIN_215_WetLab_Perturbation_MS_Full", "BenchmarKIN"),
    ("Hijazi_59_KinaseInhibitors_Paired_WetLab_MS", "Hijazi MS"),
]:
    sub = t_pvc[t_pvc["task_name"] == raw_task]
    if len(sub):
        rw = sub.iloc[0]
        for m_lbl, col_nm, col_hex in [
            ("Shuffled", "shuffled_control_score", COL_PALE),
            ("Protein", "parent_protein_baseline_score", COL_LIGHT),
            ("Full RNA", "transcriptome_baseline_score", COL_SLATE),
            ("64-D PCA", "transcriptome_64d_pca_score", COL_TEAL),
            ("SCP2000", "scp2000_score", COL_SCP_ALT),
            ("64-D SCP2000", "scp2000_64d_bottleneck_score", COL_SCP),
        ]:
            yv = float(rw[col_nm])
            rows_fp.append({"facet": fac_lbl, "method": m_lbl, "value": yv, "color": col_hex})
pd.DataFrame(rows_fp).to_csv(D / "F_perturb_ms.tsv", sep="\t", index=False)

rows_fv = []
for raw_task, fac_lbl in [
    ("VirtualCell_PlugIn_Nordmann_Skin_MS_Arc_STATE_ST_SE_600M", "STATE"),
    ("VirtualCell_PlugIn_Nordmann_Skin_MS_Tahoe_x1_70M", "Tx1-70M"),
    ("VirtualCell_PlugIn_Nordmann_Skin_MS_Tahoe_x1_1.3B", "Tx1-1.3B"),
    ("VirtualCell_PlugIn_TEN_Bulk_Skin_Biopsies_GSE297863_Arc_STATE_ST_SE_600M", "STATE "),
]:
    sub = t_pvc[t_pvc["task_name"] == raw_task]
    if len(sub):
        rw = sub.iloc[0]
        for m_lbl, col_nm, col_hex in [
            ("Shuffled", "shuffled_control_score", COL_PALE),
            ("VC mRNA", "transcriptome_baseline_score", COL_TEAL),
            ("SCP2000", "scp2000_score", COL_SCP),
        ]:
            yv = float(rw[col_nm])
            rows_fv.append({"facet": fac_lbl, "method": m_lbl, "value": yv, "color": col_hex})
pd.DataFrame(rows_fv).to_csv(D / "F_virtual_cell.tsv", sep="\t", index=False)

(D / "PANEL_META.json").write_text(json.dumps({}, indent=2), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("Prepared FigS22 A-F tables cleanly.")
