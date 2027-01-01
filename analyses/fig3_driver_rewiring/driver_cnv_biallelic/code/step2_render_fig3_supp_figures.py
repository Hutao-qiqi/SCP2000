#!/usr/bin/env python3
"""Render supplementary figures and source-data tables for oncogene copy-number, instability, and co-mutation analyses.

Reads computed TSV outputs covering amplification stoichiometry decomposition, DNA-damage checkpoint
kinase correlations, KRAS co-mutation signaling and MEK-inhibitor potency, four substrate-library
KSEA benchmarks, and tumor-suppressor biallelic dosage gradients. Exports PDF, PNG, and source-data
tables comparing predicted phosphosignaling against measured proteomic and transcriptomic controls.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
OUT_DIR = ROOT / "experiments/bulk/fig3_supp_pack_s3gij_s12cf_20261201"
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def render_s3g_i_j() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_g = pd.read_csv(TBL_DIR / "TABLE_S3G_CNV_AMPLIFIED_PARENT_VS_STOICH_DECOMPOSITION.tsv", sep="\t")
    df_i = pd.read_csv(TBL_DIR / "TABLE_S3I_GENOMIC_INSTABILITY_DDR_KINASE_CORRELATIONS.tsv", sep="\t")
    df_j = pd.read_csv(TBL_DIR / "TABLE_S3J_KRAS_COMUTATION_SIGNALING_AND_MS.tsv", sep="\t")
    df_m = pd.read_csv(TBL_DIR / "TABLE_S3J_DEPMAP_GDSC_MEKI_SENSITIVITY.tsv", sep="\t")

    fig = plt.figure(figsize=(16.2, 11.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08], hspace=0.38, wspace=0.33)
    src_rows = []

    # -------------------------------------------------------------------------
    # Panel a: Fig. S3g — CNV-Amplified Oncogenes Parent Protein vs Hyper-Stoichiometric Phosphorylation
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    sub_g = df_g.iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(sub_g))
    h_a = 0.36
    f0_t = sub_g["tcga_delta_F0_parent_protein"].fillna(0.0).to_numpy(float)
    st_t = sub_g["tcga_delta_Stoich_phospho"].fillna(0.0).to_numpy(float)
    pms_c = sub_g["cptac_ms_delta_Parent_Protein"].fillna(0.0).to_numpy(float)
    yms_c = sub_g["cptac_ms_delta_Y_meas"].fillna(0.0).to_numpy(float)
    stms_c = yms_c - pms_c

    target_mask_g = (sub_g["role"] != "Negative_Control") if "role" in sub_g.columns else pd.Series(True, index=sub_g.index)
    cptac_real_cnv = bool(
        "cptac_has_real_dna_cnv" in sub_g.columns
        and sub_g.loc[target_mask_g, "cptac_has_real_dna_cnv"].fillna(False).astype(bool).all()
    )
    cptac_bar_tag = "Held-Out DNA CNV" if cptac_real_cnv else "Held-Out High_mRNA_Expression_Proxy"

    ax_a.axvline(0.0, color="#475569", lw=0.8, ls="--")
    # Top bar per gene: TCGA GISTIC (+2 vs 0) Predicted Parent Protein (F0) + Hyper-Stoichiometric (Y_total - F0)
    ax_a.barh(ya + h_a / 2, f0_t, height=h_a, color="#2563eb", label="TCGA GISTIC2 (+2 vs 0) Pred Parent Protein (Delta F0)")
    ax_a.barh(ya + h_a / 2, np.maximum(st_t, 0.0), left=np.maximum(f0_t, 0.0), height=h_a, color="#f59e0b", label="TCGA GISTIC2 (+2 vs 0) Pred Hyper-Stoich Phospho")
    # Bottom bar per gene: CPTAC Held-Out NonFIT Measured MS Parent Protein + Hyper-Stoichiometric MS Phospho
    ax_a.barh(ya - h_a / 2, pms_c, height=h_a, color="#0f766e", alpha=0.88, label=f"CPTAC {cptac_bar_tag} MS Parent Protein")
    ax_a.barh(ya - h_a / 2, np.maximum(stms_c, 0.0), left=np.maximum(pms_c, 0.0), height=h_a, color="#fb7185", alpha=0.88, label=f"CPTAC {cptac_bar_tag} MS Hyper-Stoich Phospho")

    labels_g = []
    for yi, (_, r) in enumerate(sub_g.iterrows()):
        gn = str(r["gene"]).replace("NegCtrl_Permuted_Amplification", "NegCtrl (Permuted)")
        labels_g.append(f"{gn} ({int(r['n_sites_133k'])} sites)")
        tot_x = max(float(f0_t[yi] + max(st_t[yi], 0.0)), float(pms_c[yi] + max(stms_c[yi], 0.0)), 0.02)
        if pd.notna(r["tcga_hyper_stoich_share_pct"]):
            r_s = f" | MS r={r['cptac_heldout_r_PredY_vs_MS']:.2f}" if pd.notna(r["cptac_heldout_r_PredY_vs_MS"]) else ""
            ms_na = " (CPTAC n<3)" if pd.isna(r["cptac_ms_delta_Y_meas"]) else ""
            ax_a.text(tot_x + 0.03, yi, f"Stoich={r['tcga_hyper_stoich_share_pct']:.0f}%{r_s}{ms_na}", va="center", ha="left", fontsize=6.4)
        src_rows.append({"panel": "FigS3g_CNV_Decomp", "item": gn, "metric_1": float(r["tcga_delta_Y_total"]), "metric_2": float(r["tcga_hyper_stoich_share_pct"]) if pd.notna(r["tcga_hyper_stoich_share_pct"]) else np.nan})

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(labels_g, fontsize=7.2)
    xmax_g = max(float((f0_t + np.maximum(st_t, 0.0)).max()), float((pms_c + np.maximum(stms_c, 0.0)).max()), 0.5) if len(sub_g) else 1.0
    ax_a.set_xlim(-0.12, xmax_g + 0.85)
    ax_a.set_xlabel("High vs Neutral Shift (SD Units: Parent Protein + Hyper-Stoichiometric Site Phosphorylation)")
    title_a = (
        "a  Fig. S3g: CNV Amplification Parent Protein vs Hyper-Stoichiometric Phosphorylation"
        if cptac_real_cnv
        else "a  Fig. S3g: TCGA DNA CNV vs CPTAC High_mRNA_Expression_Proxy Decomposition"
    )
    ax_a.set_title(title_a, pad=6)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.2)

    # -------------------------------------------------------------------------
    # Panel b: Fig. S3i — Pan-Cancer Genomic Instability vs DDR Checkpoint Kinase KSEA
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    sub_i = df_i[df_i["cohort"] == "TCGA_PanCancer_32Solid"]
    inst_order = [
        ("HRD_Genomic_Scar_Score", "HRD Score\n(TCGA)"),
        ("Chromosome_Aneuploidy_Score", "Aneuploidy\nLoad"),
        ("Log10_Nonsynonymous_TMB", "Log10 TMB\n(MC3)"),
        ("MSI_High_vs_MSS_in_GI_UCEC", "MSI-H vs MSS\n(GI/UCEC)"),
        ("PosCtrl_Replication_Stress_Score_RPS", "PosCtrl:\nRPS Score"),
        ("PosCtrl_TP53_Mutant_vs_WT", "PosCtrl:\nTP53 Mut"),
    ]
    meth_order_i = [
        ("ATR-CHEK1 Pred-Phospho KSEA", "ATR-CHEK1 Pred-Phospho KSEA", "#1d4ed8"),
        ("ATM-CHEK2 Pred-Phospho KSEA", "ATM-CHEK2 Pred-Phospho KSEA", "#3b82f6"),
        ("WEE1 Pred-Phospho KSEA", "WEE1 Pred-Phospho KSEA", "#0284c7"),
        ("Substrate-mRNA KSEA: ATR-CHEK1", "Substrate-mRNA KSEA (ATR-CHEK1)", "#64748b"),
        ("PROGENy: p53/DDR Pathway (MLM)", "PROGENy DDR/p53 Pathway", "#94a3b8"),
        ("NegCtrl: Unrelated Metabolic Receptor INSR Pred-Phospho KSEA", "NegCtrl: INSR Pred-Phospho KSEA", "#cbd5e1"),
    ]
    xb = np.arange(len(inst_order))
    wb = 0.13
    ax_b.axhline(0.0, color="#475569", lw=0.8, ls="--")
    for mi, (mk, mlbl, col) in enumerate(meth_order_i):
        vals_b = []
        for ik, _ in inst_order:
            hit = sub_i[(sub_i["genomic_instability_metric"] == ik) & (sub_i["kinase_or_pathway"] == mk)]
            rv = float(hit["pancancer_pearson_r"].iloc[0]) if len(hit) else 0.0
            vals_b.append(rv)
            src_rows.append({"panel": "FigS3i_Instability_DDR", "item": f"{ik} | {mlbl}", "metric_1": rv, "metric_2": float(hit["lineage_adj_pearson_r"].iloc[0]) if len(hit) else np.nan})
        offset = (mi - (len(meth_order_i) - 1) / 2.0) * wb
        ax_b.bar(xb + offset, vals_b, width=wb * 0.94, color=col, label=mlbl)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in inst_order], fontsize=7.0)
    ax_b.set_ylabel("Correlation with Checkpoint Kinase Activity (Pearson r)")
    ax_b.set_title("b  Fig. S3i: Genomic Instability Features vs DDR Checkpoint Kinase KSEA", pad=6)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.1, ncol=2)

    # -------------------------------------------------------------------------
    # Panel c: Fig. S3j (Left) — KRAS Co-Mutation Subtypes (STK11, KEAP1, TP53 vs KRAS-Only)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    plot_j_items = []
    # Select key LUAD & COAD contrasts with paired CPTAC MS benchmark & RNA baselines
    j_specs = [
        ("TCGA_LUAD", "KRAS+STK11 vs KRAS-only", "AMPK (PRKAA1/2) Pred-Phospho KSEA", "TCGA-LUAD KRAS+STK11: AMPK Pred-Phospho KSEA", "#1d4ed8"),
        ("CPTAC_LUAD_HeldOut_NonFIT", "KRAS+STK11 vs KRAS-only", "Measured MS KSEA: AMPK (PRKAA1/2)", "CPTAC-LUAD (Held-Out) KRAS+STK11: Measured MS AMPK KSEA", "#0f172a"),
        ("CPTAC_LUAD_HeldOut_NonFIT", "KRAS+STK11 vs KRAS-only", "AMPK (PRKAA1/2) Pred-Phospho KSEA", "CPTAC-LUAD (Held-Out) KRAS+STK11: AMPK Pred-Phospho KSEA", "#2563eb"),
        ("TCGA_LUAD", "KRAS+STK11 vs KRAS-only", "Substrate-mRNA KSEA: AMPK (PRKAA1/2)", "TCGA-LUAD KRAS+STK11: Substrate-mRNA AMPK KSEA", "#94a3b8"),
        ("TCGA_LUAD", "KRAS+STK11 vs KRAS-only", "Immune T-Cell LCK Pred-Phospho KSEA", "TCGA-LUAD KRAS+STK11: LCK Pred-Phospho KSEA", "#0284c7"),
        ("TCGA_LUAD", "KRAS+KEAP1 vs KRAS-only", "AMPK (PRKAA1/2) Pred-Phospho KSEA", "TCGA-LUAD KRAS+KEAP1: AMPK Pred-Phospho KSEA", "#3b82f6"),
        ("TCGA_LUAD", "KRAS+KEAP1 vs KRAS-only", "Immune T-Cell LCK Pred-Phospho KSEA", "TCGA-LUAD KRAS+KEAP1: LCK Pred-Phospho KSEA", "#0ea5e9"),
        ("TCGA_LUAD", "KRAS+TP53 vs KRAS-only", "Immune T-Cell LCK Pred-Phospho KSEA", "TCGA-LUAD KRAS+TP53: LCK Pred-Phospho KSEA", "#0d9488"),
        ("TCGA_COAD_READ", "KRAS+TP53 vs KRAS-only", "MAPK (RAF-MEK-ERK) Pred-Phospho KSEA", "TCGA-CRC KRAS+TP53: MAPK Pred-Phospho KSEA", "#2563eb"),
        ("TCGA_LUAD", "PosCtrl: All KRAS-Mut vs KRAS-WT", "MAPK (RAF-MEK-ERK) Pred-Phospho KSEA", "PosCtrl LUAD KRAS-Mut vs WT: MAPK KSEA", "#0f172a"),
        ("TCGA_LUAD", "KRAS+STK11 vs KRAS-only", "NegCtrl: Permuted AMPK Pred-Phospho KSEA", "NegCtrl LUAD KRAS+STK11: Permuted KSEA", "#cbd5e1"),
    ]
    for coh_j, con_j, ax_j, lbl_j, col_j in j_specs:
        hit = df_j[(df_j["cohort"] == coh_j) & (df_j["contrast"] == con_j) & (df_j["readout_or_axis"] == ax_j)]
        if len(hit) and pd.notna(hit.iloc[0]["cohens_d"]):
            rr = hit.iloc[0]
            qv = float(rr["welch_bh_fdr"]) if ("welch_bh_fdr" in rr.index and pd.notna(rr["welch_bh_fdr"])) else np.nan
            plot_j_items.append((lbl_j, float(rr["cohens_d"]), float(rr["welch_p"]), qv, col_j))
            src_rows.append({"panel": "FigS3j_CoMut_Signaling", "item": lbl_j, "metric_1": float(rr["cohens_d"]), "metric_2": float(rr["welch_p"])})

    plot_j_items = plot_j_items[::-1]
    yc = np.arange(len(plot_j_items))
    ax_c.axvline(0.0, color="#334155", lw=0.9, ls="--")
    ax_c.barh(yc, [x[1] for x in plot_j_items], height=0.64, color=[x[4] for x in plot_j_items])
    for yi, (_, dv, pv, qv, _) in enumerate(plot_j_items):
        ha_s = "left" if dv >= 0 else "right"
        off_x = 0.03 if dv >= 0 else -0.03
        q_txt = f", q={qv:.2g}" if math.isfinite(qv) else ""
        ax_c.text(dv + off_x, yi, f"d={dv:+.2f} (P={pv:.2g}{q_txt})", va="center", ha=ha_s, fontsize=6.1)
    d_vals_c = [x[1] for x in plot_j_items] if plot_j_items else [0.0]
    ax_c.set_xlim(min(d_vals_c) - 0.75, max(d_vals_c) + 0.75)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[0] for x in plot_j_items], fontsize=6.6)
    ax_c.set_xlabel("Effect Size (Cohen's d Across KRAS Co-Mutation Subtypes)")
    ax_c.set_title("c  Fig. S3j (Left): LUAD & CRC KRAS Co-Mutation AMPK / Immune / MAPK Shifts", pad=6)

    # -------------------------------------------------------------------------
    # Panel d: Fig. S3j (Right) — GDSC2 MEK Inhibitor Potency Across KRAS Co-Mutation Subtypes (Lung & CRC Lines)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    sub_m_path = TBL_DIR / "TABLE_S3J_COMUT_SUBTYPE_MEKI_POTENCY.tsv"
    if not sub_m_path.is_file():
        raise FileNotFoundError(
            f"Missing required per-subtype MEKi potency table: {sub_m_path}. "
            "Run step1_compute_fig3_supp_5panels.py first to generate TABLE_S3J_COMUT_SUBTYPE_MEKI_POTENCY.tsv."
        )
    df_sub_m = pd.read_csv(sub_m_path, sep="\t")
    sub_d = df_sub_m[(df_sub_m["dataset"] == "GDSC2") & (df_sub_m["lineage_scope"] == "Lung_and_Bowel")]
    drug_specs_d = [
        ("trametinib", "Trametinib\n(MEKi)"),
        ("pd0325901", "PD0325901\n(MEKi)"),
        ("refametinib", "Refametinib\n(MEKi)"),
        ("selumetinib", "Selumetinib\n(MEKi)"),
        ("NegCtrl_olaparib", "NegCtrl: Olaparib\n(PARPi)"),
    ]
    con_specs_d = [
        ("PosCtrl: KRAS-Mut vs KRAS-WT", "PosCtrl: All KRAS-Mut vs WT", "#0f172a"),
        ("KRAS+STK11 vs KRAS-only", "KRAS+STK11 vs KRAS-only", "#1d4ed8"),
        ("KRAS+KEAP1 vs KRAS-only", "KRAS+KEAP1 vs KRAS-only", "#3b82f6"),
        ("KRAS+TP53 vs KRAS-only", "KRAS+TP53 vs KRAS-only", "#0d9488"),
    ]
    xd = np.arange(len(drug_specs_d))
    wd = 0.19
    ax_d.axhline(0.0, color="#334155", lw=0.9, ls="--")
    for ci, (ck, clbl, col) in enumerate(con_specs_d):
        ds_vals = []
        for dr, _ in drug_specs_d:
            hit = sub_d[(sub_d["drug"] == dr) & (sub_d["contrast"] == ck)]
            dv = float(hit["cohens_d_potency"].iloc[0]) if (len(hit) and pd.notna(hit["cohens_d_potency"].iloc[0])) else 0.0
            ds_vals.append(dv)
            src_rows.append({"panel": "FigS3j_MEKi_CoMutSubtypes", "item": f"{dr} | {clbl}", "metric_1": dv, "metric_2": float(hit["welch_p"].iloc[0]) if (len(hit) and pd.notna(hit["welch_p"].iloc[0])) else np.nan})
        off_d = (ci - 1.5) * wd
        ax_d.bar(xd + off_d, ds_vals, width=wd * 0.92, color=col, label=clbl)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([dl for _, dl in drug_specs_d], fontsize=7.0)
    ax_d.set_ylim(-0.65, 1.35)
    ax_d.set_ylabel("GDSC2 Drug Sensitivity Shift (Cohen's d on -ln IC50)")
    ax_d.set_title("d  Fig. S3j (Right): MEK Inhibitor Sensitivity Across KRAS Co-Mutation Subtypes", pad=6)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.3)

    fig.suptitle("Supplementary Figure S3 (Panels g, i, j): CNV Amplification Decomposition, Genomic Instability & KRAS Co-Mutations", fontsize=10.8, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_SUPP_S3g_i_j_CNV_Instability_CoMut.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_SUPP_S3g_i_j_CNV_Instability_CoMut.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_SUPP_S3G_I_J.tsv", sep="\t", index=False)


def render_s12c_f() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_c = pd.read_csv(TBL_DIR / "TABLE_S12C_FOUR_SUBSTRATE_LIBRARIES_KSEA_BENCHMARK.tsv", sep="\t")
    df_p = pd.read_csv(TBL_DIR / "TABLE_S12C_PER_DRIVER_CANCER_PAIRS.tsv", sep="\t")
    df_f = pd.read_csv(TBL_DIR / "TABLE_S12F_TSG_BIALLELIC_VS_MONOALLELIC_GRADIENT.tsv", sep="\t")

    fig = plt.figure(figsize=(16.0, 10.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08], hspace=0.38, wspace=0.32)
    src_rows = []

    # -------------------------------------------------------------------------
    # Panel a: Fig. S12c (Left) — Four Substrate Annotation Libraries KSEA Benchmark (Held-Out CPTAC n=1,268)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    sub_c = df_c[(df_c["cptac_scope"] == "CPTAC_HeldOut_NonFIT1268") & (df_c["evaluation_set"] == "All_Driver_Kinase_Pairs")].copy()
    lib_order = ["PhosphoSitePlus", "SIGNOR", "OmniPath", "Cantley_Motif_Atlas"]
    lib_lbls = {
        "PhosphoSitePlus": "PhosphoSitePlus\n(Curated In Vivo/Vitro)",
        "SIGNOR": "SIGNOR\n(Causal Pathways)",
        "OmniPath": "OmniPath\n(Multi-DB Consensus)",
        "Cantley_Motif_Atlas": "Cantley Motif Atlas\n(Synthetic Peptide PSSM)",
    }
    sub_c = sub_c.set_index("substrate_library").loc[lib_order].reset_index()
    xa = np.arange(len(sub_c))
    wa = 0.19
    ax_a.axhline(0.0, color="#475569", lw=0.8, ls="--")
    for mi, (col_nm, lbl_m, col_c) in enumerate([
        ("r_PredPhospho_KSEA_vs_MS", "Pred-Phospho KSEA vs MS KSEA", "#1d4ed8"),
        ("r_MS_ParentProtein_KSEA_vs_MS", "Measured Parent-Protein KSEA", "#0f766e"),
        ("r_Substrate_mRNA_KSEA_vs_MS", "Substrate-mRNA KSEA", "#64748b"),
        ("r_NegCtrl_RewiredEdges_vs_MS", "NegCtrl: Rewired Substrate Edges", "#cbd5e1"),
    ]):
        vals = sub_c[col_nm].to_numpy(float)
        off = (mi - 1.5) * wa
        bars = ax_a.bar(xa + off, vals, width=wa * 0.93, color=col_c, label=lbl_m)
        if mi == 0:
            for xi, v in enumerate(vals):
                ax_a.text(xi + off, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1e3a8a")
        for xi, v in enumerate(vals):
            src_rows.append({"panel": "FigS12c_Library_Benchmark", "item": f"{lib_order[xi]} | {lbl_m}", "metric_1": float(v), "metric_2": float(sub_c["n_evaluated_driver_kinase_pairs"].iloc[xi])})

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([f"{lib_lbls[l]}\n({int(sub_c.loc[i, 'n_covered_kinases_422'])} kinases)" for i, l in enumerate(lib_order)], fontsize=6.9)
    ax_a.set_ylim(min(-0.08, float(sub_c["r_NegCtrl_RewiredEdges_vs_MS"].min()) - 0.05), max(0.58, float(sub_c["r_PredPhospho_KSEA_vs_MS"].max()) + 0.12))
    ax_a.set_ylabel("Correlation with Measured MS Driver Shift (Pearson r)")
    ax_a.set_title("a  Fig. S12c (Left): Four Kinase-Substrate Libraries KSEA Benchmark (Held-Out CPTAC)", pad=6)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.4)

    # -------------------------------------------------------------------------
    # Panel b: Fig. S12c (Right) — Canonical Pathway Effectors Driver Shift Scatter Across 4 Libraries
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    lib_colors = {"PhosphoSitePlus": "#1d4ed8", "SIGNOR": "#7c3aed", "OmniPath": "#0d9488", "Cantley_Motif_Atlas": "#ea580c"}
    ax_b.axhline(0.0, color="#cbd5e1", lw=0.8, ls="--")
    ax_b.axvline(0.0, color="#cbd5e1", lw=0.8, ls="--")
    sub_can = df_c[(df_c["cptac_scope"] == "CPTAC_HeldOut_NonFIT1268") & (df_c["evaluation_set"] == "PosCtrl_Canonical_Pathway_Effectors")].set_index("substrate_library")
    for l_nm in lib_order:
        sp = df_p[df_p["library"] == l_nm]
        if len(sp) == 0:
            continue
        r_can = float(sub_can.loc[l_nm, "r_PredPhospho_KSEA_vs_MS"]) if l_nm in sub_can.index else np.nan
        lbl_s = f"{l_nm.replace('_', ' ')} (n={len(sp)}, r={r_can:.2f})"
        ax_b.scatter(sp["d_Measured_MS_KSEA"], sp["d_PredPhospho_KSEA"], s=20, alpha=0.72, color=lib_colors[l_nm], label=lbl_s)
        if len(sp) >= 5:
            m_sl, b_ic = np.polyfit(sp["d_Measured_MS_KSEA"], sp["d_PredPhospho_KSEA"], 1)
            xs = np.linspace(float(sp["d_Measured_MS_KSEA"].min()), float(sp["d_Measured_MS_KSEA"].max()), 50)
            ax_b.plot(xs, m_sl * xs + b_ic, color=lib_colors[l_nm], lw=1.2, alpha=0.85)
    ax_b.set_xlabel("Measured Mass Spectrometry KSEA Driver Shift (Cohen's d, Mutant vs WT)")
    ax_b.set_ylabel("Predicted-Phospho KSEA Driver Shift (Cohen's d)")
    ax_b.set_title("b  Fig. S12c (Right): Canonical Driver-Effector Shifts Across Four Libraries", pad=6)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.5)

    # -------------------------------------------------------------------------
    # Panel c: Fig. S12f (Left) — TCGA Tumor Suppressor 3-Tier Allelic Dosage Gradient (n=8,895)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    sub_ft = df_f[df_f["cohort"] == "TCGA_PanCancer_LineageAdj"]
    tsg_order = ["PTEN", "RB1", "STK11", "NF1", "TSC1_TSC2"]
    xc = np.arange(len(tsg_order))
    wc = 0.25
    ax_c.axhline(0.0, color="#475569", lw=0.8, ls="--")

    # Plot sign-aligned effect sizes (so STK11 AMPK loss -d is plotted upward as expected inactivation magnitude, clearly labeled!)
    d_mono_pred, d_bi_pred, d_bi_mrna, d_bi_neg = [], [], [], []
    for tg in tsg_order:
        sgn = -1.0 if tg == "STK11" else 1.0
        rp = sub_ft[(sub_ft["tsg"] == tg) & (sub_ft["method_category"] == "PredPhospho_KSEA_Primary")]
        rs = sub_ft[(sub_ft["tsg"] == tg) & (sub_ft["method_category"] == "PredSite_Phospho_Primary")]
        # Use primary KSEA (or site if stronger/equal; show Pred-Phospho KSEA consistently across all 5 TSGs!)
        r_use = rp.iloc[0]
        rm = sub_ft[(sub_ft["tsg"] == tg) & (sub_ft["readout"].str.startswith("Substrate-mRNA KSEA"))].iloc[0]
        rn = sub_ft[(sub_ft["tsg"] == tg) & (sub_ft["method_category"] == "Negative_Control")].iloc[0]
        d_mono_pred.append(sgn * float(r_use["d_Monoallelic_vs_WT"]))
        d_bi_pred.append(sgn * float(r_use["d_Biallelic_vs_WT"]))
        d_bi_mrna.append(sgn * float(rm["d_Biallelic_vs_WT"]))
        d_bi_neg.append(sgn * float(rn["d_Biallelic_vs_WT"]))
        src_rows.append({"panel": "FigS12f_TCGA_Dosage", "item": tg, "metric_1": float(r_use["d_Monoallelic_vs_WT"]), "metric_2": float(r_use["d_Biallelic_vs_WT"])})

    ax_c.bar(xc - wc, d_mono_pred, width=wc * 0.92, color="#60a5fa", label="Monoallelic Hit vs WT (Pred-Phospho KSEA)")
    ax_c.bar(xc, d_bi_pred, width=wc * 0.92, color="#1d4ed8", label="Biallelic Inactivation vs WT (Pred-Phospho KSEA)")
    ax_c.bar(xc + wc, d_bi_mrna, width=wc * 0.92, color="#64748b", label="Biallelic vs WT (Substrate-mRNA KSEA)")
    for xi, (vm, vb) in enumerate(zip(d_mono_pred, d_bi_pred)):
        ax_c.text(xi, max(vb, 0.02) + 0.02, f"{vm:.2f}->{vb:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1e3a8a")

    tsg_xlabels = [
        "PTEN\n(AKT/mTOR UP)",
        "RB1\n(CDK1/2 UP)",
        "STK11\n(AMPK DOWN, |d|)",
        "NF1\n(RAF-MEK-ERK UP)",
        "TSC1/TSC2\n(mTOR/S6K UP)",
    ]
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(tsg_xlabels, fontsize=6.9)
    ax_c.set_ylim(min(-0.15, min(d_bi_mrna) - 0.10), max(d_bi_pred) + 0.18)
    ax_c.set_ylabel("Expected-Direction Downstream Shift vs Diploid WT (Cohen's d)")
    ax_c.set_title("c  Fig. S12f (Left): TCGA Monoallelic vs Biallelic TSG Dosage Gradient", pad=6)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.3)

    # -------------------------------------------------------------------------
    # Panel d: Fig. S12f (Right) — CPTAC Paired Mass Spectrometry Gold-Standard Validation
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    sub_fc = df_f[df_f["cohort"] == "CPTAC_HeldOut_NonFIT_PairedMS_LineageAdj"]
    avail_tsg_c = [
        tg for tg in tsg_order
        if len(sub_fc[(sub_fc["tsg"] == tg) & sub_fc["d_Biallelic_vs_WT"].notna()]) > 0
    ]
    xd = np.arange(len(avail_tsg_c))
    wd = 0.18
    ax_d.axhline(0.0, color="#475569", lw=0.8, ls="--")
    for mi, (mcat_d, mpat_d, lbl_d, col_d) in enumerate([
        ("Measured_MS_Positive_Benchmark", "Measured MS KSEA", "Measured MS KSEA (Gold Standard)", "#0f172a"),
        ("PredPhospho_KSEA_Primary", "Predicted-Phospho KSEA", "Predicted-Phospho KSEA", "#1d4ed8"),
        ("PredSite_Phospho_Primary", "Predicted Target Site", "Predicted Site Phosphorylation (Y_total)", "#3b82f6"),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA", "Substrate-mRNA KSEA", "#94a3b8"),
    ]):
        vals_d = []
        for tg in avail_tsg_c:
            sgn = -1.0 if tg == "STK11" else 1.0
            hit = sub_fc[(sub_fc["tsg"] == tg) & (sub_fc["method_category"] == mcat_d) & (sub_fc["readout"].str.contains(mpat_d, regex=False))]
            has_bw = len(hit) > 0 and pd.notna(hit["d_Biallelic_vs_WT"].iloc[0])
            has_mw = len(hit) > 0 and pd.notna(hit["d_Monoallelic_vs_WT"].iloc[0])
            dv = sgn * float(hit["d_Biallelic_vs_WT"].iloc[0]) if has_bw else 0.0
            vals_d.append(dv)
            src_rows.append({"panel": "FigS12f_CPTAC_MS", "item": f"{tg} | {lbl_d}", "metric_1": dv, "metric_2": float(hit["d_Monoallelic_vs_WT"].iloc[0]) * sgn if has_mw else np.nan})
        off_d = (mi - 1.5) * wd
        ax_d.bar(xd + off_d, vals_d, width=wd * 0.92, color=col_d, label=lbl_d)

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([tg.replace("_", "/") for tg in avail_tsg_c], fontsize=7.2)
    ax_d.set_ylabel("CPTAC Held-Out Biallelic vs WT Shift (Expected-Sign Cohen's d)")
    ax_d.set_title("d  Fig. S12f (Right): CPTAC Held-Out Paired MS Biallelic Validation", pad=6)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.4)

    fig.suptitle("Supplementary Figure S12 (Panels c, f): Four Kinase-Substrate Libraries Benchmark & TSG Biallelic Dosage", fontsize=10.8, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_SUPP_S12c_f_FourLibraries_TSGBiallelic.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_SUPP_S12c_f_FourLibraries_TSGBiallelic.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_SUPP_S12C_F.tsv", sep="\t", index=False)


def main() -> int:
    render_s3g_i_j()
    render_s12c_f()
    for p_tsv in sorted(TBL_DIR.glob("FIG_SOURCE_DATA_*.tsv")):
        assert not re.findall(r"K_direct|KDIR|P_pathway|ppath", p_tsv.read_text(encoding="utf-8")), f"Forbidden string in {p_tsv}"
    print("[Step 2] Rendered FIG_SUPP_S3g_i_j_CNV_Instability_CoMut.{pdf,png} & FIG_SUPP_S12c_f_FourLibraries_TSGBiallelic.{pdf,png} (0 K_direct/P_pathway)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
