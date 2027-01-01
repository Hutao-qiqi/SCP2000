#!/usr/bin/env python3
"""Render supplementary PDF, PNG, and source-data TSV panels from drug feedback and non-kinase perturbation summary tables.

Plots downstream ERK/mTOR suppression against upstream RTK feedback rebound, KRAS/BRAF genotype-stratified dual-drug combination nominations, and secondary DNA-damage, mitotic, and stress kinase heatmaps across single-cell atlases to highlight adaptive bypass signaling and off-target stress responses.
"""
from __future__ import annotations

import os
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"))
OUT_DIR = ROOT / "experiments/bulk/fig2_fig4_supp_s2j_s11i_s4ij_s14dei_20261201"
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.7,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def render_s2j_s11i() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_s2_sum = pd.read_csv(TBL_DIR / "TABLE_S2J_RTK_FEEDBACK_GROUP_SUMMARY.tsv", sep="\t")
    df_s2_geno = pd.read_csv(TBL_DIR / "TABLE_S2J_TAHOE_KRAS_BRAF_GENOTYPE_FEEDBACK.tsv", sep="\t")
    df_s2_combo = pd.read_csv(TBL_DIR / "TABLE_S2J_DUAL_DRUG_COMBINATION_NOMINATIONS.tsv", sep="\t")
    df_s11 = pd.read_csv(TBL_DIR / "TABLE_S11I_NONKINASE_SECONDARY_KINASE_SUMMARY.tsv", sep="\t")

    fig = plt.figure(figsize=(16.6, 11.4), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.08], hspace=0.40, wspace=0.33)
    src_rows = []

    # -------------------------------------------------------------------------
    # Panel a: Fig. S2j (Left) — Downstream Target Suppression vs Upstream RTK Feedback Rebound
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    y_lbls_a = [f"{r['atlas']}: {str(r['drug_group']).replace('_', ' ')} (n={int(r['n_drugs'])})" for _, r in df_s2_sum.iterrows()][::-1]
    sub_a = df_s2_sum.iloc[::-1].reset_index(drop=True)
    ya = np.arange(len(sub_a))
    wa = 0.27

    down_v = np.minimum(sub_a["mean_ERK12_KSEA"].to_numpy(float), sub_a["mean_MTOR_S6K_KSEA"].to_numpy(float))
    up_rtk = sub_a["mean_MaxRTK_KSEA"].to_numpy(float)
    rna_rtk = sub_a["mean_RNA_MaxRTK_SubmRNA_KSEA"].to_numpy(float)

    ax_a.axvline(0.0, color="#475569", lw=0.9, ls="--")
    ax_a.barh(ya + wa, down_v, height=wa * 0.90, color="#2563eb", label="Downstream Target Axis KSEA (min ERK1/2, mTOR/S6K)")
    ax_a.barh(ya, up_rtk, height=wa * 0.90, color="#dc2626", label="Upstream Feedback RTK KSEA (Max EGFR/ERBB2/FGFR/IGF1R)")
    ax_a.barh(ya - wa, rna_rtk, height=wa * 0.90, color="#94a3b8", label="RNA Baseline: Substrate-mRNA RTK KSEA")
    for yi, (_, rr) in enumerate(sub_a.iterrows()):
        src_rows.append({"panel": "FigS2j_GroupSummary", "item": y_lbls_a[yi], "metric_1": float(down_v[yi]), "metric_2": float(up_rtk[yi])})

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(y_lbls_a, fontsize=6.1)
    ax_a.set_xlabel("Mean Standard KSEA Z-Score Shift Relative to Vehicle Control")
    ax_a.set_title("a  Fig. S2j (Left): Downstream Suppression vs Upstream RTK Feedback Rebound", pad=6)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.8)

    # -------------------------------------------------------------------------
    # Panel b: Fig. S2j (Right) — KRAS/BRAF Genotype Feedback & Top Dual-Drug Combination Nominations
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    top_c = df_s2_combo.head(10).iloc[::-1].reset_index(drop=True)
    yb = np.arange(len(top_c))
    c_lbls = [f"{r['primary_monotherapy']} ({r['top_reactivated_feedback_RTK']}↑) + {r['nominated_partner_RTK_inhibitor']}" for _, r in top_c.iterrows()]
    ax_b.barh(yb, top_c["predicted_dual_blockade_synergy_index"], height=0.62, color="#0f766e", alpha=0.88, label="Dual-Drug Complementarity & Feedback-Blockade Index")
    for yi, (_, rr) in enumerate(top_c.iterrows()):
        v_s = float(rr["predicted_dual_blockade_synergy_index"])
        ax_b.text(v_s + 0.03, yi, f"{v_s:.2f} (RTK +{float(rr['monotherapy_feedback_RTK_KSEA']):.2f} -> {float(rr['partner_on_feedback_RTK_KSEA']):.2f})", va="center", ha="left", fontsize=5.8)
        src_rows.append({"panel": "FigS2j_ComboNomination", "item": c_lbls[yi], "metric_1": v_s, "metric_2": float(rr["monotherapy_feedback_RTK_KSEA"])})

    # Annotate KRAS-GoF vs WT Trametinib summary box if present
    tram_k = df_s2_geno[(df_s2_geno["drug_name"] == "Trametinib") & (df_s2_geno["genotype_stratum"] == "KRAS_GoF_Mutant")]
    tram_w = df_s2_geno[(df_s2_geno["drug_name"] == "Trametinib") & (df_s2_geno["genotype_stratum"] == "KRAS_BRAF_WT")]
    if len(tram_k) and len(tram_w):
        rk, rw = tram_k.iloc[0], tram_w.iloc[0]
        ax_b.text(
            0.98, 0.05,
            f"Tahoe-100M Trametinib Genotype Check:\nKRAS-GoF (n={int(rk['n_unique_cell_lines'])} lines): ERK={rk['mean_ERK12_KSEA']:.2f}, MaxRTK={rk['mean_MaxRTK_KSEA']:+.2f}\nKRAS/BRAF-WT (n={int(rw['n_unique_cell_lines'])} lines): ERK={rw['mean_ERK12_KSEA']:.2f}, MaxRTK={rw['mean_MaxRTK_KSEA']:+.2f}",
            transform=ax_b.transAxes, ha="right", va="bottom", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(c_lbls, fontsize=6.1)
    ax_b.set_xlim(0, float(top_c["predicted_dual_blockade_synergy_index"].max()) * 1.48)
    ax_b.set_xlabel("Predicted Dual-Blockade Synergy Index (Downstream Suppression + RTK Rebound Reversal)")
    ax_b.set_title("b  Fig. S2j (Right): Nominated Dual-Drug Combinations Blocking Feedback RTKs", pad=6)

    # -------------------------------------------------------------------------
    # Panel c & d: Fig. S11i — Secondary DDR/Mitotic/Stress Kinase Heatmap in Tahoe-100M (c) & sci-Plex3 (d)
    # -------------------------------------------------------------------------
    heat_cols = ["ATM_KSEA", "ATR_KSEA", "CHEK1_KSEA", "AURKA_KSEA", "AURKB_KSEA", "PLK1_KSEA", "CDK1_KSEA", "MAPK14_KSEA"]
    heat_disp = ["ATM", "ATR", "CHEK1", "AURKA", "AURKB", "PLK1", "CDK1", "MAPK14"]

    for panel_idx, (anm, p_let) in enumerate([("Tahoe-100M", "c"), ("sci-Plex3", "d")]):
        ax_h = fig.add_subplot(gs[1, panel_idx])
        sub_h = df_s11[df_s11["atlas"] == anm].reset_index(drop=True)
        M_h = sub_h[heat_cols].to_numpy(float)
        vmax = max(float(np.nanmax(np.abs(M_h))), 0.35)
        im = ax_h.imshow(M_h, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for r_i in range(M_h.shape[0]):
            for c_i in range(M_h.shape[1]):
                v = M_h[r_i, c_i]
                ax_h.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=6.0,
                          color="white" if abs(v) > 0.58 * vmax else "#0f172a", fontweight="bold" if abs(v) > 0.45 * vmax else "normal")
            src_rows.append({"panel": f"FigS11i_{anm}", "item": str(sub_h.loc[r_i, "drug_class"]), "metric_1": float(sub_h.loc[r_i, "DDR_ATM_ATR_CHEK12_KSEA_mean"]), "metric_2": float(sub_h.loc[r_i, "Mitotic_AURKAB_PLK1_CDK1_KSEA_mean"])})
        ax_h.set_xticks(np.arange(len(heat_disp)))
        ax_h.set_xticklabels(heat_disp, fontsize=6.8, fontweight="bold")
        ax_h.set_yticks(np.arange(len(sub_h)))
        ax_h.set_yticklabels([f"{str(r['drug_class']).replace('_', ' ')} (n={int(r['n_drugs'])})" for _, r in sub_h.iterrows()], fontsize=6.1)
        ax_h.set_title(f"{p_let}  Fig. S11i ({anm}): Non-Kinase Drug Secondary DDR, Mitotic & Stress Kinase KSEA", pad=6)
        cb = fig.colorbar(im, ax=ax_h, fraction=0.036, pad=0.02)
        cb.ax.tick_params(labelsize=6.0)
        cb.set_label("Mean Standard KSEA Shift", fontsize=6.5)

    fig.suptitle("Supplementary Figures S2j & S11i: Targeted Monotherapy RTK Feedback Rebound & Non-Kinase Secondary Kinase Landscape", fontsize=10.4, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_SUPP_S2j_S11i_Feedback_and_NonKinase_DDR.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_SUPP_S2j_S11i_Feedback_and_NonKinase_DDR.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_SUPP_S2J_S11I.tsv", sep="\t", index=False)


def render_s4ij_s14dei() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_s4i = pd.read_csv(TBL_DIR / "TABLE_S4I_TKI_ICI_COMBO_NORMAL_CELL_SCORES.tsv", sep="\t")
    df_s4j = pd.read_csv(TBL_DIR / "TABLE_S4J_FDA_LABEL_INCIDENCE_REGRESSION_SUMMARY.tsv", sep="\t")
    df_s14d = pd.read_csv(TBL_DIR / "TABLE_S14D_LOTFO_OUT_OF_FAMILY_SUMMARY.tsv", sep="\t")
    df_s14e = pd.read_csv(TBL_DIR / "TABLE_S14E_WITHIN_INDICATION_TOXICITY_AUROC.tsv", sep="\t")
    df_s14i_sum = pd.read_csv(TBL_DIR / "TABLE_S14I_CROSS_DONOR_AND_ATLAS_REPRODUCIBILITY_SUMMARY.tsv", sep="\t")
    df_s14i_ct = pd.read_csv(TBL_DIR / "TABLE_S14I_PER_CELLTYPE_INTER_DONOR_CORRELATIONS.tsv", sep="\t")

    fig = plt.figure(figsize=(17.2, 14.5), dpi=300)
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 1.0], hspace=0.42, wspace=0.32)
    src_rows = []

    # -------------------------------------------------------------------------
    # Panel a: Fig. S4i — Anti-Angiogenic TKI + ICI Stacked On-Target + Inflammatory Scores vs Phase III AE%
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    sub_4i = df_s4i[df_s4i["normal_cell_en"] != "NegCtrl_Retinal_Neural"].copy()
    sub_4i["short_lbl"] = [
        f"{str(r['regimen']).split(' (')[0].replace('PosCtrl_Mono: ', '').replace(' Monotherapy', ' Mono')}\n[{r['normal_cell_en'].split('_')[0]}]"
        for _, r in sub_4i.iterrows()
    ]
    xa = np.arange(len(sub_4i))
    tki_v = np.maximum(sub_4i["on_target_TKI_suppression_score_PredPhospho"].to_numpy(float), 0.0)
    ici_v = np.maximum(sub_4i["inflammatory_ICI_cascade_score_PredPhospho"].to_numpy(float), 0.0)
    ax_a.bar(xa, tki_v, width=0.58, color="#2563eb", label="On-Target TKI Suppression Vulnerability (PredPhospho)")
    ax_a.bar(xa, ici_v, bottom=tki_v, width=0.58, color="#f59e0b", label="Inflammatory ICI Kinase Activation Score (PredPhospho)")

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.plot(xa, sub_4i["phase3_trial_adverse_event_incidence_pct"], color="#dc2626", marker="o", lw=1.6, markersize=4.5, label="Phase III FDA Label AE Incidence (%)")
    ax_a2.set_ylabel("Phase III Trial Adverse Event (%)", color="#dc2626", fontsize=7.2)
    ax_a2.tick_params(axis="y", colors="#dc2626", labelsize=6.6)

    for _, rr in sub_4i.iterrows():
        src_rows.append({"panel": "FigS4i_ComboNormalSC", "item": f"{rr['regimen']}|{rr['normal_cell_en']}", "metric_1": float(rr["additive_dual_organ_risk_score_PredPhospho"]), "metric_2": float(rr["phase3_trial_adverse_event_incidence_pct"])})

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(sub_4i["short_lbl"], rotation=38, ha="right", fontsize=5.6)
    ax_a.set_ylabel("Normal Single-Cell Vulnerability Score (Z)")
    ax_a.set_title("a  Fig. S4i: Anti-Angiogenic TKI + ICI Dual-Hit Scores in Hepatocyte, Endothelium & Colon", pad=6)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.6)

    # -------------------------------------------------------------------------
    # Panel b: Fig. S4j — Quantitative Regression Against FDA Label (DailyMed / SIDER) Trial Incidence (83 Drugs)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    sub_b = df_s4j.iloc[::-1].reset_index(drop=True)
    yb = np.arange(len(sub_b))
    wb = 0.22
    ax_b.axvline(0.0, color="#475569", lw=0.8, ls="--")
    ax_b.barh(yb + 1.5 * wb, sub_b["PredPhospho_Spearman_rho"], height=wb * 0.92, color="#1d4ed8", label="Normal SC Predicted Phospho (Spearman rho)")
    ax_b.barh(yb + 0.5 * wb, sub_b["SubmRNA_Pathway_Spearman_rho"], height=wb * 0.92, color="#60a5fa", label="Substrate-mRNA Pathway Baseline")
    ax_b.barh(yb - 0.5 * wb, sub_b["RNA_5FoldCV_Ridge_Spearman_rho"], height=wb * 0.92, color="#64748b", label="5-Fold CV Multi-Lineage RNA Ridge")
    ax_b.barh(yb - 1.5 * wb, sub_b["NegCtrl_OffTarget_Cell_Spearman_rho"], height=wb * 0.92, color="#cbd5e1", label="NegCtrl: Mismatched Off-Target Cell")
    for yi, (_, rr) in enumerate(sub_b.iterrows()):
        rv = float(rr["PredPhospho_Spearman_rho"])
        slp = float(rr["OLS_slope_pct_per_SD"])
        ax_b.text(max(rv, 0.02) + 0.012, yi + 1.5 * wb, f"rho={rv:.2f} ({slp:+.1f}%/SD)", va="center", ha="left", fontsize=5.8, fontweight="bold", color="#1e3a8a")
        src_rows.append({"panel": "FigS4j_FDALabelRegression", "item": str(rr["toxicity_en"]), "metric_1": rv, "metric_2": slp})

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([f"{r['toxicity_en'].replace('_', ' ')}\n({r['normal_cell_en'].split('_')[0]})" for _, r in sub_b.iterrows()], fontsize=6.3)
    ax_b.set_xlim(-0.28, max(float(sub_b["PredPhospho_Spearman_rho"].max()) + 0.26, 0.72))
    ax_b.set_xlabel("Correlation (Spearman rho) with FDA Label Clinical Trial Incidence Rate (%) Across 83 Drugs")
    ax_b.set_title("b  Fig. S4j: Regression Against FDA Structured Product Label / SIDER Trial Incidence Rates", pad=6)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.7)

    # -------------------------------------------------------------------------
    # Panel c: Fig. S14d — Leave-One-Target-Family-Out (8 Core Families) Out-of-Family AUROC
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    sub_c = df_s14d.iloc[::-1].reset_index(drop=True)
    yc = np.arange(len(sub_c))
    wc = 0.22
    ax_c.axvline(0.50, color="#dc2626", lw=0.9, ls="--")
    ax_c.barh(yc + 1.5 * wc, sub_c["LOTFO_OutOfFamily_PredPhospho_AUROC"], height=wc * 0.92, color="#1d4ed8", label="LOTFO Out-of-Family PredPhospho AUROC")
    ax_c.barh(yc + 0.5 * wc, sub_c["LOTFO_MeanAcross8HeldOutFamilies_AUROC"], height=wc * 0.92, color="#3b82f6", label="Mean Reduced-Pool AUROC Across 8 Held-Out Families")
    ax_c.barh(yc - 0.5 * wc, sub_c["LOTFO_MeanAcross8HeldOutFamilies_SubmRNA_AUROC"], height=wc * 0.92, color="#64748b", label="LOTFO 8-Family Mean Substrate mRNA")
    ax_c.barh(yc - 1.5 * wc, sub_c["NegCtrl_OffTargetCell_AUROC"], height=wc * 0.92, color="#cbd5e1", label="NegCtrl: Mismatched Off-Target Cell")
    for yi, (_, rr) in enumerate(sub_c.iterrows()):
        va = float(rr["LOTFO_OutOfFamily_PredPhospho_AUROC"])
        vmin8 = float(rr["LOTFO_MinAcross8HeldOutFamilies_AUROC"])
        ax_c.text(va + 0.008, yi + 1.5 * wc, f"{va:.2f} (min8={vmin8:.2f})", va="center", ha="left", fontsize=5.8, fontweight="bold", color="#1e3a8a")
        src_rows.append({"panel": "FigS14d_LOTFO", "item": str(rr["toxicity_en"]), "metric_1": va, "metric_2": vmin8})

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r["toxicity_en"].replace("_", " ") for _, r in sub_c.iterrows()], fontsize=6.4)
    ax_c.set_xlim(0.32, 1.05)
    ax_c.set_xlabel("Leave-One-Target-Family-Out (EGFR/HER2, VEGFR, ALK/MET, BCR-ABL, BTK, JAK, CDK4/6, BRAF/MEK) AUROC")
    ax_c.set_title("c  Fig. S14d: Leave-One-Target-Family-Out Organ Adverse Event Prediction AUROC", pad=6)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.6)

    # -------------------------------------------------------------------------
    # Panel d: Fig. S14e — Within-Same-Clinical-Indication Organ Toxicity AUROC (NSCLC, Heme, RCC/HCC)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    ind_agg = (
        df_s14e.groupby("indication_cohort_en", as_index=False)
        .agg(
            n_pairs=("toxicity_en", "count"),
            n_drugs=("n_indication_drugs", "first"),
            pred_mean=("WithinIndication_PredPhospho_AUROC", "mean"),
            rna_mean=("WithinIndication_SubmRNA_AUROC", "mean"),
            off_mean=("NegCtrl_OffTargetCell_AUROC", "mean"),
            perm_mean=("NegCtrl_Permuted_Mean_AUROC", "mean"),
        )
    )
    xd = np.arange(len(ind_agg))
    wd = 0.20
    ax_d.axhline(0.50, color="#dc2626", lw=0.9, ls="--")
    ax_d.bar(xd - 1.5 * wd, ind_agg["pred_mean"], width=wd * 0.92, color="#1d4ed8", label="Within-Indication PredPhospho")
    ax_d.bar(xd - 0.5 * wd, ind_agg["rna_mean"], width=wd * 0.92, color="#60a5fa", label="Within-Indication Sub-mRNA")
    ax_d.bar(xd + 0.5 * wd, ind_agg["off_mean"], width=wd * 0.92, color="#94a3b8", label="NegCtrl: Off-Target Cell")
    ax_d.bar(xd + 1.5 * wd, ind_agg["perm_mean"], width=wd * 0.92, color="#cbd5e1", label="NegCtrl: Within-Indication Permuted")
    # Overlay individual organ-toxicity dots per indication
    for xi, (_, rr) in enumerate(ind_agg.iterrows()):
        pts = df_s14e[df_s14e["indication_cohort_en"] == rr["indication_cohort_en"]]["WithinIndication_PredPhospho_AUROC"].to_numpy(float)
        jit = np.linspace(-0.04, 0.04, len(pts)) if len(pts) > 1 else np.array([0.0])
        ax_d.scatter(np.full_like(pts, xi - 1.5 * wd) + jit, pts, s=16, color="#0f172a", zorder=4, alpha=0.75)
        ax_d.text(xi - 1.5 * wd, float(rr["pred_mean"]) + 0.02, f"{float(rr['pred_mean']):.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1e3a8a")
        src_rows.append({"panel": "FigS14e_WithinIndication", "item": str(rr["indication_cohort_en"]), "metric_1": float(rr["pred_mean"]), "metric_2": float(rr["rna_mean"])})

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"{r['indication_cohort_en'].replace('_', ' ')}\n(n={int(r['n_drugs'])} drugs, {int(r['n_pairs'])} organ endpoints)" for _, r in ind_agg.iterrows()], fontsize=6.5)
    ax_d.set_ylim(0.30, 1.05)
    ax_d.set_ylabel("Within-Same-Indication Organ Toxicity AUROC")
    ax_d.set_title("d  Fig. S14e: Organ Toxicity AUROC Strictly Within Same Clinical Oncology Indication", pad=6)
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.7)

    # -------------------------------------------------------------------------
    # Panel e & f: Fig. S14i — Cross-Donor & Cross-Atlas Reproducibility Across Healthy Donors & HPA 155
    # -------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[2, 0])
    xe = np.arange(len(df_s14i_sum))
    we = 0.20
    ax_e.axhline(0.0, color="#475569", lw=0.8, ls="--")
    ax_e.bar(xe - 1.5 * we, df_s14i_sum["SameCellType_CrossDonor_PredPhospho_Median_rho"], width=we * 0.92, color="#1d4ed8", label="Same Cell Type Across Donors/Atlases (PredPhospho)")
    ax_e.bar(xe - 0.5 * we, df_s14i_sum["SameCellType_CrossDonor_Sparse_mRNA_Median_rho"], width=we * 0.92, color="#60a5fa", label="Same Cell Type (Single-Donor / Raw Target mRNA)")
    ax_e.bar(xe + 0.5 * we, df_s14i_sum["DifferentCellType_CrossDonor_Median_rho"], width=we * 0.92, color="#94a3b8", label="Specificity Ctrl: Mismatched Cell Types")
    ax_e.bar(xe + 1.5 * we, df_s14i_sum["NegCtrl_Permuted_Kinase_Median_rho"], width=we * 0.92, color="#cbd5e1", label="NegCtrl: Permuted Kinase Labels")
    for xi, (_, rr) in enumerate(df_s14i_sum.iterrows()):
        vp = float(rr["SameCellType_CrossDonor_PredPhospho_Median_rho"])
        vm = float(rr["SameCellType_CrossDonor_Sparse_mRNA_Median_rho"])
        ax_e.text(xi - 1.5 * we, vp + 0.018, f"{vp:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#1e3a8a")
        ax_e.text(xi - 0.5 * we, vm + 0.018, f"{vm:.2f}", ha="center", va="bottom", fontsize=6.1, color="#0369a1")
        src_rows.append({"panel": "FigS14i_DonorAtlasSummary", "item": str(rr["comparison_id"]), "metric_1": vp, "metric_2": vm})

    short_e = [
        "HLCA Healthy Lung\n(107 Donors, Tabula/Krasnow)",
        "Healthy Multi-Organ Ref\n(185 Donors)",
        "HPA (155 Cell Types) vs\nCELLxGENE (5,708 States)",
    ]
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(short_e[:len(df_s14i_sum)], fontsize=6.5)
    ax_e.set_ylim(-0.18, 1.02)
    ax_e.set_ylabel("Median Target Kinase Rank Correlation (Spearman rho)")
    ax_e.set_title("e  Fig. S14i (Left): Cross-Donor & Cross-Atlas Target Kinase Ranking Reproducibility", pad=6)
    ax_e.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.6)

    ax_f = fig.add_subplot(gs[2, 1])
    for at_k, col_k, lbl_k in [
        ("HLCA_Core_107Donors", "#1d4ed8", "HLCA Healthy Lung Cell Types (107 Donors)"),
        ("MultiOrgan_Normal_185Donors", "#0f766e", "Healthy Multi-Organ Cell Types (185 Donors)"),
    ]:
        sub_ct = df_s14i_ct[df_s14i_ct["atlas"] == at_k].dropna(subset=["median_inter_donor_PredPhospho_Spearman_rho", "median_inter_donor_Sparse_mRNA_Spearman_rho"])
        if len(sub_ct):
            ax_f.scatter(
                sub_ct["median_inter_donor_Sparse_mRNA_Spearman_rho"],
                sub_ct["median_inter_donor_PredPhospho_Spearman_rho"],
                s=26, color=col_k, alpha=0.78, edgecolors="#0f172a", linewidths=0.4, label=f"{lbl_k} (n={len(sub_ct)} cell types)",
            )
    ax_f.plot([-0.1, 1.0], [-0.1, 1.0], color="#dc2626", lw=0.9, ls="--", label="Identity Line (rho_PredPhospho = rho_mRNA)")
    ax_f.set_xlim(0.0, 1.0)
    ax_f.set_ylim(0.0, 1.0)
    ax_f.set_xlabel("Inter-Donor Single-Cell Pseudobulk Raw Kinase mRNA Rank Correlation (Spearman rho)")
    ax_f.set_ylabel("Inter-Donor Predicted Target Phosphorylation Rank Correlation (rho)")
    ax_f.set_title("f  Fig. S14i (Right): Per-Cell-Type Inter-Donor Reproducibility (Predicted Phospho vs Raw mRNA)", pad=6)
    ax_f.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.8)

    fig.suptitle("Supplementary Figures S4i,j & S14d,e,i: TKI+ICI Normal-Cell Scores, FDA Label Regression, LOTFO/Indication AUROC & Donor Reproducibility", fontsize=10.3, fontweight="bold", y=0.988)
    fig.savefig(FIG_DIR / "FIG_SUPP_S4ij_S14dei_ComboTox_SIDER_LOTFO_Donors.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_SUPP_S4ij_S14dei_ComboTox_SIDER_LOTFO_Donors.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_SUPP_S4IJ_S14DEI.tsv", sep="\t", index=False)


def main() -> int:
    render_s2j_s11i()
    render_s4ij_s14dei()
    for p_tsv in sorted(TBL_DIR.glob("FIG_SOURCE_DATA_*.tsv")):
        assert not re.findall(r"K_direct|KDIR|P_pathway|ppath", p_tsv.read_text(encoding="utf-8")), f"Forbidden string in {p_tsv}"
    print("[Step 2B] Rendered FIG_SUPP_S2j_S11i_Feedback_and_NonKinase_DDR.{pdf,png} & FIG_SUPP_S4ij_S14dei_ComboTox_SIDER_LOTFO_Donors.{pdf,png} cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
