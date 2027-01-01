#!/usr/bin/env python3
"""Renders publication figures and accompanying source-data tables for intra-genotype allele
diversion, intra-HRD-positive survival and PARP inhibitor stratification, randomized trial
nested Cox interaction and decision curve analyses, and I-SPY2 conditional mutual
information and drug reallocation summaries. Produces vector PDF and high-resolution PNG
panels using direct, quantitative scientific labels from precomputed tables.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130"
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def render_fig3d_3h() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_c = pd.read_csv(TBL_DIR / "TABLE_FIG3D_INTRA_GENOTYPE_CONTRASTS.tsv", sep="\t")
    df_ms = pd.read_csv(TBL_DIR / "TABLE_FIG3D_CPTAC_MS_BENCHMARK_SUMMARY.tsv", sep="\t")
    df_pfs = pd.read_csv(TBL_DIR / "TABLE_FIG3H_HRD_POSITIVE_PFS_STRATIFICATION.tsv", sep="\t")
    df_parp = pd.read_csv(TBL_DIR / "TABLE_FIG3H_PARPI_CLINICAL_SENSITIVITY.tsv", sep="\t")

    fig = plt.figure(figsize=(15.6, 10.8), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.12], hspace=0.38, wspace=0.32)
    src_rows = []

    # Panel a (Fig. 3d): PIK3CA E545K vs H1047R & KRAS G12C vs G12D Branch Diversion (RAF-MEK-ERK minus PI3K-AKT-mTORC1) in CPTAC
    ax_a = fig.add_subplot(gs[0, 0])
    sub_cp = df_c[df_c["cohort"] == "CPTAC_HeldOut_NonFIT1268_LineageAdj"]
    methods_a = [
        ("PositiveControl_Measured_MS_Sites", "Measured MS Phosphosites\n(PosCtrl)", "#0f172a"),
        ("PositiveControl_Measured_MS_KSEA", "Measured MS KSEA\n(PosCtrl)", "#334155"),
        ("v2_Pred_Kinase_ppath_091c6ea2", "Predicted Kinase Activity\n(091c6ea2 P_pathway)", "#1d4ed8"),
        ("v2_Pred_Kinase_KDIR_091c6ea2", "Predicted Total Kinase\n(091c6ea2 K_direct)", "#3b82f6"),
        ("Pathway_PROGENy_MLM", "PROGENy Pathway\n(MLM)", "#0d9488"),
        ("Pathway_Substrate_mRNA_KSEA", "Substrate-mRNA\nKSEA", "#64748b"),
        ("FullRNA_5FoldCV_Ridge", "Full-Transcriptome\nRidge (5-Fold CV)", "#94a3b8"),
        ("Pathway_ssGSEA_Hallmark", "ssGSEA Hallmark\nPathway", "#cbd5e1"),
    ]
    x_a = np.arange(len(methods_a))
    w_a = 0.36
    d_pik, d_kras = [], []
    for mk, mlbl, _ in methods_a:
        rp = sub_cp[(sub_cp["method"] == mk) & (sub_cp["contrast"] == "PIK3CA E545K vs H1047R")]
        rk = sub_cp[(sub_cp["method"] == mk) & (sub_cp["contrast"] == "KRAS G12C vs G12D")]
        vp = float(rp["d_BranchDiversion_MAPK_minus_PI3K"].iloc[0]) if len(rp) else 0.0
        vk = float(rk["d_BranchDiversion_MAPK_minus_PI3K"].iloc[0]) if len(rk) else 0.0
        d_pik.append(vp)
        d_kras.append(vk)
        src_rows.append({"panel": "Fig3d_BranchDiversion", "item": mlbl.replace("\n", " "), "metric_1": vp, "metric_2": vk})

    ax_a.axhline(0.0, color="#475569", lw=0.8, ls="--")
    ax_a.bar(x_a - w_a / 2, d_pik, width=w_a, color="#1d4ed8", label="PIK3CA E545K vs H1047R (n=25 vs 31)")
    ax_a.bar(x_a + w_a / 2, d_kras, width=w_a, color="#0f766e", label="KRAS G12C vs G12D (n=37 vs 74)")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([m[1] for m in methods_a], fontsize=6.8, rotation=18, ha="right")
    ax_a.set_ylabel("Branch Diversion Effect Size (Cohen's d:\nRAF-MEK-ERK minus PI3K-AKT-mTORC1)")
    ax_a.set_title("a  Fig. 3d: Hotspot Allele Branch Diversion vs Measured Mass Spectrometry", pad=6)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # Panel b (Fig. 3d): CPTAC Held-Out (NonFIT) Concordance with Measured MS
    ax_b = fig.add_subplot(gs[0, 1])
    ms_held = df_ms[df_ms["cptac_scope"] == "CPTAC_HeldOut_NonFIT1268"].set_index("method")
    n_mut = int(ms_held["n_hotspot_mutant_tumors"].iloc[0])
    methods_b = [
        ("v2_Pred_Kinase_KDIR_091c6ea2", "Predicted Kinase (091c6ea2 K_direct)"),
        ("v2_Pred_Sites_091c6ea2", "Predicted Sites (091c6ea2)"),
        ("v2_Pred_Kinase_ppath_091c6ea2", "Predicted Kinase (091c6ea2 P_pathway)"),
        ("v2_Pred_KSEA_091c6ea2", "Predicted Substrate KSEA (091c6ea2)"),
        ("FullRNA_5FoldCV_Ridge", "Full-Transcriptome Ridge (5-Fold CV)"),
        ("Pathway_PROGENy_MLM", "PROGENy Pathway (MLM)"),
        ("Pathway_Substrate_mRNA_KSEA", "Substrate-mRNA KSEA"),
        ("Pathway_ssGSEA_Hallmark", "ssGSEA Hallmark"),
        ("Pathway_ssGSEA_Reactome", "ssGSEA Reactome"),
        ("Pathway_ssGSEA_KEGG", "ssGSEA KEGG"),
    ][::-1]
    y_b = np.arange(len(methods_b))
    h_b = 0.36
    v_12pt = [float(ms_held.loc[m, "allele_branch_12pt_pearson_r_vs_CPTAC_MS"]) if m in ms_held.index else 0.0 for m, _ in methods_b]
    v_indiv = [float(ms_held.loc[m, "within_mutant_pearson_r_BranchDiversion_vs_MS"]) if m in ms_held.index else 0.0 for m, _ in methods_b]
    ax_b.axvline(0.0, color="#475569", lw=0.8, ls="--")
    ax_b.barh(y_b + h_b / 2, v_12pt, height=h_b, color="#1d4ed8", label="12-Point Allele x Branch Profile r (Held-Out CPTAC)")
    ax_b.barh(y_b - h_b / 2, v_indiv, height=h_b, color="#0d9488", label=f"Patient-Level Branch Diversion r (Held-Out CPTAC, n={n_mut} Mutants)")
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl in methods_b], fontsize=7.2)
    ax_b.set_xlabel("Pearson Correlation (r) with CPTAC Measured Mass Spectrometry")
    ax_b.set_title("b  Fig. 3d: Correlation with Measured Mass Spectrometry Across Methods", pad=6)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.6)

    # Panel c (Fig. 3h): Intra-HRD+ Ovarian & Breast Cancer PFS Hazard Ratios (Forest Plot)
    ax_c = fig.add_subplot(gs[1, 0])
    ov_sub = df_pfs[df_pfs["stratum"].astype(str).str.contains("Intra-HRD+ Ovarian (HRD>=42, All", regex=False)].copy()
    br_sub = df_pfs[df_pfs["stratum"].astype(str).str.contains("Intra-HRD+ Breast (HRD>=42, All", regex=False)].copy()
    assert len(ov_sub) > 0, f"Empty ov_sub: no matching Intra-HRD+ Ovarian stratum in {TBL_DIR / 'TABLE_FIG3H_HRD_POSITIVE_PFS_STRATIFICATION.tsv'}"
    assert len(br_sub) > 0, f"Empty br_sub: no matching Intra-HRD+ Breast stratum in {TBL_DIR / 'TABLE_FIG3H_HRD_POSITIVE_PFS_STRATIFICATION.tsv'}"
    pos_ov = df_pfs[df_pfs["method_category"] == "Positive_Control"].head(1)

    forest_c = []
    if len(pos_ov):
        r0 = pos_ov.iloc[0]
        forest_c.append(("PosCtrl: Genomic HRP vs HRD+ (TCGA-OV)", float(r0["hr_high_vs_low"]), float(r0["hr_hl_ci95_lo"]), float(r0["hr_hl_ci95_hi"]), float(r0["logrank_p"]), "#0f172a"))

    # Pick top v2 DDR features + all main baselines in TCGA-OV HRD+ and TCGA-BRCA HRD+
    for tag_c, sdf, col_v2 in [("TCGA-OV HRD+", ov_sub, "#1d4ed8"), ("TCGA-BRCA HRD+", br_sub, "#2563eb")]:
        v2_rows = sdf[sdf["method_category"].str.startswith("v2_091c6ea2")].sort_values("logrank_p").head(3)
        for _, r in v2_rows.iterrows():
            short_b = r["biomarker"].split(" (")[0].replace("Predicted ", "")
            forest_c.append((f"{tag_c}: {short_b}", float(r["hr_high_vs_low"]), float(r["hr_hl_ci95_lo"]), float(r["hr_hl_ci95_hi"]), float(r["logrank_p"]), col_v2))
        for b_match, lbl_s, c_b in [
            ("Pathway ssGSEA: Hallmark DNA_REPAIR", f"{tag_c}: ssGSEA DNA_REPAIR", "#64748b"),
            ("Pathway PROGENy: p53/DDR", f"{tag_c}: PROGENy DDR/p53", "#64748b"),
            ("Substrate-mRNA KSEA: 5-Kinase DDR Mean", f"{tag_c}: Substrate-mRNA KSEA", "#94a3b8"),
            ("Full-Transcriptome Penalized Cox PH", f"{tag_c}: Penalized Cox (5-Fold CV)", "#0d9488"),
            ("NegCtrl: Unrelated Endothelial", f"{tag_c}: NegCtrl KDR/FLT1/TEK", "#cbd5e1"),
        ]:
            hit = sdf[sdf["biomarker"].str.contains(b_match, regex=False)]
            if len(hit):
                rh = hit.iloc[0]
                forest_c.append((lbl_s, float(rh["hr_high_vs_low"]), float(rh["hr_hl_ci95_lo"]), float(rh["hr_hl_ci95_hi"]), float(rh["logrank_p"]), c_b))

    forest_c = forest_c[::-1]
    yc = np.arange(len(forest_c))
    ax_c.axvline(1.0, color="#334155", lw=0.9, ls="--")
    for yi, (lbl, hr, lo, hi, lp, col) in zip(yc, forest_c):
        lo_c, hi_c = max(lo, 0.15), min(hi, 6.5)
        ax_c.errorbar(hr, yi, xerr=[[max(0.0, hr - lo_c)], [max(0.0, hi_c - hr)]], fmt="o", color=col, ecolor=col, elinewidth=1.5, capsize=2.5, markersize=4.8)
        ax_c.text(4.8, yi, f"HR={hr:.2f} (p={lp:.2g})", va="center", ha="left", fontsize=6.6)
        src_rows.append({"panel": "Fig3h_PFS_Forest", "item": lbl, "metric_1": hr, "metric_2": lp})
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[0] for x in forest_c], fontsize=6.7)
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.18, 12.5)
    ax_c.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0])
    ax_c.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_c.set_xlabel("Progression-Free Survival Hazard Ratio (High vs Low, 95% CI)")
    ax_c.set_title("c  Fig. 3h: Intra-HRD+ Ovarian & Breast Cancer PFS Stratification", pad=6)

    # Panel d (Fig. 3h): PARP Inhibitor Clinical Sensitivity in HRD+ Breast Cancer (GSE173839 Olaparib & GSE194040 Veliparib)
    ax_d = fig.add_subplot(gs[1, 1])
    p_bars = []
    for coh_k, short_c in [
        ("Intra-HRD+ Breast (PARPi7+ on Olaparib+Durvalumab", "Olaparib Arm\n(HRD+, GSE173839)"),
        ("Intra-HRD+ Breast (TNBC/HRD+ on Veliparib+Carboplatin", "Veliparib+Carbo\n(HRD+, GSE194040)"),
    ]:
        sub_p = df_parp[df_parp["stratum"].astype(str).str.contains(coh_k, regex=False)]
        if len(sub_p) == 0:
            continue
        pos_r = sub_p[sub_p["method_category"] == "Positive_Control"].head(1)
        v2_best = sub_p[sub_p["method_category"].str.startswith("v2_091c6ea2")].iloc[np.argmax(np.abs(sub_p[sub_p["method_category"].str.startswith("v2_091c6ea2")]["auroc_pcr"].to_numpy() - 0.5))]
        ssg_r = sub_p[sub_p["biomarker"].str.contains("Hallmark DNA_REPAIR")].head(1)
        subk_r = sub_p[sub_p["biomarker"].str.contains("Substrate-mRNA KSEA")].head(1)
        log_r = sub_p[sub_p["biomarker"].str.contains("Logistic Regression")].head(1)
        neg_r = sub_p[sub_p["method_category"] == "Negative_Control"].head(1)
        for nm_m, rr, col_m in [
            (f"{short_c}: PosCtrl (PARPi7 / RPPA)", pos_r.iloc[0] if len(pos_r) else None, "#0f172a"),
            (f"{short_c}: 091c6ea2 DDR Phospho", v2_best, "#1d4ed8"),
            (f"{short_c}: 5-Fold CV Logistic", log_r.iloc[0] if len(log_r) else None, "#0d9488"),
            (f"{short_c}: ssGSEA DNA_REPAIR", ssg_r.iloc[0] if len(ssg_r) else None, "#64748b"),
            (f"{short_c}: Substrate-mRNA KSEA", subk_r.iloc[0] if len(subk_r) else None, "#94a3b8"),
            (f"{short_c}: NegCtrl (KDR/FLT1/TEK)", neg_r.iloc[0] if len(neg_r) else None, "#cbd5e1"),
        ]:
            if rr is not None:
                p_bars.append((nm_m.replace("\n", " "), float(rr["auroc_pcr"]), float(rr["mannwhitney_p"]), col_m))
                src_rows.append({"panel": "Fig3h_PARPi_Clinical", "item": nm_m.replace("\n", " "), "metric_1": float(rr["auroc_pcr"]), "metric_2": float(rr["mannwhitney_p"])})

    assert len(p_bars) > 0, f"Empty p_bars: no matching Intra-HRD+ PARPi strata in {TBL_DIR / 'TABLE_FIG3H_PARPI_CLINICAL_SENSITIVITY.tsv'}"
    p_bars = p_bars[::-1]
    yd = np.arange(len(p_bars))
    ax_d.axvline(0.5, color="#334155", lw=0.9, ls="--")
    ax_d.barh(yd, [x[1] for x in p_bars], height=0.62, color=[x[3] for x in p_bars])
    for yi, (_, av, pv, _) in enumerate(p_bars):
        ax_d.text(av + 0.012, yi, f"{av:.3f} (p={pv:.2g})", va="center", ha="left", fontsize=6.7)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in p_bars], fontsize=6.7)
    ax_d.set_xlim(0.25, 0.96)
    ax_d.set_xlabel("Clinical Pathological Complete Response (pCR) AUROC")
    ax_d.set_title("d  Fig. 3h: Intra-HRD+ Breast Cancer PARP Inhibitor Sensitivity", pad=6)

    fig.suptitle("Intra-Genotype Hotspot Diversion (Fig. 3d) & Intra-HRD+ Therapy Stratification (Fig. 3h)", fontsize=11.0, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_TaskBlock3_Fig3d_3h_IntraGenotype.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_TaskBlock3_Fig3d_3h_IntraGenotype.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_FIG3D_3H.tsv", sep="\t", index=False)


def render_fig6d_6f() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_lrt = pd.read_csv(TBL_DIR / "TABLE_FIG6D_NESTED_COX_INTERACTION_LRT.tsv", sep="\t")
    df_dca = pd.read_csv(TBL_DIR / "TABLE_FIG6D_DECISION_CURVE_ANALYSIS.tsv", sep="\t")
    df_arms = pd.read_csv(TBL_DIR / "TABLE_FIG6F_ISPY2_11ARMS_CMI_AND_PARTIAL_AUROC.tsv", sep="\t")
    df_real = pd.read_csv(TBL_DIR / "TABLE_FIG6F_ISPY2_REALLOCATION_SUMMARY.tsv", sep="\t")

    fig = plt.figure(figsize=(15.8, 11.0), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.10], hspace=0.38, wspace=0.32)
    src_rows = []

    # Panel a (Fig. 6d): Nested Cox Interaction LRT (-log10 p_LRT at M3 -> M4 after Clinical + Published Signatures + Main Effect)
    ax_a = fig.add_subplot(gs[0, 0])
    lrt_items = []
    for tr_key, tr_short in [
        ("JAVELIN Renal 101 (Phase III, n=726)", "JAVELIN (n=726)"),
        ("IMmotion150 (Atezo+Bev vs Sunitinib, n=177)", "IMmotion150 (n=177)"),
        ("ICON7 (Phase III All Randomized, n=380)", "ICON7 (n=380)"),
        ("ICON7 (Primary Subtype Cohort, n=359", "ICON7 (n=359, 24m)"),
        ("CheckMate 025", "CheckMate 025 NegCtrl"),
    ]:
        sub = df_lrt[df_lrt["trial"].str.contains(tr_key, regex=False)]
        if len(sub) == 0:
            continue
        if "CheckMate" in tr_key:
            for _, r in sub.iterrows():
                lbl = "CheckMate 025 (IMDC-Adj): VEGFR NegCtrl" if "VEGFR" in r["biomarker"] else "CheckMate 025 (IMDC-Adj): TCR PosCtrl"
                col = "#cbd5e1" if "VEGFR" in r["biomarker"] else "#0f172a"
                lrt_items.append((lbl, -math.log10(max(float(r["lrt_p_M4_interaction"]), 1e-12)), float(r["lrt_p_M4_interaction"]), float(r["interaction_hr"]), col))
            continue
        v2_top = sub[sub["method_category"] == "v2_091c6ea2_Primary"].sort_values("lrt_p_M4_interaction").iloc[0]
        lrt_items.append((f"{tr_short}: 091c6ea2 Score x Arm", -math.log10(max(float(v2_top["lrt_p_M4_interaction"]), 1e-12)), float(v2_top["lrt_p_M4_interaction"]), float(v2_top["interaction_hr"]), "#1d4ed8"))
        for b_pat, b_lbl, col_b in [
            ("Penalized Cox Interaction", f"{tr_short}: 5-Fold CV Cox x Arm", "#0d9488"),
            ("Pathway PROGENy: Immune", f"{tr_short}: PROGENy x Arm", "#64748b"),
            ("Pathway PROGENy: Low VEGF", f"{tr_short}: PROGENy VEGF x Arm", "#64748b"),
            ("Substrate-mRNA KSEA", f"{tr_short}: Substrate-mRNA KSEA x Arm", "#94a3b8"),
        ]:
            hit = sub[sub["biomarker"].str.contains(b_pat, regex=False)]
            if len(hit) and not any(x[0] == b_lbl for x in lrt_items):
                rh = hit.iloc[0]
                lrt_items.append((b_lbl, -math.log10(max(float(rh["lrt_p_M4_interaction"]), 1e-12)), float(rh["lrt_p_M4_interaction"]), float(rh["interaction_hr"]), col_b))
                break

    lrt_items = lrt_items[::-1]
    ya = np.arange(len(lrt_items))
    ax_a.axvline(-math.log10(0.05), color="#dc2626", lw=0.9, ls=":", label="LRT p = 0.05")
    ax_a.barh(ya, [x[1] for x in lrt_items], height=0.64, color=[x[4] for x in lrt_items])
    for yi, (lbl, nlp, pv, hr_i, _) in enumerate(lrt_items):
        ax_a.text(nlp + 0.08, yi, f"p={pv:.3g} (HR_int={hr_i:.2f})", va="center", ha="left", fontsize=6.6)
        src_rows.append({"panel": "Fig6d_NestedCox_LRT", "item": lbl, "metric_1": pv, "metric_2": hr_i})
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([x[0] for x in lrt_items], fontsize=6.8)
    ax_a.set_xlim(0, max(5.2, max(x[1] for x in lrt_items) + 1.8))
    ax_a.set_xlabel("-log10(Nested Cox Interaction LRT p-value Beyond Clinical + Signatures + Main Effect)")
    ax_a.set_title("a  Fig. 6d: Nested Cox 'Score x Arm' Likelihood-Ratio Tests", pad=6)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # Panel b (Fig. 6d): Decision Curve Analysis (JAVELIN Renal 101 12-Month PFS Net Benefit)
    ax_b = fig.add_subplot(gs[0, 1])
    sub_dj = df_dca[df_dca["trial"] == "JAVELIN Renal 101 (12-Month PFS)"]
    dca_styles = [
        ("M4_v2_091c6ea2_Phospho_Interaction", "091c6ea2 Score x Arm Interaction Model (M4)", "#1d4ed8", "-", 2.2),
        ("M2_Clinical_Plus_PublishedSignatures", "Clinical + Published Transcriptomic Signatures (M2)", "#7c3aed", "-.", 1.5),
        ("M1_Clinical_PDL1_Risk", "Clinical + PD-L1 IHC Alone (M1)", "#64748b", "--", 1.3),
        ("FullRNA_5FoldCV_PenalizedCox", "Full-Transcriptome Penalized Cox (5-Fold OOF)", "#0d9488", "--", 1.4),
        ("Treat_All_Combination", "Treat All with Combination", "#dc2626", ":", 1.2),
        ("Treat_None_StandardControl", "Standard Monotherapy for All", "#94a3b8", ":", 1.1),
    ]
    for st_k, st_lbl, col, ls, lw in dca_styles:
        sd = sub_dj[sub_dj["strategy"] == st_k]
        if len(sd):
            ax_b.plot(sd["threshold_prob"] * 100.0, sd["net_benefit_over_control"], color=col, ls=ls, lw=lw, label=st_lbl)
    ax_b.set_xlim(2, 40)
    ax_b.set_ylim(-0.04, 0.22)
    ax_b.set_xlabel("Required 12-Month PFS Absolute Gain Threshold (%)")
    ax_b.set_ylabel("Net Benefit Over Standard Monotherapy")
    ax_b.set_title("b  Fig. 6d: Clinical Decision Curve Analysis (JAVELIN Renal 101, n=726)", pad=6)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.5)

    # Panel c (Fig. 6f): I-SPY2 11 Targeted Arms CMI (bits | HR, HER2, PAM50) & Covariate-Adjusted AUROC
    ax_c = fig.add_subplot(gs[1, 0])
    plot_r = df_real.copy().sort_values("weighted_mean_HR_HER2_PAM50_adj_auroc", ascending=True).reset_index(drop=True)
    yc = np.arange(len(plot_r))
    hc = 0.36
    short_m = {
        "v2 Unified Recommendation (Target + Virtual Phospho Reversal, 091c6ea2)": "091c6ea2 Unified (Target + Drug Reversal)",
        "v2 Direct Target Phosphorylation/Kinase Activity (091c6ea2)": "091c6ea2 Direct Target Phosphorylation",
        "PosCtrl: Paired LCM-RPPA Measured Phosphoproteins (GSE196093)": "PosCtrl: Paired LCM-RPPA Measured Phospho",
        "Full-Transcriptome Logistic Regression (5-Fold OOF)": "Full-Transcriptome Logistic (5-Fold CV)",
        "Full-Transcriptome Ridge Regression (5-Fold OOF)": "Full-Transcriptome Ridge (5-Fold CV)",
        "Pathway PROGENy (Matched Target Pathway MLM)": "PROGENy Pathway Score (MLM)",
        "Pathway ssGSEA (Matched Hallmark/KEGG/Reactome)": "ssGSEA Pathway Score",
        "Substrate-mRNA KSEA (Exact Same Kinase Substrates)": "Substrate-mRNA KSEA",
        "NegCtrl: Random Eligible-Arm Reallocation Within Subtype (500 Permutations)": "NegCtrl: Subtype-Permuted Score",
    }
    ax_c.axvline(0.5, color="#334155", lw=0.9, ls="--")
    ax_c.barh(yc + hc / 2, plot_r["weighted_mean_HR_HER2_PAM50_adj_auroc"], height=hc, color="#1d4ed8", label="HR/HER2/PAM50-Adjusted AUROC")
    ax_c.barh(yc - hc / 2, plot_r["weighted_mean_partial_auroc_fpr20"], height=hc, color="#0d9488", label="Standardized Partial AUROC (FPR <= 0.20)")
    for yi, (_, rr) in enumerate(plot_r.iterrows()):
        mx = max(float(rr["weighted_mean_HR_HER2_PAM50_adj_auroc"]), float(rr["weighted_mean_partial_auroc_fpr20"]))
        ax_c.text(mx + 0.008, yi, f"Adj={rr['weighted_mean_HR_HER2_PAM50_adj_auroc']:.3f} | CMI={rr['weighted_mean_CMI_bits_given_HR_HER2_PAM50']:.3f}b", va="center", ha="left", fontsize=6.5)
        src_rows.append({"panel": "Fig6f_CMI_AdjAUROC", "item": short_m.get(rr["method"], rr["method"]), "metric_1": rr["weighted_mean_HR_HER2_PAM50_adj_auroc"], "metric_2": rr["weighted_mean_CMI_bits_given_HR_HER2_PAM50"]})
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([short_m.get(m, m) for m in plot_r["method"]], fontsize=6.9)
    ax_c.set_xlim(0.35, 0.88)
    ax_c.set_xlabel("Mean Metric Across 11 I-SPY2 Targeted Arms (Adjusted for HR, HER2 & PAM50)")
    ax_c.set_title("c  Fig. 6f: Subtype-Adjusted AUROC, Partial AUROC & Conditional MI", pad=6)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.6)

    # Panel d (Fig. 6f): Counterfactual Drug Reallocation Overall pCR Gain (Doubly Robust AIPW + 1,000x Bootstrap 95% CIs)
    ax_d = fig.add_subplot(gs[1, 1])
    pr_d = df_real.copy().sort_values("DR_AIPW_pcr_gain_pct", ascending=True).reset_index(drop=True)
    yd = np.arange(len(pr_d))
    ax_d.axvline(0.0, color="#334155", lw=0.9, ls="--")
    cols_d = ["#1d4ed8" if "091c6ea2" in m else ("#0f172a" if "PosCtrl" in m else ("#cbd5e1" if "NegCtrl" in m else "#64748b")) for m in pr_d["method"]]
    gains = pr_d["DR_AIPW_pcr_gain_pct"].to_numpy(float)
    lo_e = gains - pr_d["DR_AIPW_gain_ci95_lo"].to_numpy(float)
    hi_e = pr_d["DR_AIPW_gain_ci95_hi"].to_numpy(float) - gains
    ax_d.barh(yd, gains, height=0.60, color=cols_d, alpha=0.88)
    ax_d.errorbar(gains, yd, xerr=[np.maximum(0.0, lo_e), np.maximum(0.0, hi_e)], fmt="none", ecolor="#0f172a", elinewidth=1.2, capsize=2.8)
    for yi, (_, rr) in enumerate(pr_d.iterrows()):
        tx_x = max(float(rr["DR_AIPW_gain_ci95_hi"]), float(rr["DR_AIPW_pcr_gain_pct"])) + 0.6
        ax_d.text(tx_x, yi, f"{rr['observed_trial_pcr_pct']:.1f}% -> {rr['reallocated_DR_AIPW_pcr_pct']:.1f}% ({rr['DR_AIPW_pcr_gain_pct']:+.1f}%)", va="center", ha="left", fontsize=6.5)
        src_rows.append({"panel": "Fig6f_Reallocation_pCR", "item": short_m.get(rr["method"], rr["method"]), "metric_1": rr["observed_trial_pcr_pct"], "metric_2": rr["reallocated_DR_AIPW_pcr_pct"]})
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([short_m.get(m, m) for m in pr_d["method"]], fontsize=6.9)
    ax_d.set_xlim(min(-6.0, float(pr_d["DR_AIPW_gain_ci95_lo"].min()) - 2.0), float(pr_d["DR_AIPW_gain_ci95_hi"].max()) + 16.0)
    ax_d.set_xlabel("Estimated Overall pCR Rate Gain (%, Doubly Robust AIPW, 95% Bootstrap CI)")
    ax_d.set_title("d  Fig. 6f: Individualized Regimen Reallocation Across 11 Targeted Arms", pad=6)

    fig.suptitle("Phase III RCT Interaction LRT & DCA (Fig. 6d) and I-SPY2 Drug Selection Gain (Fig. 6f)", fontsize=11.0, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_TaskBlock3_Fig6d_6f_RCT_ISPY2.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_TaskBlock3_Fig6d_6f_RCT_ISPY2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_FIG6D_6F.tsv", sep="\t", index=False)


def main() -> int:
    render_fig3d_3h()
    render_fig6d_6f()
    print("[Step4] Rendered FIG_TaskBlock3_Fig3d_3h_IntraGenotype.{pdf,png} and FIG_TaskBlock3_Fig6d_6f_RCT_ISPY2.{pdf,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
