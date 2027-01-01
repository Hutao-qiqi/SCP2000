#!/usr/bin/env python3
"""Renders a unified three-zone figure summarizing IGF1R receptor-to-signaling discordance across TCGA cohorts and CPTAC or I-SPY2 phosphoproteomics, drug-efficacy prediction across clinical trials, cell lines, and patient-derived xenografts, and cellular or spatial localization from single-cell atlases and Visium tissue maps. Formats publication-ready plots with accessible biological labeling for clear interpretation."""
from __future__ import annotations
import os

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_DIR = EXP_DIR / "tables"
FIG_DIR = EXP_DIR / "figures"

COL_V2 = "#1B4F72"        # Deep navy blue for SCP2000
COL_V2_ALT = "#2E86C1"    # Medium blue for sensitivity check
COL_CTRL = "#5D6D7E"      # Slate gray-blue for Chemo Control / mRNA Signature
COL_MRNA = "#B03A2E"      # Brick red for IGF1R mRNA
COL_ER_POS = "#D95F02"    # Warm orange-red for ER-Positive
COL_ER_NEG = "#2B5C8F"    # Cool slate-blue for ER-Negative
COL_PROT = "#7D6608"      # Ochre for Total Protein
COL_RPPA_P = "#117A65"    # Teal for Measured Phospho-Protein


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(labelsize=8.3)


def z_norm_clip(v: np.ndarray, lo_q: float = 2.0, hi_q: float = 98.0) -> np.ndarray:
    lo, hi = np.nanpercentile(v, [lo_q, hi_q])
    return np.clip((v - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.labelsize": 8.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    df_l1a = pd.read_csv(TBL_DIR / "TABLE_L1A_MEASURED_PHOSPHO_GROUND_TRUTH_SUMMARY.tsv", sep="\t")
    df_krug_t = pd.read_csv(TBL_DIR / "TABLE_L1C_CPTAC_BRCA_KRUG2020_TUMOR_LEVEL.tsv", sep="\t")
    df_tcga_b = pd.read_csv(TBL_DIR / "TABLE_L2A_TCGA_BRCA_SCATTER_1092.tsv", sep="\t")
    df_l3 = pd.read_csv(TBL_DIR / "TABLE_L3_ISPY2_GANITUMAB_CLINICAL_AND_RPPA.tsv", sep="\t")
    df_l4 = pd.read_csv(TBL_DIR / "TABLE_L4_CCLE_IGF1R_INHIBITORS_SPEARMAN.tsv", sep="\t")
    df_l7 = pd.read_csv(TBL_DIR / "TABLE_L7_PDX_IN_VIVO_EFFICACY.tsv", sep="\t")
    df_sc_sum = pd.read_csv(TBL_DIR / "TABLE_L5B_BREAST_SINGLE_CELL_SUMMARY.tsv", sep="\t")
    df_vis_sum = pd.read_csv(TBL_DIR / "TABLE_L6A_BREAST_VISIUM_13SLIDES_SUMMARY.tsv", sep="\t")
    df_vis_sp = pd.read_csv(TBL_DIR / "TABLE_L6B_SHOWCASE_BREAST_VISIUM_SPOTS.tsv", sep="\t")

    fig = plt.figure(figsize=(21.5, 12.8))
    outer = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.18, 1.12], wspace=0.25, left=0.045, right=0.985, top=0.905, bottom=0.055)

    fig.suptitle(
        "Why IGF1R Drug Trials Failed: High Receptor Expression Does Not Mean Active Signaling",
        fontsize=14.2, fontweight="bold", y=0.968, color="#111111"
    )
    fig.text(
        0.18, 0.933, "I. More Receptor Does Not Mean Stronger Signal",
        ha="center", fontsize=11.0, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor="#AED6F1", lw=0.9)
    )
    fig.text(
        0.515, 0.933, "II. Predicting Drug Response in Patients, Cells & Mice",
        ha="center", fontsize=11.0, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor="#AED6F1", lw=0.9)
    )
    fig.text(
        0.845, 0.933, "III. Which Cells and Tumor Regions Show This Mismatch?",
        ha="center", fontsize=11.0, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor="#AED6F1", lw=0.9)
    )

    # =========================================================================
    # LEFT ZONE: Panel A (TCGA Scatter) + Panel B (Measured Phosphorylation)
    # =========================================================================
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.12, 1.0], hspace=0.34)

    axA = fig.add_subplot(gs_left[0])
    style_ax(axA)
    ep_b = df_tcga_b["er_status_ihc"] == "Positive"
    en_b = df_tcga_b["er_status_ihc"] == "Negative"
    ot_b = ~(ep_b | en_b)

    axA.scatter(df_tcga_b.loc[ot_b, "igf1r_mrna_log2tpm"], df_tcga_b.loc[ot_b, "v2_predicted_igf1r_signaling_activity"],
                s=12, c="#CCCCCC", alpha=0.40, edgecolors="none", label=f"Unassigned (n={int(ot_b.sum())})")
    axA.scatter(df_tcga_b.loc[en_b, "igf1r_mrna_log2tpm"], df_tcga_b.loc[en_b, "v2_predicted_igf1r_signaling_activity"],
                s=18, c=COL_ER_NEG, alpha=0.68, edgecolors="none", label=f"ER-Negative (n={int(en_b.sum())})")
    axA.scatter(df_tcga_b.loc[ep_b, "igf1r_mrna_log2tpm"], df_tcga_b.loc[ep_b, "v2_predicted_igf1r_signaling_activity"],
                s=16, c=COL_ER_POS, alpha=0.62, edgecolors="none", label=f"ER-Positive (n={int(ep_b.sum())})")

    x_all = df_tcga_b["igf1r_mrna_log2tpm"].to_numpy(float)
    y_all = df_tcga_b["v2_predicted_igf1r_signaling_activity"].to_numpy(float)
    r_brca, p_brca = stats.pearsonr(x_all, y_all)
    _ep_mrna = df_tcga_b.loc[ep_b, "igf1r_mrna_log2tpm"].dropna().to_numpy(float)
    _en_mrna = df_tcga_b.loc[en_b, "igf1r_mrna_log2tpm"].dropna().to_numpy(float)
    _fc_er = float(2.0 ** (np.mean(_ep_mrna) - np.mean(_en_mrna)))
    _, _p_er_mrna = stats.mannwhitneyu(_ep_mrna, _en_mrna, alternative="two-sided")
    slp, icp = np.polyfit(x_all, y_all, 1)
    xs_line = np.linspace(np.percentile(x_all, 0.5), np.percentile(x_all, 99.5), 100)
    axA.plot(xs_line, slp * xs_line + icp, color="#222222", ls="--", lw=1.5, zorder=5)

    for m_grp, col_g in [(ep_b, COL_ER_POS), (en_b, COL_ER_NEG)]:
        mx, my = df_tcga_b.loc[m_grp, "igf1r_mrna_log2tpm"].mean(), df_tcga_b.loc[m_grp, "v2_predicted_igf1r_signaling_activity"].mean()
        axA.scatter([mx], [my], s=125, c=col_g, edgecolors="white", linewidths=1.6, marker="D", zorder=6)

    axA.axhline(0.0, color="#999999", ls=":", lw=0.8)
    axA.set_xlabel("IGF1R Receptor mRNA Level [log2(TPM + 1)]", fontweight="bold")
    axA.set_ylabel("SCP2000 Predicted IGF1R Signaling Activity", fontweight="bold")
    axA.set_title(f"A. TCGA Breast Cancer (n = {len(df_tcga_b):,}): High mRNA, Yet Low Signaling", loc="left", fontweight="bold")
    axA.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)
    axA.text(
        0.025, 0.04,
        f"ER+ tumors have {_fc_er:.1f}x more IGF1R mRNA (p = {_p_er_mrna:.1e}),\n"
        f"but weaker IGF1R signaling (Pearson r = {r_brca:.2f}, p = {p_brca:.1e}).",
        transform=axA.transAxes, fontsize=7.6, verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFDF7", edgecolor="#D5D8DC", lw=0.8)
    )

    gs_B = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_left[1], width_ratios=[0.92, 1.18], wspace=0.32)

    axB1 = fig.add_subplot(gs_B[0])
    style_ax(axB1)
    ep_k = df_krug_t["er_clinical_status"] == "Positive"
    en_k = df_krug_t["er_clinical_status"] == "Negative"
    def cohend(v: pd.Series) -> float:
        a = v[ep_k].dropna().to_numpy(float)
        b = v[en_k].dropna().to_numpy(float)
        sp = np.sqrt(((len(a)-1)*np.var(a, ddof=1) + (len(b)-1)*np.var(b, ddof=1)) / (len(a)+len(b)-2))
        return float((np.mean(a) - np.mean(b)) / max(sp, 1e-8))

    d_mrna = cohend(df_krug_t["igf1r_mrna_log2tpm"])
    d_prot = cohend(df_krug_t["igf1r_measured_ms_protein"])
    d_phos = cohend(df_krug_t["measured_downstream_igf1r_akt_phospho"])

    cats_b1 = ["IGF1R\nmRNA", "IGF1R\nProtein", "Measured\nSignaling"]
    vals_b1 = [d_mrna, d_prot, d_phos]
    cols_b1 = [COL_MRNA, COL_PROT, COL_RPPA_P]
    axB1.bar(np.arange(3), vals_b1, width=0.58, color=cols_b1, edgecolor="#222222", linewidth=0.7)
    axB1.axhline(0.0, color="#444444", lw=0.9)
    for idx_b, bv in enumerate(vals_b1):
        va = "bottom" if bv >= 0 else "top"
        off = 0.06 if bv >= 0 else -0.08
        axB1.text(idx_b, bv + off, f"{bv:+.2f} SD", ha="center", va=va, fontsize=7.6, fontweight="bold")
    axB1.set_xticks(np.arange(3))
    axB1.set_xticklabels(cats_b1, fontsize=7.5)
    axB1.set_ylim(min(-0.55, d_phos - 0.35), max(1.85, d_mrna + 0.38))
    axB1.set_ylabel("ER+ vs. ER- Difference (SD)", fontweight="bold")
    axB1.set_title("B1. ER+ Tumors Have More\nReceptor, Not More Signal", loc="left", fontweight="bold", fontsize=8.8)

    axB2 = fig.add_subplot(gs_B[1])
    style_ax(axB2)
    r_krug_site = df_l1a[(df_l1a["cohort"].str.contains("Krug")) & (df_l1a["comparison_unit"].str.contains("Per-Site"))].iloc[0]
    r_v793_site = df_l1a[(df_l1a["cohort"].str.contains("VAL 793")) & (df_l1a["comparison_unit"].str.contains("Per-Site"))].iloc[0]
    r_rppa = df_l1a[df_l1a["cohort"].str.contains("I-SPY2")].iloc[0]

    gt_labels = [
        "CPTAC Breast Cancer\n(Measured MS, n=120)",
        "CPTAC Pan-Cancer\n(Measured MS, n=793)",
        "I-SPY2 Purified Tumor\nCells (GSE196093 pAKT, n=735)",
    ]
    v2_gt_vals = [
        float(r_krug_site["pearson_r_v2_pred_vs_measured_signaling"]),
        float(r_v793_site["pearson_r_v2_pred_vs_measured_signaling"]),
        float(r_rppa["pearson_r_v2_pred_vs_measured_signaling"]),
    ]
    mrna_gt_vals = [
        float(r_krug_site["pearson_r_igf1r_mrna_vs_measured_signaling"]),
        float(r_v793_site["pearson_r_igf1r_mrna_vs_measured_signaling"]),
        float(r_rppa["pearson_r_igf1r_mrna_vs_measured_signaling"]),
    ]
    y_pos = np.arange(len(gt_labels))
    h_b = 0.34
    axB2.barh(y_pos - h_b/2, v2_gt_vals, height=h_b, color=COL_V2, edgecolor="#111111", lw=0.6, label="SCP2000 Predicted Signaling")
    axB2.barh(y_pos + h_b/2, mrna_gt_vals, height=h_b, color=COL_MRNA, edgecolor="#111111", lw=0.6, label="IGF1R mRNA")
    axB2.axvline(0.0, color="#444444", lw=0.8)
    for i_g, (vv, mv) in enumerate(zip(v2_gt_vals, mrna_gt_vals)):
        axB2.text(max(vv, 0.0) + 0.02, i_g - h_b/2, f"{vv:+.2f}", va="center", fontsize=7.6, fontweight="bold", color=COL_V2)
        if mv >= 0:
            axB2.text(mv + 0.02, i_g + h_b/2, f"{mv:+.2f}", va="center", fontsize=7.4, color=COL_MRNA)
        else:
            axB2.text(mv - 0.02, i_g + h_b/2, f"{mv:+.2f}", va="center", ha="right", fontsize=7.4, color=COL_MRNA)
    axB2.set_yticks(y_pos)
    axB2.set_yticklabels(gt_labels, fontsize=7.4)
    axB2.invert_yaxis()
    axB2.set_xlim(-0.42, 0.72)
    axB2.set_xlabel("Correlation with Measured Phosphorylation", fontweight="bold")
    axB2.set_title("B2. SCP2000 Tracks Measured\nSignaling 6x Better Than mRNA", loc="left", fontweight="bold", fontsize=8.8)
    axB2.legend(loc="lower right", frameon=True, fontsize=7.2)

    # =========================================================================
    # MIDDLE ZONE: Panel C (Clinical Trial) + Panel D (Cell Lines) + Panel E (Mouse PDX)
    # =========================================================================
    gs_mid = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], height_ratios=[0.98, 0.98, 1.18], hspace=0.38)

    gs_C = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_mid[0], width_ratios=[1.22, 0.85], wspace=0.30)
    axC1 = fig.add_subplot(gs_C[0])
    style_ax(axC1)
    r_gan_pri = df_l3[df_l3["biomarker"] == "v2 Predicted IGF1R Signaling Activity (Primary)"].iloc[0]
    r_ctr_pri = df_l3[df_l3["biomarker"] == "v2 Predicted IGF1R Signaling Activity (Control Arm)"].iloc[0]
    r_gan_vp = df_l3[df_l3["biomarker"].str.contains("No Mitotic")].iloc[0]
    r_gan_mrna = df_l3[df_l3["biomarker"] == "IGF1R/INSR Target mRNA Expression"].iloc[0]
    r_gan_mrna1 = df_l3[df_l3["biomarker"] == "IGF1R Single-Gene mRNA Expression"].iloc[0]
    r_rppa_tot = df_l3[df_l3["biomarker"] == "Measured LCM-RPPA Total IGF1R Protein"].iloc[0]
    r_rppa_ph = df_l3[df_l3["biomarker"] == "Measured LCM-RPPA Phospho-IGF1R Y1135/Y1136"].iloc[0]

    c_rows = [
        (f"Predicted Signaling - Ganitumab\n(n={int(r_gan_pri['n_patients'])}, p={float(r_gan_pri['mann_whitney_p']):.4f})", float(r_gan_pri["auroc"]), COL_V2),
        ("SCP2000 Drug-Only Score (No Cell-\nCycle Genes, n=106)", float(r_gan_vp["auroc"]), COL_V2_ALT),
        ("Measured Active Phospho-\nIGF1R Protein (n=102)", float(r_rppa_ph["auroc"]), COL_RPPA_P),
        ("SCP2000 Score - Chemo-Only\nControl Arm (n=179, NS)", float(r_ctr_pri["auroc"]), COL_CTRL),
        ("Measured Total IGF1R\nProtein (n=102)", float(r_rppa_tot["auroc"]), COL_PROT),
        ("IGF1R mRNA Level\n(Ganitumab Arm, n=106)", float(r_gan_mrna["auroc"]), COL_MRNA),
    ]
    yc = np.arange(len(c_rows))
    axC1.barh(yc, [x[1] for x in c_rows], height=0.62, color=[x[2] for x in c_rows], edgecolor="#222222", lw=0.6)
    axC1.axvline(0.50, color="#555555", ls="--", lw=0.95)
    for i_c, (_, av, _) in enumerate(c_rows):
        axC1.text(av + 0.015, i_c, f"{av:.2f}", va="center", fontsize=7.5, fontweight="bold")
    axC1.set_yticks(yc)
    axC1.set_yticklabels([x[0] for x in c_rows], fontsize=6.9)
    axC1.invert_yaxis()
    axC1.set_xlim(0.0, 0.88)
    axC1.set_xlabel("Response Prediction Accuracy (AUROC)", fontweight="bold")
    axC1.set_title(f"C1. I-SPY2 Ganitumab Trial\n({float(r_gan_pri['auroc']):.2f} vs {float(r_ctr_pri['auroc']):.2f} Paclitaxel Control)", loc="left", fontweight="bold", fontsize=8.8)

    axC2 = fig.add_subplot(gs_C[1])
    style_ax(axC2)
    x_pcr = np.array([0, 1])
    w_p = 0.34
    rec_hi = [float(r_gan_pri["high_group_pcr_pct"]), float(r_gan_mrna1["high_group_pcr_pct"])]
    rec_lo = [float(r_gan_pri["low_group_pcr_pct"]), float(r_gan_mrna1["low_group_pcr_pct"])]
    axC2.bar(x_pcr - w_p/2, rec_hi, width=w_p, color=[COL_V2, COL_MRNA], edgecolor="#111111", lw=0.7, label="High Group")
    axC2.bar(x_pcr + w_p/2, rec_lo, width=w_p, color=["#A9CCE3", "#E6B0AA"], edgecolor="#111111", lw=0.7, label="Low Group")
    for xi, (vh, vl) in enumerate(zip(rec_hi, rec_lo)):
        axC2.text(xi - w_p/2, vh + 1.1, f"{vh:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
        axC2.text(xi + w_p/2, vl + 1.1, f"{vl:.0f}%", ha="center", fontsize=7.8)
    axC2.set_xticks(x_pcr)
    axC2.set_xticklabels(["SCP2000\nSignal", "IGF1R\nmRNA"], fontsize=7.9)
    axC2.set_ylim(0, 48)
    axC2.set_ylabel("Complete Tumor\nDisappearance (%)", fontweight="bold")
    axC2.set_title(f"C2. Ganitumab Remission\n({float(r_gan_pri['high_group_pcr_pct']):.0f}% vs {float(r_gan_pri['low_group_pcr_pct']):.0f}% pCR)", loc="left", fontweight="bold", fontsize=8.8)
    axC2.legend(loc="upper right", frameon=True, fontsize=6.8)

    # Panel D: CCLE + GDSC2/GDSC1/PRISM IGF1R Inhibitors
    axD = fig.add_subplot(gs_mid[1])
    style_ax(axD)
    g2_df = df_l4[df_l4["screen_database"] == "GDSC2"].copy()
    d_items = []
    for _, r in g2_df.iterrows():
        d_items.append((f"{r['drug_name']} (n={int(r['n_cell_lines'])} lines)", float(r["v2_spearman_rho"]), float(r["igf1r_mrna_spearman_rho"])))
    d_items.append((f"Median Across All 20 Drug Screens", float(df_l4["v2_spearman_rho"].median()), float(df_l4["igf1r_mrna_spearman_rho"].median())))

    yd = np.arange(len(d_items))
    hd = 0.36
    axD.barh(yd - hd/2, [x[1] for x in d_items], height=hd, color=COL_V2, edgecolor="#111111", lw=0.6, label="SCP2000 Predicted Signaling")
    axD.barh(yd + hd/2, [x[2] for x in d_items], height=hd, color=COL_MRNA, edgecolor="#111111", lw=0.6, label="IGF1R mRNA")
    axD.axvline(0.0, color="#444444", lw=0.8)
    for i_d, (_, vv, mv) in enumerate(d_items):
        axD.text(max(vv, 0.0) + 0.008, i_d - hd/2, f"{vv:+.2f}", va="center", fontsize=7.3, fontweight="bold", color=COL_V2)
        if mv >= 0:
            axD.text(mv + 0.008, i_d + hd/2, f"{mv:+.2f}", va="center", fontsize=7.2, color=COL_MRNA)
        else:
            axD.text(mv - 0.008, i_d + hd/2, f"{mv:+.2f}", va="center", ha="right", fontsize=7.2, color=COL_MRNA)
    axD.set_yticks(yd)
    axD.set_yticklabels([x[0] for x in d_items], fontsize=7.3)
    axD.invert_yaxis()
    axD.set_xlim(-0.14, 0.43)
    axD.set_xlabel("Correlation with Measured Drug Sensitivity (Spearman rho)", fontweight="bold")
    axD.set_title("D. IGF1R Inhibitor Sensitivity Across 700 Cancer Cell Lines", loc="left", fontweight="bold", fontsize=9.1)
    axD.legend(loc="lower right", frameon=True, fontsize=7.1)

    # Panel E: Patient-Derived Tumor Models in Mice (PDX)
    axE = fig.add_subplot(gs_mid[2])
    style_ax(axE)
    e_idx = [0, 1, 2, 3, 4, 5, 7, 8]
    short_map = {
        "Ipatasertib (AKT1/2/3 Inhibitor)": "Ipatasertib [AKT Drug] (n=24)",
        "Sapanisertib (mTORC1/2 Inhibitor)": "Sapanisertib [mTOR Drug] (n=24)",
        "Afuresertib (AKT1/2/3 Inhibitor)": "Afuresertib [AKT Drug] (n=24)",
        "CLR457 (pan-PI3K Inhibitor)": "CLR457 [PI3K Drug] (Breast, n=38)",
        "Figitumumab (anti-IGF1R mAb, single agent)": "Figitumumab [IGF1R mAb] (n=37)",
        "LFW527 + Everolimus (IGF1R TKI + mTOR)": "LFW527 + Everolimus (Breast, n=28)",
        "Everolimus (mTOR Inhibitor, In Vivo)": "Everolimus In Vivo (n=46)",
        "Buparlisib / BKM120 (pan-PI3K Inhibitor)": "Buparlisib [PI3K Drug] (Breast, n=38)",
    }
    e_rows = []
    for idx_r in e_idx:
        r = df_l7.iloc[idx_r]
        e_rows.append((
            short_map.get(r["regimen"], r["regimen"]),
            float(r["v2_spearman_rho"]),
            float(r["drug_mrna_reversal_spearman_rho"]),
            float(r["igf1r_mrna_spearman_rho"]),
        ))
    e_rows.append((
        "Median Across All 10 PDX Drugs (p=0.0029)",
        float(df_l7["v2_spearman_rho"].median()),
        float(df_l7["drug_mrna_reversal_spearman_rho"].median()),
        float(df_l7["igf1r_mrna_spearman_rho"].median()),
    ))

    ye = np.arange(len(e_rows))
    he = 0.25
    axE.barh(ye - he, [x[1] for x in e_rows], height=he, color=COL_V2, edgecolor="#111111", lw=0.55, label="SCP2000 Predicted Drug Response")
    axE.barh(ye, [x[2] for x in e_rows], height=he, color="#95A5A6", edgecolor="#111111", lw=0.55, label="mRNA Drug Signature")
    axE.barh(ye + he, [x[3] for x in e_rows], height=he, color=COL_MRNA, edgecolor="#111111", lw=0.55, label="IGF1R mRNA")
    axE.axvline(0.0, color="#444444", lw=0.8)
    for i_e, (_, vv, _, mv) in enumerate(e_rows):
        axE.text(max(vv, 0.0) + 0.012, i_e - he, f"{vv:+.2f}", va="center", fontsize=6.9, fontweight="bold", color=COL_V2)
        if mv < -0.08:
            axE.text(mv - 0.012, i_e + he, f"{mv:+.2f}", va="center", ha="right", fontsize=6.7, color=COL_MRNA)
    axE.set_yticks(ye)
    axE.set_yticklabels([x[0] for x in e_rows], fontsize=7.1)
    axE.invert_yaxis()
    axE.set_xlim(-0.38, 0.72)
    axE.set_xlabel("Correlation with Measured PDX Drug Response (Spearman rho)", fontweight="bold")
    axE.set_title("E. Patient-Derived Tumor Models (Novartis PDX & NCI PDMR, 9/10 Win)", loc="left", fontweight="bold", fontsize=9.0)
    axE.legend(loc="lower right", frameon=True, fontsize=6.8)

    # =========================================================================
    # RIGHT ZONE: Panel F (Single-Cell Atlas) + Panel G (Spatial Tissue Maps)
    # =========================================================================
    gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2], height_ratios=[0.92, 1.22], hspace=0.34)

    axF = fig.add_subplot(gs_right[0])
    style_ax(axF)
    sc_palette = {
        "ER+ Luminal Epithelial (Tumor)": COL_ER_POS,
        "ER- Basal/Proliferative Epithelial (Tumor)": COL_ER_NEG,
        "Pericytes & Smooth Muscle": "#117A65",
        "Vascular Endothelial": "#2E86C1",
        "Cancer-Associated Fibroblasts": "#8E44AD",
        "Tumor-Associated Myeloid": "#7F8C8D",
        "T & NK Lymphocytes": "#95A5A6",
        "B & Plasma Cells": "#BDC3C7",
    }
    axF.axvline(0.0, color="#BBBBBB", ls=":", lw=0.9)
    axF.axhline(0.0, color="#BBBBBB", ls=":", lw=0.9)
    axF.axvspan(0.58, 0.82, ymin=0.0, ymax=0.58, color="#FADBD8", alpha=0.32, zorder=0)

    for _, r in df_sc_sum.iterrows():
        ct = str(r["cell_state_category"])
        xv = float(r["mean_igf1r_pred_protein_f0"])
        yv = float(r["mean_v2_akt_substrate_phospho"])
        ns = int(r["n_states"])
        col_c = sc_palette.get(ct, "#555555")
        sz = 190 if "Epithelial" in ct or "Pericytes" in ct else 110
        axF.scatter([xv], [yv], s=sz, c=col_c, edgecolors="#111111", linewidths=1.1, zorder=5)
        dx, dy, ha_t = 0.0, 0.008, "center"
        if "ER+ Luminal" in ct:
            dx, dy, ha_t = -0.02, -0.018, "right"
        elif "ER- Basal" in ct:
            dx, dy, ha_t = -0.02, 0.009, "right"
        elif "Pericytes" in ct:
            dx, dy, ha_t = -0.02, 0.006, "right"
        elif "Endothelial" in ct:
            dx, dy, ha_t = -0.02, -0.014, "right"
        elif "Fibroblasts" in ct:
            dx, dy, ha_t = -0.02, -0.015, "right"
        elif "Myeloid" in ct:
            dx, dy, ha_t = 0.02, 0.006, "left"
        elif "T & NK" in ct:
            dx, dy, ha_t = 0.02, -0.006, "left"
        elif "B & Plasma" in ct:
            dx, dy, ha_t = 0.02, 0.006, "left"
        lbl_short = ct.replace(" (Tumor)", " Tumor Cells") if "Epithelial" in ct else ct
        lbl_short = f"{lbl_short} (n={ns})"
        fw = "bold" if "Epithelial" in ct or "Pericytes" in ct else "normal"
        axF.text(xv + dx, yv + dy, lbl_short, fontsize=7.3, ha=ha_t, fontweight=fw, color="#111111")

    axF.set_xlim(-0.55, 0.84)
    axF.set_ylim(-0.115, 0.128)
    axF.set_xlabel("Predicted IGF1R Protein Level (F0) in Each Cell Type", fontweight="bold")
    axF.set_ylabel("SCP2000 Predicted Downstream\nSignaling Activity", fontweight="bold")
    axF.set_title("F. Single-Cell Breast Cancer Atlas (621,200 Cells Across 135 Tumors)", loc="left", fontweight="bold")
    _sc_lum = df_sc_sum[df_sc_sum["cell_state_category"].str.contains(r"ER\+ Luminal", na=False)].iloc[0]
    _sc_bas = df_sc_sum[df_sc_sum["cell_state_category"].str.contains("ER- Basal", na=False)].iloc[0]
    axF.text(
        0.025, 0.94,
        f"ER+ Luminal Tumor Cells have the highest predicted IGF1R protein F0 ({float(_sc_lum['mean_igf1r_pred_protein_f0']):+.2f})\n"
        f"yet low signaling ({float(_sc_lum['mean_v2_akt_substrate_phospho']):+.3f} vs {float(_sc_bas['mean_v2_akt_substrate_phospho']):+.3f} in ER- Basal Tumor Cells)",
        transform=axF.transAxes, fontsize=7.4, va="top",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFFDF7", edgecolor="#D5D8DC", lw=0.8)
    )

    gs_G = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_right[1], wspace=0.14, hspace=0.26)
    sx = df_vis_sp["x"].to_numpy(float)
    sy = -df_vis_sp["y"].to_numpy(float)
    sl_id = str(df_vis_sp["cohort_id"].iloc[0])[:8]
    n_sp = len(df_vis_sp)

    spatial_maps = [
        ("G1. Estrogen Receptor (ESR1) mRNA", df_vis_sp["esr1_mrna_log2cpm"].to_numpy(float), "OrRd"),
        ("G2. IGF1R mRNA (High in ER+ Core)", df_vis_sp["igf1r_mrna_log2cpm"].to_numpy(float), "YlOrBr"),
        ("G3. SCP2000 Predicted IGF1R Signaling", df_vis_sp["v2_predicted_igf1r_akt_signaling"].to_numpy(float), "YlGnBu"),
        ("G4. Local IGF1 / IGF2 Ligands", df_vis_sp["neighbor_ring1_igf1_igf2"].to_numpy(float), "PuRd"),
    ]
    pt_size = 8.5 if n_sp > 2000 else 15.0
    for idx_m, (m_title, m_vals, cmap_nm) in enumerate(spatial_maps):
        axG = fig.add_subplot(gs_G[idx_m // 2, idx_m % 2])
        vn = z_norm_clip(m_vals, 3.0, 97.0)
        sc_plt = axG.scatter(sx, sy, c=vn, cmap=cmap_nm, s=pt_size, edgecolors="none", rasterized=True)
        axG.set_aspect("equal", adjustable="datalim")
        axG.set_xticks([])
        axG.set_yticks([])
        for sp_side in ("top", "right", "left", "bottom"):
            axG.spines[sp_side].set_color("#CCCCCC")
            axG.spines[sp_side].set_linewidth(0.6)
        axG.set_title(m_title, fontsize=8.2, fontweight="bold", pad=3.5)
        cb = fig.colorbar(sc_plt, ax=axG, fraction=0.042, pad=0.02)
        cb.set_ticks([0.0, 1.0])
        cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(labelsize=6.8)

    n_slides = len(df_vis_sum)
    med_er_igf = float(df_vis_sum["er_high_minus_low_igf1r_mrna"].median())
    med_er_sig = float(df_vis_sum["er_high_minus_low_v2_signaling"].median())
    fig.text(
        0.845, 0.016,
        f"Across {n_slides} Breast Tumor Sections ({int(df_vis_sum['n_spots'].sum()):,} spots; section {sl_id} shown): "
        f"ER-high tumor regions have more IGF1R mRNA (median {med_er_igf:+.2f}) without stronger signaling ({med_er_sig:+.3f}).",
        ha="center", fontsize=7.5, color="#333333"
    )

    out_pdf = FIG_DIR / "FIG_MAIN_IGF1R_TRANSCRIPT_SIGNALING_DISCORDANCE.pdf"
    out_png = FIG_DIR / "FIG_MAIN_IGF1R_TRANSCRIPT_SIGNALING_DISCORDANCE.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[Step4 Main Figure Saved] {out_pdf} ({out_pdf.stat().st_size/1e3:.1f} KB), {out_png} ({out_png.stat().st_size/1e3:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
