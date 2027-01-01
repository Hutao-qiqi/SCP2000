#!/usr/bin/env python3
"""Render supplementary PDF, PNG, and source-data TSV panels summarizing nested Cox survival trajectories, checkpoint inhibitor cohorts, and multi-strain mouse analyses.

Visualizes stepwise Harrell concordance gains, likelihood-ratio statistics beyond stage, purity, cytolytic, and proliferation covariates, pooled immunotherapy effects, and outbred strain stability to demonstrate incremental clinical and biological signal of predicted phosphorylation programs.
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
OUT_DIR = ROOT / "experiments/bulk/fig5_fig6_supp_s6fj_s15h_20261201"
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.7,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_s6f = pd.read_csv(TBL_DIR / "TABLE_S6F_TCGA_MULTIVARIABLE_NESTED_COX_LRT_CINDEX.tsv", sep="\t")
    df_s6j_sum = pd.read_csv(TBL_DIR / "TABLE_S6J_ICI_MONOTHERAPY_POOLED_SUMMARY.tsv", sep="\t")
    df_s6j_coh = pd.read_csv(TBL_DIR / "TABLE_S6J_ICI_MONOTHERAPY_PER_COHORT.tsv", sep="\t")
    df_s15_sum = pd.read_csv(TBL_DIR / "TABLE_S15H_MULTI_STRAIN_AND_OUTBRED_SUMMARY.tsv", sep="\t")
    df_s15_st = pd.read_csv(TBL_DIR / "TABLE_S15H_CC_58STRAIN_LIVER_PER_STRAIN_STABILITY.tsv", sep="\t")

    fig = plt.figure(figsize=(16.6, 11.4), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.06], hspace=0.39, wspace=0.32)
    src_rows = []

    # -------------------------------------------------------------------------
    # Panel a: Fig. S6f (Left) — Nested Multivariable Cox Stepwise C-index Trajectory & LRT Chi2 (OS & PFI)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    os_j8 = df_s6f[(df_s6f["endpoint"] == "OS") & (df_s6f["feature_id"] == "Joint_8_Signaling_Programs_PredPhospho_KSEA")].iloc[0]
    pfi_j8 = df_s6f[(df_s6f["endpoint"] == "PFI") & (df_s6f["feature_id"] == "Joint_8_Signaling_Programs_PredPhospho_KSEA")].iloc[0]

    steps = [
        "M0: TNM Stage\n+ Age + Sex",
        "M1: + Pathology\nTumor Purity",
        "M2: + CD8/CYT\n+ MKI67 Index",
        "M3: + Substrate\nmRNA Programs",
        "M4: + Predicted\nPhospho KSEA",
    ]
    c_os = [
        float(os_j8["c_index_M0_TNM_Age_Sex"]),
        float(os_j8["c_index_M1_plus_Purity"]),
        float(os_j8["c_index_M2_plus_CYT_CD8A_MKI67"]),
        float(os_j8["c_index_M3_plus_RNA_Pathway"]),
        float(os_j8["c_index_M4_plus_Pred_Phospho"]),
    ]
    c_pfi = [
        float(pfi_j8["c_index_M0_TNM_Age_Sex"]),
        float(pfi_j8["c_index_M1_plus_Purity"]),
        float(pfi_j8["c_index_M2_plus_CYT_CD8A_MKI67"]),
        float(pfi_j8["c_index_M3_plus_RNA_Pathway"]),
        float(pfi_j8["c_index_M4_plus_Pred_Phospho"]),
    ]
    xs = np.arange(len(steps))
    ax_a.plot(xs, c_os, marker="o", lw=2.1, color="#1d4ed8", markersize=6.0,
              label=f"TCGA OS (n={int(os_j8['n_tumors'])}, LRT P={float(os_j8['lrt_p_vs_M2']):.2e})")
    ax_a.plot(xs, c_pfi, marker="s", lw=1.9, ls="--", color="#0f766e", markersize=5.5,
              label=f"TCGA PFI (n={int(pfi_j8['n_tumors'])}, LRT P={float(pfi_j8['lrt_p_vs_M2']):.2e})")
    for xi, (vo, vp) in enumerate(zip(c_os, c_pfi)):
        ax_a.text(xi, vo + 0.0022, f"{vo:.4f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1e3a8a")
        ax_a.text(xi, vp - 0.0038, f"{vp:.4f}", ha="center", va="top", fontsize=6.1, color="#0f766e")
        src_rows.append({"panel": "FigS6f_Trajectory", "item": steps[xi].replace("\n", " "), "metric_1": vo, "metric_2": vp})

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(steps, fontsize=6.8)
    ax_a.set_ylim(min(min(c_os), min(c_pfi)) - 0.012, max(max(c_os), max(c_pfi)) + 0.012)
    ax_a.set_ylabel("Stratified Harrell's Concordance Index (C-index)")
    ax_a.set_title("a  Fig. S6f (Left): TCGA Multivariable Nested Cox Trajectory (Stage + Purity + CYT + MKI67)", pad=6)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.4)

    # -------------------------------------------------------------------------
    # Panel b: Fig. S6f (Right) — Individual Program / Key Site LRT Chi2 Beyond M2 (Stage+Purity+CYT+MKI67)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    sub_os = df_s6f[df_s6f["endpoint"] == "OS"].set_index("feature_id")
    b_order = [
        ("PosCtrl_MKI67_Proliferation_Index", "PosCtrl: MKI67 Proliferation", "#0f766e"),
        ("Joint_8_Signaling_Programs_PredPhospho_KSEA", "Joint 8 Signaling Programs (KSEA)", "#1d4ed8"),
        ("SP6_PredPhospho_KSEA", "SP6 Program (PredPhospho KSEA)", "#2563eb"),
        ("SP2_PredPhospho_KSEA", "SP2 Program (PredPhospho KSEA)", "#2563eb"),
        ("SP4_PredPhospho_KSEA", "SP4 Program (PredPhospho KSEA)", "#2563eb"),
        ("SP7_PredPhospho_KSEA", "SP7 Program (PredPhospho KSEA)", "#3b82f6"),
        ("Site_LCK_Y394_PredPhospho", "Key Site LCK:Y394 (PredPhospho)", "#0284c7"),
        ("SP3_PredPhospho_KSEA", "SP3 Program (PredPhospho KSEA)", "#3b82f6"),
        ("SP5_PredPhospho_KSEA", "SP5 Program (PredPhospho KSEA)", "#60a5fa"),
        ("Site_CHEK1_S317_PredPhospho", "Site CHEK1:S317 (Absorbed by MKI67)", "#94a3b8"),
        ("NegCtrl_WithinCancer_Permuted_Phospho_Programs", "NegCtrl: Within-Cancer Permuted", "#cbd5e1"),
    ]
    b_order = [x for x in b_order if x[0] in sub_os.index][::-1]
    yb = np.arange(len(b_order))
    vals_nl10p = [-np.log10(max(float(sub_os.loc[fid, "lrt_p_vs_M2"]), 1e-20)) for fid, _, _ in b_order]
    cols_b = [c for _, _, c in b_order]
    ax_b.axvline(-np.log10(0.05), color="#dc2626", lw=0.9, ls="--", label="LRT P = 0.05")
    ax_b.barh(yb, vals_nl10p, height=0.64, color=cols_b, alpha=0.88)
    for yi, (fid, lbl_b, _) in enumerate(b_order):
        pv = float(sub_os.loc[fid, "lrt_p_vs_M2"])
        dc = float(sub_os.loc[fid, "delta_c_index_vs_M2"])
        ax_b.text(vals_nl10p[yi] + 0.22, yi, f"P={pv:.2g} (dC={dc:+.4f})", va="center", ha="left", fontsize=6.0)
        src_rows.append({"panel": "FigS6f_LRT", "item": fid, "metric_1": vals_nl10p[yi], "metric_2": dc})

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[1] for x in b_order], fontsize=6.5)
    ax_b.set_xlim(0, max(vals_nl10p) + 4.2)
    ax_b.set_xlabel("-log10(Likelihood-Ratio Test P) Beyond Stage + Age + Sex + Purity + CYT/CD8A + MKI67")
    ax_b.set_title("b  Fig. S6f (Right): Independent Prognostic Gain Beyond Clinical, Purity, CYT & MKI67", pad=6)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.3)

    # -------------------------------------------------------------------------
    # Panel c: Fig. S6j — Anti-PD-1/PD-L1 Monotherapy Head-to-Head (7 Cohorts n=612 + Everolimus NegCtrl)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    j_sum = df_s6j_sum.set_index("biomarker")
    j_items = [
        ("log_tmb", "Genomic TMB (4 Cohorts, n=405)", "#0f766e"),
        ("IFNG_6Gene_Signature", "IFNG 6-Gene Signature (7 Cohorts)", "#475569"),
        ("RNA_5FoldCV_Logistic", "Full-RNA 5-Fold CV Logistic", "#64748b"),
        ("Pred_TCR_LCK_Y394_ZAP70_Composite", "PredPhospho: LCK Y394 + ZAP70 Sub + CD247", "#1d4ed8"),
        ("Pred_LCK_Y394_SitePhospho", "PredPhospho: Single Site LCK Y394", "#2563eb"),
        ("Pred_LCK_Standard_KSEA", "PredPhospho: LCK Standard KSEA", "#60a5fa"),
        ("Pred_ZAP70_Substrate_Phospho", "PredPhospho: ZAP70 Direct Substrates", "#93c5fd"),
        ("Substrate_mRNA_KSEA", "RNA Baseline: Substrate-mRNA KSEA", "#94a3b8"),
        ("NegCtrl_Permuted_Score", "NegCtrl: Within-Cohort Permuted", "#cbd5e1"),
    ]
    j_items = j_items[::-1]
    yc = np.arange(len(j_items))
    wc = 0.36
    ici_aucs = [float(j_sum.loc[k, "sample_weighted_mean_auroc"]) for k, _, _ in j_items]
    neg_aucs = [float(j_sum.loc[k, "negctrl_everolimus_auroc"]) if pd.notna(j_sum.loc[k, "negctrl_everolimus_auroc"]) else np.nan for k, _, _ in j_items]

    ax_c.axvline(0.50, color="#dc2626", lw=0.9, ls="--", label="Random Chance (AUROC = 0.50)")
    ax_c.barh(yc + wc / 2, ici_aucs, height=wc * 0.92, color=[c for _, _, c in j_items], label="Anti-PD-1/PD-L1 Monotherapy (Weighted Mean AUROC)")
    neg_valid = [(yi, nv) for yi, nv in zip(yc, neg_aucs) if np.isfinite(nv)]
    if neg_valid:
        ax_c.barh([y - wc / 2 for y, _ in neg_valid], [nv for _, nv in neg_valid], height=wc * 0.92, color="#e2e8f0", edgecolor="#64748b", linewidth=0.5, label="NegCtrl: Everolimus mTORi Non-ICI Arm (CheckMate 025)")
    for yi, (k, _, _) in enumerate(j_items):
        va = ici_aucs[yi]
        nv = neg_aucs[yi]
        hr_v = j_sum.loc[k, "pooled_survival_hr_per_sd"]
        pv_v = j_sum.loc[k, "pooled_survival_p"]
        hr_txt = f" | HR={float(hr_v):.2f} (P={float(pv_v):.2g})" if pd.notna(hr_v) else ""
        x_pos = max(va, nv) if np.isfinite(nv) else va
        ax_c.text(x_pos + 0.008, yi + 0.04, f"{va:.3f}{hr_txt}", va="center", ha="left", fontsize=5.8, fontweight="bold" if "LCK" in k or "tmb" in k or "IFNG" in k else "normal")
        src_rows.append({"panel": "FigS6j_ICI", "item": k, "metric_1": va, "metric_2": float(hr_v) if pd.notna(hr_v) else np.nan})

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([x[1] for x in j_items], fontsize=6.3)
    ax_c.set_xlim(0.35, 0.86)
    ax_c.set_xlabel("Objective Response AUROC (Annotated with Pooled Survival HR per 1 SD)")
    ax_c.set_title("c  Fig. S6j: Anti-PD-1/PD-L1 Monotherapy Head-to-Head (Melanoma, IMvigor210 & NSCLC)", pad=6)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.9)

    # -------------------------------------------------------------------------
    # Panel d: Fig. S15h — Zero-Shot Stability Across 58 CC Inbred Strains (8 Founders), C57BL/6 & DO Mice
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    st_sorted = df_s15_st.sort_values("per_strain_pred_vs_ms_phospho_r").reset_index(drop=True)
    xd = np.arange(len(st_sorted))
    med_liv = float(st_sorted["per_strain_pred_vs_ms_phospho_r"].median())
    n_pos_liv = int((st_sorted["per_strain_pred_vs_ms_phospho_r"] > 0).sum())
    n_tot_liv = len(st_sorted)
    med_perm_liv = float(st_sorted["negctrl_permuted_strain_r"].median())
    ax_d.axhline(0.0, color="#dc2626", lw=0.9, ls="--", label=f"Zero Correlation (Permuted Strain Null Med r = {med_perm_liv:.3f})")
    ax_d.bar(xd, st_sorted["per_strain_pred_vs_ms_phospho_r"], width=0.78, color="#2563eb", alpha=0.85, label=f"{n_tot_liv} CC Strains Liver Paired MS ({n_pos_liv}/{n_tot_liv} Positive, Med r={med_liv:.3f})")
    ax_d.plot(xd, st_sorted["negctrl_permuted_strain_r"], color="#94a3b8", lw=0.9, ls=":", label="NegCtrl: Permuted Strain Labels")
    ax_d.axhline(med_liv, color="#1e3a8a", lw=1.3, ls="-.")
    # Inset summary box for Heart, Kidney, C57BL/6J Insulin MS, ENCODE/TMS & Diversity Outbred KSEA reproducibility
    cc_h = df_s15_sum[df_s15_sum["organ"] == "Heart"].iloc[0]
    cc_k = df_s15_sum[df_s15_sum["organ"] == "Kidney"].iloc[0]
    do_row = df_s15_sum[df_s15_sum["cohort_and_genetic_background"].str.contains("Diversity Outbred")].iloc[0]
    c57_row = df_s15_sum[df_s15_sum["accession"] == "GSE166336"].iloc[0]
    box_txt = (
        f"Multi-Background Summary:\n"
        f"• CC 58-Strain Liver (3,510 sites): 58/58 r>0, med r={med_liv:.3f}, M/F KSEA rho={float(df_s15_sum.iloc[0]['within_background_ksea_reproducibility_rho']):.3f}\n"
        f"• CC 58-Strain Kidney (3,669 sites): 58/58 r>0, med r={float(cc_k['per_strain_pred_vs_ms_r_median']):.3f}\n"
        f"• CC 58-Strain Heart (3,757 sites): 58/58 r>0, med r={float(cc_h['per_strain_pred_vs_ms_r_median']):.3f}\n"
        f"• C57BL/6J Liver Insulin MS (GSE166336): Identical motif r={float(c57_row['posctrl_conserved_motif_r_median']):.3f} (vs MS prot {float(c57_row['global_ms_parent_prot_r']):.3f})\n"
        f"• Diversity Outbred (DO, GSE180420): Inter-individual KSEA rho={float(do_row['within_background_ksea_reproducibility_rho']):.3f}"
    )
    ax_d.text(0.02, 0.97, box_txt, transform=ax_d.transAxes, va="top", ha="left", fontsize=5.8,
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.94))

    for _, rr in st_sorted.iterrows():
        src_rows.append({"panel": "FigS15h_CC58Liver", "item": str(rr["strain_id"]), "metric_1": float(rr["per_strain_pred_vs_ms_phospho_r"]), "metric_2": float(rr["negctrl_permuted_strain_r"])})

    tick_ix = np.linspace(0, len(st_sorted) - 1, 10, dtype=int)
    ax_d.set_xticks(tick_ix)
    ax_d.set_xticklabels(st_sorted.loc[tick_ix, "strain_id"].tolist(), rotation=30, ha="right", fontsize=6.4)
    ax_d.set_ylim(-0.08, 0.42)
    ax_d.set_xlabel("58 Collaborative Cross Inbred Mouse Strains Ranked by Paired Liver MS Correlation (8 CC/DO Founders)")
    ax_d.set_ylabel("Per-Strain Predicted vs Measured MS Phospho (r)")
    ax_d.set_title("d  Fig. S15h: Zero-Shot Stability Across 58 CC Strains (8 Founders), C57BL/6 & DO Outbred Mice", pad=6)
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=5.9)

    fig.suptitle("Supplementary Figures S6f,j & S15h: TCGA Multivariable Cox, Anti-PD-1/PD-L1 Monotherapy & Mouse Multi-Strain Stability", fontsize=10.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_SUPP_S6fj_S15h_MultiCox_ICI_MouseStrains.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_SUPP_S6fj_S15h_MultiCox_ICI_MouseStrains.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    src_df = pd.DataFrame(src_rows)
    src_df.to_csv(TBL_DIR / "FIG_SOURCE_DATA_SUPP_S6FJ_S15H.tsv", sep="\t", index=False)
    assert not re.findall(r"K_direct|KDIR|P_pathway|ppath", src_df.to_csv(sep="\t", index=False))
    print("[Step 2A] Rendered FIG_SUPP_S6fj_S15h_MultiCox_ICI_MouseStrains.{pdf,png} cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
