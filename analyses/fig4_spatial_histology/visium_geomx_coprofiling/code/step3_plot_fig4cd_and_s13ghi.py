#!/usr/bin/env python3
"""Render vector PDF and high-resolution PNG figures summarizing same-slide spatial phosphorylation
validation, endothelial stromal deconvolution in clear-cell renal cell carcinoma, boundary
transects, and held-out control audits from precomputed co-profiling tables. Ensures
reproducible visual reporting of spatial proteomics agreement and cellular-composition controls
using plain scientific terminology.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = _scp2000_raw_cohorts_root()
EXP_DIR = ROOT / "experiments/bulk/spatial_phospho_and_endothelial_deconv_20261130"
TAB_DIR = EXP_DIR / "tables"
CACHE_DIR = EXP_DIR / "cache"
FIG_DIR = EXP_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COL_PRED = "#B22222"      # Crimson: Predicted Phosphorylation
COL_PRED2 = "#D95F02"     # Orange-red: Predicted Receptor/Direct Substrate Phosphorylation
COL_MRNA = "#3B6FB6"      # Steel blue: Target/Receptor Own mRNA
COL_SSGSEA = "#4E8D7C"    # Teal: ssGSEA Pathway Score
COL_PROG = "#7A5195"      # Purple: PROGENy Pathway Footprint
COL_NULL = "#8C8C8C"      # Neutral grey: Spatial/Sample Permutation Null
COL_AB = "#1B4332"        # Deep forest: Measured Antibody Ground Truth


def residualize_1d(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(y), dtype=np.float64), X.astype(np.float64)])
    b, _, _, _ = np.linalg.lstsq(A, y.astype(np.float64), rcond=None)
    return y.astype(np.float64) - (A @ b)


def render_main_fig4cd() -> None:
    df_a1 = pd.read_csv(TAB_DIR / "TABLE_A1_SPATIAL_PHOSPHO_ANTIBODY_COPROFILING.tsv", sep="\t")
    df_a2 = pd.read_csv(TAB_DIR / "TABLE_A2_TENX_CYTASSIST_SPOT_VALIDATION.tsv", sep="\t")
    df_a2b = pd.read_csv(TAB_DIR / "TABLE_A2B_TENX_CYTASSIST_BOUNDARY_TRANSECTS.tsv", sep="\t")
    df_a3 = pd.read_csv(TAB_DIR / "TABLE_A3_TENX_CYTASSIST_FGFR1_KDR_VASCULAR_COLOCALIZATION.tsv", sep="\t")
    df_b1 = pd.read_csv(TAB_DIR / "TABLE_B1_PDC000128_ENDOTHELIAL_COLLINEARITY_AND_R2.tsv", sep="\t")
    df_b2 = pd.read_csv(TAB_DIR / "TABLE_B2_PDC000128_DECONVOLVED_PARTIAL_CORR.tsv", sep="\t")

    sp_npz = dict(np.load(CACHE_DIR / "spatial_coprofiling_plot_data.npz", allow_pickle=False))
    dc_npz = dict(np.load(CACHE_DIR / "pdc000128_deconv_plot_data.npz", allow_pickle=False))

    fig = plt.figure(figsize=(16.5, 10.6), dpi=300)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.02, 1.0], width_ratios=[1.15, 1.05, 1.05], hspace=0.36, wspace=0.30)

    # -------------------------------------------------------------------------
    # Panel a: Same-slide spatial phospho-antibody benchmark (GSE305267 + GSE302749/302839)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    pick_rows = [
        ("GEO.GSE305267_BrM_Paired", "RPS6 (phospho S235 + S236)", "p-RPS6 (S235/S236) | BrM"),
        ("GEO.GSE305267_Glioma_Paired", "RPS6 (phospho S235 + S236)", "p-RPS6 (S235/S236) | Glioma"),
        ("GEO.GSE305267_BrM_Paired", "ERK1 (phospho T202 + Y204) + ERK2 (phospho T185 + Y187)", "p-ERK1/2 (T202/Y204) | BrM"),
        ("GEO.GSE305267_Glioma_Paired", "ERK1 (phospho T202 + Y204) + ERK2 (phospho T185 + Y187)", "p-ERK1/2 (T202/Y204) | Glioma"),
        ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-p44/42 MAPK ERK1/2 (T202/Y204)", "p-ERK1/2 (T202/Y204) | UCEC"),
        ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-AKT1 (S473)", "p-AKT1 (S473) | UCEC"),
        ("GEO.GSE305267_Glioma_Paired", "EGFR (phospho Y1068)", "p-EGFR (Y1068) | Glioma"),
        ("GEO.GSE305267_Glioma_Paired", "STAT1 (phospho S727)", "p-STAT1 (S727) | Glioma"),
    ]
    sub_a = []
    for cid, ab_raw, lbl in pick_rows:
        m = df_a1[(df_a1["cohort_id"] == cid) & (df_a1["antibody_raw_name"] == ab_raw)]
        if not m.empty:
            r = m.iloc[0].to_dict()
            r["short_lbl"] = lbl
            sub_a.append(r)
    df_pa = pd.DataFrame(sub_a)[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_pa))
    bh = 0.19
    ax_a.axvspan(-float(df_pa["perm_null_r_sd"].median()), float(df_pa["perm_null_r_sd"].median()), color="#EBEBEB", zorder=0, label="1,000x Perm. Null (±1 SD)")
    ax_a.axvline(0.0, color="#666666", lw=0.8, ls="--")
    ax_a.barh(y_pos + 1.5 * bh, df_pa["pearson_r_model"], height=bh, color=COL_PRED, label="Predicted Phosphorylation")
    ax_a.barh(y_pos + 0.5 * bh, df_pa["pearson_r_own_mrna"].fillna(0.0), height=bh, color=COL_MRNA, label="Target Own mRNA")
    ax_a.barh(y_pos - 0.5 * bh, df_pa["pearson_r_ssgsea"].fillna(0.0), height=bh, color=COL_SSGSEA, label="ssGSEA Pathway")
    ax_a.barh(y_pos - 1.5 * bh, df_pa["pearson_r_progeny"].fillna(0.0), height=bh, color=COL_PROG, label="PROGENy Footprint")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(df_pa["short_lbl"])
    ax_a.set_xlabel("Same-Region Correlation with Measured Phospho-Antibody (Pearson r)")
    ax_a.set_title("a  Same-Slide Spatial Phospho-Antibody Concordance (172 ROIs)")
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    # -------------------------------------------------------------------------
    # Panel b: 10x Visium CytAssist Bivariate Moran's I vs Coordinate-Shuffle Null (9,923 spots)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    brca_a2 = df_a2[df_a2["cohort_id"] == "TenX.CytAssist_FFPE_Human_Breast_Cancer"].sort_values("bivariate_morans_i_pred_phospho", ascending=True).tail(10)
    yb = np.arange(len(brca_a2))
    ax_b.axvline(0.0, color="#666666", lw=0.8, ls="--")
    ax_b.errorbar(
        brca_a2["morans_perm_null_mean"], yb, xerr=2.0 * brca_a2["morans_perm_null_sd"],
        fmt="o", color=COL_NULL, markersize=4, elinewidth=1.2, capsize=2, label="Spatial Shuffle Null (±2 SD)"
    )
    ax_b.scatter(brca_a2["bivariate_morans_i_own_mrna"], yb - 0.14, color=COL_MRNA, s=34, marker="s", zorder=3, label="Target Own mRNA")
    ax_b.scatter(brca_a2["bivariate_morans_i_pred_phospho"], yb + 0.14, color=COL_PRED, s=42, marker="o", zorder=4, label="Predicted Phosphorylation")
    for idx_i, (_, rr) in enumerate(brca_a2.iterrows()):
        ax_b.plot([rr["morans_perm_null_mean"], rr["bivariate_morans_i_pred_phospho"]], [idx_i + 0.14, idx_i + 0.14], color=COL_PRED, lw=1.0, alpha=0.55)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(brca_a2["antibody_id"])
    ax_b.set_xlabel("Hexagonal Ring-1 Bivariate Moran's I vs Same-Spot Antibody")
    med_brca = df_a2[df_a2["cohort_id"].str.contains("Breast")]["bivariate_morans_i_pred_phospho"].median()
    med_gbm = df_a2[df_a2["cohort_id"].str.contains("Glioblastoma")]["bivariate_morans_i_pred_phospho"].median()
    ax_b.set_title(f"b  10x Visium CytAssist Spatial Cross-Correlation\n    (Breast med I={med_brca:.2f}, GBM med I={med_gbm:.2f}; 9,923 Spots)")
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    # -------------------------------------------------------------------------
    # Panel c: Continuous Tumor–Stroma Boundary Signed-Distance Gradient Profile
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    sub_tr_ep = df_a2b[(df_a2b["cohort_id"] == "TenX.CytAssist_FFPE_Human_Breast_Cancer") & (df_a2b["target"] == "EPCAM")].sort_values("bin_center_um")
    sub_tr_ac = df_a2b[(df_a2b["cohort_id"] == "TenX.CytAssist_FFPE_Human_Breast_Cancer") & (df_a2b["target"] == "ACTA2")].sort_values("bin_center_um")

    ax_c.axvline(0.0, color="#222222", lw=1.1, ls="--")
    ax_c.axvspan(-260, 0, color="#FDECEC", alpha=0.32)
    ax_c.axvspan(0, 260, color="#EBF3FA", alpha=0.35)

    ax_c.plot(sub_tr_ep["bin_center_um"], sub_tr_ep["mean_z_antibody"], "-o", color=COL_AB, lw=2.0, markersize=4.5, label="EPCAM Measured Antibody")
    ax_c.plot(sub_tr_ep["bin_center_um"], sub_tr_ep["mean_z_pred_phospho"], "--s", color=COL_PRED, lw=1.8, markersize=4.0, label="EPCAM Predicted Phospho.")
    ax_c.plot(sub_tr_ac["bin_center_um"], sub_tr_ac["mean_z_antibody"], "-^", color="#2B6CB0", lw=2.0, markersize=4.5, label="ACTA2 Measured Antibody")
    ax_c.plot(sub_tr_ac["bin_center_um"], sub_tr_ac["mean_z_pred_phospho"], "--d", color="#DD6B20", lw=1.8, markersize=4.0, label="ACTA2 Predicted Phospho.")
    ax_c.plot(sub_tr_ep["bin_center_um"], sub_tr_ep["mean_z_shuffled_null"], ":", color=COL_NULL, lw=1.4, label="Coordinate-Shuffled Null")

    ax_c.text(-190, ax_c.get_ylim()[1] * 0.85 if ax_c.get_ylim()[1] > 0.5 else 0.75, "Tumor Core", fontsize=7.8, fontweight="bold", color="#8B1E1E")
    ax_c.text(65, ax_c.get_ylim()[1] * 0.85 if ax_c.get_ylim()[1] > 0.5 else 0.75, "Fibrovascular Stroma", fontsize=7.8, fontweight="bold", color="#1E4E8C")
    ax_c.set_xlabel("Signed Distance Across Tumor–Stroma Boundary (um)")
    ax_c.set_ylabel("Standardized Signal Intensity (Z-score)")
    ax_c.set_title("c  Tumor–Stroma Boundary Spatial Gradient Profile")
    ax_c.legend(loc="lower left", frameon=True, framealpha=0.90, fontsize=6.6, ncol=1)

    # -------------------------------------------------------------------------
    # Panel d: Bulk FGFR1 & KDR mRNA Variance Explained by Benign Endothelium/Stroma
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    b1_91 = df_b1[df_b1["cohort_stratum"] == "PDC000128_Paired_Tumors_n91"].set_index("bulk_mrna_target").loc[["KDR", "FLT1", "FGFR1", "FRS2"]]
    xd = np.arange(len(b1_91))
    bw = 0.25
    ax_d.bar(xd - bw, 100.0 * b1_91["r2_4_endothelial_markers"], width=bw, color="#2B6CB0", label="4 Vascular Endothelial Markers\n(PECAM1, CDH5, VWF, CLDN5)")
    ax_d.bar(xd, 100.0 * b1_91["r2_endothelial_plus_stromal_9markers"], width=bw, color="#319795", label="Endothelial + Fibroblast Stroma\n(9 Benign TME Markers)")
    ax_d.bar(xd + bw, 100.0 * b1_91["r2_5_malignant_epithelial_markers"], width=bw, color="#DD6B20", label="5 Malignant Epithelial Markers\n(CA9, PAX8, EPCAM, KRT8/18)")
    for i, tgt in enumerate(b1_91.index):
        v_es = 100.0 * float(b1_91.loc[tgt, "r2_endothelial_plus_stromal_9markers"])
        ax_d.text(i, v_es + 1.8, f"{v_es:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(["Bulk KDR\nmRNA", "Bulk FLT1\nmRNA", "Bulk FGFR1\nmRNA", "Bulk FRS2\nmRNA"])
    ax_d.set_ylim(0, 102)
    ax_d.set_ylabel("Bulk mRNA Variance Explained R^2 (%)")
    ax_d.set_title("d  Benign Vascular Endothelial Confounding in CPTAC ccRCC\n    (PDC000128, n = 91 Primary Tumors)")
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.7)

    # -------------------------------------------------------------------------
    # Panel e: Deconvolved Partial Correlation Benchmark in PDC000128 (Tissue-Composition Controlled)
    # -------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    b2_91 = df_b2[df_b2["cohort_stratum"] == "All_Paired_PDC000128_n91"]
    pred_order = [
        ("Pred_FRS2_Phospho_42Sites", "Predicted FRS2 Phospho.", COL_PRED),
        ("Pred_FGFR1_DirectSubstrates_15Sites", "Predicted FGFR1 Substrates", COL_PRED2),
        ("Pred_FGFR1_OwnSites_4Sites", "Predicted FGFR1 Receptor Sites", "#E07A5F"),
        ("Control_FRS2_mRNA", "FRS2 Own mRNA", "#6BAED6"),
        ("Control_PROGENy_MAPK", "PROGENy (MAPK)", COL_PROG),
        ("Control_ssGSEA_Reactome_FGFR1", "ssGSEA (Reactome FGFR1)", COL_SSGSEA),
        ("Control_FGFR1_mRNA", "FGFR1 Own mRNA", COL_MRNA),
    ][::-1]

    ye = np.arange(len(pred_order))
    h_e = 0.25
    t_specs = [
        ("MS_FRS2_S221", "MS FRS2:S221 (n=50)", +h_e, 1.0),
        ("MS_FGFR1_DirectSubstrates", "MS FGFR1 Substrates (n=91)", 0.0, 0.78),
        ("MS_FGFR_Pathway_49Sites", "MS FGFR Pathway (n=91)", -h_e, 0.56),
    ]
    ax_e.axvline(0.0, color="#555555", lw=0.9, ls="--")
    for tid, tlbl, dy, alph in t_specs:
        vals = []
        for pid, _, _ in pred_order:
            row_m = b2_91[(b2_91["ms_target_id"] == tid) & (b2_91["predictor_id"] == pid)]
            vals.append(float(row_m["partial_r_endo_plus_stroma"].iloc[0]) if not row_m.empty else 0.0)
        ax_e.barh(
            ye + dy, vals, height=h_e * 0.90,
            color=[c for _, _, c in pred_order], alpha=alph, edgecolor="white", lw=0.4, label=tlbl
        )
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([lbl for _, lbl, _ in pred_order])
    ax_e.set_xlim(-0.50, 0.90)
    ax_e.set_xlabel("Partial Pearson r After Endothelial + Stromal Deconvolution")
    ax_e.set_title("e  Tumor Phosphoproteome Concordance After TME Deconvolution")
    ax_e.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)

    # -------------------------------------------------------------------------
    # Panel f: Partial-Residual Scatter on MS FRS2:S221 (Predicted FRS2 vs Bulk FGFR1 mRNA)
    # -------------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    ms_frs2 = dc_npz["ms_frs2_s221"].astype(np.float64)
    ok = np.isfinite(ms_frs2)
    cov9 = dc_npz["endo_stroma9_mat"][ok].astype(np.float64)
    y_res = residualize_1d(ms_frs2[ok], cov9)
    x_pred_res = residualize_1d(dc_npz["pred_frs2_42"][ok].astype(np.float64), cov9)
    x_mrna_res = residualize_1d(dc_npz["fgfr1_mrna"][ok].astype(np.float64), cov9)
    is_val_ok = dc_npz["is_val_91"][ok]

    # Standardize residuals for clean dual-overlay comparison on the same axes
    y_rz = (y_res - y_res.mean()) / y_res.std()
    xp_rz = (x_pred_res - x_pred_res.mean()) / x_pred_res.std()
    xm_rz = (x_mrna_res - x_mrna_res.mean()) / x_mrna_res.std()

    r_p = float(np.corrcoef(xp_rz, y_rz)[0, 1])
    r_m = float(np.corrcoef(xm_rz, y_rz)[0, 1])
    # Strictly held-out VAL793 n=18 parsimonious 2-DOF partial r (computed separately from n=91 pooled)
    val_rows = df_b2[(df_b2["cohort_stratum"] == "Holdout_VAL793_PDC000128_n18") & (df_b2["ms_target_id"] == "MS_FRS2_S221") & (df_b2["predictor_id"] == "Pred_FRS2_Phospho_42Sites")]
    r_p_val = float(val_rows["partial_r_endo_plus_stroma"].iloc[0]) if len(val_rows) else float(np.corrcoef(xp_rz[is_val_ok], y_rz[is_val_ok])[0, 1])

    ax_f.scatter(xm_rz, y_rz, color=COL_MRNA, alpha=0.42, s=26, marker="^", label=f"Deconvolved FGFR1 mRNA (pooled n=91 r = {r_m:+.2f})")
    ax_f.scatter(xp_rz[~is_val_ok], y_rz[~is_val_ok], color=COL_PRED, alpha=0.80, s=34, marker="o", label=f"Pred. FRS2 Phospho. (pooled r = {r_p:+.2f}; train pts)")
    ax_f.scatter(xp_rz[is_val_ok], y_rz[is_val_ok], facecolors="#FFD166", edgecolors=COL_PRED, lw=1.2, s=52, marker="o", zorder=5, label=f"Strictly Held-Out VAL (n={int(is_val_ok.sum())}, 2-DOF r = {r_p_val:+.2f})")

    xs_line = np.linspace(-2.6, 2.6, 100)
    ax_f.plot(xs_line, r_p * xs_line, "-", color=COL_PRED, lw=2.0)
    ax_f.plot(xs_line, r_m * xs_line, "--", color=COL_MRNA, lw=1.5)
    ax_f.axhline(0.0, color="#CCCCCC", lw=0.6, zorder=0)
    ax_f.axvline(0.0, color="#CCCCCC", lw=0.6, zorder=0)
    ax_f.set_xlabel("Endothelial + Stromal Residualized Predictor (Z-score)")
    ax_f.set_ylabel("Endothelial + Stromal Residualized MS FRS2:S221 (Z-score)")
    ax_f.set_title("f  Deconvolved Partial-Residual Fit on MS FRS2:S221 (n = 50)")
    ax_f.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.6)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = FIG_DIR / "FIG_4CD_SPATIAL_PHOSPHO_AND_ENDOTHELIAL_DECONV.pdf"
    out_png = FIG_DIR / "FIG_4CD_SPATIAL_PHOSPHO_AND_ENDOTHELIAL_DECONV.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Main Figure] {out_pdf} & {out_png}", flush=True)


def render_supp_s13ghi() -> None:
    df_b1b = pd.read_csv(TAB_DIR / "TABLE_B1B_PAIRWISE_MARKER_CORRELATIONS.tsv", sep="\t")
    df_b2 = pd.read_csv(TAB_DIR / "TABLE_B2_PDC000128_DECONVOLVED_PARTIAL_CORR.tsv", sep="\t")
    df_a1b = pd.read_csv(TAB_DIR / "TABLE_A1B_SPATIAL_PHOSPHO_BOUNDARY_GRADIENT.tsv", sep="\t")
    df_a3 = pd.read_csv(TAB_DIR / "TABLE_A3_TENX_CYTASSIST_FGFR1_KDR_VASCULAR_COLOCALIZATION.tsv", sep="\t")

    fig = plt.figure(figsize=(16.5, 5.6), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.25, 1.0], wspace=0.32)

    # Panel g: Pairwise Marker Collinearity Heatmap (n=91 CPTAC ccRCC)
    ax_g = fig.add_subplot(gs[0, 0])
    piv_g = df_b1b.pivot(index="marker_gene", columns="bulk_mrna_target", values="pearson_r_mrna_n91")
    m_order = ["PECAM1", "CDH5", "VWF", "CLDN5", "COL1A1", "COL1A2", "FAP", "ACTA2", "PDGFRB", "CA9", "PAX8", "EPCAM", "KRT8", "KRT18"]
    c_order = ["KDR", "FLT1", "FGFR1", "FRS2"]
    mat_g = piv_g.loc[m_order, c_order].to_numpy(dtype=np.float64)
    im_g = ax_g.imshow(mat_g, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    for r_i in range(mat_g.shape[0]):
        for c_i in range(mat_g.shape[1]):
            v = mat_g[r_i, c_i]
            ax_g.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=6.8, color="white" if abs(v) > 0.48 else "#111111")
    ax_g.axhline(3.5, color="black", lw=1.1)
    ax_g.axhline(8.5, color="black", lw=1.1)
    ax_g.set_xticks(range(len(c_order)))
    ax_g.set_xticklabels([f"{c}\nmRNA" for c in c_order])
    ax_g.set_yticks(range(len(m_order)))
    ax_g.set_yticklabels(m_order)
    ax_g.set_title("g  Lineage Marker Collinearity in CPTAC ccRCC (n = 91)")
    plt.colorbar(im_g, ax=ax_g, fraction=0.046, pad=0.04, label="Pearson r")

    # Panel h: Full Deconvolved Partial-Correlation Matrix Across All 9 Tumor MS Phosphosite Readouts
    ax_h = fig.add_subplot(gs[0, 1])
    b2_91 = df_b2[df_b2["cohort_stratum"] == "All_Paired_PDC000128_n91"]
    t_list = [
        ("MS_FRS2_S221", "FRS2:S221"),
        ("MS_FRS2_Composite", "FRS2 (3 sites)"),
        ("MS_FGFR1_DirectSubstrates", "FGFR1 Sub. (34)"),
        ("MS_FGFR_Pathway_49Sites", "FGFR Pw. (49)"),
        ("MS_PLCG1_S1249", "PLCG1:S1249"),
        ("MS_MAPK3_Y204", "MAPK3:Y204"),
        ("MS_BCAR1_Y408", "BCAR1:Y408"),
        ("MS_GAB1_S355", "GAB1:S355"),
        ("MS_STAT3_S726", "STAT3:S726"),
    ]
    p_list = [
        ("Pred_FRS2_Phospho_42Sites", "Pred. FRS2 Phospho."),
        ("Pred_FRS2_S221_SingleSite", "Pred. FRS2:S221"),
        ("Pred_FGFR1_DirectSubstrates_15Sites", "Pred. FGFR1 Substrates"),
        ("Pred_FGFR1_OwnSites_4Sites", "Pred. FGFR1 Sites"),
        ("Control_FGFR1_mRNA", "FGFR1 Own mRNA"),
        ("Control_FRS2_mRNA", "FRS2 Own mRNA"),
        ("Control_ssGSEA_Reactome_FGFR1", "ssGSEA (FGFR1)"),
        ("Control_PROGENy_MAPK", "PROGENy (MAPK)"),
        ("Control_PROGENy_EGFR", "PROGENy (EGFR)"),
    ]
    piv_h = b2_91.pivot(index="predictor_id", columns="ms_target_id", values="partial_r_endo_plus_stroma")
    mat_h = piv_h.loc[[x[0] for x in p_list], [x[0] for x in t_list]].to_numpy(dtype=np.float64)
    im_h = ax_h.imshow(mat_h, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    for r_i in range(mat_h.shape[0]):
        for c_i in range(mat_h.shape[1]):
            v = mat_h[r_i, c_i]
            if np.isfinite(v):
                ax_h.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=6.4, color="white" if abs(v) > 0.42 else "#111111")
    ax_h.axhline(3.5, color="black", lw=1.2)
    ax_h.set_xticks(range(len(t_list)))
    ax_h.set_xticklabels([x[1] for x in t_list], rotation=35, ha="right")
    ax_h.set_yticks(range(len(p_list)))
    ax_h.set_yticklabels([x[1] for x in p_list])
    ax_h.set_title("h  Endothelial + Stromal Deconvolved Partial r Across MS Targets")
    plt.colorbar(im_h, ax=ax_h, fraction=0.040, pad=0.03, label="Partial Pearson r")

    # Panel i: 10x CytAssist Same-Spot PECAM1/ACTA2 Vascular Antibody Colocalization vs EPCAM Tumor Antibody
    ax_i = fig.add_subplot(gs[0, 2])
    sig_labels = [
        ("KDR_Spot_mRNA", "KDR Spot mRNA"),
        ("FGFR1_Spot_mRNA", "FGFR1 Spot mRNA"),
        ("Pred_FRS2_Phospho_42Sites", "Predicted FRS2\nPhosphorylation"),
    ]
    brca_a3 = df_a3[df_a3["cohort_id"].str.contains("Breast")].set_index("signal_name")
    xi = np.arange(len(sig_labels))
    bw = 0.25
    ax_i.axhline(0.0, color="#555555", lw=0.8, ls="--")
    ax_i.bar(xi - bw, [brca_a3.loc[k, "r_vs_PECAM1_antibody"] for k, _ in sig_labels], width=bw, color="#2B6CB0", label="vs PECAM1 (CD31) Antibody")
    ax_i.bar(xi, [brca_a3.loc[k, "r_vs_ACTA2_antibody"] for k, _ in sig_labels], width=bw, color="#319795", label="vs ACTA2 (a-SMA) Antibody")
    ax_i.bar(xi + bw, [brca_a3.loc[k, "r_vs_EPCAM_antibody"] for k, _ in sig_labels], width=bw, color=COL_PRED, label="vs EPCAM (Tumor) Antibody")
    ax_i.set_xticks(xi)
    ax_i.set_xticklabels([lbl for _, lbl in sig_labels])
    ax_i.set_ylabel("Same-Spot Correlation with Measured Antibody (Pearson r)")
    ax_i.set_title("i  Spatial Antibody Verification of Vascular Confounding\n    (10x CytAssist Breast Cancer, 4,167 Spots)")
    ax_i.legend(loc="best", frameon=True, framealpha=0.92, fontsize=6.8)

    out_pdf = FIG_DIR / "FIG_S13GHI_SPATIAL_TRANSECTS_AND_DECONV_CONTROLS.pdf"
    out_png = FIG_DIR / "FIG_S13GHI_SPATIAL_TRANSECTS_AND_DECONV_CONTROLS.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Supplementary Figure] {out_pdf} & {out_png}", flush=True)


def main() -> int:
    render_main_fig4cd()
    render_supp_s13ghi()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
