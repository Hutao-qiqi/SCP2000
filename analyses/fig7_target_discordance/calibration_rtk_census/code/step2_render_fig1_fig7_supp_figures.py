#!/usr/bin/env python3
"""Renders vector PDF and 300 DPI PNG supplementary figures alongside source-data tables for k-nearest-neighbor reference baselines, isotonic uncertainty calibration, pan-cancer decoupling across 58 human receptor tyrosine kinases, and anti-VEGF bypass robustness. Visualizes model calibration fidelity and cross-cohort stability of site-level phosphorylation predictions without auxiliary kinase-pathway readouts."""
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
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/fig1_fig7_supp_s9d_s10hi_s18i_s20fi_20261201")))
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def render_s9d_s10hi() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_s9 = pd.read_csv(TBL_DIR / "TABLE_S9D_KNN_REFERENCE_BASELINE_SUMMARY.tsv", sep="\t")
    z9 = dict(np.load(CACHE_DIR / "s9d_plot_arrays.npz", allow_pickle=True))
    df_h_sum = pd.read_csv(TBL_DIR / "TABLE_S10H_ISOTONIC_CALIBRATION_SUMMARY.tsv", sep="\t")
    df_h_cur = pd.read_csv(TBL_DIR / "TABLE_S10H_CUMULATIVE_ACC_RECALL_CURVE.tsv", sep="\t")
    df_h_bin = pd.read_csv(TBL_DIR / "TABLE_S10H_RELIABILITY_10BINS.tsv", sep="\t")
    df_i_tier = pd.read_csv(TBL_DIR / "TABLE_S10I_ABC_TIER_ECE_AND_COVERAGE.tsv", sep="\t")

    fig = plt.figure(figsize=(16.4, 11.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.06], hspace=0.38, wspace=0.31)
    src_rows = []

    # -------------------------------------------------------------------------
    # Panel a: Fig. S9d (Left) — Per-Site & Per-Sample Median Pearson r vs Training kNN Baselines
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    sub_all = df_s9[df_s9["site_scope"] == "All_Evaluable_Sites (n>=10)"].set_index("method")
    sub_uns = df_s9[df_s9["site_scope"] == "FIT_Unseen_ZeroShot_Sites"].set_index("method")
    m_order = [
        ("SCP2000_Predicted_Phospho", "Predicted Phospho\n(Model)", "#1d4ed8"),
        ("RNA_Predicted_Parent_Protein", "RNA-Predicted\nParent Protein", "#0284c7"),
        ("Measured_MS_Parent_Protein", "Measured MS\nParent Protein", "#0f766e"),
        ("Train_kNN_k20", "Train kNN\n(k = 20)", "#475569"),
        ("Train_kNN_k5", "Train kNN\n(k = 5)", "#64748b"),
        ("Train_kNN_k1", "Train kNN\n(k = 1)", "#94a3b8"),
        ("Random_Train_Mean_k5", "NegCtrl: Random\nTrain Mean (k=5)", "#cbd5e1"),
    ]
    xa = np.arange(len(m_order))
    wa = 0.26
    s_med = [float(sub_all.loc[k, "site_r_median"]) for k, _, _ in m_order]
    i_med = [float(sub_all.loc[k, "sample_r_median"]) for k, _, _ in m_order]
    u_med = [float(sub_uns.loc[k, "site_r_median"]) if k in sub_uns.index else 0.0 for k, _, _ in m_order]

    ax_a.axhline(0.0, color="#475569", lw=0.8, ls="--")
    ax_a.bar(xa - wa, s_med, width=wa * 0.92, color="#1d4ed8", label="Per-Site Median r (All Evaluable Sites)")
    ax_a.bar(xa, i_med, width=wa * 0.92, color="#0ea5e9", label="Per-Tumor Median r (793 Blind CPTAC Tumors)")
    ax_a.bar(xa + wa, u_med, width=wa * 0.92, color="#f59e0b", label="Zero-Shot Unseen Sites Median r")
    for xi, (vs, vi) in enumerate(zip(s_med, i_med)):
        ax_a.text(xi - wa, vs + 0.012, f"{vs:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1e3a8a")
        ax_a.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.1, color="#0369a1")
        src_rows.append({"panel": "FigS9d_Medians", "item": m_order[xi][0], "metric_1": vs, "metric_2": vi})

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl, _ in m_order], fontsize=6.8)
    ax_a.set_ylim(-0.04, 0.62)
    ax_a.set_ylabel("Median Pearson Correlation (r) on 793 Blind CPTAC Tumors")
    ax_a.set_title("a  Fig. S9d (Left): Model vs Training Nearest-Neighbor (k=1, 5, 20) & Protein Baselines", pad=6)
    ax_a.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.3)

    # -------------------------------------------------------------------------
    # Panel b: Fig. S9d (Right) — Paired Per-Site & Per-Sample Delta r Distributions (Model minus kNN)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    eval_all = z9["eval_all"].astype(bool)
    rv2_s = z9["r_site_v2"][eval_all]
    d_s_k1 = rv2_s - z9["r_site_knn1"][eval_all]
    d_s_k5 = rv2_s - z9["r_site_knn5"][eval_all]
    d_s_k20 = rv2_s - z9["r_site_knn20"][eval_all]
    rv2_i = z9["r_samp_v2"]
    d_i_k1 = rv2_i - z9["r_samp_knn1"]
    d_i_k5 = rv2_i - z9["r_samp_knn5"]
    d_i_k20 = rv2_i - z9["r_samp_knn20"]

    box_data = [
        d_s_k1[np.isfinite(d_s_k1)],
        d_s_k5[np.isfinite(d_s_k5)],
        d_s_k20[np.isfinite(d_s_k20)],
        d_i_k1[np.isfinite(d_i_k1)],
        d_i_k5[np.isfinite(d_i_k5)],
        d_i_k20[np.isfinite(d_i_k20)],
    ]
    box_lbls = [
        "Per-Site\nvs kNN (k=1)",
        "Per-Site\nvs kNN (k=5)",
        "Per-Site\nvs kNN (k=20)",
        "Per-Tumor\nvs kNN (k=1)",
        "Per-Tumor\nvs kNN (k=5)",
        "Per-Tumor\nvs kNN (k=20)",
    ]
    ax_b.axhline(0.0, color="#dc2626", lw=1.0, ls="--", label="Zero Difference (r_Model = r_kNN)")
    bp = ax_b.boxplot(box_data, positions=np.arange(len(box_data)), widths=0.52, patch_artist=True, showfliers=False)
    bcols = ["#2563eb", "#3b82f6", "#60a5fa", "#0f766e", "#14b8a6", "#2dd4bf"]
    for patch, col in zip(bp["boxes"], bcols):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
        patch.set_edgecolor("#1e293b")
    for med_line in bp["medians"]:
        med_line.set_color("#ffffff")
        med_line.set_linewidth(1.5)
    for bi, arr_d in enumerate(box_data):
        med_v = float(np.median(arr_d))
        pct_pos = 100.0 * float((arr_d > 0).mean())
        q75 = float(np.percentile(arr_d, 75))
        ax_b.text(bi, q75 + 0.02, f"+{med_v:.2f}\n({pct_pos:.0f}%>0)", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#0f172a")
        src_rows.append({"panel": "FigS9d_PairedDelta", "item": box_lbls[bi].replace("\n", " "), "metric_1": med_v, "metric_2": pct_pos})

    ax_b.set_xticks(np.arange(len(box_lbls)))
    ax_b.set_xticklabels(box_lbls, fontsize=6.9)
    ax_b.set_ylim(-0.22, max(float(np.percentile(d, 95)) for d in box_data) + 0.14)
    ax_b.set_ylabel("Paired Correlation Gain (Delta r = r_Model - r_kNN)")
    ax_b.set_title("b  Fig. S9d (Right): Paired Per-Site & Per-Sample Correlation Gain Over kNN", pad=6)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.4)

    # -------------------------------------------------------------------------
    # Panel c: Fig. S10h — Cumulative Directional Accuracy vs Recall & Brier Calibration Curves
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    curve_specs = [
        ("CPTAC_VAL_793_Blind_Test", "Isotonic_3SeedSD_Freq_ParentExpr (Full)", "CPTAC VAL_793: Isotonic Calibrated (Full)", "#1d4ed8", "-", 2.0),
        ("CPTAC_VAL_793_Blind_Test", "Uncalibrated_Raw_Magnitude_Sigmoid", "CPTAC VAL_793: Uncalibrated Magnitude", "#60a5fa", "--", 1.3),
        ("CPTAC_VAL_793_Blind_Test", "Permuted_Confidence_Negative_Control", "CPTAC VAL_793: NegCtrl Permuted", "#94a3b8", ":", 1.2),
        ("decryptM_HeldOut_Drug_Perturbation", "Isotonic_3SeedSD_Freq_ParentExpr (Full)", "decryptM Held-Out: Isotonic Calibrated (Full)", "#0f766e", "-", 2.0),
        ("decryptM_HeldOut_Drug_Perturbation", "Uncalibrated_Raw_Magnitude_Sigmoid", "decryptM Held-Out: Uncalibrated Magnitude", "#2dd4bf", "--", 1.3),
        ("decryptM_HeldOut_Drug_Perturbation", "Permuted_Confidence_Negative_Control", "decryptM Held-Out: NegCtrl Permuted", "#cbd5e1", ":", 1.2),
    ]
    for ds_k, m_k, lbl_c, col_c, ls_c, lw_c in curve_specs:
        sc = df_h_cur[(df_h_cur["dataset"] == ds_k) & (df_h_cur["calibration_model"] == m_k)].sort_values("recall_pct")
        if len(sc):
            hit_sum = df_h_sum[(df_h_sum["dataset"] == ds_k) & (df_h_sum["calibration_model"] == m_k)]
            bs_txt = f" [Brier={float(hit_sum['brier_score'].iloc[0]):.3f}]" if len(hit_sum) else ""
            ax_c.plot(sc["recall_pct"], 100.0 * sc["cumulative_directional_acc"], color=col_c, ls=ls_c, lw=lw_c, marker="o" if ls_c == "-" else None, markersize=3.2, label=f"{lbl_c}{bs_txt}")
            for _, rr in sc.iterrows():
                src_rows.append({"panel": "FigS10h_AccRecall", "item": f"{ds_k}|{m_k}|rec{int(rr['recall_pct'])}", "metric_1": float(rr["cumulative_directional_acc"]), "metric_2": float(rr["min_confidence_threshold"])})

    ax_c.set_xlabel("Retained Site-Sample Recall Percentile (%) Ranked by Calibrated Confidence")
    ax_c.set_ylabel("Cumulative Directional Concordance Accuracy (%)")
    ax_c.set_xlim(0, 103)
    ax_c.set_title("c  Fig. S10h: Isotonic 3-Seed Uncertainty Calibration Accuracy-Recall & Brier Score", pad=6)
    ax_c.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.1)

    # -------------------------------------------------------------------------
    # Panel d: Fig. S10i — A/B/C Confidence Tiers ECE & Coverage on CPTAC VAL_793 & decryptM Held-Out
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    sub_ti = df_i_tier[df_i_tier["dataset"].isin(["CPTAC_VAL_793_Blind_Test", "decryptM_HeldOut_Drug_Perturbation"]) & (df_i_tier["confidence_tier"] != "All_Tiers_Combined")].copy()
    tier_order = ["Tier_A_High_Confidence", "Tier_B_Moderate_Confidence", "Tier_C_Exploratory_Low_Confidence"]
    x_labels_d = []
    ece_cal_v, ece_unc_v, cov_v, acc_v = [], [], [], []
    for ds_k, ds_short in [("CPTAC_VAL_793_Blind_Test", "CPTAC VAL_793"), ("decryptM_HeldOut_Drug_Perturbation", "decryptM Held-Out")]:
        for tk, tshort in [("Tier_A_High_Confidence", "Tier A"), ("Tier_B_Moderate_Confidence", "Tier B"), ("Tier_C_Exploratory_Low_Confidence", "Tier C")]:
            hit = sub_ti[(sub_ti["dataset"] == ds_k) & (sub_ti["confidence_tier"] == tk)]
            if len(hit):
                r = hit.iloc[0]
                x_labels_d.append(f"{ds_short}\n{tshort} ({r['obs_coverage_pct']:.0f}% cov)")
                ece_cal_v.append(float(r["calibrated_ece"]))
                ece_unc_v.append(float(r["uncalibrated_ece"]))
                cov_v.append(float(r["obs_coverage_pct"]))
                acc_v.append(100.0 * float(r["empirical_directional_accuracy"]))
                src_rows.append({"panel": "FigS10i_TierECE", "item": f"{ds_short} {tshort}", "metric_1": float(r["calibrated_ece"]), "metric_2": float(r["obs_coverage_pct"])})

    xd = np.arange(len(x_labels_d))
    wd = 0.34
    ax_d.bar(xd - wd / 2, ece_unc_v, width=wd * 0.94, color="#94a3b8", label="Uncalibrated Raw Magnitude ECE")
    ax_d.bar(xd + wd / 2, ece_cal_v, width=wd * 0.94, color="#1d4ed8", label="Isotonic Calibrated Confidence ECE")
    for xi, (vu, vc, va) in enumerate(zip(ece_unc_v, ece_cal_v, acc_v)):
        ax_d.text(xi + wd / 2, vc + 0.004, f"ECE={vc:.3f}\nAcc={va:.0f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#1e3a8a")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(x_labels_d, fontsize=6.6)
    ax_d.set_ylim(0, max(max(ece_unc_v, default=0.1), max(ece_cal_v, default=0.1)) + 0.055)
    ax_d.set_ylabel("Expected Calibration Error (10-Bin ECE, Lower is Better)")
    ax_d.set_title("d  Fig. S10i: A/B/C Confidence Tier ECE & Coverage on CPTAC 793 & decryptM", pad=6)
    ax_d.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.4)

    fig.suptitle("Supplementary Figures S9d & S10h,i: Training kNN Reference Baselines & 3-Seed Isotonic Confidence Calibration", fontsize=10.6, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_SUPP_S9d_S10hi_kNN_and_Calibration.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_SUPP_S9d_S10hi_kNN_and_Calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_SUPP_S9D_S10HI.tsv", sep="\t", index=False)


def render_s18i_s20fi() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_rtk = pd.read_csv(TBL_DIR / "TABLE_S18I_58_HUMAN_RTKS_PANCANCER_DECOUPLING.tsv", sep="\t")
    df_lib = pd.read_csv(TBL_DIR / "TABLE_S20F_BYPASS_LIBRARY_AGGREGATION_ROBUSTNESS.tsv", sep="\t")
    df_loco = pd.read_csv(TBL_DIR / "TABLE_S20F_LEAVE_ONE_COHORT_OUT_18.tsv", sep="\t")
    df_tki = pd.read_csv(TBL_DIR / "TABLE_S20I_MULTITKI_IC50_RATIO_DOSE_RESPONSE.tsv", sep="\t")
    df_reg = pd.read_csv(TBL_DIR / "TABLE_S20I_DOSE_META_REGRESSION_SUMMARY.tsv", sep="\t")

    fig = plt.figure(figsize=(16.6, 11.4), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.08], hspace=0.38, wspace=0.32)
    src_rows = []

    # -------------------------------------------------------------------------
    # Panel a: Fig. S18i — Pan-Cancer 58 Human RTKs Decoupling Screen in CPTAC Paired MS
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    obs = df_rtk[df_rtk["pct_unactivated_ms_among_high_mrna"].notna() & df_rtk["pearson_r_pred_vs_ms_phospho"].notna()].copy()
    role_col = {
        "Archetypal_Decoupled_Positive_Control": ("#dc2626", "Archetypal Decoupled PosCtrl (IGF1R)"),
        "Coupled_Amplification_Positive_Control": ("#0f766e", "Coupled Amplified PosCtrl (ERBB2, EGFR)"),
        "Pan_RTK_Screen": ("#2563eb", "MS-Quantified Human RTKs"),
    }
    for r_key, (col_r, lbl_r) in role_col.items():
        sub_r = obs[obs["role"] == r_key]
        if len(sub_r):
            sz = np.clip(sub_r["n_tumors_ms_observed"].to_numpy(float) / 14.0, 22, 115)
            ax_a.scatter(
                sub_r["pct_unactivated_ms_among_high_mrna"],
                sub_r["pearson_r_pred_vs_ms_phospho"],
                s=sz, color=col_r, alpha=0.80, edgecolors="#0f172a", linewidths=0.5, label=lbl_r,
            )
    ax_a.axhline(0.0, color="#64748b", lw=0.8, ls="--")
    ax_a.axvline(50.0, color="#94a3b8", lw=0.8, ls=":")

    highlight_rtks = {"IGF1R", "ERBB3", "ERBB2", "EGFR", "FGFR1", "FGFR2", "FGFR3", "KIT", "RET", "MERTK", "AXL", "KDR", "FLT1", "MET", "PDGFRA", "PDGFRB", "INSR", "NTRK2", "TEK"}
    for _, rr in obs.iterrows():
        sym = str(rr["rtk_symbol"])
        x_v = float(rr["pct_unactivated_ms_among_high_mrna"])
        y_v = float(rr["pearson_r_pred_vs_ms_phospho"])
        src_rows.append({"panel": "FigS18i_58RTK", "item": sym, "metric_1": x_v, "metric_2": y_v})
        if sym in highlight_rtks:
            ax_a.annotate(sym, (x_v, y_v), xytext=(3.5, 2.5), textcoords="offset points", fontsize=6.3, fontweight="bold" if sym in {"IGF1R", "ERBB3", "ERBB2", "EGFR", "FGFR2", "KIT", "RET", "AXL"} else "normal")

    n_undet = int((df_rtk["n_tumors_ms_observed"] < 25).sum())
    ax_a.set_xlabel("High-mRNA Tumors (z >= 0.5) with Low Measured MS Phospho (z < 0) [%]")
    ax_a.set_ylabel("Predicted vs Measured MS Receptor Phospho (Pearson r)")
    ax_a.set_title(f"a  Fig. S18i: Pan-Cancer 58 Human RTKs Decoupling Screen ({len(obs)} MS-Quantified, {n_undet} Low-Abundance)", pad=6)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.2)

    # -------------------------------------------------------------------------
    # Panel b: Fig. S20f (Left) — Substrate Library x Mean/Median Aggregation Robustness (18 Anti-VEGF Cohorts)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    lib_names = ["TK_Curated_Union", "PhosphoSitePlus", "SIGNOR", "OmniPath", "SIGNOR_OmniPath_Combined"]
    lib_disp = {
        "TK_Curated_Union": "TK Curated Union",
        "PhosphoSitePlus": "PhosphoSitePlus",
        "SIGNOR": "SIGNOR",
        "OmniPath": "OmniPath",
        "SIGNOR_OmniPath_Combined": "SIGNOR + OmniPath",
    }
    b_items = []
    for lnm in lib_names:
        for agg in ("mean", "median"):
            rp = df_lib[(df_lib["substrate_library"] == lnm) & (df_lib["summary_operator"] == agg) & (df_lib["readout_type"] == "Predicted_Substrate_Phospho")]
            if len(rp):
                r = rp.iloc[0]
                b_items.append((f"{lib_disp[lnm]} ({agg})", float(r["pooled_antivegf_hr"]), float(r["pooled_ci95_lo"]), float(r["pooled_ci95_hi"]), float(r["pooled_antivegf_p"]), "#1d4ed8" if agg == "mean" else "#3b82f6"))
    # Add Substrate-mRNA baseline & 7 Non-Anti-VEGF NegCtrl
    rm_main = df_lib[(df_lib["substrate_library"] == "PhosphoSitePlus") & (df_lib["summary_operator"] == "mean") & (df_lib["readout_type"] == "Substrate_mRNA_Pathway_Baseline")]
    if len(rm_main):
        r = rm_main.iloc[0]
        b_items.append(("Substrate-mRNA Baseline (PSP mean)", float(r["pooled_antivegf_hr"]), float(r["pooled_ci95_lo"]), float(r["pooled_ci95_hi"]), float(r["pooled_antivegf_p"]), "#64748b"))
    rp0 = df_lib[(df_lib["substrate_library"] == "TK_Curated_Union") & (df_lib["summary_operator"] == "mean") & (df_lib["readout_type"] == "Predicted_Substrate_Phospho")].iloc[0]
    if "negctrl_7cohorts_ci95_lo" not in rp0.index or "negctrl_7cohorts_ci95_hi" not in rp0.index:
        raise ValueError("Missing negctrl_7cohorts_ci95_lo/hi columns; re-run step1_compute_s9d_s10hi_s18i_s20fi.py to compute actual DerSimonian-Laird 95% CI.")
    b_items.append(("NegCtrl: 7 Non-Anti-VEGF Cohorts", float(rp0["negctrl_7cohorts_pooled_hr"]), float(rp0["negctrl_7cohorts_ci95_lo"]), float(rp0["negctrl_7cohorts_ci95_hi"]), float(rp0["negctrl_7cohorts_p"]), "#94a3b8"))

    b_items = b_items[::-1]
    yb = np.arange(len(b_items))
    ax_b.axvline(1.0, color="#dc2626", lw=0.9, ls="--")
    for yi, (lbl_b, hrv, clo, chi, pv_b, col_b) in enumerate(b_items):
        ax_b.errorbar(hrv, yi, xerr=[[hrv - clo], [chi - hrv]], fmt="o", color=col_b, ecolor=col_b, elinewidth=1.4, capsize=2.5, markersize=5.0)
        ax_b.text(chi + 0.015, yi, f"HR={hrv:.2f} (P={pv_b:.2g})", va="center", ha="left", fontsize=6.1)
        src_rows.append({"panel": "FigS20f_Libraries", "item": lbl_b, "metric_1": hrv, "metric_2": pv_b})

    k_loco_total = int(df_loco.iloc[0]["remaining_k"]) if "remaining_k" in df_loco.columns else max(len(df_loco) - 1, 0)
    n_loco_total = int(df_loco.iloc[0]["remaining_n_patients"]) if "remaining_n_patients" in df_loco.columns else 0
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[0] for x in b_items], fontsize=6.6)
    ax_b.set_xlim(0.88, max(x[3] for x in b_items) + 0.24)
    ax_b.set_xlabel(f"{k_loco_total}-Cohort Pooled Anti-VEGF Progression Hazard Ratio (95% CI)")
    ax_b.set_title("b  Fig. S20f (Left): Substrate Library & Mean/Median Aggregation Robustness", pad=6)

    # -------------------------------------------------------------------------
    # Panel c: Fig. S20f (Right) -- Leave-One-Cohort-Out (LOCO) Sensitivity Across All Anti-VEGF Cohorts
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    sub_loco = df_loco.iloc[::-1].reset_index(drop=True)
    yc = np.arange(len(sub_loco))
    ax_c.axvline(1.0, color="#dc2626", lw=0.9, ls="--")
    full_hr = float(df_loco.iloc[0]["pooled_hr"])
    ax_c.axvline(full_hr, color="#1d4ed8", lw=0.8, ls=":")
    for yi, rr in sub_loco.iterrows():
        is_all = str(rr["omitted_cohort"]).startswith("NONE")
        col_c = "#0f172a" if is_all else "#2563eb"
        hrv = float(rr["pooled_hr"])
        clo, chi = float(rr["ci95_lo"]), float(rr["ci95_hi"])
        ax_c.errorbar(hrv, yi, xerr=[[hrv - clo], [chi - hrv]], fmt="D" if is_all else "o", color=col_c, ecolor=col_c, elinewidth=1.2, capsize=2.0, markersize=4.5)
        src_rows.append({"panel": "FigS20f_LOCO18", "item": str(rr["omitted_cohort"]), "metric_1": hrv, "metric_2": float(rr["p_value"])})

    short_loco_lbls = []
    for s in sub_loco["omitted_cohort"].astype(str):
        if s.startswith("NONE"):
            short_loco_lbls.append(f"ALL {k_loco_total} COHORTS (n={n_loco_total:,})")
        else:
            short_loco_lbls.append("Omit " + s.split(" — ")[0].replace("EuroTARGET ", "").replace(" Okita", "").replace(" Del Rio", "").replace(" Urup", ""))
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(short_loco_lbls, fontsize=6.0)
    ax_c.set_xlim(0.95, float(sub_loco["ci95_hi"].max()) + 0.08)
    ax_c.set_xlabel("Pooled Random-Effects Hazard Ratio (95% CI) After Single-Cohort Omission")
    ax_c.set_title(f"c  Fig. S20f (Right): Leave-One-Cohort-Out Across {k_loco_total} Cohorts (HR {df_loco.iloc[1:]['pooled_hr'].min():.2f}-{df_loco.iloc[1:]['pooled_hr'].max():.2f})", pad=6)

    # -------------------------------------------------------------------------
    # Panel d: Fig. S20i — Multi-Target TKI Biochemical IC50_FGFR1 / IC50_KDR vs Survival HR & Cell-Line Resistance
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    ev_c = df_tki[df_tki["pred_bypass_survival_hr"].notna() & (df_tki["clinical_cohort"] != "TCGA Pan-Cancer — All Sorafenib Treated")].copy()
    x_rat = ev_c["log10_ic50_fgfr1_over_kdr"].to_numpy(float)
    y_hr = ev_c["pred_bypass_survival_hr"].to_numpy(float)
    y_lo = ev_c["pred_ci95_lo"].to_numpy(float)
    y_hi = ev_c["pred_ci95_hi"].to_numpy(float)

    ax_d.axhline(1.0, color="#64748b", lw=0.9, ls="--", label="Neutral Hazard (HR = 1.0)")
    ax_d.errorbar(
        x_rat, y_hr,
        yerr=[np.maximum(y_hr - y_lo, 0.0), np.minimum(y_hi - y_hr, 0.65)],
        fmt="o", color="#1d4ed8", ecolor="#93c5fd", elinewidth=1.3, capsize=2.5, markersize=6.0,
        label="Clinical TKI Arms Survival HR (95% CI)",
    )
    if len(x_rat) >= 3:
        w = 1.0 / np.maximum(ev_c["pred_se_log_hr"].to_numpy(float) ** 2, 1e-6)
        X_m = np.column_stack([np.ones_like(x_rat), x_rat])
        b_w = np.linalg.inv(X_m.T @ (w[:, None] * X_m)) @ (X_m.T @ (w * np.log(y_hr)))
        xs_line = np.linspace(float(x_rat.min()) - 0.25, float(x_rat.max()) + 0.35, 100)
        r_row = df_reg.iloc[0]
        ax_d.plot(xs_line, np.exp(b_w[0] + b_w[1] * xs_line), color="#1e3a8a", lw=1.8, label=f"WLS Dose Meta-Regression (WLS P={float(r_row['wls_p']):.3g}, r={float(r_row['pearson_r']):.2f})")

    for _, rr in ev_c.iterrows():
        tag_c = f"{rr['drug_name']} ({str(rr['clinical_cohort']).split(' — ')[0].split()[0]})"
        ax_d.annotate(tag_c, (float(rr["log10_ic50_fgfr1_over_kdr"]), float(rr["pred_bypass_survival_hr"])), xytext=(4, 3), textcoords="offset points", fontsize=6.0)
        src_rows.append({"panel": "FigS20i_ClinicalDose", "item": str(rr["clinical_cohort"]), "metric_1": float(rr["log10_ic50_fgfr1_over_kdr"]), "metric_2": float(rr["pred_bypass_survival_hr"])})

    # Twin axis showing PRISM Secondary resistance correlation across ALL 7 multi-target TKIs (incl. Regorafenib & Cabozantinib)
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    d_pr = df_tki.drop_duplicates("drug_name")
    d_pr = d_pr[d_pr["prism_bypass_resistance_spearman_rho"].notna()].sort_values("log10_ic50_fgfr1_over_kdr")
    if len(d_pr):
        ax_d2.plot(
            d_pr["log10_ic50_fgfr1_over_kdr"], d_pr["prism_bypass_resistance_spearman_rho"],
            marker="s", ls=":", lw=1.3, color="#ea580c", markersize=5.0, alpha=0.88,
            label="PRISM 7-TKI Cell-Line Resistance (Spearman rho)",
        )
        for _, rp_i in d_pr[d_pr["drug_name"].isin(["Regorafenib", "Cabozantinib"])].iterrows():
            ax_d2.annotate(
                f"{rp_i['drug_name']} (PRISM)",
                (float(rp_i["log10_ic50_fgfr1_over_kdr"]), float(rp_i["prism_bypass_resistance_spearman_rho"])),
                xytext=(-42, 6), textcoords="offset points", fontsize=5.9, color="#c2410c", fontweight="bold",
            )
    ax_d2.set_ylabel("PRISM Cell-Line Bypass Resistance (Spearman rho)", color="#c2410c", fontsize=7.3)
    ax_d2.tick_params(axis="y", colors="#c2410c", labelsize=6.8)

    ax_d.set_xlabel("Biochemical Selectivity Ratio: log10(IC50_FGFR1 / IC50_VEGFR2 [KDR])")
    ax_d.set_ylabel("Clinical Progression Hazard Ratio per 1 SD Bypass Score")
    ax_d.set_ylim(0.50, min(2.35, float(y_hr.max()) + 0.55))
    ax_d.set_title("d  Fig. S20i: Multi-Target TKI IC50_FGFR1/IC50_KDR Selectivity vs Bypass Resistance", pad=6)

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.0)

    fig.suptitle("Supplementary Figures S18i & S20f,i: 58-RTK Pan-Cancer Decoupling, 18-Cohort LOCO & Multi-TKI IC50 Selectivity", fontsize=10.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_SUPP_S18i_S20fi_58RTK_and_AntiVEGF_Robustness.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_SUPP_S18i_S20fi_58RTK_and_AntiVEGF_Robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_SUPP_S18I_S20FI.tsv", sep="\t", index=False)


def main() -> int:
    render_s9d_s10hi()
    render_s18i_s20fi()
    for p_tsv in sorted(TBL_DIR.glob("FIG_SOURCE_DATA_*.tsv")):
        assert not re.findall(r"K_direct|KDIR|P_pathway|ppath", p_tsv.read_text(encoding="utf-8")), f"Forbidden string in {p_tsv}"
    print("[Step 2] Rendered FIG_SUPP_S9d_S10hi_kNN_and_Calibration.{pdf,png} & FIG_SUPP_S18i_S20fi_58RTK_and_AntiVEGF_Robustness.{pdf,png} (0 K_direct/P_pathway)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
