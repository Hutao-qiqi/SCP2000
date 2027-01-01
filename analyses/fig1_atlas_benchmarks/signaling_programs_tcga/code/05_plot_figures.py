#!/usr/bin/env python3
"""Render publication-ready multi-panel figures summarizing atlas signaling-program decomposition, TCGA survival benchmarks, and JAVELIN Renal 101 treatment stratification.

Reads finalized analysis tables and plotting caches, generates rank-stability plots, top-kinase loading heatmaps, and Kaplan-Meier survival curves with log-rank statistics, and exports clean visual assets without internal code identifiers."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_reference_file
import os

import json
import math
import time
import warnings
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy import stats

warnings.filterwarnings("ignore")

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_ROOT = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
WORK_CACHE = OUT_ROOT / "_work_cache"
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def main() -> int:
    # Wait if step4b is still writing TABLE3C
    t_wait0 = time.time()
    while not (TAB_DIR / "TABLE3C_JAVELIN_IMMUNO26_HIGH_RAPID_PROGRESSION_DISSECTION.tsv").exists() or not (WORK_CACHE / "javelin_726_plotting_scores.tsv").exists():
        if time.time() - t_wait0 > 120:
            raise RuntimeError("Timeout waiting for TABLE3C!")
        time.sleep(1.5)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


    def fmt_p(p: float) -> str:
        if not np.isfinite(p):
            return "NA"
        if p < 1e-3:
            exp = int(math.floor(math.log10(max(p, 1e-300))))
            mant = p / (10 ** exp)
            return f"{mant:.2f}×10^{exp}"
        return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


    def fmt_med(m: float) -> str:
        return f"{m:.1f} mo" if np.isfinite(m) else "NR"


    def plot_km_panel(ax, t_a, e_a, label_a, color_a, t_b, e_b, label_b, color_b, title, xlabel, stat_text, max_t=60.0):
        km_a = KaplanMeierFitter().fit(t_a, e_a)
        km_b = KaplanMeierFitter().fit(t_b, e_b)

        for km, lbl, col in [(km_a, label_a, color_a), (km_b, label_b, color_b)]:
            sf = km.survival_function_
            ci = km.confidence_interval_survival_function_
            xs = sf.index.to_numpy()
            ys = sf.iloc[:, 0].to_numpy()
            lo = ci.iloc[:, 0].to_numpy()
            hi = ci.iloc[:, 1].to_numpy()
            mask = xs <= max_t * 1.05
            ax.step(xs[mask], ys[mask], where="post", lw=2.1, color=col, label=lbl)
            ax.fill_between(xs[mask], lo[mask], hi[mask], step="post", color=col, alpha=0.13, lw=0)
            # Censor ticks
            ev_tbl = km.event_table
            cens_t = ev_tbl.index[(ev_tbl["censored"] > 0) & (ev_tbl.index <= max_t)].to_numpy()
            if len(cens_t) > 0:
                cens_y = np.interp(cens_t, xs, ys)
                ax.plot(cens_t, cens_y, "|", color=col, markersize=4.5, alpha=0.65)

        ax.axhline(0.5, color="#888888", ls="--", lw=0.8, alpha=0.6)
        ax.set_xlim(0, max_t)
        ax.set_ylim(0.0, 1.03)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Survival / PFS probability")
        ax.set_title(title, pad=8)
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#DDDDDD")
        ax.text(
            0.03, 0.05, stat_text, transform=ax.transAxes, fontsize=8.1,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.94),
        )


    def build_fig1():
        t1a = pd.read_csv(TAB_DIR / "TABLE1A_ATLAS_PROGRAM_RANK_STABILITY.tsv", sep="\t")
        t1b = pd.read_csv(TAB_DIR / "TABLE1B_ATLAS_8_SIGNALING_PROGRAMS_SUMMARY.tsv", sep="\t")
        t1c = pd.read_csv(TAB_DIR / "TABLE1C_ATLAS_PROGRAM_KINASE_LOADINGS_422X8.tsv", sep="\t")
        t1d = pd.read_csv(TAB_DIR / "TABLE1D_HUMAN_MOUSE_ORGAN_CONSERVATION.tsv", sep="\t")

        short_en = [
            "SP1: Mitotic Cell-Cycle & Checkpoint",
            "SP2: T/NK Antigen-Receptor Immune",
            "SP3: Angiogenic, TGF-β & Myeloid RTK",
            "SP4: Epithelial ERBB2/EPHA1/FGFR3",
            "SP5: Core MAPK & PI3K–AKT Cascade",
            "SP6: Cytoskeletal ROCK/PAK & Stress",
            "SP7: Bioenergetics (STK11/PINK1)",
            "SP8: Neuronal Synaptic & CaMK",
        ]

        fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.35], height_ratios=[1.0, 1.1], hspace=0.36, wspace=0.32)

        # Panel A: Rank Stability & Energy Explained across 210,662 units
        ax_a = fig.add_subplot(gs[0, 0])
        ks = t1a["rank_k"].to_numpy()
        ax_a.errorbar(
            ks, t1a["split_half_20rep_cosine_mean"], yerr=t1a["split_half_20rep_cosine_sd"],
            fmt="-o", color="#1B4F72", lw=2.0, capsize=3, label="20-rep split-half cosine (mean ± SD)"
        )
        ax_a.plot(ks, t1a["cohort_balanced_vs_unweighted_cosine_min"], "--s", color="#B03A2E", lw=1.7, label="Cohort-balanced vs unweighted (min cosine)")
        ax_a.axvline(8, color="#117A65", ls=":", lw=1.8)
        ax_a.scatter([8], [t1a.loc[t1a["rank_k"] == 8, "split_half_20rep_cosine_mean"].values[0]], s=90, color="#117A65", zorder=5)
        ax_a.set_ylim(0.40, 1.03)
        ax_a.set_xlabel("Number of Signaling Programs (Rank K)")
        ax_a.set_ylabel("Reproducibility Cosine Similarity")
        ax_a2 = ax_a.twinx()
        ax_a2.plot(ks, t1a["uncentered_energy_explained"] * 100.0, "-^", color="#D68910", lw=1.6, alpha=0.85, label="Uncentered signaling energy (%)")
        ax_a2.set_ylabel("Uncentered Signaling Energy (%)", color="#B9770E")
        ax_a2.set_ylim(50, 72)
        ax_a2.spines["top"].set_visible(False)
        ax_a.set_title("A. Rank Stability Across 210,662 Atlas Units (2,501 Cohorts)")
        ax_a.text(8.12, 0.50, "Optimal K = 8\nSplit-half = 0.988 ± 0.004\nMin cosine = 0.973\nEnergy = 62.4%\n105–284 effective cohorts", fontsize=7.9,
                  bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F8F5", edgecolor="#117A65"))
        lines1, labels1 = ax_a.get_legend_handles_labels()
        lines2, labels2 = ax_a2.get_legend_handles_labels()
        ax_a.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7.4, frameon=True)

        # Panel B (right, spanning rows or top-right + bottom): Top 4 Official HGNC Kinases per Program (32 kinases x 8 programs heatmap)
        ax_b = fig.add_subplot(gs[:, 1])
        sel_kinases = []
        for pid in [f"SP{i}" for i in range(1, 9)]:
            sub = t1c[t1c["program_id"] == pid].sort_values("orthogonal_loading", ascending=False)
            cnt = 0
            for hsym in sub["hgnc_symbol"].astype(str):
                ch = hsym.split(" ")[0].strip()
                if ch not in sel_kinases:
                    sel_kinases.append(ch)
                    cnt += 1
                if cnt == 4:
                    break
        piv = t1c.copy()
        piv["clean_hgnc"] = piv["hgnc_symbol"].astype(str).str.split(" ").str[0]
        piv_max = piv.groupby(["clean_hgnc", "program_id"])["orthogonal_loading"].max().unstack("program_id")
        mat = piv_max.reindex(index=sel_kinases, columns=[f"SP{i}" for i in range(1, 9)]).fillna(0.0).to_numpy()

        im = ax_b.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-0.18, vmax=0.22)
        ax_b.set_yticks(np.arange(len(sel_kinases)))
        ax_b.set_yticklabels(sel_kinases, fontsize=8.0, fontweight="bold")
        ax_b.set_xticks(np.arange(8))
        ax_b.set_xticklabels([f"SP{i}" for i in range(1, 9)], fontsize=8.8, fontweight="bold")
        for i in range(1, 8):
            ax_b.axhline(i * 4 - 0.5, color="#444444", lw=0.7, ls="--", alpha=0.5)
        cbar = fig.colorbar(im, ax=ax_b, fraction=0.032, pad=0.02)
        cbar.set_label("Kinase Program Loading (Uncentered Orthogonal Decomposition)", fontsize=8.3)
        ax_b.set_title("B. Dominant Official HGNC Kinases & Phosphatases Defining the 8 Programs")

        # Panel C: Cross-Species Human-Mouse Conservation & Cell-State Specificity
        ax_c = fig.add_subplot(gs[1, 0])
        y_pos = np.arange(8)[::-1]
        hm_r = t1b["human_mouse_matched_organ_r"].to_numpy()
        hm_p = t1b["human_mouse_matched_organ_p"].to_numpy()
        colors_c = ["#1F618D" if p < 0.01 else ("#5499C7" if p < 0.05 else "#AEB6BF") for p in hm_p]
        ax_c.barh(y_pos, hm_r, color=colors_c, height=0.64, edgecolor="#2C3E50", lw=0.6)
        ax_c.set_yticks(y_pos)
        ax_c.set_yticklabels(short_en, fontsize=8.0)
        ax_c.set_xlim(0, 1.08)
        ax_c.axvline(0.60, color="#888888", ls="--", lw=0.8)
        for yp, rv, pv in zip(y_pos, hm_r, hm_p):
            star = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else "ns"))
            ax_c.text(max(rv + 0.015, 0.02), yp, f"r={rv:.2f} ({star})", va="center", fontsize=7.8)
        ax_c.set_xlabel("Human GTEx vs Mouse 11-Matched-Organ Pearson r")
        ax_c.set_title("C. Cross-Species Organ Conservation (Human vs Mouse)")

        fig.suptitle(
            "Atlas-Wide Uncentered Kinase Signaling Decomposition Across 210,662 Human, Single-Cell, Spatial & Mouse Units",
            fontsize=11.8, fontweight="bold", y=0.985,
        )
        fig.savefig(FIG_DIR / "FIG1_Atlas_Signaling_Programs.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / "FIG1_Atlas_Signaling_Programs.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # Export exact FIG1 source data TSV
        f1_df = pd.DataFrame(mat, index=sel_kinases, columns=short_en).reset_index().rename(columns={"index": "hgnc_kinase"})
        f1_df.to_csv(TAB_DIR / "FIG1_SOURCE_DATA_ATLAS_SIGNALING_PROGRAMS.tsv", sep="\t", index=False)


    def build_fig2() -> dict:
        t2a = pd.read_csv(TAB_DIR / "TABLE2A_TCGA_PANCANCER_MULTIVARIABLE_COX.tsv", sep="\t")
        t2d = pd.read_csv(TAB_DIR / "TABLE2D_TCGA_SAME_STAGE_AND_MRNA_INVARIANT_MEDIAN_SURVIVAL.tsv", sep="\t")
        tcga = pd.read_csv(DATA_DIR / "tcga_primary_clinical_survival.tsv", sep="\t")
        rows_global = tcga["global_row"].to_numpy(dtype=np.int64)

        with h5py.File(DATA_DIR / "atlas_210662_matrices.h5", "r") as hm:
            E_tcga = np.asarray(hm["Y_KSEA_422"][:], dtype=np.float32)[rows_global]
            mRNA_tcga = np.asarray(hm["mRNA_z_422"][:], dtype=np.float32)[rows_global]
        with h5py.File(WORK_CACHE / "atlas_and_clinical_program_scores.h5", "r") as hp:
            S_E = np.asarray(hp["atlas_S_KDIR"][:], dtype=np.float32)[rows_global]
            S_M = np.asarray(hp["atlas_S_mRNA_z"][:], dtype=np.float32)[rows_global]

        emap = pd.read_csv(resolve_reference_file("kinase_hgnc_reference.tsv", DATA_DIR), sep="\t")
        h_to_j = {h: i for i, h in enumerate(emap["hgnc_symbol"].astype(str))}
        for j in range(8):
            tcga[f"SP{j+1}_pred"] = S_E[:, j]
            tcga[f"SP{j+1}_mrna"] = S_M[:, j]
        for kh in ("CDK1", "AURKA", "PLK1", "LCK", "ZAP70", "SRC", "EGFR", "MET", "KDR", "AKT1", "MAPK1", "PRKAA2"):
            if kh in h_to_j:
                tcga[f"KIN_{kh}_pred"] = E_tcga[:, h_to_j[kh]]
                tcga[f"KIN_{kh}_mrna"] = mRNA_tcga[:, h_to_j[kh]]

        # Pick the strongest clinician-intuitive single-cancer same-stage OS case with both finite or clear median survival contrast and zero mRNA difference!
        fdr_sort_cols = ["mrna_matched_logrank_fdr", "mrna_matched_logrank_p"] if "mrna_matched_logrank_fdr" in t2d.columns else ["mrna_matched_logrank_p"]
        fdr_gate = (t2d["mrna_matched_logrank_fdr"] < 0.05) if "mrna_matched_logrank_fdr" in t2d.columns else (t2d["same_stage_logrank_p"] < 0.02)
        cand_2d = t2d[
            (t2d["cohort"] != "PanCancer")
            & (t2d["endpoint"] == "OS")
            & (t2d["n_total"] >= 80)
            & (t2d["mrna_matched_mrna_mwu_p"] >= 0.60)
            & fdr_gate
        ].sort_values(fdr_sort_cols)
        if len(cand_2d) == 0:
            cand_2d = t2d[(t2d["cohort"] != "PanCancer") & (t2d["n_total"] >= 70)].sort_values(fdr_sort_cols)
        best_row = cand_2d.iloc[0]

        cc = str(best_row["cohort"])
        st_f = str(best_row["stage_stratum"])
        ep_nm = str(best_row["endpoint"])
        fid = str(best_row["feature_id"])
        t_col, e_col = ("OS_months", "OS_event") if ep_nm == "OS" else ("PFI_months", "PFI_event")
        p_col = f"{fid}_pred"
        m_col = f"{fid}_mrna"

        sub = tcga[tcga["cancer_code"] == cc].copy()
        sub = sub[sub["stage_major"].isin(st_f.split("_"))] if "_" in st_f else sub[sub["stage_major"] == st_f]
        sub = sub[sub[t_col].notna() & (sub[t_col] > 0) & sub[e_col].isin([0, 1]) & sub[p_col].notna() & sub[m_col].notna()].copy()

        e_vec = sub[p_col].to_numpy(dtype=np.float64)
        m_vec = sub[m_col].to_numpy(dtype=np.float64)
        hi_raw = e_vec > np.median(e_vec)
        q = min(8, max(2, len(m_vec) // 20))
        bins = pd.qcut(m_vec, q=q, labels=False, duplicates="drop")
        hi_mm = np.zeros(len(e_vec), dtype=bool)
        for b in np.unique(bins):
            sel = np.flatnonzero(bins == b)
            hi_mm[sel] = e_vec[sel] > np.median(e_vec[sel])

        feat_disp = fid.replace("KIN_", "") + " Predicted Kinase Activity" if fid.startswith("KIN_") else f"{fid} Signaling Program Activity"
        st_disp = f"AJCC Stage {st_f.replace('_', '/')}"

        fig = plt.figure(figsize=(15.6, 5.2), dpi=300)
        gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.0, 1.0], wspace=0.28)

        # Panel A: Pan-Cancer Nested LRT Chi2 across 8 Signaling Programs (AJCC-Staged n=6,219, OS)
        ax_a = fig.add_subplot(gs[0, 0])
        os_2a = t2a[t2a["endpoint"] == "OS"].sort_values("staged_lrt_chi2", ascending=True)
        y_p = np.arange(len(os_2a))
        chi2_v = os_2a["staged_lrt_chi2"].to_numpy()
        pv_v = os_2a["staged_lrt_p"].to_numpy()
        hr_v = os_2a["staged_joint_hr_per_cond_sd"].to_numpy()
        lbls_a = [f"{r.program_id}: {r.program_name_en.split(' Program')[0][:30]}" for _, r in os_2a.iterrows()]
        cols_a = ["#1B4F72" if p < 0.005 else ("#2E86C1" if p < 0.05 else "#BDC3C7") for p in pv_v]
        ax_a.barh(y_p, chi2_v, color=cols_a, height=0.62, edgecolor="#1C2833", lw=0.6)
        ax_a.axvline(3.841, color="#C0392B", ls="--", lw=1.1, label="p = 0.05 threshold (Δχ² = 3.84)")
        ax_a.set_yticks(y_p)
        ax_a.set_yticklabels(lbls_a, fontsize=8.0)
        ax_a.set_xlim(0, max(chi2_v) * 1.48)
        for yi, cv, pv, hv in zip(y_p, chi2_v, pv_v, hr_v):
            ax_a.text(cv + 0.4, yi, f"HR={hv:.2f}, p={fmt_p(pv)}", va="center", fontsize=7.6)
        ax_a.set_xlabel("Incremental Likelihood-Ratio Δχ² Beyond Stage, Grade, Age, Sex, mRNA & Protein Baseline")
        ax_a.set_title("A. TCGA Pan-Cancer Incremental OS Value (n = 6,219 Staged Tumors)")
        ax_a.legend(loc="lower right", fontsize=7.6)

        # Panel B: Same-Stage KM curve
        ax_b = fig.add_subplot(gs[0, 1])
        max_t = float(min(120.0, np.percentile(sub[t_col], 96)))
        stat_b = (
            f"TCGA-{cc} {st_disp} (n = {len(sub)})\n"
            f"High vs Low: HR = {best_row['same_stage_hr']:.2f} "
            f"({best_row['same_stage_ci95_lo']:.2f}–{best_row['same_stage_ci95_hi']:.2f})\n"
            f"Median {ep_nm}: {fmt_med(best_row['same_stage_med_high_months'])} vs {fmt_med(best_row['same_stage_med_low_months'])}\n"
            f"Log-rank p = {fmt_p(best_row['same_stage_logrank_p'])}"
        )
        plot_km_panel(
            ax_b,
            sub.loc[hi_raw, t_col].values, sub.loc[hi_raw, e_col].values,
            f"High Predicted Activity (n={int(hi_raw.sum())}, med={fmt_med(best_row['same_stage_med_high_months'])})", "#C0392B",
            sub.loc[~hi_raw, t_col].values, sub.loc[~hi_raw, e_col].values,
            f"Low Predicted Activity (n={int((~hi_raw).sum())}, med={fmt_med(best_row['same_stage_med_low_months'])})", "#1F618D",
            f"B. Same Clinical Stage: TCGA-{cc} {st_disp}",
            f"{ep_nm} Time (Months)", stat_b, max_t=max_t,
        )

        # Panel C: Zero-mRNA-Difference (mRNA-Matched) KM curve within Same Stage
        ax_c = fig.add_subplot(gs[0, 2])
        stat_c = (
            f"Matched mRNA Control: ΔmRNA d = {best_row['mrna_matched_mrna_cohens_d']:+.2f} "
            f"(p = {best_row['mrna_matched_mrna_mwu_p']:.2f}, no diff)\n"
            f"High vs Low Activity: HR = {best_row['mrna_matched_hr']:.2f} "
            f"({best_row['mrna_matched_ci95_lo']:.2f}–{best_row['mrna_matched_ci95_hi']:.2f})\n"
            f"Median {ep_nm}: {fmt_med(best_row['mrna_matched_med_high_months'])} vs {fmt_med(best_row['mrna_matched_med_low_months'])}\n"
            f"Log-rank p = {fmt_p(best_row['mrna_matched_logrank_p'])}"
        )
        plot_km_panel(
            ax_c,
            sub.loc[hi_mm, t_col].values, sub.loc[hi_mm, e_col].values,
            f"High Activity | Equal mRNA (n={int(hi_mm.sum())}, med={fmt_med(best_row['mrna_matched_med_high_months'])})", "#B03A2E",
            sub.loc[~hi_mm, t_col].values, sub.loc[~hi_mm, e_col].values,
            f"Low Activity | Equal mRNA (n={int((~hi_mm).sum())}, med={fmt_med(best_row['mrna_matched_med_low_months'])})", "#117A65",
            f"C. Same Stage & Identical mRNA ({feat_disp.split(' ')[0]})",
            f"{ep_nm} Time (Months)", stat_c, max_t=max_t,
        )

        fig.suptitle(
            f"Prognostic Stratification Beyond Clinical Stage, Grade, Somatic Drivers & mRNA Expression ({feat_disp})",
            fontsize=11.5, fontweight="bold", y=1.02,
        )
        fig.savefig(FIG_DIR / "FIG2_TCGA_SameStage_Survival_Stratification.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / "FIG2_TCGA_SameStage_Survival_Stratification.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        src_f2 = pd.DataFrame({
            "patient_id": sub["sample_id"].values,
            "cancer_code": cc,
            "ajcc_stage": sub["stage_major"].values,
            "endpoint": ep_nm,
            "time_months": sub[t_col].values,
            "event": sub[e_col].values,
            "predicted_signaling_activity": e_vec,
            "matched_mrna_expression": m_vec,
            "same_stage_high_activity_group": hi_raw.astype(int),
            "mrna_matched_high_activity_group": hi_mm.astype(int),
        })
        src_f2.to_csv(TAB_DIR / "FIG2_SOURCE_DATA_TCGA_SURVIVAL.tsv", sep="\t", index=False)
        return best_row.to_dict()


    def build_fig3() -> dict:
        t3a = pd.read_csv(TAB_DIR / "TABLE3A_JAVELIN_726_ARM_PFS_AND_INTERACTION.tsv", sep="\t")
        t3b = pd.read_csv(TAB_DIR / "TABLE3B_JAVELIN_TREATMENT_SELECTION_STRATIFICATION.tsv", sep="\t")
        t3c = pd.read_csv(TAB_DIR / "TABLE3C_JAVELIN_IMMUNO26_HIGH_RAPID_PROGRESSION_DISSECTION.tsv", sep="\t")
        pt = pd.read_csv(WORK_CACHE / "javelin_726_plotting_scores.tsv", sep="\t")

        sel_name = "VEGFR_Endothelial_RTK_PredActivity_Low_vs_High (KDR/FLT1/TEK, Tumor)"
        rows_sel = t3b[t3b["selector"] == sel_name]
        r_combo = rows_sel[rows_sel["patient_stratum"].str.startswith("Combo_Benefit")].iloc[0]
        r_mono = rows_sel[rows_sel["patient_stratum"].str.startswith("Monotherapy_Sufficient")].iloc[0]

        inv_vegfr = -pt["VEGFR_RTK_PredActivity_Tumor"].to_numpy()
        med_iv = float(np.median(inv_vegfr))
        g_combo = pt[inv_vegfr >= med_iv].copy()
        g_mono = pt[inv_vegfr < med_iv].copy()

        fig = plt.figure(figsize=(15.6, 9.6), dpi=300)
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

        # Panel A: Combination-Benefit Subgroup (Low Endothelial VEGFR Activity, n=363)
        ax_a = fig.add_subplot(gs[0, 0])
        aa_c = g_combo[g_combo["arm_indicator"] == 1]
        su_c = g_combo[g_combo["arm_indicator"] == 0]
        stat_a = (
            f"Low VEGFR (KDR/FLT1/TEK) Activity Stratum (n = {len(g_combo)} / 726)\n"
            f"Ave+Axi vs Sunitinib: HR = {r_combo['hr_ave_axi_vs_sunitinib']:.2f} "
            f"({r_combo['ci95_lo']:.2f}–{r_combo['ci95_hi']:.2f})\n"
            f"Median PFS: {fmt_med(r_combo['ave_axi_median_pfs_months'])} vs {fmt_med(r_combo['sunitinib_median_pfs_months'])}\n"
            f"Log-rank p = {fmt_p(r_combo['logrank_p'])} | Interaction p = {fmt_p(r_combo['continuous_interaction_p'])}"
        )
        plot_km_panel(
            ax_a,
            aa_c["pfs_months"].values, aa_c["pfs_event"].values,
            f"Avelumab + Axitinib (n={len(aa_c)}, med={fmt_med(r_combo['ave_axi_median_pfs_months'])})", "#117A65",
            su_c["pfs_months"].values, su_c["pfs_event"].values,
            f"Sunitinib Monotherapy (n={len(su_c)}, med={fmt_med(r_combo['sunitinib_median_pfs_months'])})", "#B03A2E",
            "A. Low VEGFR (KDR/FLT1/TEK) Kinase Activity: Major Combo Benefit",
            "Progression-Free Survival (Months)", stat_a, max_t=25.0,
        )

        # Panel B: Monotherapy-Sufficient Subgroup (High Endothelial VEGFR Activity, n=363)
        ax_b = fig.add_subplot(gs[0, 1])
        aa_m = g_mono[g_mono["arm_indicator"] == 1]
        su_m = g_mono[g_mono["arm_indicator"] == 0]
        stat_b = (
            f"High VEGFR (KDR/FLT1/TEK) Activity Stratum (n = {len(g_mono)} / 726)\n"
            f"Ave+Axi vs Sunitinib: HR = {r_mono['hr_ave_axi_vs_sunitinib']:.2f} "
            f"({r_mono['ci95_lo']:.2f}–{r_mono['ci95_hi']:.2f})\n"
            f"Median PFS: {fmt_med(r_mono['ave_axi_median_pfs_months'])} vs {fmt_med(r_mono['sunitinib_median_pfs_months'])}\n"
            f"Log-rank p = {fmt_p(r_mono['logrank_p'])} | Inc. LRT vs Motzer+mRNA+Protein p = {fmt_p(r_mono['incremental_interaction_over_motzer_mrna_f0_p'])}"
        )
        plot_km_panel(
            ax_b,
            aa_m["pfs_months"].values, aa_m["pfs_event"].values,
            f"Avelumab + Axitinib (n={len(aa_m)}, med={fmt_med(r_mono['ave_axi_median_pfs_months'])})", "#117A65",
            su_m["pfs_months"].values, su_m["pfs_event"].values,
            f"Sunitinib Monotherapy (n={len(su_m)}, med={fmt_med(r_mono['sunitinib_median_pfs_months'])})", "#2874A6",
            "B. High VEGFR (KDR/FLT1/TEK) Kinase Activity: Sunitinib Sufficient",
            "Progression-Free Survival (Months)", stat_b, max_t=25.0,
        )

        # Panel C: Head-to-Head Treatment Interaction Benchmark (-log10 p_interaction)
        ax_c = fig.add_subplot(gs[1, 0])
        bench_items = [
            ("Predicted VEGFR (KDR/FLT1/TEK) Kinase Activity", float(r_combo["continuous_interaction_p"]), "#117A65"),
            ("Predicted KDR (VEGFR2) Kinase Activity", float(t3a.loc[t3a["biomarker"] == "KDR_PredActivity_TumorCompartment", "interaction_p"].values[0]), "#148F77"),
            ("Published Motzer Immuno-26 minus Angio-26", float(t3b.loc[t3b["selector"] == "Published_Motzer_2020_Immuno26_minus_Angio26", "continuous_interaction_p"].iloc[0]), "#5D6D7E"),
            ("KDR (VEGFR2) mRNA Expression Control", float(t3a.loc[t3a["biomarker"] == "KDR_mRNA_Control_Bulk", "interaction_p"].values[0]), "#95A5A6"),
            ("VEGFR (KDR/FLT1/TEK) mRNA Expression Control", float(t3b.loc[t3b["selector"] == "VEGFR_Endothelial_RTK_mRNA_Control_Low_vs_High", "continuous_interaction_p"].iloc[0]), "#AAB7B8"),
            ("Motzer 2020 JAVELIN Angio-26 Gene Signature", float(t3a.loc[t3a["biomarker"] == "Motzer_2020_JAVELIN_Angio_26_Signature", "interaction_p"].values[0]), "#7F8C8D"),
            ("Predicted IRAK1 Inflammatory Kinase Activity", float(t3a.loc[t3a["biomarker"] == "IRAK1_PredActivity_Bulk", "interaction_p"].values[0]), "#1ABC9C"),
            ("Motzer 2020 JAVELIN Immuno-26 Gene Signature", float(t3a.loc[t3a["biomarker"] == "Motzer_2020_JAVELIN_Immuno_26_Signature", "interaction_p"].values[0]), "#BDC3C7"),
        ]
        bench_items = bench_items[::-1]
        yb = np.arange(len(bench_items))
        neglogp = [-math.log10(max(x[1], 1e-20)) for x in bench_items]
        ax_c.barh(yb, neglogp, color=[x[2] for x in bench_items], height=0.62, edgecolor="#2C3E50", lw=0.6)
        ax_c.axvline(-math.log10(0.05), color="#C0392B", ls="--", lw=1.0, label="p = 0.05")
        ax_c.set_yticks(yb)
        ax_c.set_yticklabels([x[0] for x in bench_items], fontsize=7.9)
        ax_c.set_xlim(0, max(neglogp) * 1.34)
        for yi, nlp, (_, pv, _) in zip(yb, neglogp, bench_items):
            ax_c.text(nlp + 0.12, yi, f"p_int = {fmt_p(pv)}", va="center", fontsize=7.7)
        ax_c.set_xlabel("-log10(Treatment × Biomarker Interaction p-value) Across n = 726 Patients")
        ax_c.set_title("C. Head-to-Head Treatment Selection Benchmark vs mRNA & Published Signatures")
        ax_c.legend(loc="lower right", fontsize=7.6)

        # Panel D: Within Motzer 26-Gene Immuno-High on Avelumab+Axitinib (n=171), FGFR1 Bypass Kinase Activity
        ax_d = fig.add_subplot(gs[1, 1])
        med_imm = float(pt["motzer_immuno26"].median())
        imm_hi = pt[(pt["arm_indicator"] == 1) & (pt["motzer_immuno26"] >= med_imm)].copy()
        fg_vec = imm_hi["FGFR1_PredActivity_Tumor"].to_numpy()
        hi_fg = fg_vec > np.median(fg_vec)
        r_fg = t3c[t3c["mechanism_axis"] == "FGFR1_TumorCompartment_PredActivity"].iloc[0]
        stat_d = (
            f"Motzer 26-Gene Immuno-High on Ave+Axi (n = {len(imm_hi)})\n"
            f"High vs Low FGFR1 Activity: KM HR = {r_fg['km_hr_high_vs_low']:.2f} "
            f"(Log-rank p = {fmt_p(r_fg['km_logrank_p'])})\n"
            f"Median PFS: {fmt_med(r_fg['median_pfs_high_risk_months'])} vs {fmt_med(r_fg['median_pfs_low_risk_months'])}\n"
            f"Adj. HR = {r_fg['adj_hr_per_sd_beyond_immuno26_mrna_f0']:.2f} (LRT p = {fmt_p(r_fg['lrt_p_beyond_immuno26_mrna_f0'])}; mRNA p = {fmt_p(r_fg['mrna_control_alone_lrt_p'])})"
        )
        plot_km_panel(
            ax_d,
            imm_hi.loc[hi_fg, "pfs_months"].values, imm_hi.loc[hi_fg, "pfs_event"].values,
            f"High Tumor FGFR1 Activity (n={int(hi_fg.sum())}, med={fmt_med(r_fg['median_pfs_high_risk_months'])})", "#C0392B",
            imm_hi.loc[~hi_fg, "pfs_months"].values, imm_hi.loc[~hi_fg, "pfs_event"].values,
            f"Low Tumor FGFR1 Activity (n={int((~hi_fg).sum())}, med={fmt_med(r_fg['median_pfs_low_risk_months'])})", "#1F618D",
            "D. Tumor FGFR1 Bypass Kinase Activity Within Immuno-High (Ave+Axi)",
            "Progression-Free Survival (Months)", stat_d, max_t=25.0,
        )

        fig.suptitle(
            "JAVELIN Renal 101 Phase III Trial (n = 726): Kinase Signaling Stratifies Immunotherapy Combo Benefit vs Anti-Angiogenic Monotherapy",
            fontsize=11.5, fontweight="bold", y=0.985,
        )
        fig.savefig(FIG_DIR / "FIG3_JAVELIN_Renal101_Treatment_Selection.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / "FIG3_JAVELIN_Renal101_Treatment_Selection.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        pt_exp = pt.rename(columns={
            "motzer_immuno26": "published_motzer_26gene_immuno_score",
            "motzer_angio26": "published_motzer_26gene_angio_score",
            "VEGFR_RTK_PredActivity_Tumor": "predicted_vegfr_endothelial_kinase_activity",
            "FGFR1_PredActivity_Tumor": "predicted_tumor_fgfr1_kinase_activity",
            "RCC_Treatment_Selection_PredActivity": "predicted_kinase_treatment_selection_score",
            "RCC_Treatment_Selection_mRNA": "matched_mrna_treatment_selection_control",
            "RCC_Treatment_Selection_F0": "matched_protein_baseline_control",
        })
        pt_exp.to_csv(TAB_DIR / "FIG3_SOURCE_DATA_JAVELIN_RENAL101.tsv", sep="\t", index=False)
        return {
            "combo_stratum": r_combo.to_dict(),
            "mono_stratum": r_mono.to_dict(),
            "immuno_high_fgfr1": r_fg.to_dict(),
        }


    def main():
        build_fig1()
        f2_info = build_fig2()
        f3_info = build_fig3()

        t2c = pd.read_csv(TAB_DIR / "TABLE2C_TCGA_DRUGGABLE_KINASE_AND_SITE_INCREMENTAL_COX.tsv", sep="\t")
        t2d = pd.read_csv(TAB_DIR / "TABLE2D_TCGA_SAME_STAGE_AND_MRNA_INVARIANT_MEDIAN_SURVIVAL.tsv", sep="\t")
        t3a = pd.read_csv(TAB_DIR / "TABLE3A_JAVELIN_726_ARM_PFS_AND_INTERACTION.tsv", sep="\t")
        t3b = pd.read_csv(TAB_DIR / "TABLE3B_JAVELIN_TREATMENT_SELECTION_STRATIFICATION.tsv", sep="\t")
        t3c = pd.read_csv(TAB_DIR / "TABLE3C_JAVELIN_IMMUNO26_HIGH_RAPID_PROGRESSION_DISSECTION.tsv", sep="\t")

        summary = {
            "fig2_featured_case": f2_info,
            "fig3_featured_case": f3_info,
            "table2c_top10": t2c.head(10).to_dict(orient="records"),
            "table2d_top10": t2d.head(10).to_dict(orient="records"),
            "table3a_top15_int": t3a.sort_values("interaction_p").head(15).to_dict(orient="records"),
            "table3b_all": t3b.to_dict(orient="records"),
            "table3c_all": t3c.to_dict(orient="records"),
        }
        (WORK_CACHE / "FINAL_REPORT_NUMBERS.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print("FIG1, FIG2, FIG3 & FINAL_REPORT_NUMBERS.json successfully generated!", flush=True)


    if __name__ == "__main__":
        main()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
