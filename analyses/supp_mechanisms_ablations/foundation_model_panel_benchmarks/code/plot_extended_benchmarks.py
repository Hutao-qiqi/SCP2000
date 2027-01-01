#!/usr/bin/env python3
"""Render a four-panel summary figure synthesizing extended benchmark evaluations of the frozen model: cross-mechanism target retrieval versus RNA foundation models, off-chip phosphosite prediction from commercial gene panels, primary mutant tumor-to-drug reversal matching, and dose-response comparisons. Reading precomputed benchmark tables, this script produces standardized visual comparisons of phosphosite-aware inference against transcriptomic and pathway baselines."""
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

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

WS = _scp2000_raw_cohorts_root()
PKG = Path(os.environ.get("REPRO_OUT_DIR", str(WS / "experiments/bulk/29_foundation_model_and_panel_benchmarks")))
_EXP_TBL = Path(__file__).resolve().parents[1] / "expected" / "tables"
FIG = PKG / "figures"

def _resolve_tbl(fname: str) -> Path:
    for cand in (PKG / "tables" / fname, _EXP_TBL / fname, Path(os.environ.get("REPRO_DATA_DIR", "")).parent / "expected/tables" / fname, WS / "experiments/bulk/29_foundation_model_and_panel_benchmarks/tables" / fname):
        if cand.is_file():
            return cand
    return PKG / "tables" / fname


def clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
    })

    fig = plt.figure(figsize=(15.5, 10.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28)

    # Panel A: Exp 1 Foundation Models Benchmark
    ax_a = fig.add_subplot(gs[0, 0])
    clean_ax(ax_a)
    df1 = pd.read_csv(_resolve_tbl("EXP1_FOUNDATION_MODELS_CROSS_MECHANISM_BENCHMARK.tsv"), sep="\t")
    pick_a = [
        ("SCP2000_091c6ea2_Main", "SCP2000 (Frozen 091c6ea2)", "#1F5AA6"),
        ("scGPT-PanCancer_MeanPool (Official Frozen", "scGPT-PanCancer (MeanPool)", "#7B8D9E"),
        ("scGPT-PanCancer_CLS (Official Frozen", "scGPT-PanCancer (CLS)", "#8F9FAE"),
        ("scGPT-Human_MeanPool (Official Frozen", "scGPT-Human (MeanPool)", "#8F9FAE"),
        ("scGPT-Human_CLS (Official Frozen", "scGPT-Human (CLS)", "#9AA8B6"),
        ("Geneformer-V2-104M_CLcancer_MeanPool (Official Frozen", "Geneformer-V2-104M Cancer", "#7EA172"),
        ("Geneformer-V2-104M_MeanPool (Official Frozen", "Geneformer-V2-104M", "#8DAE82"),
        ("Geneformer-V1-10M_MeanPool (Official Frozen", "Geneformer-V1-10M", "#9FBC95"),
        ("scVI_NB_VAE_128D", "scVI (NB-VAE, 128D)", "#C08B5C"),
        ("ZCA_Whitened_Transcriptome_CMap", "ZCA-Whitened mRNA", "#B8B8B8"),
        ("mRNA_PCA_152", "mRNA PCA-152", "#C4C4C4"),
        ("Classic_Transcriptome_CMap", "Raw mRNA (7,816 Genes)", "#D65F5F"),
    ]
    lbls_a, vals_a, cols_a = [], [], []
    for pref, disp, col in pick_a:
        m = df1[df1["representation"].str.startswith(pref)]
        if len(m):
            lbls_a.append(disp)
            vals_a.append(float(m["kinase_drugs_best_similarity_AUROC"].iloc[0]))
            cols_a.append(col)
    y_pos = np.arange(len(lbls_a))[::-1]
    ax_a.barh(y_pos, vals_a, height=0.66, color=cols_a, edgecolor="#222222", linewidth=0.6)
    ax_a.axvline(0.50, color="#666666", linestyle="--", linewidth=0.8)
    for yp, v in zip(y_pos, vals_a):
        ax_a.text(v + 0.008, yp, f"{v:.3f}", va="center", ha="left", fontsize=7.8)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(lbls_a, fontsize=7.9)
    ax_a.set_xlim(0.35, max(vals_a) + 0.09)
    ax_a.set_xlabel("Cross-Mechanism Target Retrieval Best-Metric Median AUROC (n = 34 Kinase Drugs)")
    ax_a.set_title("A. Chemical-to-Genetic Target Alignment vs Frozen RNA Foundation Models", fontweight="bold")

    # Panel B: Exp 2 Off-Chip Commercial Gene Panels
    ax_b = fig.add_subplot(gs[0, 1])
    clean_ax(ax_b)
    df2 = pd.read_csv(_resolve_tbl("EXP2A_COMMERCIAL_PANELS_OFFCHIP_SITES_VAL793.tsv"), sep="\t")
    off2 = df2[df2["site_stratum"].str.startswith("Off_Chip")].copy()
    p_labels = [
        f"L1000\n(978 genes;\n{int(r['n_evaluated_sites']):,} off-chip)" if "L1000" in r["panel_code"]
        else f"NanoString\n(766 genes;\n{int(r['n_evaluated_sites']):,} off-chip)" if "NanoString" in r["panel_code"]
        else f"Xenium Tumor\n(471 genes;\n{int(r['n_evaluated_sites']):,} off-chip)" if "480" in r["panel_code"]
        else f"Xenium 377\n(376 genes;\n{int(r['n_evaluated_sites']):,} off-chip)"
        for _, r in off2.iterrows()
    ]
    xb = np.arange(len(off2))
    w = 0.25
    v2_r = off2["SCP2000_PPCA_global_r"].to_numpy()
    f0_r = off2["PPCA_Imputed_F0_global_r"].to_numpy()
    imp_m = off2["PPCA_Imputed_Parent_mRNA_global_r"].to_numpy()
    ret_pct = off2["pct_full_global_r_retained"].to_numpy()
    ax_b.bar(xb - w, v2_r, width=w, color="#1F5AA6", edgecolor="#222222", linewidth=0.6, label="SCP2000 (Off-Chip Sites)")
    ax_b.bar(xb, f0_r, width=w, color="#8A9BA8", edgecolor="#222222", linewidth=0.6, label="Imputed Parent Protein F0")
    ax_b.bar(xb + w, imp_m, width=w, color="#D65F5F", edgecolor="#222222", linewidth=0.6, label="Imputed Parent mRNA")
    full_rows = df2[df2["panel_code"].astype(str).str.contains("Full", case=False, na=False)]
    if len(full_rows) > 0:
        full_ref_r = float(full_rows["SCP2000_PPCA_global_r"].iloc[0])
    else:
        full_ref_r = float(np.nanmedian(v2_r / np.maximum(ret_pct / 100.0, 1e-6)))
    ax_b.axhline(full_ref_r, color="#1F5AA6", linestyle="--", linewidth=0.85, label=f"Full 19,938-Gene Reference ({full_ref_r:.3f})")
    for xi, vr, rp in zip(xb, v2_r, ret_pct):
        ax_b.text(xi - w, vr + 0.008, f"{rp:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1F5AA6")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(p_labels, fontsize=7.7)
    ax_b.set_ylim(0.0, 0.52)
    ax_b.set_ylabel("Median Pearson r vs Measured MS (CPTAC VAL_793)")
    ax_b.set_title("B. Blind Prediction of Unmeasured Off-Chip Phosphosites", fontweight="bold")
    ax_b.legend(loc="upper right", frameon=False, fontsize=7.4)

    # Panel C: Exp 3 Patient Mutant Tumor -> Cell-Line Kinase Drug Reversal
    ax_c = fig.add_subplot(gs[1, 0])
    clean_ax(ax_c)
    exp3b_path = _resolve_tbl("EXP3B_ONCOKB_DSHARED_STOICHIOMETRY_GEO85.tsv")
    if exp3b_path.is_file():
        df3b = pd.read_csv(exp3b_path, sep="\t")
    else:
        exp3_sum_path = _resolve_tbl("EXP3_PATIENT_MUTANT_TO_DRUG_CMAP_SUMMARY.tsv")
        if not exp3_sum_path.is_file():
            raise FileNotFoundError(
                f"Neither {exp3b_path} nor {exp3_sum_path} exists; run exp3_patient_mutant_tumor_to_drug_cmap.py first."
            )
        df3_all = pd.read_csv(exp3_sum_path, sep="\t")
        sub_geo = df3_all[
            df3_all["drug_library"].astype(str).str.contains("GEO_85", na=False)
            & df3_all["benchmark_block"].astype(str).str.startswith("TCGA_Primary_Mutant_Tumors")
        ].copy()
        if len(sub_geo) == 0:
            sub_geo = df3_all[df3_all["drug_library"].astype(str).str.contains("GEO_85", na=False)].copy()
        derive_specs = [
            ("SCP2000_091c6ea2_Dshared_KSEA", ["SCP2000_091c6ea2_Dshared", "SCP2000_091c6ea2_33101_Sites_Dshared", "SCP2000_091c6ea2_VirtualPhospho_Combo"]),
            ("Kinase_Own_mRNA_422_Reversal", ["Kinase_Own_mRNA"]),
            ("Classic_Transcriptomic_CMap_19938Genes_ZCA", ["Classic_Transcriptomic_CMap_19938Genes_ZCA", "Classic_Transcriptomic_CMap"]),
            ("PROGENy_14_Pathway_Footprint_Reversal", ["PROGENy_14_Pathway_Footprint_Reversal", "PROGENy_14"]),
            ("SCP2000_091c6ea2_Ytotal_KSEA", ["SCP2000_091c6ea2_Ytotal", "SCP2000_091c6ea2_152Kinase_Substrate_KSEA", "SCP2000_091c6ea2_33101_Sites_Ytotal"]),
            ("Predicted_Parent_Protein_F0_KSEA", ["Predicted_Parent_Protein_F0_KSEA", "Predicted_Parent_Protein_F0"]),
        ]
        derived_rows = []
        for canon_nm, prefixes in derive_specs:
            hit = None
            for pref in prefixes:
                m = sub_geo[sub_geo["method"].astype(str).str.startswith(pref)]
                if len(m) > 0:
                    hit = m.iloc[0].to_dict()
                    hit["method"] = canon_nm
                    break
            if hit is not None:
                derived_rows.append(hit)
        df3b = pd.DataFrame(derived_rows)
        df3b.to_csv(exp3b_path, sep="\t", index=False)
        print(f"[INFO] Auto-derived {exp3b_path.name} ({len(df3b)} rows) from {exp3_sum_path.name}.")
    lbls_c = [
        "SCP2000 Stoichiometry\n(D_shared KSEA)",
        "Kinase Own mRNA\nReversal",
        "Classic 19,938-Gene\nmRNA CMap (ZCA)",
        "PROGENy-14\nPathway Reversal",
        "SCP2000 Total\n(Y_total KSEA)",
        "Predicted Parent\nProtein F0 KSEA",
    ]
    map_c = {
        "SCP2000_091c6ea2_Dshared": 0,
        "Kinase_Own_mRNA": 1,
        "Classic_Transcriptomic_CMap": 2,
        "PROGENy_14": 3,
        "SCP2000_091c6ea2_Ytotal": 4,
        "Predicted_Parent_Protein_F0": 5,
    }
    med_c = np.zeros(6)
    top5_c = np.zeros(6)
    for _, r in df3b.iterrows():
        for k_pref, idx_c in map_c.items():
            if str(r["method"]).startswith(k_pref):
                med_c[idx_c] = float(r["median_AUROC"])
                top5_c[idx_c] = float(r["top5_hit_rate_pct"])
    cols_c = ["#1F5AA6", "#D65F5F", "#E08B58", "#7EA172", "#6C8EBF", "#9E9E9E"]
    yc = np.arange(len(lbls_c))[::-1]
    ax_c.barh(yc, med_c, height=0.60, color=cols_c, edgecolor="#222222", linewidth=0.6)
    ax_c.axvline(0.50, color="#666666", linestyle="--", linewidth=0.8)
    for yp, mv, t5 in zip(yc, med_c, top5_c):
        ax_c.text(mv + 0.004, yp, f"{mv:.3f} (Top-5: {t5:.0f}%)", va="center", ha="left", fontsize=7.7)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(lbls_c, fontsize=7.9)
    ax_c.set_xlim(0.45, 0.68)
    ax_c.set_xlabel("Zero-Shot Pathway Drug Reversal Median AUROC (GEO 85 Contrasts)")
    ax_c.set_title("C. Primary Mutant Tumor-to-Drug Reversal (F0-Free Stoichiometry)", fontweight="bold")

    # Panel D: Exp 4 1D Single-Target Dose-Curve Unfolding vs Wet-Lab decryptM MS
    ax_d = fig.add_subplot(gs[1, 1])
    clean_ax(ax_d)
    df_traj = pd.read_csv(_resolve_tbl("EXP4_1D_DOSE_CURVE_TRAJECTORIES.tsv"), sep="\t")
    df_dec = pd.read_csv(_resolve_tbl("EXP4_DECRYPTM_10DOSE_WETLAB_MS_CURVES.tsv"), sep="\t")

    df_per_drug = pd.read_csv(_resolve_tbl("EXP4_1D_DOSE_CURVE_PER_DRUG.tsv"), sep="\t")
    tier1_matches = df_per_drug[
        df_per_drug["decryptm_match_tier"].astype(str).str.startswith("Tier1")
        & df_per_drug["decryptm_reference_drug"].isin(df_dec["decryptm_key"].unique())
    ].copy()
    if len(tier1_matches) == 0:
        raise ValueError("No Tier-1 exact same-molecule match between dose trajectories and decryptM curves; refusing cross-drug overlay.")
    tier1_matches = tier1_matches.sort_values("n_concentrations_with_dmso", ascending=False)
    sel = tier1_matches.iloc[0]
    sel_ds = str(sel["dataset"])
    sel_drug = str(sel["drug_name"])
    sel_dec_key = str(sel["decryptm_reference_drug"])

    sub_drug = df_traj[(df_traj["dataset"] == sel_ds) & (df_traj["drug_name"] == sel_drug)].sort_values("dose_nM")
    sub_ms = df_dec[df_dec["decryptm_key"] == sel_dec_key].sort_values("dose_nM")

    x_tah = np.log10(sub_drug["dose_nM"].to_numpy() + 1.0)
    x_ms = np.log10(sub_ms["dose_nM"].to_numpy() + 1.0)

    # Symmetric unit-max normalization across all three curves (no arbitrary amplitude rescaling)
    v2_1d = sub_drug["SCP2000_1D_target_phospho_Dshared_KSEA"].to_numpy()
    mr_1d = sub_drug["Target_Own_1D_mRNA_delta"].to_numpy()
    ms_1d = sub_ms["wetlab_MS_target_log2FC"].to_numpy()

    v2_norm = v2_1d / max(np.max(np.abs(v2_1d)), 1e-6)
    mr_norm = mr_1d / max(np.max(np.abs(mr_1d)), 1e-6)
    ms_norm = ms_1d / max(np.max(np.abs(ms_1d)), 1e-6)

    r_match = float(sel["pearson_r_vs_decryptM_MS_curve_SCP2000"])
    r_lbl = f"r = {r_match:.3f}" if np.isfinite(r_match) else "r = n/a"

    ax_d.axhline(0.0, color="#888888", linestyle=":", linewidth=0.8)
    ax_d.plot(x_ms, ms_norm, "-o", color="#111111", linewidth=1.8, markersize=4.2, label=f"Wet-Lab decryptM 10-Dose MS ({sel_dec_key})")
    ax_d.plot(x_tah, v2_norm, "-s", color="#1F5AA6", linewidth=2.1, markersize=5.5, label=f"SCP2000 1D Virtual Phospho ({sel_drug}, {r_lbl})")
    ax_d.plot(x_tah, mr_norm, "--^", color="#D65F5F", linewidth=1.8, markersize=5.5, label=f"Target Own 1D mRNA ({sel_drug})")

    ax_d.set_xticks([0.0, 1.0, 2.0, 3.0, 4.0])
    ax_d.set_xticklabels(["0\n(DMSO)", "10", "100", "1,000", "10,000"])
    ax_d.set_xlabel("Drug Concentration (nM, log10 scale)")
    ax_d.set_ylabel("Normalized 1D Target Response (Relative to DMSO)")
    ax_d.set_ylim(-1.18, 1.18)
    sp3 = df_per_drug[df_per_drug["dataset"].astype(str).str.contains("sci-Plex3|sciPlex3", case=False, na=False)] if "dataset" in df_per_drug.columns else df_per_drug
    if len(sp3) == 0:
        sp3 = df_per_drug
    n_sp3 = len(sp3)
    rho_scp_col = (
        "dose_inhibition_spearman_SCP2000_Dshared"
        if "dose_inhibition_spearman_SCP2000_Dshared" in sp3.columns
        else next((c for c in sp3.columns if "spearman" in c.lower() and "scp" in c.lower()), None)
    )
    rho_mrna_col = (
        "dose_inhibition_spearman_Target_Own_mRNA"
        if "dose_inhibition_spearman_Target_Own_mRNA" in sp3.columns
        else next((c for c in sp3.columns if "spearman" in c.lower() and "mrna" in c.lower()), None)
    )
    hd_scp_col = "high_dose_SCP2000_target_phospho_KSEA" if "high_dose_SCP2000_target_phospho_KSEA" in sp3.columns else None
    hd_mrna_col = "high_dose_target_mRNA_delta" if "high_dose_target_mRNA_delta" in sp3.columns else None
    if rho_scp_col and rho_mrna_col and hd_scp_col and hd_mrna_col:
        r_scp = pd.to_numeric(sp3[rho_scp_col], errors="coerce").dropna()
        r_mrna = pd.to_numeric(sp3[rho_mrna_col], errors="coerce").dropna()
        hd_scp = pd.to_numeric(sp3[hd_scp_col], errors="coerce").dropna()
        hd_mrna = pd.to_numeric(sp3[hd_mrna_col], errors="coerce").dropna()
        pct_scp = float((hd_scp < 0).mean() * 100.0) if len(hd_scp) else float("nan")
        med_scp = float(r_scp.median()) if len(r_scp) else float("nan")
        pct_mrna = float((hd_mrna < 0).mean() * 100.0) if len(hd_mrna) else float("nan")
        med_mrna = float(r_mrna.median()) if len(r_mrna) else float("nan")
        try:
            from scipy.stats import wilcoxon as _wilcoxon
            both_df = sp3[[rho_scp_col, rho_mrna_col]].apply(pd.to_numeric, errors="coerce").dropna()
            p_val = float(_wilcoxon(both_df[rho_scp_col], both_df[rho_mrna_col]).pvalue) if len(both_df) >= 5 else float("nan")
        except Exception:
            p_val = float("nan")
        p_str = f", P = {p_val:.4g}" if np.isfinite(p_val) else ""
        summary_txt = (
            f"{n_sp3} K562 Kinase Drugs (sci-Plex3 4-Dose):\n"
            f"- SCP2000 1D Target Inhibited: {pct_scp:.1f}% (med rho = {med_scp:+.3f})\n"
            f"- Target Own 1D mRNA Down: {pct_mrna:.1f}% (med rho = {med_mrna:+.3f}{p_str})"
        )
    else:
        summary_txt = f"{n_sp3} Kinase Drugs (EXP4_1D_DOSE_CURVE_PER_DRUG.tsv)"
    ax_d.text(
        0.03, 0.24,
        summary_txt,
        transform=ax_d.transAxes, fontsize=7.4, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F6F8FA", edgecolor="#CCCCCC"),
    )
    ax_d.set_title("D. 1D Single-Target Dose-Curve Unfolding vs Wet-Lab decryptM MS", fontweight="bold")
    ax_d.legend(loc="upper right", frameon=False, fontsize=7.4)

    fig.savefig(FIG / "FIG_29_foundation_model_and_panel_benchmarks.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG / "FIG_29_foundation_model_and_panel_benchmarks.png", bbox_inches="tight", dpi=240)
    print("Saved FIG_29_foundation_model_and_panel_benchmarks.{pdf,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
