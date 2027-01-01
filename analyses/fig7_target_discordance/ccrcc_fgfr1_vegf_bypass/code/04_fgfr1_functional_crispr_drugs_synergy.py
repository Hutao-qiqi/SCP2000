#!/usr/bin/env python3
"""Evaluate FGFR1 functional dependency, selective FGFR inhibitor sensitivity, and two-drug combination synergy in anti-VEGF TKI-resistant cancer cell lines. Using uncentered predicted FGFR1-minus-VEGFR substrate phosphorylation alongside kinase activity and transcript controls, this script computes Spearman correlations and AUROCs across DepMap CRISPR, PRISM/GDSC pharmacology, and DrugComb/ALMANAC synergy screens to validate causal FGFR1 bypass signaling."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_DIR = EXP_DIR / "tables"
FIG_DIR = EXP_DIR / "figures"

# Single locked Path 1 readout across ALL cohorts (zero per-cohort metric switching).
LOCKED_PATH1_COL = "ytot_fgfr1_minus_vegfr"
LOCKED_PATH1_LABEL = "Uncentered Predicted FGFR1 − VEGFR Substrate Phosphorylation (Locked Path 1)"

# Unified drug classification matching 02_step8 and 03_step9:
TCGA_NON_FGFR_ANTIVEGF_RE = (
    "bevacizumab|avastin|sunitinib|sutent|sorafenib|nexavar|"
    "axitinib|inlyta|cabozantinib|regorafenib|stivarga|vandetanib"
)
TCGA_FGFR_ACTIVE_RE = (
    "lenvatinib|lenvima|nintedanib|pazopanib|votrient|"
    "erdafitinib|pemigatinib|infigratinib|ponatinib"
)
PAZOPANIB_DRUG_CLASS = "FGFR1/3-active multi-target TKI (excluded from non-FGFR anti-VEGF)"


def assoc_metrics(x: np.ndarray, y: np.ndarray, n_boot: int = 400, seed: int = 20261130) -> Dict[str, object]:
    """Computes identical Spearman rho (95% CI, P) and top-half outcome AUROC on any (predictor x, outcome y) pair."""
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok].astype(np.float64), y[ok].astype(np.float64)
    n = int(len(xv))
    if n < 8 or np.std(xv) < 1e-10 or np.std(yv) < 1e-10:
        return {"n_lines": n, "spearman_rho": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "spearman_p": np.nan, "high_vs_low_auroc": np.nan, "mw_p": np.nan}
    rho, sp_p = stats.spearmanr(xv, yv)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, size=n)
        if np.std(xv[ii]) > 1e-10 and np.std(yv[ii]) > 1e-10:
            bs.append(stats.spearmanr(xv[ii], yv[ii])[0])
    lo, hi = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))) if bs else (float(rho), float(rho))
    y_bin = (yv >= np.median(yv)).astype(int)
    if 0 < y_bin.sum() < len(y_bin):
        auc = float(roc_auc_score(y_bin, xv))
        mw_p = float(stats.mannwhitneyu(xv[y_bin == 1], xv[y_bin == 0], alternative="two-sided").pvalue)
    else:
        auc, mw_p = np.nan, np.nan
    return {
        "n_lines": n,
        "spearman_rho": round(float(rho), 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "spearman_p": float(sp_p),
        "high_vs_low_auroc": round(auc, 4) if np.isfinite(auc) else np.nan,
        "mw_p": mw_p,
    }


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    with (DATA_DIR / "fgfr1_depmap_drugs_synergy_bundle.pkl").open("rb") as fh:
        bnd = pickle.load(fh)
    df = bnd["depmap"].copy()
    dc_agg = bnd["drugcomb_agg"].copy()
    gdsc_comb = bnd["gdsc_comb"].copy()
    alm_agg = bnd["nci_almanac_agg"].copy()

    sol_res = df[df["is_solid"] & df["res85"]].copy()
    rh_res = df[df["is_rcc_hcc"] & df["res85"]].copy()
    rh_all = df[df["is_rcc_hcc"] & (df["mean_tki_auc"].notna() | df["mean_tki_lfc"].notna())].copy()
    sol_all = df[df["is_solid"] & (df["mean_tki_auc"].notna() | df["mean_tki_lfc"].notna())].copy()

    # =========================================================================
    # 1. DEPMAP CRISPR KNOCKOUT SURVIVAL DEPENDENCY (-Chronos: higher = stronger lethality)
    # =========================================================================
    crispr_rows: List[Dict[str, object]] = []
    assert LOCKED_PATH1_COL in df.columns, f"Locked Path 1 column {LOCKED_PATH1_COL!r} missing"
    readout_defs = [
        ("Path1_Primary_Uncentered_Substrate_Phospho", LOCKED_PATH1_LABEL, LOCKED_PATH1_COL),
        ("Path2_Supplement_Kinase_Activity", "Uncentered Predicted FGFR1 − VEGFR Kinase Activity (Path 2 Supplement)", "et_fgfr1_minus_vegfr"),
    ]
    masked_col_candidates = [
        c for c in (
            "et_mrna_masked_fgfr1_minus_vegfr",
            "et_masked_fgfr1_minus_vegfr",
            "p_pathway_mrna_masked_fgfr1_minus_vegfr",
            "p_pathway_masked_fgfr1_minus_vegfr",
            "k_masked_fgfr1_minus_vegfr",
            "masked_et_fgfr1_minus_vegfr",
        )
        if c in df.columns and c != "et_fgfr1_minus_vegfr"
    ]
    if not masked_col_candidates:
        masked_col_candidates = [
            c for c in df.columns
            if "mask" in str(c).lower() and "fgfr" in str(c).lower() and c != "et_fgfr1_minus_vegfr"
        ]
    if masked_col_candidates:
        readout_defs.append((
            "Path2_Supplement_mRNA_Masked_Kinase",
            "Uncentered mRNA-Masked FGFR1 − VEGFR Kinase Activity (Path 2 Supplement)",
            masked_col_candidates[0],
        ))
    else:
        print(
            "[WARNING] No distinct mRNA-masked FGFR1 − VEGFR kinase column found in bundle; "
            "skipping Path2_Supplement_mRNA_Masked_Kinase instead of duplicating et_fgfr1_minus_vegfr.",
            flush=True,
        )
    readout_defs.append((
        "Transcript_Control_mRNA_Diff",
        "Abundance Control: FGFR1 − VEGFR mRNA Difference",
        "mrna_fgfr1_minus_vegfr",
    ))
    for pop_lbl, sub_df in [
        ("Axitinib/Sorafenib/Sunitinib-Resistant Solid Tumor Lines", sol_res),
        ("Axitinib/Sorafenib/Sunitinib-Resistant RCC & HCC Lines", rh_res),
        ("All TKI-Screened RCC & HCC Lines", rh_all),
    ]:
        for r_role, r_lbl, r_col in readout_defs:
            xv = sub_df[r_col].to_numpy(np.float64)
            for tgt_role, gene in [
                ("Positive_Target_FGFR1", "FGFR1"),
                ("Positive_Target_FRS2", "FRS2"),
                ("Negative_Control_Target_KDR", "KDR"),
                ("Negative_Control_Target_FLT1", "FLT1"),
            ]:
                dep_v = -sub_df[f"crispr_{gene}"].to_numpy(np.float64)
                st = assoc_metrics(xv, dep_v)
                crispr_rows.append({
                    "cell_population": pop_lbl,
                    "readout_role": r_role,
                    "readout_label": r_lbl,
                    "readout_column": r_col,
                    "target_role": tgt_role,
                    "crispr_gene": gene,
                    **st,
                    "source_url": "https://depmap.org/portal/",
                })
    df_crispr = pd.DataFrame(crispr_rows)
    df_crispr.to_csv(TBL_DIR / "TABLE7A_FGFR1_DEPMAP_CRISPR_DEPENDENCY.tsv", sep="\t", index=False)

    # =========================================================================
    # 2. SELECTIVE FGFR INHIBITOR SENSITIVITY (Erdafitinib, Pemigatinib, Infigratinib/BGJ398)
    #    & Selective Advantage Over Pure Anti-VEGF TKIs vs Negative Controls
    # =========================================================================
    drug_rows: List[Dict[str, object]] = []

    # A. Direct FGFRi therapeutic advantage over Axitinib across TKI-screened solid & RCC/HCC lines
    for d_name, d_screen, f_col, a_col, url in [
        ("Erdafitinib (Selective Pan-FGFR1-4i)", "PRISM 24Q2 Advantage vs Axitinib", "p24_Erdafitinib_lfc", "p24_Axitinib_lfc", "https://depmap.org/portal/prism/"),
        ("Pemigatinib (Selective FGFR1-3i)", "PRISM 24Q2 Advantage vs Axitinib", "p24_Pemigatinib_lfc", "p24_Axitinib_lfc", "https://depmap.org/portal/prism/"),
        ("Infigratinib / BGJ398 (Selective FGFR1-3i)", "PRISM 24Q2 Advantage vs Axitinib", "p24_Infigratinib_lfc", "p24_Axitinib_lfc", "https://depmap.org/portal/prism/"),
        ("AZD4547 (Selective FGFR1-3i)", "GDSC2 Advantage vs Axitinib", "g2p_DPC-000027", "g2p_DPC-000366", "https://www.cancerrxgene.org/"),
        ("PD173074 (Selective Pan-FGFRi)", "GDSC2 Advantage vs Axitinib", "g2p_DPC-004948", "g2p_DPC-000366", "https://www.cancerrxgene.org/"),
        # Negative controls: pure VEGFR TKIs without FGFR activity (Sorafenib / Sunitinib vs Axitinib)
        ("Negative Control: Sunitinib (Non-FGFR VEGFR-TKI)", "PRISM 24Q2 vs Axitinib", "p24_Sunitinib_lfc", "p24_Axitinib_lfc", "https://depmap.org/portal/prism/"),
        ("Negative Control: Sorafenib (Non-FGFR Multi-TKI)", "GDSC2 vs Axitinib", "g2p_DPC-000083", "g2p_DPC-000366", "https://www.cancerrxgene.org/"),
    ]:
        adv_y = (sol_all[a_col] - sol_all[f_col]).to_numpy(np.float64)
        for r_role, r_lbl, r_col in [
            ("Path1_Primary_Uncentered_Substrate_Phospho", LOCKED_PATH1_LABEL, LOCKED_PATH1_COL),
            ("Path2_Supplement_Kinase_Activity", "Uncentered Predicted FGFR1 − VEGFR Kinase Activity (Path 2 Supplement)", "et_fgfr1_minus_vegfr"),
            ("Transcript_Control_mRNA_Diff", "Abundance Control: FGFR1 − VEGFR mRNA Difference", "mrna_fgfr1_minus_vegfr"),
        ]:
            st = assoc_metrics(sol_all[r_col].to_numpy(np.float64), adv_y)
            drug_rows.append({
                "cell_population": "Solid Tumor Cell Lines (Anti-VEGF Screened)",
                "evaluation_mode": d_screen,
                "drug_role": "Negative_Control_NonFGFR_TKI" if "Negative Control" in d_name else "Positive_Target_Selective_FGFRi",
                "drug_name": d_name,
                "readout_role": r_role,
                "readout_label": r_lbl,
                "readout_column": r_col,
                **st,
                "source_url": url,
            })

    # B. Single-agent sensitivity strictly within Axitinib/Sorafenib/Sunitinib-Resistant Solid & RCC+HCC lines
    for pop_lbl, sub_df in [
        ("Axitinib/Sorafenib/Sunitinib-Resistant Solid Tumor Lines", sol_res),
        ("RCC & HCC Cell Lines (Kidney + Liver)", rh_all),
    ]:
        for d_role, d_name, d_col, url in [
            ("Positive_Target_Selective_FGFRi", "Erdafitinib (PRISM 24Q2)", "p24_Erdafitinib_lfc", "https://depmap.org/portal/prism/"),
            ("Positive_Target_Selective_FGFRi", "Pemigatinib (PRISM 24Q2)", "p24_Pemigatinib_lfc", "https://depmap.org/portal/prism/"),
            ("Positive_Target_Selective_FGFRi", "Infigratinib / BGJ398 (PRISM 24Q2)", "p24_Infigratinib_lfc", "https://depmap.org/portal/prism/"),
            ("Positive_Target_Selective_FGFRi", "AZD4547 (GDSC2)", "g2p_DPC-000027", "https://www.cancerrxgene.org/"),
            ("Positive_Target_Selective_FGFRi", "PD173074 (GDSC2)", "g2p_DPC-004948", "https://www.cancerrxgene.org/"),
            ("Negative_Control_NonFGFR_TKI", "Negative Control: Axitinib Monotherapy", "p24_Axitinib_lfc", "https://depmap.org/portal/prism/"),
            ("Negative_Control_NonFGFR_TKI", "Negative Control: Sunitinib Monotherapy", "p24_Sunitinib_lfc", "https://depmap.org/portal/prism/"),
        ]:
            sens_y = -sub_df[d_col].to_numpy(np.float64)
            for r_role, r_lbl, r_col in [
                ("Path1_Primary_Uncentered_Substrate_Phospho", LOCKED_PATH1_LABEL, LOCKED_PATH1_COL),
                ("Path2_Supplement_Kinase_Activity", "Uncentered Predicted FGFR1 − VEGFR Kinase Activity (Path 2 Supplement)", "et_fgfr1_minus_vegfr"),
                ("Transcript_Control_mRNA_Diff", "Abundance Control: FGFR1 − VEGFR mRNA Difference", "mrna_fgfr1_minus_vegfr"),
            ]:
                st = assoc_metrics(sub_df[r_col].to_numpy(np.float64), sens_y)
                drug_rows.append({
                    "cell_population": pop_lbl,
                    "evaluation_mode": "Monotherapy Killing (-LFC)",
                    "drug_role": d_role,
                    "drug_name": d_name,
                    "readout_role": r_role,
                    "readout_label": r_lbl,
                    "readout_column": r_col,
                    **st,
                    "source_url": url,
                })

    df_drugs = pd.DataFrame(drug_rows)
    df_drugs.to_csv(TBL_DIR / "TABLE7B_FGFR1_SELECTIVE_INHIBITOR_SENSITIVITY.tsv", sep="\t", index=False)

    # =========================================================================
    # 3. TWO-DRUG COMBINATION SYNERGY (DrugComb v1.4, GDSC Combinations, NCI ALMANAC)
    #    Bliss & Loewe Synergy + Matched Positive & Negative Controls
    # =========================================================================
    syn_rows: List[Dict[str, object]] = []

    # A. DrugComb v1.4 (Harmonized NCI ALMANAC + Oncology Screens): Axitinib/Sorafenib/Sunitinib + FGFR1/3-active Pazopanib vs NegCtrl Vandetanib/Paclitaxel
    dc_m = dc_agg.merge(sol_res, on="clean_cell", how="inner")
    for part_role, part_nm, desc_nm in [
        ("Positive_Combo_AntiVEGF_Plus_FGFR_Active", "PAZOPANIB HYDROCHLORIDE", "Axitinib/Sorafenib/Sunitinib + FGFR1/3-Active Pazopanib"),
        ("Positive_Combo_AntiVEGF_Plus_FRS2_SRC_FGFR", "DASATINIB", "Axitinib/Sorafenib/Sunitinib + FRS2/SRC/FGFRi Dasatinib"),
        ("Negative_Control_Combo_Pure_VEGFR_EGFR", "VANDETANIB", "Negative Control: Axitinib/Sorafenib/Sunitinib + Non-FGFR Vandetanib"),
        ("Negative_Control_Combo_Cytotoxic_Taxane", "PACLITAXEL", "Negative Control: Axitinib/Sorafenib/Sunitinib + Paclitaxel"),
    ]:
        sub_p = dc_m[dc_m["partner"] == part_nm].copy()
        sub_rcc = sub_p[sub_p["lineage"] == "Kidney"]
        partner_cls = (
            PAZOPANIB_DRUG_CLASS if "PAZOPANIB" in part_nm else (
                "FRS2/SRC/FGFR multi-kinase inhibitor" if "DASATINIB" in part_nm else (
                    "Non-FGFR VEGFR/EGFR TKI (included in non-FGFR anti-VEGF)" if "VANDETANIB" in part_nm else "Cytotoxic taxane"
                )
            )
        )
        for metric_nm, m_col in [("Bliss Synergy Score", "synergy_bliss"), ("Loewe Synergy Score", "synergy_loewe")]:
            for r_role, r_lbl, r_col in [
                ("Path1_Primary_Uncentered_Substrate_Phospho", LOCKED_PATH1_LABEL, LOCKED_PATH1_COL),
                ("Path2_Supplement_Kinase_Activity", "Uncentered Predicted FGFR1 − VEGFR Kinase Activity (Path 2 Supplement)", "et_fgfr1_minus_vegfr"),
                ("Transcript_Control_mRNA_Diff", "Abundance Control: FGFR1 − VEGFR mRNA Difference", "mrna_fgfr1_minus_vegfr"),
            ]:
                st = assoc_metrics(sub_p[r_col].to_numpy(np.float64), sub_p[m_col].to_numpy(np.float64))
                syn_rows.append({
                    "synergy_database": "DrugComb v1.4 / NCI ALMANAC (TKI-Resistant Solid & RCC)",
                    "combination_role": part_role,
                    "combination_regimen": desc_nm,
                    "partner_drug_class_unified": partner_cls,
                    "synergy_metric": metric_nm,
                    "readout_role": r_role,
                    "readout_label": r_lbl,
                    "readout_column": r_col,
                    "mean_synergy_all": round(float(sub_p[m_col].mean()), 3),
                    "mean_synergy_rcc": round(float(sub_rcc[m_col].mean()), 3) if len(sub_rcc) else np.nan,
                    **st,
                    "source_url": "https://zenodo.org/records/11102665",
                })

    # B. GDSC Combinations (Jaaks et al., Nature 2022): Axitinib + Selective Pan-FGFRi PD173074 vs Negative Control Axitinib + Cisplatin
    gc_ax_pd = gdsc_comb[(gdsc_comb["ANCHOR_NAME"] == "Axitinib") & (gdsc_comb["LIBRARY_NAME"] == "PD173074")].groupby("SIDM", as_index=False)[["SYNERGY_DELTA_AUC", "SYNERGY_DELTA_EMAX"]].mean().merge(sol_all, left_on="SIDM", right_on="SangerModelID")
    gc_ax_cis = gdsc_comb[(gdsc_comb["ANCHOR_NAME"] == "Axitinib") & (gdsc_comb["LIBRARY_NAME"] == "Cisplatin")].groupby("SIDM", as_index=False)[["SYNERGY_DELTA_AUC", "SYNERGY_DELTA_EMAX"]].mean().merge(sol_all, left_on="SIDM", right_on="SangerModelID")
    for c_role, c_nm, gc_df in [
        ("Positive_Combo_AntiVEGF_Plus_PanFGFRi", "Axitinib + Selective Pan-FGFR1-3i PD173074", gc_ax_pd),
        ("Negative_Control_Combo_Cytotoxic_Platinum", "Negative Control: Axitinib + Cisplatin", gc_ax_cis),
    ]:
        partner_cls_g = "Selective pan-FGFR1-3 inhibitor" if "PD173074" in c_nm else "Cytotoxic platinum"
        for r_role, r_lbl, r_col in [
            ("Path1_Primary_Uncentered_Substrate_Phospho", LOCKED_PATH1_LABEL, LOCKED_PATH1_COL),
            ("Transcript_Control_mRNA_Diff", "Abundance Control: FGFR1 − VEGFR mRNA Difference", "mrna_fgfr1_minus_vegfr"),
        ]:
            st = assoc_metrics(gc_df[r_col].to_numpy(np.float64), gc_df["SYNERGY_DELTA_AUC"].to_numpy(np.float64))
            syn_rows.append({
                "synergy_database": "GDSC Combinations (Jaaks et al., Nature 2022)",
                "combination_role": c_role,
                "combination_regimen": c_nm,
                "partner_drug_class_unified": partner_cls_g,
                "synergy_metric": "Bliss Excess ΔAUC",
                "readout_role": r_role,
                "readout_label": r_lbl,
                "readout_column": r_col,
                "mean_synergy_all": round(float(gc_df["SYNERGY_DELTA_AUC"].mean()), 4),
                "mean_synergy_rcc": np.nan,
                **st,
                "source_url": "https://www.nature.com/articles/s41586-022-04437-2",
            })

    df_syn = pd.DataFrame(syn_rows)
    df_syn.to_csv(TBL_DIR / "TABLE7C_FGFR1_COMBINATION_SYNERGY_BLISS_LOEWE.tsv", sep="\t", index=False)

    # =========================================================================
    # Render Publication Figure FIG_S7HJ_FGFR1_FUNCTIONAL_CRISPR_DRUGS_SYNERGY
    # =========================================================================
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(16.0, 9.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.35)

    # Panel A: DepMap CRISPR Dependency (FGFR1 & FRS2 vs Negative Controls KDR & FLT1 in 620 TKI-Resistant Solid Lines)
    axA = fig.add_subplot(gs[0, 0])
    sub_cr_p1 = df_crispr[(df_crispr["cell_population"].str.startswith("Axitinib/Sorafenib/Sunitinib-Resistant Solid")) & (df_crispr["readout_role"] == "Path1_Primary_Uncentered_Substrate_Phospho")].set_index("crispr_gene")
    sub_cr_p2 = df_crispr[(df_crispr["cell_population"].str.startswith("Axitinib/Sorafenib/Sunitinib-Resistant Solid")) & (df_crispr["readout_role"] == "Path2_Supplement_Kinase_Activity")].set_index("crispr_gene")
    genes_a = ["FGFR1", "FRS2", "KDR", "FLT1"]
    xa = np.arange(4)
    wa = 0.34
    vp1 = [float(sub_cr_p1.loc[g, "spearman_rho"]) for g in genes_a]
    vp2 = [float(sub_cr_p2.loc[g, "spearman_rho"]) for g in genes_a]
    pp1 = [float(sub_cr_p1.loc[g, "spearman_p"]) for g in genes_a]
    axA.bar(xa - wa / 2, vp1, width=wa, color=["#C0392B", "#C0392B", "#7F8C8D", "#7F8C8D"], edgecolor="#111111", lw=0.6, label="Path 1: Predicted FGFR1 − VEGFR Substrate Phospho")
    axA.bar(xa + wa / 2, vp2, width=wa, color=["#1B4F72", "#1B4F72", "#BDC3C7", "#BDC3C7"], edgecolor="#111111", lw=0.6, label="Path 2 (Supp): Predicted FGFR1 − VEGFR Kinase Activity")
    axA.axhline(0.0, color="#333333", lw=0.9)
    for xi, (v1, p1_v, v2) in enumerate(zip(vp1, pp1, vp2)):
        axA.text(xi - wa / 2, max(v1, 0.0) + 0.012, f"{v1:+.2f}\n(P={p1_v:.2g})", ha="center", fontsize=7.0, fontweight="bold" if p1_v < 0.05 else "normal")
        axA.text(xi + wa / 2, max(v2, 0.0) + 0.012, f"{v2:+.2f}", ha="center", fontsize=7.0, color="#1B4F72")
    axA.set_xticks(xa)
    axA.set_xticklabels(["FGFR1\n(Bypass Target)", "FRS2\n(Bypass Adaptor)", "KDR / VEGFR2\n(Neg Ctrl)", "FLT1 / VEGFR1\n(Neg Ctrl)"], fontsize=7.8)
    axA.set_ylim(-0.14, 0.44)
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)
    axA.set_ylabel("Spearman rho with CRISPR Knockout Lethality (-Chronos)", fontweight="bold")
    axA.set_title("a  DepMap CRISPR Dependency in TKI-Resistant Solid Tumor Lines", loc="left", fontweight="bold")
    axA.legend(loc="upper right", fontsize=7.0, frameon=True)

    # Panel B: Selective FGFR Inhibitor Advantage Over Axitinib (Erdafitinib, Pemigatinib, Infigratinib, AZD4547, PD173074 vs Non-FGFR Controls)
    axB = fig.add_subplot(gs[0, 1])
    sub_adv = df_drugs[df_drugs["cell_population"] == "Solid Tumor Cell Lines (Anti-VEGF Screened)"]
    d_order = [
        "Erdafitinib (Selective Pan-FGFR1-4i)",
        "Pemigatinib (Selective FGFR1-3i)",
        "Infigratinib / BGJ398 (Selective FGFR1-3i)",
        "AZD4547 (Selective FGFR1-3i)",
        "PD173074 (Selective Pan-FGFRi)",
        "Negative Control: Sunitinib (Non-FGFR VEGFR-TKI)",
        "Negative Control: Sorafenib (Non-FGFR Multi-TKI)",
    ]
    d_short = ["Erdafitinib > Axitinib", "Pemigatinib > Axitinib", "Infigratinib > Axitinib", "AZD4547 > Axitinib", "PD173074 > Axitinib", "Neg Ctrl: Sunitinib", "Neg Ctrl: Sorafenib"]
    yb = np.arange(len(d_order))
    hb = 0.34
    bp_v, bm_v, bp_p = [], [], []
    for dn in d_order:
        rp = sub_adv[(sub_adv["drug_name"] == dn) & (sub_adv["readout_role"] == "Path1_Primary_Uncentered_Substrate_Phospho")].iloc[0]
        rm = sub_adv[(sub_adv["drug_name"] == dn) & (sub_adv["readout_role"] == "Transcript_Control_mRNA_Diff")].iloc[0]
        bp_v.append(float(rp["spearman_rho"])); bp_p.append(float(rp["spearman_p"]))
        bm_v.append(float(rm["spearman_rho"]))
    axB.barh(yb - hb / 2, bp_v, height=hb, color="#C0392B", edgecolor="#111111", lw=0.6, label="Predicted FGFR1 − VEGFR Substrate Phospho")
    axB.barh(yb + hb / 2, bm_v, height=hb, color="#7F8C8D", edgecolor="#111111", lw=0.6, label="Abundance Ctrl: FGFR1 − VEGFR mRNA")
    axB.axvline(0.0, color="#333333", lw=0.9)
    for idx_i, (vv, pv) in enumerate(zip(bp_v, bp_p)):
        axB.text(max(vv, 0.0) + 0.008, idx_i - hb / 2, f"{vv:+.2f} (P={pv:.2g})", va="center", fontsize=7.1, fontweight="bold" if pv < 0.05 and vv > 0 else "normal")
    axB.set_yticks(yb)
    axB.set_yticklabels(d_short, fontsize=7.6)
    axB.invert_yaxis()
    axB.set_xlim(-0.18, 0.34)
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)
    axB.set_xlabel("Spearman rho with Selective Drug Advantage Over Axitinib", fontweight="bold")
    axB.set_title("b  Selective FGFR Inhibitor Sensitivity vs mRNA & Non-FGFR Controls", loc="left", fontweight="bold")
    axB.legend(loc="lower right", fontsize=7.0, frameon=True)

    # Panel C: RCC & HCC Single-Agent FGFRi Killing vs Non-FGFR TKI Controls
    axC = fig.add_subplot(gs[1, 0])
    sub_rh = df_drugs[(df_drugs["cell_population"] == "RCC & HCC Cell Lines (Kidney + Liver)") & (df_drugs["readout_role"] == "Path1_Primary_Uncentered_Substrate_Phospho")]
    sub_rh_m = df_drugs[(df_drugs["cell_population"] == "RCC & HCC Cell Lines (Kidney + Liver)") & (df_drugs["readout_role"] == "Transcript_Control_mRNA_Diff")].set_index("drug_name")
    yc = np.arange(len(sub_rh))
    hc = 0.34
    vp_rh = sub_rh["spearman_rho"].to_numpy(float)
    pp_rh = sub_rh["spearman_p"].to_numpy(float)
    vm_rh = [float(sub_rh_m.loc[dn, "spearman_rho"]) for dn in sub_rh["drug_name"]]
    axC.barh(yc - hc / 2, vp_rh, height=hc, color="#1B4F72", edgecolor="#111111", lw=0.6, label="Predicted FGFR1 − VEGFR Substrate Phospho")
    axC.barh(yc + hc / 2, vm_rh, height=hc, color="#95A5A6", edgecolor="#111111", lw=0.6, label="Abundance Ctrl: FGFR1 − VEGFR mRNA")
    axC.axvline(0.0, color="#333333", lw=0.9)
    for idx_i, (vv, pv) in enumerate(zip(vp_rh, pp_rh)):
        off = 0.012 if vv >= 0 else -0.012
        ha_k = "left" if vv >= 0 else "right"
        axC.text(vv + off, idx_i - hc / 2, f"{vv:+.2f} (P={pv:.2g})", va="center", ha=ha_k, fontsize=7.1, fontweight="bold" if pv < 0.05 and vv > 0 else "normal")
    axC.set_yticks(yc)
    axC.set_yticklabels([x.replace("Negative Control: ", "Neg Ctrl: ") for x in sub_rh["drug_name"]], fontsize=7.4)
    axC.invert_yaxis()
    axC.set_xlim(-0.42, 0.72)
    axC.spines["top"].set_visible(False); axC.spines["right"].set_visible(False)
    axC.set_xlabel("Spearman rho with Monotherapy Sensitivity in RCC & HCC Lines", fontweight="bold")
    axC.set_title("c  Selective FGFRi Sensitivity in Renal (RCC) & Liver (HCC) Cancer Lines", loc="left", fontweight="bold")
    axC.legend(loc="lower right", fontsize=7.0, frameon=True)

    # Panel D: Two-Drug Combination Synergy (DrugComb v1.4 / NCI ALMANAC Bliss & GDSC Combinations ΔAUC)
    axD = fig.add_subplot(gs[1, 1])
    syn_specs = [
        ("Anti-VEGF + FGFR1/3-Active Pazopanib\n(DrugComb Bliss, n={n} TKI-Res)", "DrugComb v1.4 / NCI ALMANAC (TKI-Resistant Solid & RCC)", "Axitinib/Sorafenib/Sunitinib + FGFR1/3-Active Pazopanib", "Bliss Synergy Score"),
        ("Axitinib + Pan-FGFRi PD173074\n(GDSC Comb Bliss ΔAUC, n={n})", "GDSC Combinations (Jaaks et al., Nature 2022)", "Axitinib + Selective Pan-FGFR1-3i PD173074", "Bliss Excess ΔAUC"),
        ("Neg Ctrl: Anti-VEGF + Non-FGFR Vandetanib\n(DrugComb Bliss, n={n} TKI-Res)", "DrugComb v1.4 / NCI ALMANAC (TKI-Resistant Solid & RCC)", "Negative Control: Axitinib/Sorafenib/Sunitinib + Non-FGFR Vandetanib", "Bliss Synergy Score"),
        ("Neg Ctrl: Axitinib + Cisplatin\n(GDSC Comb Bliss ΔAUC, n={n})", "GDSC Combinations (Jaaks et al., Nature 2022)", "Negative Control: Axitinib + Cisplatin", "Bliss Excess ΔAUC"),
    ]
    yd = np.arange(len(syn_specs))
    hd = 0.34
    sp_v, sm_v, sp_p, syn_lbls = [], [], [], []
    for lbl_tmpl, db_k, reg_k, met_k in syn_specs:
        rp = df_syn[(df_syn["synergy_database"] == db_k) & (df_syn["combination_regimen"] == reg_k) & (df_syn["synergy_metric"] == met_k) & (df_syn["readout_role"] == "Path1_Primary_Uncentered_Substrate_Phospho")].iloc[0]
        rm = df_syn[(df_syn["synergy_database"] == db_k) & (df_syn["combination_regimen"] == reg_k) & (df_syn["synergy_metric"] == met_k) & (df_syn["readout_role"] == "Transcript_Control_mRNA_Diff")].iloc[0]
        sp_v.append(float(rp["spearman_rho"])); sp_p.append(float(rp["spearman_p"]))
        sm_v.append(float(rm["spearman_rho"]))
        syn_lbls.append(lbl_tmpl.format(n=int(rp["n_lines"])))
    axD.barh(yd - hd / 2, sp_v, height=hd, color="#117A65", edgecolor="#111111", lw=0.6, label="Predicted FGFR1 − VEGFR Substrate Phospho")
    axD.barh(yd + hd / 2, sm_v, height=hd, color="#7F8C8D", edgecolor="#111111", lw=0.6, label="Abundance Ctrl: FGFR1 − VEGFR mRNA")
    axD.axvline(0.0, color="#333333", lw=0.9)
    for idx_i, (vv, pv) in enumerate(zip(sp_v, sp_p)):
        off = 0.012 if vv >= 0 else -0.012
        ha_k = "left" if vv >= 0 else "right"
        axD.text(vv + off, idx_i - hd / 2, f"{vv:+.2f} (P={pv:.2g})", va="center", ha=ha_k, fontsize=7.2, fontweight="bold" if pv < 0.05 and vv > 0 else "normal")
    axD.set_yticks(yd)
    axD.set_yticklabels(syn_lbls, fontsize=7.4)
    axD.invert_yaxis()
    axD.set_xlim(-0.56, 0.42)
    axD.spines["top"].set_visible(False); axD.spines["right"].set_visible(False)
    axD.set_xlabel("Spearman rho with Two-Drug Synergy Score (Bliss)", fontweight="bold")
    axD.set_title("d  Anti-VEGF + FGFRi Combination Synergy vs mRNA & Non-FGFR Controls", loc="left", fontweight="bold")
    axD.legend(loc="lower left", fontsize=7.0, frameon=True)

    out_pdf = FIG_DIR / "FIG_S7HJ_FGFR1_FUNCTIONAL_CRISPR_DRUGS_SYNERGY.pdf"
    out_png = FIG_DIR / "FIG_S7HJ_FGFR1_FUNCTIONAL_CRISPR_DRUGS_SYNERGY.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Step 04 Saved] {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
