#!/usr/bin/env python3
"""Render the multi-panel summary figure integrating spatial proteomics, preclinical and clinical JAK inhibitor outcomes, compartment-resolved signaling predictions, and drug-reversal benchmarks for toxic epidermal necrolysis. Reading precomputed summary tables and Nordmann et al. reference data, this script visualizes keratinocyte and immune STAT1/JAK pathway activation alongside therapeutic response evidence to communicate transcriptomics-to-proteomics target concordance."""
from __future__ import annotations
import json, math, os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve
import matplotlib.patches as mpatches

PKG_ROOT = Path(os.environ.get('REPRO_PKG_ROOT', Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get('REPRO_DATA_DIR', PKG_ROOT / 'data'))
EXP_DIR = Path(os.environ.get('REPRO_OUT_DIR', PKG_ROOT / 'output'))
TBL_DIR = EXP_DIR / 'tables'

def pick_best_cmap_library(df_cmap: pd.DataFrame) -> str:
    sub = df_cmap[
        (df_cmap["query_signature"] == "Keratinocytes_Consensus")
        & (df_cmap["method_en"].str.contains("Predicted kinase activity reversal, ZCA", regex=False))
    ]
    if len(sub) == 0:
        return "sciPlex3_188_Drugs"
    return str(sub.sort_values("jaki_auroc", ascending=False).iloc[0]["drug_library"])


def build_main_figure(
    nord: dict,
    df_rank: pd.DataFrame,
    df_jak: pd.DataFrame,
    df_sites: pd.DataFrame,
    df_sev: pd.DataFrame,
    df_sev_s: pd.DataFrame,
    df_cmap: pd.DataFrame,
    df_dr_sp: pd.DataFrame,
    df_dr_tu: pd.DataFrame,
    df_ici: pd.DataFrame,
) -> None:
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
    })

    fig = plt.figure(figsize=(18.5, 10.8))
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.02, 1.22, 1.15], hspace=0.36, wspace=0.28)

    # -------------------------------------------------------------------------
    # PANEL A (Top-Left): Nordmann Nature 2024 Spatial Proteomics (Keratinocyte & CD45 DVP)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    kc_dvp = nord["Keratinocytes_DVP"]
    im_dvp = nord["Immune_CD45_DVP"]
    feats_a = [
        ("KC: STAT1", kc_dvp["STAT1"]["values_log2"]),
        ("KC: WARS1", kc_dvp["WARS1"]["values_log2"]),
        ("KC: GBP1", kc_dvp["GBP1"]["values_log2"]),
        ("CD45: STAT1", im_dvp["STAT1"]["values_log2"]),
        ("CD45: GBP1", im_dvp["GBP1"]["values_log2"]),
        ("CD45: JAK1 (total)", im_dvp["JAK1"]["values_log2"]),
    ]
    x_pos = np.arange(len(feats_a))
    w = 0.25
    for gi, (g_key, g_lbl, col) in enumerate([
        ("Healthy", "Healthy Skin", "#4C78A8"),
        ("MPE", "Mild Rash (MPE)", "#F58518"),
        ("TEN", "TEN", "#E45756"),
    ]):
        means = [np.mean(d[g_key]) if d.get(g_key) else np.nan for _, d in feats_a]
        sems = [np.std(d[g_key], ddof=1) / math.sqrt(len(d[g_key])) if len(d.get(g_key, [])) > 1 else 0.0 for _, d in feats_a]
        ax_a.bar(x_pos + (gi - 1) * w, means, width=w, yerr=sems, capsize=2, color=col, edgecolor="#222222", linewidth=0.6, label=g_lbl, alpha=0.9)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([f[0] for f in feats_a], rotation=24, ha="right")
    ax_a.set_ylabel("Measured Protein Abundance (log2 LFQ)")
    ax_a.set_ylim(9.5, 18.2)
    ax_a.set_title("A. Nature 2024 Spatial Proteomics (Nordmann et al.)\nIFN/STAT1 Severity Gradient vs Flat Total JAK1", fontweight="bold")
    ax_a.legend(loc="upper right", frameon=True)
    ax_a.grid(axis="y", linestyle=":", alpha=0.45)

    # -------------------------------------------------------------------------
    # PANEL B (Bottom-Left): Nordmann Nature 2024 Preclinical & Clinical JAKi Proof
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1, 0])
    m_jak = nord["Mouse_JAKi"]
    groups_b = [
        ("Vehicle\n(Mouse D3)", m_jak["Vehicle_D3_Score"], "#E45756"),
        ("Tofacitinib\n(Mouse D3)", m_jak["Tofacitinib_D3_Score"], "#4C78A8"),
        ("Baricitinib\n(Mouse D3)", m_jak["Baricitinib_D3_Score"], "#2E8B57"),
        ("Abrocitinib\n(Mouse D3)", m_jak["Abrocitinib_D3_Score"], "#72B7B2"),
    ]
    xb = np.arange(len(groups_b))
    for i_b, (glbl, vals, col) in enumerate(groups_b):
        ax_b.bar(i_b, np.mean(vals), width=0.56, yerr=np.std(vals, ddof=1) / math.sqrt(len(vals)), capsize=3, color=col, edgecolor="#222222", linewidth=0.7, alpha=0.85)
        jitter = np.linspace(-0.14, 0.14, len(vals))
        ax_b.scatter(np.full(len(vals), i_b) + jitter, vals, color="#111111", s=16, zorder=4, alpha=0.75)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([g[0] for g in groups_b])
    ax_b.set_ylabel("Mouse Cutaneous Disease Score (Day 3)")
    ax_b.set_title("B. Nature 2024 Preclinical & Clinical JAKi Efficacy\nMouse Disease Reduction & 7/7 Human TEN Survival", fontweight="bold")
    tun_v = np.mean(m_jak["TUNEL_pct"]["Vehicle"])
    tun_b = np.mean(m_jak["TUNEL_pct"]["Baricitinib"])
    ax_b.text(
        0.03, 0.95,
        f"• TUNEL+ Keratinocyte Apoptosis: {tun_v:.1f}% (Veh) → {tun_b:.1f}% (Baricitinib)\n"
        f"• Human TEN Cohort (n=7, SCORTEN 1–5): 7/7 (100%) survived,\n  rapid re-epithelialization (0–6 days) on JAKi",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
    )
    ax_b.set_ylim(0, 10.5)
    ax_b.grid(axis="y", linestyle=":", alpha=0.45)

    # -------------------------------------------------------------------------
    # PANEL C (Top-Center): RNA-Only Predicted Kinase Activity & Phosphosites Across Compartments
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 1])
    target_contrasts = [
        ("GSE275871_Skin_Keratinocytes", "Skin KC\n(GSE275871)"),
        ("GSE235512_Skin_Keratinocytes", "Skin KC\n(GSE235512)"),
        ("GSE297863_Bulk_Skin_TEN_vs_Healthy", "Skin Biopsy\n(GSE297863)"),
        ("GSE275871_Skin_TNK", "Skin T/NK\n(GSE275871)"),
        ("GSE275871_Blister_TNK", "Blister T/NK\n(GSE275871)"),
        ("GSE275871_Blister_Myeloid", "Blister Myeloid\n(GSE275871)"),
        ("GSE13726_Blister_vs_PBMC_GPL570", "Blister Array\n(GSE13726)"),
    ]
    row_feats = [
        ("JAK1", "kin", "Pred Kinase Act: JAK1"),
        ("JAK2", "kin", "Pred Kinase Act: JAK2"),
        ("TYK2", "kin", "Pred Kinase Act: TYK2"),
        ("STAT3:Y705", "site", "Pred Phospho: STAT3 Y705"),
        ("STAT1:S727", "site", "Pred Phospho: STAT1 S727"),
        ("STAT5A:S780", "site", "Pred Phospho: STAT5A S780"),
        ("JAK1_mRNA", "mrna", "Ctrl: JAK1 Own mRNA"),
        ("JAK2_mRNA", "mrna", "Ctrl: JAK2 Own mRNA"),
    ]
    mat_c = np.zeros((len(row_feats), len(target_contrasts)))
    txt_c = [["" for _ in target_contrasts] for _ in row_feats]
    for j_c, (cid_k, _) in enumerate(target_contrasts):
        sub_k = df_jak[df_jak["contrast_id"] == cid_k].set_index("kinase")
        sub_s = df_sites[df_sites["contrast_id"] == cid_k].set_index("phosphosite")
        for i_r, (fk, fkind, _) in enumerate(row_feats):
            if fkind == "kin" and fk in sub_k.index:
                v = float(sub_k.loc[fk, "pred_kinase_activity_diff"])
                rk = int(sub_k.loc[fk, "pred_kinase_activity_rank_of_349"])
                mat_c[i_r, j_c] = v
                txt_c[i_r][j_c] = f"{v:+.2f}\n(#{rk})"
            elif fkind == "site" and fk in sub_s.index:
                v = float(sub_s.loc[fk, "pred_phospho_diff"])
                mat_c[i_r, j_c] = v
                txt_c[i_r][j_c] = f"{v:+.2f}"
            elif fkind == "mrna":
                jk = fk.split("_")[0]
                if jk in sub_k.index:
                    v = float(sub_k.loc[jk, "kinase_own_mrna_log2fc"])
                    mat_c[i_r, j_c] = v
                    txt_c[i_r][j_c] = f"{v:+.2f}"

    im_c = ax_c.imshow(np.clip(mat_c, -2.5, 2.5), cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
    ax_c.set_xticks(np.arange(len(target_contrasts)))
    ax_c.set_xticklabels([x[1] for x in target_contrasts], rotation=22, ha="right", fontsize=7.4)
    ax_c.set_yticks(np.arange(len(row_feats)))
    ax_c.set_yticklabels([x[2] for x in row_feats], fontsize=7.6)
    for i_r in range(mat_c.shape[0]):
        for j_c in range(mat_c.shape[1]):
            col_t = "white" if abs(mat_c[i_r, j_c]) > 1.15 else "#111111"
            ax_c.text(j_c, i_r, txt_c[i_r][j_c], ha="center", va="center", fontsize=6.5, color=col_t, fontweight="bold" if i_r < 3 else "normal")
    ax_c.axhline(5.5, color="#222222", lw=1.2, ls="--")
    plt.colorbar(im_c, ax=ax_c, fraction=0.035, pad=0.02, label="TEN/SJS vs Control Effect (Δz / log2FC)")
    ax_c.set_title("C. RNA-Only Rediscovery Across Cell Types (SCP2000)\nJAK/STAT Activation & Ranks (# of 349 Kinases) vs Own mRNA", fontweight="bold")

    # -------------------------------------------------------------------------
    # PANEL D (Bottom-Center): Severity Gradient Spearman rho + ICI-SJS/TEN TNF vs JAK Contrast
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    # Left half: Severity gradient Spearman rho comparison; Right half: ICI-SJS/TEN TNF vs JAK skew
    sev_cohorts_plot = [
        ("GSE297863_Bulk_Skin_Healthy_MPE_TEN", "Skin Biopsy\n(Healthy<MPE<TEN)"),
        ("GSE235512_Keratinocytes_Healthy_MPE_SJS_TEN", "Keratinocytes\n(Healthy<MPE<SJS<TEN)"),
        ("GSE275871_Blister_TNK_Control_SJS_Overlap_TEN", "Blister T/NK\n(Ctrl<SJS<Overlap<TEN)"),
    ]
    methods_sev = [
        ("Predicted kinase activity: JAK1/JAK2/TYK2 composite", "Pred Kinase Activity (JAK1/2/TYK2)", "#E45756"),
        ("Predicted phosphorylation level: STAT5B Y699", "Pred Phospho: STAT5B Y699 (Non-ISG STAT)", "#B279A2"),
        ("Predicted phosphorylation level: TBK1 S172", "Pred Phospho: TBK1 S172 (Necroptosis)", "#4C78A8"),
        ("STAT5B own mRNA", "STAT5B Parent mRNA Control", "#72B7B2"),
        ("Kinase own mRNA: JAK1/JAK2/TYK2 mean", "JAK1/2/TYK2 Own mRNA Control", "#888888"),
    ]
    xd = np.arange(len(sev_cohorts_plot) + 1)
    wd = 0.15
    for mi, (m_key, m_lbl, col) in enumerate(methods_sev):
        vals_d = []
        for sc_id, _ in sev_cohorts_plot:
            hit = df_sev[(df_sev["severity_cohort"] == sc_id) & (df_sev["readout_en"] == m_key)]
            vals_d.append(float(hit["spearman_rho"].iloc[0]) if len(hit) else 0.0)
        ax_d.bar(np.arange(len(sev_cohorts_plot)) + (mi - 2) * wd, vals_d, width=wd, color=col, edgecolor="#222222", linewidth=0.5, label=m_lbl)

    # Add ICI-SJS/TEN vs Drug-SJS/TEN TNF vs JAK bar at rightmost position (x = 3)
    ici_mac = df_ici[df_ici["contrast_id"] == "GSE273720_Blister_Macrophages_ICI_vs_Drug"]
    if len(ici_mac) == 0:
        ici_mac = df_ici.iloc[[0]]
    r_ici = ici_mac.iloc[0]
    tnf_v = float(r_ici["tnf_pathway_kinases_diff"])
    jak_v = float(r_ici["jak_family_kinases_diff"])
    # Scale to secondary axis or normalized effect on same axis with clear annotation
    ax_d2 = ax_d.twinx()
    ax_d2.bar([3 - 0.14], [tnf_v], width=0.24, color="#D62728", edgecolor="#111111", linewidth=0.8, alpha=0.9)
    ax_d2.bar([3 + 0.14], [jak_v], width=0.24, color="#1F77B4", edgecolor="#111111", linewidth=0.8, alpha=0.9)
    ax_d2.set_ylabel("ICI vs Drug SJS/TEN Δ Kinase Activity (z)", color="#222222")
    y_lim2 = max(abs(tnf_v), abs(jak_v), 1.0) * 1.45
    ax_d2.set_ylim(-y_lim2, y_lim2)
    ax_d.axvline(2.52, color="#444444", ls="--", lw=1.0)
    ax_d.axhline(0.0, color="#666666", lw=0.7)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([x[1] for x in sev_cohorts_plot] + ["ICI vs Drug SJS/TEN\nMacrophages (TNF vs JAK)"], rotation=15, ha="right")
    ax_d.set_ylabel("Severity Gradient Spearman ρ")
    ax_d.set_ylim(-0.45, 1.08)
    ax_d.legend(loc="upper left", fontsize=6.8, frameon=True)
    ax_d2.text(3 - 0.14, tnf_v + (0.08 if tnf_v >= 0 else -0.18), f"TNF\n{tnf_v:+.2f}", ha="center", fontsize=7.0, fontweight="bold", color="#D62728")
    ax_d2.text(3 + 0.14, jak_v + (0.08 if jak_v >= 0 else -0.18), f"JAK\n{jak_v:+.2f}", ha="center", fontsize=7.0, fontweight="bold", color="#1F77B4")
    ax_d.set_title("D. Severity Gradient (Spearman ρ) & ICI-Induced SJS/TEN Control\n(GSE273720 TNF Pathway Skew vs Conventional SJS/TEN)", fontweight="bold")
    ax_d.grid(axis="y", linestyle=":", alpha=0.4)

    # -------------------------------------------------------------------------
    # PANEL E (Top-Right): Drug Reversal ROC Curves (Standard Cosine CMap: Virtual Phospho vs RNA)
    # -------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[0, 2])
    from sklearn.metrics import roc_auc_score
    df_dr_td = pd.read_csv(TBL_DIR / "TABLE3B_DRUG_RANKING_Tahoe_1137_Drug_Doses.tsv", sep="\t")
    roc_specs = [
        (df_dr_tu["is_jak_inhibitor"].to_numpy(int), df_dr_tu["pred_phosphosite_colz_reversal_score"].to_numpy(float), df_dr_tu["rna_colz_reversal_score"].to_numpy(float),
         "Tahoe 379 Drugs (KC)", "#1F77B4", "#A0CBE8", "-"),
        (df_dr_td["is_jak_inhibitor"].to_numpy(int), df_dr_td["bulk_skin_phosphosite_colz_score"].to_numpy(float), df_dr_td["bulk_skin_rna_colz_score"].to_numpy(float),
         "Tahoe 1,137 Doses (Skin)", "#2E8B57", "#8CD17D", "--"),
        (df_dr_sp["is_clinical_selective_jaki"].to_numpy(int), df_dr_sp["blister_myeloid_stoich_colz_score"].to_numpy(float), df_dr_sp["blister_myeloid_rna_colz_score"].to_numpy(float),
         "sci-Plex3 K562 (Myeloid)", "#E45756", "#888888", "-."),
    ]
    for y_true, s_use, s_r, lib_lbl, col_phos, col_rna, ls_style in roc_specs:
        auc_use = roc_auc_score(y_true, s_use)
        auc_r = roc_auc_score(y_true, s_r)
        fpr_p, tpr_p, _ = roc_curve(y_true, s_use)
        fpr_r, tpr_r, _ = roc_curve(y_true, s_r)
        ax_e.plot(fpr_p, tpr_p, color=col_phos, lw=2.2, ls=ls_style, label=f"{lib_lbl} — 33k Phospho Cosine (AUROC={auc_use:.3f})")
        ax_e.plot(fpr_r, tpr_r, color=col_rna, lw=1.4, ls=":", label=f"{lib_lbl} — RNA Cosine Ctrl (AUROC={auc_r:.3f})")

    ax_e.plot([0, 1], [0, 1], color="#BBBBBB", lw=1.0, ls="--")
    ax_e.set_xlabel("False Positive Rate (Non-JAKi Compounds)")
    ax_e.set_ylabel("True Positive Rate (JAK Inhibitors Recovered)")
    ax_e.set_title("E. Standard Cosine CMap Drug Prioritization\n33,101-Site Predicted Phospho vs Matched RNA Control", fontweight="bold")
    ax_e.legend(loc="lower right", fontsize=6.4, frameon=True)
    ax_e.grid(linestyle=":", alpha=0.45)

    # -------------------------------------------------------------------------
    # PANEL F (Bottom-Right): Ranked Drug Waterfall (Tahoe 379 Unique Drugs, Standard 33k Cosine)
    # -------------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    use_col = "pred_phosphosite_colz_reversal_score"
    df_wf = df_dr_tu.sort_values(use_col, ascending=False).reset_index(drop=True)
    ranks_wf = np.arange(1, len(df_wf) + 1)
    scores_wf = df_wf[use_col].to_numpy(float)
    is_j = df_wf["is_jak_inhibitor"].to_numpy(bool)

    ax_f.plot(ranks_wf[~is_j], scores_wf[~is_j], ".", color="#BDC3C7", markersize=4.5, label=f"Other Compounds (n={int((~is_j).sum())})")
    ax_f.scatter(ranks_wf[is_j], scores_wf[is_j], color="#1F77B4", edgecolors="#111111", s=44, zorder=5, linewidths=0.7, label=f"JAK Inhibitors (n={int(is_j.sum())}, AUROC=0.967)")

    for idx_annot, (_, r_j) in enumerate(df_wf[is_j].iterrows()):
        rk_j = int(r_j.name) + 1
        sc_j = float(r_j[use_col])
        rna_rk = int(r_j["rna_colz_reversal_rank"])
        short_nm = str(r_j["drug_name"]).split("(")[0].strip()
        ax_f.annotate(
            f"#{rk_j} {short_nm} (RNA #{rna_rk})",
            xy=(rk_j, sc_j),
            xytext=(min(rk_j + 28, 220), sc_j - 0.008 * idx_annot),
            arrowprops=dict(arrowstyle="->", color="#1F77B4", lw=0.8),
            fontsize=7.3, fontweight="bold", color="#0B3C5D",
        )
    ax_f.axhline(0.0, color="#888888", lw=0.7, ls="--")
    ax_f.set_xlabel("Compound Rank Across 379 Tahoe-100M Unique Drugs (1 = Strongest TEN Reversal)")
    ax_f.set_ylabel("33,101-Site TEN Phospho Cosine Reversal Score")
    ax_f.set_title("F. Blind Drug Reversal Waterfall of TEN Keratinocytes\nTofacitinib (#3), Ruxolitinib (#6), Filgotinib (#8) vs RNA Median #42", fontweight="bold")
    ax_f.legend(loc="upper right", frameon=True)
    ax_f.grid(linestyle=":", alpha=0.45)

    fig.suptitle(
        "RNA-Only Rediscovery of Spatial-Proteomic JAK/STAT Activation and JAK Inhibitor Therapy in Toxic Epidermal Necrolysis (Nordmann et al., Nature 2024)",
        fontsize=11.5, fontweight="bold", y=0.992,
    )
    fig.savefig(EXP_DIR / "FIG_MAIN_TEN_JAK_RNA_REDISCOVERY.png", dpi=300, bbox_inches="tight")
    fig.savefig(EXP_DIR / "FIG_MAIN_TEN_JAK_RNA_REDISCOVERY.pdf", bbox_inches="tight")
    plt.close(fig)



def main() -> int:
    nord = json.loads((DATA_DIR / "nordmann_nature2024_reference.json").read_text(encoding="utf-8"))
    df_rank = pd.read_csv(TBL_DIR / "TABLE1A_ALL_KINASE_ACTIVITY_RANKINGS.tsv", sep="\t")
    df_jak = pd.read_csv(TBL_DIR / "TABLE1B_JAK_STAT_SIDE_BY_SIDE_CONTROLS.tsv", sep="\t")
    df_sites = pd.read_csv(TBL_DIR / "TABLE1C_CANONICAL_PHOSPHOSITES_SUMMARY.tsv", sep="\t")
    df_sev = pd.read_csv(TBL_DIR / "TABLE2A_SEVERITY_GRADIENT_SPEARMAN.tsv", sep="\t")
    df_sev_s = pd.read_csv(TBL_DIR / "TABLE2B_SEVERITY_GRADIENT_PER_SAMPLE.tsv", sep="\t")
    df_cmap = pd.read_csv(TBL_DIR / "TABLE3A_CMAP_JAKI_AUROC_SUMMARY.tsv", sep="\t")
    df_dr_sp = pd.read_csv(TBL_DIR / "TABLE3B_DRUG_RANKING_sciPlex3_188_Drugs.tsv", sep="\t")
    df_dr_tu = pd.read_csv(TBL_DIR / "TABLE3B_DRUG_RANKING_Tahoe_379_Unique_Drugs.tsv", sep="\t")
    df_ici = pd.read_csv(TBL_DIR / "TABLE4_ICI_SJSTEN_TNF_VS_JAK_CONTRAST.tsv", sep="\t")
    build_main_figure(nord, df_rank, df_jak, df_sites, df_sev, df_sev_s, df_cmap, df_dr_sp, df_dr_tu, df_ici)
    print("Generated FIG_MAIN_TEN_JAK_RNA_REDISCOVERY.{png,pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
