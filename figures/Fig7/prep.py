#!/usr/bin/env python3
"""Prepares Figure 7 tabular outputs and dynamic panel metadata from archived evaluation tables covering IGF1R and EGFR therapeutic axes, cutaneous toxicity proteomics and salt-deduplicated drug rankings, VEGFR3 and FGFR1 randomized-trial quadrants, spatial transcriptomics, PDX responses, and routine H&E virtual phosphorylation survival models. This consolidates cross-modal validation of zero-shot receptor signaling predictions."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("FS_FIG", "Fig7")
HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
STAGED = HERE / "staged_tables"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
D.mkdir(parents=True, exist_ok=True)
STAGED.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs

fs.apply(out_dir=str(OUT_DIR))

# Multi-hue publication palette aligned with Fig1, Fig4, and Fig6
C_CRIMSON = "#D6453E"
C_CORAL   = "#E8625C"
C_VIOLET  = "#6C5CE7"
C_TEAL    = "#1F9D8B"
C_COBALT  = "#2B6CB0"
C_AMBER   = "#E08A2E"
C_EMERALD = "#2EAD6D"
C_ROSE    = "#D6456B"
C_SLATE   = "#8FA0B3"
C_GRAY    = "#A8B6C6"
C_ICE     = "#CBD5E1"

# ==============================================================================
# 1. Read ALL 26 Active Fig7 Registered Tables + Companion Registered Tables via fs.table
# ==============================================================================
umap_7a = fs.table("Fig7A_UMAP")
umap_7c = fs.table("Fig7C_UMAP")
t7a_pt = fs.table("Fig7a_ISPY2_Ganitumab_PerPatient")
t7a_rppa = fs.table("Fig7a_ISPY2_Ganitumab_RPPA")
t7a_quad = fs.table("Fig7a_ISPY2_3Way_Quadrants")
t6g_ispy = fs.table("Fig6g_ISPY2_987_PerPatient")
t_s19_rppa3 = fs.table("FigS19e_ISPY2_3Way_RPPA")

df_rtk30 = fs.table("FigS19ij_CPTAC_30_29_RTKs")
t7a_pdxe = fs.table("Fig7a_PDXE_10_IGF1R_Vivo")
t7a_gt = fs.table("FigS19abc_CPTAC_TCGA_BRCA")
t_egfr_rppa = fs.table("FigS19_EGFR_WT_RPPA_Validation")
t_egfr_cr = fs.table("FigS19_EGFR_WT_CRISPR_Chain")
t7e_pc = fs.table("Fig7e_18Cohorts_PerCohort")
t7e_pl = fs.table("Fig7e_18Cohorts_Pooled")
t7f_vis5 = fs.table("Fig7f_FLT4_Visium_5Slides")
t7f_pdxe_pm = fs.table("Fig7f_PDXE_Infigratinib_PerModel")

t7c_sites = fs.table("Fig7b_Canonical_Sites")
df_sjs_pt = fs.table("Fig7b_SJSTEN_PerSample_Grad")
t7c_grad = fs.table("Fig7b_SJSTEN_Severity_Grad")
t7d_nord = fs.table("Fig7c_Nordmann_Nature2024")
t7d_dvp = fs.table("Fig7c_PXD044477_DVP")
t7d_colz = fs.table("Fig7c_SJSTEN_Tahoe_ColZ")
df_tahoe_rk = fs.table("Fig7c_Tahoe379_Ranking")
df_7d_feat = fs.table("Fig7d_TEN_Proteomics_PerFeature")
t_s20_bnd = fs.table("FigS20dgh_Boundary_Controls")



t7h_storm = fs.table("Fig7h_STORM_PerPatient")

storm_summary = {
    "n_storm_patients": int(len(t7h_storm)),
    "n_non_responders": int(t7h_storm["non_responder"].sum()),
    "disposition": "Excluded from main Fig7 (legacy Path-1 score); recommend retire under Fig7 in UNIT_HANDOFF.md",
}
(STAGED / "summary_Fig7h_STORM_PerPatient_disposition.json").write_text(json.dumps(storm_summary, indent=2), encoding="utf-8")




def _zscore_1d(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.zeros_like(a)
    mu = float(np.mean(a[ok]))
    sd = float(np.std(a[ok], ddof=1))
    return np.where(ok, (a - mu) / (sd if sd > 1e-12 else 1.0), 0.0)


def _empirical_roc(y_true: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    y_b = np.asarray(y_true, dtype=int)
    sc = np.asarray(score, dtype=float)
    ok = np.isfinite(sc)
    y_b, sc = y_b[ok], sc[ok]
    # Nominal two-sided Mann-Whitney P for pre-specified target panel; transcriptome-wide BH-FDR is in upstream fdr_q columns
    u_stat, p_val = stats.mannwhitneyu(sc[y_b == 1], sc[y_b == 0], alternative="two-sided")
    auc_val = float(u_stat / (max(int((y_b == 1).sum()), 1) * max(int((y_b == 0).sum()), 1)))
    order = np.argsort(-sc, kind="mergesort")
    ys = y_b[order]
    tp = np.concatenate([[0.0], np.cumsum(ys == 1, dtype=float)])
    fp = np.concatenate([[0.0], np.cumsum(ys == 0, dtype=float)])
    tpr = tp / max(float((ys == 1).sum()), 1.0)
    fpr = fp / max(float((ys == 0).sum()), 1.0)
    return fpr, tpr, auc_val, float(p_val)


# ==============================================================================
# 2. Panel A: Single-Patient 106-Patient I-SPY2 Ganitumab Onco-Heatmap (A_heatmap.tsv) + 5-Curve Multi-Hue ROC (A_roc.tsv)
# ==============================================================================
t7a_join = t7a_pt.copy()
t7a_join["_pid"] = t7a_join["patient_id"].astype(str).str.extract(r"(\d+)")[0]
t6g_sub = t6g_ispy.copy()
t6g_sub["_pid"] = t6g_sub["patient_id"].astype(str).str.extract(r"(\d+)")[0]
m_gan = t7a_join.merge(
    t6g_sub[["_pid", "hr", "her2", "mammaprint_high", "y_pred_v2_score", "y_base_target_mrna"]].drop_duplicates("_pid"),
    on="_pid",
    how="left",
).assign(_hr_ord=lambda d: d["hr"].fillna(0).astype(int)).sort_values(["_hr_ord", "scp2000_z"], ascending=[False, False]).drop(columns=["_hr_ord"]).reset_index(drop=True)
m_gan.drop(columns=["_pid"]).to_csv(STAGED / "Fig7a_ISPY2_Ganitumab_PerPatient_v2_HR.tsv", sep="\t", index=False)

n_gan_tot = len(m_gan)
n_gan_pcr = int((m_gan["pcr"] == 1).sum())
n_gan_non = int((m_gan["pcr"] == 0).sum())
n_ispy_all = len(umap_7a)

m_hr = m_gan[m_gan["hr"] == 1].copy()
fpr_hr_s, tpr_hr_s, auc_hr_s, p_hr_s = _empirical_roc(m_hr["pcr"], m_hr["scp2000_score"])
fpr_hr_p, tpr_hr_p, auc_hr_p, _ = _empirical_roc(m_hr["pcr"], m_hr["rppa_pigf1r"])
fpr_hr_m, tpr_hr_m, auc_hr_m, _ = _empirical_roc(m_hr["pcr"], m_hr["igf1r_mrna_log2"])
fpr_all_s, tpr_all_s, auc_all_s, p_all_s = _empirical_roc(m_gan["pcr"], m_gan["scp2000_score"])
fpr_all_m, tpr_all_m, auc_all_m, _ = _empirical_roc(m_gan["pcr"], m_gan["igf1r_mrna_log2"])

r_pakt_mrna = t_s19_rppa3[
    (t_s19_rppa3["epithelial_phosphoprotein"].str.contains("S473"))
    & (t_s19_rppa3["role"].str.contains("IGF1R_mRNA"))
    & (t_s19_rppa3["cohort"].str.contains("All Arms"))
].iloc[0]
r_gan_pri = t7a_rppa[(t7a_rppa["cohort"].str.contains("Ganitumab")) & (t7a_rppa["biomarker"].str.contains("Primary|Signaling Activity", case=False))].iloc[0]
r_pac_ctrl = t7a_rppa[(t7a_rppa["cohort"].str.contains("Paclitaxel Control")) & (t7a_rppa["biomarker"].str.contains("Primary|Signaling Activity", case=False))].iloc[0]
r_tot_prot = t7a_rppa[t7a_rppa["biomarker"].str.contains("Total IGF1R", case=False)].iloc[0]
q_mrna_trap = t7a_quad[(t7a_quad["arm"].str.contains("Ganitumab")) & (t7a_quad["three_way_scheme"].str.contains("Bulk IGF1R mRNA")) & (t7a_quad["quadrant"].str.contains("High Bulk & Low Measured"))].iloc[0]
q_unc_gan = t7a_quad[(t7a_quad["arm"].str.contains("Ganitumab")) & (t7a_quad["three_way_scheme"].str.startswith("Uncentered"))]
q_hh = q_unc_gan[q_unc_gan["quadrant"].str.contains("High Bulk & High Measured")].iloc[0]
q_lh = q_unc_gan[q_unc_gan["quadrant"].str.contains("Low Bulk & Low Measured")].iloc[0]

(STAGED / "summary_Fig7a_quadrant_rppa_context.json").write_text(
    json.dumps({
        "pakt_s473_vs_igf1r_mrna_rho": float(r_pakt_mrna["spearman_rho"]),
        "paclitaxel_ctrl_auroc": float(r_pac_ctrl["auroc"]),
        "total_igf1r_prot_auroc": float(r_tot_prot["auroc"]),
        "high_mrna_low_pigf1r_pcr_pct": float(q_mrna_trap["pcr_rate_pct"]),
        "ganitumab_high_vs_low_pcr_pct": [float(r_gan_pri["high_group_pcr_pct"]), float(r_gan_pri["low_group_pcr_pct"])],
        "dual_high_vs_dual_low_pcr_pct": [float(q_hh["pcr_rate_pct"]), float(q_lh["pcr_rate_pct"])],
    }, indent=2),
    encoding="utf-8",
)

# Build 4x106 single-patient Onco-Heatmap split cleanly at cut_col_idx=58 (58 HR+ | 48 TNBC) with genuine AUROC bars
_, _, auc_hr_v2, _ = _empirical_roc(m_hr["pcr"], m_hr["y_pred_v2_score"].fillna(m_hr["scp2000_z"]))
z_scp = _zscore_1d(m_gan["scp2000_z"].to_numpy(float))
z_v2p = _zscore_1d(m_gan["y_pred_v2_score"].fillna(m_gan["scp2000_z"]).to_numpy(float))
z_rppa = _zscore_1d(m_gan["rppa_pigf1r_z"].to_numpy(float))
z_mrna = _zscore_1d(m_gan["igf1r_mrna_z"].to_numpy(float))

ROW_SPECS_A = [
    ("RPPA pIGF1R", z_rppa, "LCM-RPPA", C_VIOLET,  auc_hr_p,  C_VIOLET),
    ("SCP2000",     z_scp,  "Virtual",  C_CRIMSON, auc_hr_s,  C_CRIMSON),
    ("Pathway",     z_v2p,  "Virtual",  C_TEAL,    auc_hr_v2, C_TEAL),
    ("IGF1R mRNA",  z_mrna, "Bulk RNA", C_AMBER,   auc_all_m, C_AMBER),
]
hm_a_rows = []
for r_lbl, z_arr, mod_nm, mod_col, rbar_v, rbar_c in ROW_SPECS_A:
    for j in range(n_gan_tot):
        hr_j = int(m_gan.loc[j, "hr"]) if pd.notna(m_gan.loc[j, "hr"]) else 0
        pcr_j = int(m_gan.loc[j, "pcr"])
        is_trap = (z_mrna[j] > 0.15) and (z_scp[j] < 0.0)
        is_act = (z_scp[j] > 0.25) and (z_rppa[j] > 0.0)
        hm_a_rows.append({
            "row": r_lbl,
            "col": f"P{j + 1:03d}",
            "value": float(np.clip(z_arr[j], -1.85, 1.85)),
            "module": mod_nm,
            "module_color": mod_col,
            "score_val": float(z_scp[j]),
            "track_1": C_COBALT if hr_j == 1 else C_ROSE,
            "track_2": C_AMBER if is_trap else (C_CRIMSON if is_act else "#E2E8F0"),
            "track_3": C_EMERALD if pcr_j == 1 else "#E2E8F0",
            "row_bar": float(rbar_v),
            "row_bar_color": rbar_c,
            "n_ispy2_all": n_ispy_all,
            "n_pcr": n_gan_pcr,
            "n_non_pcr": n_gan_non,
            "dual_high_pcr_pct": float(q_hh["pcr_rate_pct"]),
            "dual_low_pcr_pct": float(q_lh["pcr_rate_pct"]),
            "trap_pcr_pct": float(q_mrna_trap["pcr_rate_pct"]),
            "p_full_arm": float(p_all_s),
        })
pd.DataFrame(hm_a_rows).to_csv(D / "A_heatmap.tsv", sep="\t", index=False)

roc_a_rows = []
for m_lbl, fp_v, tp_v, auc_m, c_v, ls_v in [
    (f"HR+ RPPA ({auc_hr_p:.3f})", fpr_hr_p, tpr_hr_p, auc_hr_p, C_VIOLET,  "-"),
    (f"HR+ SCP ({auc_hr_s:.3f})",  fpr_hr_s, tpr_hr_s, auc_hr_s, C_CRIMSON, "-"),
    (f"All SCP ({auc_all_s:.3f})", fpr_all_s, tpr_all_s, auc_all_s, C_TEAL,  "--"),
    (f"HR+ mRNA ({auc_hr_m:.3f})", fpr_hr_m, tpr_hr_m, auc_hr_m, C_AMBER,   "-"),
    (f"All mRNA ({auc_all_m:.3f})",fpr_all_m, tpr_all_m, auc_all_m, C_SLATE, ":"),
]:
    for fx, ty in zip(fp_v, tp_v):
        roc_a_rows.append({"method": m_lbl, "fpr": float(fx), "tpr": float(ty), "auroc": float(auc_m), "n_hr": int(len(m_hr)), "n_all": int(n_gan_tot), "color": c_v, "ls": ls_v})
pd.DataFrame(roc_a_rows).to_csv(D / "A_roc.tsv", sep="\t", index=False)
# ==============================================================================
# 4. Panel C: SJS/TEN Trajectory (C_umap.tsv) + Multi-Pathway Sites (C_sites.tsv) + 10,273-Feature Proteomics Ridgeline (C_ridge.tsv)
# ==============================================================================
n_heal = int((umap_7c["clinical_group"] == "Healthy_Skin").sum())
n_mpe = int((umap_7c["clinical_group"] == "MPE").sum())
n_ten = int((umap_7c["clinical_group"] == "TEN").sum())
n_traj23 = n_heal + n_mpe + n_ten

# Clinical severity scissor divergence across GSE297863 (Healthy 13 -> MPE 7 -> TEN 3; n = 23 over 32 biopsies)
sjs23 = df_sjs_pt[df_sjs_pt["severity_cohort"] == "GSE297863_Bulk_Skin_Healthy_MPE_TEN"].copy()
STAGES_C1 = [
    ("Healthy_Skin", "Heal."),
    ("MPE",          "MPE"),
    ("TEN",          "TEN"),
]
u_c_rows = []
for g_nm, col_k, c_ln, ls_s in [
    ("SCP",  "pred_jakstat_phospho_z", C_CRIMSON, "-"),
    ("MLKL", "pred_mlkl_s358_z",       C_VIOLET,  "-"),
    ("RNA",  "jak_mrna_z",             C_AMBER,   "--"),
]:
    for st_raw, st_lbl in STAGES_C1:
        vals_s = sjs23.loc[sjs23["severity_stage"] == st_raw, col_k].to_numpy(float)
        mu_s = float(np.mean(vals_s))
        se_s = float(np.std(vals_s, ddof=1) / math.sqrt(max(len(vals_s), 1))) if len(vals_s) > 1 else 0.0
        u_c_rows.append({
            "facet": f"Severity (n = {n_traj23})",
            "facet_color": "#FAD4D1",
            "group": g_nm,
            "x": st_lbl,
            "y": mu_s,
            "lo": mu_s - se_s,
            "hi": mu_s + se_s,
            "color": c_ln,
            "ls": ls_s,
            "n_heal": n_heal,
            "n_mpe": n_mpe,
            "n_ten": n_ten,
            "n_biopsies_all": int(len(umap_7c)),
        })
pd.DataFrame(u_c_rows).to_csv(D / "C_umap.tsv", sep="\t", index=False)

SITES_9 = [
    "JAK1:Y568", "JAK2:Y570", "TBK1:S172", "MAP3K7:T187", "RIPK1:S320",
    "STAT5B:Y699", "STAT1:S727", "STAT1:S740", "MLKL:S358",
]
CONTRASTS_C = [
    ("Bulk TEN",      "GSE297863_Bulk_Skin_TEN_vs_Healthy", "pred_phospho_auroc"),
    ("Blister Myel.", "GSE275871_Blister_Myeloid",          "pred_phospho_auroc"),
    ("Blister T/NK",  "GSE275871_Blister_TNK",              "pred_phospho_auroc"),
    ("Skin KC 1",     "GSE275871_Skin_Keratinocytes",       "pred_phospho_auroc"),
    ("Skin KC 2",     "GSE235512_Skin_Keratinocytes",       "pred_phospho_auroc"),
    ("Parent mRNA",   "GSE297863_Bulk_Skin_TEN_vs_Healthy", "parent_gene_mrna_auroc"),
]
c_hm_rows = []
for r_lbl, cid, vcol in CONTRASTS_C:
    sub_c = t7c_sites[t7c_sites["contrast_id"] == cid].set_index("phosphosite")
    for st_k in SITES_9:
        g0 = st_k.split(":")[0]
        pcol = C_AMBER if g0 in ("JAK1", "JAK2", "TYK2") else (
            C_CRIMSON if g0 in ("TBK1", "MAP3K7", "RIPK1", "MLKL") else C_COBALT
        )
        au_c = float(sub_c.loc[st_k, vcol])
        c_hm_rows.append({
            "row": r_lbl,
            "col": st_k.replace(":", " "),
            "value": au_c,
            "sig": int(vcol == "pred_phospho_auroc" and au_c >= 0.75),
            "col_color": pcol,
        })
pd.DataFrame(c_hm_rows).to_csv(D / "C_sites.tsv", sep="\t", index=False)

g297 = t7c_grad[t7c_grad["severity_cohort"].str.contains("GSE297863")]
rho_jak_mrna = float(g297[g297["readout_en"].str.contains("Kinase own mRNA: JAK1/JAK2/TYK2")]["spearman_rho"].iloc[0])
rho_jak_act = float(g297[g297["readout_en"].str.contains("Predicted kinase activity: JAK1/JAK2/TYK2")]["spearman_rho"].iloc[0])
p_jak_act = float(g297[g297["readout_en"].str.contains("Predicted kinase activity: JAK1/JAK2/TYK2")]["p_value"].iloc[0])
rho_jak_st = float(g297[g297["readout_en"].str.contains("stoichiometry", case=False) & g297["readout_en"].str.contains("JAK1/JAK2/TYK2")]["spearman_rho"].iloc[0])

r_nord19 = t7d_nord[t7d_nord["control_role"] == "Primary_Blind_Keratinocytes"].iloc[0]
r_dvp_ck = t7d_dvp[t7d_dvp["spatial_compartment"].str.startswith("CK+") & (t7d_dvp["control_role"] == "Primary_Blind_Compartment_Consensus")].iloc[0]
r_dvp_cd = t7d_dvp[t7d_dvp["spatial_compartment"].str.startswith("CD45+") & (t7d_dvp["control_role"] == "Primary_Blind_Compartment_Consensus")].iloc[0]
bnd_ref = t_s20_bnd[t_s20_bnd["boundary_domain"] == "Nordmann_Global_and_mRNAFlat_Reference"]
bnd_971 = bnd_ref[bnd_ref["method"].str.contains("Global Proteome-Wide", na=False)]
bnd_148_s = bnd_ref[bnd_ref["query_or_cohort"].str.contains("Uncentered Predicted", na=False)]
bnd_148_m = bnd_ref[bnd_ref["query_or_cohort"].str.contains("Parent Gene mRNA", na=False)]
r_nord_full = t7d_nord[t7d_nord["n_pathway_sig"] == 971].iloc[0] if (t7d_nord["n_pathway_sig"] == 971).any() else r_nord19

(STAGED / "summary_Fig7c_ms_dvp_context.json").write_text(
    json.dumps({
        "rho_jak_mrna": rho_jak_mrna,
        "rho_jak_act": rho_jak_act,
        "rho_jak_stoich": rho_jak_st,
        "nordmann_global_971_auroc": float(bnd_971["primary_metric_value"].iloc[0]),
        "nordmann_global_971_concordance_pct": float(r_nord_full["direction_concordance_pct"]),
        "nordmann_mrna_flat_148_scp_vs_mrna": [float(bnd_148_s["primary_metric_value"].iloc[0]), float(bnd_148_m["primary_metric_value"].iloc[0])],
        "nordmann_19site_auroc": float(r_nord19["enrichment_auroc"]),
        "nordmann_19site_concordance_pct": float(r_nord19["direction_concordance_pct"]),
        "dvp_ck_vs_cd45_auroc": [float(r_dvp_ck["enrichment_auroc"]), float(r_dvp_cd["enrichment_auroc"])],
    }, indent=2),
    encoding="utf-8",
)
(STAGED / "summary_Fig7c_cohort_counts.json").write_text(
    json.dumps({"n_persample_grad": int(len(df_sjs_pt)), "n_proteomics_features": int(len(df_7d_feat))}, indent=2),
    encoding="utf-8",
)

# 10,273-feature multi-modality TEN proteomics & spatial DVP ridgeline (C_ridge.tsv)
MOD_MAP = [
    ("Skin MS",   "Skin MS", C_VIOLET,  float(r_nord19["direction_concordance_pct"])),
    ("DVP CK+",   "KC DVP", C_EMERALD, float(r_dvp_ck["direction_concordance_pct"])),
    ("DVP CD45+", "CD45+ DVP", C_COBALT, float(r_dvp_cd["direction_concordance_pct"])),
]
c_rg_rows = []
for raw_mod, lbl_mod, mod_accent, conc_pct in MOD_MAP:
    sub_m = df_7d_feat[df_7d_feat["modality"] == raw_mod]
    for fg_raw, fg_lbl, fg_col in [("JAK/IFN", "JAK/IFN", C_CRIMSON), ("Bg.", "Bg.", C_GRAY)]:
        sub_fg = sub_m[sub_m["feature_group"] == fg_raw]
        for vz in sub_fg["pred_shift_z"].to_numpy(float):
            c_rg_rows.append({
                "row": lbl_mod,
                "group": fg_lbl,
                "value": float(np.clip(vz, -2.4, 3.8)),
                "color": mod_accent if fg_raw == "JAK/IFN" else fg_col,
                "concordance_pct": conc_pct, "auroc_mod": float(r_nord19["enrichment_auroc"] if raw_mod == "Skin MS" else (r_dvp_ck["enrichment_auroc"] if raw_mod == "DVP CK+" else r_dvp_cd["enrichment_auroc"])),
                "n_features_total": int(len(df_7d_feat)), "n_traj": int(n_traj23), "n_tot_biopsy": int(len(umap_7c)),
            })
pd.DataFrame(c_rg_rows).to_csv(D / "C_ridge.tsv", sep="\t", index=False)
# ==============================================================================
# 5. Panel D: 361-Molecule Multi-MoA Tahoe-100M Reversal Cloud (D_tahoe.tsv)
# ==============================================================================
df_trk = df_tahoe_rk.copy()
df_trk["base_drug"] = df_trk["drug_name"].astype(str).str.replace(r"\s*\([^)]*\)\s*$", "", regex=True).str.strip()
agg_cols = {
    "pred_phosphosite_colz_reversal_score": "mean",
    "rna_colz_reversal_score": "mean",
    "bulk_skin_phosphosite_colz_score": "mean",
    "bulk_skin_rna_colz_score": "mean",
    "is_jak_inhibitor": "max",
    "moa_or_class": "first",
}
df_361 = df_trk.groupby("base_drug", as_index=False).agg(agg_cols)
df_361 = df_361.sort_values("bulk_skin_phosphosite_colz_score", ascending=False).reset_index(drop=True)
df_361["lesion_rank"] = np.arange(1, len(df_361) + 1)
df_361.to_csv(STAGED / "Fig7c_Tahoe361_SaltDeduplicated_Ranking.tsv", sep="\t", index=False)

sub_dedup = t_s20_bnd[t_s20_bnd["boundary_domain"] == "Tahoe_Unique_Molecule_Deduplicated"]
auc_kc_s = float(sub_dedup[(sub_dedup["query_or_cohort"] == "Keratinocytes_Consensus") & sub_dedup["method"].str.contains("Virtual Phospho")]["primary_metric_value"].iloc[0])
auc_kc_m = float(sub_dedup[(sub_dedup["query_or_cohort"] == "Keratinocytes_Consensus") & sub_dedup["method"].str.contains("Transcriptomic")]["primary_metric_value"].iloc[0])
auc_sk_s = float(sub_dedup[(sub_dedup["query_or_cohort"] == "GSE297863_Bulk_Skin") & sub_dedup["method"].str.contains("Virtual Phospho")]["primary_metric_value"].iloc[0])
auc_sk_m = float(sub_dedup[(sub_dedup["query_or_cohort"] == "GSE297863_Bulk_Skin") & sub_dedup["method"].str.contains("Transcriptomic")]["primary_metric_value"].iloc[0])
n_colz_rows = int(len(t7d_colz))

y_j361 = df_361["is_jak_inhibitor"].astype(int).to_numpy()
_, _, _, p_kc_361 = _empirical_roc(y_j361, df_361["pred_phosphosite_colz_reversal_score"].to_numpy(float))
_, _, _, p_sk_361 = _empirical_roc(y_j361, df_361["bulk_skin_phosphosite_colz_score"].to_numpy(float))

(STAGED / "summary_Fig7d_tahoe361_pvalues.json").write_text(
    json.dumps({
        "n_unique_drugs": int(len(df_361)),
        "n_jaki_unique": int(y_j361.sum()),
        "n_tahoe_colz_summary_rows": n_colz_rows,
        "kc_auroc_scp_vs_mrna": [auc_kc_s, auc_kc_m],
        "kc_p": float(p_kc_361),
        "skin_auroc_scp_vs_mrna": [auc_sk_s, auc_sk_m],
        "skin_p": float(p_sk_361),
    }, indent=2),
    encoding="utf-8",
)


df_361["lesion_scp_pct"] = df_361["bulk_skin_phosphosite_colz_score"].rank(pct=True, method="average")
df_361["lesion_rna_pct"] = df_361["bulk_skin_rna_colz_score"].rank(pct=True, method="average")
df_361["lesion_rna_rank"] = df_361["bulk_skin_rna_colz_score"].rank(ascending=False, method="min").astype(int)
df_361["kc_rank"] = df_361["pred_phosphosite_colz_reversal_score"].rank(ascending=False, method="min").astype(int)

def _tahoe_moa_bucket(rw_d) -> tuple[str, str]:
    if int(rw_d["is_jak_inhibitor"]) == 1:
        return ("JAKi", C_CRIMSON)
    m_str = str(rw_d["moa_or_class"]).lower()
    if any(k in m_str for k in ("tk", "egfr", "mapk", "mtor", "pi3k", "akt", "kinase", "raf", "mek", "alk", "fgfr", "dna", "microtubule", "proteasome", "protein synthesis", "topoisomerase", "hdac")):
        return ("TKI", "#8FA8C8")
    return ("Other", "#CBD5E1")


# Callout positions placed cleanly in upper-left empty zone pointing right to top-percentile crimson JAKi beacons
JAK_CALLOUTS = {
    "Tofacitinib": (0.04, 0.96, "left"),
    "Fedratinib":  (0.04, 0.83, "left"),
    "Filgotinib":  (0.04, 0.70, "left"),
}

d_q_rows = []
for _, rw_d in df_361.iterrows():
    cat_nm, cat_col = _tahoe_moa_bucket(rw_d)
    bd = str(rw_d["base_drug"])
    rk = int(rw_d["lesion_rank"])
    lbl_d, tx_d, ty_d, ha_d = "", np.nan, np.nan, "left"
    if bd in JAK_CALLOUTS:
        tx_d, ty_d, ha_d = JAK_CALLOUTS[bd]
        lbl_d = f"{bd} (#{rk})"
    d_q_rows.append({
        "drug": bd,
        "rank": rk,
        "rna_rank": int(rw_d["lesion_rna_rank"]),
        "kc_rank": int(rw_d["kc_rank"]),
        "x": float(rw_d["lesion_rna_pct"]),
        "y": float(rw_d["lesion_scp_pct"]),
        "kc_scp": float(rw_d["pred_phosphosite_colz_reversal_score"]),
        "kc_rna": float(rw_d["rna_colz_reversal_score"]),
        "category": cat_nm,
        "color": cat_col,
        "label": lbl_d,
        "tx": tx_d,
        "ty": ty_d,
        "ha": ha_d,
        "auroc_lesion_scp": auc_sk_s,
        "auroc_lesion_rna": auc_sk_m,
        "auroc_kc_scp": auc_kc_s,
        "auroc_kc_rna": auc_kc_m,
    })
# Order categories so JAKi is first in top bar and plotted on top
cat_ord = {"JAKi": 0, "TKI": 1, "Other": 2}
df_dq = pd.DataFrame(d_q_rows).sort_values("category", key=lambda s: s.map(cat_ord)).reset_index(drop=True)
df_dq.to_csv(D / "D_tahoe.tsv", sep="\t", index=False)
# === ZERO-SHOT FLT4/VEGFR3 + ROUTINE H&E VIRTUAL PHOSPHO PANELS (E, F, G) ===
C_NAVY = "#2B6CB0"
C_TEAL = "#1F9D8B"
def _fmt_p_short(pv):
    pv = float(pv)
    if pv < 1e-4:
        exp = int(np.floor(np.log10(pv)))
        mant = pv / (10 ** exp)
        sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"{mant:.1f}×10{sup}"
    if pv < 0.01:
        return f"{pv:.4f}"
    return f"{pv:.3f}" if pv < 0.05 else f"{pv:.2f}"

t_q903 = fs.table("Fig7e_FLT4_RCT_903_Quadrants")
t_mf   = fs.table("Fig7e_FLT4_RCT_MultiForest")
t_kcox = fs.table("Fig7g_FLT4_KIRC_HE_Cox")

# Panel E left: 903-patient RCT 4 quadrants + Discordant interaction + 2-Receptor Sunitinib (p-VEGFR3 + p-FGFR1)
q_label_map = {
    "FLT4 mRNA High / p-VEGFR3 Low (Lymphatic-confounded)": "RNA-Hi / Pho-Lo",
    "FLT4 mRNA Low / p-VEGFR3 High (Angiogenic-active)":   "RNA-Lo / Pho-Hi",
    "FLT4 mRNA Low / p-VEGFR3 Low (Dual-low)":              "Dual-low",
    "FLT4 mRNA High / p-VEGFR3 High (Dual-high)":           "Dual-high",
    "Discordant interaction (Pho-Hi vs RNA-Hi)":            "Discordant int.",
}
e_quad_rows = []
for r in t_q903.itertuples():
    lbl = q_label_map[str(r.quadrant)]
    is_int = (str(r.group) == "Interaction")
    col = C_CRIMSON if (float(r.p) < 0.05 and float(r.combo_vs_sun_hr) < 1.0) else (C_NAVY if is_int else C_SLATE)
    e_quad_rows.append({
        "item": lbl, "nev": f"{int(r.n)}/{int(r.events)}",
        "hr": float(r.combo_vs_sun_hr), "lo": float(r.ci_lo), "hi": float(r.ci_hi),
        "p_val": float(r.p), "p_text": _fmt_p_short(r.p),
        "color": col, "pool": 1 if is_int else 0, "gcol": col,
    })
# Append 2-Receptor Sunitinib orthogonal model rows from t_mf
t_two = t_mf[t_mf["section"] == "Two_Receptor"]
if len(t_two)!=2 or sum("VEGFR3" in str(x) for x in t_two.item)!=1 or sum("FGFR1" in str(x) for x in t_two.item)!=1:
    raise ValueError("Unexpected two-receptor model")
for r in t_two.itertuples():
    is_vegf = "VEGFR3" in str(r.item)
    lbl = "Sun. 2-Rec: p-VEGFR3" if is_vegf else "Sun. 2-Rec: p-FGFR1"
    col = C_TEAL if is_vegf else C_CRIMSON
    e_quad_rows.append({
        "item": lbl, "nev": f"{int(r.n)}/{int(r.events)}",
        "hr": float(r.hr), "lo": float(r.ci_lo), "hi": float(r.ci_hi),
        "p_val": float(r.p), "p_text": _fmt_p_short(r.p),
        "color": col, "pool": 1, "gcol": col,
    })
pd.DataFrame(e_quad_rows).to_csv(D / "E_quad.tsv", sep="\t", index=False)
# Panel G top: TCGA-KIRC head-to-head multivariable OS Cox (n=447), explicitly labeled H&E p-Y1230/31
g_kirc_rows = []
expected={"he_ptyr_z","flt4_z","KDR","FLT1","lec_rna","stage_num","grade_num"}
if len(t_kcox)!=len(expected) or set(t_kcox.term)!=expected:
    raise ValueError("Unexpected KIRC terms")
for r in t_kcox.itertuples():
    tm = str(r.term)
    lbl = "H&E p-Y1230/31" if tm == "he_ptyr_z" else str(r.label)
    col = C_CRIMSON if tm == "he_ptyr_z" else (C_TEAL if tm == "flt4_z" else (C_NAVY if float(r.p) < 0.05 else C_SLATE))
    row_kirc = {
        "item": lbl,
        "hr": float(r.hr), "lo": float(r.ci_lo), "hi": float(r.ci_hi),
        "p_val": float(r.p), "p_text": _fmt_p_short(r.p),
        "color": col, "pool": 1 if tm in ("he_ptyr_z", "flt4_z") else 0, "gcol": col,
    }
    if hasattr(r, "n") and pd.notna(r.n):
        row_kirc["n"] = int(r.n)
    g_kirc_rows.append(row_kirc)
pd.DataFrame(g_kirc_rows).to_csv(D / "G_kirc_cox.tsv", sep="\t", index=False)
# Register cross-panel inputs for the receptor comparison.
egfr = fs.table("FigS19_EGFR_WT_DrugPotency")
potency = egfr.loc[egfr.module == "EGFR_HER"].pivot(index="drug", columns="score_method", values="delta_lnIC50_other_minus_high")
cols = ["Target_Kinase_mRNA", "SCP2000_091c6ea2_F0_parent", "SCP2000_091c6ea2_Y_total"]
if len(potency) != 6 or not np.isfinite(potency[cols]).all().all():
    raise ValueError("Incomplete EGFR/HER potency data")
if df_rtk30.pct_unactivated_ms_among_high_mrna.notna().sum() != 29:
    raise ValueError("Unexpected number of evaluable receptors")
potency[cols].to_csv(STAGED / "egfr_potency_summary.tsv", sep="\t")

# Export all registered panel TSVs referenced by Fig7/LAYOUT.tsv and render_target_stories.py into Fig7/data/
df_rtk30.to_csv(D / "A_cptac_30_29_rtks.tsv", sep="\t", index=False)
t7a_pdxe.to_csv(D / "Fig7a_PDXE_10_IGF1R_Vivo.tsv", sep="\t", index=False)
t7a_gt.to_csv(D / "Fig7a_Measured_Phospho_GT.tsv", sep="\t", index=False)
t7a_pt.to_csv(D / "Fig7a_ISPY2_Ganitumab_PerPatient.tsv", sep="\t", index=False)
t7a_quad.to_csv(D / "Fig7a_ISPY2_3Way_Quadrants.tsv", sep="\t", index=False)
t_egfr_rppa.to_csv(D / "Fig7c_D1_RPPA_Validation.tsv", sep="\t", index=False)
t_egfr_cr.to_csv(D / "H_egfr_wt_crispr_chain.tsv", sep="\t", index=False)
df_sjs_pt.to_csv(D / "Fig7b_SJSTEN_PerSample_Grad.tsv", sep="\t", index=False)
df_7d_feat.to_csv(D / "Fig7d_TEN_Proteomics_PerFeature.tsv", sep="\t", index=False)
t7e_pc.to_csv(D / "Fig7e_18Cohorts_PerCohort.tsv", sep="\t", index=False)
t7e_pl.to_csv(D / "Fig7e_18Cohorts_Pooled.tsv", sep="\t", index=False)
t7f_vis5.to_csv(D / "Fig7f_FLT4_Visium_5Slides.tsv", sep="\t", index=False)
t7f_pdxe_pm.to_csv(D / "Fig7f_PDXE_Infigratinib_PerModel.tsv", sep="\t", index=False)

# Stage companion curated TSVs (WT line matrix and KM step curves) from unpacked Source Data roots when available
_panels_tsv = fs._resolve_panels_tsv()
_sd_roots = []
for _env_k in ("SCP2000_SOURCE_DATA_ROOT", "FS_PANELS_ROOT", "REPRO_DATA_DIR", "SCP2000_DATA_ROOT"):
    _ev = os.path.expandvars(os.environ.get(_env_k, "").strip())
    if _ev:
        _sd_roots.append(Path(_ev).expanduser().resolve())
for _comp_panel, _comp_fname in (
    ("F", "Fig7c_D1_WT_Line_Scores.tsv"),
    ("L", "H_km_sunitinib_514.tsv"),
    ("L", "H_km_discordant.tsv"),
    ("Q", "J_km_pantcga_he_288.tsv"),
):
    _dst = D / _comp_fname
    if not _dst.is_file():
        _src = fs._resolve_registered_data_file(
            _comp_fname, _panels_tsv, figure="Fig7", data_filename=_comp_fname, panel_id=Path(_comp_fname).stem
        )
        if not _src.is_file():
            _stem_c = Path(_comp_fname).stem
            _cands_c = (
                f"Fig7_{_comp_panel}_{_comp_fname}",
                f"Fig7_{_comp_fname}",
                _comp_fname,
                f"Fig7_{_comp_panel}_{_stem_c}"[:31] + ".tsv",
            )
            for _rt in _sd_roots:
                for _sub in (_rt / "curated_panels", _rt / "Fig7" / "data", _rt / "figures" / "Fig7" / "data", _rt):
                    if not _sub.is_dir():
                        continue
                    for _nm in _cands_c:
                        _cand = _sub / _nm
                        if _cand.is_file():
                            _src = _cand
                            break
                    if _src.is_file():
                        break
                if _src.is_file():
                    break
        if _src.is_file() and _src.resolve() != _dst.resolve():
            shutil.copy2(_src, _dst)

# This renderer uses no optional title or badge overrides.
(D / "PANEL_META.json").write_text("{}\n",encoding="utf-8")
if not fs.write_used_tables():
    raise RuntimeError("Missing Fig7 source record")
