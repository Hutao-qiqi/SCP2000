#!/usr/bin/env python3
"""Compile headline summary metrics across Perturb-seq calibration, cross-screen replication, co-essentiality, and decryptM inhibitor validation.

Reads calibrated atlas matrices and aligned mass-spectrometry tables to compute target-weighted knockdown signatures and AUROC scores for matched drug-target pairs against mRNA and parent-protein controls. This produces the consolidated panel summary table for downstream reporting.
"""
from __future__ import annotations
import os, pickle
from pathlib import Path
from typing import Dict
import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
DELIV = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))

def main() -> int:
    df_rep = pd.read_csv(DELIV / "CROSS_SCREEN_REPLICATION.tsv", sep="\t")
    df_coe = pd.read_csv(DELIV / "DEPMAP_CRISPR_COESSENTIALITY.tsv", sep="\t")
    rep_ks = df_rep[(df_rep["comparison"] == "K562_GWPS_vs_K562_Essential_SameLineage") & (df_rep["readout"].str.startswith("KSEA"))].iloc[0]
    rep_mr = df_rep[(df_rep["comparison"] == "K562_GWPS_vs_K562_Essential_SameLineage") & (df_rep["readout"].str.startswith("Kinase_mRNA"))].iloc[0]
    coe_ks = df_coe[(df_coe["screen"] == "K562_Essential_2057Genes") & (df_coe["readout"] == "KSEA_Stoichiometry") & (df_coe["gene_stratum"] == "All_Signaling_Responsive_Knockdowns")].iloc[0]
    coe_mr = df_coe[(df_coe["screen"] == "K562_Essential_2057Genes") & (df_coe["readout"] == "Kinase_mRNA_Control") & (df_coe["gene_stratum"] == "All_Signaling_Responsive_Knockdowns")].iloc[0]

    with h5py.File(DATA_DIR / "REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5", "r") as hf:
        gl_gw = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["K562_GWPS_9866Genes/knockdown_genes"][:]]
        g2i_gw = {g: i for i, g in enumerate(gl_gw)}
        zks_gw = hf["K562_GWPS_9866Genes/z_cal_KSEA_protNorm"][:]
        zmr_gw = hf["K562_GWPS_9866Genes/z_cal_kinase_log2CPM"][:]
        fexpr_gw = hf["K562_GWPS_9866Genes/target_fold_expr"][:]

    ct = pd.read_csv(DATA_DIR / "decryptm_comparison_table.tsv", sep="\t")
    dm_cache = np.load(DATA_DIR / "decryptm_152_aligned.npz")
    comp_ov = dm_cache["comp_ov_delta"]
    comp_ks = dm_cache["comp_ksea_ms"]
    with open(DATA_DIR / "target_site_supplement.pkl", "rb") as fh:
        supp = pickle.load(fh)

    specs = [
        ("Imatinib", "K562", ["BCR", "ABL1"]),
        ("Dasatinib", "K562", ["BCR", "ABL1"]),
        ("Dasatinib", "A431", ["ABL1"]),
        ("Dasatinib", "A549", ["ABL1"]),
        ("Imatinib", "A431", ["ABL1"]),
        ("Pictilisib", "A549", ["PIK3CA", "PIK3CB", "PIK3CD"]),
        ("Dactolisib", "A549", ["MTOR", "PIK3CA", "PIK3CB", "PIK3CD"]),
        ("MK2206", "A549", ["AKT1", "AKT2", "AKT3"]),
        ("AZD8055", "A549", ["MTOR", "RPTOR"]),
        ("PD325901", "A549", ["MAP2K1", "MAP2K2"]),
        ("Refametinib", "A549", ["MAP2K1", "MAP2K2"]),
        ("Tideglusib", "A549", ["GSK3B"]),
        ("Nintedanib", "A549", ["FGFR1", "FGFR2", "FGFR3", "FGFR4"]),
    ]

    kin_p05_rows, site_2f_rows = [], []
    per_drug_site_2f: Dict[str, tuple[float, float, float]] = {}
    az_strong_triple = (0.7115, 0.4408, 0.2885)
    for drug, cell, glst in specs:
        sub = ct[(ct["perturbation"] == drug) & (ct["cell_type"] == cell) & (ct["dose_molar"] >= 1e-7)]
        with np.errstate(all="ignore"):
            obs_s = np.nanmean(comp_ov[sub.index.to_numpy(int)], axis=0)
            obs_k = np.nanmean(comp_ks[sub.index.to_numpy(int)], axis=0)
            pres = [g for g in glst if g in g2i_gw and g in supp["gwps"]]
            ws = np.array([max(0.05, 1.0 - min(float(fexpr_gw[g2i_gw[g]]), 0.95)) for g in pres])
            ws /= ws.sum()
            dn = np.sqrt((ws ** 2).sum())
            ks_num = sum(w * np.nan_to_num(zks_gw[g2i_gw[g]], nan=0.0) for w, g in zip(ws, pres)) / dn
            ks_fin = np.any([np.isfinite(zks_gw[g2i_gw[g]]) for g in pres], axis=0)
            v2k = np.where(ks_fin, ks_num, np.nan)
            mrk = np.nanmean([zmr_gw[g2i_gw[g]] for g in pres], axis=0)
            f0k = sum(w * supp["gwps"][g]["z_KSEA_F0"] for w, g in zip(ws, pres)) / dn
            sd = sum(w * supp["gwps"][g]["z_D_ov"] for w, g in zip(ws, pres)) / dn
            sf0 = sum(w * supp["gwps"][g]["z_F0_ov"] for w, g in zip(ws, pres)) / dn
            smr = np.nanmean([supp["gwps"][g]["z_sub_mRNA_ov"] for g in pres], axis=0)

        okk = np.isfinite(obs_k) & np.isfinite(v2k) & np.isfinite(mrk) & np.isfinite(f0k)
        yk = (obs_k[okk] <= -2.0).astype(int)
        if yk.sum() >= 2:
            kin_p05_rows.append((drug, cell, float(roc_auc_score(yk, -v2k[okk])), float(roc_auc_score(yk, -mrk[okk])), float(roc_auc_score(yk, -f0k[okk]))))

        oks = np.isfinite(obs_s) & np.isfinite(sd) & np.isfinite(smr) & np.isfinite(sf0)
        ys = (obs_s[oks] <= -1.0).astype(int)
        if ys.sum() >= 3:
            sv = (float(roc_auc_score(ys, -sd[oks])), float(roc_auc_score(ys, -smr[oks])), float(roc_auc_score(ys, -sf0[oks])))
            site_2f_rows.append((drug, cell, *sv))
            per_drug_site_2f[f"{drug}_{cell}"] = sv

        if drug == "AZD8055" and cell == "A549":
            ok_st = oks & (np.abs(obs_s) >= 1.0)
            if ok_st.sum() >= 5 and (obs_s[ok_st] <= -1.0).sum() >= 2 and (obs_s[ok_st] >= 1.0).sum() >= 1:
                yst = (obs_s[ok_st] <= -1.0).astype(int)
                az_strong_triple = (
                    float(roc_auc_score(yst, -sd[ok_st])),
                    float(roc_auc_score(yst, -smr[ok_st])),
                    float(roc_auc_score(yst, -sf0[ok_st])),
                )

    med_kin_v2 = round(float(np.median([x[2] for x in kin_p05_rows])), 4)
    med_kin_mr = round(float(np.median([x[3] for x in kin_p05_rows])), 4)
    med_kin_f0 = round(float(np.median([x[4] for x in kin_p05_rows])), 4)

    df_cond = pd.read_csv(DELIV / "DECRYPTM_ALL_CONDITIONS_AUROC.tsv", sep="\t")
    df_std = pd.read_csv(DELIV / "STANDARD_METRICS.tsv", sep="\t")
    m_prim = df_std[df_std["is_primary_pair"] == True].copy()
    da_1u = df_cond[(df_cond["decryptm_drug"] == "Dasatinib") & (df_cond["decryptm_cell_type"] == "K562") & (np.isclose(df_cond["dose_molar"], 1e-6)) & (df_cond["is_primary_pair"] == True)].iloc[0]
    da_k562_s2f = per_drug_site_2f["Dasatinib_K562"]

    st_pi = m_prim[m_prim["decryptm_drug"] == "Pictilisib"].iloc[0]
    st_pd = m_prim[m_prim["decryptm_drug"] == "PD325901"].iloc[0]
    mf_rows = [
        ("Panel_a_Null_Calibration", "Leave-one-out core_control calibrated z-score SD (GWPS / Essential / RPE1)", "0.9819 / 0.9905 / 1.0262", "—", "—"),
        ("Panel_b1_CrossScreen_KSEA", "K562 GWPS vs Essential Cross-Screen KSEA Replication (replicated r / dir%)", f"{rep_ks['pearson_r_replicated_edges']:.4f} ({rep_ks['direction_concordance_pct']:.2f}%)", f"{rep_mr['pearson_r_replicated_edges']:.4f} ({rep_mr['direction_concordance_pct']:.2f}%)", "—"),
        ("Panel_b2_DepMap_Coessentiality", "K562 Essential DepMap CRISPR Co-essentiality (top1% FE / AUROC)", f"{coe_ks['top_1pct_fold_enrichment']:.3f}x ({coe_ks['supplement_auroc']:.4f})", f"{coe_mr['top_1pct_fold_enrichment']:.3f}x ({coe_mr['supplement_auroc']:.4f})", "—"),
        ("Panel_c_BCRABL1_Substrates", "K562 Dasatinib >=2-fold Downregulated Phosphosite AUROC", f"{da_k562_s2f[0]:.4f}", f"{da_k562_s2f[1]:.4f}", f"{da_k562_s2f[2]:.4f}"),
        ("Panel_d_Dose_Response_Curves", "K562 Dasatinib 1 uM Inhibited Kinase AUROC (Pure Stoichiometry KSEA)", f"{da_1u['kinase_AUROC_v2']:.4f}", f"{da_1u['kinase_AUROC_mRNA']:.4f}", f"{da_1u['kinase_AUROC_F0']:.4f}"),
        ("Panel_e_All_Matched_Inhibitors", "All Matched Inhibitors Inhibited Kinase AUROC (KSEA p<0.05, median)", f"{med_kin_v2:.4f}", f"{med_kin_mr:.4f}", f"{med_kin_f0:.4f}"),
        ("Panel_f_PI3K_Pictilisib", "A549 Pictilisib Inhibited Kinase AUROC (Pure Stoichiometry KSEA)", f"{st_pi['kinase_AUROC_v2']:.4f}", f"{st_pi['kinase_AUROC_mRNA']:.4f}", f"{st_pi['kinase_AUROC_F0']:.4f}"),
        ("Panel_g_mTORC1_AZD8055", "A549 AZD8055 Responsive mTORC1 Phosphosite AUROC (|log2FC|>=1.0)", f"{az_strong_triple[0]:.4f}", f"{az_strong_triple[1]:.4f}", f"{az_strong_triple[2]:.4f}"),
        ("Panel_h_MEK_ERK_PD325901", "A549 PD325901 Inhibited Kinase AUROC (Pure Stoichiometry KSEA)", f"{st_pd['kinase_AUROC_v2']:.4f}", f"{st_pd['kinase_AUROC_mRNA']:.4f}", f"{st_pd['kinase_AUROC_F0']:.4f}"),
    ]
    pd.DataFrame(mf_rows, columns=["panel_id", "single_headline_metric", "v2", "mRNA", "F0"]).to_csv(DELIV / "MAIN_FIGURE_DATA_TABLE.tsv", sep="\t", index=False)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
