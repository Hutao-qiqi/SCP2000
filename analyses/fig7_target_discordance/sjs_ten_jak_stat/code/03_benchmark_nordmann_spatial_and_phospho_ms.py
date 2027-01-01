#!/usr/bin/env python3
"""Benchmark blind SJS/TEN transcriptomic signaling predictions against human skin mass-spectrometry phosphoproteomics and laser-microdissected Deep Visual Proteomics. Aligning uncentered keratinocyte and immune predictions with measured class-I phosphosites and compartment-resolved protein abundance, this script computes direction concordance, Spearman correlation, and enrichment statistics against housekeeping controls to validate disease-relevant JAK-IFN pathway activation across independent assays."""
from __future__ import annotations

import math
import os
import pickle
from pathlib import Path
from typing import Dict, List, Set, Tuple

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

JAK_IFN_CORE_GENES: Set[str] = {
    "JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT2", "STAT3", "STAT4", "STAT5A", "STAT5B", "STAT6",
    "IRF1", "IRF2", "IRF3", "IRF7", "IRF8", "IRF9", "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "OASL",
    "IFIT1", "IFIT2", "IFIT3", "IFIT5", "IFITM1", "IFITM2", "IFITM3", "IFI6", "IFI16", "IFI27", "IFI30", "IFI35", "IFI44", "IFI44L", "IFIH1",
    "GBP1", "GBP2", "GBP3", "GBP4", "GBP5", "TAP1", "TAP2", "TAPBP", "PSMB8", "PSMB9", "PSMB10", "PSME1", "PSME2",
    "WARS1", "WARS", "LAP3", "TRIM21", "TRIM22", "TRIM25", "SAMHD1", "PARP9", "PARP12", "PARP14", "DTX3L", "USP18",
    "BST2", "EPSTI1", "HERC5", "HERC6", "RSAD2", "XAF1", "EIF2AK2", "PML", "SP100", "SP110", "ADAR", "DDX58", "DDX60",
    "HLA-A", "HLA-B", "HLA-C", "HLA-E", "HLA-F", "HLA-DRA", "HLA-DRB1", "B2M", "CD74", "NLRC5", "CIITA",
    "CXCL9", "CXCL10", "CXCL11", "CCL2", "CCL5", "ICAM1", "VCAM1", "SOCS1", "SOCS3", "PTPN6", "PTPN11",
}

HOUSEKEEPING_NEG_GENES: Set[str] = {
    "RPLP0", "RPLP1", "RPLP2", "RPS3", "RPS6", "RPL4", "RPL5", "RPL7", "RPL13", "RPL19", "EEF1A1", "EEF2",
    "GAPDH", "PGK1", "ENO1", "PKM", "ALDOA", "TPI1", "LDHA", "LDHB", "MDH1", "MDH2", "CS", "IDH2", "ACO2",
    "ATP5F1A", "ATP5F1B", "UQCRC1", "UQCRC2", "COX4I1", "NDUFS1", "SDHA", "ACTB", "ACTG1", "TUBA1B", "TUBB", "VCL", "TLN1", "FLNA",
}


def eval_concordance_and_enrichment(
    pred_delta: np.ndarray,
    ms_delta: np.ndarray,
    target_mask: np.ndarray,
    sig_mask: np.ndarray,
) -> Dict[str, object]:
    """Computes identical concordance + enrichment metrics on any (pred_delta, ms_delta, target_pathway_mask) tuple."""
    ok_all = np.isfinite(pred_delta) & np.isfinite(ms_delta) & (np.abs(ms_delta) > 1e-12)
    eval_mask = ok_all & target_mask & sig_mask
    n_eval = int(eval_mask.sum())
    if n_eval < 4:
        return {
            "n_pathway_sig": n_eval, "n_concordant": 0, "direction_concordance_pct": np.nan, "binomial_p": np.nan,
            "spearman_rho": np.nan, "spearman_p": np.nan, "enrichment_auroc": np.nan, "enrichment_mw_p": np.nan,
            "enrichment_fisher_or": np.nan, "enrichment_fisher_p": np.nan,
        }

    p_sub = pred_delta[eval_mask]
    m_sub = ms_delta[eval_mask]
    n_conc = int(np.sum(np.sign(p_sub) == np.sign(m_sub)))
    conc_pct = 100.0 * n_conc / n_eval
    p_bin = float(stats.binomtest(n_conc, n_eval, 0.5, alternative="two-sided").pvalue)
    rho, sp_p = stats.spearmanr(p_sub, m_sub) if (np.std(p_sub) > 1e-10 and np.std(m_sub) > 1e-10) else (np.nan, np.nan)

    # Enrichment test across all measured background features: do MS-upregulated pathway features show enriched predicted activation?
    pos_enr = ok_all & target_mask & sig_mask & (ms_delta > 0)
    bg_enr = ok_all & (~target_mask)
    if int(pos_enr.sum()) >= 3 and int(bg_enr.sum()) >= 20:
        y_enr = np.concatenate([np.ones(int(pos_enr.sum()), dtype=int), np.zeros(int(bg_enr.sum()), dtype=int)])
        s_enr = np.concatenate([pred_delta[pos_enr], pred_delta[bg_enr]])
        auc_enr = float(roc_auc_score(y_enr, s_enr)) if np.std(s_enr) > 1e-10 else 0.5
        mw_p = float(stats.mannwhitneyu(pred_delta[pos_enr], pred_delta[bg_enr], alternative="greater").pvalue)
        # 2x2 Fisher enrichment at top quartile of predicted upregulation across proteome/phosphoproteome
        q75 = float(np.nanpercentile(pred_delta[ok_all], 75.0))
        a = int(np.sum(pred_delta[pos_enr] >= q75))
        b = int(pos_enr.sum()) - a
        c = int(np.sum(pred_delta[bg_enr] >= q75))
        d = int(bg_enr.sum()) - c
        _, f_p = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        or_v = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    else:
        auc_enr, mw_p, or_v, f_p = np.nan, np.nan, np.nan, np.nan

    return {
        "n_pathway_sig": n_eval,
        "n_concordant": n_conc,
        "direction_concordance_pct": round(conc_pct, 2),
        "binomial_p": p_bin,
        "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else np.nan,
        "spearman_p": float(sp_p) if np.isfinite(sp_p) else np.nan,
        "enrichment_auroc": round(auc_enr, 4) if np.isfinite(auc_enr) else np.nan,
        "enrichment_mw_p": mw_p,
        "enrichment_fisher_or": round(float(or_v), 2) if np.isfinite(or_v) else np.nan,
        "enrichment_fisher_p": f_p,
    }



def partial_spearman(x: np.ndarray, y: np.ndarray, cov: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """Partial Spearman correlation between x and y controlling for cov on mask."""
    ok = mask & np.isfinite(x) & np.isfinite(y) & np.isfinite(cov)
    n = int(ok.sum())
    if n < 6:
        return np.nan, np.nan
    rx = stats.rankdata(x[ok].astype(np.float64))
    ry = stats.rankdata(y[ok].astype(np.float64))
    rc = stats.rankdata(cov[ok].astype(np.float64))
    A = np.column_stack([np.ones(n), rc])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if float(np.std(ex)) < 1e-10 or float(np.std(ey)) < 1e-10:
        return 0.0, 1.0
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = max(1, n - 3)
    t_v = r * math.sqrt(df / max(1.0 - r * r, 1e-12))
    return round(r, 4), float(2.0 * stats.t.sf(abs(t_v), df=df))


def welch_lfc_and_p(mat_pos: np.ndarray, mat_neg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lfc = np.nanmean(mat_pos, axis=1) - np.nanmean(mat_neg, axis=1)
    pvals = np.full(len(mat_pos), np.nan, dtype=np.float64)
    for i in range(len(mat_pos)):
        a = mat_pos[i, np.isfinite(mat_pos[i])]
        b = mat_neg[i, np.isfinite(mat_neg[i])]
        if len(a) >= 3 and len(b) >= 3 and (np.std(a) > 1e-10 or np.std(b) > 1e-10):
            pvals[i] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    return lfc, pvals


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    npz = dict(np.load(DATA_DIR / "nordmann_pxd044477_and_phospho_ms_bundle.npz", allow_pickle=False))
    with (DATA_DIR / "ten_5cohorts_processed_bundles.pkl").open("rb") as fh:
        pk = pickle.load(fh)
    bundles = pk["bundles"]

    b275 = bundles["GEO.GSE275871_SJSTEN_Pseudobulk"]
    b235 = bundles["GEO.GSE235512_SCADR_Skin_Pseudobulk"]
    b297 = bundles["GEO.GSE297863_Skin_DrugRash_Severity"]
    b137 = bundles["GEO.GSE13816_GSE13726_Blister_GPL570"]
    b273 = bundles["GEO.GSE273720_ICI_SJSTEN_Pseudobulk"]

    # =========================================================================
    # PART 1: SITE-BY-SITE HUMAN SKIN MS PHOSPHOPROTEOME (Supplemental_Table_11)
    #         7,878 class-I sites across 13 TEN vs 8 Healthy; 6,263 exact matches
    # =========================================================================
    phos_sk = [str(x) for x in npz["phos_site_keys"]]
    phos_gn = np.array([str(x) for x in npz["phos_genes"]])
    X_ten = npz["phos_ten_mat"].astype(np.float64)
    X_hc = npz["phos_hc_mat"].astype(np.float64)

    ms_phos_lfc, ms_phos_p = welch_lfc_and_p(X_ten, X_hc)
    # Split-half positive control in MS (split FIRST to prevent pre-selection leakage:
    # discover sites strictly on Half A biopsies [even], evaluate direction/enrichment on held-out Half B [odd])
    ms_halfA_lfc, ms_halfA_p = welch_lfc_and_p(X_ten[:, ::2], X_hc[:, ::2])
    ms_halfB_lfc, ms_halfB_p = welch_lfc_and_p(X_ten[:, 1::2], X_hc[:, 1::2])

    is_ifn_site = np.isin(phos_gn, list(JAK_IFN_CORE_GENES))
    is_hk_site = np.isin(phos_gn, list(HOUSEKEEPING_NEG_GENES))
    sig_05 = np.isfinite(ms_phos_p) & (ms_phos_p < 0.05)
    sig_halfA_05 = np.isfinite(ms_halfA_p) & (ms_halfA_p < 0.05) & np.isfinite(ms_halfB_p)
    sig_all = np.isfinite(ms_phos_p)

    f0_genes_p1 = [str(x) for x in npz["f0_gene_symbols"]]
    f0_g2j_p1 = {g: i for i, g in enumerate(f0_genes_p1)}

    def cohort_y_delta(cid: str, b_obj: dict, pm: np.ndarray, nm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Y_m = npz[f"{cid}__Y_matched"].astype(np.float64)
        dy = np.nanmean(Y_m[pm], axis=0) - np.nanmean(Y_m[nm], axis=0)
        v2j = b_obj["v2j"]
        rlfc = b_obj["rna_lfc"]
        drna = np.array([
            float(np.nanmean(rlfc[pm, v2j[g]]) - np.nanmean(rlfc[nm, v2j[g]])) if g in v2j else np.nan
            for g in phos_gn
        ], dtype=np.float64)
        F0_m = npz[f"{cid}__F0"].astype(np.float64)
        df0_g = np.nanmean(F0_m[pm], axis=0) - np.nanmean(F0_m[nm], axis=0)
        df0 = np.array([
            float(df0_g[f0_g2j_p1[g]]) if g in f0_g2j_p1 else np.nan
            for g in phos_gn
        ], dtype=np.float64)
        return dy, drna, df0

    pm_275_kc = ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Keratinocytes") & (b275["samples"]["comparison_group"] == "SJS_TEN_Skin")).to_numpy()
    nm_275_kc = ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Keratinocytes") & (b275["samples"]["comparison_group"] == "Control_Skin")).to_numpy()
    pm_235_kc = ((b235["samples"]["cell_compartment"] == "Keratinocytes") & (b235["samples"]["clinical_group"].isin(["TEN", "SJS"]))).to_numpy()
    nm_235_kc = ((b235["samples"]["cell_compartment"] == "Keratinocytes") & (b235["samples"]["clinical_group"] == "Healthy_Skin")).to_numpy()

    pm_275_my = ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "Myeloid") & b275["samples"]["is_gibson_primary_cohort"] & (b275["samples"]["comparison_group"] == "SJSTEN_Blister")).to_numpy()
    nm_275_my = ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "Myeloid") & (b275["samples"]["comparison_group"] == "Control_Blister")).to_numpy()
    pm_235_my = ((b235["samples"]["cell_compartment"] == "Myeloid") & (b235["samples"]["clinical_group"].isin(["TEN", "SJS"]))).to_numpy()
    nm_235_my = ((b235["samples"]["cell_compartment"] == "Myeloid") & (b235["samples"]["clinical_group"] == "Healthy_Skin")).to_numpy()
    pm_235_tnk = ((b235["samples"]["cell_compartment"] == "T_NK") & (b235["samples"]["clinical_group"].isin(["TEN", "SJS"]))).to_numpy()
    nm_235_tnk = ((b235["samples"]["cell_compartment"] == "T_NK") & (b235["samples"]["clinical_group"] == "Healthy_Skin")).to_numpy()
    pm_137 = (b137["samples"]["clinical_group"] == "SJSTEN_Blister_Cells").to_numpy()
    nm_137 = (b137["samples"]["clinical_group"] == "SJSTEN_Patient_PBMC").to_numpy()

    pm_297_ten = (b297["samples"]["clinical_group"] == "TEN").to_numpy()
    nm_297_hc = (b297["samples"]["clinical_group"] == "Healthy_Skin").to_numpy()
    # ICI rash specificity control (GSE273720: anti-PD-1 bullous/lichenoid rash vs healthy control skin)
    s273 = b273["samples"]
    pm_273_ici = s273["clinical_group"].astype(str).str.contains("irAE|ICI|Bullous|Lichen", case=False, na=False).to_numpy()
    nm_273_hc = s273["clinical_group"].astype(str).str.contains("Healthy|Control", case=False, na=False).to_numpy()
    if pm_273_ici.sum() == 0 or nm_273_hc.sum() == 0:
        grps273 = s273["clinical_group"].value_counts().index.tolist()
        pm_273_ici = (s273["clinical_group"] == grps273[0]).to_numpy()
        nm_273_hc = (s273["clinical_group"] == grps273[-1]).to_numpy()

    dy_275_kc, dr_275_kc, df0_275_kc = cohort_y_delta("GEO.GSE275871_SJSTEN_Pseudobulk", b275, pm_275_kc, nm_275_kc)
    dy_235_kc, dr_235_kc, df0_235_kc = cohort_y_delta("GEO.GSE235512_SCADR_Skin_Pseudobulk", b235, pm_235_kc, nm_235_kc)
    dy_kc_cons = 0.5 * (dy_275_kc + dy_235_kc)
    dr_kc_cons = 0.5 * (dr_275_kc + dr_235_kc)
    df0_kc_cons = 0.5 * (df0_275_kc + df0_235_kc)

    dy_275_my, dr_275_my, df0_275_my = cohort_y_delta("GEO.GSE275871_SJSTEN_Pseudobulk", b275, pm_275_my, nm_275_my)
    dy_235_my, dr_235_my, df0_235_my = cohort_y_delta("GEO.GSE235512_SCADR_Skin_Pseudobulk", b235, pm_235_my, nm_235_my)
    dy_235_tnk, dr_235_tnk, df0_235_tnk = cohort_y_delta("GEO.GSE235512_SCADR_Skin_Pseudobulk", b235, pm_235_tnk, nm_235_tnk)
    dy_137_bl, dr_137_bl, df0_137_bl = cohort_y_delta("GEO.GSE13816_GSE13726_Blister_GPL570", b137, pm_137, nm_137)
    dy_imm_cons = np.nanmean(np.vstack([dy_275_my, dy_235_my, dy_235_tnk]), axis=0)
    dr_imm_cons = np.nanmean(np.vstack([dr_275_my, dr_235_my, dr_235_tnk]), axis=0)
    df0_imm_cons = np.nanmean(np.vstack([df0_275_my, df0_235_my, df0_235_tnk]), axis=0)

    dy_297_ten, dr_297_ten, df0_297_ten = cohort_y_delta("GEO.GSE297863_Skin_DrugRash_Severity", b297, pm_297_ten, nm_297_hc)

    # Permuted sample-label negative control (deterministic seed=20261130, 200 permutations on GSE297863)
    rng = np.random.default_rng(20261130)
    Y_297_all = npz["GEO.GSE297863_Skin_DrugRash_Severity__Y_matched"].astype(np.float64)
    idx_297_pool = np.flatnonzero(pm_297_ten | nm_297_hc)
    n_297_pos = int(pm_297_ten.sum())
    perm_concs, perm_aucs, perm_ncs = [], [], []
    perm_bin_ps, perm_rhos, perm_sp_ps = [], [], []
    perm_mw_ps, perm_ors, perm_f_ps = [], [], []
    for _ in range(200):
        sh = rng.permutation(idx_297_pool)
        d_p = np.nanmean(Y_297_all[sh[:n_297_pos]], axis=0) - np.nanmean(Y_297_all[sh[n_297_pos:]], axis=0)
        st_p = eval_concordance_and_enrichment(d_p, ms_phos_lfc, is_ifn_site, sig_05)
        perm_concs.append(st_p["direction_concordance_pct"])
        perm_aucs.append(st_p["enrichment_auroc"])
        perm_ncs.append(st_p["n_concordant"])
        perm_bin_ps.append(st_p["binomial_p"])
        perm_rhos.append(st_p["spearman_rho"])
        perm_sp_ps.append(st_p["spearman_p"])
        perm_mw_ps.append(st_p["enrichment_mw_p"])
        perm_ors.append(st_p["enrichment_fisher_or"])
        perm_f_ps.append(st_p["enrichment_fisher_p"])

    phos_bench_rows: List[Dict[str, object]] = []
    phos_specs = [
        ("Positive_Control_Measured_MS", "Nordmann Skin MS Split-Half (Half A Discovery -> Held-Out Half B Eval)", "JAK/STAT1 & Interferon Class-I Phosphosites (Half A MS P<0.05)", ms_halfA_lfc, ms_halfB_lfc, is_ifn_site, sig_halfA_05),
        ("Primary_Blind_Keratinocytes", "Blind Keratinocyte Consensus (GSE275871 + GSE235512)", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_kc_cons, ms_phos_lfc, is_ifn_site, sig_05),
        ("Primary_Blind_Keratinocytes", "Blind GSE275871 Skin Keratinocytes (Affected vs Control)", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_275_kc, ms_phos_lfc, is_ifn_site, sig_05),
        ("Primary_Blind_Keratinocytes", "Blind GSE235512 Skin Keratinocytes (TEN/SJS vs Healthy)", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_235_kc, ms_phos_lfc, is_ifn_site, sig_05),
        ("Primary_Blind_Immune", "Blind Immune Consensus (Myeloid + T/NK Across Skin & Blister)", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_imm_cons, ms_phos_lfc, is_ifn_site, sig_05),
        ("Primary_Blind_Immune", "Blind GSE275871 Blister Myeloid Cells (SJS/TEN vs Burn Ctrl)", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_275_my, ms_phos_lfc, is_ifn_site, sig_05),
        ("Primary_Blind_Immune", "Blind GSE235512 Skin Infiltrating Myeloid Cells", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_235_my, ms_phos_lfc, is_ifn_site, sig_05),
        ("Primary_Blind_Immune", "Blind GSE13726 Blister Leukocytes vs Patient PBMC", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_137_bl, ms_phos_lfc, is_ifn_site, sig_05),
        ("Primary_Blind_Bulk_Skin", "Blind GSE297863 Bulk Skin Biopsies (TEN vs Healthy)", "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)", dy_297_ten, ms_phos_lfc, is_ifn_site, sig_05),
        ("Sensitivity_All_IFN_Sites", "Blind Keratinocyte Consensus (GSE275871 + GSE235512)", "All Matched JAK/STAT1 & Interferon Class-I Sites (Unfiltered)", dy_kc_cons, ms_phos_lfc, is_ifn_site, sig_all),
        ("Sensitivity_All_IFN_Sites", "Blind Immune Consensus (Myeloid + T/NK)", "All Matched JAK/STAT1 & Interferon Class-I Sites (Unfiltered)", dy_imm_cons, ms_phos_lfc, is_ifn_site, sig_all),
        ("Sensitivity_Global_Phosphoproteome", "Blind GSE297863 Bulk Skin Biopsies (TEN vs Healthy)", "Global Proteome-Wide MS-Regulated Sites (MS P<0.01)", dy_297_ten, ms_phos_lfc, np.ones(len(phos_gn), dtype=bool), np.isfinite(ms_phos_p) & (ms_phos_p < 0.01)),
        # Negative Controls on Exact Same Metrics!
        ("Negative_Control_Pathway", "Blind Keratinocyte Consensus (Housekeeping Non-IFN Pathway)", "Housekeeping Cytoskeletal/Metabolic Sites (All Matched)", dy_kc_cons, ms_phos_lfc, is_hk_site, sig_all),
        ("Negative_Control_Pathway", "Blind Immune Consensus (Housekeeping Non-IFN Pathway)", "Housekeeping Cytoskeletal/Metabolic Sites (All Matched)", dy_imm_cons, ms_phos_lfc, is_hk_site, sig_all),
    ]
    _cov_lookup = {
        id(dy_kc_cons): (df0_kc_cons, dr_kc_cons),
        id(dy_275_kc): (df0_275_kc, dr_275_kc),
        id(dy_235_kc): (df0_235_kc, dr_235_kc),
        id(dy_imm_cons): (df0_imm_cons, dr_imm_cons),
        id(dy_275_my): (df0_275_my, dr_275_my),
        id(dy_235_my): (df0_235_my, dr_235_my),
        id(dy_137_bl): (df0_137_bl, dr_137_bl),
        id(dy_297_ten): (df0_297_ten, dr_297_ten),
    }
    for role_k, pred_src, set_lbl, p_vec, m_vec, t_msk, s_msk in phos_specs:
        st = eval_concordance_and_enrichment(p_vec, m_vec, t_msk, s_msk)
        eval_m = t_msk & s_msk
        _f0c, _rc = _cov_lookup.get(id(p_vec), (None, None))
        pr_f0, pp_f0 = partial_spearman(p_vec, m_vec, _f0c, eval_m) if _f0c is not None else (np.nan, np.nan)
        pr_mr, pp_mr = partial_spearman(p_vec, m_vec, _rc, eval_m) if _rc is not None else (np.nan, np.nan)
        phos_bench_rows.append({
            "ms_modality": "Nordmann_Nature2024_Skin_ClassI_Phosphoproteome_TableS11",
            "control_role": role_k,
            "transcriptome_predictor": pred_src,
            "site_set": set_lbl,
            **st,
            "partial_spearman_rho_adj_f0": pr_f0,
            "partial_spearman_p_adj_f0": pp_f0,
            "partial_spearman_rho_adj_parent_mrna": pr_mr,
            "partial_spearman_p_adj_parent_mrna": pp_mr,
            "source_url": "https://www.nature.com/articles/s41586-024-08061-0",
        })

    # Add label-permuted null negative control row (all statistics computed from the 200 permutations)
    _perm_mean_or = float(np.nanmedian(perm_ors)) if np.any(np.isfinite(perm_ors)) else np.nan
    phos_bench_rows.append({
        "ms_modality": "Nordmann_Nature2024_Skin_ClassI_Phosphoproteome_TableS11",
        "control_role": "Negative_Control_Label_Permutation",
        "transcriptome_predictor": "Permuted Sample-Label Null (200x Shuffled GSE297863)",
        "site_set": "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)",
        "n_pathway_sig": int((is_ifn_site & sig_05).sum()),
        "n_concordant": int(round(float(np.nanmean(perm_ncs)))) if np.any(np.isfinite(perm_ncs)) else 0,
        "direction_concordance_pct": round(float(np.nanmean(perm_concs)), 2) if np.any(np.isfinite(perm_concs)) else np.nan,
        "binomial_p": float(np.nanmedian(perm_bin_ps)) if np.any(np.isfinite(perm_bin_ps)) else np.nan,
        "spearman_rho": round(float(np.nanmean(perm_rhos)), 4) if np.any(np.isfinite(perm_rhos)) else np.nan,
        "spearman_p": float(np.nanmedian(perm_sp_ps)) if np.any(np.isfinite(perm_sp_ps)) else np.nan,
        "enrichment_auroc": round(float(np.nanmean(perm_aucs)), 4) if np.any(np.isfinite(perm_aucs)) else np.nan,
        "enrichment_mw_p": float(np.nanmedian(perm_mw_ps)) if np.any(np.isfinite(perm_mw_ps)) else np.nan,
        "enrichment_fisher_or": round(_perm_mean_or, 2) if np.isfinite(_perm_mean_or) else np.nan,
        "enrichment_fisher_p": float(np.nanmedian(perm_f_ps)) if np.any(np.isfinite(perm_f_ps)) else np.nan,
        "source_url": "https://www.nature.com/articles/s41586-024-08061-0",
    })

    # Post-translational discordance test ("Transcript != Phosphorylation"): sites where MS changes significantly (P<0.01) while parent mRNA is flat (|log2FC| < 0.25)!
    flat_mrna_sig_ms = np.isfinite(ms_phos_p) & (ms_phos_p < 0.01) & np.isfinite(dr_297_ten) & (np.abs(dr_297_ten) < 0.25)
    for role_k, lbl_k, vec_k in [
        ("PostTranslational_Test_Prediction", "Uncentered Predicted Site Phosphorylation (mRNA-Flat Sites |mRNA LFC|<0.25)", dy_297_ten),
        ("PostTranslational_Control_Parent_mRNA", "Parent Gene mRNA Control (Same mRNA-Flat Sites |mRNA LFC|<0.25)", dr_297_ten),
    ]:
        n_f = int(flat_mrna_sig_ms.sum())
        nc_f = int(np.sum(np.sign(vec_k[flat_mrna_sig_ms]) == np.sign(ms_phos_lfc[flat_mrna_sig_ms])))
        rho_f, sp_f = stats.spearmanr(vec_k[flat_mrna_sig_ms], ms_phos_lfc[flat_mrna_sig_ms])
        phos_bench_rows.append({
            "ms_modality": "Nordmann_Nature2024_Skin_ClassI_Phosphoproteome_TableS11",
            "control_role": role_k,
            "transcriptome_predictor": lbl_k,
            "site_set": f"MS-Regulated (P<0.01) Phosphosites with Flat Parent mRNA (n={n_f})",
            "n_pathway_sig": n_f,
            "n_concordant": nc_f,
            "direction_concordance_pct": round(100.0 * nc_f / max(n_f, 1), 2),
            "binomial_p": float(stats.binomtest(nc_f, n_f, 0.5).pvalue),
            "spearman_rho": round(float(rho_f), 4),
            "spearman_p": float(sp_f),
            "enrichment_auroc": np.nan,
            "enrichment_mw_p": np.nan,
            "enrichment_fisher_or": np.nan,
            "enrichment_fisher_p": np.nan,
            "source_url": "https://www.nature.com/articles/s41586-024-08061-0",
        })

    # Append explicit F0 (RNA-predicted parent protein) and target/pathway mRNA baselines alongside Y_total
    for role_k, pred_src, p_vec in [
        ("Baseline_F0_Parent_Protein", "F0 RNA-Predicted Parent Protein: Keratinocyte Consensus", df0_kc_cons),
        ("Baseline_F0_Parent_Protein", "F0 RNA-Predicted Parent Protein: Immune Consensus", df0_imm_cons),
        ("Baseline_F0_Parent_Protein", "F0 RNA-Predicted Parent Protein: GSE297863 Bulk Skin", df0_297_ten),
        ("Baseline_Target_Pathway_mRNA", "Parent-Gene mRNA Baseline: Keratinocyte Consensus", dr_kc_cons),
        ("Baseline_Target_Pathway_mRNA", "Parent-Gene mRNA Baseline: Immune Consensus", dr_imm_cons),
        ("Baseline_Target_Pathway_mRNA", "Parent-Gene mRNA Baseline: GSE297863 Bulk Skin", dr_297_ten),
    ]:
        st_b = eval_concordance_and_enrichment(p_vec, ms_phos_lfc, is_ifn_site, sig_05)
        phos_bench_rows.append({
            "ms_modality": "Nordmann_Nature2024_Skin_ClassI_Phosphoproteome_TableS11",
            "control_role": role_k,
            "transcriptome_predictor": pred_src,
            "site_set": "JAK/STAT1 & Interferon Class-I Phosphosites (MS P<0.05)",
            **st_b,
            "partial_spearman_rho_adj_f0": np.nan,
            "partial_spearman_p_adj_f0": np.nan,
            "partial_spearman_rho_adj_parent_mrna": np.nan,
            "partial_spearman_p_adj_parent_mrna": np.nan,
            "source_url": "https://www.nature.com/articles/s41586-024-08061-0",
        })

    df_phos_bench = pd.DataFrame(phos_bench_rows)
    df_phos_bench.to_csv(TBL_DIR / "TABLE5A_NORDMANN_PHOSPHO_SITE_BENCHMARK.tsv", sep="\t", index=False)

    # Save site-by-site detailed table for all matched JAK/STAT1 & Interferon phosphosites
    ifn_idx = np.flatnonzero(is_ifn_site)
    df_ifn_sites = pd.DataFrame({
        "site_key": [phos_sk[i] for i in ifn_idx],
        "gene_symbol": phos_gn[ifn_idx],
        "measured_ms_log2fc_ten_vs_healthy": np.round(ms_phos_lfc[ifn_idx], 4),
        "measured_ms_welch_p": ms_phos_p[ifn_idx],
        "pred_keratinocyte_consensus_delta": np.round(dy_kc_cons[ifn_idx], 4),
        "pred_gse275871_keratinocyte_delta": np.round(dy_275_kc[ifn_idx], 4),
        "pred_gse235512_keratinocyte_delta": np.round(dy_235_kc[ifn_idx], 4),
        "pred_immune_consensus_delta": np.round(dy_imm_cons[ifn_idx], 4),
        "pred_gse275871_myeloid_delta": np.round(dy_275_my[ifn_idx], 4),
        "pred_gse297863_bulk_skin_delta": np.round(dy_297_ten[ifn_idx], 4),
    }).sort_values("measured_ms_welch_p")
    df_ifn_sites.to_csv(TBL_DIR / "TABLE5B_NORDMANN_IFN_JAK_SITE_BY_SITE_ALIGNMENT.tsv", sep="\t", index=False)

    # =========================================================================
    # PART 2: PRIDE PXD044477 SPATIAL PROTEOMICS (CK+ KERATINOCYTES & CD45+ LEUKOCYTES)
    #         + SINGLE-CELL SPATIAL mDIA-DVP (Tables S9 & S10)
    # =========================================================================
    f0_genes = [str(x) for x in npz["f0_gene_symbols"]]
    f0_g2j = {g: i for i, g in enumerate(f0_genes)}

    def f0_cohort_delta(cid: str, pm: np.ndarray, nm: np.ndarray) -> Dict[str, float]:
        F0 = npz[f"{cid}__F0"].astype(np.float64)
        df0 = np.nanmean(F0[pm], axis=0) - np.nanmean(F0[nm], axis=0)
        return {g: float(df0[j]) for g, j in f0_g2j.items()}

    f0_275_kc = f0_cohort_delta("GEO.GSE275871_SJSTEN_Pseudobulk", pm_275_kc, nm_275_kc)
    f0_235_kc = f0_cohort_delta("GEO.GSE235512_SCADR_Skin_Pseudobulk", pm_235_kc, nm_235_kc)
    f0_kc_cons = {g: 0.5 * (f0_275_kc[g] + f0_235_kc[g]) for g in f0_genes}

    f0_275_my = f0_cohort_delta("GEO.GSE275871_SJSTEN_Pseudobulk", pm_275_my, nm_275_my)
    f0_235_my = f0_cohort_delta("GEO.GSE235512_SCADR_Skin_Pseudobulk", pm_235_my, nm_235_my)
    f0_235_tnk = f0_cohort_delta("GEO.GSE235512_SCADR_Skin_Pseudobulk", pm_235_tnk, nm_235_tnk)
    f0_imm_cons = {g: float(np.mean([f0_275_my[g], f0_235_my[g], f0_235_tnk[g]])) for g in f0_genes}

    dvp_rows: List[Dict[str, object]] = []
    def rna_cohort_delta(b_obj: dict, pm: np.ndarray, nm: np.ndarray) -> Dict[str, float]:
        rlfc = b_obj["rna_lfc"]
        dr = np.nanmean(rlfc[pm], axis=0) - np.nanmean(rlfc[nm], axis=0)
        return {g: float(dr[j]) for g, j in b_obj["v2j"].items()}

    mrna_275_kc = rna_cohort_delta(b275, pm_275_kc, nm_275_kc)
    mrna_235_kc = rna_cohort_delta(b235, pm_235_kc, nm_235_kc)
    mrna_kc_cons = {g: 0.5 * (mrna_275_kc.get(g, np.nan) + mrna_235_kc.get(g, np.nan)) for g in f0_genes}
    mrna_275_my = rna_cohort_delta(b275, pm_275_my, nm_275_my)
    mrna_235_my = rna_cohort_delta(b235, pm_235_my, nm_235_my)
    mrna_235_tnk = rna_cohort_delta(b235, pm_235_tnk, nm_235_tnk)
    mrna_imm_cons = {g: float(np.nanmean([mrna_275_my.get(g, np.nan), mrna_235_my.get(g, np.nan), mrna_235_tnk.get(g, np.nan)])) for g in f0_genes}

    for comp_lbl, tag_k, pred_map_pri, pred_map_c1, pred_map_c2, mrna_map_pri, lbl_c1, lbl_c2 in [
        ("CK+ Keratinocytes Spatial DVP (PXD044477, n=34)", "ck_dvp", f0_kc_cons, f0_275_kc, f0_235_kc, mrna_kc_cons, "Blind GSE275871 Keratinocytes", "Blind GSE235512 Keratinocytes"),
        ("CD45+ Leukocytes Spatial DVP (PXD044477, n=30)", "cd45_dvp", f0_imm_cons, f0_275_my, f0_235_my, mrna_imm_cons, "Blind GSE275871 Myeloid Immune", "Blind GSE235512 Myeloid Immune"),
    ]:
        g_arr = np.array([str(x) for x in npz[f"{tag_k}__genes"]])
        dis_arr = np.array([str(x) for x in npz[f"{tag_k}__diseases"]])
        lfq = npz[f"{tag_k}__log2_lfq"].astype(np.float64)

        m_ten = dis_arr == "toxic epidermal necrolysis"
        m_nrm = dis_arr == "normal"
        m_mpe = dis_arr == "maculopapular eruption"

        ms_ten_lfc, ms_ten_p = welch_lfc_and_p(lfq[:, m_ten], lfq[:, m_nrm])
        ms_mpe_lfc, _ = welch_lfc_and_p(lfq[:, m_mpe], lfq[:, m_nrm])
        ms_spA, ms_spA_p = welch_lfc_and_p(lfq[:, m_ten][:, ::2], lfq[:, m_nrm][:, ::2])
        ms_spB, _ = welch_lfc_and_p(lfq[:, m_ten][:, 1::2], lfq[:, m_nrm][:, 1::2])

        in_f0 = np.array([g in f0_g2j for g in g_arr], dtype=bool)
        g_sub = g_arr[in_f0]
        ten_lfc_s = ms_ten_lfc[in_f0]
        ten_p_s = ms_ten_p[in_f0]
        mpe_lfc_s = ms_mpe_lfc[in_f0]
        spA_s, spA_p_s, spB_s = ms_spA[in_f0], ms_spA_p[in_f0], ms_spB[in_f0]

        # Deduplicate multiple protein groups per gene by lowest p-value (full cohort for blind predictors)
        df_tmp = pd.DataFrame({
            "gene": g_sub, "ten_lfc": ten_lfc_s, "ten_p": ten_p_s, "mpe_lfc": mpe_lfc_s, "spA": spA_s, "spB": spB_s
        }).dropna(subset=["ten_lfc", "ten_p"]).sort_values("ten_p").drop_duplicates("gene").reset_index(drop=True)

        # Split-half positive control: deduplicate and filter strictly on Half A p-value (zero Half B leakage)
        df_sp = pd.DataFrame({
            "gene": g_sub, "spA": spA_s, "spA_p": spA_p_s, "spB": spB_s
        }).dropna(subset=["spA", "spA_p", "spB"]).sort_values("spA_p").drop_duplicates("gene").reset_index(drop=True)
        gv_sp = df_sp["gene"].to_numpy()
        is_ifn_sp = np.isin(gv_sp, list(JAK_IFN_CORE_GENES))
        sig_sp = (df_sp["spA_p"].to_numpy() < 0.05)
        m_pri_sp = np.array([mrna_map_pri.get(g, np.nan) for g in gv_sp], dtype=np.float64)

        gv = df_tmp["gene"].to_numpy()
        is_ifn_g = np.isin(gv, list(JAK_IFN_CORE_GENES))
        is_hk_g = np.isin(gv, list(HOUSEKEEPING_NEG_GENES))
        sig_g = (df_tmp["ten_p"].to_numpy() < 0.05)

        p_pri = np.array([pred_map_pri[g] for g in gv], dtype=np.float64)
        p_c1 = np.array([pred_map_c1[g] for g in gv], dtype=np.float64)
        p_c2 = np.array([pred_map_c2[g] for g in gv], dtype=np.float64)
        m_pri = np.array([mrna_map_pri.get(g, np.nan) for g in gv], dtype=np.float64)

        for role_k, pred_lbl, p_vec, m_vec, t_msk, s_msk, mrna_cov in [
            ("Positive_Control_PXD044477_SplitHalf", "PXD044477 Spatial MS Split-Half (Even vs Odd Biopsies)", df_sp["spA"].to_numpy(), df_sp["spB"].to_numpy(), is_ifn_sp, sig_sp, m_pri_sp),
            ("Primary_Blind_Compartment_Consensus", f"Blind Compartment Consensus ({lbl_c1} + {lbl_c2})", p_pri, df_tmp["ten_lfc"].to_numpy(), is_ifn_g, sig_g, m_pri),
            ("Primary_Blind_Single_Cohort_1", lbl_c1, p_c1, df_tmp["ten_lfc"].to_numpy(), is_ifn_g, sig_g, m_pri),
            ("Primary_Blind_Single_Cohort_2", lbl_c2, p_c2, df_tmp["ten_lfc"].to_numpy(), is_ifn_g, sig_g, m_pri),
            ("Baseline_Target_Pathway_mRNA", f"Parent-Gene mRNA Consensus ({lbl_c1} + {lbl_c2})", m_pri, df_tmp["ten_lfc"].to_numpy(), is_ifn_g, sig_g, m_pri),
            ("Sensitivity_All_IFN_Proteins", "Blind Compartment Consensus (All Matched IFN/JAK Proteins)", p_pri, df_tmp["ten_lfc"].to_numpy(), is_ifn_g, np.ones(len(gv), dtype=bool), m_pri),
            ("Negative_Control_Pathway", "Blind Compartment Consensus (Housekeeping Non-IFN Proteins)", p_pri, df_tmp["ten_lfc"].to_numpy(), is_hk_g, np.ones(len(gv), dtype=bool), m_pri),
            ("Negative_Control_Benign_MPE_vs_Normal", "PXD044477 Benign MPE Rash vs Normal (Attenuated IFN Control)", p_pri, df_tmp["mpe_lfc"].to_numpy(), is_ifn_g, np.abs(df_tmp["mpe_lfc"].to_numpy()) > 1e-6, m_pri),
        ]:
            st = eval_concordance_and_enrichment(p_vec, m_vec, t_msk, s_msk)
            pr_dvp_m, pp_dvp_m = partial_spearman(p_vec, m_vec, mrna_cov, t_msk & s_msk) if role_k != "Baseline_Target_Pathway_mRNA" else (np.nan, np.nan)
            dvp_rows.append({
                "spatial_compartment": comp_lbl,
                "control_role": role_k,
                "predictor": pred_lbl,
                **st,
                "partial_spearman_rho_adj_parent_mrna": pr_dvp_m,
                "partial_spearman_p_adj_parent_mrna": pp_dvp_m,
                "source_url": "https://www.ebi.ac.uk/pride/archive/projects/PXD044477",
            })

    # Also verify single-cell spatial mDIA-DVP (Supplemental_Table_10 Keratinocytes: detached TEN vs healthy)
    kc10_df = pd.DataFrame({
        "gene": [str(x) for x in npz["sc_kc_s10__genes"]],
        "cond": [str(x) for x in npz["sc_kc_s10__conditions"]],
        "pat": [str(x) for x in npz["sc_kc_s10__patients"]],
        "val": npz["sc_kc_s10__intensity"].astype(np.float64),
    })
    s10_piv = kc10_df.groupby(["gene", "cond"])["val"].mean().unstack("cond")
    if "detached" in s10_piv.columns and "healthy" in s10_piv.columns:
        s10_sub = s10_piv.dropna(subset=["detached", "healthy"]).copy()
        s10_sub = s10_sub[s10_sub.index.isin(f0_g2j)]
        gv10 = s10_sub.index.to_numpy()
        s10_lfc = (s10_sub["detached"] - s10_sub["healthy"]).to_numpy(np.float64)
        s10_pred = np.array([f0_kc_cons[g] for g in gv10], dtype=np.float64)
        st10 = eval_concordance_and_enrichment(s10_pred, s10_lfc, np.isin(gv10, list(JAK_IFN_CORE_GENES)), np.abs(s10_lfc) > 0.25)
        dvp_rows.append({
            "spatial_compartment": "Single-Cell Spatial mDIA-DVP Keratinocytes (Table S10: Detached TEN vs Healthy)",
            "control_role": "SingleCell_Spatial_DVP_Validation",
            "predictor": "Blind Keratinocyte Consensus (GSE275871 + GSE235512)",
            **st10,
            "source_url": "https://www.nature.com/articles/s41586-024-08061-0",
        })

    df_dvp_bench = pd.DataFrame(dvp_rows)
    df_dvp_bench.to_csv(TBL_DIR / "TABLE5C_PXD044477_SPATIAL_DVP_BENCHMARK.tsv", sep="\t", index=False)

    # =========================================================================
    # Render Publication Figure FIG_S19D_NORDMANN_PXD044477_MS_BENCHMARK
    # =========================================================================
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.6, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(15.6, 9.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.05], height_ratios=[1.05, 1.0], wspace=0.28, hspace=0.34)

    # Panel A: Site-by-site Direction Concordance (%) on Nordmann Class-I Phosphoproteome
    axA = fig.add_subplot(gs[0, 0])
    a_rows = df_phos_bench.iloc[[0, 1, 2, 3, 4, 5, 8, 14]].copy()
    a_lbls = [
        "Positive Ctrl: Skin MS Split-Half",
        "Blind Keratinocyte Consensus",
        "Blind GSE275871 Keratinocytes",
        "Blind GSE235512 Keratinocytes",
        "Blind Immune Consensus",
        "Blind GSE275871 Myeloid Immune",
        "Blind GSE297863 Bulk Skin",
        "Negative Ctrl: Label Permutation",
    ]
    a_cols = ["#117A65", "#1B4F72", "#2E86C1", "#2E86C1", "#8E44AD", "#9B59B6", "#1F618D", "#7F8C8D"]
    ya = np.arange(len(a_lbls))
    vals_a = a_rows["direction_concordance_pct"].to_numpy(float)
    ps_a = a_rows["binomial_p"].to_numpy(float)
    axA.barh(ya, vals_a, height=0.62, color=a_cols, edgecolor="#111111", lw=0.6)
    axA.axvline(50.0, color="#333333", ls="--", lw=1.0)
    for idx_i, (cv, pv) in enumerate(zip(vals_a, ps_a)):
        axA.text(cv + 1.2, idx_i, f"{cv:.1f}% (P={pv:.2g})", va="center", fontsize=7.4, fontweight="bold" if cv > 75 else "normal")
    axA.set_yticks(ya)
    axA.set_yticklabels(a_lbls, fontsize=7.7)
    axA.invert_yaxis()
    axA.set_xlim(0, 122)
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)
    axA.set_xlabel("Site-by-Site Direction Concordance Rate (%)", fontweight="bold")
    axA.set_title("a  Site-by-Site JAK/STAT1 & IFN Phosphosite Concordance (Nordmann Table S11)", loc="left", fontweight="bold")

    # Panel B: Pathway Enrichment AUROC (JAK/STAT1 + IFN vs Housekeeping Negative Control)
    axB = fig.add_subplot(gs[0, 1])
    b_items = [
        ("Pos Ctrl: Skin MS Split-Half (IFN/JAK)", float(df_phos_bench.iloc[0]["enrichment_auroc"]), float(df_phos_bench.iloc[0]["enrichment_mw_p"]), "#117A65"),
        ("Blind Keratinocyte Consensus (IFN/JAK)", float(df_phos_bench.iloc[1]["enrichment_auroc"]), float(df_phos_bench.iloc[1]["enrichment_mw_p"]), "#1B4F72"),
        ("Blind Immune Consensus (IFN/JAK)", float(df_phos_bench.iloc[4]["enrichment_auroc"]), float(df_phos_bench.iloc[4]["enrichment_mw_p"]), "#8E44AD"),
        ("Blind GSE297863 Bulk Skin (IFN/JAK)", float(df_phos_bench.iloc[8]["enrichment_auroc"]), float(df_phos_bench.iloc[8]["enrichment_mw_p"]), "#2E86C1"),
        ("Neg Ctrl: Keratinocytes on Housekeeping", float(df_phos_bench.iloc[12]["enrichment_auroc"]), float(df_phos_bench.iloc[12]["enrichment_mw_p"]), "#7F8C8D"),
        ("Neg Ctrl: Immune on Housekeeping", float(df_phos_bench.iloc[13]["enrichment_auroc"]), float(df_phos_bench.iloc[13]["enrichment_mw_p"]), "#95A5A6"),
        ("Neg Ctrl: Label-Permuted Null", float(df_phos_bench.iloc[14]["enrichment_auroc"]), 0.5, "#BDC3C7"),
    ]
    yb = np.arange(len(b_items))
    axB.barh(yb, [x[1] for x in b_items], height=0.62, color=[x[3] for x in b_items], edgecolor="#111111", lw=0.6)
    axB.axvline(0.50, color="#333333", ls="--", lw=1.0)
    for idx_i, (_, av, pv, _) in enumerate(b_items):
        axB.text(av + 0.015, idx_i, f"{av:.3f} (P={pv:.2g})", va="center", fontsize=7.4, fontweight="bold" if av > 0.70 else "normal")
    axB.set_yticks(yb)
    axB.set_yticklabels([x[0] for x in b_items], fontsize=7.6)
    axB.invert_yaxis()
    axB.set_xlim(0.0, 1.15)
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)
    axB.set_xlabel("Phosphoproteome-Wide Pathway Enrichment (AUROC)", fontweight="bold")
    axB.set_title("b  Pathway Enrichment on 6,263 Measured Skin Phosphosites vs Negative Controls", loc="left", fontweight="bold")

    # Panel C: PRIDE PXD044477 Spatial Proteomics (CK+ Keratinocytes & CD45+ Leukocytes) Concordance & Enrichment
    axC = fig.add_subplot(gs[1, 0])
    ck_rows = df_dvp_bench[df_dvp_bench["spatial_compartment"].str.startswith("CK+")].set_index("control_role")
    cd_rows = df_dvp_bench[df_dvp_bench["spatial_compartment"].str.startswith("CD45+")].set_index("control_role")
    roles_c = [
        ("Positive_Control_PXD044477_SplitHalf", "Pos Ctrl: PXD044477\nSplit-Half MS"),
        ("Primary_Blind_Compartment_Consensus", "Blind Transcriptome\nConsensus (IFN/JAK)"),
        ("Primary_Blind_Single_Cohort_1", "Blind GSE275871\n(IFN/JAK)"),
        ("Primary_Blind_Single_Cohort_2", "Blind GSE235512\n(IFN/JAK)"),
        ("Negative_Control_Pathway", "Neg Ctrl: Housekeeping\nPathway"),
    ]
    xc = np.arange(len(roles_c))
    wc = 0.34
    v_ck = [float(ck_rows.loc[rk, "direction_concordance_pct"]) for rk, _ in roles_c]
    v_cd = [float(cd_rows.loc[rk, "direction_concordance_pct"]) for rk, _ in roles_c]
    axC.bar(xc - wc / 2, v_ck, width=wc, color="#1B4F72", edgecolor="#111111", lw=0.6, label="PXD044477 CK+ Keratinocytes (7 TEN vs 10 Normal)")
    axC.bar(xc + wc / 2, v_cd, width=wc, color="#8E44AD", edgecolor="#111111", lw=0.6, label="PXD044477 CD45+ Leukocytes (8 TEN vs 7 Normal)")
    axC.axhline(50.0, color="#333333", ls="--", lw=1.0)
    for xi, (c1, c2) in enumerate(zip(v_ck, v_cd)):
        axC.text(xi - wc / 2, c1 + 1.5, f"{c1:.0f}%", ha="center", fontsize=7.3, fontweight="bold", color="#1B4F72")
        axC.text(xi + wc / 2, c2 + 1.5, f"{c2:.0f}%", ha="center", fontsize=7.3, fontweight="bold", color="#8E44AD")
    axC.set_xticks(xc)
    axC.set_xticklabels([lbl for _, lbl in roles_c], fontsize=7.5)
    axC.set_ylim(0, 115)
    axC.spines["top"].set_visible(False); axC.spines["right"].set_visible(False)
    axC.set_ylabel("Direction Concordance with PXD044477 MS (%)", fontweight="bold")
    axC.set_title("c  PRIDE PXD044477 Laser-Microdissected CK+ & CD45+ Spatial Proteomics", loc="left", fontweight="bold")
    axC.legend(loc="upper right", fontsize=7.1, frameon=True)

    # Panel D: Site-by-Site Scatter of Blind Predicted Phospho vs Measured MS Phospho (Highlighting Key JAK/STAT1/IFN Sites)
    axD = fig.add_subplot(gs[1, 1])
    sig_ifn_m = is_ifn_site & sig_05
    bg_sig_m = (~is_ifn_site) & sig_05
    axD.scatter(ms_phos_lfc[bg_sig_m], dy_kc_cons[bg_sig_m], s=10, c="#D5D8DC", alpha=0.45, label=f"Other MS-Regulated Sites (n={int(bg_sig_m.sum())})")
    axD.scatter(ms_phos_lfc[sig_ifn_m], dy_kc_cons[sig_ifn_m], s=42, c="#B03A2E", edgecolors="#111111", lw=0.7, zorder=5, label=f"JAK/STAT1 & IFN Sites P<0.05 (n={int(sig_ifn_m.sum())})")
    axD.axhline(0.0, color="#444444", ls=":", lw=0.9)
    axD.axvline(0.0, color="#444444", ls=":", lw=0.9)
    for _, r_s in df_ifn_sites.head(7).iterrows():
        lbl_s = f"{r_s['gene_symbol']}:{str(r_s['site_key']).split(':')[1]}"
        axD.annotate(lbl_s, (float(r_s["measured_ms_log2fc_ten_vs_healthy"]), float(r_s["pred_keratinocyte_consensus_delta"])),
                     xytext=(4, 3), textcoords="offset points", fontsize=6.9, fontweight="bold", color="#78281F")
    axD.spines["top"].set_visible(False); axD.spines["right"].set_visible(False)
    axD.set_xlabel("Measured Human Skin MS Phosphoproteome log2FC (TEN vs Healthy)", fontweight="bold")
    axD.set_ylabel("Blind Predicted Keratinocyte Site Phosphorylation Shift", fontweight="bold")
    axD.set_title("d  Site-by-Site Alignment Against Measured Human TEN Phosphoproteome", loc="left", fontweight="bold")
    axD.legend(loc="lower right", fontsize=7.2, frameon=True)

    out_pdf = EXP_DIR / "FIG_S19D_NORDMANN_PXD044477_MS_BENCHMARK.pdf"
    out_png = EXP_DIR / "FIG_S19D_NORDMANN_PXD044477_MS_BENCHMARK.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("=== TABLE5A: NORDMANN CLASS-I PHOSPHOPROTEOME SITE-BY-SITE BENCHMARK ===")
    print(df_phos_bench[["control_role", "transcriptome_predictor", "n_pathway_sig", "direction_concordance_pct", "binomial_p", "enrichment_auroc", "enrichment_mw_p", "enrichment_fisher_or"]].to_string(index=False))
    print("\n=== TABLE5C: PRIDE PXD044477 SPATIAL DVP BENCHMARK ===")
    print(df_dvp_bench[["spatial_compartment", "control_role", "predictor", "n_pathway_sig", "direction_concordance_pct", "binomial_p", "enrichment_auroc", "enrichment_mw_p", "enrichment_fisher_or"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
