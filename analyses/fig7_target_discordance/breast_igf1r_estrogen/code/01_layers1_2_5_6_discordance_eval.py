#!/usr/bin/env python3
"""Quantifies IGF1R mRNA-to-signaling discordance across measured CPTAC breast and pan-cancer phosphoproteomics, TCGA breast (n=1,092) and pan-cancer (n=9,414) transcriptomes, breast single-cell states (n=744), and Visium spatial tissue sections. Evaluates partial correlations and pathway-site summaries to characterize when abundant receptor expression fails to produce concordant downstream signaling activity."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive
import json, math, os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import h5py
import numpy as np
import pandas as pd
from scipy import spatial, stats

PKG_ROOT = Path(os.environ.get('REPRO_PKG_ROOT', Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get('REPRO_DATA_DIR', PKG_ROOT / 'data'))
EXP_DIR = Path(os.environ.get('REPRO_OUT_DIR', PKG_ROOT / 'output'))
TBL_DIR = EXP_DIR / 'tables'
CMAP_H5 = DATA_DIR / 'cmap_drug_signatures_igf1r.h5'

def urow(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-8)


def partial_pearson(y: np.ndarray, x: np.ndarray, covs: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(y) & np.isfinite(x) & np.all(np.isfinite(covs), axis=1)
    n = int(ok.sum())
    if n < covs.shape[1] + 15:
        return np.nan, np.nan
    A = np.column_stack([np.ones(n), covs[ok]])
    ey = y[ok] - A @ np.linalg.lstsq(A, y[ok], rcond=None)[0]
    ex = x[ok] - A @ np.linalg.lstsq(A, x[ok], rcond=None)[0]
    sy, sx = float(np.std(ey)), float(np.std(ex))
    if sy < 1e-10 or sx < 1e-10:
        return 0.0, 1.0
    r = float(np.corrcoef(ey, ex)[0, 1])
    df = max(1, n - covs.shape[1] - 2)
    t_v = r * math.sqrt(df / max(1.0 - r * r, 1e-12))
    return round(r, 4), float(2.0 * stats.t.sf(abs(t_v), df=df))


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(CMAP_H5, "r") as hf:
        vocab = [x.decode() for x in hf["axes/rna_vocab_19938"][:]]
        s_nm = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_dY = hf["sciplex3_188_drugs_k562/delta_Y_total_33101"][:].astype(np.float32)
        t_nm = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_dY = hf["tahoe_379_drugs/delta_Y_total_33101"][:].astype(np.float32)
    g2j = {g: i for i, g in enumerate(vocab)}
    igf_ii = [i for i, n in enumerate(s_nm) if any(k in n.lower() for k in ["bms-536924", "bms-754807"])]
    mean_u_bms = np.mean([urow(s_dY[i]) for i in igf_ii], axis=0)
    norm_mean_u_bms = max(float(np.linalg.norm(mean_u_bms)), 1e-8)
    uY_igf1r = mean_u_bms / norm_mean_u_bms
    akt_ii = [i for i, n in enumerate(t_nm) if any(k in n.lower() for k in ["ipatasertib", "capivasertib", "bay1125976", "alpelisib", "everolimus"])]
    uY_pi3k = urow(np.mean([urow(t_dY[i]) for i in akt_ii], axis=0))

    pw_genes = {"IGF1R", "IRS1", "IRS2", "AKT1", "AKT2", "AKT1S1", "FOXO1", "FOXO3", "GSK3B", "GSK3A", "TSC2", "RPS6KB1", "RPS6", "BAD", "EIF4EBP1"}
    eff_genes = {"IRS2", "AKT1", "AKT2", "AKT1S1", "FOXO1", "FOXO3", "GSK3B", "GSK3A", "TSC2", "RPS6KB1", "RPS6", "BAD", "EIF4EBP1"}

    # LAYER 1A: CPTAC BRCA Krug 2020 (n=120)
    l1_npz = dict(np.load(DATA_DIR / "cptac_krug2020_and_val793_aligned.npz", allow_pickle=False))
    cb_ids = [str(x) for x in l1_npz["cb_ids"]]
    er_stat = np.array([str(x) for x in l1_npz["er_stat"]])
    pam_stat = np.array([str(x) for x in l1_npz["pam_stat"]])
    igf1r_mrna_krug = l1_npz["igf1r_mrna_krug"].astype(np.float64)
    esr1_mrna_krug = l1_npz["esr1_mrna_krug"].astype(np.float64)
    igf1r_prot_krug = l1_npz["igf1r_prot_krug"].astype(np.float64)
    v2_Y_trip = l1_npz["v2_Y_krug_trip"].astype(np.float64)
    krug_pw_sk = [str(x) for x in l1_npz["krug_pw_sk"]]
    krug_pw_g = [str(x) for x in l1_npz["krug_pw_g"]]
    krug_pw_ms = l1_npz["krug_pw_ms"].astype(np.float64)
    krug_pw_v2 = l1_npz["krug_pw_v2"].astype(np.float64)
    krug_pw_f0 = (
        l1_npz["krug_pw_f0"].astype(np.float64) if "krug_pw_f0" in l1_npz else
        (krug_pw_v2 - l1_npz["krug_pw_dsh"].astype(np.float64)) if "krug_pw_dsh" in l1_npz else None
    )
    krug_target_covs = np.column_stack([igf1r_mrna_krug, esr1_mrna_krug])

    ep = er_stat == "Positive"
    en = er_stat == "Negative"
    krug_site_rows = []
    sk_col_map = {}
    for j_c, (sk, g) in enumerate(zip(krug_pw_sk, krug_pw_g)):
        sk_col_map[sk] = j_c
        y_ms = krug_pw_ms[:, j_c]
        y_pr = krug_pw_v2[:, j_c]
        ok = np.isfinite(y_ms) & np.isfinite(igf1r_mrna_krug) & np.isfinite(y_pr)
        if ok.sum() >= 25:
            rm, pm = stats.pearsonr(igf1r_mrna_krug[ok], y_ms[ok])
            rv, pv = stats.pearsonr(y_pr[ok], y_ms[ok])
            sm_r = stats.spearmanr(igf1r_mrna_krug[ok], y_ms[ok])[0]
            sv_r = stats.spearmanr(y_pr[ok], y_ms[ok])[0]
            e1, e0 = ep & np.isfinite(y_ms), en & np.isfinite(y_ms)
            d_er = float(np.nanmean(y_ms[e1]) - np.nanmean(y_ms[e0])) if e1.sum() >= 5 and e0.sum() >= 5 else np.nan
            p_er = float(stats.mannwhitneyu(y_ms[e1], y_ms[e0]).pvalue) if e1.sum() >= 5 and e0.sum() >= 5 else np.nan
            pr_tm, pp_tm = partial_pearson(y_ms, y_pr, krug_target_covs)
            if krug_pw_f0 is not None:
                yf0 = krug_pw_f0[:, j_c]
                ok_f = ok & np.isfinite(yf0)
                rf0, pf0 = stats.pearsonr(yf0[ok_f], y_ms[ok_f]) if ok_f.sum() >= 25 else (np.nan, np.nan)
                pr_f0, pp_f0 = partial_pearson(y_ms, y_pr, yf0[:, None])
            else:
                rf0, pf0, pr_f0, pp_f0 = np.nan, np.nan, np.nan, np.nan
            krug_site_rows.append({
                "cohort": "CPTAC Breast Cancer (Krug et al., Cell 2020)",
                "substrate_protein": g, "phosphosite_id": f"{g}:{sk.split(':')[1]}", "uniprot_site": sk,
                "n_tumors": int(ok.sum()),
                "pearson_r_igf1r_mrna_vs_measured_phospho": round(float(rm), 4), "p_igf1r_mrna": float(pm),
                "pearson_r_f0_pred_vs_measured_phospho": round(float(rf0), 4) if np.isfinite(rf0) else np.nan, "p_f0_pred": float(pf0) if np.isfinite(pf0) else np.nan,
                "pearson_r_v2_pred_vs_measured_phospho": round(float(rv), 4), "p_v2_pred": float(pv),
                "partial_r_v2_vs_measured_adj_target_mrna": pr_tm, "partial_p_v2_adj_target_mrna": pp_tm,
                "partial_r_v2_vs_measured_adj_f0": pr_f0, "partial_p_v2_adj_f0": pp_f0,
                "spearman_rho_igf1r_mrna": round(float(sm_r), 4), "spearman_rho_v2_pred": round(float(sv_r), 4),
                "measured_phospho_er_pos_minus_er_neg": round(d_er, 4) if np.isfinite(d_er) else np.nan,
                "mann_whitney_p_er_pos_vs_neg": p_er,
            })
    df_krug_sites = pd.DataFrame(krug_site_rows)
    df_krug_sites.to_csv(TBL_DIR / "TABLE_L1B_CPTAC_BRCA_KRUG2020_PATHWAY_SITES.tsv", sep="\t", index=False)

    ms_z_list, v2_z_list, f0_z_list = [], [], []
    for _, r in df_krug_sites[df_krug_sites["substrate_protein"].isin(eff_genes)].iterrows():
        jc = sk_col_map[r["uniprot_site"]]
        ym = krug_pw_ms[:, jc]
        vp = krug_pw_v2[:, jc]
        ms_z_list.append((ym - np.nanmean(ym)) / np.nanstd(ym))
        v2_z_list.append(vp)  # strictly uncentered frozen 091c6ea2 prediction
        if krug_pw_f0 is not None:
            f0_z_list.append(krug_pw_f0[:, jc])
    krug_ms_eff = np.nanmean(np.vstack(ms_z_list), axis=0)
    krug_v2_eff = np.nanmean(np.vstack(v2_z_list), axis=0)
    krug_f0_eff = np.nanmean(np.vstack(f0_z_list), axis=0) if f0_z_list else np.full_like(krug_ms_eff, np.nan)
    pd.DataFrame({
        "patient_id": cb_ids, "er_clinical_status": er_stat, "pam50_subtype": pam_stat,
        "esr1_mrna_log2tpm": np.round(esr1_mrna_krug, 4), "igf1r_mrna_log2tpm": np.round(igf1r_mrna_krug, 4),
        "igf1r_measured_ms_protein": np.round(igf1r_prot_krug, 4),
        "measured_downstream_igf1r_akt_phospho": np.round(krug_ms_eff, 4),
        "v2_predicted_downstream_igf1r_akt_phospho": np.round(krug_v2_eff, 4),
        "v2_predicted_igf1r_signaling_activity": np.round(-(v2_Y_trip @ uY_igf1r), 4),
    }).to_csv(TBL_DIR / "TABLE_L1C_CPTAC_BRCA_KRUG2020_TUMOR_LEVEL.tsv", sep="\t", index=False)

    # LAYER 1B: CPTAC VAL 793
    v793 = dict(np.load(DATA_DIR / "val793_v2_igf1r_pathway.npz", allow_pickle=False))
    igf1r_mrna_793 = l1_npz["igf1r_mrna_793"].astype(np.float64)
    pw_skeys = [str(x) for x in v793["pw_site_keys"]]
    pw_psym = [str(x) for x in v793["pw_parent_sym"]]
    pw_Y_793 = v793["pw_Y_total"].astype(np.float64)
    pw_F0_793 = v793["pw_F0"].astype(np.float64) if "pw_F0" in v793 else (pw_Y_793 - v793["pw_D_shared"].astype(np.float64))
    pw_ms_793 = l1_npz["pw_ms_793"].astype(np.float64)
    v793_site_rows = []
    for j_loc, (sk, g) in enumerate(zip(pw_skeys, pw_psym)):
        if g not in pw_genes:
            continue
        ym, vp, vf0 = pw_ms_793[:, j_loc], pw_Y_793[:, j_loc], pw_F0_793[:, j_loc]
        ok = np.isfinite(ym) & np.isfinite(igf1r_mrna_793) & np.isfinite(vp) & np.isfinite(vf0)
        if ok.sum() >= 30:
            rm, pm = stats.pearsonr(igf1r_mrna_793[ok], ym[ok])
            rf0, pf0 = stats.pearsonr(vf0[ok], ym[ok])
            rv, pv = stats.pearsonr(vp[ok], ym[ok])
            pr_m, pp_m = partial_pearson(ym, vp, igf1r_mrna_793[:, None])
            pr_f, pp_f = partial_pearson(ym, vp, vf0[:, None])
            v793_site_rows.append({
                "cohort": "CPTAC Pan-Cancer Held-Out Tumors (n=793)", "substrate_protein": g,
                "phosphosite_id": f"{g}:{sk.split(':')[1]}", "uniprot_site": sk, "n_tumors": int(ok.sum()),
                "pearson_r_igf1r_mrna_vs_measured_phospho": round(float(rm), 4), "p_igf1r_mrna": float(pm),
                "pearson_r_f0_pred_vs_measured_phospho": round(float(rf0), 4), "p_f0_pred": float(pf0),
                "pearson_r_v2_pred_vs_measured_phospho": round(float(rv), 4), "p_v2_pred": float(pv),
                "partial_r_v2_vs_measured_adj_igf1r_mrna": pr_m, "partial_p_v2_adj_igf1r_mrna": pp_m,
                "partial_r_v2_vs_measured_adj_f0": pr_f, "partial_p_v2_adj_f0": pp_f,
            })
    df_v793_sites = pd.DataFrame(v793_site_rows)
    df_v793_sites.to_csv(TBL_DIR / "TABLE_L1D_CPTAC_PANCANCER_VAL793_PATHWAY_SITES.tsv", sep="\t", index=False)

    eff_cols_793 = [j for j, g in enumerate(pw_psym) if g in eff_genes and np.isfinite(pw_ms_793[:, j]).sum() >= 50]
    ms_793_z = np.full((len(igf1r_mrna_793), len(eff_cols_793)), np.nan)
    v2_793_z = np.full((len(igf1r_mrna_793), len(eff_cols_793)), np.nan)
    f0_793_z = np.full((len(igf1r_mrna_793), len(eff_cols_793)), np.nan)
    for k_i, col_j in enumerate(eff_cols_793):
        ym, vp, vf0 = pw_ms_793[:, col_j], pw_Y_793[:, col_j], pw_F0_793[:, col_j]
        ms_793_z[:, k_i] = (ym - np.nanmean(ym)) / np.nanstd(ym)
        v2_793_z[:, k_i] = np.where(np.isfinite(ym), vp, np.nan)
        f0_793_z[:, k_i] = np.where(np.isfinite(ym), vf0, np.nan)
    ok_793 = np.isfinite(ms_793_z).sum(axis=1) >= 10
    ms_eff_793 = np.nanmean(ms_793_z[ok_793], axis=1)
    v2_eff_793 = np.nanmean(v2_793_z[ok_793], axis=1)
    f0_eff_793 = np.nanmean(f0_793_z[ok_793], axis=1)

    # LAYER 1C: I-SPY2 LCM-RPPA Ground Truth
    clin_ispy = pd.read_csv(DATA_DIR / "ispy2_988_clinical.tsv", sep="\t")
    u_m = clin_ispy["is_unique_patient"].to_numpy(bool)
    clin_u = clin_ispy[u_m].reset_index(drop=True)
    clin_u["pid_str"] = clin_u["patient_id"].astype(str).str.replace(".0", "", regex=False).str.strip()
    mc_ispy = dict(np.load(DATA_DIR / "ispy2_988_mrna_controls.npz", allow_pickle=False))
    R_ispy = mc_ispy["raw_log2_mapped"][u_m].astype(float)
    with h5py.File(DATA_DIR / "igf1r_multiomics_v2_decoded.h5", "r") as ho:
        Y_ispy = ho["ispy2/Y_total"][:][u_m].astype(float)
        F0_ispy = (ho["ispy2/F0"][:][u_m].astype(float) if "F0" in ho["ispy2"] else (Y_ispy - ho["ispy2/D_shared"][:][u_m].astype(float)))
    pw_mrna_idx = [g2j[g] for g in ("IGF1R", "IRS1", "IRS2", "AKT1", "AKT2", "MTOR") if g in g2j]
    clin_u["igf1r_mrna"] = R_ispy[:, g2j["IGF1R"]]
    clin_u["pathway_mrna"] = np.nanmean(R_ispy[:, pw_mrna_idx], axis=1)
    clin_u["v2_akt_phospho"] = -(Y_ispy @ uY_pi3k).astype(float)
    clin_u["f0_akt_baseline"] = -(F0_ispy @ uY_pi3k).astype(float)
    rppa_p = pd.read_csv(DATA_DIR / "ispy2_gse298828_rppa_patient_aligned.tsv", sep="\t")
    rppa_p["pid_str"] = rppa_p["pid_str"].astype(str).str.strip()
    m298 = clin_u.merge(rppa_p, on="pid_str", how="inner")
    rppa196_p = pd.read_csv(DATA_DIR / "ispy2_gse196093_rppa_patient_aligned.tsv", sep="\t")
    rppa196_p["pid_str"] = rppa196_p["pid_str"].astype(str).str.strip()
    m196 = clin_u.merge(rppa196_p, on="pid_str", how="inner", suffixes=("", "_196"))

    # Master Layer 1 Ground-Truth Summary Table
    l1_summary = [
        {
            "cohort": "CPTAC Breast Cancer MS (Krug et al., Cell 2020)",
            "comparison_unit": f"Per-Site Median across {len(df_krug_sites)} Measured IGF1R/IRS/AKT Pathway Phosphosites (n=120 tumors)",
            "er_pos_igf1r_mrna_fold_vs_er_neg": round(2.0 ** float(igf1r_mrna_krug[ep].mean() - igf1r_mrna_krug[en].mean()), 2),
            "er_pos_vs_neg_igf1r_mrna_p": float(stats.mannwhitneyu(igf1r_mrna_krug[ep], igf1r_mrna_krug[en]).pvalue),
            "er_pos_vs_neg_measured_phospho_diff": round(float(df_krug_sites[df_krug_sites["substrate_protein"].isin(eff_genes)]["measured_phospho_er_pos_minus_er_neg"].median()), 4),
            "pearson_r_igf1r_mrna_vs_measured_signaling": round(float(df_krug_sites["pearson_r_igf1r_mrna_vs_measured_phospho"].median()), 4),
            "pearson_r_v2_pred_vs_measured_signaling": round(float(df_krug_sites["pearson_r_v2_pred_vs_measured_phospho"].median()), 4),
            "p_v2_vs_measured": float(stats.wilcoxon(df_krug_sites["pearson_r_v2_pred_vs_measured_phospho"], df_krug_sites["pearson_r_igf1r_mrna_vs_measured_phospho"], alternative="greater").pvalue),
        },
        {
            "cohort": "CPTAC Breast Cancer MS (Krug et al., Cell 2020)",
            "comparison_unit": "Sample-Level Composite Downstream IRS2/AKT/mTOR Substrate Phosphorylation (n=120 tumors)",
            "er_pos_igf1r_mrna_fold_vs_er_neg": round(2.0 ** float(igf1r_mrna_krug[ep].mean() - igf1r_mrna_krug[en].mean()), 2),
            "er_pos_vs_neg_igf1r_mrna_p": float(stats.mannwhitneyu(igf1r_mrna_krug[ep], igf1r_mrna_krug[en]).pvalue),
            "er_pos_vs_neg_measured_phospho_diff": round(float(krug_ms_eff[ep].mean() - krug_ms_eff[en].mean()), 4),
            "pearson_r_igf1r_mrna_vs_measured_signaling": round(float(stats.pearsonr(igf1r_mrna_krug, krug_ms_eff)[0]), 4),
            "pearson_r_v2_pred_vs_measured_signaling": round(float(stats.pearsonr(krug_v2_eff, krug_ms_eff)[0]), 4),
            "p_v2_vs_measured": float(stats.pearsonr(krug_v2_eff, krug_ms_eff)[1]),
        },
        {
            "cohort": "CPTAC Pan-Cancer Held-Out MS (VAL 793)",
            "comparison_unit": f"Per-Site Median across {len(df_v793_sites)} Measured IGF1R/IRS/AKT Pathway Phosphosites (n=793 tumors)",
            "er_pos_igf1r_mrna_fold_vs_er_neg": np.nan,
            "er_pos_vs_neg_igf1r_mrna_p": np.nan,
            "er_pos_vs_neg_measured_phospho_diff": np.nan,
            "pearson_r_igf1r_mrna_vs_measured_signaling": round(float(df_v793_sites["pearson_r_igf1r_mrna_vs_measured_phospho"].median()), 4),
            "pearson_r_v2_pred_vs_measured_signaling": round(float(df_v793_sites["pearson_r_v2_pred_vs_measured_phospho"].median()), 4),
            "p_v2_vs_measured": float(stats.wilcoxon(df_v793_sites["pearson_r_v2_pred_vs_measured_phospho"], df_v793_sites["pearson_r_igf1r_mrna_vs_measured_phospho"], alternative="greater").pvalue),
        },
        {
            "cohort": "CPTAC Pan-Cancer Held-Out MS (VAL 793)",
            "comparison_unit": f"Sample-Level Composite Downstream IRS2/AKT/mTOR Substrate Phosphorylation (n={int(ok_793.sum())} tumors)",
            "er_pos_igf1r_mrna_fold_vs_er_neg": np.nan,
            "er_pos_vs_neg_igf1r_mrna_p": np.nan,
            "er_pos_vs_neg_measured_phospho_diff": np.nan,
            "pearson_r_igf1r_mrna_vs_measured_signaling": round(float(stats.pearsonr(igf1r_mrna_793[ok_793], ms_eff_793)[0]), 4),
            "pearson_r_v2_pred_vs_measured_signaling": round(float(stats.pearsonr(v2_eff_793, ms_eff_793)[0]), 4),
            "p_v2_vs_measured": float(stats.pearsonr(v2_eff_793, ms_eff_793)[1]),
        },
        {
            "cohort": "I-SPY2 Breast Cancer LCM-RPPA (Wulfkuhle/Petricoin et al., Nat Commun 2022; GSE196093)",
            "comparison_unit": "Measured Phospho-AKT S473 in Laser-Capture Microdissected Tumor Epithelium (n=735 tumors)",
            "er_pos_igf1r_mrna_fold_vs_er_neg": round(2.0 ** float(m196.loc[m196["hr"] == 1, "igf1r_mrna"].mean() - m196.loc[m196["hr"] == 0, "igf1r_mrna"].mean()), 2),
            "er_pos_vs_neg_igf1r_mrna_p": float(stats.mannwhitneyu(m196.loc[m196["hr"] == 1, "igf1r_mrna"], m196.loc[m196["hr"] == 0, "igf1r_mrna"]).pvalue),
            "er_pos_vs_neg_measured_phospho_diff": round(float(m196.loc[m196["hr"] == 1, "AKT_S473"].median() - m196.loc[m196["hr"] == 0, "AKT_S473"].median()), 4),
            "pearson_r_igf1r_mrna_vs_measured_signaling": round(float(stats.spearmanr(m196["igf1r_mrna"], m196["AKT_S473"], nan_policy="omit")[0]), 4),
            "pearson_r_v2_pred_vs_measured_signaling": round(float(stats.spearmanr(m196["v2_akt_phospho"], m196["AKT_S473"], nan_policy="omit")[0]), 4),
            "p_v2_vs_measured": float(stats.spearmanr(m196["v2_akt_phospho"], m196["AKT_S473"], nan_policy="omit")[1]),
        },
        {
            "cohort": "I-SPY2 Ganitumab Sub-Trial LCM-RPPA (Petricoin et al., 2025; GSE298828)",
            "comparison_unit": "Measured Phospho-AKT S473 in Laser-Capture Microdissected Tumor Epithelium (n=221 tumors)",
            "er_pos_igf1r_mrna_fold_vs_er_neg": round(2.0 ** float(m298.loc[m298["hr"] == 1, "igf1r_mrna"].mean() - m298.loc[m298["hr"] == 0, "igf1r_mrna"].mean()), 2),
            "er_pos_vs_neg_igf1r_mrna_p": float(stats.mannwhitneyu(m298.loc[m298["hr"] == 1, "igf1r_mrna"], m298.loc[m298["hr"] == 0, "igf1r_mrna"]).pvalue),
            "er_pos_vs_neg_measured_phospho_diff": round(float(m298.loc[m298["hr"] == 1, "AKT S473"].median() - m298.loc[m298["hr"] == 0, "AKT S473"].median()), 4),
            "pearson_r_igf1r_mrna_vs_measured_signaling": round(float(stats.spearmanr(m298["igf1r_mrna"], m298["AKT S473"], nan_policy="omit")[0]), 4),
            "pearson_r_v2_pred_vs_measured_signaling": round(float(stats.spearmanr(m298["v2_akt_phospho"], m298["AKT S473"], nan_policy="omit")[0]), 4),
            "p_v2_vs_measured": float(stats.spearmanr(m298["v2_akt_phospho"], m298["AKT S473"], nan_policy="omit")[1]),
        },
    ]
    # Enrich Layer 1 summary rows with F0 baseline and target/pathway mRNA partial correlations
    _krug_f0_r = float(stats.pearsonr(krug_f0_eff[np.isfinite(krug_f0_eff)], krug_ms_eff[np.isfinite(krug_f0_eff)])[0]) if np.isfinite(krug_f0_eff).sum() >= 25 else np.nan
    _krug_pr_m, _krug_pp_m = partial_pearson(krug_ms_eff, krug_v2_eff, krug_target_covs)
    _krug_pr_f, _krug_pp_f = partial_pearson(krug_ms_eff, krug_v2_eff, krug_f0_eff[:, None])
    _v793_f0_r = float(stats.pearsonr(f0_eff_793, ms_eff_793)[0])
    _v793_pr_m, _v793_pp_m = partial_pearson(ms_eff_793, v2_eff_793, igf1r_mrna_793[ok_793, None])
    _v793_pr_f, _v793_pp_f = partial_pearson(ms_eff_793, v2_eff_793, f0_eff_793[:, None])
    _m196_f0_r = float(stats.spearmanr(m196["f0_akt_baseline"], m196["AKT_S473"], nan_policy="omit")[0])
    _m196_pr_m, _m196_pp_m = partial_pearson(m196["AKT_S473"].to_numpy(float), m196["v2_akt_phospho"].to_numpy(float), np.column_stack([m196["igf1r_mrna"], m196["pathway_mrna"]]))
    _m196_pr_f, _m196_pp_f = partial_pearson(m196["AKT_S473"].to_numpy(float), m196["v2_akt_phospho"].to_numpy(float), m196["f0_akt_baseline"].to_numpy(float)[:, None])
    _m298_f0_r = float(stats.spearmanr(m298["f0_akt_baseline"], m298["AKT S473"], nan_policy="omit")[0])
    _m298_pr_m, _m298_pp_m = partial_pearson(m298["AKT S473"].to_numpy(float), m298["v2_akt_phospho"].to_numpy(float), np.column_stack([m298["igf1r_mrna"], m298["pathway_mrna"]]))
    _m298_pr_f, _m298_pp_f = partial_pearson(m298["AKT S473"].to_numpy(float), m298["v2_akt_phospho"].to_numpy(float), m298["f0_akt_baseline"].to_numpy(float)[:, None])
    _l1_extras = [
        (float(df_krug_sites["pearson_r_f0_pred_vs_measured_phospho"].median()) if df_krug_sites["pearson_r_f0_pred_vs_measured_phospho"].notna().any() else np.nan, float(df_krug_sites["partial_r_v2_vs_measured_adj_target_mrna"].median()), np.nan, float(df_krug_sites["partial_r_v2_vs_measured_adj_f0"].median()) if df_krug_sites["partial_r_v2_vs_measured_adj_f0"].notna().any() else np.nan, np.nan),
        (_krug_f0_r, _krug_pr_m, _krug_pp_m, _krug_pr_f, _krug_pp_f),
        (float(df_v793_sites["pearson_r_f0_pred_vs_measured_phospho"].median()), float(df_v793_sites["partial_r_v2_vs_measured_adj_igf1r_mrna"].median()), np.nan, float(df_v793_sites["partial_r_v2_vs_measured_adj_f0"].median()), np.nan),
        (_v793_f0_r, _v793_pr_m, _v793_pp_m, _v793_pr_f, _v793_pp_f),
        (_m196_f0_r, _m196_pr_m, _m196_pp_m, _m196_pr_f, _m196_pp_f),
        (_m298_f0_r, _m298_pr_m, _m298_pp_m, _m298_pr_f, _m298_pp_f),
    ]
    for _row, (_rf0, _prm, _ppm, _prf, _ppf) in zip(l1_summary, _l1_extras):
        _row["r_f0_parent_protein_vs_measured_signaling"] = round(float(_rf0), 4) if np.isfinite(_rf0) else np.nan
        _row["partial_r_v2_vs_measured_adj_target_pathway_mrna"] = round(float(_prm), 4) if np.isfinite(_prm) else np.nan
        _row["partial_p_v2_vs_measured_adj_target_pathway_mrna"] = float(_ppm) if np.isfinite(_ppm) else np.nan
        _row["partial_r_v2_vs_measured_adj_f0"] = round(float(_prf), 4) if np.isfinite(_prf) else np.nan
        _row["partial_p_v2_vs_measured_adj_f0"] = float(_ppf) if np.isfinite(_ppf) else np.nan
    df_l1_sum = pd.DataFrame(l1_summary)
    df_l1_sum.to_csv(TBL_DIR / "TABLE_L1A_MEASURED_PHOSPHO_GROUND_TRUTH_SUMMARY.tsv", sep="\t", index=False)


    # LAYER 2: TCGA BRCA (n=1,092) & Pan-Cancer (n=9,414)
    with h5py.File(DATA_DIR / "igf1r_multiomics_v2_decoded.h5", "r") as ho:
        b_sids = [x.decode() for x in ho["tcga_brca/sample_ids"][:]]
        gs_b = [x.decode() for x in ho["tcga_brca/gene_symbols"][:]]
        Y_b = ho["tcga_brca/Y_total"][:].astype(np.float32)
        D_b = ho["tcga_brca/D_shared"][:].astype(np.float32)
        F0_b = ho["tcga_brca/F0"][:].astype(np.float32) if "F0" in ho["tcga_brca"] else (Y_b - D_b)
        b_igf1r = ho["tcga_brca/igf1r_log2tpm"][:].astype(float)
        b_esr1 = ho["tcga_brca/esr1_log2tpm"][:].astype(float)

        d_cb = pd.DataFrame(json.loads((DATA_DIR / "tcga_brca_clinical_ihc.json").read_text()))
        er_m_tcga = dict(d_cb[d_cb["clinicalAttributeId"] == "ER_STATUS_BY_IHC"][["patientId", "value"]].values)
        b_pids = ["-".join(s.split("-")[:3]) for s in b_sids]
        b_er = np.array([er_m_tcga.get(p, "Unknown") for p in b_pids])
        b_sig = -(Y_b @ uY_igf1r).astype(float)
        akt_sb = [i for i, g in enumerate(gs_b) if g in eff_genes]
        b_dsh = np.mean(D_b[:, akt_sb], axis=1).astype(float)
        pd.DataFrame({
            "sample_id": b_sids, "patient_id": b_pids, "er_status_ihc": b_er,
            "esr1_mrna_log2tpm": np.round(b_esr1, 4), "igf1r_mrna_log2tpm": np.round(b_igf1r, 4),
            "v2_predicted_igf1r_signaling_activity": np.round(b_sig, 4),
            "f0_predicted_igf1r_signaling_baseline": np.round(-(F0_b @ uY_igf1r).astype(float), 4),
            "v2_predicted_akt_substrate_phosphorylation": np.round(b_dsh, 4),
        }).to_csv(TBL_DIR / "TABLE_L2A_TCGA_BRCA_SCATTER_1092.tsv", sep="\t", index=False)

        # NOTE: gc["igf_f0"] and gc["esr_f0"] are SCP2000 predicted baseline protein abundance (F0), NOT measured mRNA.
        pan_rows = []
        c_codes = [x.decode() for x in ho["tcga_pancancer_33/cancer_codes"][:]]
        for cc in c_codes:
            gc = ho[f"tcga_pancancer_33/{cc}"]
            igf_v = gc["igf_f0"][:].astype(float)
            esr_v = gc["esr_f0"][:].astype(float)
            ydot2 = gc["Y_dot_bms2"][:].astype(np.float64)
            sig_v = -np.mean(ydot2, axis=1) / norm_mean_u_bms
            r_c, p_c = stats.pearsonr(igf_v, sig_v) if len(igf_v) >= 15 else (np.nan, np.nan)
            row_pan = {
                "tcga_cancer_type": cc, "n_primary_tumors": int(len(igf_v)),
                "mean_esr1_pred_protein_f0": round(float(esr_v.mean()), 4),
                "mean_igf1r_pred_protein_f0": round(float(igf_v.mean()), 4),
                "mean_v2_igf1r_signaling": round(float(sig_v.mean()), 4),
                "pearson_r_igf1r_pred_protein_f0_vs_v2_signaling": round(float(r_c), 4),
                "p_value": float(p_c),
            }
            if "igf1r_log2tpm" in gc and "esr1_log2tpm" in gc:
                igf_m = gc["igf1r_log2tpm"][:].astype(float)
                esr_m = gc["esr1_log2tpm"][:].astype(float)
                r_m, p_m = stats.pearsonr(igf_m, sig_v) if len(igf_m) >= 15 else (np.nan, np.nan)
                row_pan["mean_esr1_mrna_log2tpm"] = round(float(esr_m.mean()), 4)
                row_pan["mean_igf1r_mrna_log2tpm"] = round(float(igf_m.mean()), 4)
                row_pan["pearson_r_igf1r_mrna_vs_v2_signaling"] = round(float(r_m), 4)
                row_pan["p_value_mrna"] = float(p_m)
            pan_rows.append(row_pan)
        pd.DataFrame(pan_rows).to_csv(TBL_DIR / "TABLE_L2B_TCGA_PANCANCER_33CANCERS_9414.tsv", sep="\t", index=False)

        # LAYER 5: Breast Single-Cell 744 states
        sc_sids = [x.decode() for x in ho["breast_sc_744/sample_ids"][:]]
        gs_sc = [x.decode() for x in ho["breast_sc_744/gene_symbols"][:]]
        Y_sc = ho["breast_sc_744/Y_total"][:].astype(float)
        F0_sc = ho["breast_sc_744/F0"][:].astype(float)
        D_sc = ho["breast_sc_744/D_shared"][:].astype(float)

    ji_sc = [i for i, g in enumerate(gs_sc) if g == "IGF1R"][0]
    je_sc = [i for i, g in enumerate(gs_sc) if g == "ESR1"][0]
    akt_sc = [i for i, g in enumerate(gs_sc) if g in eff_genes]
    igf_sc, esr_sc = F0_sc[:, ji_sc], F0_sc[:, je_sc]
    sig_sc = -(Y_sc @ uY_igf1r)
    dsh_sc = np.mean(D_sc[:, akt_sc], axis=1)
    cts_raw = [s.split("__")[-1] for s in sc_sids]
    med_esr_mal = float(np.median(esr_sc[[i for i, c in enumerate(cts_raw) if c == "Malignant"]]))
    clean_ct = []
    for i, c in enumerate(cts_raw):
        if c == "Malignant":
            clean_ct.append("ER+ Luminal Epithelial (Tumor)" if esr_sc[i] >= med_esr_mal else "ER- Basal/Proliferative Epithelial (Tumor)")
        elif c == "pericyte_smc": clean_ct.append("Pericytes & Smooth Muscle")
        elif c == "endothelial": clean_ct.append("Vascular Endothelial")
        elif c == "fibroblast": clean_ct.append("Cancer-Associated Fibroblasts")
        elif c == "myeloid": clean_ct.append("Tumor-Associated Myeloid")
        elif c in ("T_NK", "T_follicular_helper_cell"): clean_ct.append("T & NK Lymphocytes")
        elif c == "B_plasma": clean_ct.append("B & Plasma Cells")
        else: clean_ct.append(c)
    # NOTE: F0_sc is SCP2000 predicted baseline protein abundance (F0), NOT measured mRNA.
    df_sc_states = pd.DataFrame({
        "state_id": sc_sids, "cell_state_category": clean_ct,
        "esr1_pred_protein_f0": np.round(esr_sc, 4), "igf1r_pred_protein_f0": np.round(igf_sc, 4),
        "v2_predicted_akt_substrate_phosphorylation": np.round(dsh_sc, 4),
        "v2_predicted_igf1r_signaling_activity": np.round(sig_sc, 4),
    })
    df_sc_states.to_csv(TBL_DIR / "TABLE_L5A_BREAST_SINGLE_CELL_744STATES.tsv", sep="\t", index=False)
    df_sc_sum = df_sc_states.groupby("cell_state_category", as_index=False).agg(
        n_states=("state_id", "count"), mean_esr1_pred_protein_f0=("esr1_pred_protein_f0", "mean"),
        mean_igf1r_pred_protein_f0=("igf1r_pred_protein_f0", "mean"),
        mean_v2_akt_substrate_phospho=("v2_predicted_akt_substrate_phosphorylation", "mean"),
        mean_v2_igf1r_signaling=("v2_predicted_igf1r_signaling_activity", "mean"),
    ).round(4)
    df_sc_sum.to_csv(TBL_DIR / "TABLE_L5B_BREAST_SINGLE_CELL_SUMMARY.tsv", sep="\t", index=False)

    # =========================================================================
    # LAYER 6: Breast Cancer 10x Visium Spatial Slices (13 Spot-Level Sections)
    # =========================================================================
    vis = dict(np.load(DATA_DIR / "visium_breast_igf1r_spot_cache.npz", allow_pickle=False))
    vis_man = pd.read_csv(DATA_DIR / "visium_breast_slide_manifest.tsv", sep="\t")
    t_genes = [str(g) for g in vis["track_genes"]]
    tg2j = {g: i for i, g in enumerate(t_genes)}
    pw_ps_v = [str(g) for g in vis["pw_parent_sym"]]
    eff_v_cols = [i for i, g in enumerate(pw_ps_v) if g in eff_genes]
    hg_v = [str(h) for h in vis["hgnc_422"]]
    hv2j = {h: i for i, h in enumerate(hg_v)}

    vis_slide_rows = []
    best_slide_spots = None
    best_discord_score = -1e9

    for _, sm in vis_man.iterrows():
        cid_s = str(sm["cohort_id"])
        coords = vis[f"{cid_s}__coords"].astype(float)
        pitch = float(vis[f"{cid_s}__pitch"][0])
        l10_u = vis[f"{cid_s}__log10_umi"].astype(float)
        l2c = vis[f"{cid_s}__log2cpm"].astype(float)
        umi_m = vis[f"{cid_s}__umi"].astype(float)
        etr_m = read_archive(vis, f"{cid_s}__P_pathway").astype(float)
        dsh_m = vis[f"{cid_s}__pw_D_shared"].astype(float)
        yt_m = vis[f"{cid_s}__pw_Y_total"].astype(float)
        f0_m = vis[f"{cid_s}__pw_F0"].astype(float) if f"{cid_s}__pw_F0" in vis else (yt_m - dsh_m)

        esr1_s = l2c[:, tg2j["ESR1"]]
        igf1r_s = l2c[:, tg2j["IGF1R"]]
        igf1_s = l2c[:, tg2j["IGF1"]]
        igf2_s = l2c[:, tg2j["IGF2"]]
        col1_s = l2c[:, tg2j["COL1A1"]]
        epcam_s = l2c[:, tg2j["EPCAM"]]
        lig_igf12 = np.log2(np.maximum(2**igf1_s - 1.0, 0.0) + np.maximum(2**igf2_s - 1.0, 0.0) + 1.0)

        # Spot-level v2 IGF1R-AKT substrate signaling (D_shared across IRS2/AKT/mTOR substrates + mRNA-independent IGF1R/AKT activity)
        v2_akt_spot = np.mean(dsh_m[:, eff_v_cols], axis=1)
        v2_igf1r_etr_spot = 0.5 * etr_m[:, hv2j["IGF1R"]] + 0.5 * np.mean(dsh_m[:, eff_v_cols], axis=1)

        # Ring-1 neighborhood paracrine IGF1/IGF2 ligand level
        dmat = spatial.distance.cdist(coords, coords)
        np.fill_diagonal(dmat, np.inf)
        m_r1 = (dmat >= 0.5 * pitch) & (dmat <= 1.45 * pitch)
        deg = np.maximum(m_r1.sum(axis=1), 1)
        nb_igf12 = (m_r1 @ lig_igf12) / deg

        r_esr_igf1r = float(stats.pearsonr(esr1_s, igf1r_s)[0]) if np.std(esr1_s) > 1e-6 and np.std(igf1r_s) > 1e-6 else np.nan
        r_esr_v2 = float(stats.pearsonr(esr1_s, v2_akt_spot)[0]) if np.std(esr1_s) > 1e-6 else np.nan
        r_igf1r_v2 = float(stats.pearsonr(igf1r_s, v2_akt_spot)[0]) if np.std(igf1r_s) > 1e-6 else np.nan
        f0_akt_spot = np.mean(f0_m[:, eff_v_cols], axis=1)
        pr_paracrine, pp_paracrine = partial_pearson(v2_akt_spot, nb_igf12, np.column_stack([igf1r_s, lig_igf12, l10_u]))
        pr_paracrine_f0, pp_paracrine_f0 = partial_pearson(f0_akt_spot, nb_igf12, np.column_stack([igf1r_s, lig_igf12, l10_u]))
        pr_paracrine_adj_f0, pp_paracrine_adj_f0 = partial_pearson(v2_akt_spot, nb_igf12, np.column_stack([igf1r_s, lig_igf12, l10_u, f0_akt_spot]))
        r_esr_f0 = float(stats.pearsonr(esr1_s, f0_akt_spot)[0]) if np.std(esr1_s) > 1e-6 and np.std(f0_akt_spot) > 1e-6 else np.nan

        er_hi = esr1_s >= np.percentile(esr1_s, 75.0)
        er_lo = esr1_s <= np.percentile(esr1_s, 25.0)
        igf1r_diff_er = float(igf1r_s[er_hi].mean() - igf1r_s[er_lo].mean())
        v2_diff_er = float(v2_akt_spot[er_hi].mean() - v2_akt_spot[er_lo].mean())

        vis_slide_rows.append({
            "cohort_id": cid_s,
            "slide_label": str(sm["slide_label"]),
            "n_spots": int(len(coords)),
            "esr1_pos_spot_pct": round(100.0 * float((umi_m[:, tg2j["ESR1"]] > 0).mean()), 1),
            "igf1r_pos_spot_pct": round(100.0 * float((umi_m[:, tg2j["IGF1R"]] > 0).mean()), 1),
            "igf1_or_igf2_pos_spot_pct": round(100.0 * float(((umi_m[:, tg2j["IGF1"]] + umi_m[:, tg2j["IGF2"]]) > 0).mean()), 1),
            "pearson_r_esr1_vs_igf1r_mrna": round(r_esr_igf1r, 4) if np.isfinite(r_esr_igf1r) else np.nan,
            "pearson_r_esr1_vs_v2_signaling": round(r_esr_v2, 4) if np.isfinite(r_esr_v2) else np.nan,
            "pearson_r_igf1r_mrna_vs_v2_signaling": round(r_igf1r_v2, 4) if np.isfinite(r_igf1r_v2) else np.nan,
            "er_high_minus_low_igf1r_mrna": round(igf1r_diff_er, 4),
            "er_high_minus_low_v2_signaling": round(v2_diff_er, 4),
            "pearson_r_esr1_vs_f0_baseline": round(r_esr_f0, 4) if np.isfinite(r_esr_f0) else np.nan,
            "partial_r_neighbor_igf1_igf2_vs_v2_signaling": pr_paracrine,
            "partial_p_neighbor_igf1_igf2": pp_paracrine,
            "partial_r_neighbor_igf1_igf2_vs_f0_baseline": pr_paracrine_f0,
            "partial_p_neighbor_igf1_igf2_f0_baseline": pp_paracrine_f0,
            "partial_r_neighbor_igf1_igf2_vs_v2_adj_f0": pr_paracrine_adj_f0,
            "partial_p_neighbor_igf1_igf2_adj_f0": pp_paracrine_adj_f0,
        })

        # Pick best ER+ showcase slide with high ESR1/IGF1R dynamic range & clear spatial discordance
        disc_sc = (igf1r_diff_er - 3.0 * v2_diff_er) if float((umi_m[:, tg2j["ESR1"]] > 0).mean()) >= 0.20 else -1e9
        if disc_sc > best_discord_score:
            best_discord_score = disc_sc
            best_slide_spots = pd.DataFrame({
                "cohort_id": cid_s,
                "slide_label": str(sm["slide_label"]),
                "x": coords[:, 0],
                "y": coords[:, 1],
                "esr1_mrna_log2cpm": np.round(esr1_s, 4),
                "igf1r_mrna_log2cpm": np.round(igf1r_s, 4),
                "igf1_igf2_ligand_log2cpm": np.round(lig_igf12, 4),
                "neighbor_ring1_igf1_igf2": np.round(nb_igf12, 4),
                "stromal_col1a1_log2cpm": np.round(col1_s, 4),
                "epithelial_epcam_log2cpm": np.round(epcam_s, 4),
                "v2_predicted_igf1r_akt_signaling": np.round(v2_akt_spot, 4),
            })

    df_vis_slides = pd.DataFrame(vis_slide_rows)
    df_vis_slides.to_csv(TBL_DIR / "TABLE_L6A_BREAST_VISIUM_13SLIDES_SUMMARY.tsv", sep="\t", index=False)
    if best_slide_spots is not None:
        best_slide_spots.to_csv(TBL_DIR / "TABLE_L6B_SHOWCASE_BREAST_VISIUM_SPOTS.tsv", sep="\t", index=False)

    print("=== LAYER 1 GROUND-TRUTH SUMMARY ===")
    print(df_l1_sum.to_string(index=False))
    print("\n=== LAYER 5 SINGLE-CELL SUMMARY ===")
    print(df_sc_sum.to_string(index=False))
    print("\n=== LAYER 6 VISIUM 13 SLIDES SUMMARY ===")
    print(df_vis_slides.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
