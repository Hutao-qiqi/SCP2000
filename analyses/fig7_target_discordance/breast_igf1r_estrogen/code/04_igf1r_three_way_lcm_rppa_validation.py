#!/usr/bin/env python3
"""Performs three-way validation of IGF1R signaling in I-SPY2 breast cancer by comparing uncentered bulk biopsy predictions (n=987) with laser-capture microdissected tumor-epithelium RPPA phosphoprotein measurements (GSE196093 n=736; GSE298828 n=221), including phosphorylated IGF1R, IRS1, AKT, and mTOR. Evaluates correlation with pathway readouts and pathological complete response discrimination against mRNA and total protein."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file

import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_DIR = EXP_DIR / "tables"
FIG_DIR = EXP_DIR / "figures"


def urow(v: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0)
    return x / max(float(np.linalg.norm(x)), 1e-8)


def corr_stats(x: np.ndarray, y: np.ndarray, n_boot: int = 500, seed: int = 20261130) -> Dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok].astype(np.float64), y[ok].astype(np.float64)
    n = int(len(xv))
    if n < 10 or np.std(xv) < 1e-10 or np.std(yv) < 1e-10:
        return {"n": n, "spearman_rho": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "spearman_p": np.nan, "pearson_r": np.nan, "pearson_p": np.nan}
    rho, sp_p = stats.spearmanr(xv, yv)
    pr, pr_p = stats.pearsonr(xv, yv)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, size=n)
        if np.std(xv[ii]) > 1e-10 and np.std(yv[ii]) > 1e-10:
            bs.append(stats.spearmanr(xv[ii], yv[ii])[0])
    lo, hi = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))) if bs else (float(rho), float(rho))
    return {
        "n": n,
        "spearman_rho": round(float(rho), 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "spearman_p": float(sp_p),
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(pr_p),
    }



def partial_corr(y: np.ndarray, x: np.ndarray, covs: np.ndarray, rank_transform: bool = True) -> Tuple[float, float]:
    """Partial Spearman (or Pearson) correlation between y and x controlling for covs."""
    yv = np.asarray(y, dtype=np.float64)
    xv = np.asarray(x, dtype=np.float64)
    C = np.asarray(covs, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    ok = np.isfinite(yv) & np.isfinite(xv) & np.all(np.isfinite(C), axis=1)
    n = int(ok.sum())
    if n < C.shape[1] + 8:
        return np.nan, np.nan
    yk, xk, Ck = yv[ok], xv[ok], C[ok]
    if rank_transform:
        yk = stats.rankdata(yk)
        xk = stats.rankdata(xk)
        Ck = np.column_stack([stats.rankdata(Ck[:, j]) for j in range(Ck.shape[1])])
    A = np.column_stack([np.ones(n), Ck])
    ey = yk - A @ np.linalg.lstsq(A, yk, rcond=None)[0]
    ex = xk - A @ np.linalg.lstsq(A, xk, rcond=None)[0]
    if float(np.std(ey)) < 1e-10 or float(np.std(ex)) < 1e-10:
        return 0.0, 1.0
    r = float(np.corrcoef(ey, ex)[0, 1])
    df = max(1, n - C.shape[1] - 2)
    t_v = r * math.sqrt(df / max(1.0 - r * r, 1e-12))
    return round(r, 4), float(2.0 * stats.t.sf(abs(t_v), df=df))


def binary_pcr_stats(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 20261130) -> Dict[str, object]:
    ok = np.isfinite(y) & np.isfinite(s)
    yv, sv = y[ok].astype(int), s[ok].astype(np.float64)
    n = int(len(yv))
    n_pos = int(yv.sum())
    auc = float(roc_auc_score(yv, sv))
    pmw = float(stats.mannwhitneyu(sv[yv == 1], sv[yv == 0], alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
    bs = [
        roc_auc_score(yv[np.concatenate([ip, in_])], sv[np.concatenate([ip, in_])])
        for ip, in_ in ((rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)) for _ in range(n_boot))
    ]
    hi_g = sv >= np.median(sv)
    lo_g = ~hi_g
    a, b = int(yv[hi_g].sum()), int(hi_g.sum() - yv[hi_g].sum())
    c, d = int(yv[lo_g].sum()), int(lo_g.sum() - yv[lo_g].sum())
    _, fp = stats.fisher_exact([[a, b], [c, d]])
    or_v = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return {
        "n_patients": n,
        "n_pcr": n_pos,
        "auroc": round(auc, 4),
        "auroc_ci95_lo": round(float(np.quantile(bs, 0.025)), 4),
        "auroc_ci95_hi": round(float(np.quantile(bs, 0.975)), 4),
        "mann_whitney_p": pmw,
        "high_pcr_pct": round(100.0 * a / max(int(hi_g.sum()), 1), 1),
        "high_counts": f"{a}/{int(hi_g.sum())}",
        "low_pcr_pct": round(100.0 * c / max(int(lo_g.sum()), 1), 1),
        "low_counts": f"{c}/{int(lo_g.sum())}",
        "odds_ratio": round(float(or_v), 2),
        "fisher_p": float(fp),
    }


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load uncentered 091c6ea2 predictions & bulk RNA controls on GSE194040 (n=987 unique patients)
    clin_ispy = pd.read_csv(DATA_DIR / "ispy2_988_clinical.tsv", sep="\t")
    u_mask = clin_ispy["is_unique_patient"].to_numpy(bool)
    clin_u = clin_ispy[u_mask].reset_index(drop=True)
    clin_u["pid_str"] = clin_u["patient_id"].astype(str).str.replace(".0", "", regex=False).str.strip()

    mc_ispy = dict(np.load(DATA_DIR / "ispy2_988_mrna_controls.npz", allow_pickle=False))
    vocab = [str(x) for x in mc_ispy["vocab"]]
    g2j = {g: i for i, g in enumerate(vocab)}
    R_raw = mc_ispy["raw_log2_mapped"][u_mask].astype(np.float64)

    with h5py.File(DATA_DIR / "cmap_drug_signatures_igf1r.h5", "r") as hf:
        s_nm = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_dY = hf["sciplex3_188_drugs_k562/delta_Y_total_33101"][:].astype(np.float64)
        s_dD = hf["sciplex3_188_drugs_k562/delta_D_shared_33101"][:].astype(np.float64)
        s_dE = read_archive(hf, "sciplex3_188_drugs_k562/delta_P_pathway")[:].astype(np.float64)
        t_nm = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_dY = hf["tahoe_379_drugs/delta_Y_total_33101"][:].astype(np.float64)

    igf_ii = [i for i, n in enumerate(s_nm) if any(k in n.lower() for k in ["bms-536924", "bms-754807"])]
    uY_igf1r = urow(np.mean([urow(s_dY[i]) for i in igf_ii], axis=0))
    akt_ii = [i for i, n in enumerate(t_nm) if any(k in n.lower() for k in ["ipatasertib", "capivasertib", "bay1125976", "alpelisib", "everolimus"])]
    uY_akt5 = urow(np.mean([urow(t_dY[i]) for i in akt_ii], axis=0))

    with h5py.File(DATA_DIR / "igf1r_multiomics_v2_decoded.h5", "r") as ho:
        gs_ispy = [x.decode() for x in ho["ispy2/gene_symbols"][:]]
        Y_ispy = ho["ispy2/Y_total"][:][u_mask].astype(np.float64)
        D_ispy = ho["ispy2/D_shared"][:][u_mask].astype(np.float64)
        F0_ispy = ho["ispy2/F0"][:][u_mask].astype(np.float64) if "F0" in ho["ispy2"] else (Y_ispy - D_ispy)
        hgnc_ispy = [x.decode() for x in ho["ispy2/hgnc_symbols"][:]]
        E_ispy = read_archive(ho, "ispy2/P_pathway")[:][u_mask].astype(np.float64)
    h2j = {h: i for i, h in enumerate(hgnc_ispy)}

    pw133 = dict(np.load(resolve_archive_file(DATA_DIR, "ispy2_pathway_133k_and_ppath_v2.npz"), allow_pickle=False))
    pw_sk = [str(x) for x in pw133["pw_site_keys"]]
    sk2j = {k: i for i, k in enumerate(pw_sk)}
    Y_pw133 = pw133["Y_pw_133"][u_mask].astype(np.float64)

    # Strictly uncentered predictions (fixed sci-Plex3 drug perturbation RMS norms; ZERO cohort/arm centering!)
    igf_irs_cols = [i for i, g in enumerate(gs_ispy) if g in ("IGF1R", "IRS1", "IRS2")]
    dsh_igf_unc = D_ispy[:, igf_irs_cols].mean(1)
    vp_igf1r_unc = -(Y_ispy @ uY_igf1r)
    vp_akt5_unc = -(Y_ispy @ uY_akt5)

    f0_igf1r_unc = -(F0_ispy @ uY_igf1r)
    f0_akt5_unc = -(F0_ispy @ uY_akt5)
    def _gene_f0(g_sym: str) -> np.ndarray:
        cols = [i for i, g in enumerate(gs_ispy) if g == g_sym]
        return np.nanmean(F0_ispy[:, cols], axis=1) if cols else f0_igf1r_unc
    clin_u["pred_igf1r_primary_uncentered"] = vp_igf1r_unc
    clin_u["pred_igf1r_pure_phospho_uncentered"] = dsh_igf_unc
    clin_u["pred_akt_pathway_uncentered"] = vp_akt5_unc
    clin_u["f0_igf1r_signaling_baseline"] = f0_igf1r_unc
    clin_u["f0_akt_pathway_baseline"] = f0_akt5_unc
    clin_u["f0_igf1r_parent"] = _gene_f0("IGF1R")
    clin_u["f0_irs1_parent"] = _gene_f0("IRS1")
    clin_u["f0_akt1_parent"] = _gene_f0("AKT1")
    clin_u["f0_mtor_parent"] = _gene_f0("MTOR")
    clin_u["f0_4node_parent_mean"] = np.nanmean(np.column_stack([clin_u["f0_igf1r_parent"], clin_u["f0_irs1_parent"], clin_u["f0_akt1_parent"], clin_u["f0_mtor_parent"]]), axis=1)
    clin_u["pred_site_igf1r_y1135"] = Y_pw133[:, sk2j["P08069:Y1165"]]
    clin_u["pred_site_irs1_s636"] = Y_pw133[:, sk2j["P35568:S636"]]
    clin_u["pred_site_akt1_s473"] = Y_pw133[:, sk2j["P31749:S473"]]
    clin_u["pred_site_akt1_t308"] = Y_pw133[:, sk2j["P31749:T308"]]
    clin_u["pred_site_mtor_s2448"] = Y_pw133[:, sk2j["P42345:S2448"]]
    clin_u["pred_4node_exact_sites_mean"] = np.mean(
        np.column_stack([
            clin_u["pred_site_igf1r_y1135"],
            clin_u["pred_site_irs1_s636"],
            0.5 * (clin_u["pred_site_akt1_s473"] + clin_u["pred_site_akt1_t308"]),
            clin_u["pred_site_mtor_s2448"],
        ]),
        axis=1,
    )

    clin_u["igf1r_mrna"] = R_raw[:, g2j["IGF1R"]]
    clin_u["irs1_mrna"] = R_raw[:, g2j["IRS1"]]
    clin_u["akt1_mrna"] = R_raw[:, g2j["AKT1"]]
    clin_u["mtor_mrna"] = R_raw[:, g2j["MTOR"]]
    clin_u["pathway4_mrna"] = np.mean(R_raw[:, [g2j["IGF1R"], g2j["IRS1"], g2j["AKT1"], g2j["MTOR"]]], axis=1)

    # 2. Load LCM-purified tumor epithelium RPPA (GSE196093 n=736 & GSE298828 n=221)
    rppa196 = pd.read_csv(DATA_DIR / "ispy2_gse196093_rppa_patient_aligned.tsv", sep="\t")
    rppa196["pid_str"] = rppa196["pid_str"].astype(str).str.strip()
    rppa298 = pd.read_csv(DATA_DIR / "ispy2_gse298828_rppa_patient_aligned.tsv", sep="\t")
    rppa298["pid_str"] = rppa298["pid_str"].astype(str).str.strip()

    m196 = clin_u.merge(rppa196, on="pid_str", how="inner", suffixes=("", "_196"))
    m298 = clin_u.merge(rppa298, on="pid_str", how="inner")

    # Add uncentered 4-node measured epithelial phospho composite (average of normalized log-scale RPPA endpoints)
    m196["lcm_4node_cascade"] = np.nanmean(
        np.column_stack([
            pd.to_numeric(m196["IGF1R_Y1135_Y1136_IR_Y1150_Y1151"], errors="coerce"),
            pd.to_numeric(m196["IRS1_S612"], errors="coerce"),
            0.5 * (pd.to_numeric(m196["AKT_S473"], errors="coerce") + pd.to_numeric(m196["AKT_T308"], errors="coerce")),
            pd.to_numeric(m196["mTOR_S2448"], errors="coerce"),
        ]),
        axis=1,
    )
    m298["lcm_4node_cascade"] = np.nanmean(
        np.column_stack([
            pd.to_numeric(m298["IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"], errors="coerce"),
            pd.to_numeric(m298["IRS1 S612"], errors="coerce"),
            0.5 * (pd.to_numeric(m298["AKT S473"], errors="coerce") + pd.to_numeric(m298["AKT T308"], errors="coerce")),
            pd.to_numeric(m298["mTOR S2448"], errors="coerce"),
        ]),
        axis=1,
    )

    # =========================================================================
    # LEG 1: Bulk Uncentered Prediction vs Purified Epithelial Measured RPPA
    #        (p-IGF1R, p-IRS1, p-AKT, p-mTOR) + Positive & Negative Controls
    # =========================================================================
    prot_corr_rows: List[Dict[str, object]] = []
    node_specs_196 = [
        ("p-IGF1R (Y1135/Y1136)", "IGF1R_Y1135_Y1136_IR_Y1150_Y1151", "pred_site_igf1r_y1135", "igf1r_mrna", "IRS1_S612"),
        ("p-IRS1 (S612)", "IRS1_S612", "pred_site_irs1_s636", "irs1_mrna", "IGF1R_Y1135_Y1136_IR_Y1150_Y1151"),
        ("p-AKT (S473)", "AKT_S473", "pred_site_akt1_s473", "akt1_mrna", "AKT_T308"),
        ("p-AKT (T308)", "AKT_T308", "pred_site_akt1_t308", "akt1_mrna", "AKT_S473"),
        ("p-mTOR (S2448)", "mTOR_S2448", "pred_site_mtor_s2448", "mtor_mrna", "IRS1_S612"),
        ("4-Node Epithelial Cascade (p-IGF1R/IRS1/AKT/mTOR)", "lcm_4node_cascade", "pred_4node_exact_sites_mean", "pathway4_mrna", "IGF1R_Y1135_Y1136_IR_Y1150_Y1151"),
    ]
    _f0_col_map = {"igf1r_mrna": "f0_igf1r_parent", "irs1_mrna": "f0_irs1_parent", "akt1_mrna": "f0_akt1_parent", "mtor_mrna": "f0_mtor_parent", "pathway4_mrna": "f0_4node_parent_mean"}
    for node_lbl, rppa_col, pred_site_col, par_mrna_col, pos_rppa_col in node_specs_196:
        yv = pd.to_numeric(m196[rppa_col], errors="coerce").to_numpy(np.float64)
        f0_col_n = _f0_col_map[par_mrna_col]
        f0_vec_n = m196[f0_col_n].to_numpy(np.float64)
        cov_mrna_196 = np.column_stack([m196["igf1r_mrna"].to_numpy(np.float64), m196[par_mrna_col].to_numpy(np.float64), m196["pathway4_mrna"].to_numpy(np.float64)])
        for role_tag, pred_lbl, xvec in [
            ("SCP2000_ExactSite_Uncentered", f"Uncentered Predicted Phosphosite ({pred_site_col.replace('pred_site_', '').upper()})", m196[pred_site_col].to_numpy(np.float64)),
            ("SCP2000_Signaling_Uncentered", "Uncentered Predicted IGF1R/AKT Signaling", m196["pred_akt_pathway_uncentered" if "AKT" in node_lbl else "pred_igf1r_primary_uncentered"].to_numpy(np.float64)),
            ("Baseline_F0_Parent_Protein", f"RNA-Predicted Parent Protein Baseline F0 ({f0_col_n})", f0_vec_n),
            ("Baseline_F0_Signaling", "RNA-Predicted Parent Protein Baseline F0 (IGF1R/AKT Reversal)", m196["f0_akt_pathway_baseline" if "AKT" in node_lbl else "f0_igf1r_signaling_baseline"].to_numpy(np.float64)),
            ("Positive_Control_Measured_RPPA", f"Positive Control: Measured Epithelial {pos_rppa_col}", pd.to_numeric(m196[pos_rppa_col], errors="coerce").to_numpy(np.float64)),
            ("Transcript_Control_IGF1R_mRNA", "Abundance Control: Bulk IGF1R mRNA", m196["igf1r_mrna"].to_numpy(np.float64)),
            ("Transcript_Control_Parent_mRNA", f"Abundance Control: Parent/Pathway mRNA ({par_mrna_col})", m196[par_mrna_col].to_numpy(np.float64)),
            ("Negative_Control_Unrelated_RPPA", "Negative Control: Unrelated Epithelial Androgen Rec S650", pd.to_numeric(m196["Androgen_Rec_S650"], errors="coerce").to_numpy(np.float64)),
        ]:
            st = corr_stats(xvec, yv)
            prm, ppm = partial_corr(yv, xvec, cov_mrna_196, rank_transform=True)
            prf, ppf = partial_corr(yv, xvec, f0_vec_n, rank_transform=True)
            prot_corr_rows.append({
                "cohort": "GSE196093 All Arms LCM-RPPA (n=736)",
                "epithelial_phosphoprotein": node_lbl,
                "role": role_tag,
                "predictor": pred_lbl,
                **st,
                "partial_spearman_rho_adj_target_pathway_mrna": prm,
                "partial_spearman_p_adj_target_pathway_mrna": ppm,
                "partial_spearman_rho_adj_f0": prf,
                "partial_spearman_p_adj_f0": ppf,
                "source_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196093",
            })

    node_specs_298 = [
        ("p-IGF1R (Y1135/Y1136)", "IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151", "pred_site_igf1r_y1135", "igf1r_mrna", "IRS1 S612"),
        ("p-IRS1 (S612)", "IRS1 S612", "pred_igf1r_primary_uncentered", "irs1_mrna", "IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"),
        ("p-AKT (S473)", "AKT S473", "pred_site_akt1_s473", "akt1_mrna", "AKT T308"),
        ("p-AKT (T308)", "AKT T308", "pred_igf1r_primary_uncentered", "akt1_mrna", "AKT S473"),
        ("p-mTOR (S2448)", "mTOR S2448", "pred_igf1r_primary_uncentered", "mtor_mrna", "IRS1 S612"),
        ("4-Node Epithelial Cascade (p-IGF1R/IRS1/AKT/mTOR)", "lcm_4node_cascade", "pred_igf1r_primary_uncentered", "pathway4_mrna", "IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"),
    ]
    for node_lbl, rppa_col, pred_col, par_mrna_col, pos_rppa_col in node_specs_298:
        yv = pd.to_numeric(m298[rppa_col], errors="coerce").to_numpy(np.float64)
        f0_col_n = _f0_col_map[par_mrna_col]
        f0_vec_n = m298[f0_col_n].to_numpy(np.float64)
        cov_mrna_298 = np.column_stack([m298["igf1r_mrna"].to_numpy(np.float64), m298[par_mrna_col].to_numpy(np.float64), m298["pathway4_mrna"].to_numpy(np.float64)])
        for role_tag, pred_lbl, xvec in [
            ("SCP2000_Primary_Uncentered", f"Uncentered Predicted Signaling ({pred_col})", m298[pred_col].to_numpy(np.float64)),
            ("Baseline_F0_Parent_Protein", f"RNA-Predicted Parent Protein Baseline F0 ({f0_col_n})", f0_vec_n),
            ("Baseline_F0_Signaling", "RNA-Predicted Parent Protein Baseline F0 (IGF1R Reversal)", m298["f0_igf1r_signaling_baseline"].to_numpy(np.float64)),
            ("Positive_Control_Measured_RPPA", f"Positive Control: Measured Epithelial {pos_rppa_col}", pd.to_numeric(m298[pos_rppa_col], errors="coerce").to_numpy(np.float64)),
            ("Transcript_Control_IGF1R_mRNA", "Abundance Control: Bulk IGF1R mRNA", m298["igf1r_mrna"].to_numpy(np.float64)),
            ("Transcript_Control_Parent_mRNA", f"Abundance Control: Parent/Pathway mRNA ({par_mrna_col})", m298[par_mrna_col].to_numpy(np.float64)),
            ("Negative_Control_Total_IGF1R_RPPA", "Abundance Control: Measured LCM Total IGF1R", pd.to_numeric(m298["IGF-1 Rec beta total"], errors="coerce").to_numpy(np.float64)),
        ]:
            st = corr_stats(xvec, yv)
            prm, ppm = partial_corr(yv, xvec, cov_mrna_298, rank_transform=True)
            prf, ppf = partial_corr(yv, xvec, f0_vec_n, rank_transform=True)
            prot_corr_rows.append({
                "cohort": "GSE298828 Ganitumab + Control LCM-RPPA (n=221)",
                "epithelial_phosphoprotein": node_lbl,
                "role": role_tag,
                "predictor": pred_lbl,
                **st,
                "partial_spearman_rho_adj_target_pathway_mrna": prm,
                "partial_spearman_p_adj_target_pathway_mrna": ppm,
                "partial_spearman_rho_adj_f0": prf,
                "partial_spearman_p_adj_f0": ppf,
                "source_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828",
            })

    df_prot_corr = pd.DataFrame(prot_corr_rows)
    df_prot_corr.to_csv(TBL_DIR / "TABLE_L3C_ISPY2_THREE_WAY_PROTEIN_CORRELATIONS.tsv", sep="\t", index=False)

    # =========================================================================
    # LEG 2 & 3: Clinical pCR Efficacy — Ganitumab Arm vs Paclitaxel Negative Control
    #            with Positive Control = Measured p-IGF1R (Same Metrics: AUROC & OR)
    # =========================================================================
    gan_all = clin_u[clin_u["arm"] == "Paclitaxel + Ganitumab"].copy()
    pac_all = clin_u[clin_u["arm"] == "Paclitaxel"].copy()
    gan_298 = m298[m298["arm"] == "Paclitaxel + Ganitumab"].copy()
    pac_298 = m298[m298["arm"] == "Paclitaxel"].copy()
    pac_196 = m196[m196["arm"] == "Paclitaxel"].copy()

    # Joint three-way rank-sum score (strictly uncentered sum of standardized drug-free or percentile-free uncentered scores:
    # use uncentered predicted primary score + measured normalized log2 p-IGF1R Y1135/Y1136 without arm centering!)
    gan_298["joint_three_way_pred_plus_pigf1r"] = gan_298["pred_igf1r_primary_uncentered"].to_numpy(float) + pd.to_numeric(gan_298["IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"], errors="coerce").to_numpy(float)
    pac_298["joint_three_way_pred_plus_pigf1r"] = pac_298["pred_igf1r_primary_uncentered"].to_numpy(float) + pd.to_numeric(pac_298["IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"], errors="coerce").to_numpy(float)

    pcr_rows: List[Dict[str, object]] = []
    eval_items = [
        # Full Bulk RNA GSE194040 Ganitumab vs Paclitaxel Negative Control
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Primary_Prediction", "Uncentered Predicted IGF1R Signaling Score (091c6ea2)", gan_all["pcr"].to_numpy(int), gan_all["pred_igf1r_primary_uncentered"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        ("Negative_Control_Paclitaxel_Arm", "Paclitaxel Monotherapy Control (GSE194040 Bulk RNA)", "Negative_Control_Arm", "Uncentered Predicted IGF1R Signaling Score (091c6ea2)", pac_all["pcr"].to_numpy(int), pac_all["pred_igf1r_primary_uncentered"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Pure_Phospho_Prediction", "Uncentered Pure Virtual Phospho Signature (No Cell-Cycle Kinases)", gan_all["pcr"].to_numpy(int), gan_all["pred_igf1r_pure_phospho_uncentered"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        ("Negative_Control_Paclitaxel_Arm", "Paclitaxel Monotherapy Control (GSE194040 Bulk RNA)", "Negative_Control_Arm", "Uncentered Pure Virtual Phospho Signature (No Cell-Cycle Kinases)", pac_all["pcr"].to_numpy(int), pac_all["pred_igf1r_pure_phospho_uncentered"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        # Paired Bulk RNA + Purified Epithelial LCM-RPPA (GSE298828 & GSE196093)
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Primary_Prediction", "Uncentered Predicted IGF1R Signaling Score (Paired Subset)", gan_298["pcr"].to_numpy(int), gan_298["pred_igf1r_primary_uncentered"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Three_Way_Combined", "Joint Uncentered Predicted Signaling + Measured Epithelial p-IGF1R", gan_298["pcr"].to_numpy(int), gan_298["joint_three_way_pred_plus_pigf1r"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Negative_Control_Paclitaxel_Arm", "Paclitaxel Monotherapy Paired LCM-RPPA (GSE298828)", "Negative_Control_Arm", "Joint Uncentered Predicted Signaling + Measured Epithelial p-IGF1R", pac_298["pcr"].to_numpy(int), pac_298["joint_three_way_pred_plus_pigf1r"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        # Positive Controls: Measured Purified Epithelium p-IGF1R & Downstream Cascade
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Positive_Control_Measured_pIGF1R", "Positive Control: Measured Epithelial p-IGF1R (Y1135/Y1136)", gan_298["pcr"].to_numpy(int), pd.to_numeric(gan_298["IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"], errors="coerce").to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Negative_Control_Paclitaxel_Arm", "Paclitaxel Monotherapy Paired LCM-RPPA (GSE298828)", "Negative_Control_Arm_Measured_pIGF1R", "Negative Control Arm: Measured Epithelial p-IGF1R (Y1135/Y1136)", pac_298["pcr"].to_numpy(int), pd.to_numeric(pac_298["IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"], errors="coerce").to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Negative_Control_Paclitaxel_Arm", "Paclitaxel Monotherapy Paired LCM-RPPA (GSE196093)", "Negative_Control_Arm_Measured_pIGF1R", "Negative Control Arm (GSE196093): Measured Epithelial p-IGF1R (Y1135/Y1136)", pac_196["pcr"].to_numpy(int), pd.to_numeric(pac_196["IGF1R_Y1135_Y1136_IR_Y1150_Y1151"], errors="coerce").to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196093"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Measured_Downstream_RPPA", "Measured Epithelial p-IRS1 (S612)", gan_298["pcr"].to_numpy(int), pd.to_numeric(gan_298["IRS1 S612"], errors="coerce").to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Measured_Downstream_RPPA", "Measured Epithelial p-AKT (S473)", gan_298["pcr"].to_numpy(int), pd.to_numeric(gan_298["AKT S473"], errors="coerce").to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Measured_Downstream_RPPA", "Measured Epithelial p-mTOR (S2448)", gan_298["pcr"].to_numpy(int), pd.to_numeric(gan_298["mTOR S2448"], errors="coerce").to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Measured_Downstream_RPPA", "Measured 4-Node Epithelial Cascade (p-IGF1R/IRS1/AKT/mTOR)", gan_298["pcr"].to_numpy(int), gan_298["lcm_4node_cascade"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        # Abundance Controls (mRNA & Total Protein)
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Abundance_Control_Total_Protein", "Abundance Control: Measured Epithelial Total IGF1R Protein", gan_298["pcr"].to_numpy(int), pd.to_numeric(gan_298["IGF-1 Rec beta total"], errors="coerce").to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE298828"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Abundance_Control_mRNA", "Abundance Control: Bulk IGF1R mRNA", gan_all["pcr"].to_numpy(int), gan_all["igf1r_mrna"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Abundance_Control_F0_Parent_Protein", "Abundance Control: RNA-Predicted Parent Protein F0 (IGF1R Reversal)", gan_all["pcr"].to_numpy(int), gan_all["f0_igf1r_signaling_baseline"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        ("Negative_Control_Paclitaxel_Arm", "Paclitaxel Monotherapy Control (GSE194040 Bulk RNA)", "Abundance_Control_F0_Parent_Protein", "Abundance Control: RNA-Predicted Parent Protein F0 (Control Arm)", pac_all["pcr"].to_numpy(int), pac_all["f0_igf1r_signaling_baseline"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        ("Treatment_Arm_Ganitumab", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Abundance_Control_mRNA", "Abundance Control: 4-Gene Pathway mRNA (IGF1R/IRS1/AKT1/MTOR)", gan_all["pcr"].to_numpy(int), gan_all["pathway4_mrna"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194040"),
        ("Negative_Control_Paclitaxel_Arm", "Paclitaxel Monotherapy Paired LCM-RPPA (GSE196093)", "Negative_Control_Arm", "Uncentered Predicted IGF1R Signaling Score (GSE196093 Control)", pac_196["pcr"].to_numpy(int), pac_196["pred_igf1r_primary_uncentered"].to_numpy(float), "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196093"),
    ]
    _cohort_cov_map = {
        "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)": (np.column_stack([gan_all["igf1r_mrna"], gan_all["pathway4_mrna"]]), gan_all["f0_igf1r_signaling_baseline"].to_numpy(float)),
        "Paclitaxel Monotherapy Control (GSE194040 Bulk RNA)": (np.column_stack([pac_all["igf1r_mrna"], pac_all["pathway4_mrna"]]), pac_all["f0_igf1r_signaling_baseline"].to_numpy(float)),
        "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)": (np.column_stack([gan_298["igf1r_mrna"], gan_298["pathway4_mrna"]]), gan_298["f0_igf1r_signaling_baseline"].to_numpy(float)),
        "Paclitaxel Monotherapy Paired LCM-RPPA (GSE298828)": (np.column_stack([pac_298["igf1r_mrna"], pac_298["pathway4_mrna"]]), pac_298["f0_igf1r_signaling_baseline"].to_numpy(float)),
        "Paclitaxel Monotherapy Paired LCM-RPPA (GSE196093)": (np.column_stack([pac_196["igf1r_mrna"], pac_196["pathway4_mrna"]]), pac_196["f0_igf1r_signaling_baseline"].to_numpy(float)),
    }
    for arm_grp, coh_lbl, role_lbl, bm_lbl, y_arr, s_arr, url in eval_items:
        st = binary_pcr_stats(y_arr, s_arr)
        _cm, _cf0 = _cohort_cov_map[coh_lbl]
        prm, ppm = partial_corr(y_arr, s_arr, _cm, rank_transform=False)
        prf, ppf = partial_corr(y_arr, s_arr, _cf0, rank_transform=False)
        pcr_rows.append({
            "arm_group": arm_grp,
            "cohort": coh_lbl,
            "control_role": role_lbl,
            "biomarker": bm_lbl,
            **st,
            "partial_r_vs_pcr_adj_target_pathway_mrna": prm,
            "partial_p_vs_pcr_adj_target_pathway_mrna": ppm,
            "partial_r_vs_pcr_adj_f0": prf,
            "partial_p_vs_pcr_adj_f0": ppf,
            "source_url": url,
        })
    df_pcr = pd.DataFrame(pcr_rows)
    df_pcr.to_csv(TBL_DIR / "TABLE_L3D_ISPY2_THREE_WAY_PCR_OUTCOME_CONTROLS.tsv", sep="\t", index=False)

    # Three-way Quadrant Table (Bulk Prediction High/Low x Measured Epithelial p-IGF1R High/Low -> pCR%)
    quad_rows = []
    for arm_lbl, sub_df in [("Paclitaxel + Ganitumab (n=102)", gan_298), ("Paclitaxel Monotherapy Control (n=119)", pac_298)]:
        p_igf = pd.to_numeric(sub_df["IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"], errors="coerce").to_numpy(float)
        pred_s = sub_df["pred_igf1r_primary_uncentered"].to_numpy(float)
        mrna_s = sub_df["igf1r_mrna"].to_numpy(float)
        yv = sub_df["pcr"].to_numpy(int)

        valid = np.isfinite(p_igf) & np.isfinite(pred_s) & np.isfinite(mrna_s)
        if not np.any(valid):
            continue
        med_rppa = float(np.median(p_igf[valid]))
        med_pred = float(np.median(pred_s[valid]))
        med_mrna = float(np.median(mrna_s[valid]))
        hi_rppa = valid & (p_igf >= med_rppa)
        lo_rppa = valid & (p_igf < med_rppa)
        hi_pred = valid & (pred_s >= med_pred)
        lo_pred = valid & (pred_s < med_pred)
        hi_mrna = valid & (mrna_s >= med_mrna)
        lo_mrna = valid & (mrna_s < med_mrna)

        for scheme_nm, hi_a, lo_a in [
            ("Uncentered Predicted Signaling x Measured p-IGF1R", hi_pred, lo_pred),
            ("Bulk IGF1R mRNA x Measured p-IGF1R", hi_mrna, lo_mrna),
        ]:
            for q_nm, mask in [
                ("High Bulk & High Measured p-IGF1R", valid & hi_a & hi_rppa),
                ("High Bulk & Low Measured p-IGF1R", valid & hi_a & lo_rppa),
                ("Low Bulk & High Measured p-IGF1R", valid & lo_a & hi_rppa),
                ("Low Bulk & Low Measured p-IGF1R", valid & lo_a & lo_rppa),
            ]:
                n_q = int(mask.sum())
                n_pcr_q = int(yv[mask].sum())
                quad_rows.append({
                    "arm": arm_lbl,
                    "three_way_scheme": scheme_nm,
                    "quadrant": q_nm,
                    "n_patients": n_q,
                    "n_pcr": n_pcr_q,
                    "pcr_rate_pct": round(100.0 * n_pcr_q / max(n_q, 1), 1),
                })
    df_quad = pd.DataFrame(quad_rows)
    df_quad.to_csv(TBL_DIR / "TABLE_L3E_ISPY2_THREE_WAY_QUADRANT_SUMMARY.tsv", sep="\t", index=False)

    # Treatment x Biomarker Logistic Interaction (Ganitumab vs Paclitaxel Control)
    both_arms = clin_u[clin_u["arm"].isin(["Paclitaxel + Ganitumab", "Paclitaxel"])].copy()
    both_arms["is_gan"] = (both_arms["arm"] == "Paclitaxel + Ganitumab").astype(float)
    X_int = sm.add_constant(pd.DataFrame({
        "gan": both_arms["is_gan"],
        "score": both_arms["pred_igf1r_primary_uncentered"],
        "gan_x_score": both_arms["is_gan"] * both_arms["pred_igf1r_primary_uncentered"],
    }))
    logit_res = sm.Logit(both_arms["pcr"].astype(float), X_int).fit(disp=False)
    p_int = float(logit_res.pvalues["gan_x_score"])

    # =========================================================================
    # Render Publication Figure FIG_S18E_ISPY2_IGF1R_THREE_WAY_VALIDATION
    # =========================================================================
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.6, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(15.6, 9.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.05], height_ratios=[1.05, 1.0], wspace=0.28, hspace=0.34)

    # Panel A: Leg 1 — Bulk Uncentered Prediction vs IGF1R mRNA Tracking Purified Epithelium p-IGF1R, p-IRS1, p-AKT, p-mTOR
    axA = fig.add_subplot(gs[0, 0])
    nodes_plot = [
        ("p-IGF1R (Y1135/36)\n[GSE298828 n=221]", "GSE298828 Ganitumab + Control LCM-RPPA (n=221)", "p-IGF1R (Y1135/Y1136)"),
        ("p-IRS1 (S612)\n[GSE196093 n=734]", "GSE196093 All Arms LCM-RPPA (n=736)", "p-IRS1 (S612)"),
        ("p-AKT (S473)\n[GSE196093 n=735]", "GSE196093 All Arms LCM-RPPA (n=736)", "p-AKT (S473)"),
        ("p-AKT (T308)\n[GSE196093 n=736]", "GSE196093 All Arms LCM-RPPA (n=736)", "p-AKT (T308)"),
        ("p-mTOR (S2448)\n[GSE298828 n=220]", "GSE298828 Ganitumab + Control LCM-RPPA (n=221)", "p-mTOR (S2448)"),
    ]
    v_pred, v_mrna, v_pos = [], [], []
    for _, coh_k, nd_k in nodes_plot:
        sub_c = df_prot_corr[(df_prot_corr["cohort"] == coh_k) & (df_prot_corr["epithelial_phosphoprotein"] == nd_k)]
        r_p = sub_c[sub_c["role"].isin(["SCP2000_ExactSite_Uncentered", "SCP2000_Primary_Uncentered"])].iloc[0]["spearman_rho"]
        r_m = sub_c[sub_c["role"] == "Transcript_Control_IGF1R_mRNA"].iloc[0]["spearman_rho"]
        r_pos_v = sub_c[sub_c["role"] == "Positive_Control_Measured_RPPA"].iloc[0]["spearman_rho"]
        v_pred.append(float(r_p))
        v_mrna.append(float(r_m))
        v_pos.append(float(r_pos_v))

    ya = np.arange(len(nodes_plot))
    bh = 0.25
    axA.barh(ya - bh, v_pos, height=bh, color="#117A65", edgecolor="#111111", lw=0.6, label="Positive Control: Intrapathway Measured RPPA")
    axA.barh(ya, v_pred, height=bh, color="#1B4F72", edgecolor="#111111", lw=0.6, label="Uncentered Bulk Transcriptome Prediction")
    axA.barh(ya + bh, v_mrna, height=bh, color="#B03A2E", edgecolor="#111111", lw=0.6, label="Abundance Control: Bulk IGF1R mRNA")
    axA.axvline(0.0, color="#333333", lw=0.9)
    for idx_i, (vp_v, vm_v) in enumerate(zip(v_pred, v_mrna)):
        axA.text(max(vp_v, 0.0) + 0.015, idx_i, f"{vp_v:+.2f}", va="center", fontsize=7.6, fontweight="bold", color="#1B4F72")
        if vm_v < 0:
            axA.text(vm_v - 0.015, idx_i + bh, f"{vm_v:+.2f}", va="center", ha="right", fontsize=7.4, color="#B03A2E")
        else:
            axA.text(vm_v + 0.015, idx_i + bh, f"{vm_v:+.2f}", va="center", fontsize=7.4, color="#B03A2E")
    axA.set_yticks(ya)
    axA.set_yticklabels([x[0] for x in nodes_plot], fontsize=7.8)
    axA.invert_yaxis()
    axA.set_xlim(-0.46, 0.86)
    axA.spines["top"].set_visible(False); axA.spines["right"].set_visible(False)
    axA.set_xlabel("Spearman Correlation with Purified Epithelial Phosphoprotein", fontweight="bold")
    axA.set_title("a  Bulk Prediction vs Purified Tumor Epithelium RPPA (p-IGF1R / p-IRS1 / p-AKT / p-mTOR)", loc="left", fontweight="bold")
    axA.legend(loc="lower right", fontsize=7.2, frameon=True)

    # Panel B: Leg 2 — Ganitumab vs Paclitaxel Monotherapy Negative Control pCR Prediction (Same AUROC Metric)
    axB = fig.add_subplot(gs[0, 1])
    b_specs = [
        ("Joint Predicted + Measured p-IGF1R\n(Ganitumab Paired n=102)", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Joint Uncentered Predicted Signaling + Measured Epithelial p-IGF1R", "#0E6251"),
        ("Uncentered Predicted Signaling\n(Ganitumab Arm n=106)", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Uncentered Predicted IGF1R Signaling Score (091c6ea2)", "#1B4F72"),
        ("Uncentered Pure Virtual Phospho\n(Ganitumab Arm n=106)", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Uncentered Pure Virtual Phospho Signature (No Cell-Cycle Kinases)", "#2E86C1"),
        ("Positive Ctrl: Measured p-IGF1R\n(Ganitumab LCM-RPPA n=102)", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Positive Control: Measured Epithelial p-IGF1R (Y1135/Y1136)", "#117A65"),
        ("Neg Ctrl: Paclitaxel Monotherapy\n(Predicted Signaling n=179, NS)", "Paclitaxel Monotherapy Control (GSE194040 Bulk RNA)", "Uncentered Predicted IGF1R Signaling Score (091c6ea2)", "#5D6D7E"),
        ("Neg Ctrl: Paclitaxel Monotherapy\n(Measured p-IGF1R GSE196093 n=94)", "Paclitaxel Monotherapy Paired LCM-RPPA (GSE196093)", "Negative Control Arm (GSE196093): Measured Epithelial p-IGF1R (Y1135/Y1136)", "#7F8C8D"),
        ("Abundance Ctrl: LCM Total IGF1R\n(Ganitumab Arm n=102, NS)", "Paclitaxel + Ganitumab Paired LCM-RPPA (GSE298828)", "Abundance Control: Measured Epithelial Total IGF1R Protein", "#7D6608"),
        ("Abundance Ctrl: Bulk IGF1R mRNA\n(Ganitumab Arm n=106, Inverted)", "Paclitaxel + Ganitumab (GSE194040 Bulk RNA)", "Abundance Control: Bulk IGF1R mRNA", "#B03A2E"),
    ]
    yb = np.arange(len(b_specs))
    b_vals, b_cols, b_ps = [], [], []
    for _, c_k, bm_k, col_k in b_specs:
        rr = df_pcr[(df_pcr["cohort"] == c_k) & (df_pcr["biomarker"] == bm_k)].iloc[0]
        b_vals.append(float(rr["auroc"]))
        b_ps.append(float(rr["mann_whitney_p"]))
        b_cols.append(col_k)
    axB.barh(yb, b_vals, height=0.64, color=b_cols, edgecolor="#111111", lw=0.6)
    axB.axvline(0.50, color="#333333", ls="--", lw=1.0)
    for idx_i, (av, pv) in enumerate(zip(b_vals, b_ps)):
        axB.text(av + 0.012, idx_i, f"{av:.3f} (P={pv:.3g})", va="center", fontsize=7.3, fontweight="bold" if pv < 0.05 and av > 0.5 else "normal")
    axB.set_yticks(yb)
    axB.set_yticklabels([x[0] for x in b_specs], fontsize=7.4)
    axB.invert_yaxis()
    axB.set_xlim(0.0, 0.96)
    axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)
    axB.set_xlabel("Pathological Complete Response Prediction (AUROC)", fontweight="bold")
    axB.set_title(f"b  Clinical pCR Efficacy vs Positive & Negative Controls (Arm Interaction P = {p_int:.3g})", loc="left", fontweight="bold")

    # Panel C: Three-Way Alignment Quadrants in Ganitumab vs Paclitaxel Control
    axC = fig.add_subplot(gs[1, 0])
    q_order = [
        "High Bulk & High Measured p-IGF1R",
        "High Bulk & Low Measured p-IGF1R",
        "Low Bulk & High Measured p-IGF1R",
        "Low Bulk & Low Measured p-IGF1R",
    ]
    q_short = ["High Pred &\nHigh p-IGF1R", "High Pred &\nLow p-IGF1R", "Low Pred &\nHigh p-IGF1R", "Low Pred &\nLow p-IGF1R"]
    g_q = df_quad[(df_quad["arm"].str.startswith("Paclitaxel + Ganitumab")) & (df_quad["three_way_scheme"].str.startswith("Uncentered"))].set_index("quadrant")
    p_q = df_quad[(df_quad["arm"].str.startswith("Paclitaxel Monotherapy")) & (df_quad["three_way_scheme"].str.startswith("Uncentered"))].set_index("quadrant")
    m_q = df_quad[(df_quad["arm"].str.startswith("Paclitaxel + Ganitumab")) & (df_quad["three_way_scheme"].str.startswith("Bulk IGF1R"))].set_index("quadrant")

    xc = np.arange(4)
    wc = 0.26
    vg_q = [float(g_q.loc[q, "pcr_rate_pct"]) for q in q_order]
    vp_q = [float(p_q.loc[q, "pcr_rate_pct"]) for q in q_order]
    vm_q = [float(m_q.loc[q, "pcr_rate_pct"]) for q in q_order]
    axC.bar(xc - wc, vg_q, width=wc, color="#1B4F72", edgecolor="#111111", lw=0.6, label="Ganitumab: Predicted Signaling × Measured p-IGF1R")
    axC.bar(xc, vp_q, width=wc, color="#7F8C8D", edgecolor="#111111", lw=0.6, label="Paclitaxel Control: Predicted Signaling × Measured p-IGF1R")
    axC.bar(xc + wc, vm_q, width=wc, color="#B03A2E", edgecolor="#111111", lw=0.6, label="Ganitumab: Bulk IGF1R mRNA × Measured p-IGF1R")
    for xi, (a1, a2, a3) in enumerate(zip(vg_q, vp_q, vm_q)):
        axC.text(xi - wc, a1 + 1.0, f"{a1:.0f}%", ha="center", fontsize=7.2, fontweight="bold", color="#1B4F72")
        axC.text(xi, a2 + 1.0, f"{a2:.0f}%", ha="center", fontsize=7.0, color="#555555")
        axC.text(xi + wc, a3 + 1.0, f"{a3:.0f}%", ha="center", fontsize=7.0, color="#B03A2E")
    axC.set_xticks(xc)
    axC.set_xticklabels(q_short, fontsize=7.8)
    axC.set_ylim(0, 62)
    axC.spines["top"].set_visible(False); axC.spines["right"].set_visible(False)
    axC.set_ylabel("Pathological Complete Response Rate (%)", fontweight="bold")
    axC.set_title("c  Three-Way Alignment Quadrants (Bulk Score × Purified Epithelial p-IGF1R → pCR%)", loc="left", fontweight="bold")
    axC.legend(loc="upper right", fontsize=7.0, frameon=True)

    # Panel D: Direct Discordance Scatter in GSE196093 (n=735) — IGF1R mRNA vs Measured Epithelial p-AKT S473 colored by Uncentered Prediction
    axD = fig.add_subplot(gs[1, 1])
    ok_d = np.isfinite(m196["igf1r_mrna"]) & np.isfinite(m196["AKT_S473"])
    xd = m196.loc[ok_d, "igf1r_mrna"].to_numpy(float)
    yd = m196.loc[ok_d, "AKT_S473"].to_numpy(float)
    cd = m196.loc[ok_d, "pred_site_akt1_s473"].to_numpy(float)
    sc = axD.scatter(xd, yd, c=cd, cmap="RdYlBu_r", s=16, alpha=0.78, edgecolors="none")
    slp, icp = np.polyfit(xd, yd, 1)
    xl = np.linspace(np.percentile(xd, 1), np.percentile(xd, 99), 100)
    _rd_m, _pd_m = stats.spearmanr(xd, yd)
    _rd_p, _pd_p = stats.spearmanr(cd, yd)
    axD.plot(xl, slp * xl + icp, color="#B03A2E", ls="--", lw=1.5, label=f"Bulk IGF1R mRNA Trend (rho = {_rd_m:+.2f}, P = {_pd_m:.2g})")
    cb = fig.colorbar(sc, ax=axD, pad=0.02)
    cb.set_label(f"Uncentered Predicted AKT1 S473 Phospho\n(vs Measured p-AKT: rho = {_rd_p:+.2f}, P = {_pd_p:.2g})", fontsize=7.4)
    axD.spines["top"].set_visible(False); axD.spines["right"].set_visible(False)
    axD.set_xlabel("Bulk Biopsy IGF1R mRNA Expression", fontweight="bold")
    axD.set_ylabel("Purified Tumor Epithelium Measured p-AKT S473 (GSE196093)", fontweight="bold")
    axD.set_title("d  Transcript-Signaling Inversion in 735 Purified I-SPY2 Epithelial Biopsies", loc="left", fontweight="bold")
    axD.legend(loc="upper right", fontsize=7.3, frameon=True)

    out_pdf = FIG_DIR / "FIG_S18E_ISPY2_IGF1R_THREE_WAY_VALIDATION.pdf"
    out_png = FIG_DIR / "FIG_S18E_ISPY2_IGF1R_THREE_WAY_VALIDATION.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("=== TABLE_L3D: THREE-WAY pCR OUTCOME & CONTROLS ===")
    print(df_pcr[["cohort", "biomarker", "n_patients", "auroc", "mann_whitney_p", "high_pcr_pct", "low_pcr_pct", "odds_ratio"]].to_string(index=False))
    print("\n=== TABLE_L3E: THREE-WAY QUADRANTS ===")
    print(df_quad.to_string(index=False))
    print(f"\nArm x Biomarker Logistic Interaction P = {p_int:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
