#!/usr/bin/env python3
"""Evaluate vascular endothelial and fibroblast stromal composition deconvolution of predicted
phosphorylation signals in CPTAC clear-cell renal cell carcinoma (PDC000128), including paired
normal kidney and held-out validation subsets. Uses partial correlations, variance inflation
checks, and sample permutations against receptor mRNA, ssGSEA, and PROGENy baselines to separate
cellular composition from intrinsic signaling.
"""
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

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq_mod
from scipy import stats

ROOT = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fig3_pathway_baselines import compute_progeny_numpy

EXP_DIR = ROOT / "experiments/bulk/spatial_phospho_and_endothelial_deconv_20261130"
TAB_DIR = EXP_DIR / "tables"
CACHE_DIR = EXP_DIR / "cache"
ATLAS_V2 = ROOT / "01_data/03_results/atlas_v2"
PW_REF = ROOT / "01_data/02_processed/pathway_references_20261129"
PF_PHOSPHO = ROOT / "01_data/multi_omics/processed/pancancer_multi_task_locked_v2/phosphosite_gene_refseq_logratio_all_targets.parquet"
PF_PROT = ROOT / "01_data/multi_omics/processed/pancancer_multi_task_locked_v2/total_protein_gene_logratio_all.parquet"
TK_SUB_TSV = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv"
SPLIT_NPZ = ROOT / "experiments/paper_materials_20261116/baselines_v4split/eval/meta.npz"

ENDO_4 = ["PECAM1", "CDH5", "VWF", "CLDN5"]
STROMA_5 = ["COL1A1", "COL1A2", "FAP", "ACTA2", "PDGFRB"]
EPI_5 = ["CA9", "PAX8", "EPCAM", "KRT8", "KRT18"]


def residualize_ols(y: np.ndarray, X_cov: np.ndarray) -> np.ndarray:
    N = len(y)
    A = np.column_stack([np.ones(N, dtype=np.float64), X_cov.astype(np.float64)])
    beta, _, _, _ = np.linalg.lstsq(A, y.astype(np.float64), rcond=None)
    return y.astype(np.float64) - (A @ beta)


def ols_r2_and_f(y: np.ndarray, X: np.ndarray) -> Tuple[float, float, float, float]:
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    yv = y[ok].astype(np.float64)
    Xv = X[ok].astype(np.float64)
    n, p = Xv.shape
    A = np.column_stack([np.ones(n, dtype=np.float64), Xv])
    beta, _, _, _ = np.linalg.lstsq(A, yv, rcond=None)
    yhat = A @ beta
    ss_res = float(np.sum((yv - yhat) ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = max(0.0, 1.0 - ss_res / max(ss_tot, 1e-18))
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - p - 1, 1)
    df1 = p
    df2 = max(n - p - 1, 1)
    f_stat = (r2 / max(df1, 1)) / max((1.0 - r2) / df2, 1e-18)
    p_val = float(stats.f.sf(f_stat, df1, df2))
    return r2, adj_r2, f_stat, p_val


def compute_vif_dict(X_df: pd.DataFrame) -> Dict[str, float]:
    cols = list(X_df.columns)
    M = X_df.to_numpy(dtype=np.float64)
    out: Dict[str, float] = {}
    for j, c in enumerate(cols):
        yj = M[:, j]
        Xo = np.delete(M, j, axis=1)
        r2, _, _, _ = ols_r2_and_f(yj, Xo)
        out[c] = round(1.0 / max(1.0 - r2, 1e-6), 3)
    return out


def partial_corr_full(
    y: np.ndarray,
    x: np.ndarray,
    covs: np.ndarray | None,
    rng: np.random.Generator,
    n_perm: int = 1000,
) -> Dict[str, float]:
    ok = np.isfinite(y) & np.isfinite(x)
    if covs is not None and covs.shape[1] > 0:
        ok = ok & np.all(np.isfinite(covs), axis=1)
    n = int(ok.sum())
    p_cov = 0 if (covs is None or covs.shape[1] == 0) else int(covs.shape[1])
    if n < p_cov + 6:
        return {"n": n, "r": np.nan, "p": np.nan, "rho": np.nan, "rho_p": np.nan, "perm_p": np.nan}

    yv = y[ok].astype(np.float64)
    xv = x[ok].astype(np.float64)
    if p_cov > 0:
        cv = covs[ok].astype(np.float64)
        yr = residualize_ols(yv, cv)
        xr = residualize_ols(xv, cv)
        ry = residualize_ols(stats.rankdata(yv), stats.rankdata(cv, axis=0))
        rx = residualize_ols(stats.rankdata(xv), stats.rankdata(cv, axis=0))
    else:
        yr = yv - np.mean(yv)
        xr = xv - np.mean(xv)
        ry = stats.rankdata(yv) - np.mean(stats.rankdata(yv))
        rx = stats.rankdata(xv) - np.mean(stats.rankdata(xv))

    sy, sx = float(np.std(yr)), float(np.std(xr))
    if sy <= 1e-12 or sx <= 1e-12:
        return {"n": n, "r": 0.0, "p": 1.0, "rho": 0.0, "rho_p": 1.0, "perm_p": 1.0}

    r = float(np.corrcoef(yr, xr)[0, 1])
    rho = float(np.corrcoef(ry, rx)[0, 1])
    df = max(1, n - p_cov - 2)
    t_r = r * math.sqrt(df / max(1.0 - r * r, 1e-15))
    p_r = float(2.0 * stats.t.sf(abs(t_r), df=df))
    t_rho = rho * math.sqrt(df / max(1.0 - rho * rho, 1e-15))
    p_rho = float(2.0 * stats.t.sf(abs(t_rho), df=df))

    yn = yr / max(float(np.linalg.norm(yr)), 1e-15)
    xn = xr / max(float(np.linalg.norm(xr)), 1e-15)
    perm_rs = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        perm_rs[pi] = float(np.dot(yn, xn[rng.permutation(n)]))
    perm_p = float((1 + np.sum(np.abs(perm_rs) >= abs(r))) / (n_perm + 1))
    return {
        "n": n,
        "r": r,
        "p": p_r,
        "rho": rho,
        "rho_p": p_rho,
        "perm_p": perm_p,
        "perm_null_mean": float(np.mean(perm_rs)),
        "perm_null_sd": float(np.std(perm_rs, ddof=1)),
    }


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(arr, np.nan)
    ok = np.isfinite(arr)
    if not ok.any():
        return out
    pv = np.clip(arr[ok], 0.0, 1.0)
    m = len(pv)
    ord_i = np.argsort(pv)
    q = pv[ord_i] * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    res = np.empty_like(pv)
    res[ord_i] = np.clip(q, 0.0, 1.0)
    out[ok] = res
    return out


def compute_named_ssgsea(mat_g: np.ndarray, g_idx: Mapping[str, int], gene_sets: Mapping[str, Sequence[str]], alpha: float = 0.25) -> Dict[str, np.ndarray]:
    """Exact Barbie et al. (2009) ssGSEA on explicit named gene sets."""
    N, G = mat_g.shape
    set_names = list(gene_sets.keys())
    ind = np.zeros((G, len(set_names)), dtype=np.float64)
    m_vec = np.zeros(len(set_names), dtype=np.float64)
    for j, nm in enumerate(set_names):
        cols = sorted({g_idx[str(g).strip().upper()] for g in gene_sets[nm] if str(g).strip().upper() in g_idx})
        ind[cols, j] = 1.0
        m_vec[j] = float(len(cols))

    rank_desc = np.arange(G, 0, -1, dtype=np.float64)
    w_desc = rank_desc ** alpha
    wr_desc = w_desc * rank_desc
    tot_rank_sum = G * (G + 1.0) / 2.0

    order = np.argsort(-mat_g, axis=1, kind="mergesort")
    ranks_c = np.empty((N, G), dtype=np.float64)
    w_c = np.empty((N, G), dtype=np.float64)
    wr_c = np.empty((N, G), dtype=np.float64)
    rows_ar = np.arange(N)[:, None]
    ranks_c[rows_ar, order] = rank_desc[None, :]
    w_c[rows_ar, order] = w_desc[None, :]
    wr_c[rows_ar, order] = wr_desc[None, :]

    sum_w = w_c @ ind
    sum_wr = wr_c @ ind
    sum_r = ranks_c @ ind
    es = (sum_wr / np.maximum(sum_w, 1e-18)) - ((tot_rank_sum - sum_r) / np.maximum(G - m_vec[None, :], 1.0))
    return {nm: es[:, j].astype(np.float64) for j, nm in enumerate(set_names)}


def load_gene_log2_tpm(cohort_name: str) -> pd.DataFrame:
    p = ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/4_paired_multiomics/{cohort_name}/expression_TPM.tsv.gz"
    df = pd.read_csv(p, sep="\t")
    scols = [c for c in df.columns if "::" in str(c)]
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.strip().str.upper()
    df = df[df["gene_symbol"] != "NAN"]
    gtpm = df.groupby("gene_symbol")[scols].sum()
    return np.log2(gtpm + 1.0)


def main() -> int:
    t0 = time.time()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261130)

    # 1. Load Tumor (n=110) & Normal (n=75) bulk log2(TPM+1)
    log2_tum = load_gene_log2_tpm("Paired.kidney_clark2019.tumor")
    log2_nat = load_gene_log2_tpm("Paired.kidney_clark2019.normal")
    log2_185 = pd.concat([log2_tum, log2_nat], axis=1)

    # 2. Load VAL 793 blind holdout split IDs
    sp_meta = np.load(SPLIT_NPZ, allow_pickle=True)
    val_cases = {
        str(x).split(":", 1)[1]
        for x in sp_meta["val_ids"]
        if str(x).startswith("PDC000128:")
    }

    # 3. Load Atlas v2 frozen predictions (`091c6ea2`, uncentered float32) for Paired.kidney_clark2019.tumor
    v2_tdir = ATLAS_V2 / "bulk/Paired.kidney_clark2019.tumor"
    with h5py.File(v2_tdir / "Y_total_133113.h5", "r") as f:
        sids_v2 = [x.decode() for x in f["sample_ids"][:]]
        sk133 = [x.decode() for x in f["site_keys"][:]]
        gs133 = [x.decode() for x in f["gene_symbols"][:]]
        Y133 = f["Y_total_133113"][:].astype(np.float64)
    with h5py.File(v2_tdir / "Y_total.h5", "r") as f:
        sk33 = [x.decode() for x in f["site_keys"][:]]
        gs33 = [x.decode() for x in f["gene_symbols"][:]]
        Y33 = f["Y_total"][:].astype(np.float64)
    with h5py.File(v2_tdir / "D_shared.h5", "r") as f:
        D33 = f["D_shared"][:].astype(np.float64)

    case_to_v2 = {s.replace("tumor::", ""): i for i, s in enumerate(sids_v2)}

    # 4. Load CPTAC PDC000128 MS Phosphoproteomics & MS Total Proteome
    pf = pq_mod.ParquetFile(PF_PHOSPHO)
    tk_df = pd.read_csv(TK_SUB_TSV, sep="\t")
    tk_f1_pairs = {
        (str(r.gene_symbol).upper() if hasattr(r, "gene_symbol") else "", str(r.site_key).split(":", 1)[1].upper())
        for r in tk_df[tk_df["kinase"] == "FGFR1"].itertuples(index=False)
    }
    # Map UniProt site_keys in tk_df to (Gene, Residue) via gs133/sk133
    sk_to_gene133 = {k: g.upper() for k, g in zip(sk133, gs133)}
    f1_direct_gr = {
        (sk_to_gene133.get(str(k), ""), str(k).split(":", 1)[1].upper())
        for k in tk_df[tk_df["kinase"] == "FGFR1"]["site_key"].astype(str)
        if str(k) in sk_to_gene133
    }

    pw_genes = ("FRS2|", "PLCG1|", "BCAR1|", "CTTN|", "MAPK1|", "MAPK3|", "GAB1|", "SHC1|", "STAT3|", "PKM|", "PGAM1|", "PECAM1|", "PDGFRB|")
    cand_cols = [
        c for c in pf.schema.names
        if c.startswith(pw_genes) or ("|" in c and ":" in c and (c.split("|")[0].upper(), c.split(":", 1)[1].upper()) in f1_direct_gr)
    ]
    pq_ms = pd.read_parquet(PF_PHOSPHO, columns=sorted(set(cand_cols)))
    pdc_rows = sorted([r for r in pq_ms.index if str(r).startswith("PDC000128:") and str(r).split(":", 1)[1] in case_to_v2])
    cases_91 = [str(r).split(":", 1)[1] for r in pdc_rows]
    tcols_91 = [f"tumor::{c}" for c in cases_91]
    v2_idx_91 = [case_to_v2[c] for c in cases_91]
    is_val_91 = np.array([c in val_cases for c in cases_91], dtype=bool)
    pq_sub = pq_ms.loc[pdc_rows].copy()
    pq_sub.index = cases_91

    # Also load MS total protein for endothelial/stromal validation
    pf_pr = pq_mod.ParquetFile(PF_PROT)
    pr_want = [c for c in pf_pr.schema.names if c.split("|")[0].upper() in set(ENDO_4 + STROMA_5 + EPI_5 + ["FGFR1", "KDR", "FRS2"])]
    df_prot = pd.read_parquet(PF_PROT, columns=pr_want).reindex([f"PDC000128:{c}" for c in cases_91])
    df_prot.index = cases_91

    print(f"[PDC000128 Loaded] n_paired={len(cases_91)}, n_holdout_VAL={int(is_val_91.sum())}", flush=True)

    # =========================================================================
    # PART 1: Quantify Endothelial & Stromal Collinearity + Variance Explained
    # =========================================================================
    collin_rows: List[Dict[str, Any]] = []
    pairwise_rows: List[Dict[str, Any]] = []

    cohort_views = [
        ("PDC000128_Paired_Tumors_n91", log2_tum[tcols_91]),
        ("PDC000128_Holdout_VAL_Tumors_n18", log2_tum[[tcols_91[i] for i in range(len(cases_91)) if is_val_91[i]]]),
        ("CPTAC_ccRCC_Tumor_Plus_Normal_n185", log2_185),
    ]

    for view_name, expr_df in cohort_views:
        X_e4 = expr_df.loc[ENDO_4].T.to_numpy(dtype=np.float64)
        X_s5 = expr_df.loc[STROMA_5].T.to_numpy(dtype=np.float64)
        X_es9 = expr_df.loc[ENDO_4 + STROMA_5].T.to_numpy(dtype=np.float64)
        X_ep5 = expr_df.loc[EPI_5].T.to_numpy(dtype=np.float64)
        X_all14 = expr_df.loc[ENDO_4 + STROMA_5 + EPI_5].T.to_numpy(dtype=np.float64)

        vifs_e4 = compute_vif_dict(expr_df.loc[ENDO_4].T)
        for tgt in ["FGFR1", "KDR", "FLT1", "FRS2"]:
            yv = expr_df.loc[tgt].to_numpy(dtype=np.float64)
            r2_e4, adj_e4, f_e4, p_e4 = ols_r2_and_f(yv, X_e4)
            r2_s5, adj_s5, f_s5, p_s5 = ols_r2_and_f(yv, X_s5)
            r2_es9, adj_es9, f_es9, p_es9 = ols_r2_and_f(yv, X_es9)
            r2_ep5, adj_ep5, f_ep5, p_ep5 = ols_r2_and_f(yv, X_ep5)
            r2_all, _, _, _ = ols_r2_and_f(yv, X_all14)

            # Unique variance partitioning: unique TME = R2(TME+Epi) - R2(Epi); unique Epi = R2(TME+Epi) - R2(TME)
            uniq_tme = max(0.0, r2_all - r2_ep5)
            uniq_epi = max(0.0, r2_all - r2_es9)

            endo_mean_z = expr_df.loc[ENDO_4].apply(lambda r: (r - r.mean()) / r.std(), axis=1).mean(axis=0).to_numpy(dtype=np.float64)
            r_em, p_em = stats.pearsonr(yv, endo_mean_z)
            rho_em, _ = stats.spearmanr(yv, endo_mean_z)

            vif_with_e4 = compute_vif_dict(expr_df.loc[[tgt] + ENDO_4].T)[tgt]
            collin_rows.append({
                "cohort_stratum": view_name,
                "n_samples": expr_df.shape[1],
                "bulk_mrna_target": tgt,
                "r_vs_endothelial_4gene_signature": round(float(r_em), 4),
                "p_vs_endothelial_4gene_signature": float(p_em),
                "spearman_rho_vs_endothelial_4gene_signature": round(float(rho_em), 4),
                "vif_with_4_endothelial_markers": vif_with_e4,
                "r2_4_endothelial_markers": round(r2_e4, 4),
                "adj_r2_4_endothelial_markers": round(adj_e4, 4),
                "p_f_4_endothelial_markers": p_e4,
                "r2_5_stromal_markers": round(r2_s5, 4),
                "r2_endothelial_plus_stromal_9markers": round(r2_es9, 4),
                "adj_r2_endothelial_plus_stromal_9markers": round(adj_es9, 4),
                "p_f_endothelial_plus_stromal_9markers": p_es9,
                "r2_5_malignant_epithelial_markers": round(r2_ep5, 4),
                "unique_delta_r2_benign_tme_over_epithelial": round(uniq_tme, 4),
                "unique_delta_r2_epithelial_over_benign_tme": round(uniq_epi, 4),
                "ratio_tme_r2_to_epithelial_r2": round(r2_es9 / max(r2_ep5, 1e-6), 2),
            })

            if view_name == "PDC000128_Paired_Tumors_n91":
                for comp_lbl, mlist in [
                    ("Vascular_Endothelial", ENDO_4),
                    ("Fibroblast_Mural_Stroma", STROMA_5),
                    ("Malignant_Epithelial", EPI_5),
                ]:
                    for mg in mlist:
                        mv = expr_df.loc[mg].to_numpy(dtype=np.float64)
                        pr, pp = stats.pearsonr(yv, mv)
                        sr, sp = stats.spearmanr(yv, mv)
                        # Check MS total protein if available
                        p_col = next((c for c in df_prot.columns if c.split("|")[0].upper() == mg), None)
                        pr_ms, pp_ms = (np.nan, np.nan)
                        if p_col is not None:
                            pv_ms = df_prot[p_col].to_numpy(dtype=np.float64)
                            ok_m = np.isfinite(pv_ms)
                            if ok_m.sum() >= 20:
                                pr_ms, pp_ms = stats.pearsonr(yv[ok_m], pv_ms[ok_m])
                        pairwise_rows.append({
                            "bulk_mrna_target": tgt,
                            "marker_compartment": comp_lbl,
                            "marker_gene": mg,
                            "marker_vif_within_endothelial_panel": vifs_e4.get(mg, np.nan),
                            "pearson_r_mrna_n91": round(float(pr), 4),
                            "pearson_p_mrna_n91": float(pp),
                            "spearman_rho_mrna_n91": round(float(sr), 4),
                            "spearman_p_mrna_n91": float(sp),
                            "pearson_r_vs_MS_marker_protein_n91": round(float(pr_ms), 4) if np.isfinite(pr_ms) else np.nan,
                            "pearson_p_vs_MS_marker_protein_n91": float(pp_ms) if np.isfinite(pp_ms) else np.nan,
                        })

    df_collin = pd.DataFrame(collin_rows)
    df_pairwise = pd.DataFrame(pairwise_rows)
    if len(df_collin):
        df_collin["bh_fdr_q_vs_endothelial_4gene"] = np.round(bh_fdr(df_collin["p_vs_endothelial_4gene_signature"].to_numpy()), 6)
        df_collin["bh_fdr_q_f_endo_plus_stroma"] = np.round(bh_fdr(df_collin["p_f_endothelial_plus_stromal_9markers"].to_numpy()), 6)
    if len(df_pairwise):
        df_pairwise["bh_fdr_q_pearson_mrna_n91"] = np.round(bh_fdr(df_pairwise["pearson_p_mrna_n91"].to_numpy()), 6)
        df_pairwise["bh_fdr_q_vs_MS_marker_protein_n91"] = np.round(bh_fdr(df_pairwise["pearson_p_vs_MS_marker_protein_n91"].to_numpy()), 6)
    df_collin.to_csv(TAB_DIR / "TABLE_B1_PDC000128_ENDOTHELIAL_COLLINEARITY_AND_R2.tsv", sep="\t", index=False)
    df_pairwise.to_csv(TAB_DIR / "TABLE_B1B_PAIRWISE_MARKER_CORRELATIONS.tsv", sep="\t", index=False)

    # =========================================================================
    # PART 2: Build All Predictors & MS Ground-Truth Phosphosite Readouts (n=91)
    # =========================================================================
    # Build MS ground-truth phosphosite targets
    pw49_cols = [
        c for c in pq_sub.columns
        if c.startswith(("FRS2|", "PLCG1|", "BCAR1|", "CTTN|", "MAPK1|", "MAPK3|", "GAB1|", "SHC1|", "STAT3|", "PKM|", "PGAM1|"))
        and pq_sub[c].notna().sum() >= 30
    ]
    f1_sub34_cols = [
        c for c in pq_sub.columns
        if "|" in c and ":" in c and (c.split("|")[0].upper(), c.split(":", 1)[1].upper()) in f1_direct_gr
        and pq_sub[c].notna().sum() >= 10
    ]
    # Also include exact 34-site FGFR1 substrate composite if defined across TK substrates
    if len(f1_sub34_cols) < 20:
        # Check step3_analyze_all_6layers definition: FGFR1-4 TK substrates or direct FGFR1 substrates with >=15 detections
        tk_fgfr_all = {
            str(k).split(":", 1)[0] for k in tk_df[tk_df["kinase"] == "FGFR1"]["site_key"].astype(str)
        }
        fgfr1_sub_genes = {sk_to_gene133[k] for k in tk_df[tk_df["kinase"] == "FGFR1"]["site_key"].astype(str) if k in sk_to_gene133}
        f1_sub34_cols = [
            c for c in pq_mod.ParquetFile(PF_PHOSPHO).schema.names
            if c.split("|")[0].upper() in fgfr1_sub_genes
        ]
        pq_f1_extra = pd.read_parquet(PF_PHOSPHO, columns=f1_sub34_cols).loc[pdc_rows]
        pq_f1_extra.index = cases_91
        f1_sub34_cols = [c for c in pq_f1_extra.columns if pq_f1_extra[c].notna().sum() >= 30]
        f1_source_df = pq_f1_extra
    else:
        f1_source_df = pq_sub

    frs2_ms_cols = [c for c in pq_sub.columns if c.startswith("FRS2|") and pq_sub[c].notna().sum() >= 10]

    def _z_composite_on_mask(df_mat: pd.DataFrame, cols: Sequence[str], mask: np.ndarray) -> np.ndarray:
        sub = df_mat.loc[mask, list(cols)]
        def _col_z(s: pd.Series) -> pd.Series:
            sd = s.std()
            if pd.isna(sd) or float(sd) <= 1e-12:
                return pd.Series(np.nan, index=s.index)
            return (s - s.mean()) / sd
        return sub.apply(_col_z).mean(axis=1).to_numpy(dtype=np.float64)

    all_91_mask = np.ones(len(cases_91), dtype=bool)
    ms_f1_direct = _z_composite_on_mask(f1_source_df, f1_sub34_cols, all_91_mask)
    ms_frs2_comp = _z_composite_on_mask(pq_sub, frs2_ms_cols, all_91_mask)
    ms_pw49 = _z_composite_on_mask(pq_sub, pw49_cols, all_91_mask)

    ms_raw_targets: Dict[str, Tuple[str, np.ndarray]] = {
        "MS_FRS2_S221": ("Measured FRS2:S221 phosphorylation (n=50)", pq_sub["FRS2|NP_001036020.1:s221"].to_numpy(dtype=np.float64)),
        "MS_PLCG1_S1249": ("Measured PLCG1:S1249 phosphorylation (n=39)", pq_sub["PLCG1|NP_002651.2:s1249"].to_numpy(dtype=np.float64)),
        "MS_MAPK3_Y204": ("Measured MAPK3:Y204 activation-loop phosphorylation (n=87)", pq_sub["MAPK3|NP_001035145.1:y204"].to_numpy(dtype=np.float64)),
        "MS_BCAR1_Y408": ("Measured BCAR1:Y408 tyrosine phosphorylation (n=54)", pq_sub["BCAR1|NP_001164185.1:y408"].to_numpy(dtype=np.float64)),
        "MS_GAB1_S355": ("Measured GAB1:S355 adaptor phosphorylation (n=79)", pq_sub["GAB1|NP_997006.1:s355"].to_numpy(dtype=np.float64)),
        "MS_STAT3_S726": ("Measured STAT3:S726 phosphorylation (n=91)", pq_sub["STAT3|NP_003141.2:s726"].to_numpy(dtype=np.float64)),
        "MS_PECAM1_S653_EndoControl": ("Measured endothelial control site PECAM1:S653 (n=79)", pq_sub["PECAM1|NP_000433.4:s653"].to_numpy(dtype=np.float64)),
    }

    # Build site-level model readouts (frozen bundle 091c6ea2, uncentered predicted phosphorylation) & transcriptomic baselines
    sk133_map = {k: i for i, k in enumerate(sk133)}
    frs2_42_idx = sorted([i for i, g in enumerate(gs133) if g.upper() == "FRS2"])
    fgfr1_4_idx = sorted([i for i, g in enumerate(gs133) if g.upper() == "FGFR1"])
    fgfr1_15sub_idx = sorted([sk133_map[k] for k in tk_df[(tk_df["source"] == "tk_union") & (tk_df["kinase"] == "FGFR1")]["site_key"].astype(str) if k in sk133_map])
    frs2_33k_idx = sorted([i for i, g in enumerate(gs33) if g.upper() == "FRS2"])
    pecam1_133_idx = sorted([i for i, g in enumerate(gs133) if g.upper() == "PECAM1"])

    Y133_91 = Y133[v2_idx_91]
    Y33_91 = Y33[v2_idx_91]
    D33_91 = D33[v2_idx_91]

    # Standard uncentered within-sample KSEA on predicted 133,113 phosphorylation (`Predicted-phospho KSEA`)
    mu_133_91 = np.mean(Y133_91, axis=1)
    sd_133_91 = np.maximum(np.std(Y133_91, axis=1, ddof=1), 1e-12)
    fgfr1_ksea_91 = (np.mean(Y133_91[:, fgfr1_15sub_idx], axis=1) - mu_133_91) * math.sqrt(len(fgfr1_15sub_idx)) / sd_133_91

    # Compute exact PROGENy & ssGSEA on the 91 tumor log2(TPM+1) profiles
    expr91_mat = log2_tum[tcols_91].to_numpy(dtype=np.float32).T  # [91, G]
    genes_all = log2_tum.index.tolist()
    g_idx_all = {g: i for i, g in enumerate(genes_all)}

    t_mlm, t_ulm, prog_names = compute_progeny_numpy(expr91_mat, g_idx_all, PW_REF / "progeny_human_full.tsv")
    prog_91 = 0.5 * (t_mlm.astype(np.float64) + t_ulm.astype(np.float64))
    prog_i = {nm: j for j, nm in enumerate(prog_names)}

    rc_json = json.loads((PW_REF / "Reactome_2022.json").read_text(encoding="utf-8"))
    kg_json = json.loads((PW_REF / "KEGG_2021_Human.json").read_text(encoding="utf-8"))
    hm_json = json.loads((PW_REF / "MSigDB_Hallmark_2020.json").read_text(encoding="utf-8"))

    # Find canonical Reactome FGFR1 / FGFR signaling sets & KEGG MAPK / Ras / PI3K sets
    rc_fgfr1_key = next((k for k in sorted(rc_json) if "signaling by fgfr1" in k.lower()), next(k for k in sorted(rc_json) if "signaling by fgfr" in k.lower()))
    rc_frs2_key = next((k for k in sorted(rc_json) if "frs" in k.lower() and "fgfr" in k.lower()), rc_fgfr1_key)
    kg_mapk_key = next(k for k in sorted(kg_json) if "mapk signaling" in k.lower())
    kg_rap1_key = next((k for k in sorted(kg_json) if "ras signaling" in k.lower() or "erbb signaling" in k.lower()), kg_mapk_key)
    hm_angiogen_key = next(k for k in sorted(hm_json) if "angiogenesis" in k.lower())

    ssg_sets = {
        "ssGSEA_Reactome_FGFR1": rc_json[rc_fgfr1_key],
        "ssGSEA_Reactome_FRS_FGFR": rc_json[rc_frs2_key],
        "ssGSEA_KEGG_MAPK": kg_json[kg_mapk_key],
        "ssGSEA_KEGG_Ras_RTK": kg_json[kg_rap1_key],
        "ssGSEA_Hallmark_Angiogenesis": hm_json[hm_angiogen_key],
    }
    ssg_91 = compute_named_ssgsea(expr91_mat, g_idx_all, ssg_sets)

    pred_frs2_42_raw = Y133_91[:, frs2_42_idx].mean(axis=1)
    pred_fgfr1_15_raw = Y133_91[:, fgfr1_15sub_idx].mean(axis=1)

    base_predictors: List[Tuple[str, str, Optional[np.ndarray]]] = [
        ("Pred_FRS2_Phospho_42Sites", "Predicted FRS2 phosphorylation (42 sites)", pred_frs2_42_raw),
        ("Pred_FRS2_S221_SingleSite", "Predicted FRS2:S221 site phosphorylation", Y133_91[:, sk133_map["Q8WU20:S221"]]),
        ("Pred_FGFR1_DirectSubstrates_15Sites", "Predicted FGFR1 direct substrate phosphorylation (15 sites)", pred_fgfr1_15_raw),
        ("Pred_FGFR1_OwnSites_4Sites", "Predicted FGFR1 receptor site phosphorylation (Y653/S790/S794/S797)", Y133_91[:, fgfr1_4_idx].mean(axis=1)),
        ("Pred_FGFR1_FRS2_Joint", "Predicted FGFR1-FRS2 composite phosphorylation signal", None),
        ("Pred_FGFR1_KSEA", "Predicted-phospho KSEA (FGFR1, 15 substrate edges)", fgfr1_ksea_91),
        ("Pred_FRS2_ProteinNorm_33k", "Protein-abundance-adjusted FRS2 phosphorylation", D33_91[:, frs2_33k_idx].mean(axis=1)),
        ("Pred_PECAM1_Phospho_16Sites", "Predicted PECAM1 phosphorylation (endothelial control)", Y133_91[:, pecam1_133_idx].mean(axis=1)),
        ("Control_FGFR1_mRNA", "FGFR1 own mRNA", log2_tum.loc["FGFR1", tcols_91].to_numpy(dtype=np.float64)),
        ("Control_FRS2_mRNA", "FRS2 own mRNA", log2_tum.loc["FRS2", tcols_91].to_numpy(dtype=np.float64)),
        ("Control_KDR_mRNA", "KDR own mRNA", log2_tum.loc["KDR", tcols_91].to_numpy(dtype=np.float64)),
        ("Control_ssGSEA_Reactome_FGFR1", f"ssGSEA  ({rc_fgfr1_key.split(' R-HSA')[0]})", ssg_91["ssGSEA_Reactome_FGFR1"]),
        ("Control_ssGSEA_KEGG_MAPK", f"ssGSEA  ({kg_mapk_key})", ssg_91["ssGSEA_KEGG_MAPK"]),
        ("Control_PROGENy_MAPK", "PROGENy pathway score (MAPK)", prog_91[:, prog_i["MAPK"]]),
        ("Control_PROGENy_EGFR", "PROGENy pathway score (EGFR)", prog_91[:, prog_i["EGFR"]]),
        ("Control_PROGENy_VEGF", "PROGENy pathway score (VEGF)", prog_91[:, prog_i["VEGF"]]),
        ("Control_PROGENy_PI3K", "PROGENy pathway score (PI3K)", prog_91[:, prog_i["PI3K"]]),
    ]

    cov_e4_91 = log2_tum.loc[ENDO_4, tcols_91].to_numpy(dtype=np.float64).T
    cov_s5_91 = log2_tum.loc[STROMA_5, tcols_91].to_numpy(dtype=np.float64).T
    cov_es9_91 = log2_tum.loc[ENDO_4 + STROMA_5, tcols_91].to_numpy(dtype=np.float64).T

    def _within_stratum_covariates(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Construct zero-leakage covariates strictly within each stratum (never fitting SVD on pooled n=91)."""
        e4 = cov_e4_91[mask]
        s5 = cov_s5_91[mask]
        es9 = cov_es9_91[mask]
        ze = (e4 - e4.mean(axis=0, keepdims=True)) / np.maximum(e4.std(axis=0, keepdims=True), 1e-8)
        zs = (s5 - s5.mean(axis=0, keepdims=True)) / np.maximum(s5.std(axis=0, keepdims=True), 1e-8)
        endo_1dof = ze.mean(axis=1, keepdims=True)
        stroma_1dof = zs.mean(axis=1, keepdims=True)
        parsim_2dof = np.column_stack([endo_1dof, stroma_1dof])
        zes = (es9 - es9.mean(axis=0, keepdims=True)) / np.maximum(es9.std(axis=0, keepdims=True), 1e-8)
        u_s, s_s, _ = np.linalg.svd(zes, full_matrices=False)
        k_pc = min(2 if int(mask.sum()) < 30 else 3, u_s.shape[1])
        pc_k = u_s[:, :k_pc] * s_s[:k_pc]
        return endo_1dof, parsim_2dof, e4, es9, pc_k

    # Strictly separate held-out n=18 (PRIMARY, parsimonious 2-DOF adjustment) from in-sample n=73 and pooled n=91
    strata_defs = [
        ("Holdout_VAL793_PDC000128_n18", is_val_91, "strictly_held_out_primary"),
        ("Train_Paired_PDC000128_n73", ~is_val_91, "in_sample_training_only"),
        ("All_Paired_PDC000128_n91", np.ones(len(cases_91), dtype=bool), "pooled_all_91_includes_73_train_plus_18_holdout"),
    ]

    deconv_rows: List[Dict[str, Any]] = []
    for stratum_id, s_mask, split_role in strata_defs:
        endo_1dof, parsim_2dof, e4_s, es9_s, pc_s = _within_stratum_covariates(s_mask)
        is_small_holdout = (int(s_mask.sum()) < 30)
        adj_mode = "parsimonious_2dof_endo_stroma_composites" if is_small_holdout else "full_9marker_ols_plus_2dof_sensitivity"

        # Compute z-scored composites strictly within s_mask rows (zero standardization leakage across strata)
        ms_f1_direct_s = _z_composite_on_mask(f1_source_df, f1_sub34_cols, s_mask)
        ms_frs2_comp_s = _z_composite_on_mask(pq_sub, frs2_ms_cols, s_mask)
        ms_pw49_s = _z_composite_on_mask(pq_sub, pw49_cols, s_mask)
        ms_targets_s: List[Tuple[str, str, np.ndarray]] = [
            ("MS_FRS2_S221", ms_raw_targets["MS_FRS2_S221"][0], ms_raw_targets["MS_FRS2_S221"][1][s_mask]),
            ("MS_FRS2_Composite", f"Measured FRS2 composite ({len(frs2_ms_cols)} sites)", ms_frs2_comp_s),
            ("MS_FGFR1_DirectSubstrates", f"Measured FGFR1 direct substrates ({len(f1_sub34_cols)} sites)", ms_f1_direct_s),
            ("MS_FGFR_Pathway_49Sites", f"Measured FGFR pathway composite ({len(pw49_cols)} sites)", ms_pw49_s),
            ("MS_PLCG1_S1249", ms_raw_targets["MS_PLCG1_S1249"][0], ms_raw_targets["MS_PLCG1_S1249"][1][s_mask]),
            ("MS_MAPK3_Y204", ms_raw_targets["MS_MAPK3_Y204"][0], ms_raw_targets["MS_MAPK3_Y204"][1][s_mask]),
            ("MS_BCAR1_Y408", ms_raw_targets["MS_BCAR1_Y408"][0], ms_raw_targets["MS_BCAR1_Y408"][1][s_mask]),
            ("MS_GAB1_S355", ms_raw_targets["MS_GAB1_S355"][0], ms_raw_targets["MS_GAB1_S355"][1][s_mask]),
            ("MS_STAT3_S726", ms_raw_targets["MS_STAT3_S726"][0], ms_raw_targets["MS_STAT3_S726"][1][s_mask]),
            ("MS_PECAM1_S653_EndoControl", ms_raw_targets["MS_PECAM1_S653_EndoControl"][0], ms_raw_targets["MS_PECAM1_S653_EndoControl"][1][s_mask]),
        ]

        frs2_s = pred_frs2_42_raw[s_mask]
        f1_s = pred_fgfr1_15_raw[s_mask]
        pred_fgfr1_frs2_joint_s = 0.5 * (
            (frs2_s - frs2_s.mean()) / max(float(frs2_s.std()), 1e-12)
            + (f1_s - f1_s.mean()) / max(float(f1_s.std()), 1e-12)
        )

        for t_id, t_lbl, yv in ms_targets_s:
            n_fin = int(np.isfinite(yv).sum())
            if n_fin < 8:
                continue
            for p_id, p_lbl, x_full in base_predictors:
                xv = pred_fgfr1_frs2_joint_s if p_id == "Pred_FGFR1_FRS2_Joint" else x_full[s_mask]
                st_raw = partial_corr_full(yv, xv, None, rng, n_perm=1000)
                st_e1 = partial_corr_full(yv, xv, endo_1dof, rng, n_perm=1000)
                st_2dof = partial_corr_full(yv, xv, parsim_2dof, rng, n_perm=1000)
                # Parsimonious covariate adjustment for n=18 holdout (avoiding 4- or 9-DOF overfitting!)
                st_e4 = st_e1 if is_small_holdout else partial_corr_full(yv, xv, e4_s, rng, n_perm=1000)
                st_es = st_2dof if is_small_holdout else partial_corr_full(yv, xv, es9_s, rng, n_perm=1000)
                st_pc = partial_corr_full(yv, xv, pc_s, rng, n_perm=1000)

                deconv_rows.append({
                    "cohort_stratum": stratum_id,
                    "split_role": split_role,
                    "covariate_adjustment_mode": adj_mode,
                    "ms_target_id": t_id,
                    "ms_target_label": t_lbl,
                    "predictor_id": p_id,
                    "predictor_label": p_lbl,
                    "n_non_null": int(st_raw["n"]),
                    "unadjusted_pearson_r": round(st_raw["r"], 4) if np.isfinite(st_raw["r"]) else np.nan,
                    "unadjusted_p": st_raw["p"],
                    "unadjusted_spearman_rho": round(st_raw["rho"], 4) if np.isfinite(st_raw["rho"]) else np.nan,
                    "partial_r_endo1_parsimonious": round(st_e1["r"], 4) if np.isfinite(st_e1["r"]) else np.nan,
                    "partial_p_endo1_parsimonious": st_e1["p"],
                    "partial_r_endo_stroma_2dof_parsimonious": round(st_2dof["r"], 4) if np.isfinite(st_2dof["r"]) else np.nan,
                    "partial_p_endo_stroma_2dof_parsimonious": st_2dof["p"],
                    "perm_p_1000x_2dof_parsimonious": round(st_2dof["perm_p"], 5) if np.isfinite(st_2dof["perm_p"]) else np.nan,
                    "partial_r_endo4": round(st_e4["r"], 4) if np.isfinite(st_e4["r"]) else np.nan,
                    "partial_p_endo4": st_e4["p"],
                    "partial_rho_endo4": round(st_e4["rho"], 4) if np.isfinite(st_e4["rho"]) else np.nan,
                    "partial_r_endo_plus_stroma": round(st_es["r"], 4) if np.isfinite(st_es["r"]) else np.nan,
                    "partial_p_endo_plus_stroma": st_es["p"],
                    "partial_rho_endo_plus_stroma": round(st_es["rho"], 4) if np.isfinite(st_es["rho"]) else np.nan,
                    "perm_p_1000x_endo_plus_stroma": round(st_es["perm_p"], 5) if np.isfinite(st_es["perm_p"]) else np.nan,
                    "perm_null_sd_endo_plus_stroma": round(st_es.get("perm_null_sd", np.nan), 4),
                    "partial_r_endo_stroma_pc": round(st_pc["r"], 4) if np.isfinite(st_pc["r"]) else np.nan,
                    "partial_p_endo_stroma_pc": st_pc["p"],
                })

    df_deconv = pd.DataFrame(deconv_rows)
    for st_nm in df_deconv["cohort_stratum"].unique():
        m_st = df_deconv["cohort_stratum"] == st_nm
        df_deconv.loc[m_st, "bh_fdr_q_endo_plus_stroma"] = np.round(
            bh_fdr(df_deconv.loc[m_st, "partial_p_endo_plus_stroma"].to_numpy()), 6
        )
        df_deconv.loc[m_st, "bh_fdr_q_parsimonious_2dof"] = np.round(
            bh_fdr(df_deconv.loc[m_st, "partial_p_endo_stroma_2dof_parsimonious"].to_numpy()), 6
        )
    df_deconv.to_csv(TAB_DIR / "TABLE_B2_PDC000128_DECONVOLVED_PARTIAL_CORR.tsv", sep="\t", index=False)
    df_deconv[df_deconv["cohort_stratum"] == "Holdout_VAL793_PDC000128_n18"].to_csv(
        TAB_DIR / "TABLE_B2_PDC000128_HOLDOUT_N18_PRIMARY.tsv", sep="\t", index=False
    )
    df_deconv[df_deconv["cohort_stratum"] == "All_Paired_PDC000128_n91"].to_csv(
        TAB_DIR / "TABLE_B2_PDC000128_FULL_N91_POOLED.tsv", sep="\t", index=False
    )

    # Save exact scatter/residual vectors for plotting Fig. 4d Right & Fig. S13g-h
    np.savez_compressed(
        CACHE_DIR / "pdc000128_deconv_plot_data.npz",
        cases_91=np.asarray(cases_91, dtype=str),
        is_val_91=is_val_91,
        fgfr1_mrna=log2_tum.loc["FGFR1", tcols_91].to_numpy(dtype=np.float32),
        kdr_mrna=log2_tum.loc["KDR", tcols_91].to_numpy(dtype=np.float32),
        frs2_mrna=log2_tum.loc["FRS2", tcols_91].to_numpy(dtype=np.float32),
        endo4_mat=cov_e4_91.astype(np.float32),
        stroma5_mat=cov_s5_91.astype(np.float32),
        endo_stroma9_mat=cov_es9_91.astype(np.float32),
        pred_frs2_42=Y133_91[:, frs2_42_idx].mean(1).astype(np.float32),
        pred_frs2_s221=Y133_91[:, sk133_map["Q8WU20:S221"]].astype(np.float32),
        pred_fgfr1_sub15=Y133_91[:, fgfr1_15sub_idx].mean(1).astype(np.float32),
        pred_fgfr1_own4=Y133_91[:, fgfr1_4_idx].mean(1).astype(np.float32),
        pred_fgfr1_ksea=fgfr1_ksea_91.astype(np.float32),
        ssgsea_fgfr1=ssg_91["ssGSEA_Reactome_FGFR1"].astype(np.float32),
        progeny_mapk=prog_91[:, prog_i["MAPK"]].astype(np.float32),
        progeny_egfr=prog_91[:, prog_i["EGFR"]].astype(np.float32),
        ms_frs2_s221=pq_sub["FRS2|NP_001036020.1:s221"].to_numpy(dtype=np.float32),
        ms_frs2_comp=ms_frs2_comp.astype(np.float32),
        ms_fgfr1_sub=ms_f1_direct.astype(np.float32),
        ms_fgfr_pw49=ms_pw49.astype(np.float32),
        ms_pecam1_s653=pq_sub["PECAM1|NP_000433.4:s653"].to_numpy(dtype=np.float32),
    )

    print("\n=== TABLE B1: Bulk mRNA Endothelial & Stromal Variance Explained ===")
    print(df_collin[df_collin["cohort_stratum"] != "PDC000128_Holdout_VAL_Tumors_n18"][[
        "cohort_stratum", "bulk_mrna_target", "r_vs_endothelial_4gene_signature",
        "r2_4_endothelial_markers", "r2_endothelial_plus_stromal_9markers", "r2_5_malignant_epithelial_markers"
    ]].to_string(index=False))

    print("\n=== TABLE B2 Headline (All n=91, Endothelial+Stromal Deconvolved Partial r) ===")
    sub_h = df_deconv[
        (df_deconv["cohort_stratum"] == "All_Paired_PDC000128_n91")
        & (df_deconv["ms_target_id"].isin(["MS_FRS2_S221", "MS_FGFR1_DirectSubstrates", "MS_FGFR_Pathway_49Sites", "MS_PECAM1_S653_EndoControl"]))
        & (df_deconv["predictor_id"].isin([
            "Pred_FRS2_Phospho_42Sites", "Pred_FRS2_S221_SingleSite", "Pred_FGFR1_DirectSubstrates_15Sites",
            "Pred_FGFR1_OwnSites_4Sites", "Pred_PECAM1_Phospho_16Sites",
            "Control_FGFR1_mRNA", "Control_FRS2_mRNA", "Control_ssGSEA_Reactome_FGFR1", "Control_PROGENy_MAPK"
        ]))
    ]
    print(sub_h[[
        "ms_target_id", "predictor_id", "n_non_null", "unadjusted_pearson_r",
        "partial_r_endo4", "partial_r_endo_plus_stroma", "partial_p_endo_plus_stroma"
    ]].to_string(index=False))
    print(f"\n[Step 2A Completed in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
