#!/usr/bin/env python3
"""Analyze JAK-STAT pathway activation, substrate phosphorylation, and drug-reversal signatures across toxic epidermal necrolysis and drug-rash transcriptomic cohorts. Computing within-sample KSEA z-scores, single-sample GSEA, partial correlations, and perturbation-library connectivity scores against reference drug profiles, this script characterizes epidermal and immune JAK-STAT signaling and evaluates JAK inhibitor reversal specificity for retrospective target discovery."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive
from collections import defaultdict
import json, math, os, pickle, re, sys, time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(os.environ.get('REPRO_PKG_ROOT', Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get('REPRO_DATA_DIR', PKG_ROOT / 'data'))
EXP_DIR = Path(os.environ.get('REPRO_OUT_DIR', PKG_ROOT / 'output'))
TBL_DIR = EXP_DIR / 'tables'
CMAP_H5 = DATA_DIR / 'cmap_drug_signatures_ten.h5'

def compute_ksea_z(site_mat: np.ndarray, kinases: Sequence[str], kin_to_cols: Mapping[str, np.ndarray], min_sites: int = 3) -> np.ndarray:
    """Exact within-sample KSEA z-score [N_samples, K] on any site-level matrix (predicted phospho or substrate parent mRNA)."""
    n_r = len(site_mat)
    out = np.full((n_r, len(kinases)), np.nan, dtype=np.float32)
    fin = np.isfinite(site_mat)
    cnt = fin.sum(axis=1)
    ok_r = cnt >= 50
    if not ok_r.any():
        return out
    sub = site_mat[ok_r].astype(np.float64, copy=False)
    fin_m = fin[ok_r]
    mu = np.where(fin_m, sub, 0.0).sum(axis=1) / cnt[ok_r]
    var = np.where(fin_m, (sub - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1)
    sd = np.sqrt(np.maximum(var, 1e-12))
    ok_rows = np.flatnonzero(ok_r)

    for j, k in enumerate(kinases):
        cols = kin_to_cols.get(k)
        if cols is None or len(cols) < min_sites:
            continue
        vals = sub[:, cols]
        fv = np.isfinite(vals)
        nv = fv.sum(axis=1)
        good = (nv >= min_sites) & (sd > 1e-8)
        if good.any():
            mv = np.where(fv[good], vals[good], 0.0).sum(axis=1) / nv[good]
            zv = (mv - mu[good]) * np.sqrt(nv[good].astype(np.float64)) / sd[good]
            out[ok_rows[good], j] = zv.astype(np.float32)
    return out


def compute_ssgsea_scores(expr_samples_x_genes: np.ndarray, vocab: Sequence[str], gene_sets: Mapping[str, Sequence[str]], alpha: float = 0.25) -> Dict[str, np.ndarray]:
    """Barbie et al. 2009 single-sample GSEA (alpha=0.25) across expressed vocabulary genes per sample."""
    v_up = [str(g).strip().upper() for g in vocab]
    g2i = {g: i for i, g in enumerate(v_up)}
    set_masks: Dict[str, np.ndarray] = {}
    for nm, gs in gene_sets.items():
        m = np.zeros(len(v_up), dtype=bool)
        for g in gs:
            idx = g2i.get(str(g).strip().upper())
            if idx is not None:
                m[idx] = True
        set_masks[nm] = m

    out = {nm: np.zeros(len(expr_samples_x_genes), dtype=np.float32) for nm in gene_sets}
    for si in range(len(expr_samples_x_genes)):
        row = expr_samples_x_genes[si]
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) < 100:
            continue
        vals = row[fin].astype(np.float64)
        # Sort descending by expression; rank weight = (rank_asc)^alpha
        order_desc = np.argsort(-vals, kind="mergesort")
        ranks_asc = stats.rankdata(vals, method="average")[order_desc]
        ra_alpha = ranks_asc ** alpha
        fin_ord = fin[order_desc]
        n_tot = len(fin_ord)
        for nm, m_full in set_masks.items():
            in_set = m_full[fin_ord]
            n_hit = int(in_set.sum())
            if n_hit == 0 or n_hit == n_tot:
                continue
            w_hit = np.where(in_set, ra_alpha, 0.0)
            p_hit = np.cumsum(w_hit) / np.sum(w_hit)
            p_miss = np.cumsum(~in_set) / float(n_tot - n_hit)
            out[nm][si] = float(np.sum(p_hit - p_miss) / float(n_tot))
    return out


def two_group_stats(pos_vals: np.ndarray, neg_vals: np.ndarray) -> Dict[str, float]:
    a = pos_vals[np.isfinite(pos_vals)].astype(np.float64)
    b = neg_vals[np.isfinite(neg_vals)].astype(np.float64)
    if len(a) == 0 or len(b) == 0:
        return {"mean_pos": np.nan, "mean_neg": np.nan, "diff": np.nan, "cohens_d": np.nan, "auroc": np.nan, "mw_p": np.nan}
    diff = float(np.mean(a) - np.mean(b))
    if len(a) + len(b) >= 3:
        va = np.var(a, ddof=1) if len(a) > 1 else 0.0
        vb = np.var(b, ddof=1) if len(b) > 1 else 0.0
        denom_df = max(len(a) + len(b) - 2, 1)
        sp = math.sqrt(max(((max(len(a) - 1, 0)) * va + (max(len(b) - 1, 0)) * vb) / denom_df, 1e-12))
        cd = diff / sp if sp > 1e-6 else np.nan
    else:
        cd = np.nan
    y = np.concatenate([np.ones(len(a), dtype=int), np.zeros(len(b), dtype=int)])
    s = np.concatenate([a, b])
    auc = float(roc_auc_score(y, s)) if (len(a) >= 1 and len(b) >= 1 and np.std(s) > 1e-12) else 0.5
    _, p_mw = stats.mannwhitneyu(a, b, alternative="two-sided") if (len(a) >= 2 and len(b) >= 2) else (np.nan, np.nan)
    return {
        "n_pos": int(len(a)),
        "n_neg": int(len(b)),
        "mean_pos": round(float(np.mean(a)), 4),
        "mean_neg": round(float(np.mean(b)), 4),
        "diff": round(diff, 4),
        "cohens_d": round(float(cd), 4) if math.isfinite(cd) else np.nan,
        "auroc": round(auc, 4),
        "mw_p": float(p_mw) if math.isfinite(p_mw) else np.nan,
    }



def partial_corr(y: np.ndarray, x: np.ndarray, covs: np.ndarray, rank_transform: bool = False) -> Tuple[float, float]:
    """Partial Pearson (or Spearman if rank_transform=True) correlation between y and x controlling for covs."""
    yv = np.asarray(y, dtype=np.float64)
    xv = np.asarray(x, dtype=np.float64)
    C = np.asarray(covs, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    ok = np.isfinite(yv) & np.isfinite(xv) & np.all(np.isfinite(C), axis=1)
    n = int(ok.sum())
    if n < C.shape[1] + 5:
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


def get_bundle_f0_mat(b: Mapping[str, Any]) -> np.ndarray:
    """Return RNA-predicted parent protein matrix F0 [N, 33101] directly or via exact Y33 - Dsh33 decomposition."""
    for key in ("F033", "F0", "f0_33k"):
        if key in b and isinstance(b[key], np.ndarray) and b[key].shape == b["Y33"].shape:
            return b[key].astype(np.float32, copy=False)
    return (b["Y33"].astype(np.float32) - b["Dsh33"].astype(np.float32)).astype(np.float32)


def col_z(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0)
    return (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-8)


def row_unit(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


import hashlib
_ZCA_CACHE: Dict[Tuple[bytes, bytes, float], Tuple[np.ndarray, Any]] = {}


def _array_content_digest(arr: np.ndarray) -> bytes:
    h = hashlib.sha256()
    h.update(f"{arr.shape}|{arr.dtype}".encode("utf-8"))
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.digest()


def zca_reversal_scores(q_disease_delta: np.ndarray, drug_deltas: np.ndarray, reg: float = 0.10) -> np.ndarray:
    """Identical unsupervised ZCA-whitened reversal scoring (-cos_ZCA(q_TEN_minus_Ctrl, delta_drug)) for Phospho-CMap and RNA-CMap."""
    fin = np.isfinite(q_disease_delta) & (np.std(drug_deltas, axis=0) > 1e-8)
    ck = (_array_content_digest(drug_deltas), np.packbits(fin).tobytes(), float(reg))
    if ck in _ZCA_CACHE:
        Dw, proj_fn = _ZCA_CACHE[ck]
        q = q_disease_delta[fin].astype(np.float64)
        qc = (q - q.mean()) / max(float(q.std()), 1e-8)
        qw = proj_fn(qc)
        return -(Dw @ qw)
    fin = np.isfinite(q_disease_delta) & (np.std(drug_deltas, axis=0) > 1e-8)
    q = q_disease_delta[fin].astype(np.float64)
    D_mat = drug_deltas[:, fin].astype(np.float64)
    # Standardize columns across the drug perturbation library
    mu_d = D_mat.mean(axis=0)
    sd_d = np.maximum(D_mat.std(axis=0), 1e-8)
    Dc = (D_mat - mu_d[None, :]) / sd_d[None, :]
    qc = (q - q.mean()) / max(float(q.std()), 1e-8)

    N, P = Dc.shape
    if P <= 1000:
        cov = (Dc.T @ Dc) / float(N)
        tr = float(np.trace(cov)) / float(P)
        evals, evecs = np.linalg.eigh(cov + reg * tr * np.eye(P))
        W = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-8))) @ evecs.T
        Dw = row_unit(Dc @ W)
        qw = row_unit((qc @ W)[None, :])[0]
    else:
        U, s, Vt = np.linalg.svd(Dc / np.sqrt(float(N)), full_matrices=False)
        s2 = s ** 2
        tr = float(np.sum(s2)) / float(P)
        scale = 1.0 / np.sqrt(s2 + reg * tr)
        inv_reg = 1.0 / math.sqrt(reg * tr)
        Dw = row_unit(Dc * inv_reg + ((Dc @ Vt.T) * (scale - inv_reg)[None, :]) @ Vt)
        qw = row_unit((qc * inv_reg + ((qc @ Vt.T) * (scale - inv_reg)) @ Vt)[None, :])[0]
    # Cache library whitening operator so multiple query cohorts reuse the exact same SVD
    if P <= 1000:
        _ZCA_CACHE[ck] = (Dw, lambda qc_v, _W=W: row_unit((qc_v @ _W)[None, :])[0])
    else:
        _ZCA_CACHE[ck] = (Dw, lambda qc_v, _ir=inv_reg, _Vt=Vt, _sc=scale: row_unit((qc_v * _ir + ((qc_v @ _Vt.T) * (_sc - _ir)) @ _Vt)[None, :])[0])
    # Negative similarity = drug reverses disease dysregulation!
    return -(Dw @ qw)


def colz_reversal_scores(q_disease_delta: np.ndarray, drug_deltas: np.ndarray) -> np.ndarray:
    """Identical column-standardized cosine reversal scoring (-cos_colZ(q_TEN_minus_Ctrl, delta_drug))."""
    fin = np.isfinite(q_disease_delta) & (np.std(drug_deltas, axis=0) > 1e-8)
    q = q_disease_delta[fin].astype(np.float64)
    D_mat = drug_deltas[:, fin].astype(np.float64)
    Dc = row_unit((D_mat - D_mat.mean(0, keepdims=True)) / np.maximum(D_mat.std(0, keepdims=True), 1e-8))
    qc = row_unit(((q - q.mean()) / max(float(q.std()), 1e-8))[None, :])[0]
    return -(Dc @ qc)


def rawcos_reversal_scores(q_disease_delta: np.ndarray, drug_deltas: np.ndarray) -> np.ndarray:
    """Standard uncentered cosine reversal scoring (-cos(q_TEN_minus_Ctrl, delta_drug))."""
    fin = np.isfinite(q_disease_delta) & (np.std(drug_deltas, axis=0) > 1e-8)
    q = row_unit(q_disease_delta[fin].astype(np.float64)[None, :])[0]
    Dc = row_unit(drug_deltas[:, fin].astype(np.float64))
    return -(Dc @ q)



def write_nordmann_reference_table(nord: dict, out_path: Path) -> None:
    rows = []
    for assay_key, assay_lbl in [
        ("Keratinocytes_DVP", "Nordmann_Nature2024_Keratinocytes_DVP"),
        ("Immune_CD45_DVP", "Nordmann_Nature2024_Immune_CD45_DVP"),
    ]:
        for gene, d in nord[assay_key].items():
            vals = d["values_log2"]
            mh = float(np.mean(vals["Healthy"])) if vals.get("Healthy") else np.nan
            mm = float(np.mean(vals["MPE"])) if vals.get("MPE") else np.nan
            mt = float(np.mean(vals["TEN"])) if vals.get("TEN") else np.nan
            rows.append({
                "assay": assay_lbl,
                "feature": f"{gene}_protein_log2LFQ",
                "mean_healthy": round(mh, 3) if math.isfinite(mh) else np.nan,
                "mean_mpe": round(mm, 3) if math.isfinite(mm) else np.nan,
                "mean_ten": round(mt, 3) if math.isfinite(mt) else np.nan,
                "log2fc_ten_vs_healthy": round(mt - mh, 3) if (math.isfinite(mt) and math.isfinite(mh)) else np.nan,
                "severity_spearman_rho": round(float(d["spearman_rho"]), 4),
                "p_value": float(d["p_value"]),
            })
    for site_nm, d in nord["FFPE_Phospho"].items():
        mh = float(np.mean(d["Healthy"]))
        mt = float(np.mean(d["TEN"]))
        rows.append({
            "assay": "Nordmann_Nature2024_FFPE_Phosphoproteomics",
            "feature": site_nm,
            "mean_healthy": round(mh, 3),
            "mean_mpe": np.nan,
            "mean_ten": round(mt, 3),
            "log2fc_ten_vs_healthy": round(mt - mh, 3),
            "severity_spearman_rho": np.nan,
            "p_value": float(d["mw_p"]),
        })
    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)


def main() -> int:
    t0 = time.time()
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    nord = json.loads((DATA_DIR / "nordmann_nature2024_reference.json").read_text(encoding="utf-8"))
    write_nordmann_reference_table(nord, TBL_DIR / "TABLE0B_NORDMANN_NATURE2024_REFERENCE_DATA.tsv")

    with (DATA_DIR / "ten_5cohorts_processed_bundles.pkl").open("rb") as fh:
        pk = pickle.load(fh)
    kinases_349 = pk["kinases_349"]
    kin_cat_arr = pk["kin_cat_arr"]
    kin_sc_arr = pk["kin_sc_arr"]
    bundles = pk["bundles"]
    sensor_rows = pk["sensor_rows"]
    k2i = {k: i for i, k in enumerate(kinases_349)}
    df_sensors = pd.DataFrame(sensor_rows)
    df_sensors.to_csv(TBL_DIR / "TABLE0_ATLAS_COHORT_SENSORS_AND_PROVENANCE.tsv", sep="\t", index=False)
    # =========================================================================
    # PILLAR 1A & 1B: CELL-TYPE DISCOVERY (TEN/SJS vs CONTROL) & FULL KINASE RANKINGS
    # =========================================================================
    for _bnm, _bo in bundles.items():
        _f0_m = get_bundle_f0_mat(_bo)
        _bo["F033"] = _f0_m
        _bo["f0_kin_act"] = compute_ksea_z(_f0_m, kinases_349, kin_sc_arr, min_sites=3)
    b275 = bundles["GEO.GSE275871_SJSTEN_Pseudobulk"]
    b235 = bundles["GEO.GSE235512_SCADR_Skin_Pseudobulk"]
    b297 = bundles["GEO.GSE297863_Skin_DrugRash_Severity"]
    b137 = bundles["GEO.GSE13816_GSE13726_Blister_GPL570"]
    b273 = bundles["GEO.GSE273720_ICI_SJSTEN_Pseudobulk"]

    # Define discovery contrasts across skin compartments & blister cells
    contrasts = [
        # (contrast_id, label_zh, label_en, bundle, pos_mask, neg_mask)
        (
            "GSE275871_Skin_Keratinocytes",
            "GSE275871 skin keratinocytes (lesional vs. non-lesional/healthy skin)",
            "GSE275871 Skin Keratinocytes (Affected vs Unaffected/Healthy)",
            b275,
            ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Keratinocytes") & (b275["samples"]["comparison_group"] == "SJS_TEN_Skin")).to_numpy(),
            ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Keratinocytes") & (b275["samples"]["comparison_group"] == "Control_Skin")).to_numpy(),
        ),
        (
            "GSE235512_Skin_Keratinocytes",
            "GSE235512 skin keratinocytes (TEN/SJS vs. healthy control)",
            "GSE235512 Skin Keratinocytes (TEN/SJS vs Healthy Skin)",
            b235,
            ((b235["samples"]["cell_compartment"] == "Keratinocytes") & (b235["samples"]["clinical_group"].isin(["TEN", "SJS"]))).to_numpy(),
            ((b235["samples"]["cell_compartment"] == "Keratinocytes") & (b235["samples"]["clinical_group"] == "Healthy_Skin")).to_numpy(),
        ),
        (
            "GSE297863_Bulk_Skin_TEN_vs_Healthy",
            "GSE297863 full-thickness skin biopsy (TEN vs. healthy skin)",
            "GSE297863 Bulk Skin Biopsies (TEN vs Healthy Skin)",
            b297,
            (b297["samples"]["clinical_group"] == "TEN").to_numpy(),
            (b297["samples"]["clinical_group"] == "Healthy_Skin").to_numpy(),
        ),
        (
            "GSE275871_Skin_TNK",
            "GSE275871 skin-infiltrating T/NK cells (lesional vs. non-lesional/healthy skin)",
            "GSE275871 Skin Infiltrating T/NK Cells (Affected vs Control Skin)",
            b275,
            ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "T_NK") & (b275["samples"]["comparison_group"] == "SJS_TEN_Skin")).to_numpy(),
            ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "T_NK") & (b275["samples"]["comparison_group"] == "Control_Skin")).to_numpy(),
        ),
        (
            "GSE275871_Skin_Myeloid",
            "GSE275871 skin-infiltrating myeloid cells (lesional vs. non-lesional/healthy skin)",
            "GSE275871 Skin Infiltrating Myeloid Cells (Affected vs Control Skin)",
            b275,
            ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Myeloid") & (b275["samples"]["comparison_group"] == "SJS_TEN_Skin")).to_numpy(),
            ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Myeloid") & (b275["samples"]["comparison_group"] == "Control_Skin")).to_numpy(),
        ),
        (
            "GSE275871_Blister_TNK",
            "GSE275871 blister fluid T/NK cells (17 acute SJS/TEN vs. burn blister fluid control)",
            "GSE275871 Blister Fluid T/NK Cells (Acute SJS/TEN vs Burn Controls)",
            b275,
            ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "T_NK") & (b275["samples"]["is_gibson_primary_cohort"]) & (b275["samples"]["comparison_group"] == "SJSTEN_Blister")).to_numpy(),
            ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "T_NK") & (b275["samples"]["comparison_group"] == "Control_Blister")).to_numpy(),
        ),
        (
            "GSE275871_Blister_Myeloid",
            "GSE275871 blister fluid myeloid cells (17 acute SJS/TEN vs. burn blister fluid control)",
            "GSE275871 Blister Fluid Myeloid Cells (Acute SJS/TEN vs Burn Controls)",
            b275,
            ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "Myeloid") & (b275["samples"]["is_gibson_primary_cohort"]) & (b275["samples"]["comparison_group"] == "SJSTEN_Blister")).to_numpy(),
            ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "Myeloid") & (b275["samples"]["comparison_group"] == "Control_Blister")).to_numpy(),
        ),
        (
            "GSE235512_Skin_TNK",
            "GSE235512 skin-infiltrating T/NK cells (TEN/SJS vs. healthy control)",
            "GSE235512 Skin Infiltrating T/NK Cells (TEN/SJS vs Healthy Skin)",
            b235,
            ((b235["samples"]["cell_compartment"] == "T_NK") & (b235["samples"]["clinical_group"].isin(["TEN", "SJS"]))).to_numpy(),
            ((b235["samples"]["cell_compartment"] == "T_NK") & (b235["samples"]["clinical_group"] == "Healthy_Skin")).to_numpy(),
        ),
        (
            "GSE235512_Skin_Myeloid",
            "GSE235512 skin-infiltrating myeloid cells (TEN/SJS vs. healthy control)",
            "GSE235512 Skin Infiltrating Myeloid Cells (TEN/SJS vs Healthy Skin)",
            b235,
            ((b235["samples"]["cell_compartment"] == "Myeloid") & (b235["samples"]["clinical_group"].isin(["TEN", "SJS"]))).to_numpy(),
            ((b235["samples"]["cell_compartment"] == "Myeloid") & (b235["samples"]["clinical_group"] == "Healthy_Skin")).to_numpy(),
        ),
        (
            "GSE13726_Blister_vs_PBMC_GPL570",
            "GSE13726/13727 blister fluid cells vs. PBMCs (Affymetrix microarray)",
            "GSE13726/13727 SJS/TEN Blister Cells vs Patient PBMCs (GPL570 Microarray)",
            b137,
            (b137["samples"]["clinical_group"] == "SJSTEN_Blister_Cells").to_numpy(),
            (b137["samples"]["clinical_group"] == "SJSTEN_Patient_PBMC").to_numpy(),
        ),
    ]

    full_rank_rows = []
    jak_summary_rows = []
    site_summary_rows = []

    print("\n=== 1. DISCOVERY: PREDICTED KINASE ACTIVITY RANKINGS & CONTROLS ACROSS COMPARTMENTS ===")
    for cid_k, lbl_zh, lbl_en, b, pm, nm in contrasts:
        pk = b["pred_kin_act"]
        f0k = b["f0_kin_act"]
        sk_m = b["sub_mrna_kin_act"]
        rlfc = b["rna_lfc"]
        idx_pair = np.flatnonzero(pm | nm)
        y_dis_pair = pm[idx_pair].astype(np.float64)
        v2j = b["v2j"]
        kdir = read_archive(b, "KDIR")
        h422 = b["hgnc_422"]
        h2i_422 = {h: idx for idx, h in enumerate(h422)}

        diffs_pred = np.nanmean(pk[pm], axis=0) - np.nanmean(pk[nm], axis=0)
        diffs_subm = np.nanmean(sk_m[pm], axis=0) - np.nanmean(sk_m[nm], axis=0)
        # Rank descending among finite kinases (1 = strongest activation in TEN/SJS)
        fin_k = np.isfinite(diffs_pred)
        n_fin = int(fin_k.sum())
        ranks_pred = np.full(len(kinases_349), np.nan)
        ranks_pred[fin_k] = stats.rankdata(-diffs_pred[fin_k], method="min")
        pct_pred = 100.0 * (1.0 - (ranks_pred - 1.0) / max(n_fin - 1, 1))

        fin_sm = np.isfinite(diffs_subm)
        ranks_sm = np.full(len(kinases_349), np.nan)
        ranks_sm[fin_sm] = stats.rankdata(-diffs_subm[fin_sm], method="min")
        diffs_f0 = np.nanmean(f0k[pm], axis=0) - np.nanmean(f0k[nm], axis=0)
        fin_f0 = np.isfinite(diffs_f0)
        ranks_f0 = np.full(len(kinases_349), np.nan)
        ranks_f0[fin_f0] = stats.rankdata(-diffs_f0[fin_f0], method="min")

        # Also check rank on direct 422 enzyme readout
        diffs_kdir = np.nanmean(kdir[pm], axis=0) - np.nanmean(kdir[nm], axis=0)
        ranks_kdir = stats.rankdata(-diffs_kdir, method="min")

        for ki, kn in enumerate(kinases_349):
            if not fin_k[ki]:
                continue
            st_pk = two_group_stats(pk[pm, ki], pk[nm, ki])
            st_f0 = two_group_stats(f0k[pm, ki], f0k[nm, ki])
            st_sm = two_group_stats(sk_m[pm, ki], sk_m[nm, ki])
            vc = v2j.get(kn, -1)
            st_mrna = two_group_stats(rlfc[pm, vc], rlfc[nm, vc]) if vc >= 0 else {"diff": np.nan, "auroc": np.nan, "mw_p": np.nan}
            _cov_mrna = np.column_stack([sk_m[idx_pair, ki], rlfc[idx_pair, vc]]) if vc >= 0 else sk_m[idx_pair, ki][:, None]
            pr_adj_mrna, pp_adj_mrna = partial_corr(y_dis_pair, pk[idx_pair, ki], _cov_mrna, rank_transform=False)
            pr_adj_f0, pp_adj_f0 = partial_corr(y_dis_pair, pk[idx_pair, ki], f0k[idx_pair, ki], rank_transform=False)
            full_rank_rows.append({
                "contrast_id": cid_k,
                "contrast_en": lbl_en,
                "kinase": kn,
                "n_curated_substrates": int(len(kin_cat_arr[kn])),
                "n_disease": int(pm.sum()),
                "n_control": int(nm.sum()),
                "pred_kinase_activity_diff": st_pk["diff"],
                "pred_kinase_activity_rank": int(ranks_pred[ki]),
                "pred_kinase_activity_top_pct": round(float(100.0 * ranks_pred[ki] / n_fin), 2),
                "pred_kinase_activity_auroc": st_pk["auroc"],
                "pred_kinase_activity_mw_p": st_pk["mw_p"],
                "substrate_mrna_kinase_activity_diff": st_sm["diff"],
                "substrate_mrna_kinase_activity_rank": int(ranks_sm[ki]) if math.isfinite(ranks_sm[ki]) else -1,
                "substrate_mrna_kinase_activity_auroc": st_sm["auroc"],
                "f0_parent_protein_kinase_activity_diff": st_f0["diff"],
                "f0_parent_protein_kinase_activity_rank": int(ranks_f0[ki]) if math.isfinite(ranks_f0[ki]) else -1,
                "f0_parent_protein_kinase_activity_auroc": st_f0["auroc"],
                "f0_parent_protein_kinase_activity_mw_p": st_f0["mw_p"],
                "kinase_own_mrna_log2fc": st_mrna["diff"],
                "kinase_own_mrna_auroc": st_mrna["auroc"],
                "partial_r_pred_vs_disease_adj_target_pathway_mrna": pr_adj_mrna,
                "partial_p_pred_vs_disease_adj_target_pathway_mrna": pp_adj_mrna,
                "partial_r_pred_vs_disease_adj_f0": pr_adj_f0,
                "partial_p_pred_vs_disease_adj_f0": pp_adj_f0,
            })

        # Print summary for JAK1, JAK2, TYK2, JAK3 + STAT1 mRNA + IFN ssGSEA
        st_ifna = two_group_stats(b["ssgsea"]["Interferon Alpha Response"][pm], b["ssgsea"]["Interferon Alpha Response"][nm])
        st_ifng = two_group_stats(b["ssgsea"]["Interferon Gamma Response"][pm], b["ssgsea"]["Interferon Gamma Response"][nm])
        st_stat1_m = two_group_stats(rlfc[pm, v2j["STAT1"]], rlfc[nm, v2j["STAT1"]])

        jak_str = []
        for jk in ["JAK1", "JAK2", "TYK2", "JAK3"]:
            ki = k2i[jk]
            e_rk = int(ranks_kdir[h2i_422[jk]]) if jk in h2i_422 else -1
            jak_str.append(f"{jk}: ΔAct={diffs_pred[ki]:+.2f} (rk {int(ranks_pred[ki])}/{n_fin}, E_rk {e_rk}/422, SubRNA_rk {int(ranks_sm[ki]) if math.isfinite(ranks_sm[ki]) else -1}, mRNA={rlfc[pm, v2j[jk]].mean()-rlfc[nm, v2j[jk]].mean():+.2f})")
            jak_summary_rows.append({
                "contrast_id": cid_k,
                "contrast_zh": lbl_zh,
                "contrast_en": lbl_en,
                "n_disease": int(pm.sum()),
                "n_control": int(nm.sum()),
                "kinase": jk,
                "pred_kinase_activity_diff": round(float(diffs_pred[ki]), 4),
                "pred_kinase_activity_rank_of_349": int(ranks_pred[ki]),
                "pred_kinase_activity_percentile": round(float(pct_pred[ki]), 1),
                "pred_kinase_activity_auroc": two_group_stats(pk[pm, ki], pk[nm, ki])["auroc"],
                "substrate_mrna_kinase_activity_diff": round(float(diffs_subm[ki]), 4),
                "substrate_mrna_kinase_activity_rank_of_349": int(ranks_sm[ki]) if math.isfinite(ranks_sm[ki]) else -1,
                "substrate_mrna_kinase_activity_auroc": two_group_stats(sk_m[pm, ki], sk_m[nm, ki])["auroc"],
                "kinase_own_mrna_log2fc": two_group_stats(rlfc[pm, v2j[jk]], rlfc[nm, v2j[jk]])["diff"],
                "kinase_own_mrna_auroc": two_group_stats(rlfc[pm, v2j[jk]], rlfc[nm, v2j[jk]])["auroc"],
                "stat1_own_mrna_log2fc": st_stat1_m["diff"],
                "ifn_alpha_ssgsea_diff": st_ifna["diff"],
                "ifn_alpha_ssgsea_auroc": st_ifna["auroc"],
                "f0_parent_protein_kinase_activity_diff": round(float(diffs_f0[ki]), 4) if math.isfinite(diffs_f0[ki]) else np.nan,
                "f0_parent_protein_kinase_activity_rank_of_349": int(ranks_f0[ki]) if math.isfinite(ranks_f0[ki]) else -1,
                "f0_parent_protein_kinase_activity_auroc": two_group_stats(f0k[pm, ki], f0k[nm, ki])["auroc"],
                "partial_r_pred_vs_disease_adj_target_pathway_mrna": partial_corr(y_dis_pair, pk[idx_pair, ki], np.column_stack([rlfc[idx_pair, v2j[jk]], sk_m[idx_pair, ki], b["ssgsea"]["IFN_Combined"][idx_pair]]), rank_transform=False)[0],
                "partial_p_pred_vs_disease_adj_target_pathway_mrna": partial_corr(y_dis_pair, pk[idx_pair, ki], np.column_stack([rlfc[idx_pair, v2j[jk]], sk_m[idx_pair, ki], b["ssgsea"]["IFN_Combined"][idx_pair]]), rank_transform=False)[1],
                "partial_r_pred_vs_disease_adj_f0": partial_corr(y_dis_pair, pk[idx_pair, ki], f0k[idx_pair, ki], rank_transform=False)[0],
                "partial_p_pred_vs_disease_adj_f0": partial_corr(y_dis_pair, pk[idx_pair, ki], f0k[idx_pair, ki], rank_transform=False)[1],
                "ifn_gamma_ssgsea_diff": st_ifng["diff"],
                "ifn_gamma_ssgsea_auroc": st_ifng["auroc"],
            })
        print(f"  [{cid_k}] (n={int(pm.sum())} vs {int(nm.sum())}): " + " | ".join(jak_str))

        for slbl, svec in b["key_sites_pred"].items():
            st_s = two_group_stats(svec[pm], svec[nm])
            par_m_vec = b["key_sites_par_mrna"][slbl]
            st_pm = two_group_stats(par_m_vec[pm], par_m_vec[nm])
            f0_svec = b["key_sites_f0"][slbl] if ("key_sites_f0" in b and slbl in b["key_sites_f0"]) else None
            st_sf0 = two_group_stats(f0_svec[pm], f0_svec[nm]) if f0_svec is not None else {"diff": np.nan, "auroc": np.nan, "mw_p": np.nan}
            pr_sm, pp_sm = partial_corr(y_dis_pair, svec[idx_pair], par_m_vec[idx_pair], rank_transform=False)
            pr_sf0, pp_sf0 = partial_corr(y_dis_pair, svec[idx_pair], f0_svec[idx_pair], rank_transform=False) if f0_svec is not None else (np.nan, np.nan)
            site_summary_rows.append({
                "contrast_id": cid_k,
                "contrast_en": lbl_en,
                "phosphosite": slbl,
                "n_disease": int(pm.sum()),
                "n_control": int(nm.sum()),
                "pred_phospho_diff": st_s["diff"],
                "pred_phospho_auroc": st_s["auroc"],
                "pred_phospho_mw_p": st_s["mw_p"],
                "f0_parent_protein_diff": st_sf0["diff"],
                "f0_parent_protein_auroc": st_sf0["auroc"],
                "parent_gene_mrna_log2fc": st_pm["diff"],
                "parent_gene_mrna_auroc": st_pm["auroc"],
                "partial_r_pred_vs_disease_adj_parent_mrna": pr_sm,
                "partial_p_pred_vs_disease_adj_parent_mrna": pp_sm,
                "partial_r_pred_vs_disease_adj_f0": pr_sf0,
                "partial_p_pred_vs_disease_adj_f0": pp_sf0,
            })

    pd.DataFrame(full_rank_rows).to_csv(TBL_DIR / "TABLE1A_ALL_KINASE_ACTIVITY_RANKINGS.tsv", sep="\t", index=False)
    pd.DataFrame(jak_summary_rows).to_csv(TBL_DIR / "TABLE1B_JAK_STAT_SIDE_BY_SIDE_CONTROLS.tsv", sep="\t", index=False)
    pd.DataFrame(site_summary_rows).to_csv(TBL_DIR / "TABLE1C_CANONICAL_PHOSPHOSITES_SUMMARY.tsv", sep="\t", index=False)

    # Also print paired patient skin biopsies in GSE275871 (SCAR patient 3: 3848-RG-2 Affected vs 3848-RG-1 Unaffected!)
    s275 = b275["samples"]
    print("\n=== 1B. PAIRED AFFECTED vs UNAFFECTED SKIN BIOPSIES IN GSE275871 (SCAR Patient 3 SJS) ===")
    for comp in ["Keratinocytes", "Keratinocytes_AllEpith", "T_NK", "Myeloid"]:
        ia = s275.index[(s275["project_id"] == "3848-RG-2") & (s275["cell_compartment"] == comp)].tolist()
        iu = s275.index[(s275["project_id"] == "3848-RG-1") & (s275["cell_compartment"] == comp)].tolist()
        if ia and iu:
            ja, ju = ia[0], iu[0]
            dpk = b275["pred_kin_act"][ja] - b275["pred_kin_act"][ju]
            fin = np.isfinite(dpk)
            rks = np.full(len(dpk), np.nan)
            rks[fin] = stats.rankdata(-dpk[fin], method="min")
            print(f"  Pt3 Paired {comp:22s}: JAK1={dpk[k2i['JAK1']]:+.2f}(rk {int(rks[k2i['JAK1']])}) | JAK2={dpk[k2i['JAK2']]:+.2f}(rk {int(rks[k2i['JAK2']])}) | "
                  f"TYK2={dpk[k2i['TYK2']]:+.2f}(rk {int(rks[k2i['TYK2']])}) | STAT3:Y705={b275['key_sites_pred']['STAT3:Y705'][ja]-b275['key_sites_pred']['STAT3:Y705'][ju]:+.2f} | "
                  f"STAT1:S727={b275['key_sites_pred']['STAT1:S727'][ja]-b275['key_sites_pred']['STAT1:S727'][ju]:+.2f}")

    # =========================================================================
    # PILLAR 1C: DISEASE SEVERITY GRADIENT (Healthy < MPE < SJS < SJS/TEN < TEN)
    # =========================================================================
    sev_series = [
        ("GSE297863_Bulk_Skin_Healthy_MPE_TEN", "GSE297863 ", b297, b297["samples"]["is_severity_gradient_arm"].to_numpy()),
        ("GSE235512_Keratinocytes_Healthy_MPE_SJS_TEN", "GSE235512 ", b235, ((b235["samples"]["cell_compartment"] == "Keratinocytes") & b235["samples"]["is_severity_gradient_arm"]).to_numpy()),
        ("GSE235512_TNK_Healthy_MPE_SJS_TEN", "GSE235512  T/NK ", b235, ((b235["samples"]["cell_compartment"] == "T_NK") & b235["samples"]["is_severity_gradient_arm"]).to_numpy()),
        ("GSE235512_Myeloid_Healthy_MPE_SJS_TEN", "GSE235512 ", b235, ((b235["samples"]["cell_compartment"] == "Myeloid") & b235["samples"]["is_severity_gradient_arm"]).to_numpy()),
        ("GSE275871_Blister_TNK_Control_SJS_Overlap_TEN", "GSE275871  T/NK", b275, ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "T_NK") & b275["samples"]["is_gibson_primary_cohort"] & b275["samples"]["has_exact_bsa_severity"]).to_numpy()),
        ("GSE275871_Blister_Myeloid_Control_SJS_Overlap_TEN", "GSE275871 ", b275, ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "Myeloid") & b275["samples"]["is_gibson_primary_cohort"] & b275["samples"]["has_exact_bsa_severity"]).to_numpy()),
    ]

    sev_rows = []
    sev_sample_rows = []
    print("\n=== 2. SEVERITY GRADIENT SPEARMAN RHO (Healthy < MPE < SJS < TEN) ===")
    for sid_k, slbl_zh, b, smask in sev_series:
        sub_df = b["samples"].loc[smask].copy()
        sev_y = sub_df["severity_rank"].to_numpy(dtype=np.float64)
        jak_comp_pred = np.nanmean(b["pred_kin_act"][smask][:, [k2i["JAK1"], k2i["JAK2"], k2i["TYK2"]]], axis=1)
        jak_comp_f0 = np.nanmean(b["f0_kin_act"][smask][:, [k2i["JAK1"], k2i["JAK2"], k2i["TYK2"]]], axis=1)
        jak_comp_subm = np.nanmean(b["sub_mrna_kin_act"][smask][:, [k2i["JAK1"], k2i["JAK2"], k2i["TYK2"]]], axis=1)
        jak_comp_mrna = np.nanmean(b["rna_lfc"][smask][:, [b["v2j"]["JAK1"], b["v2j"]["JAK2"], b["v2j"]["TYK2"]]], axis=1)
        stat1_mrna = b["rna_lfc"][smask, b["v2j"]["STAT1"]]
        ifn_ssg = b["ssgsea"]["IFN_Combined"][smask]
        p_stat3_y705 = b["key_sites_pred"]["STAT3:Y705"][smask]
        p_stat1_s727 = b["key_sites_pred"]["STAT1:S727"][smask]
        ksea_dsh_sev = compute_ksea_z(b["Dsh33"][smask], kinases_349, kin_sc_arr, min_sites=3)
        jak_comp_dsh = np.nanmean(ksea_dsh_sev[:, [k2i["JAK1"], k2i["JAK2"], k2i["TYK2"]]], axis=1)
        p_stat5b_y699 = b["key_sites_pred"]["STAT5B:Y699"][smask]
        m_stat5b = b["key_sites_par_mrna"]["STAT5B:Y699"][smask]
        p_stat2_t800 = b["key_sites_pred"]["STAT2:T800"][smask]
        m_stat2 = b["key_sites_par_mrna"]["STAT2:T800"][smask]
        p_ripk1_s320 = b["key_sites_pred"]["RIPK1:S320"][smask]
        m_ripk1 = b["key_sites_par_mrna"]["RIPK1:S320"][smask]
        p_tbk1_s172 = b["key_sites_pred"]["TBK1:S172"][smask]
        m_tbk1 = b["key_sites_par_mrna"]["TBK1:S172"][smask]
        p_map3k7_t187 = b["key_sites_pred"]["MAP3K7:T187"][smask]
        m_map3k7 = b["key_sites_par_mrna"]["MAP3K7:T187"][smask]
        p_mlkl_s358 = b["key_sites_pred"]["MLKL:S358"][smask]
        m_mlkl = b["key_sites_par_mrna"]["MLKL:S358"][smask]

        metrics_to_eval = [
            ("Predicted kinase activity: JAK1/JAK2/TYK2 composite", "Predicted kinase activity", jak_comp_pred),
            ("RNA-predicted parent protein (F0) KSEA: JAK1/JAK2/TYK2 composite", "RNA-predicted parent protein (F0) KSEA", jak_comp_f0),
            ("RNA-predicted parent protein (F0) KSEA: JAK1", "F0 KSEA (JAK1)", b["f0_kin_act"][smask, k2i["JAK1"]]),
            ("RNA-predicted parent protein (F0) KSEA: JAK2", "F0 KSEA (JAK2)", b["f0_kin_act"][smask, k2i["JAK2"]]),
            ("RNA-predicted parent protein (F0) KSEA: TYK2", "F0 KSEA (TYK2)", b["f0_kin_act"][smask, k2i["TYK2"]]),
            ("Phospho-stoichiometry KSEA: JAK1/JAK2/TYK2 composite", " KSEA", jak_comp_dsh),
            ("Predicted kinase activity: JAK1", "Predicted kinase activity (JAK1)", b["pred_kin_act"][smask, k2i["JAK1"]]),
            ("Predicted kinase activity: JAK2", "Predicted kinase activity (JAK2)", b["pred_kin_act"][smask, k2i["JAK2"]]),
            ("Predicted kinase activity: TYK2", "Predicted kinase activity (TYK2)", b["pred_kin_act"][smask, k2i["TYK2"]]),
            ("Predicted phosphorylation level: STAT3 Y705", "Predicted site phosphorylation (STAT3 Y705)", p_stat3_y705),
            ("Predicted phosphorylation level: STAT1 S727", "Predicted site phosphorylation (STAT1 S727)", p_stat1_s727),
            ("Predicted phosphorylation level: STAT5B Y699", "Predicted site phosphorylation (STAT5B Y699)", p_stat5b_y699),
            ("STAT5B own mRNA", "STAT5B  mRNA", m_stat5b),
            ("Predicted phosphorylation level: STAT2 T800", "Predicted site phosphorylation (STAT2 T800)", p_stat2_t800),
            ("STAT2 own mRNA", "STAT2  mRNA", m_stat2),
            ("Predicted phosphorylation level: RIPK1 S320", "Predicted site phosphorylation (RIPK1 S320)", p_ripk1_s320),
            ("RIPK1 own mRNA", "RIPK1  mRNA", m_ripk1),
            ("Predicted phosphorylation level: TBK1 S172", "Predicted site phosphorylation (TBK1 S172)", p_tbk1_s172),
            ("TBK1 own mRNA", "TBK1  mRNA", m_tbk1),
            ("Predicted phosphorylation level: MAP3K7 T187", "Predicted site phosphorylation (MAP3K7 T187)", p_map3k7_t187),
            ("MAP3K7 own mRNA", "MAP3K7  mRNA", m_map3k7),
            ("Predicted phosphorylation level: MLKL S358", "Predicted site phosphorylation (MLKL S358)", p_mlkl_s358),
            ("MLKL own mRNA", "MLKL  mRNA", m_mlkl),
            ("Substrate-gene mRNA kinase activity: JAK1/JAK2/TYK2", " mRNA  (JAK1/2/TYK2)", jak_comp_subm),
            ("Kinase own mRNA: JAK1/JAK2/TYK2 mean", " mRNA", jak_comp_mrna),
            ("STAT1 own mRNA", "STAT1  mRNA", stat1_mrna),
            ("Interferon gene-set score (ssGSEA)", " (ssGSEA)", ifn_ssg),
        ]
        cov_pw_mrna = np.column_stack([jak_comp_mrna, jak_comp_subm, ifn_ssg])
        for m_en, m_zh, vec in metrics_to_eval:
            ok = np.isfinite(vec)
            res_sp = stats.spearmanr(sev_y[ok], vec[ok])
            pr_m, pp_m = partial_corr(sev_y, vec, cov_pw_mrna, rank_transform=True)
            pr_f0, pp_f0 = partial_corr(sev_y, vec, jak_comp_f0, rank_transform=True)
            sev_rows.append({
                "severity_cohort": sid_k,
                "cohort_label_zh": slbl_zh,
                "n_samples": int(ok.sum()),
                "readout_en": m_en,
                "readout_zh": m_zh,
                "spearman_rho": round(float(res_sp.statistic), 4),
                "p_value": float(res_sp.pvalue),
                "partial_spearman_rho_adj_target_pathway_mrna": pr_m,
                "partial_spearman_p_adj_target_pathway_mrna": pp_m,
                "partial_spearman_rho_adj_f0": pr_f0,
                "partial_spearman_p_adj_f0": pp_f0,
            })
        r_jak = stats.spearmanr(sev_y, jak_comp_pred)
        r_mrna = stats.spearmanr(sev_y, jak_comp_mrna)
        r_sub = stats.spearmanr(sev_y, jak_comp_subm)
        print(f"  {sid_k:50s} (n={len(sev_y):2d}): Pred JAK1/2/TYK2 rho={r_jak.statistic:+.3f} (p={r_jak.pvalue:.3g}) | "
              f"Sub-mRNA KSEA rho={r_sub.statistic:+.3f} | JAK own mRNA rho={r_mrna.statistic:+.3f} | STAT3:Y705 rho={stats.spearmanr(sev_y, p_stat3_y705).statistic:+.3f}")

        for idx_local, (_, r_s) in enumerate(sub_df.iterrows()):
            sev_sample_rows.append({
                "severity_cohort": sid_k,
                "sample_id": r_s["sample_id"],
                "severity_rank": int(r_s["severity_rank"]),
                "group_label": str(r_s.get("clinical_group", r_s.get("severity_label", ""))),
                "pred_jak12tyk2_activity": round(float(jak_comp_pred[idx_local]), 4),
                "f0_jak12tyk2_activity": round(float(jak_comp_f0[idx_local]), 4) if np.isfinite(jak_comp_f0[idx_local]) else np.nan,
                "pred_jak1_activity": round(float(b["pred_kin_act"][smask, k2i["JAK1"]][idx_local]), 4),
                "pred_jak2_activity": round(float(b["pred_kin_act"][smask, k2i["JAK2"]][idx_local]), 4),
                "pred_tyk2_activity": round(float(b["pred_kin_act"][smask, k2i["TYK2"]][idx_local]), 4),
                "pred_jak12tyk2_stoich_ksea": round(float(jak_comp_dsh[idx_local]), 4),
                "pred_stat3_y705": round(float(p_stat3_y705[idx_local]), 4),
                "pred_stat1_s727": round(float(p_stat1_s727[idx_local]), 4),
                "pred_stat5b_y699": round(float(p_stat5b_y699[idx_local]), 4),
                "stat5b_own_mrna": round(float(m_stat5b[idx_local]), 4),
                "pred_ripk1_s320": round(float(p_ripk1_s320[idx_local]), 4),
                "ripk1_own_mrna": round(float(m_ripk1[idx_local]), 4),
                "pred_tbk1_s172": round(float(p_tbk1_s172[idx_local]), 4),
                "tbk1_own_mrna": round(float(m_tbk1[idx_local]), 4),
                "pred_mlkl_s358": round(float(p_mlkl_s358[idx_local]), 4),
                "mlkl_own_mrna": round(float(m_mlkl[idx_local]), 4),
                "sub_mrna_jak12tyk2_activity": round(float(jak_comp_subm[idx_local]), 4),
                "jak12tyk2_own_mrna": round(float(jak_comp_mrna[idx_local]), 4),
                "stat1_own_mrna": round(float(stat1_mrna[idx_local]), 4),
                "ifn_ssgsea": round(float(ifn_ssg[idx_local]), 4),
            })

    pd.DataFrame(sev_rows).to_csv(TBL_DIR / "TABLE2A_SEVERITY_GRADIENT_SPEARMAN.tsv", sep="\t", index=False)
    pd.DataFrame(sev_sample_rows).to_csv(TBL_DIR / "TABLE2B_SEVERITY_GRADIENT_PER_SAMPLE.tsv", sep="\t", index=False)

    # =========================================================================
    # PILLAR 2: THERAPY — VIRTUAL PHOSPHO CMAP vs TRANSCRIPTOMIC CMAP FOR JAKi
    # =========================================================================
    print("\n=== 3. THERAPY: VIRTUAL PHOSPHOPROTEOME CMAP vs TRANSCRIPTOMIC CMAP (JAK INHIBITOR PRIORITIZATION) ===")
    with h5py.File(CMAP_H5, "r") as hf:
        cmap_k422 = [x.decode() for x in hf["axes/kinases_422_hgnc"][:]]
        cmap_s33 = [x.decode() for x in hf["axes/site_keys_33101"][:]]
        cmap_v19 = [x.decode() for x in hf["axes/rna_vocab_19938"][:]]

        # sci-Plex3 188 drugs
        sp_names = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        sp_trt = [x.decode() for x in hf["sciplex3_188_drugs_k562/treatment"][:]]
        sp_targs = [x.decode() for x in hf["sciplex3_188_drugs_k562/targets_hgnc_all"][:]]
        sp_cls = [x.decode() for x in hf["sciplex3_188_drugs_k562/sciplex_target_class"][:]]
        sp_dY = hf["sciplex3_188_drugs_k562/delta_Y_total_33101"][:].astype(np.float32)
        sp_dDsh = hf["sciplex3_188_drugs_k562/delta_D_shared_33101"][:].astype(np.float32)
        sp_dKDIR = read_archive(hf, "sciplex3_188_drugs_k562/delta_K_direct")[:].astype(np.float32)
        sp_dEtr = read_archive(hf, "sciplex3_188_drugs_k562/delta_P_pathway")[:].astype(np.float32)
        sp_dRNA = hf["sciplex3_188_drugs_k562/delta_rna_fit_z_19938"][:].astype(np.float32)

        # Tahoe 379 unique drugs & 1,137 drug-doses
        tu_names = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        tu_targs = [x.decode() for x in hf["tahoe_379_drugs/targets_hgnc"][:]]
        tu_moa = [x.decode() for x in hf["tahoe_379_drugs/moa_fine"][:]]
        tu_dY = hf["tahoe_379_drugs/delta_Y_total_33101"][:].astype(np.float32)
        tu_dDsh = hf["tahoe_379_drugs/delta_D_shared_33101"][:].astype(np.float32)
        tu_dKDIR = read_archive(hf, "tahoe_379_drugs/delta_K_direct")[:].astype(np.float32)
        tu_dEtr = read_archive(hf, "tahoe_379_drugs/delta_P_pathway")[:].astype(np.float32)
        tu_dRNA = hf["tahoe_379_drugs/delta_rna_fit_z_19938"][:].astype(np.float32)

        td_sig = [x.decode() for x in hf["tahoe_1137_drug_doses/signature_id"][:]]
        td_names = [x.decode() for x in hf["tahoe_1137_drug_doses/drug_name"][:]]
        td_conc = hf["tahoe_1137_drug_doses/conc_uM"][:].astype(np.float32)
        td_targs = [x.decode() for x in hf["tahoe_1137_drug_doses/targets_hgnc"][:]]
        td_moa = [x.decode() for x in hf["tahoe_1137_drug_doses/moa_fine"][:]]
        td_dY = hf["tahoe_1137_drug_doses/delta_Y_total_33101"][:].astype(np.float32)
        td_dDsh = hf["tahoe_1137_drug_doses/delta_D_shared_33101"][:].astype(np.float32)
        td_dKDIR = read_archive(hf, "tahoe_1137_drug_doses/delta_K_direct")[:].astype(np.float32)
        td_dEtr = read_archive(hf, "tahoe_1137_drug_doses/delta_P_pathway")[:].astype(np.float32)
        td_dRNA = hf["tahoe_1137_drug_doses/delta_rna_fit_z_19938"][:].astype(np.float32)

    assert cmap_s33 == b275["sc_keys"], "33,101 site axis mismatch"
    assert cmap_v19 == b275["vocab"], "19,938 RNA vocab mismatch"

    # Compute exact KSEA kinase activity deltas on the 33,101-site virtual phosphoproteome for all drugs AND for TEN keratinocytes!
    kins_sc = sorted([k for k, cols in kin_sc_arr.items() if len(cols) >= 2])
    sp_dKin = compute_ksea_z(sp_dY, kins_sc, kin_sc_arr, min_sites=2)
    tu_dKin = compute_ksea_z(tu_dY, kins_sc, kin_sc_arr, min_sites=2)
    td_dKin = compute_ksea_z(td_dY, kins_sc, kin_sc_arr, min_sites=2)

    # Build TEN disease dysregulation signatures across keratinocytes, bulk skin, and blister myeloid leukocytes
    pm_275_kc = ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Keratinocytes") & (b275["samples"]["comparison_group"] == "SJS_TEN_Skin")).to_numpy()
    nm_275_kc = ((b275["samples"]["tissue_type"] == "Skin biopsy") & (b275["samples"]["cell_compartment"] == "Keratinocytes") & (b275["samples"]["comparison_group"] == "Control_Skin")).to_numpy()
    pm_235_kc = ((b235["samples"]["cell_compartment"] == "Keratinocytes") & (b235["samples"]["clinical_group"].isin(["TEN", "SJS"]))).to_numpy()
    nm_235_kc = ((b235["samples"]["cell_compartment"] == "Keratinocytes") & (b235["samples"]["clinical_group"] == "Healthy_Skin")).to_numpy()
    pm_297 = (b297["samples"]["clinical_group"] == "TEN").to_numpy()
    nm_297 = (b297["samples"]["clinical_group"] == "Healthy_Skin").to_numpy()
    pm_275_bm = ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "Myeloid") & (b275["samples"]["is_gibson_primary_cohort"]) & (b275["samples"]["comparison_group"] == "SJSTEN_Blister")).to_numpy()
    nm_275_bm = ((b275["samples"]["tissue_type"] == "Blister fluid") & (b275["samples"]["cell_compartment"] == "Myeloid") & (b275["samples"]["comparison_group"] == "Control_Blister")).to_numpy()

    def build_kc_query(key_mat: str) -> Dict[str, np.ndarray]:
        d_275 = np.nanmean(read_archive(b275, key_mat)[pm_275_kc], axis=0) - np.nanmean(read_archive(b275, key_mat)[nm_275_kc], axis=0)
        d_235 = np.nanmean(read_archive(b235, key_mat)[pm_235_kc], axis=0) - np.nanmean(read_archive(b235, key_mat)[nm_235_kc], axis=0)
        d_297 = np.nanmean(read_archive(b297, key_mat)[pm_297], axis=0) - np.nanmean(read_archive(b297, key_mat)[nm_297], axis=0)
        d_bm = np.nanmean(read_archive(b275, key_mat)[pm_275_bm], axis=0) - np.nanmean(read_archive(b275, key_mat)[nm_275_bm], axis=0)
        return {
            "Keratinocytes_Consensus": 0.5 * (d_275 + d_235),
            "GSE275871_Keratinocytes": d_275,
            "GSE235512_Keratinocytes": d_235,
            "GSE297863_Bulk_Skin": d_297,
            "GSE275871_Blister_Myeloid": d_bm,
        }

    q_Y33 = build_kc_query("Y33")
    q_F033 = build_kc_query("F033")
    q_Dsh33 = build_kc_query("Dsh33")
    q_Etr = build_kc_query("Etr")
    q_KDIR = build_kc_query("KDIR")
    q_RNA = build_kc_query("fit_z")
    q_Kin33 = {k: compute_ksea_z(v[None, :], kins_sc, kin_sc_arr, min_sites=2)[0] for k, v in q_Y33.items()}

    # Define strict objective JAK inhibitor ground-truth labels (all JAK1/2/3/TYK2-annotated compounds + clinical selective JAKi)
    jak_genes = {"JAK1", "JAK2", "JAK3", "TYK2"}
    y_sp_jaki = np.array([any(g in jak_genes for g in t.split(";")) for t in sp_targs], dtype=int)
    clin_jaki_kw = ("ruxolitinib", "baricitinib", "tofacitinib", "filgotinib", "fedratinib", "momelotinib", "upadacitinib", "abrocitinib")
    y_sp_clin_jaki = np.array([any(kw in nm.lower() for kw in clin_jaki_kw) for nm in sp_names], dtype=int)
    y_tu_jaki = np.array([any(g in jak_genes for g in t.split(";")) for t in tu_targs], dtype=int)
    y_td_jaki = np.array([any(g in jak_genes for g in t.split(";")) for t in td_targs], dtype=int)

    print(f"  JAK1/2/3/TYK2 direct inhibitors: sci-Plex3 all={int(y_sp_jaki.sum())}/{len(y_sp_jaki)} (clinical selective={int(y_sp_clin_jaki.sum())}) | "
          f"Tahoe unique drugs={int(y_tu_jaki.sum())}/{len(y_tu_jaki)} | Tahoe drug-doses={int(y_td_jaki.sum())}/{len(y_td_jaki)}")

    cmap_bench_rows = []
    drug_rank_tables = {}

    for lib_name, d_names, d_targs, d_cls, y_jak, lib_Kin, lib_Y, lib_Dsh, lib_Etr, lib_KDIR, lib_RNA in [
        ("sciPlex3_188_Drugs", sp_names, sp_targs, sp_cls, y_sp_jaki, sp_dKin, sp_dY, sp_dDsh, sp_dEtr, sp_dKDIR, sp_dRNA),
        ("sciPlex3_188_Clinical_Selective_JAKi", sp_names, sp_targs, sp_cls, y_sp_clin_jaki, sp_dKin, sp_dY, sp_dDsh, sp_dEtr, sp_dKDIR, sp_dRNA),
        ("Tahoe_379_Unique_Drugs", tu_names, tu_targs, tu_moa, y_tu_jaki, tu_dKin, tu_dY, tu_dDsh, tu_dEtr, tu_dKDIR, tu_dRNA),
        ("Tahoe_1137_Drug_Doses", td_sig, td_targs, td_moa, y_td_jaki, td_dKin, td_dY, td_dDsh, td_dEtr, td_dKDIR, td_dRNA),
    ]:
        for q_tag in ["Keratinocytes_Consensus", "GSE275871_Keratinocytes", "GSE235512_Keratinocytes", "GSE297863_Bulk_Skin", "GSE275871_Blister_Myeloid"]:
            lib_F0 = lib_Y - lib_Dsh
            s_y_colz = colz_reversal_scores(q_Y33[q_tag], lib_Y)
            s_y_raw = rawcos_reversal_scores(q_Y33[q_tag], lib_Y)
            s_f0_colz = colz_reversal_scores(q_F033[q_tag], lib_F0)
            s_f0_zca = zca_reversal_scores(q_F033[q_tag], lib_F0, reg=0.10)
            s_dsh_colz = colz_reversal_scores(q_Dsh33[q_tag], lib_Dsh)
            s_kin_zca = zca_reversal_scores(q_Kin33[q_tag], lib_Kin, reg=0.10)
            s_kin_colz = colz_reversal_scores(q_Kin33[q_tag], lib_Kin)
            s_y_zca = zca_reversal_scores(q_Y33[q_tag], lib_Y, reg=0.10)
            s_etr_zca = zca_reversal_scores(q_Etr[q_tag], lib_Etr, reg=0.10)
            s_rna_colz = colz_reversal_scores(q_RNA[q_tag], lib_RNA)
            s_rna_raw = rawcos_reversal_scores(q_RNA[q_tag], lib_RNA)
            s_rna_zca = zca_reversal_scores(q_RNA[q_tag], lib_RNA, reg=0.10)

            for meth_en, meth_zh, sc_vec in [
                ("Virtual Phospho CMap (Predicted phosphorylation 33,101-site reversal, ColZ)", "Predicted site phosphorylation CMap", s_y_colz),
                ("Virtual Phospho CMap (Predicted phosphorylation 33,101-site reversal, RawCos)", "Predicted site phosphorylation CMap", s_y_raw),
                ("Virtual Phospho CMap (Phospho-stoichiometry 33,101-site reversal, ColZ)", " CMap", s_dsh_colz),
                ("Virtual Phospho CMap (Predicted kinase activity reversal, ColZ)", "Predicted kinase activity CMap", s_kin_colz),
                ("Virtual Phospho CMap (Predicted kinase activity reversal, ZCA)", "Predicted kinase activity CMap (v2)", s_kin_zca),
                ("Virtual Phospho CMap (Predicted phosphorylation 33,101-site reversal, ZCA)", "Predicted site phosphorylation CMap", s_y_zca),
                ("RNA-Predicted Parent Protein F0 CMap (33,101-site reversal, ColZ)", "F0 Parent Protein CMap", s_f0_colz),
                ("RNA-Predicted Parent Protein F0 CMap (33,101-site reversal, ZCA)", "F0 Parent Protein CMap", s_f0_zca),
                ("Transcriptomic CMap Control (RNA change reversal, ColZ)", " CMap ", s_rna_colz),
                ("Transcriptomic CMap Control (RNA change reversal, RawCos)", " CMap ", s_rna_raw),
                ("Transcriptomic CMap Control (RNA change reversal, ZCA)", " CMap ", s_rna_zca),
            ]:
                auc_v = float(roc_auc_score(y_jak, sc_vec))
                _, p_mw = stats.mannwhitneyu(sc_vec[y_jak == 1], sc_vec[y_jak == 0], alternative="two-sided")
                rks = stats.rankdata(-sc_vec, method="min")
                best_rk = int(np.min(rks[y_jak == 1]))
                med_rk = float(np.median(rks[y_jak == 1]))
                top10_jaki = int(np.sum((rks <= 10) & (y_jak == 1)))
                top20_jaki = int(np.sum((rks <= 20) & (y_jak == 1)))
                cmap_bench_rows.append({
                    "drug_library": lib_name,
                    "query_signature": q_tag,
                    "method_en": meth_en,
                    "method_zh": meth_zh,
                    "n_jaki": int(y_jak.sum()),
                    "n_total_drugs": int(len(y_jak)),
                    "jaki_auroc": round(auc_v, 4),
                    "mannwhitney_p": float(p_mw),
                    "best_jaki_rank": best_rk,
                    "median_jaki_rank": round(med_rk, 1),
                    "n_jaki_in_top10": top10_jaki,
                    "n_jaki_in_top20": top20_jaki,
                })
                if q_tag in ("Keratinocytes_Consensus", "GSE297863_Bulk_Skin", "GSE275871_Blister_Myeloid") and ("ColZ" in meth_en):
                    print(f"  [{lib_name:36s} | {q_tag:25s}] {meth_en:74s}: AUROC={auc_v:.4f} (p={p_mw:.3g}, best={best_rk}, med={med_rk:.1f})")

            if q_tag == "Keratinocytes_Consensus" and lib_name != "sciPlex3_188_Clinical_Selective_JAKi":
                s_skin_y_colz = colz_reversal_scores(q_Y33["GSE297863_Bulk_Skin"], lib_Y)
                s_skin_rna_colz = colz_reversal_scores(q_RNA["GSE297863_Bulk_Skin"], lib_RNA)
                rk_y_colz = stats.rankdata(-s_y_colz, method="min")
                rk_rna_colz = stats.rankdata(-s_rna_colz, method="min")
                rk_phos = stats.rankdata(-s_kin_zca, method="min")
                rk_y33 = stats.rankdata(-s_y_zca, method="min")
                rk_etr = stats.rankdata(-s_etr_zca, method="min")
                rk_rna = stats.rankdata(-s_rna_zca, method="min")
                extra_cols = {}
                if lib_name == "sciPlex3_188_Drugs":
                    s_bm_dsh = colz_reversal_scores(q_Dsh33["GSE275871_Blister_Myeloid"], lib_Dsh)
                    s_bm_rna = colz_reversal_scores(q_RNA["GSE275871_Blister_Myeloid"], lib_RNA)
                    extra_cols = {
                        "is_clinical_selective_jaki": y_sp_clin_jaki,
                        "blister_myeloid_stoich_colz_score": np.round(s_bm_dsh, 5),
                        "blister_myeloid_stoich_colz_rank": stats.rankdata(-s_bm_dsh, method="min").astype(int),
                        "blister_myeloid_rna_colz_score": np.round(s_bm_rna, 5),
                        "blister_myeloid_rna_colz_rank": stats.rankdata(-s_bm_rna, method="min").astype(int),
                    }
                df_dr = pd.DataFrame({
                    "drug_library": lib_name,
                    "drug_name": d_names,
                    "targets_hgnc": d_targs,
                    "moa_or_class": d_cls,
                    "is_jak_inhibitor": y_jak,
                    "pred_phosphosite_colz_reversal_score": np.round(s_y_colz, 5),
                    "pred_phosphosite_colz_reversal_rank": rk_y_colz.astype(int),
                    "rna_colz_reversal_score": np.round(s_rna_colz, 5),
                    "rna_colz_reversal_rank": rk_rna_colz.astype(int),
                    "bulk_skin_phosphosite_colz_score": np.round(s_skin_y_colz, 5),
                    "bulk_skin_rna_colz_score": np.round(s_skin_rna_colz, 5),
                    "pred_kinase_reversal_score": np.round(s_kin_zca, 5),
                    "pred_kinase_reversal_rank": rk_phos.astype(int),
                    "pred_phosphosite_reversal_score": np.round(s_y_zca, 5),
                    "pred_phosphosite_reversal_rank": rk_y33.astype(int),
                    "pred_kinase_catalog_reversal_score": np.round(s_etr_zca, 5),
                    "pred_kinase_catalog_reversal_rank": rk_etr.astype(int),
                    "rna_cmap_reversal_score": np.round(s_rna_zca, 5),
                    "rna_cmap_reversal_rank": rk_rna.astype(int),
                    **extra_cols,
                }).sort_values("pred_phosphosite_colz_reversal_rank")
                drug_rank_tables[lib_name] = df_dr
                df_dr.to_csv(TBL_DIR / f"TABLE3B_DRUG_RANKING_{lib_name}.tsv", sep="\t", index=False)

    pd.DataFrame(cmap_bench_rows).to_csv(TBL_DIR / "TABLE3A_CMAP_JAKI_AUROC_SUMMARY.tsv", sep="\t", index=False)

    # =========================================================================
    # PILLAR 3: ICI-INDUCED SJS/TEN CONTROL (GSE273720 & GSE297863 ircAE: TNF vs JAK)
    # =========================================================================
    print("\n=== 4. ICI-INDUCED SJS/TEN CONTROL (GSE273720 & GSE297863: TNF PATHWAY vs JAK/STAT) ===")
    s273 = b273["samples"]
    tnf_kinases = ["RIPK1", "RIPK3", "MAP3K7", "IKBKB", "CHUK"]
    jak_kinases = ["JAK1", "JAK2", "TYK2"]

    ici_rows = []
    # Compare ICI-SJS/TEN vs Drug-SJS/TEN and vs Controls across Macrophages, Myeloid, CD8_T, T_NK, plus GSE297863 ircAE vs TEN!
    ici_contrasts = [
        (
            "GSE273720_Blister_Macrophages_ICI_vs_Drug",
            "GSE273720 lesional macrophages (ICI-induced SJS/TEN vs. conventional drug SJS/TEN)",
            "GSE273720 Lesional Macrophages: ICI-SJS/TEN vs Drug-SJS/TEN",
            b273,
            ((s273["clinical_group"] == "ICI-SJS/TEN_lesional_BC") & (s273["cell_compartment"] == "Macrophages")).to_numpy(),
            ((s273["clinical_group"] == "Drug-SJS/TEN_lesional_BC") & (s273["cell_compartment"] == "Macrophages")).to_numpy(),
        ),
        (
            "GSE273720_Blister_Myeloid_ICI_vs_Drug",
            "GSE273720 lesional myeloid cells (ICI-induced SJS/TEN vs. conventional drug SJS/TEN)",
            "GSE273720 Lesional Myeloid: ICI-SJS/TEN vs Drug-SJS/TEN",
            b273,
            ((s273["clinical_group"] == "ICI-SJS/TEN_lesional_BC") & (s273["cell_compartment"] == "Myeloid")).to_numpy(),
            ((s273["clinical_group"] == "Drug-SJS/TEN_lesional_BC") & (s273["cell_compartment"] == "Myeloid")).to_numpy(),
        ),
        (
            "GSE273720_Blister_TNK_ICI_vs_Drug",
            "GSE273720 lesional T/NK cells (ICI-induced SJS/TEN vs. conventional drug SJS/TEN)",
            "GSE273720 Lesional T/NK: ICI-SJS/TEN vs Drug-SJS/TEN",
            b273,
            ((s273["clinical_group"] == "ICI-SJS/TEN_lesional_BC") & (s273["cell_compartment"] == "T_NK")).to_numpy(),
            ((s273["clinical_group"] == "Drug-SJS/TEN_lesional_BC") & (s273["cell_compartment"] == "T_NK")).to_numpy(),
        ),
        (
            "GSE273720_PBMC_Myeloid_ICI_Pre_vs_PostTNF",
            "GSE273720 myeloid cells (ICI-SJS/TEN pre-treatment vs. post-TNF blockade)",
            "GSE273720 PBMC Myeloid: ICI-SJS/TEN Pre vs Post-TNF Blockade",
            b273,
            ((s273["clinical_group"] == "ICI-SJS/TEN_PBMC") & (s273["cell_compartment"] == "Myeloid")).to_numpy(),
            ((s273["clinical_group"] == "Post_TNF_blockade_PBMC") & (s273["cell_compartment"] == "Myeloid")).to_numpy(),
        ),
        (
            "GSE273720_PBMC_Myeloid_ICI_vs_TolerantHD",
            "GSE273720 peripheral myeloid cells (ICI-SJS/TEN vs. ICI-tolerant/healthy control)",
            "GSE273720 PBMC Myeloid: ICI-SJS/TEN vs ICI-Tolerant/Healthy",
            b273,
            ((s273["clinical_group"] == "ICI-SJS/TEN_PBMC") & (s273["cell_compartment"] == "Myeloid")).to_numpy(),
            ((s273["clinical_group"].isin(["ICI-tolerant_PBMC", "HD_PBMC"])) & (s273["cell_compartment"] == "Myeloid")).to_numpy(),
        ),
        (
            "GSE297863_Skin_ICI_ircAE_vs_Conventional_TEN",
            "GSE297863 skin biopsy (ICI cutaneous irAE n=9 vs. conventional drug TEN n=3)",
            "GSE297863 Skin Biopsy: Anti-PD1/CTLA4 ircAE (n=9) vs Conventional TEN (n=3)",
            b297,
            b297["samples"]["clinical_group"].isin(["ICI_ircAE_PD1", "ICI_ircAE_CTLA4_PD1"]).to_numpy(),
            (b297["samples"]["clinical_group"] == "TEN").to_numpy(),
        ),
    ]

    for ic_id, ic_zh, ic_en, b, pm, nm in ici_contrasts:
        if int(pm.sum()) == 0 or int(nm.sum()) == 0:
            continue
        pk = b["pred_kin_act"]
        f0k = b["f0_kin_act"]
        tnf_comp = np.nanmean(pk[:, [k2i[k] for k in tnf_kinases]], axis=1)
        jak_comp = np.nanmean(pk[:, [k2i[k] for k in jak_kinases]], axis=1)
        skew_tnf_minus_jak = tnf_comp - jak_comp
        f0_skew = np.nanmean(f0k[:, [k2i[k] for k in tnf_kinases]], axis=1) - np.nanmean(f0k[:, [k2i[k] for k in jak_kinases]], axis=1)
        _idx_i = np.flatnonzero(pm | nm)
        _y_i = pm[_idx_i].astype(np.float64)
        _cov_i = np.column_stack([b["ssgsea"]["TNF-alpha Signaling via NF-kB"][_idx_i], b["ssgsea"]["IFN_Combined"][_idx_i]])
        pr_ici_m, pp_ici_m = partial_corr(_y_i, skew_tnf_minus_jak[_idx_i], _cov_i, rank_transform=False)
        pr_ici_f0, pp_ici_f0 = partial_corr(_y_i, skew_tnf_minus_jak[_idx_i], f0_skew[_idx_i], rank_transform=False)

        st_skew = two_group_stats(skew_tnf_minus_jak[pm], skew_tnf_minus_jak[nm])
        st_f0_skew = two_group_stats(f0_skew[pm], f0_skew[nm])
        st_tnf = two_group_stats(tnf_comp[pm], tnf_comp[nm])
        st_jak = two_group_stats(jak_comp[pm], jak_comp[nm])
        st_tnf_ssg = two_group_stats(b["ssgsea"]["TNF-alpha Signaling via NF-kB"][pm], b["ssgsea"]["TNF-alpha Signaling via NF-kB"][nm])

        per_k_diffs = {k: round(float(np.nanmean(pk[pm, k2i[k]]) - np.nanmean(pk[nm, k2i[k]])), 4) for k in tnf_kinases + jak_kinases}
        print(f"  [{ic_id}] (n={int(pm.sum())} vs {int(nm.sum())}): "
              f"Δ(TNF-JAK)={st_skew['diff']:+.3f} (AUROC={st_skew['auroc']:.3f}, p={st_skew['mw_p']:.3g}) | "
              f"ΔTNF_kin={st_tnf['diff']:+.3f} | ΔJAK_kin={st_jak['diff']:+.3f} | {per_k_diffs}")

        ici_rows.append({
            "contrast_id": ic_id,
            "contrast_zh": ic_zh,
            "contrast_en": ic_en,
            "n_group1": int(pm.sum()),
            "n_group2": int(nm.sum()),
            "tnf_minus_jak_skew_diff": st_skew["diff"],
            "tnf_minus_jak_skew_auroc": st_skew["auroc"],
            "tnf_minus_jak_skew_mw_p": st_skew["mw_p"],
            "tnf_pathway_kinases_diff": st_tnf["diff"],
            "tnf_pathway_kinases_auroc": st_tnf["auroc"],
            "jak_family_kinases_diff": st_jak["diff"],
            "jak_family_kinases_auroc": st_jak["auroc"],
            "tnf_nfkb_ssgsea_diff": st_tnf_ssg["diff"],
            "f0_tnf_minus_jak_skew_diff": st_f0_skew["diff"],
            "f0_tnf_minus_jak_skew_auroc": st_f0_skew["auroc"],
            "partial_r_skew_adj_pathway_mrna": pr_ici_m,
            "partial_p_skew_adj_pathway_mrna": pp_ici_m,
            "partial_r_skew_adj_f0": pr_ici_f0,
            "partial_p_skew_adj_f0": pp_ici_f0,
            "tnf_nfkb_ssgsea_auroc": st_tnf_ssg["auroc"],
            **{f"diff_{k}": per_k_diffs[k] for k in tnf_kinases + jak_kinases},
        })

    pd.DataFrame(ici_rows).to_csv(TBL_DIR / "TABLE4_ICI_SJSTEN_TNF_VS_JAK_CONTRAST.tsv", sep="\t", index=False)
    print(f"\n[Step 2 ALL ANALYSES COMPLETE in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
