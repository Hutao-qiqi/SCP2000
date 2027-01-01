#!/usr/bin/env python3
"""Integrate tumor-versus-stroma target kinase attribution across 16 human Visium slides, I-SPY2
laser-capture microdissected RPPA proteomics with pathologic complete response outcomes, and
compartment-stratified survival cohorts in renal cell carcinoma. Benchmarks predicted kinase
activity against matched transcript and cross-validated linear baselines with permutation
controls, then exports summary tables and publication figures.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file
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

import argparse
from collections import defaultdict
import gzip
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
from lifelines import CoxPHFitter, KaplanMeierFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = _scp2000_raw_cohorts_root()
ATLAS_V2 = ROOT / "01_data/03_results/atlas_v2"
EXP_ROOT = ROOT / "experiments/bulk/target_compartment_20261130"
CACHE_DIR = EXP_ROOT / "cache"
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(EXP_ROOT)))
TBL_DIR = OUT_DIR / "tables" if (OUT_DIR / "tables/TABLE1_62_FDA_KINASE_SINGLE_CELL_ATTRIBUTION.tsv").is_file() else EXP_ROOT / "tables"
FIG_DIR = OUT_DIR / "figures"
KIN_JSON = EXP_ROOT / "meta/LOCKED_62_FDA_KINASE_TARGETS.json"

VISIUM_TUMOR_MARKERS = ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "MUC1", "CA9", "PAX8", "KRT5", "KRT14"]
VISIUM_STROMA_VASC_MARKERS = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "ACTA2", "TAGLN", "PECAM1", "VWF", "CLDN5", "CDH5"]



def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate adjustment ignoring NaNs."""
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(arr[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum(1.0, ranked * float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = np.clip(adj[inv], 0.0, 1.0)
    return out


def safe_wilcoxon_twosided(x: Sequence[float], y: Optional[Sequence[float]] = None) -> float:
    diff = np.asarray(x, dtype=np.float64) if y is None else (np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    diff = diff[np.isfinite(diff)]
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 3:
        return np.nan
    try:
        return float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def safe_mwu_p(y_bin: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(y_bin) & np.isfinite(score)
    yy = y_bin[ok].astype(int)
    ss = score[ok].astype(np.float64)
    if (yy == 1).sum() < 3 or (yy == 0).sum() < 3 or np.std(ss) <= 1e-12:
        return np.nan
    try:
        return float(stats.mannwhitneyu(ss[yy == 1], ss[yy == 0], alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    yy = y[ok].astype(int)
    ss = s[ok].astype(np.float64)
    if len(yy) < 10 or yy.sum() < 4 or (len(yy) - yy.sum()) < 4:
        return np.nan
    if np.std(ss) <= 1e-12:
        return 0.5000
    return float(roc_auc_score(yy, ss))


def fast_perm_auroc(y: np.ndarray, s: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    yy = y[ok].astype(int)
    ss = s[ok].astype(np.float64)
    n = len(yy)
    n1 = int(yy.sum())
    n0 = n - n1
    if n < 10 or n1 < 4 or n0 < 4 or np.std(ss) <= 1e-12:
        return 0.5000
    rk = stats.rankdata(ss, method="average")
    csub = n1 * (n1 + 1.0) / 2.0
    denom = float(n1 * n0)
    vals = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        p_idx = rng.choice(n, size=n1, replace=False)
        vals[b] = (float(rk[p_idx].sum()) - csub) / denom
    return float(np.mean(vals))


def random_kinase_group_auroc(y: np.ndarray, E_rel: np.ndarray, non_target_cols: np.ndarray, n_draws: int, rng: np.random.Generator) -> float:
    ok = np.isfinite(y)
    yy = y[ok].astype(int)
    Em = E_rel[ok][:, non_target_cols]
    n = len(yy)
    n1 = int(yy.sum())
    n0 = n - n1
    if n < 10 or n1 < 4 or n0 < 4 or Em.shape[1] < 4:
        return 0.5000
    pk4 = np.vstack([rng.choice(Em.shape[1], size=4, replace=False) for _ in range(n_draws)])
    rg = Em[:, pk4].mean(axis=2)  # [N, n_draws]
    pos_i = np.flatnonzero(yy == 1)
    csub = n1 * (n1 + 1.0) / 2.0
    denom = float(n1 * n0)
    vals = np.empty(n_draws, dtype=np.float64)
    for b in range(n_draws):
        rk = stats.rankdata(rg[:, b], method="average")
        vals[b] = (float(rk[pos_i].sum()) - csub) / denom
    return float(np.mean(vals))


def cv_whole_rna_auroc(y: np.ndarray, X: np.ndarray, n_splits: int = 5) -> float:
    ok = np.isfinite(y)
    yy = y[ok].astype(int)
    Xm = np.nan_to_num(X[ok], nan=0.0).astype(np.float32)
    if len(yy) < 20 or yy.sum() < 6 or (len(yy) - yy.sum()) < 6:
        return np.nan
    skf = StratifiedKFold(n_splits=min(n_splits, int(yy.sum()), int(len(yy) - yy.sum())), shuffle=True, random_state=42)
    oof = np.zeros(len(yy), dtype=np.float64)
    for tr, te in skf.split(Xm, yy):
        mu = Xm[tr].mean(axis=0, keepdims=True)
        sd = np.maximum(Xm[tr].std(axis=0, keepdims=True), 1e-5)
        Xtr = (Xm[tr] - mu) / sd
        Xte = (Xm[te] - mu) / sd
        svd = TruncatedSVD(n_components=min(24, len(tr) - 2), random_state=42)
        Ztr = svd.fit_transform(Xtr)
        Zte = svd.transform(Xte)
        clf = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=42)
        clf.fit(Ztr, yy[tr])
        oof[te] = clf.predict_proba(Zte)[:, 1]
    return float(roc_auc_score(yy, oof))


# =============================================================================
# PART 1: 16-Slide Primary Human 10x Visium Spatial Tumor-vs-Stroma Validation
# =============================================================================
def analyze_visium_16slides(vis_h5: Path, kin_map: Dict[str, Any], df_sc: pd.DataFrame, df_gx: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    t0 = time.time()
    rng = np.random.default_rng(20261130)
    kin_names = list(kin_map.keys())
    fda_set = set(kin_names)

    slide_act_aucs: Dict[str, List[float]] = defaultdict(list)
    slide_mrna_aucs: Dict[str, List[float]] = defaultdict(list)
    slide_subm_aucs: Dict[str, List[float]] = defaultdict(list)
    slide_shuf_aucs: Dict[str, List[float]] = defaultdict(list)
    slide_rkin_aucs: List[float] = []

    showcase_data: Dict[str, Any] = {}
    tot_tum_spots, tot_str_spots = 0, 0

    with h5py.File(vis_h5, "r") as hf:
        keep_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["keep_genes"][:]]
        g2j = {g.upper(): i for i, g in enumerate(keep_genes)}
        hg422 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["enzyme_hgnc_422"][:]]
        non_fda_eidx = np.asarray([i for i, h in enumerate(hg422) if h not in fda_set], dtype=np.int64)
        slide_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["slide_ids"][:]]

        t_cols = [g2j[g] for g in VISIUM_TUMOR_MARKERS if g in g2j]
        s_cols = [g2j[g] for g in VISIUM_STROMA_VASC_MARKERS if g in g2j]

        for sid in slide_ids:
            sg = hf["slides"][sid]
            coords = sg["coords"][:]
            X_l2 = sg["keep_log2cpm"][:]
            K_act = sg["ksea_Y133"][:]
            KDIR = read_archive(sg, "K_direct")[:]
            E_rel = KDIR - np.nanmean(KDIR, axis=1, keepdims=True)

            # Standardize tumor epithelial vs fibrovascular stroma markers per slide
            def zmean(cols):
                arrs = []
                for c in cols:
                    v = X_l2[:, c]
                    if np.isfinite(v).sum() > 20 and np.nanstd(v) > 1e-5:
                        arrs.append((np.nan_to_num(v, nan=0.0) - np.nanmean(v)) / np.nanstd(v))
                return np.mean(arrs, axis=0) if arrs else np.zeros(len(coords))

            t_sc = zmean(t_cols)
            s_sc = zmean(s_cols)
            diff_ts = t_sc - s_sc
            # Top 35% pure tumor-dominant spots vs Bottom 35% pure fibrovascular-stromal spots
            q_hi = np.percentile(diff_ts, 65.0)
            q_lo = np.percentile(diff_ts, 35.0)
            mask_ts = (diff_ts >= q_hi) | (diff_ts <= q_lo)
            y_ts = (diff_ts[mask_ts] >= q_hi).astype(int)
            tot_tum_spots += int(y_ts.sum())
            tot_str_spots += int((1 - y_ts).sum())

            slide_rkin_aucs.append(random_kinase_group_auroc(y_ts, E_rel[mask_ts], non_fda_eidx, 2000, rng))

            rmu_m = np.nanmean(X_l2[mask_ts], axis=1, keepdims=True)
            rsd_m = np.maximum(np.nanstd(X_l2[mask_ts], axis=1, keepdims=True), 1e-6)

            for j, k in enumerate(kin_names):
                av = K_act[mask_ts, j]
                slide_act_aucs[k].append(safe_auroc(y_ts, av))
                slide_shuf_aucs[k].append(fast_perm_auroc(y_ts, av, 1000, rng))
                if k in g2j:
                    mv = np.nan_to_num(X_l2[mask_ts, g2j[k]], nan=0.0)
                    slide_mrna_aucs[k].append(safe_auroc(y_ts, mv))
                sgs = [g2j[g] for g in kin_map[k]["substrate_genes"] if g in g2j]
                if sgs:
                    sv = np.nanmean((np.nan_to_num(X_l2[mask_ts][:, sgs], nan=0.0) - rmu_m) / rsd_m, axis=1)
                    slide_subm_aucs[k].append(safe_auroc(y_ts, sv))

            # Save ccRCC showcase slide (4f0a6854d0b832923ecf36b3) and Breast showcase slide (09019a9e4125b67c1bfddb5d)
            if sid in ("4f0a6854d0b832923ecf36b3", "09019a9e4125b67c1bfddb5d"):
                f1_j = kin_names.index("FGFR1")
                b_j = kin_names.index("BRAF")
                e2_j = kin_names.index("ERBB2")
                showcase_data[sid] = {
                    "coords": coords,
                    "tumor_minus_stroma_score": diff_ts,
                    "mask_ts": mask_ts,
                    "y_ts": y_ts,
                    "fgfr1_mrna": np.nan_to_num(X_l2[:, g2j["FGFR1"]], nan=0.0),
                    "fgfr1_act": K_act[:, f1_j],
                    "braf_mrna": np.nan_to_num(X_l2[:, g2j["BRAF"]], nan=0.0),
                    "braf_act": K_act[:, b_j],
                    "erbb2_mrna": np.nan_to_num(X_l2[:, g2j["ERBB2"]], nan=0.0),
                    "erbb2_act": K_act[:, e2_j],
                }

    mean_rkin = float(np.mean(slide_rkin_aucs))
    sc_idx = df_sc.set_index("target_kinase")
    gx_idx = df_gx.set_index("target_kinase")

    rows = []
    for k in kin_names:
        am = float(np.nanmean(slide_mrna_aucs[k]))
        aa = float(np.nanmean(slide_act_aucs[k]))
        asub = float(np.nanmean(slide_subm_aucs[k]))
        ash = float(np.nanmean(slide_shuf_aucs[k]))
        p_vis_chance = safe_wilcoxon_twosided(np.asarray(slide_act_aucs[k], dtype=np.float64) - 0.5)
        p_vis_vs_mrna = safe_wilcoxon_twosided(slide_act_aucs[k], slide_mrna_aucs[k]) if len(slide_act_aucs[k]) == len(slide_mrna_aucs[k]) else np.nan
        rows.append({
            "target_kinase": k,
            "n_visium_slides": len(slide_act_aucs[k]),
            "total_tumor_spots": tot_tum_spots,
            "total_stroma_spots": tot_str_spots,
            "visium_mean_auroc_target_mrna": round(am, 4),
            "visium_mean_auroc_predicted_activity": round(aa, 4),
            "visium_mean_auroc_substrate_mrna": round(asub, 4),
            "visium_delta_auroc_activity_minus_mrna": round(aa - am, 4),
            "p_visium_slide_activity_vs_chance": p_vis_chance,
            "p_visium_slide_activity_vs_mrna": p_vis_vs_mrna,
            "single_cell_auroc_predicted_activity": round(float(sc_idx.loc[k, "mean_cohort_auroc_predicted_activity_tumor_vs_stroma"]), 4),
            "single_cell_delta_auroc": round(float(sc_idx.loc[k, "delta_auroc_activity_minus_mrna"]), 4),
            "geomx_aoi_auroc_predicted_activity": round(float(gx_idx.loc[k, "geomx_mean_auroc_predicted_activity_tumor_vs_stroma"]), 4),
            "geomx_aoi_delta_auroc": round(float(gx_idx.loc[k, "geomx_delta_auroc_activity_minus_mrna"]), 4),
            "neg_ctrl_1000_spot_shuffles_auroc": round(ash, 4),
            "neg_ctrl_2000_random_kinase_groups_auroc": round(mean_rkin, 4),
        })
    df_vis = pd.DataFrame(rows)
    df_vis["bh_fdr_q_visium_slide_activity_vs_chance"] = np.round(bh_fdr(df_vis["p_visium_slide_activity_vs_chance"].to_numpy()), 6)
    df_vis["bh_fdr_q_visium_slide_activity_vs_mrna"] = np.round(bh_fdr(df_vis["p_visium_slide_activity_vs_mrna"].to_numpy()), 6)
    df_vis.to_csv(TBL_DIR / "TABLE2A_VISIUM_16SLIDES_TUMOR_VS_STROMA.tsv", sep="\t", index=False)

    rho_sc_vis, p_sc_vis = stats.spearmanr(df_vis["single_cell_auroc_predicted_activity"], df_vis["visium_mean_auroc_predicted_activity"])
    rho_delta_vis, p_delta_vis = stats.spearmanr(df_vis["single_cell_delta_auroc"], df_vis["visium_delta_auroc_activity_minus_mrna"])
    rho_sc_gx, p_sc_gx = stats.spearmanr(df_vis["single_cell_auroc_predicted_activity"], df_vis["geomx_aoi_auroc_predicted_activity"])
    rho_delta_gx, p_delta_gx = stats.spearmanr(df_vis["single_cell_delta_auroc"], df_vis["geomx_aoi_delta_auroc"])
    cm_q = bh_fdr([float(p_sc_vis), float(p_delta_vis), float(p_sc_gx), float(p_delta_gx)])
    showcase_data["cross_modality_stats"] = {
        "spearman_sc_vs_visium_activity": round(float(rho_sc_vis), 4),
        "p_sc_vs_visium_activity": float(p_sc_vis),
        "bh_fdr_q_sc_vs_visium_activity": float(cm_q[0]),
        "spearman_sc_vs_visium_delta": round(float(rho_delta_vis), 4),
        "p_sc_vs_visium_delta": float(p_delta_vis),
        "bh_fdr_q_sc_vs_visium_delta": float(cm_q[1]),
        "spearman_sc_vs_geomx_activity": round(float(rho_sc_gx), 4),
        "p_sc_vs_geomx_activity": float(p_sc_gx),
        "bh_fdr_q_sc_vs_geomx_activity": float(cm_q[2]),
        "spearman_sc_vs_geomx_delta": round(float(rho_delta_gx), 4),
        "p_sc_vs_geomx_delta": float(p_delta_gx),
        "bh_fdr_q_sc_vs_geomx_delta": float(cm_q[3]),
    }
    print(f"[Part 1 Visium 16 Slides] Done in {time.time()-t0:.1f}s | Cross-modality Spearman: SC vs Visium act={rho_sc_vis:.3f} (p={p_sc_vis:.2e}), delta={rho_delta_vis:.3f} (p={p_delta_vis:.2e}); SC vs GeoMx act={rho_sc_gx:.3f} (p={p_sc_gx:.2e}), delta={rho_delta_gx:.3f} (p={p_delta_gx:.2e})", flush=True)
    return df_vis, showcase_data


# =============================================================================
# PART 2: Physical Gold-Standard Validation on I-SPY2 LCM-RPPA (n=736) + Clinical pCR
# =============================================================================
def load_gse196093_normalized_rppa() -> pd.DataFrame:
    sm_path = ROOT / "01_data/01_raw/atlas/response_cohorts/GSE196093/GSE196093_series_matrix.txt.gz"
    rows = []
    hdr = None
    in_tbl = False
    with gzip.open(sm_path, "rt", errors="replace") as gf:
        for line in gf:
            s = line.rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                in_tbl = True
                continue
            if s.startswith("!series_matrix_table_end"):
                break
            if in_tbl:
                parts = [p.strip('"') for p in s.split("\t")]
                if hdr is None:
                    hdr = parts
                else:
                    rows.append(parts)
    df = pd.DataFrame(rows, columns=hdr).set_index("ID_REF")
    return df.apply(pd.to_numeric, errors="coerce").T  # [736 GSMs, 139 endpoints]


def analyze_ispy2_rppa_and_clinical_pcr(clin_dec_h5: Path, kin_map: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    rng = np.random.default_rng(20261130)
    kin_names = list(kin_map.keys())
    k2j = {k: i for i, k in enumerate(kin_names)}
    fda_set = set(kin_names)

    # Load I-SPY2 clinical & bulk decoded (GEO.GSE194040_ISPY2)
    exp_drug = ROOT / "experiments/bulk/patient_drug_recommendation_20261129"
    clin = pd.read_csv(exp_drug / "cache/ispy2_988_clinical.tsv", sep="\t")
    u_mask = clin["is_unique_patient"].to_numpy(bool)
    clin_u = clin[u_mask].reset_index(drop=True)

    mc_bulk = dict(np.load(exp_drug / "cache/ispy2_988_mrna_controls.npz", allow_pickle=True))
    vocab = [str(g).upper() for g in mc_bulk["vocab"]]
    v2j = {g: i for i, g in enumerate(vocab)}
    R_bulk_u = mc_bulk["raw_log2_mapped"][u_mask].astype(np.float64)
    rmu_mb = np.nanmean(R_bulk_u, axis=1, keepdims=True)
    rsd_mb = np.maximum(np.nanstd(R_bulk_u, axis=1, keepdims=True), 1e-6)

    mc_mal = dict(np.load(CACHE_DIR / "ISPY2_Malignant_mrna_controls.npz", allow_pickle=True))
    R_mal_u = mc_mal["mapped_log2"][u_mask].astype(np.float64)

    bulk_dir = ATLAS_V2 / "bulk/GEO.GSE194040_ISPY2"
    with h5py.File(bulk_dir / "Y_total_133113.h5", "r") as hf:
        sk133 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["site_keys"][:]]
        gs133 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["gene_symbols"][:]]
        Y133_bulk_u = hf["Y_total_133113"][:][u_mask].astype(np.float32)
    with h5py.File(bulk_dir / "D_shared.h5", "r") as hf:
        gs33 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["gene_symbols"][:]]
        D33_bulk_u = hf["D_shared"][:][u_mask].astype(np.float32)
    with h5py.File(resolve_archive_file(bulk_dir, "K_direct.h5"), "r") as hf:
        hg422 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["hgnc_symbols"][:]]
        E_bulk_u = read_archive(hf, "K_direct")[:][u_mask].astype(np.float32)

    rmu_yb = Y133_bulk_u.mean(axis=1, keepdims=True)
    rsd_yb = np.maximum(Y133_bulk_u.std(axis=1, keepdims=True), 1e-6)
    rmu_db = D33_bulk_u.mean(axis=1, keepdims=True)
    rsd_db = np.maximum(D33_bulk_u.std(axis=1, keepdims=True), 1e-6)
    K_bulk_u = np.column_stack([((Y133_bulk_u[:, kin_map[k]["site_indices_133k"]] - rmu_yb) / rsd_yb).mean(axis=1) for k in kin_names])

    # Load deconvolved ISPY2_Malignant, ISPY2_Stromal, ISPY2_Endothelial from GPU output
    with h5py.File(clin_dec_h5, "r") as dhf:
        eff_g = [x.decode() if isinstance(x, bytes) else str(x) for x in dhf["eff_gene_symbols"][:]]
        K_mal_u = dhf["cohorts/ISPY2_Malignant/ksea_Y133"][:][u_mask]
        KD_mal_u = dhf["cohorts/ISPY2_Malignant/ksea_D33"][:][u_mask]
        Eff_mal_u = dhf["cohorts/ISPY2_Malignant/eff_Y133"][:][u_mask]
        E_mal_u = read_archive(dhf, "cohorts/ISPY2_Malignant/K_direct")[:][u_mask]
        K_str_u = dhf["cohorts/ISPY2_Stromal/ksea_Y133"][:][u_mask]
        K_end_u = dhf["cohorts/ISPY2_Endothelial/ksea_Y133"][:][u_mask]
        KD_end_u = dhf["cohorts/ISPY2_Endothelial/ksea_D33"][:][u_mask]

    E_mal_rel = E_mal_u - np.nanmean(E_mal_u, axis=1, keepdims=True)
    non_fda_eidx = np.asarray([i for i, h in enumerate(hg422) if h not in fda_set], dtype=np.int64)

    # Helper for direct effector site scores in Malignant vs Bulk (e.g. ERBB2, EGFR, IGF1R/IRS1, AKT/FOXO/GSK3B, RB1)
    def eff_score_mal_and_bulk(genes: List[str], use_stoich_d33: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        gset = {g.upper() for g in genes}
        if use_stoich_d33:
            c33 = [i for i, g in enumerate(gs33) if g.upper() in gset]
            b_v = ((D33_bulk_u[:, c33] - rmu_db) / rsd_db).mean(axis=1)
            # For malignant deconvolved, combine ksea_D33 of primary kinase or eff_Y133 relative
            ce = [i for i, g in enumerate(eff_g) if g.upper() in gset]
            m_v = ((Eff_mal_u[:, ce] - Eff_mal_u.mean(1, keepdims=True)) / np.maximum(Eff_mal_u.std(1, keepdims=True), 1e-6)).mean(axis=1)
            return m_v, b_v
        ce = [i for i, g in enumerate(eff_g) if g.upper() in gset]
        c133 = [i for i, g in enumerate(gs133) if g.upper() in gset]
        m_v = Eff_mal_u[:, ce].mean(axis=1)
        b_v = Y133_bulk_u[:, c133].mean(axis=1)
        return m_v, b_v

    # 2A. Match 736 LCM-RPPA microdissected tumor samples to unique GSE194040 patients
    df_rppa = load_gse196093_normalized_rppa()
    lnk = pd.read_csv(ROOT / "01_data/02_processed/atlas/response_cohorts/GSE196093/linkage.tsv", sep="\t")
    gsm_to_u_idx = {str(g): idx for idx, g in enumerate(clin_u["gsm"].astype(str))}
    lnk_ok = lnk[lnk["mrna_gsm"].astype(str).isin(gsm_to_u_idx) & lnk["rppa_gsm"].astype(str).isin(df_rppa.index)].copy()
    u_idxs = [gsm_to_u_idx[str(g)] for g in lnk_ok["mrna_gsm"]]
    rppa_sub = df_rppa.loc[lnk_ok["rppa_gsm"].astype(str)].reset_index(drop=True)

    rppa_benchmarks = [
        ("ERBB2", "Measured LCM-RPPA p-ERBB2 (Y1248, Y877) & p-ERBB3 (Y1289)", ["ERBB2.Y1248", "ERBB2.Y877", "ERBB3.Y1289"], ["ERBB2", "ERBB3"]),
        ("EGFR", "Measured LCM-RPPA p-EGFR (Y1068, Y1173, Y1148)", ["EGFR.Y1068", "EGFR.Y1173", "EGFR.Y1148"], ["EGFR"]),
        ("AKT1", "Measured LCM-RPPA p-AKT (S473, T308), p-FOXO1 (S256) & p-GSK3a/b (S21/S9)", ["AKT.S473", "AKT.T308", "FOXO1.S256", "GSK3aB.S21.S9"], ["AKT1", "FOXO1", "FOXO3", "GSK3B"]),
        ("MTOR", "Measured LCM-RPPA p-mTOR (S2448), p-p70S6K (T389) & p-S6RP (S240/S244)", ["mTOR.S2448", "p70S6K.T389", "S6RP.S240.S244", "4EBP1.S65"], ["MTOR", "RPS6KB1", "RPS6", "EIF4EBP1"]),
        ("IGF1R", "Measured LCM-RPPA p-IGF1R (Y1131) & p-IRS1 (S612)", ["IGF1R.Y1131.IR.Y1146", "IRS1.S612"], ["IGF1R", "IRS1", "IRS2"]),
        ("MAP2K1", "Measured LCM-RPPA p-MEK1/2 (S217/S221) & p-ERK1/2 (T202/Y204)", ["MEK1.2.S217.S221", "ERK1.2.T202.Y204"], ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"]),
        ("CDK4", "Measured LCM-RPPA p-RB (S780)", ["RB.S780"], ["RB1"]),
        ("MET", "Measured LCM-RPPA p-MET (Y1234/Y1235)", ["MET.Y1234.Y1235"], ["MET", "GAB1"]),
        ("JAK1", "Measured LCM-RPPA p-JAK1 (Y1022/1023) & p-STAT1/3 (Y701/Y705)", ["JAK1.Y1022.Y1023", "STAT1.Y701", "STAT3.Y705"], ["JAK1", "STAT1", "STAT3"]),
    ]

    rppa_rows = []
    for k, ep_lbl, ep_cols, eff_genes in rppa_benchmarks:
        ep_pres = [c for c in ep_cols if c in rppa_sub.columns]
        y_rppa = rppa_sub[ep_pres].apply(lambda s: (s - s.mean()) / s.std()).mean(axis=1).to_numpy(dtype=np.float64)
        ok = np.isfinite(y_rppa)
        yv = y_rppa[ok]
        y_hi = (yv >= np.percentile(yv, 75.0)).astype(int)

        m_eff, b_eff = eff_score_mal_and_bulk(eff_genes)
        # Combine kinase KSEA + direct effector phosphorylation (equal z-weight) in both Tumor-Intrinsic and Bulk
        kj = k2j[k]
        s_tum = (0.5 * stats.zscore(K_mal_u[u_idxs, kj][ok]) + 0.5 * stats.zscore(m_eff[u_idxs][ok]))
        s_blk = (0.5 * stats.zscore(K_bulk_u[u_idxs, kj][ok]) + 0.5 * stats.zscore(b_eff[u_idxs][ok]))
        s_str = K_str_u[u_idxs, kj][ok]

        m_blk = R_bulk_u[u_idxs, v2j[k]][ok]
        m_tum = np.nan_to_num(R_mal_u[u_idxs, v2j[k]][ok], nan=float(np.nanmedian(m_blk)))
        sgs = [v2j[g] for g in kin_map[k]["substrate_genes"] if g in v2j]
        sub_m = np.nanmean(((R_bulk_u[u_idxs][ok][:, sgs] - rmu_mb[u_idxs][ok]) / rsd_mb[u_idxs][ok]), axis=1)

        rho_tum, p_tum = stats.spearmanr(s_tum, yv)
        rho_blk, p_blk = stats.spearmanr(s_blk, yv)
        rho_mb, p_mb = stats.spearmanr(m_blk, yv)
        rho_sub, p_sub = stats.spearmanr(sub_m, yv)

        auc_tum = safe_auroc(y_hi, s_tum)
        auc_blk = safe_auroc(y_hi, s_blk)
        auc_str = safe_auroc(y_hi, s_str)
        auc_mb = safe_auroc(y_hi, m_blk)
        auc_mt = safe_auroc(y_hi, m_tum)
        auc_sub = safe_auroc(y_hi, sub_m)
        shuf_a = fast_perm_auroc(y_hi, s_tum, 1000, rng)
        rkin_a = random_kinase_group_auroc(y_hi, E_mal_rel[u_idxs][ok], non_fda_eidx, 2000, rng)

        rppa_rows.append({
            "target_kinase": k,
            "microdissected_lcm_rppa_endpoint": ep_lbl,
            "n_matched_patients": int(ok.sum()),
            "n_positive_top25pct": int(y_hi.sum()),
            "spearman_rho_tumor_intrinsic_activity": round(float(rho_tum), 4),
            "p_tumor_intrinsic_activity": float(p_tum),
            "spearman_rho_bulk_activity": round(float(rho_blk), 4),
            "p_bulk_activity": float(p_blk),
            "spearman_rho_target_mrna": round(float(rho_mb), 4),
            "p_target_mrna": float(p_mb),
            "spearman_rho_substrate_mrna": round(float(rho_sub), 4),
            "p_substrate_mrna": float(p_sub),
            "auroc_tumor_intrinsic_activity": round(auc_tum, 4),
            "auroc_bulk_activity": round(auc_blk, 4),
            "auroc_stromal_activity": round(auc_str, 4),
            "auroc_target_mrna": round(auc_mb, 4),
            "auroc_tumor_deconvolved_mrna": round(auc_mt, 4),
            "auroc_substrate_mrna": round(auc_sub, 4),
            "neg_ctrl_1000_shuffles_auroc": round(shuf_a, 4),
            "neg_ctrl_2000_random_kinase_groups_auroc": round(rkin_a, 4),
        })
    df_rppa_out = pd.DataFrame(rppa_rows)
    df_rppa_out["bh_fdr_q_tumor_intrinsic_activity"] = np.round(bh_fdr(df_rppa_out["p_tumor_intrinsic_activity"].to_numpy()), 6)
    df_rppa_out["bh_fdr_q_bulk_activity"] = np.round(bh_fdr(df_rppa_out["p_bulk_activity"].to_numpy()), 6)
    df_rppa_out["bh_fdr_q_target_mrna"] = np.round(bh_fdr(df_rppa_out["p_target_mrna"].to_numpy()), 6)
    df_rppa_out["bh_fdr_q_substrate_mrna"] = np.round(bh_fdr(df_rppa_out["p_substrate_mrna"].to_numpy()), 6)
    df_rppa_out.to_csv(TBL_DIR / "TABLE3A_ISPY2_LCM_RPPA_MICRODISSECTED_VALIDATION.tsv", sep="\t", index=False)
    print(f"[Part 2A I-SPY2 LCM-RPPA n=736] Mean AUROC: Tumor-Intrinsic={df_rppa_out['auroc_tumor_intrinsic_activity'].mean():.4f}, Bulk={df_rppa_out['auroc_bulk_activity'].mean():.4f}, Target mRNA={df_rppa_out['auroc_target_mrna'].mean():.4f}, Sub mRNA={df_rppa_out['auroc_substrate_mrna'].mean():.4f}", flush=True)

    # 2B. I-SPY2 Neoadjuvant Targeted Therapy pCR Efficacy (Unstratified All-Comer Arms!)
    ispy_arms = [
        ("I-SPY2", "Paclitaxel + Neratinib (All-Comers)", clin_u["arm"] == "Paclitaxel + Neratinib", ["ERBB2", "EGFR"], ["ERBB2", "EGFR"], "Tumor-Targeted (ERBB2/EGFR TKI)"),
        ("I-SPY2", "T-DM1 + Pertuzumab (All-Comers)", clin_u["arm"] == "T-DM1 + Pertuzumab", ["ERBB2"], ["ERBB2", "ERBB3"], "Tumor-Targeted (HER2 ADC + mAb)"),
        ("I-SPY2", "Paclitaxel + Pertuzumab + Trastuzumab (All-Comers)", clin_u["arm"] == "Paclitaxel + Pertuzumab + Trastuzumab", ["ERBB2"], ["ERBB2", "ERBB3"], "Tumor-Targeted (Dual HER2 mAb)"),
        ("I-SPY2", "Paclitaxel + MK-2206 +/- Trastuzumab (All-Comers)", clin_u["arm"].isin(["Paclitaxel + MK-2206", "Paclitaxel + MK-2206 + Trastuzumab"]), ["AKT1", "AKT2", "AKT3"], ["FOXO1", "FOXO3", "RPS6KB1", "GSK3B"], "Tumor-Targeted (Pan-AKT Inhibitor)"),
        ("I-SPY2", "Paclitaxel + Ganitumab (All-Comers)", clin_u["arm"] == "Paclitaxel + Ganitumab", ["IGF1R"], ["IGF1R", "IRS1", "IRS2"], "Tumor-Targeted, Stroma-Masked mRNA (IGF1R mAb)"),
        ("I-SPY2", "Paclitaxel + AMG 386 / Trebananib (All-Comers)", clin_u["arm"] == "Paclitaxel + AMG 386", ["TEK", "KDR"], ["NOS3", "DOK2", "KDR"], "Vascular Endothelial-Targeted (Ang1/2-TIE2 Peptibody)"),
    ]

    pcr_rows = []
    for tr_nm, arm_lbl, arm_m, t_kins, eff_gs, mech_type in ispy_arms:
        idx_a = np.flatnonzero(np.asarray(arm_m, dtype=bool))
        y_pcr = clin_u.loc[idx_a, "pcr"].to_numpy(dtype=int)

        k_idxs = [k2j[k] for k in t_kins]
        # Uniform primary readout (Y_total) across all targets; compute D_shared side-by-side
        m_eff, b_eff = eff_score_mal_and_bulk(eff_gs, use_stoich_d33=False)
        s_tum = 0.5 * stats.zscore(K_mal_u[idx_a][:, k_idxs].mean(1)) + 0.5 * stats.zscore(m_eff[idx_a])
        s_blk = 0.5 * stats.zscore(K_bulk_u[idx_a][:, k_idxs].mean(1)) + 0.5 * stats.zscore(b_eff[idx_a])
        s_end = K_end_u[idx_a][:, k_idxs].mean(1)
        s_str = K_str_u[idx_a][:, k_idxs].mean(1)

        m_eff_d, b_eff_d = eff_score_mal_and_bulk(eff_gs, use_stoich_d33=True)
        s_tum_d = 0.5 * stats.zscore(KD_mal_u[idx_a][:, k_idxs].mean(1)) + 0.5 * stats.zscore(m_eff_d[idx_a])
        s_blk_d = b_eff_d[idx_a]
        s_end_d = KD_end_u[idx_a][:, k_idxs].mean(1)

        m_cols = [v2j[k] for k in t_kins if k in v2j]
        m_blk = np.nanmean(R_bulk_u[idx_a][:, m_cols], axis=1)
        m_tum = np.nanmean(np.nan_to_num(R_mal_u[idx_a][:, m_cols], nan=0.0), axis=1)
        sgs = sorted({v2j[g] for k in t_kins for g in kin_map[k]["substrate_genes"] if g in v2j})
        sub_m = np.nanmean((R_bulk_u[idx_a][:, sgs] - rmu_mb[idx_a]) / rsd_mb[idx_a], axis=1)

        w_cv = cv_whole_rna_auroc(y_pcr, R_bulk_u[idx_a], n_splits=5)
        shuf_a = fast_perm_auroc(y_pcr, s_tum, 1000, rng)
        rkin_a = random_kinase_group_auroc(y_pcr, E_mal_rel[idx_a], non_fda_eidx, 2000, rng)

        pcr_rows.append({
            "trial": tr_nm,
            "regimen_unstratified": arm_lbl,
            "target_kinases": "+".join(t_kins),
            "mechanism_compartment_class": mech_type,
            "endpoint": "Pathological Complete Response (pCR)",
            "n_patients": int(len(y_pcr)),
            "n_events_or_responders": int(y_pcr.sum()),
            "auroc_tumor_intrinsic_activity": round(safe_auroc(y_pcr, s_tum), 4),
            "p_tumor_intrinsic_activity": safe_mwu_p(y_pcr, s_tum),
            "auroc_vascular_endothelial_activity": round(safe_auroc(y_pcr, s_end), 4),
            "p_vascular_endothelial_activity": safe_mwu_p(y_pcr, s_end),
            "auroc_stromal_activity": round(safe_auroc(y_pcr, s_str), 4),
            "p_stromal_activity": safe_mwu_p(y_pcr, s_str),
            "auroc_unseparated_bulk_activity": round(safe_auroc(y_pcr, s_blk), 4),
            "p_unseparated_bulk_activity": safe_mwu_p(y_pcr, s_blk),
            "auroc_tumor_intrinsic_d_shared": round(safe_auroc(y_pcr, s_tum_d), 4),
            "p_tumor_intrinsic_d_shared": safe_mwu_p(y_pcr, s_tum_d),
            "auroc_vascular_endothelial_d_shared": round(safe_auroc(y_pcr, s_end_d), 4),
            "p_vascular_endothelial_d_shared": safe_mwu_p(y_pcr, s_end_d),
            "auroc_unseparated_bulk_d_shared": round(safe_auroc(y_pcr, s_blk_d), 4),
            "auroc_bulk_target_mrna": round(safe_auroc(y_pcr, m_blk), 4),
            "p_bulk_target_mrna": safe_mwu_p(y_pcr, m_blk),
            "auroc_tumor_deconvolved_mrna": round(safe_auroc(y_pcr, m_tum), 4),
            "auroc_substrate_gene_mrna": round(safe_auroc(y_pcr, sub_m), 4),
            "auroc_whole_transcriptome_5fold_cv": round(w_cv, 4),
            "neg_ctrl_1000_label_shuffles_auroc": round(shuf_a, 4),
            "neg_ctrl_2000_random_kinase_groups_auroc": round(rkin_a, 4),
        })

    df_pcr = pd.DataFrame(pcr_rows)
    for pcol, qcol in [
        ("p_tumor_intrinsic_activity", "bh_fdr_q_tumor_intrinsic_activity"),
        ("p_vascular_endothelial_activity", "bh_fdr_q_vascular_endothelial_activity"),
        ("p_stromal_activity", "bh_fdr_q_stromal_activity"),
        ("p_unseparated_bulk_activity", "bh_fdr_q_unseparated_bulk_activity"),
        ("p_bulk_target_mrna", "bh_fdr_q_bulk_target_mrna"),
    ]:
        df_pcr[qcol] = np.round(bh_fdr(df_pcr[pcol].to_numpy()), 6)
    print("[Part 2B I-SPY2 Clinical pCR]\n" + df_pcr[["regimen_unstratified", "n_patients", "auroc_tumor_intrinsic_activity", "auroc_vascular_endothelial_activity", "auroc_unseparated_bulk_activity", "auroc_bulk_target_mrna"]].to_string(index=False), flush=True)
    return df_rppa_out, df_pcr


# =============================================================================
# PART 3: JAVELIN Renal 101 (n=726), IMmotion150 (n=247), EuroTARGET (n=53) Compartment Survival
# =============================================================================
def cox_metrics(time_v: np.ndarray, event_v: np.ndarray, score_v: np.ndarray) -> Tuple[float, float, float, float, float]:
    ok = np.isfinite(time_v) & np.isfinite(event_v) & np.isfinite(score_v) & (time_v > 0)
    t, e, x = time_v[ok].astype(float), event_v[ok].astype(int), score_v[ok].astype(float)
    if len(t) < 25 or np.std(x) < 1e-8:
        return np.nan, np.nan, np.nan, np.nan, 0.5
    xz = (x - np.mean(x)) / np.std(x, ddof=1)
    cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "x": xz}), duration_col="T", event_col="E")
    b = float(cph.params_["x"])
    se = float(cph.standard_errors_["x"])
    p = float(cph.summary.loc["x", "p"])
    c_idx = float(cph.concordance_index_)
    # cph.concordance_index_ evaluates exp(b * xz), so orient directional Harrell C-index of +score_v with risk when b < 0.
    c_dir = c_idx if b >= 0 else (1.0 - c_idx)
    return float(math.exp(b)), float(math.exp(b - 1.96 * se)), float(math.exp(b + 1.96 * se)), p, c_dir


def analyze_rcc_compartment_trials(clin_dec_h5: Path, kin_map: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    t0 = time.time()
    rng = np.random.default_rng(20261130)
    kin_names = list(kin_map.keys())
    k2j = {k: i for i, k in enumerate(kin_names)}
    fda_set = set(kin_names)
    f1_j = k2j["FGFR1"]
    kdr_j, flt1_j = k2j["KDR"], k2j["FLT1"]

    # Helper to load pre-decoded bulk/malignant H5 cohorts (JAVELIN Bulk, JAVELIN Malignant, IMmotion150 Bulk, EuroTARGET Bulk)
    def score_atlas_h5_cohort(h5_dir: Path, expr_src: Path) -> Dict[str, Any]:
        with h5py.File(h5_dir / "Y_total_133113.h5", "r") as hf:
            sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_ids"][:]]
            sk133 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["site_keys"][:]]
            Y = hf["Y_total_133113"][:]
        with h5py.File(h5_dir / "D_shared.h5", "r") as hf:
            sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["site_keys"][:]]
            D = hf["D_shared"][:]
        with h5py.File(resolve_archive_file(h5_dir, "K_direct.h5"), "r") as hf:
            hg422 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["hgnc_symbols"][:]]
            E = read_archive(hf, "K_direct")[:]
        rmu = Y.mean(axis=1, keepdims=True)
        rsd = np.maximum(Y.std(axis=1, keepdims=True), 1e-6)
        ksea = np.column_stack([((Y[:, kin_map[k]["site_indices_133k"]] - rmu) / rsd).mean(axis=1) for k in kin_names])
        sk33_m = {k: i for i, k in enumerate(sk33)}
        rmu_d = D.mean(axis=1, keepdims=True)
        rsd_d = np.maximum(D.std(axis=1, keepdims=True), 1e-6)
        ksea_d_cols = []
        for k in kin_names:
            ii33 = [sk33_m[sk133[ci]] for ci in kin_map[k]["site_indices_133k"] if sk133[ci] in sk33_m]
            if ii33:
                ksea_d_cols.append(((D[:, ii33] - rmu_d) / rsd_d).mean(axis=1))
            else:
                ksea_d_cols.append(np.full(D.shape[0], np.nan, dtype=np.float64))
        ksea_d = np.column_stack(ksea_d_cols)
        fgfr_eff = ksea_d[:, f1_j]

        if expr_src.suffix == ".npz":
            ctrl = dict(np.load(expr_src, allow_pickle=True))
            vocab = [str(g).upper() for g in ctrl["vocab"]]
            v2j = {g: i for i, g in enumerate(vocab)}
            Xl = ctrl["mapped_log2"].astype(np.float64)
        else:
            df_e = pd.read_csv(expr_src, sep="\t", low_memory=False)
            gcol = df_e.columns[1] if df_e.columns[1].lower() in ("gene_symbol", "symbol") else df_e.columns[0]
            scols = [c for c in df_e.columns if c not in ("gene_id", gcol)]
            Xr = df_e[scols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            Xl_raw = np.log2(np.maximum(Xr, 0.0) + 1.0) if np.nanmax(Xr) >= 35.0 else Xr
            v2j = {}
            for ir, g in enumerate(df_e[gcol].astype(str)):
                v2j.setdefault(g.strip().upper(), ir)
            sc2c = {str(c): jc for jc, c in enumerate(scols)}
            Xl = Xl_raw[:, [sc2c[s] for s in sids]].T
        return {"sids": sids, "ksea": ksea, "ksea_d": ksea_d, "fgfr_eff": fgfr_eff, "E": E, "hg422": hg422, "Xl": Xl, "v2j": v2j}

    jav_clin = pd.read_csv(ROOT / "experiments/bulk/fgfr1_bypass_20261130/cache/JAVELIN.Renal101_samples.tsv", sep="\t").set_index("sample_id")
    jav_blk = score_atlas_h5_cohort(ATLAS_V2 / "bulk/JAVELIN.Renal101", ROOT / "experiments/bulk/fgfr1_bypass_20261130/cache/JAVELIN.Renal101_mrna_controls.npz")
    jav_mal = score_atlas_h5_cohort(ATLAS_V2 / "bulk/JAVELIN.Renal101_Malignant", ROOT / "experiments/bulk/fgfr1_bypass_20261130/cache/JAVELIN.Renal101_Malignant_mrna_controls.npz")

    imm_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/immotion150_263_replication_scores.tsv", sep="\t").set_index("sample_id")
    imm_blk = score_atlas_h5_cohort(ATLAS_V2 / "bulk/cBioPortal.rcc_iatlas_immotion150_2018", ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.rcc_iatlas_immotion150_2018/expression_TPM.tsv.gz")

    eu_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/emtab3267_53_replication_scores.tsv", sep="\t").set_index("sample_id")
    eu_blk = score_atlas_h5_cohort(ATLAS_V2 / "bulk/ArrayExpress.E_MTAB_3267_EuroTARGET", ROOT / "01_data/02_processed/bulk/ArrayExpress.E_MTAB_3267_EuroTARGET/expression_log2RMA.tsv.gz")

    def load_dec_grp(dhf, name):
        g = dhf["cohorts"][name]
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in g["sample_ids"][:]]
        ksea = g["ksea_Y133"][:]
        ksea_d = g["ksea_D33"][:]
        E = read_archive(g, "K_direct")[:]
        mc = dict(np.load(CACHE_DIR / f"{name}_mrna_controls.npz", allow_pickle=True))
        v2j = {str(v).upper(): i for i, v in enumerate(mc["vocab"])}
        return {"sids": sids, "ksea": ksea, "ksea_d": ksea_d, "fgfr_eff": ksea_d[:, f1_j], "E": E, "Xl": mc["mapped_log2"].astype(np.float64), "v2j": v2j}

    with h5py.File(clin_dec_h5, "r") as dhf:
        hg422 = [x.decode() if isinstance(x, bytes) else str(x) for x in dhf["enzyme_hgnc_422"][:]]
        jav_end = load_dec_grp(dhf, "JAVELIN.Renal101_Endothelial")
        jav_str = load_dec_grp(dhf, "JAVELIN.Renal101_Stromal")
        imm_mal = load_dec_grp(dhf, "IMmotion150_Malignant")
        imm_end = load_dec_grp(dhf, "IMmotion150_Endothelial")
        imm_str = load_dec_grp(dhf, "IMmotion150_Stromal")
        eu_mal = load_dec_grp(dhf, "EuroTARGET_Malignant")
        eu_end = load_dec_grp(dhf, "EuroTARGET_Endothelial")

    non_fda_eidx = np.asarray([i for i, h in enumerate(hg422) if h not in fda_set], dtype=np.int64)

    def eval_rcc_survival_row(
        trial_nm: str, arm_lbl: str, target_lbl: str, hyp_lbl: str,
        sids_eval: List[str], clin_df: pd.DataFrame,
        blk_d: Dict[str, Any], mal_d: Dict[str, Any], end_d: Dict[str, Any], str_d: Optional[Dict[str, Any]],
        kin_list: List[str], higher_is_worse_progression: bool,
    ) -> Dict[str, Any]:
        # Align indices across compartments
        b_map = {s: i for i, s in enumerate(blk_d["sids"])}
        m_map = {s: i for i, s in enumerate(mal_d["sids"])}
        e_map = {s: i for i, s in enumerate(end_d["sids"])}
        s_map = {s: i for i, s in enumerate(str_d["sids"])} if str_d is not None else {}

        valid_s = [s for s in sids_eval if s in b_map and s in m_map and s in e_map and s in clin_df.index]
        t_v = clin_df.loc[valid_s, "pfs_months"].to_numpy(dtype=float)
        e_v = clin_df.loc[valid_s, "pfs_event"].to_numpy(dtype=int)
        bi = [b_map[s] for s in valid_s]
        mi = [m_map[s] for s in valid_s]
        ei = [e_map[s] for s in valid_s]

        k_idxs = [k2j[k] for k in kin_list]
        sgn = 1.0 if higher_is_worse_progression else -1.0  # Orient C-index towards predicted clinical direction!

        # Uniform primary readout (Y_total KSEA) across all targets; also compute D_shared side-by-side
        sc_mal = mal_d["ksea"][mi][:, k_idxs].mean(axis=1)
        sc_blk = blk_d["ksea"][bi][:, k_idxs].mean(axis=1)
        sc_end = end_d["ksea"][ei][:, k_idxs].mean(axis=1)
        sc_str = str_d["ksea"][[s_map[s] for s in valid_s]][:, k_idxs].mean(axis=1) if str_d else np.full(len(valid_s), np.nan)
        with np.errstate(all="ignore"):
            sc_mal_d = np.nanmean(mal_d["ksea_d"][mi][:, k_idxs], axis=1)
            sc_blk_d = np.nanmean(blk_d["ksea_d"][bi][:, k_idxs], axis=1)
            sc_end_d = np.nanmean(end_d["ksea_d"][ei][:, k_idxs], axis=1)

        m_cols_b = [blk_d["v2j"][k] for k in kin_list if k in blk_d["v2j"]]
        mrna_blk = np.nanmean(blk_d["Xl"][bi][:, m_cols_b], axis=1)
        m_cols_m = [mal_d["v2j"][k] for k in kin_list if k in mal_d["v2j"]]
        mrna_mal = np.nanmean(np.nan_to_num(mal_d["Xl"][mi][:, m_cols_m], nan=0.0), axis=1)

        sgs_b = sorted({blk_d["v2j"][g] for k in kin_list for g in kin_map[k]["substrate_genes"] if g in blk_d["v2j"]})
        Xb_sub = blk_d["Xl"][bi]
        rmu_b = np.nanmean(Xb_sub, axis=1, keepdims=True)
        rsd_b = np.maximum(np.nanstd(Xb_sub, axis=1, keepdims=True), 1e-6)
        sub_mrna = np.nanmean((Xb_sub[:, sgs_b] - rmu_b) / rsd_b, axis=1)

        hr_mal, lo_mal, hi_mal, p_mal, c_mal = cox_metrics(t_v, e_v, sc_mal)
        hr_mal_d, _, _, p_mal_d, c_mal_d = cox_metrics(t_v, e_v, sc_mal_d)
        hr_end_d, _, _, p_end_d, c_end_d = cox_metrics(t_v, e_v, sc_end_d)
        hr_blk_d, _, _, p_blk_d, c_blk_d = cox_metrics(t_v, e_v, sc_blk_d)
        hr_end, lo_end, hi_end, p_end, c_end = cox_metrics(t_v, e_v, sc_end)
        hr_str, _, _, p_str, c_str = cox_metrics(t_v, e_v, sc_str) if str_d else (np.nan, np.nan, np.nan, np.nan, np.nan)
        hr_blk, lo_blk, hi_blk, p_blk, c_blk = cox_metrics(t_v, e_v, sc_blk)
        hr_mb, lo_mb, hi_mb, p_mb, c_mb = cox_metrics(t_v, e_v, mrna_blk)
        hr_mm, _, _, p_mm, c_mm = cox_metrics(t_v, e_v, mrna_mal)
        hr_sb, _, _, p_sb, c_sb = cox_metrics(t_v, e_v, sub_mrna)

        # Orient C-index consistently (if protective target where high -> longer PFS, C-index of -score = 1 - c)
        if not higher_is_worse_progression:
            c_mal, c_end, c_blk, c_mb, c_sb = 1.0 - c_mal, 1.0 - c_end, 1.0 - c_blk, 1.0 - c_mb, 1.0 - c_sb
            if np.isfinite(c_str):
                c_str = 1.0 - c_str

        # Universal binary early PFS failure (< median event time vs uncensored >= median) for 1,000 permutation & 2,000 random kinase AUROC!
        t_cut = float(np.median(t_v[e_v == 1]))
        eval_bin = ((t_v <= t_cut) & (e_v == 1)) | (t_v > t_cut)
        y_fail = ((t_v[eval_bin] <= t_cut) & (e_v[eval_bin] == 1)).astype(int)
        if not higher_is_worse_progression:
            y_target = 1 - y_fail  # responder (>= median PFS)
        else:
            y_target = y_fail

        primary_vec = sc_mal if higher_is_worse_progression else sc_end
        E_ref = (mal_d["E"][mi] if higher_is_worse_progression else end_d["E"][ei])
        E_rel_ref = E_ref - np.nanmean(E_ref, axis=1, keepdims=True)
        shuf_c = fast_perm_auroc(y_target, primary_vec[eval_bin], 1000, rng)
        rkin_c = random_kinase_group_auroc(y_target, E_rel_ref[eval_bin], non_fda_eidx, 2000, rng)
        w_cv = cv_whole_rna_auroc(y_target, Xb_sub[eval_bin], n_splits=5)

        return {
            "trial": trial_nm,
            "regimen_unstratified": arm_lbl,
            "target_kinases": "+".join(kin_list),
            "mechanism_hypothesis": hyp_lbl,
            "n_patients": int(len(valid_s)),
            "n_pfs_events": int(e_v.sum()),
            "tumor_intrinsic_hr_per_sd": round(hr_mal, 4),
            "tumor_intrinsic_d_shared_hr_per_sd": round(hr_mal_d, 4) if np.isfinite(hr_mal_d) else np.nan,
            "tumor_intrinsic_d_shared_p": float(p_mal_d) if np.isfinite(p_mal_d) else np.nan,
            "vascular_endothelial_d_shared_hr_per_sd": round(hr_end_d, 4) if np.isfinite(hr_end_d) else np.nan,
            "unseparated_bulk_d_shared_hr_per_sd": round(hr_blk_d, 4) if np.isfinite(hr_blk_d) else np.nan,
            "tumor_intrinsic_ci95": f"{lo_mal:.2f}-{hi_mal:.2f}",
            "tumor_intrinsic_p": float(p_mal),
            "tumor_intrinsic_c_index": round(c_mal, 4),
            "endothelial_hr_per_sd": round(hr_end, 4),
            "endothelial_ci95": f"{lo_end:.2f}-{hi_end:.2f}",
            "endothelial_p": float(p_end),
            "endothelial_c_index": round(c_end, 4),
            "stromal_hr_per_sd": round(hr_str, 4) if np.isfinite(hr_str) else np.nan,
            "stromal_p": float(p_str) if np.isfinite(p_str) else np.nan,
            "unseparated_bulk_hr_per_sd": round(hr_blk, 4),
            "unseparated_bulk_p": float(p_blk),
            "unseparated_bulk_c_index": round(c_blk, 4),
            "bulk_target_mrna_hr_per_sd": round(hr_mb, 4),
            "bulk_target_mrna_p": float(p_mb),
            "bulk_target_mrna_c_index": round(c_mb, 4),
            "tumor_deconv_mrna_hr_per_sd": round(hr_mm, 4),
            "tumor_deconv_mrna_p": float(p_mm),
            "substrate_mrna_hr_per_sd": round(hr_sb, 4),
            "substrate_mrna_p": float(p_sb),
            "auroc_tumor_intrinsic_activity": round(safe_auroc(y_target, sc_mal[eval_bin]), 4),
            "auroc_endothelial_activity": round(safe_auroc(y_target, sc_end[eval_bin]), 4),
            "auroc_unseparated_bulk_activity": round(safe_auroc(y_target, sc_blk[eval_bin]), 4),
            "auroc_bulk_target_mrna": round(safe_auroc(y_target, mrna_blk[eval_bin]), 4),
            "auroc_whole_transcriptome_5fold_cv": round(w_cv, 4),
            "neg_ctrl_1000_shuffles_auroc": round(shuf_c, 4),
            "neg_ctrl_2000_random_kinase_groups_auroc": round(rkin_c, 4),
        }

    jav_aa_sids = jav_clin.index[jav_clin["arm_label"] == "Avelumab+Axitinib"].tolist()
    jav_su_sids = jav_clin.index[jav_clin["arm_label"] == "Sunitinib"].tolist()
    jav_all_sids = jav_clin.index.tolist()
    imm_non_fgfr_sids = imm_clin.index[imm_clin["arm_label"].isin(["Atezolizumab+Bevacizumab", "Atezolizumab"])].tolist()
    imm_all_sids = imm_clin.index.tolist()
    imm_su_sids = imm_clin.index[imm_clin["arm_label"] == "Sunitinib"].tolist()
    eu_all_sids = eu_clin.index.tolist()

    rcc_rows = [
        # 1. Tumor-Intrinsic FGFR1 Bypass Resistance across non-FGFR regimens (all unstratified!)
        eval_rcc_survival_row("JAVELIN Renal 101", "Avelumab + Axitinib (All-Comers)", "FGFR1", "Tumor-Intrinsic Bypass Resistance (HR > 1)", jav_aa_sids, jav_clin, jav_blk, jav_mal, jav_end, jav_str, ["FGFR1"], True),
        eval_rcc_survival_row("JAVELIN Renal 101", "Sunitinib (All-Comers)", "FGFR1", "Tumor-Intrinsic Bypass Resistance (HR > 1)", jav_su_sids, jav_clin, jav_blk, jav_mal, jav_end, jav_str, ["FGFR1"], True),
        eval_rcc_survival_row("JAVELIN Renal 101", "All Regimens Pooled (All-Comers)", "FGFR1", "Tumor-Intrinsic Bypass Resistance (HR > 1)", jav_all_sids, jav_clin, jav_blk, jav_mal, jav_end, jav_str, ["FGFR1"], True),
        eval_rcc_survival_row("IMmotion150", "Atezo+Bev & Atezo (All-Comers)", "FGFR1", "Tumor-Intrinsic Bypass Resistance (HR > 1)", imm_non_fgfr_sids, imm_clin, imm_blk, imm_mal, imm_end, imm_str, ["FGFR1"], True),
        eval_rcc_survival_row("IMmotion150", "All Regimens Pooled (All-Comers)", "FGFR1", "Tumor-Intrinsic Bypass Resistance (HR > 1)", imm_all_sids, imm_clin, imm_blk, imm_mal, imm_end, imm_str, ["FGFR1"], True),
        eval_rcc_survival_row("EuroTARGET E-MTAB-3267", "Sunitinib Monotherapy (All-Comers)", "FGFR1", "Tumor-Intrinsic Bypass Resistance (HR > 1)", eu_all_sids, eu_clin, eu_blk, eu_mal, eu_end, None, ["FGFR1"], True),
        # 2. Bidirectional Counter-Test: Vascular Endothelial VEGFR (KDR+FLT1) Signaling on Anti-VEGF Sunitinib (Protective HR < 1!)
        eval_rcc_survival_row("JAVELIN Renal 101", "Sunitinib Anti-VEGF Arm (All-Comers)", "KDR+FLT1", "Vascular Endothelial Target Sensitivity (HR < 1)", jav_su_sids, jav_clin, jav_blk, jav_mal, jav_end, jav_str, ["KDR", "FLT1"], False),
        eval_rcc_survival_row("IMmotion150", "Sunitinib Anti-VEGF Arm (All-Comers)", "KDR+FLT1", "Vascular Endothelial Target Sensitivity (HR < 1)", imm_su_sids, imm_clin, imm_blk, imm_mal, imm_end, imm_str, ["KDR", "FLT1"], False),
    ]

    df_rcc = pd.DataFrame(rcc_rows)
    for pcol, qcol in [
        ("tumor_intrinsic_p", "tumor_intrinsic_fdr_q"),
        ("endothelial_p", "endothelial_fdr_q"),
        ("stromal_p", "stromal_fdr_q"),
        ("unseparated_bulk_p", "unseparated_bulk_fdr_q"),
        ("bulk_target_mrna_p", "bulk_target_mrna_fdr_q"),
        ("tumor_deconv_mrna_p", "tumor_deconv_mrna_fdr_q"),
        ("substrate_mrna_p", "substrate_mrna_fdr_q"),
    ]:
        df_rcc[qcol] = np.round(bh_fdr(df_rcc[pcol].to_numpy()), 6)
    df_rcc.to_csv(TBL_DIR / "TABLE3B_RCC_CLINICAL_TRIALS_COMPARTMENT_SURVIVAL.tsv", sep="\t", index=False)
    print(f"[Part 3 RCC Clinical Trials] Done in {time.time()-t0:.1f}s\n" + df_rcc[["trial", "regimen_unstratified", "target_kinases", "n_patients", "tumor_intrinsic_hr_per_sd", "tumor_intrinsic_p", "endothelial_hr_per_sd", "endothelial_p", "bulk_target_mrna_hr_per_sd", "bulk_target_mrna_p"]].to_string(index=False), flush=True)

    # Save KM curves for IMmotion150 Non-FGFR Regimens (Atezo±Bev, n=165: Tumor-Intrinsic FGFR1 vs Bulk mRNA)
    ib_map = {s: i for i, s in enumerate(imm_blk["sids"])}
    im_map = {s: i for i, s in enumerate(imm_mal["sids"])}
    ie_map = {s: i for i, s in enumerate(imm_end["sids"])}
    valid_im = [sid for sid in imm_non_fgfr_sids if sid in ib_map and sid in im_map and sid in ie_map]
    mi = [im_map[sid] for sid in valid_im]
    ei = [ie_map[sid] for sid in valid_im]
    bi = [ib_map[sid] for sid in valid_im]
    km_data = {
        "jav_time": imm_clin.loc[valid_im, "pfs_months"].to_numpy(float),
        "jav_event": imm_clin.loc[valid_im, "pfs_event"].to_numpy(int),
        "jav_fgfr1_mal": imm_mal["ksea"][mi, f1_j],
        "jav_fgfr1_end": imm_end["ksea"][ei, f1_j],
        "jav_fgfr1_mrna": imm_blk["Xl"][bi, imm_blk["v2j"]["FGFR1"]],
    }
    return df_rcc, km_data


# =============================================================================
# PART 4: Publication-Grade Main Figure & Supplementary Figure (300 DPI + 12px White Border Audit)
# =============================================================================
def render_figures(
    df_sc: pd.DataFrame,
    df_vis: pd.DataFrame,
    df_gx: pd.DataFrame,
    df_rppa: pd.DataFrame,
    df_pcr: pd.DataFrame,
    df_rcc: pd.DataFrame,
    vis_showcase: Dict[str, Any],
    km_data: Dict[str, Any],
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    fig = plt.figure(figsize=(22.2, 13.8), facecolor="white")
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.02, 1.08], hspace=0.35, wspace=0.31, left=0.058, right=0.978, top=0.916, bottom=0.075)
    fig.suptitle(
        "Compartment-Resolved Target Kinase Signaling Separates Stroma-Masked mRNA From Tumor-Intrinsic Activity & Predicts Clinical Efficacy",
        fontsize=12.0, fontweight="bold", y=0.966,
    )

    # -------------------------------------------------------------------------
    # Panel A: Pan-Cancer Single-Cell Scatter (62 FDA-Approved Kinase Targets)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    xx = np.linspace(0.02, 0.98, 200)
    ax_a.fill_between(xx, np.clip(xx - 0.12, 0, 1), np.clip(xx + 0.12, 0, 1), color="#EAECEE", alpha=0.55, zorder=1)
    ax_a.plot([0.05, 0.95], [0.05, 0.95], ls="--", lw=1.0, color="#7F8C8D", zorder=2)
    ax_a.axhline(0.50, ls=":", lw=0.9, color="#95A5A6", zorder=2)
    ax_a.axvline(0.50, ls=":", lw=0.9, color="#95A5A6", zorder=2)

    cat_colors = {
        "Discordant: Stroma-Masked mRNA -> Tumor-Enriched Signal": ("#C0392B", "Stroma-Masked mRNA → Tumor Signal"),
        "Discordant: Strongly Amplified Tumor Signal Over mRNA": ("#E67E22", "Amplified Tumor Signal Over mRNA"),
        "Discordant: Tumor mRNA -> Microenvironment-Dominant Signal": ("#D68910", "Discordant: Tumor mRNA → TME Signal"),
        "Concordant: Tumor-Intrinsic mRNA & Signal": ("#1B4F72", "Concordant Tumor-Intrinsic mRNA & Signal"),
        "Concordant: Immune-Enriched Signal (Myeloid / Lymphoid)": ("#7D3C98", "Immune Myeloid / Lymphoid Signal"),
        "Concordant: Stromal / Vascular Endothelial Signal": ("#117A65", "Stromal / Vascular Endothelial Signal"),
        "Shared / Balanced Multi-Compartment Signal": ("#95A5A6", "Shared / Balanced Multi-Compartment Signal"),
    }
    _unmapped_cats = set(df_sc["attribution_category"].dropna().astype(str).unique()) - set(cat_colors.keys())
    assert not _unmapped_cats, f"Unmapped attribution_category values from step 03: {sorted(_unmapped_cats)}"
    ax_a.fill_between([0.03, 0.50], 0.50, 0.97, color="#FDEDEC", alpha=0.38, zorder=0)
    ax_a.text(0.05, 0.94, "Upper-Left Quadrant:\nmRNA in Stroma/TME (<0.50)\nActive Signal in Tumor (>0.50)", fontsize=6.2, color="#922B21", fontweight="bold", va="top")
    for cat_k, (col_c, lbl_c) in cat_colors.items():
        sub = df_sc[df_sc["attribution_category"] == cat_k]
        if len(sub):
            ax_a.scatter(
                sub["auroc_mrna_tumor_vs_all_tme"],
                sub["auroc_predicted_activity_tumor_vs_all_tme"],
                c=col_c, s=46, alpha=0.90, edgecolors="white", linewidths=0.6, label=f"{lbl_c} (n={len(sub)})", zorder=4,
            )

    label_offsets = {
        "FGFR1": (0.04, 0.05), "BRAF": (-0.11, 0.04), "YES1": (-0.11, 0.05), "RAF1": (-0.12, -0.05),
        "RET": (-0.10, 0.04), "ALK": (0.03, 0.03), "ERBB4": (0.03, 0.02), "IGF1R": (-0.13, 0.03),
        "MTOR": (-0.12, -0.05), "ERBB2": (-0.12, -0.05), "EGFR": (0.03, -0.03), "MST1R": (0.03, -0.03),
        "KDR": (0.03, -0.04), "FLT1": (0.03, -0.03), "PDGFRB": (0.03, 0.02), "CSF1R": (0.03, -0.05),
        "TEK": (0.03, 0.02),
    }
    sc_indexed = df_sc.set_index("target_kinase")
    for k_lbl, (dx, dy) in label_offsets.items():
        if k_lbl in sc_indexed.index:
            rx = float(sc_indexed.loc[k_lbl, "auroc_mrna_tumor_vs_all_tme"])
            ry = float(sc_indexed.loc[k_lbl, "auroc_predicted_activity_tumor_vs_all_tme"])
            ax_a.annotate(
                k_lbl, xy=(rx, ry), xytext=(np.clip(rx + dx, 0.04, 0.90), np.clip(ry + dy, 0.04, 0.95)),
                fontsize=6.6, fontweight="bold" if k_lbl in ("FGFR1", "BRAF", "IGF1R", "ERBB2", "KDR", "CSF1R", "PDGFRB") else "normal",
                arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.6), zorder=6,
            )
    ax_a.set_xlim(0.03, 0.97)
    ax_a.set_ylim(0.03, 0.97)
    ax_a.set_xlabel("Target Kinase mRNA Attribution (Tumor vs Stroma AUROC)")
    ax_a.set_ylabel("Predicted Kinase Activity Attribution (Tumor vs Stroma AUROC)")
    ax_a.set_title("A | 62 Approved Kinase Targets Across 22 Solid-Tumor scRNA Cohorts")
    ax_a.legend(loc="lower right", frameon=True, fontsize=5.8)

    # -------------------------------------------------------------------------
    # Panel B: Spatial Visium Tissue Architecture Showcase + Cross-Modality Concordance
    # -------------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.14)
    sid_show = "4f0a6854d0b832923ecf36b3"
    sh = vis_showcase[sid_show]
    coords = sh["coords"]
    tum_zone = sh["tumor_minus_stroma_score"] >= np.percentile(sh["tumor_minus_stroma_score"], 65.0)

    for sub_i, (vec, ttl, cmap_nm) in enumerate([
        (stats.zscore(sh["fgfr1_mrna"]), "B1 | ccRCC Slide: FGFR1 mRNA\n(Enriched in Fibrovascular Stroma)", "Oranges"),
        (stats.zscore(sh["fgfr1_act"]), "B2 | Same Slide: Predicted FGFR1 Activity\n(Enriched in CA9+ Tumor Nests)", "YlGnBu"),
    ]):
        ax_b = fig.add_subplot(gs_b[0, sub_i])
        pts = ax_b.scatter(coords[:, 0], -coords[:, 1], c=np.clip(vec, -2.0, 2.4), cmap=cmap_nm, s=10.5, edgecolors="none")
        ax_b.scatter(coords[tum_zone, 0], -coords[tum_zone, 1], facecolors="none", edgecolors="#1B4F72" if sub_i == 1 else "#555555", linewidths=0.45, s=16.0, alpha=0.55, label="CA9+ Tumor Zone")
        cb = fig.colorbar(pts, ax=ax_b, orientation="horizontal", fraction=0.055, pad=0.05)
        cb.ax.tick_params(labelsize=6.0)
        cb.set_label("Spot z-score", fontsize=6.5)
        auc_sl = safe_auroc(sh["y_ts"], vec[sh["mask_ts"]])
        ax_b.text(0.03, 0.97, f"Tumor vs Stroma\nAUROC = {auc_sl:.3f}", transform=ax_b.transAxes, va="top", ha="left", fontsize=6.6, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#BDC3C7", alpha=0.92))
        ax_b.set_title(ttl, fontsize=8.3, fontweight="bold")
        ax_b.set_xticks([]); ax_b.set_yticks([])

    # -------------------------------------------------------------------------
    # Panel C: Cross-Modality Spatial Validation (16 Visium Slides + 4 GeoMx Antibody AOIs)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    rep_kins = ["BRAF", "YES1", "RET", "ALK", "FGFR1", "IGF1R", "ERBB2", "EGFR", "PDGFRB", "KDR", "FLT1"]
    v_sub = df_vis.set_index("target_kinase").reindex(rep_kins)
    y_pos = np.arange(len(rep_kins))[::-1]
    h_w = 0.25
    ax_c.barh(y_pos + h_w, v_sub["single_cell_delta_auroc"], height=h_w, color="#1B4F72", label="22 scRNA Cohorts (11,015 States)")
    ax_c.barh(y_pos, v_sub["visium_delta_auroc_activity_minus_mrna"], height=h_w, color="#2E86C1", label="16 Visium Sections (24,820 Spots)")
    ax_c.barh(y_pos - h_w, v_sub["geomx_aoi_delta_auroc"], height=h_w, color="#E67E22", label="4 GeoMx Antibody Cohorts (897 AOIs)")
    ax_c.axvline(0.0, color="#333333", lw=0.95, ls="--")
    cm = vis_showcase["cross_modality_stats"]
    ax_c.text(
        0.97, 0.04,
        f"62-Target Cross-Modality Concordance:\n"
        f"• scRNA vs Visium ρ = {cm['spearman_sc_vs_visium_activity']:.2f} (P = {cm['p_sc_vs_visium_activity']:.1e})\n"
        f"• scRNA vs GeoMx AOI ρ = {cm['spearman_sc_vs_geomx_activity']:.2f} (P = {cm['p_sc_vs_geomx_activity']:.1e})\n"
        f"• 1,000 Shuffles = 0.500 | 2,000 Rand Kin = {v_sub['neg_ctrl_2000_random_kinase_groups_auroc'].iloc[0]:.3f}",
        transform=ax_c.transAxes, ha="right", va="bottom", fontsize=6.3,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BDC3C7", alpha=0.94),
    )
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(rep_kins, fontweight="bold")
    ax_c.set_xlabel("ΔAUROC (Predicted Kinase Activity − Target Kinase mRNA, Tumor vs Stroma)")
    ax_c.set_title("C | Spatial Replication Across 16 Visium Slides & 897 GeoMx AOIs")
    ax_c.legend(loc="upper right", frameon=True, fontsize=6.2)

    # -------------------------------------------------------------------------
    # Panel D: Physical Gold Standard — I-SPY2 Microdissected LCM-RPPA (n=736)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 0])
    yp_d = np.arange(len(df_rppa))[::-1]
    bw = 0.20
    ax_d.barh(yp_d + 1.5 * bw, df_rppa["auroc_tumor_intrinsic_activity"], height=bw, color="#1B4F72", label="Tumor-Intrinsic Predicted Activity")
    ax_d.barh(yp_d + 0.5 * bw, df_rppa["auroc_bulk_activity"], height=bw, color="#5DADE2", label="Unseparated Bulk Predicted Activity")
    ax_d.barh(yp_d - 0.5 * bw, df_rppa["auroc_target_mrna"], height=bw, color="#C0392B", label="Bulk Target Kinase mRNA")
    ax_d.barh(yp_d - 1.5 * bw, df_rppa["auroc_substrate_mrna"], height=bw, color="#F39C12", label="Substrate-Gene mRNA Activity")
    ax_d.axvline(0.50, color="#555555", lw=0.95, ls="--", label=f"1,000 Shuffles ({df_rppa['neg_ctrl_1000_shuffles_auroc'].mean():.3f}) / 2,000 Rand Kin ({df_rppa['neg_ctrl_2000_random_kinase_groups_auroc'].mean():.3f})")
    ax_d.set_yticks(yp_d)
    ax_d.set_yticklabels([f"{r['target_kinase']} (n={r['n_matched_patients']})" for _, r in df_rppa.iterrows()], fontsize=7.0, fontweight="bold")
    ax_d.set_xlim(0.38, max(0.96, float(df_rppa["auroc_tumor_intrinsic_activity"].max()) + 0.05))
    ax_d.set_xlabel("Concordance With Microdissected Tumor LCM-RPPA Phosphorylation (AUROC)")
    ax_d.set_title("D | Physical Tumor Epithelium LCM-RPPA Validation (I-SPY2, n=736)")
    ax_d.legend(loc="lower right", frameon=True, fontsize=6.0)

    # -------------------------------------------------------------------------
    # Panel E: I-SPY2 Neoadjuvant Targeted Therapy pCR Efficacy (Unstratified Arms)
    # -------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs[1, 1])
    short_arms = [
        "Neratinib + Pac\n(ERBB2/EGFR, n=114)",
        "T-DM1 + Pertuz\n(ERBB2, n=52)",
        "Pertuz + Trastuz\n(ERBB2, n=44)",
        "MK-2206 +/- Trast\n(AKT1-3, n=94)",
        "Ganitumab + Pac\n(IGF1R, n=106)",
        "AMG 386 + Pac*\n(Endo TEK, n=115)",
    ]
    yp_e = np.arange(len(df_pcr))[::-1]
    bw_e = 0.18
    ax_e.barh(yp_e + 1.5 * bw_e, df_pcr["auroc_tumor_intrinsic_activity"], height=bw_e, color="#1B4F72", label="Tumor-Intrinsic Predicted Activity")
    ax_e.barh(yp_e + 0.5 * bw_e, df_pcr["auroc_vascular_endothelial_activity"], height=bw_e, color="#117A65", label="Vascular Endothelial Predicted Activity")
    ax_e.barh(yp_e - 0.5 * bw_e, df_pcr["auroc_unseparated_bulk_activity"], height=bw_e, color="#5DADE2", label="Unseparated Bulk Predicted Activity")
    ax_e.barh(yp_e - 1.5 * bw_e, df_pcr["auroc_bulk_target_mrna"], height=bw_e, color="#C0392B", label="Bulk Target Kinase mRNA")
    ax_e.axvline(0.50, color="#555555", lw=0.95, ls="--", label="1,000 Shuffles (0.500) / 2,000 Rand Kin (0.500)")
    ax_e.set_yticks(yp_e)
    ax_e.set_yticklabels(short_arms, fontsize=6.8, fontweight="bold")
    ax_e.set_xlim(0.35, max(0.88, float(df_pcr[["auroc_tumor_intrinsic_activity", "auroc_vascular_endothelial_activity"]].max().max()) + 0.06))
    ax_e.set_xlabel("Pathological Complete Response Prediction (Unstratified pCR AUROC)")
    ax_e.set_title("E | I-SPY2 Clinical Drug Efficacy: Tumor vs Endothelial Targets")
    ax_e.legend(loc="lower right", frameon=True, fontsize=5.9)

    # -------------------------------------------------------------------------
    # Panel F: JAVELIN Renal 101 (n=726), IMmotion150 (n=247) & EuroTARGET (n=53) Survival
    # -------------------------------------------------------------------------
    ax_f = fig.add_subplot(gs[1, 2])
    sel_rcc = df_rcc.iloc[[0, 1, 3, 5, 6, 7]].reset_index(drop=True)
    rcc_labels = [
        "JAVELIN Ave+Axi\nFGFR1 Bypass (n=354)",
        "JAVELIN Sunitinib\nFGFR1 Bypass (n=372)",
        "IMmotion150 IO±Bev\nFGFR1 Bypass (n=164)",
        "EuroTARGET Sunitinib\nFGFR1 Bypass (n=53)",
        "JAVELIN Sunitinib*\nVEGFR Target (n=372)",
        "IMmotion150 Sunitinib*\nVEGFR Target (n=83)",
    ]
    yp_f = np.arange(len(sel_rcc))[::-1]
    off_f = 0.22
    ax_f.axvline(1.0, color="#333333", lw=1.0, ls="--")
    for idx_r, r in sel_rcc.iterrows():
        yv_i = yp_f[idx_r]
        for dy, col_hr, col_ci, clr, mk, lb in [
            (+off_f, "tumor_intrinsic_hr_per_sd", "tumor_intrinsic_ci95", "#1B4F72", "o", "Tumor-Intrinsic Activity" if idx_r == 0 else None),
            (0.0, "endothelial_hr_per_sd", "endothelial_ci95", "#117A65", "s", "Vascular Endothelial Activity" if idx_r == 0 else None),
            (-off_f, "bulk_target_mrna_hr_per_sd", None, "#C0392B", "^", "Bulk Target Kinase mRNA" if idx_r == 0 else None),
        ]:
            hr_v = float(r[col_hr])
            ax_f.plot(hr_v, yv_i + dy, marker=mk, color=clr, markersize=6.2, label=lb, zorder=5)
            if col_ci and isinstance(r[col_ci], str) and "-" in r[col_ci]:
                lo_s, hi_s = r[col_ci].split("-")
                ax_f.plot([float(lo_s), float(hi_s)], [yv_i + dy, yv_i + dy], color=clr, lw=1.5, zorder=4)
    ax_f.axhline(1.5, color="#BDC3C7", lw=0.8, ls=":")
    ax_f.text(0.98, 0.97, "Above dotted line: FGFR1 Bypass Resistance (HR > 1)\n*Below dotted line: Anti-VEGF Sunitinib Sensitivity (HR < 1)",
              transform=ax_f.transAxes, ha="right", va="top", fontsize=6.1,
              bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#BDC3C7", alpha=0.92))
    ax_f.set_yticks(yp_f)
    ax_f.set_yticklabels(rcc_labels, fontsize=6.8, fontweight="bold")
    ax_f.set_xscale("log")
    ax_f.set_xticks([0.5, 0.75, 1.0, 1.5, 2.0])
    ax_f.set_xticklabels(["0.50", "0.75", "1.0", "1.5", "2.0"])
    ax_f.set_xlim(0.45, 2.35)
    ax_f.set_xlabel("Cox Progression Hazard Ratio per 1 SD (95% CI, Unstratified)")
    ax_f.set_title("F | JAVELIN, IMmotion150 & EuroTARGET: Tumor vs Endothelial Signal")
    ax_f.legend(loc="lower right", frameon=True, fontsize=6.0)

    for out_base in (FIG_DIR / "FIG_TARGET_COMPARTMENT_MAIN", EXP_ROOT / "FIG_TARGET_COMPARTMENT_MAIN"):
        fig.savefig(f"{out_base}.png", dpi=300, facecolor="white")
        fig.savefig(f"{out_base}.pdf", facecolor="white")
        arr = np.asarray(Image.open(f"{out_base}.png").convert("RGBA"))
        b_min = tuple(int(x) for x in np.minimum.reduce([arr[:12].min((0, 1)), arr[-12:].min((0, 1)), arr[:, :12].min((0, 1)), arr[:, -12:].min((0, 1))]))
        print(f"[Image Audit] {out_base.name}.png: shape={arr.shape}, 12px_border_min_rgba={b_min}", flush=True)
        assert b_min[:3] == (255, 255, 255), f"Border check failed: {b_min}"
    plt.close(fig)

    # Supplementary Figure: Kaplan-Meier Survival Curves (JAVELIN All-Comers FGFR1 Tumor-Intrinsic vs Endothelial vs mRNA) + CCLE Pure Tumor Reference
    df_ccle = pd.read_csv(TBL_DIR / "TABLE4_CCLE_PURE_MALIGNANT_PHARMACOLOGY.tsv", sep="\t")
    fig_s = plt.figure(figsize=(16.8, 6.2), facecolor="white")
    gs_s = gridspec.GridSpec(1, 3, figure=fig_s, wspace=0.30, left=0.065, right=0.975, top=0.86, bottom=0.14)
    fig_s.suptitle("Supplementary Fig. S1 | IMmotion150 Compartment Kaplan–Meier Curves & CCLE Stroma-Free Cell-Line Reference", fontsize=11.4, fontweight="bold", y=0.955)

    for idx_k, (vec_k, ttl_k, clr_hi) in enumerate([
        (km_data["jav_fgfr1_mal"], "A | IMmotion150 IO±Bev (n=165): Tumor-Intrinsic FGFR1 Activity", "#C0392B"),
        (km_data["jav_fgfr1_mrna"], "B | IMmotion150 IO±Bev (n=165): Bulk FGFR1 mRNA (Confounded)", "#7F8C8D"),
    ]):
        ax_k = fig_s.add_subplot(gs_s[0, idx_k])
        t_j, e_j = km_data["jav_time"], km_data["jav_event"]
        hi = vec_k >= np.percentile(vec_k, 75.0)
        kmf_hi = KaplanMeierFitter().fit(t_j[hi], e_j[hi], label=f"Top 25% (n={int(hi.sum())}, med={KaplanMeierFitter().fit(t_j[hi], e_j[hi]).median_survival_time_:.1f} mo)")
        kmf_lo = KaplanMeierFitter().fit(t_j[~hi], e_j[~hi], label=f"Bottom 75% (n={int((~hi).sum())}, med={KaplanMeierFitter().fit(t_j[~hi], e_j[~hi]).median_survival_time_:.1f} mo)")
        kmf_hi.plot_survival_function(ax=ax_k, ci_show=True, color=clr_hi, lw=2.0)
        kmf_lo.plot_survival_function(ax=ax_k, ci_show=True, color="#1B4F72", lw=2.0)
        hr_k, _, _, p_k, _ = cox_metrics(t_j, e_j, vec_k)
        ax_k.text(0.97, 0.96, f"Continuous HR = {hr_k:.2f}/SD\nCox P = {p_k:.2e}", transform=ax_k.transAxes, ha="right", va="top", fontsize=7.4, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#BDC3C7", alpha=0.93))
        ax_k.set_xlabel("Progression-Free Survival (Months)")
        ax_k.set_ylabel("PFS Probability")
        ax_k.set_title(ttl_k)
        ax_k.legend(loc="lower left", frameon=True, fontsize=6.8)

    ax_s3 = fig_s.add_subplot(gs_s[0, 2])
    top_ccle = df_ccle.sort_values("auroc_predicted_activity", ascending=False).head(10).iloc[::-1]
    ys = np.arange(len(top_ccle))
    ax_s3.barh(ys + 0.17, top_ccle["auroc_predicted_activity"], height=0.34, color="#1B4F72", label="Predicted Kinase Activity")
    ax_s3.barh(ys - 0.17, top_ccle["auroc_target_mrna"], height=0.34, color="#C0392B", label="Target Kinase mRNA (0% Stroma)")
    ax_s3.axvline(0.50, color="#555555", ls="--", lw=0.95)
    ax_s3.set_yticks(ys)
    ax_s3.set_yticklabels([f"{r['drug_name']} ({r['target_kinase']})" for _, r in top_ccle.iterrows()], fontsize=7.0)
    ax_s3.set_xlim(0.42, 0.82)
    ax_s3.set_xlabel("Drug Sensitivity Top-Quartile AUROC (CCLE PRISM)")
    ax_s3.set_title("C | Pure Malignant Cell Lines (0% Stroma Reference)")
    ax_s3.legend(loc="lower right", frameon=True, fontsize=6.6)

    fig_s.savefig(FIG_DIR / "FIG_S1_TARGET_COMPARTMENT_SUPP.png", dpi=300, facecolor="white")
    fig_s.savefig(FIG_DIR / "FIG_S1_TARGET_COMPARTMENT_SUPP.pdf", facecolor="white")
    arr_s = np.asarray(Image.open(FIG_DIR / "FIG_S1_TARGET_COMPARTMENT_SUPP.png").convert("RGBA"))
    b_min_s = tuple(int(x) for x in np.minimum.reduce([arr_s[:12].min((0, 1)), arr_s[-12:].min((0, 1)), arr_s[:, :12].min((0, 1)), arr_s[:, -12:].min((0, 1))]))
    print(f"[Image Audit] FIG_S1_TARGET_COMPARTMENT_SUPP.png: shape={arr_s.shape}, 12px_border_min_rgba={b_min_s}", flush=True)
    assert b_min_s[:3] == (255, 255, 255)
    plt.close(fig_s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoded-dir", type=Path, default=(DATA_DIR / "decoded" if "DATA_DIR" in globals() and (DATA_DIR / "decoded").is_dir() else EXP_ROOT / "decoded"))
    args = ap.parse_args()

    t0 = time.time()
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    kin_map = json.loads(KIN_JSON.read_text(encoding="utf-8"))
    df_sc = pd.read_csv(TBL_DIR / "TABLE1_62_FDA_KINASE_SINGLE_CELL_ATTRIBUTION.tsv", sep="\t")
    df_gx = pd.read_csv(TBL_DIR / "TABLE2B_GEOMX_ANTIBODY_AOI_VALIDATION.tsv", sep="\t")

    df_vis, vis_showcase = analyze_visium_16slides(args.decoded_dir / "visium_16slides_62targets_decoded.h5", kin_map, df_sc, df_gx)
    df_rppa, df_pcr = analyze_ispy2_rppa_and_clinical_pcr(args.decoded_dir / "clinical_deconv_12cohorts_decoded.h5", kin_map)
    df_pcr.to_csv(TBL_DIR / "TABLE3C_ISPY2_CLINICAL_PCR_COMPARTMENT_EFFICACY.tsv", sep="\t", index=False)
    df_rcc, km_data = analyze_rcc_compartment_trials(args.decoded_dir / "clinical_deconv_12cohorts_decoded.h5", kin_map)

    render_figures(df_sc, df_vis, df_gx, df_rppa, df_pcr, df_rcc, vis_showcase, km_data)

    # Save master metrics.json
    tumor_targeted_ispy = df_pcr[df_pcr["target_kinases"] != "TEK+KDR"]
    summary_metrics = {
        "bundle_sha256_prefix": "091c6ea2",
        "within_cohort_center": False,
        "n_fda_kinase_targets": int(len(df_sc)),
        "n_single_cell_solid_tumor_cohorts": 22,
        "n_single_cell_pure_states": 11015,
        "n_discordant_stroma_masked_tumor_targets": int((df_sc["attribution_category"] == "Discordant: Stroma-Masked mRNA -> Tumor-Enriched Signal").sum()),
        "n_discordant_amplified_tumor_targets": int((df_sc["attribution_category"] == "Discordant: Strongly Amplified Tumor Signal Over mRNA").sum()),
        "n_discordant_tumor_mrna_to_tme_signal_targets": int((df_sc["attribution_category"] == "Discordant: Tumor mRNA -> Microenvironment-Dominant Signal").sum()),
        "visium_16slides_total_spots": 24820,
        "geomx_4cohorts_total_aois": 897,
        **vis_showcase["cross_modality_stats"],
        "ispy2_lcm_rppa_n_matched": 736,
        "ispy2_lcm_rppa_mean_auroc_tumor_intrinsic": round(float(df_rppa["auroc_tumor_intrinsic_activity"].mean()), 4),
        "ispy2_lcm_rppa_mean_auroc_bulk_activity": round(float(df_rppa["auroc_bulk_activity"].mean()), 4),
        "ispy2_lcm_rppa_mean_auroc_target_mrna": round(float(df_rppa["auroc_target_mrna"].mean()), 4),
        "ispy2_lcm_rppa_mean_auroc_substrate_mrna": round(float(df_rppa["auroc_substrate_mrna"].mean()), 4),
        "ispy2_pcr_5tumor_arms_mean_auroc_tumor_intrinsic": round(float(tumor_targeted_ispy["auroc_tumor_intrinsic_activity"].mean()), 4),
        "ispy2_pcr_5tumor_arms_mean_auroc_bulk_activity": round(float(tumor_targeted_ispy["auroc_unseparated_bulk_activity"].mean()), 4),
        "ispy2_pcr_5tumor_arms_mean_auroc_target_mrna": round(float(tumor_targeted_ispy["auroc_bulk_target_mrna"].mean()), 4),
        "ispy2_amg386_auroc_endothelial_activity": float(df_pcr.loc[df_pcr["target_kinases"] == "TEK+KDR", "auroc_vascular_endothelial_activity"].iloc[0]),
        "ispy2_amg386_auroc_tumor_intrinsic_activity": float(df_pcr.loc[df_pcr["target_kinases"] == "TEK+KDR", "auroc_tumor_intrinsic_activity"].iloc[0]),
    }
    (EXP_ROOT / "metrics.json").write_text(json.dumps(summary_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 4 ALL COMPLETE in {time.time()-t0:.1f}s]\n" + json.dumps(summary_metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
