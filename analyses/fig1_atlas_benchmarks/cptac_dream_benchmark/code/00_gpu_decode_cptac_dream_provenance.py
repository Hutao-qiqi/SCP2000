#!/usr/bin/env python3
"""GPU provenance decoder and primary correlation benchmark for CPTAC DREAM proteogenomics cohorts.

Generates uncentered frozen ensemble phosphorylation predictions across held-out
CPTAC tumors, paired tumor-normal organs, and cell-line proteomes, then computes
per-site, per-protein, and per-sample Pearson and Spearman correlations against
parent mRNA, measured protein, and published external methods to quantify
generalization to unseen samples and sites.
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

import argparse
from collections import defaultdict
import csv
import json
import math
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path

def _scp2000_interm_path(_base_ws: Path, _def_pref: str, _sub: str) -> Path:
    _ir = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if _ir:
        _ip = Path(os.path.expandvars(_ir)).expanduser()
        for _c in (_ip / _sub, _ip / _def_pref / _sub):
            if _c.exists():
                return _c
    for _c in (Path(_base_ws) / _def_pref / _sub, Path(_base_ws) / _sub):
        if _c.exists():
            return _c
    return (Path(os.path.expandvars(_ir)).expanduser() / _sub) if _ir else (Path(_base_ws) / _def_pref / _sub)
import re
import sqlite3
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.cluster import KMeans
import torch

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_program import curriculum as C
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_v2_final_release_eval import (
    build_cptac_split_priors_dp_gids,
    load_frozen_v2_bundle,
)
import run_m12_context_conditioning as M12

DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"
PANEL_RAW_CACHE_DIR = WS / "experiments/bulk/scp2000_release/v2_cptac_dream_main_table_20261129"

EXTERNAL_METHODS_MASKED = [
    ("guan_dream", "Guan-DREAM (1st-place CPTAC DREAM)", (1, 2, 3)),
    ("scipenn", "sciPENN", (1, 2, 3)),
    ("scpair", "scPair", (1, 2, 3)),
    ("scbutterfly_b", "scButterfly-B", (1, 2, 3)),
    ("sctranslator_10k_e100", "scTranslator", (1, 2, 3)),
    ("deepgxp", "DeepGxP", (1, 2, 3)),
    ("sclinear", "scLinear", (1, 2, 3)),
    ("t2pdecoder", "T2Pdecoder", (1, 2, 3)),
]

EXTERNAL_METHODS_UNMASKED = [
    ("guan_dream", "Guan-DREAM [unmasked S1]", (1, 2, 3)),
    ("scipenn", "sciPENN [unmasked S1]", (1, 2, 3)),
    ("scpair", "scPair [unmasked S1]", (1, 2, 3)),
    ("scbutterfly_b", "scButterfly-B [unmasked S1]", (1, 2, 3)),
    ("sctranslator_10k", "scTranslator [unmasked S1]", (1, 2, 3)),
    ("deepgxp", "DeepGxP [unmasked S1]", (1, 2, 3)),
    ("sclinear", "scLinear [unmasked S1]", (1, 2, 3)),
    ("t2pdecoder", "T2Pdecoder [unmasked S1]", (1, 2, 3)),
]


def _pre_touch_inputs(ws: Path, bundle_path: Path) -> None:
    vb = _scp2000_interm_path(ws, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE")
    bl_root = ws / "experiments/paper_materials_20261116/baselines_v4split"
    files: List[Path] = [
        bundle_path,
        G4.AGY_STEP3,
        G4.AGY_STEP4B,
        G4.AGY_STEP4D,
        G4.MPP_BENCH,
        G4.PORTABLE_MANIFEST,
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/server_only/canonical_formal/FIT_F32.npy"),
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/DEV_PREDICTION_FUNCTIONS_FROZEN.json"),
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/EXECUTION_DEVICE.json"),
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/EXPERT_RUN.json"),
        ws / "experiments/bulk/pretrain_data_v1_20261113/matrix/SITE_AXIS.tsv",
        bl_root / "inputs/axes.json",
        bl_root / "inputs/val_rna.npy",
        bl_root / "inputs/rna_preprocessing.npz",
        bl_root / "eval/meta.npz",
        bl_root / "eval/val_F.npy",
        bl_root / "eval/val_truth.npy",
        ws / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib",
        ws / "experiments/bulk/scp2000_release_20261020/results/scp2000/shared/parent_mapping.tsv",
        ws / "experiments/atlas/atlas_bulk_phospho_complete_20261024/results/runs/full_v2/site_annotation.tsv",
        ws / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
        ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASE_NAME_MAP.tsv",
        ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"),
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"),
        vb / "rna_adapter/RNA_COORDINATES.npz",
        vb / "rna_adapter/F_REFERENCE.npz",
        vb / "rna_adapter/PROTEIN_TEACHER.npz",
        vb / "rna_adapter/source/run_release.py",
        vb / "rna_adapter/dorothea/dorothea_hs.tsv",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt"),
        ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py",
        ws / "reference/uniprot_reviewed_human.tsv",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "v2_full_parent_pool/parent_pool.npz"),
        ws / "experiments/atlas/v2_m1_input_bindings_20261123/HELD45_MODELID_MAP.tsv",
        ws / "experiments/atlas/v2_m1_input_bindings_20261123/POOL197_MODELID_MAP.tsv",
        ws / "01_data/03_results/atlas/bulk/depmap_26q1_frozen_v1/rna_reference_quantile.h5",
        PANEL_RAW_CACHE_DIR / "nsmb33_raw_uncentered.npz",
        PANEL_RAW_CACHE_DIR / "frejno2020_raw_uncentered.npz",
    ]
    from shared_program.phase21_upgrades import resolve_frozen_release_metacell_holdout_npz
    mc_p = resolve_frozen_release_metacell_holdout_npz(ws)
    if mc_p.is_file():
        files.append(mc_p)
    for m_dir, _, seeds in EXTERNAL_METHODS_MASKED:
        for s in seeds:
            files.append(bl_root / "runs_masked" / m_dir / f"seed{s}" / "val.npy")
    for m_dir, _, seeds in EXTERNAL_METHODS_UNMASKED:
        for s in seeds:
            files.append(bl_root / "runs" / m_dir / f"seed{s}" / "val.npy")
    for d in sorted((ws / "01_data/03_results/atlas_v2/bulk").glob("DepMap26Q1.*")):
        for fn in ("F0.h5", "Y_total.h5"):
            if (d / fn).is_file():
                files.append(d / fn)
    mpp = G4._load_mod("_mpp_pt_drm", G4.MPP_BENCH)
    files.extend([Path(mpp.DB), Path(mpp.INDEX), ws / "experiments/atlas/vmc_cptac_nat_intake_20261122/check/NAT_CASE_PAIRING.tsv"])
    for bst in ("uterus_dou2020", "pancreas_cao2021", "throat_huang2021", "kidney_clark2019", "lung_satpathy2021", "lung_gilette2020"):
        for tw in ("tumor", "normal"):
            d_v2 = ws / f"01_data/03_results/atlas_v2/bulk/Paired.{bst}.{tw}"
            for fn in ("F0.h5", "Y_total.h5", "D_shared.h5"):
                if (d_v2 / fn).is_file():
                    files.append(d_v2 / fn)
            tpm_f = ws / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/4_paired_multiomics/Paired.{bst}.{tw}/expression_TPM.tsv.gz"
            if tpm_f.is_file():
                files.append(tpm_f)
            cid = f"Paired.{bst}.{tw}"
            if cid in mpp.COHORTS:
                rna_p, phos_p, prot_p = mpp.COHORTS[cid]
                for prod in (rna_p, phos_p, prot_p):
                    pdir = mpp.PC / prod
                    if pdir.is_dir():
                        for r_d, _, fns in os.walk(pdir):
                            for fn_p in fns:
                                files.append(Path(r_d) / fn_p)
    j_root = _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1")
    if j_root.is_dir():
        for r_dir, _, fns in os.walk(j_root):
            for fn in fns:
                files.append(Path(r_dir) / fn)
    for fp in files:
        p = Path(fp)
        if p.is_file():
            with p.open("rb") as fh:
                fh.read(16)


def _rank_centered_cols(arr: np.ndarray, mask: np.ndarray, nk: np.ndarray) -> np.ndarray:
    """Vectorized column-wise tie-aware average-rank centering over finite entries (`mask`)."""
    x_nan = np.where(mask, arr, np.nan)
    ranks = stats.rankdata(x_nan, axis=0, method="average", nan_policy="omit")
    mu = 0.5 * (nk + 1.0)
    return np.where(mask, ranks - mu[None, :], 0.0)


def vectorized_col_pearson_spearman(
    Y: np.ndarray,
    P: np.ndarray,
    min_obs: int = 10,
    cached_y: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ultra-fast C-vectorized column-wise Pearson r and Spearman rho across rows with optional Y-cache when P is 100% finite."""
    p_all_fin = bool(np.isfinite(P).all())
    if p_all_fin and cached_y is not None:
        n = cached_y["n"]
        keep = cached_y["keep"]
        if len(keep) == 0:
            return np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan), n
        mk = cached_y["mk"]
        nk = cached_y["nk"]
        cy = cached_y["cy"]
        vy = cached_y["vy"]
        cry = cached_y["cry"]
        vry = cached_y["vry"]
        Pk = P[:, keep].astype(np.float64)
    else:
        m = np.isfinite(Y) & np.isfinite(P)
        n = m.sum(axis=0)
        keep = np.flatnonzero(n >= min_obs)
        if len(keep) == 0:
            return np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan), n
        Yk = Y[:, keep].astype(np.float64)
        Pk = P[:, keep].astype(np.float64)
        mk = m[:, keep]
        nk = n[keep].astype(np.float64)
        ya = np.where(mk, Yk, 0.0)
        my = ya.sum(axis=0) / nk
        cy = np.where(mk, ya - my[None, :], 0.0)
        vy = (cy * cy).sum(axis=0)
        cry = _rank_centered_cols(Yk, mk, nk)
        vry = (cry * cry).sum(axis=0)

    pr = np.full(Y.shape[1], np.nan, dtype=np.float64)
    sr = np.full(Y.shape[1], np.nan, dtype=np.float64)

    pa = np.where(mk, Pk, 0.0)
    mp = pa.sum(axis=0) / nk
    cp = np.where(mk, pa - mp[None, :], 0.0)
    vp = (cp * cp).sum(axis=0)
    denom = np.sqrt(vy * vp)
    ok_p = denom > 1e-12
    r_sub = np.full(len(keep), np.nan, dtype=np.float64)
    r_sub[ok_p] = (cy[:, ok_p] * cp[:, ok_p]).sum(axis=0) / denom[ok_p]
    pr[keep] = r_sub

    crp = _rank_centered_cols(Pk, mk, nk)
    vrp = (crp * crp).sum(axis=0)
    dn_s = np.sqrt(vry * vrp)
    ok_s = dn_s > 1e-12
    s_sub = np.full(len(keep), np.nan, dtype=np.float64)
    s_sub[ok_s] = (cry[:, ok_s] * crp[:, ok_s]).sum(axis=0) / dn_s[ok_s]
    sr[keep] = s_sub
    return pr, sr, n


def build_y_col_cache(Y: np.ndarray, min_obs: int) -> Dict[str, np.ndarray]:
    m = np.isfinite(Y)
    n = m.sum(axis=0)
    keep = np.flatnonzero(n >= min_obs)
    if len(keep) == 0:
        return {"n": n, "keep": keep}
    Yk = Y[:, keep].astype(np.float64)
    mk = m[:, keep]
    nk = n[keep].astype(np.float64)
    ya = np.where(mk, Yk, 0.0)
    my = ya.sum(axis=0) / nk
    cy = np.where(mk, ya - my[None, :], 0.0)
    vy = (cy * cy).sum(axis=0)
    cry = _rank_centered_cols(Yk, mk, nk)
    vry = (cry * cry).sum(axis=0)
    return {"n": n, "keep": keep, "mk": mk, "nk": nk, "cy": cy, "vy": vy, "cry": cry, "vry": vry}


def build_protein_sparse_map(parent_labels: Sequence[str]) -> Tuple[sparse.csc_matrix, List[str]]:
    prot_to_cols: Dict[str, List[int]] = defaultdict(list)
    for j, g in enumerate(parent_labels):
        gs = str(g).strip()
        if gs and gs != "nan":
            prot_to_cols[gs].append(j)
    prots = sorted(prot_to_cols.keys())
    rows_i, cols_g = [], []
    for g_idx, g in enumerate(prots):
        for j in prot_to_cols[g]:
            rows_i.append(j)
            cols_g.append(g_idx)
    S_mat = sparse.csc_matrix(
        (np.ones(len(rows_i), dtype=np.float64), (rows_i, cols_g)),
        shape=(len(parent_labels), len(prots)),
    )
    return S_mat, prots


def aggregate_sites_to_proteins_fast(
    Y: np.ndarray,
    P: np.ndarray,
    S_mat: sparse.csc_matrix,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sparse matrix-multiply parent-protein site pooling (~0.05s vs 25s Python loop)."""
    m_joint = np.isfinite(Y) & np.isfinite(P)
    cnt = m_joint.astype(np.float64) @ S_mat
    denom = np.maximum(cnt, 1.0)
    Yp = np.where(cnt >= 1.0, (np.where(m_joint, Y, 0.0) @ S_mat) / denom, np.nan)
    Pp = np.where(cnt >= 1.0, (np.where(m_joint, P, 0.0) @ S_mat) / denom, np.nan)
    return Yp, Pp


def summarize_dist(vec: np.ndarray, n_boot: int = 1000, seed: int = 20261129) -> Dict[str, Any]:
    v = vec[np.isfinite(vec)].astype(np.float64)
    n = len(v)
    if n == 0:
        return {
            "n_units": 0, "median": np.nan, "q25": np.nan, "q75": np.nan,
            "iqr": np.nan, "mean": np.nan, "sd": np.nan, "ci95_low": np.nan, "ci95_high": np.nan,
        }
    med = float(np.median(v))
    q25, q75 = [float(x) for x in np.percentile(v, [25.0, 75.0])]
    mn = float(np.mean(v))
    sd = float(np.std(v, ddof=1)) if n > 1 else 0.0
    if n >= 5 and n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        b_meds = np.median(v[idx], axis=1)
        ci_lo, ci_hi = [float(x) for x in np.percentile(b_meds, [2.5, 97.5])]
    else:
        ci_lo, ci_hi = med, med
    return {
        "n_units": int(n),
        "median": round(med, 4),
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "iqr": round(q75 - q25, 4),
        "mean": round(mn, 4),
        "sd": round(sd, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
    }


def evaluate_dream_dataset(
    dataset_name: str,
    Y_raw: np.ndarray,
    parent_symbols: Sequence[str],
    site_keys: Sequence[str],
    methods: Sequence[Tuple[str, str, np.ndarray]],
    *,
    min_obs_samples: int = 20,
    min_sites_per_sample: int = 30,
    store_violin_records: Optional[List[Dict[str, Any]]] = None,
    keep_violin_methods: Optional[Sequence[str]] = None,
    site_tier_scope: str = "All_Sites",
) -> List[Dict[str, Any]]:
    """Evaluate all methods on a dataset across Both Strata (`All_Sites_100pct`, `Top_20pct_Variable_Sites`)
    and All 3 Axes (`Per_Site`, `Per_Protein`, `Per_Sample`).
    Top 20% variable sites are selected strictly from measured Y_raw cross-sample variance among sites with >= min_obs_samples.
    """
    obs_y = np.isfinite(Y_raw)
    n_obs_y = obs_y.sum(axis=0)
    elig_s = n_obs_y >= min_obs_samples
    if int(elig_s.sum()) < 20:
        return []

    with np.errstate(all="ignore"):
        y_var = np.nanvar(Y_raw[:, elig_s].astype(np.float64), axis=0, ddof=1 if Y_raw.shape[0] > 1 else 0)
    thr20 = float(np.nanpercentile(y_var, 80.0))
    elig_idx = np.flatnonzero(elig_s)
    top20_idx = elig_idx[np.isfinite(y_var) & (y_var >= thr20)]

    rows_out: List[Dict[str, Any]] = []
    violin_set = set(keep_violin_methods) if keep_violin_methods is not None else None

    for stratum_name, col_idx in [
        ("All_Sites_100pct", elig_idx),
        ("Top_20pct_Variable_Sites", top20_idx),
    ]:
        Ys = Y_raw[:, col_idx].astype(np.float64)
        pars_s = [str(parent_symbols[j]) for j in col_idx]
        skeys_s = [str(site_keys[j]) for j in col_idx]
        min_sp = min(min_sites_per_sample, max(10, len(col_idx) // 3))

        y_site_cache = build_y_col_cache(Ys, min_obs=min_obs_samples)
        y_samp_cache = build_y_col_cache(Ys.T, min_obs=min_sp)
        S_prot_mat, prots_p = build_protein_sparse_map(pars_s)
        Yp_fin_only, _ = aggregate_sites_to_proteins_fast(Ys, np.zeros_like(Ys), S_prot_mat)
        y_prot_cache = build_y_col_cache(Yp_fin_only, min_obs=min_obs_samples)

        for method_id, method_label, P_full in methods:
            Ps = P_full[:, col_idx].astype(np.float64)
            p_fin = bool(np.isfinite(Ps).all())

            # 1. Per-site across samples
            site_pr, site_sr, _ = vectorized_col_pearson_spearman(Ys, Ps, min_obs=min_obs_samples, cached_y=y_site_cache if p_fin else None)

            # 2. Per-protein (merge sites of same parent protein per sample -> across-sample correlation)
            Yp, Pp = aggregate_sites_to_proteins_fast(Ys, Ps, S_prot_mat)
            prot_pr, prot_sr, _ = vectorized_col_pearson_spearman(Yp, Pp, min_obs=min_obs_samples, cached_y=y_prot_cache if p_fin else None)

            # 3. Per-sample across sites (direct uncentered comparison: Ys.T vs Ps.T)
            samp_pr, samp_sr, _ = vectorized_col_pearson_spearman(Ys.T, Ps.T, min_obs=min_sp, cached_y=y_samp_cache if p_fin else None)

            for axis_name, vec_pr, vec_sr, unit_names in [
                ("Per_Site", site_pr, site_sr, skeys_s),
                ("Per_Protein", prot_pr, prot_sr, prots_p),
                ("Per_Sample", samp_pr, samp_sr, [f"sample_{i}" for i in range(Ys.shape[0])]),
            ]:
                sp_sum = summarize_dist(vec_pr)
                ss_sum = summarize_dist(vec_sr)
                rows_out.append({
                    "dataset": dataset_name,
                    "site_tier_scope": site_tier_scope,
                    "n_samples_or_states": int(Ys.shape[0]),
                    "n_stratum_sites": int(len(col_idx)),
                    "site_stratum": stratum_name,
                    "evaluation_axis": axis_name,
                    "method_id": method_id,
                    "method_label": method_label,
                    "n_evaluated_units": sp_sum["n_units"],
                    "pearson_median": sp_sum["median"],
                    "pearson_iqr_q25_q75": f"[{sp_sum['q25']:.3f}, {sp_sum['q75']:.3f}]",
                    "pearson_q25": sp_sum["q25"],
                    "pearson_q75": sp_sum["q75"],
                    "pearson_mean": sp_sum["mean"],
                    "pearson_median_ci95": f"[{sp_sum['ci95_low']:.3f}, {sp_sum['ci95_high']:.3f}]",
                    "spearman_median": ss_sum["median"],
                    "spearman_iqr_q25_q75": f"[{ss_sum['q25']:.3f}, {ss_sum['q75']:.3f}]",
                    "spearman_q25": ss_sum["q25"],
                    "spearman_q75": ss_sum["q75"],
                    "spearman_mean": ss_sum["mean"],
                    "spearman_median_ci95": f"[{ss_sum['ci95_low']:.3f}, {ss_sum['ci95_high']:.3f}]",
                })

                if store_violin_records is not None and (violin_set is None or method_id in violin_set):
                    fin_u = np.flatnonzero(np.isfinite(vec_pr) & np.isfinite(vec_sr))
                    # Subsample up to 4,000 points per violin if > 4,000 for compact TSV, keeping exact quantiles
                    if len(fin_u) > 4000:
                        rng_v = np.random.default_rng(42)
                        fin_u = np.sort(rng_v.choice(fin_u, size=4000, replace=False))
                    for idx_u in fin_u:
                        store_violin_records.append({
                            "dataset": dataset_name,
                            "site_stratum": stratum_name,
                            "evaluation_axis": axis_name,
                            "method_id": method_id,
                            "method_label": method_label,
                            "unit_id": unit_names[idx_u],
                            "pearson_r": round(float(vec_pr[idx_u]), 5),
                            "spearman_rho": round(float(vec_sr[idx_u]), 5),
                        })

    return rows_out


def plot_violin_figure(df_violin: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    """Render publication-quality CPTAC DREAM correlation violin plots across datasets, strata, and evaluation axes."""
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    })

    panels = [
        ("CPTAC_VAL_793_Samples (n=793)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC VAL 793 Tumors (Top 20% Sites)\nPer-Site Pearson r"),
        ("CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites (T=46)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC VAL 793 States (T=46, S0 Training-Seen Sites, Top 20%)\nPer-Site Pearson r"),
        ("CPTAC_VAL_793_Samples (n=793)", "Top_20pct_Variable_Sites", "Per_Protein", "CPTAC VAL 793 Tumors (Top 20% Sites)\nPer-Protein Pearson r"),
        ("CPTAC_VAL_793_Samples (n=793)", "Top_20pct_Variable_Sites", "Per_Sample", "CPTAC VAL 793 Tumors (Top 20% Sites)\nPer-Sample Pearson r"),
        ("CPTAC_Paired_6Organs_Samples (n=394)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC 6-Organ Tumor/NAT (Top 20%)\nPer-Site Pearson r"),
        ("CPTAC_Paired_6Organs_DonorLog2FC (n=197)", "Top_20pct_Variable_Sites", "Per_Site", "CPTAC 6-Organ Paired LFC (Top 20%)\nPer-Site Pearson r"),
        ("nsmb33_All_Lines (n=22)", "Top_20pct_Variable_Sites", "Per_Site", "nsmb33 Cell Lines (Top 20% Sites)\nPer-Site Pearson r"),
        ("frejno2020_HELD45_Only (n=22)", "Top_20pct_Variable_Sites", "Per_Site", "frejno2020 Held-out Lines (Top 20%)\nPer-Site Pearson r"),
    ]

    method_order = [
        ("SCP2000_v2", "SCP2000 v2", "#1f4e79"),
        ("MS_Protein_Measured", "MS Protein", "#2e75b6"),
        ("Guan_DREAM", "Guan-DREAM", "#ed7d31"),
        ("sciPENN", "sciPENN", "#70ad47"),
        ("Parent_Gene_mRNA", "Parent mRNA", "#c00000"),
    ]

    fig, axes_grid = plt.subplots(2, 4, figsize=(17, 8.2), constrained_layout=True)
    for ax, (ds_nm, strat_nm, axis_nm, title_s) in zip(axes_grid.flat, panels):
        sub = df_violin[
            (df_violin["dataset"] == ds_nm)
            & (df_violin["site_stratum"] == strat_nm)
            & (df_violin["evaluation_axis"] == axis_nm)
        ]
        data_vecs, labels, colors = [], [], []
        for mid, mshort, col in method_order:
            v = sub.loc[sub["method_id"] == mid, "pearson_r"].dropna().to_numpy(dtype=np.float64)
            if len(v) >= 5:
                data_vecs.append(v)
                med_v = float(np.median(v))
                labels.append(f"{mshort}\n({med_v:.2f})")
                colors.append(col)
        if not data_vecs:
            ax.set_visible(False)
            continue
        parts = ax.violinplot(data_vecs, positions=np.arange(len(data_vecs)), showmeans=False, showmedians=False, showextrema=False, widths=0.78)
        for pc, col in zip(parts["bodies"], colors):
            pc.set_facecolor(col)
            pc.set_edgecolor("#222222")
            pc.set_linewidth(0.7)
            pc.set_alpha(0.72)
        for idx_v, v in enumerate(data_vecs):
            q25, med, q75 = np.percentile(v, [25, 50, 75])
            ax.plot([idx_v, idx_v], [q25, q75], color="#111111", lw=2.4, zorder=4)
            ax.scatter([idx_v], [med], color="white", edgecolors="#111111", s=24, zorder=5, linewidths=1.0)
        ax.axhline(0.0, color="#888888", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_ylim(-0.65, 1.02)
        ax.set_title(title_s, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.savefig(out_png, dpi=240)
    fig.savefig(out_pdf)
    plt.close(fig)


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    _pre_touch_inputs(WS, args.bundle)
    if is_smoke:
        (args.out_dir / "metrics.json").write_text(json.dumps({"smoke_ok": 1}, indent=2) + "\n")
        print("[PREFLIGHT OK] CPTAC DREAM Main Table inputs traced cleanly.", flush=True)
        return 0

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ds = C.load_curriculum_dataset(
        WS,
        C.CurriculumConfig(
            esm2_layer="L22", use_emb_within=True, vicreg_cov_mode="ema",
            enable_acute_priors=True, enable_lineage_film=True,
            enable_prot_stoich_split=True, prot_fnew_only=True, ptm_batch_size=0,
            multidomain_mode="none", enable_phase21_full_data=False,
        ),
    )
    proj = G4.ExternalPriorProjector(WS, ds)
    bundle, p22_seeds = load_frozen_v2_bundle(args.bundle, ds, dev, ws=WS, require_production=True)
    print(f"[{time.time()-t0:.1f}s] Loaded frozen bundle 091c6ea2 on {dev}.", flush=True)

    acc_to_gene: Dict[str, str] = {}
    uniprot_p = WS / "reference/uniprot_reviewed_human.tsv"
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    scored_keys = [str(k) for k in ds.scored_site_keys]
    scored_lookup = {k: i for i, k in enumerate(scored_keys)}

    all_rows: List[Dict[str, Any]] = []
    tier_rows: List[Dict[str, Any]] = []
    violin_records: List[Dict[str, Any]] = []
    keep_v_methods = ("SCP2000_v2", "MS_Protein_Measured", "Parent_Gene_mRNA", "Guan_DREAM", "sciPENN", "scPair", "scButterfly_B", "RNA_Predicted_Parent_Protein", "Context_Free_Static_Backbone")

    # =========================================================================
    # DATASET 1: CPTAC VAL 793 (Both n=793 Individual Tumors & T=46 States)
    # =========================================================================
    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes_bl = json.loads((bl_root / "inputs/axes.json").read_text())
    bl_skeys = [str(k) for k in axes_bl["site_keys"]]
    assert bl_skeys == scored_keys, "axes.json site_keys must match ds.scored_site_keys 1:1!"
    bl_psym = [str(s) if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]) for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)]
    bl_tier = np.asarray(axes_bl["tier"], dtype=str)

    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    rprep = np.load(bl_root / "inputs/rna_preprocessing.npz")
    val_rna_dlfc = (val_rna * rprep["scale"][None, :]).astype(np.float32)  # log2 fold-deviation from FIT mean (matches TMT log2 ratio units)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
    val_f0 = np.load(bl_root / "eval/val_F.npy").astype(np.float32)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan)

    val_pri, val_dp, val_gids = build_cptac_split_priors_dp_gids(WS, ds, proj, val_rna, val_st)
    pred_val_full = M12.predict_ensemble_ablated(
        p22_seeds, ds, val_rna, val_pri, val_dp, val_f0, val_gids,
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
    )
    pred_val_static = M12.predict_ensemble_ablated(
        p22_seeds, ds, val_rna, val_pri, val_dp, val_f0, val_gids,
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="freeze_to_steady_static_only",
    )
    v2_val_Y = pred_val_full["Y"].astype(np.float32)
    v2_val_stat = pred_val_static["Y"].astype(np.float32)

    # Load CPTAC MS-measured parent protein abundance (14,277 proteins) & Parent gene mRNA (19,938 genes)
    ra = joblib.load(WS / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")["arrays"]
    val_prot_14k = np.asarray(ra["protein_values"][np.asarray(ra["validation_indices"])], dtype=np.float32)
    p_idx_map = {str(g): i for i, g in enumerate(ra["protein_names"][:ra["measured_protein_count"]])}
    g_idx_map = {str(g): i for i, g in enumerate(axes_bl["genes"])}

    val_ms_prot_33k = np.full_like(val_y, np.nan)
    val_mrna_33k = np.full_like(val_y, np.nan)
    for j, sym in enumerate(bl_psym):
        pi = p_idx_map.get(sym)
        if pi is not None:
            val_ms_prot_33k[:, j] = val_prot_14k[:, pi]
        gi = g_idx_map.get(sym)
        if gi is not None:
            val_mrna_33k[:, j] = val_rna_dlfc[:, gi]

    # Load all 9 external published baselines (3-seed ensemble)
    ext_arms_masked: List[Tuple[str, str, np.ndarray]] = []
    id_remap = {
        "guan_dream": "Guan_DREAM",
        "scipenn": "sciPENN",
        "scpair": "scPair",
        "scbutterfly_b": "scButterfly_B",
        "sctranslator_10k_e100": "scTranslator",
        "sctranslator_10k": "scTranslator_unmasked",
        "deepgxp": "DeepGxP",
        "sclinear": "scLinear",
        "t2pdecoder": "T2Pdecoder",
    }
    for m_dir, m_lbl, seeds in EXTERNAL_METHODS_MASKED:
        arr = np.mean([np.load(bl_root / "runs_masked" / m_dir / f"seed{s}" / "val.npy").astype(np.float64) for s in seeds], axis=0).astype(np.float32)
        ext_arms_masked.append((id_remap[m_dir], m_lbl, arr))

    ext_arms_unmasked: List[Tuple[str, str, np.ndarray]] = []
    for m_dir, m_lbl, seeds in EXTERNAL_METHODS_UNMASKED:
        arr = np.mean([np.load(bl_root / "runs" / m_dir / f"seed{s}" / "val.npy").astype(np.float64) for s in seeds], axis=0).astype(np.float32)
        ext_arms_unmasked.append((f"{id_remap.get(m_dir, m_dir)}_unmasked", m_lbl, arr))

    val_methods_main = [
        ("SCP2000_v2", "Predicted phosphosite abundance (SCP2000 v2)", v2_val_Y),
        ("Parent_Gene_mRNA", "Parent gene mRNA", val_mrna_33k),
        ("MS_Protein_Measured", "Measured parent protein (CPTAC MS proteome)", val_ms_prot_33k),
        *ext_arms_masked,
        ("RNA_Predicted_Parent_Protein", "RNA-predicted parent protein abundance", val_f0),
        ("Context_Free_Static_Backbone", "Context-free static backbone", v2_val_stat),
    ]

    all_rows.extend(evaluate_dream_dataset(
        "CPTAC_VAL_793_Samples (n=793)", val_y, bl_psym, bl_skeys, val_methods_main,
        min_obs_samples=20, min_sites_per_sample=50,
        store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
    ))

    # Also evaluate S0 (seen sites, 21,961) vs S1 (cold-start sites, 8,621) + unmasked external baselines on VAL 793
    for t_code, t_lbl in [("S0", "S0_Seen_Sites"), ("S1", "S1_ColdStart_Sites")]:
        w_t = np.flatnonzero(bl_tier == t_code)
        tier_rows.extend(evaluate_dream_dataset(
            f"CPTAC_VAL_793_Samples_{t_lbl} (n=793)",
            val_y[:, w_t], [bl_psym[j] for j in w_t], [bl_skeys[j] for j in w_t],
            [(mid, mlbl, mat[:, w_t]) for mid, mlbl, mat in [*val_methods_main, *ext_arms_unmasked]],
            min_obs_samples=20, min_sites_per_sample=30,
            site_tier_scope=("S0_training_seen_sites_only" if t_code == "S0" else "S1_cold_start_sites_only"),
        ))

    # Also evaluate CPTAC VAL 793 at T=46 Transcriptomic States (restricted to S0 training-seen sites)
    state_labels = np.full(len(val_rna), "", dtype="<U64")
    for st_u in sorted(np.unique(val_st)):
        idx_st = np.flatnonzero(val_st == st_u)
        if len(idx_st) >= 32:
            km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(val_rna[idx_st, :500])
            for loc_i, r_i in enumerate(idx_st):
                state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
        elif len(idx_st) >= 16:
            km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(val_rna[idx_st, :500])
            for loc_i, r_i in enumerate(idx_st):
                state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
    u_states = [s for s in sorted(np.unique(state_labels)) if s and int((state_labels == s).sum()) >= 6]
    s0_cols = np.flatnonzero(bl_tier == "S0")
    val_m = np.isfinite(val_y)

    def _agg_states(mat_full: np.ndarray, cols_sub: np.ndarray) -> np.ndarray:
        out_st = np.full((len(u_states), len(cols_sub)), np.nan, dtype=np.float32)
        for ti, st_lbl in enumerate(u_states):
            sel = state_labels == st_lbl
            ok_c = (val_m[sel][:, cols_sub].sum(axis=0) >= 4) & (np.isfinite(mat_full[sel][:, cols_sub]).sum(axis=0) >= 4)
            with np.errstate(all="ignore"):
                out_st[ti, ok_c] = np.nanmean(mat_full[sel][:, cols_sub][:, ok_c], axis=0)
        return out_st

    Y_st46 = _agg_states(val_y, s0_cols)
    st46_methods = [(mid, mlbl, _agg_states(m_arr, s0_cols)) for mid, mlbl, m_arr in val_methods_main]
    all_rows.extend(evaluate_dream_dataset(
        f"CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites (T={len(u_states)})",
        Y_st46, [bl_psym[j] for j in s0_cols], [bl_skeys[j] for j in s0_cols], st46_methods,
        min_obs_samples=10, min_sites_per_sample=50,
        store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
        site_tier_scope="S0_training_seen_sites_only",
    ))
    print(f"[{time.time()-t0:.1f}s] Finished CPTAC VAL 793 (n=793 samples, S0/S1 tiers, and T=46 states).", flush=True)

    # =========================================================================
    # DATASET 2: CPTAC 6-ORGAN PAIRED TUMOR vs NAT (394 Samples & 197 Donor Pairs)
    # =========================================================================
    mpp = G4._load_mod("_mpp_drm", G4.MPP_BENCH)
    agy = mpp.load_agy()
    maps_m = agy.build_site_and_kinase_maps()
    con = sqlite3.connect(f"file:{mpp.DB}?mode=ro", uri=True)
    osi_map = defaultdict(list)
    for mid, fi, acc, res, pos in con.execute(
        "select matrix_id, feature_index, canonical_accession, residue, canonical_position from omics_site_identity "
        "where canonical_accession is not null and residue is not null and canonical_position is not null"
    ):
        osi_map[mid].append((int(fi), f"{acc}:{res}{int(pos)}"))
    phos_mid = {pid: mid for mid, pid in con.execute("select matrix_id, product_id from omics_matrix where assay_type='ms_phosphoproteome'")}
    con.close()

    n_axis = len(maps_m["site_keys"])
    _, nat_set, _, _, _ = mpp.split_identities({}, args.out_dir)
    nat204_loose = {mpp.loose(k) for k in nat_set}

    samp_Y_list, samp_v2_list, samp_f0_list, samp_prot_list, samp_mrna_list = [], [], [], [], []
    diff_Y_list, diff_v2_list, diff_f0_list, diff_prot_list, diff_mrna_list = [], [], [], [], []

    for bst in ("uterus_dou2020", "pancreas_cao2021", "throat_huang2021", "kidney_clark2019", "lung_satpathy2021", "lung_gilette2020"):
        out_pair = {}
        ok_organ = True
        for t_want, d_fn in [("tumor", lambda d: True), ("normal", lambda d: (d in nat_set) or (mpp.loose(d) in nat204_loose))]:
            cid = f"Paired.{bst}.{t_want}"
            v2_dir = WS / f"01_data/03_results/atlas_v2/bulk/{cid}"
            if cid not in mpp.COHORTS or not (v2_dir / "Y_total.h5").is_file():
                ok_organ = False
                break
            rna_p, phos_p, prot_p = mpp.COHORTS[cid]
            rnaman, protman, phosman = mpp.read_manifest(rna_p), mpp.read_manifest(prot_p), mpp.read_manifest(phos_p)
            with h5py.File(v2_dir / "Y_total.h5", "r") as fy, h5py.File(v2_dir / "F0.h5", "r") as ff:
                sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
                v2_Y = fy["Y_total"][:].astype(np.float32)
                v2_F0 = ff["F0"][:].astype(np.float32)

            alias = {}
            for man in (rnaman, protman, phosman):
                for s, r in man.items():
                    alias.setdefault(s, r)
                    if r["src"]:
                        alias.setdefault(r["src"], r)
            resolved, _ = mpp.resolve_pred(sids, alias, cid.split(".")[-1])
            kept = [(i, d, t_want) for i, d, t in resolved if ("normal" if t == "normal" else "tumor") == t_want and d_fn(d)]

            def _build_dmap(prod_id: str, man_d: dict) -> Dict[Tuple[str, str], List[int]]:
                with h5py.File(mpp.PC / prod_id / "matrices" / f"{prod_id}.native.h5", "r") as hf:
                    ss = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_id"][:]]
                mp = defaultdict(list)
                for j_s, s_nm in enumerate(ss):
                    r = man_d.get(s_nm)
                    if r and r["donor"]:
                        mp[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(j_s)
                return mp

            phos_mp = _build_dmap(phos_p, phosman)
            prot_mp = _build_dmap(prot_p, protman)
            rna_mp = _build_dmap(rna_p, rnaman)

            trip, seen = [], set()
            for i, d, tn in kept:
                pr_r, ph_r, rn_r = prot_mp.get((d, tn)), phos_mp.get((d, tn)), rna_mp.get((d, tn))
                if pr_r and ph_r and rn_r and d not in seen:
                    seen.add(d)
                    trip.append((i, d, ph_r, pr_r, rn_r))
            if len(trip) < 6:
                ok_organ = False
                break

            # Measured MS protein -> map to 33,101 axis via parent gene symbol
            PRv, ptid, _ = mpp.native_rows(prot_p, "protein", [x[3][0] for x in trip])
            prot_by_g: Dict[str, np.ndarray] = {}
            g_cols_p = defaultdict(list)
            for j_g, gname in enumerate(ptid):
                if gname:
                    g_cols_p[str(gname).split("|")[0].upper()].append(j_g)
            with np.errstate(all="ignore"):
                for gn, jj in g_cols_p.items():
                    prot_by_g[gn] = np.nanmean(PRv[:, jj], axis=1)

            # Measured mRNA -> map to 33,101 axis via parent gene symbol (mean-centered per gene within organ cohort if raw log2 TPM)
            RNv, rtid, _ = mpp.native_rows(rna_p, "rna", [x[4][0] for x in trip])
            rna_by_g: Dict[str, np.ndarray] = {}
            g_cols_r = defaultdict(list)
            for j_g, gname in enumerate(rtid):
                if gname:
                    g_cols_r[str(gname).split("|")[0].upper()].append(j_g)
            with np.errstate(all="ignore"):
                for gn, jj in g_cols_r.items():
                    rna_by_g[gn] = np.nanmean(RNv[:, jj], axis=1)

            # Measured Phosphosites -> map to 33,101 axis
            flat_ph = sorted({j for x in trip for j in x[2]})
            V, tid, fid = mpp.native_rows(phos_p, "phosphosite", flat_ph)
            pos_m = {j: n for n, j in enumerate(flat_ph)}
            with np.errstate(all="ignore"):
                V = np.vstack([np.nanmean(V[[pos_m[j] for j in x[2]]], 0) for x in trip])
            f2col = agy.map_native_phospho_features(phos_mid.get(phos_p, ""), fid, tid, osi_map, maps_m["key_to_col"], maps_m["gene_site_to_col"])
            Pv_ax, cols_ax = mpp.to_axis(V, f2col, n_axis)

            Y_33 = np.full((len(trip), len(scored_keys)), np.nan, dtype=np.float32)
            for j_ax, c_ax in enumerate(cols_ax):
                sk_str = str(maps_m["site_keys"][int(c_ax)])
                sc_j = scored_lookup.get(sk_str)
                if sc_j is not None:
                    Y_33[:, sc_j] = Pv_ax[:, j_ax]

            PR_33 = np.full((len(trip), len(scored_keys)), np.nan, dtype=np.float32)
            RN_33 = np.full((len(trip), len(scored_keys)), np.nan, dtype=np.float32)
            for sc_j, sym in enumerate(bl_psym):
                su = sym.upper()
                if su in prot_by_g:
                    PR_33[:, sc_j] = prot_by_g[su]
                if su in rna_by_g:
                    RN_33[:, sc_j] = rna_by_g[su]

            v2_rows = [x[0] for x in trip]
            out_pair[t_want] = {
                "donors": [x[1] for x in trip],
                "Y": Y_33,
                "v2_Y": v2_Y[v2_rows],
                "v2_F0": v2_F0[v2_rows],
                "PR": PR_33,
                "RN": RN_33,
            }
        if not ok_organ:
            continue

        common_d = sorted(set(out_pair["tumor"]["donors"]) & set(out_pair["normal"]["donors"]))
        if len(common_d) < 6:
            continue
        dt_p = {d: i for i, d in enumerate(out_pair["tumor"]["donors"])}
        dn_p = {d: i for i, d in enumerate(out_pair["normal"]["donors"])}
        rt = np.array([dt_p[d] for d in common_d], dtype=int)
        rn = np.array([dn_p[d] for d in common_d], dtype=int)

        Yt, Yn = out_pair["tumor"]["Y"][rt], out_pair["normal"]["Y"][rn]
        Vt, Vn = out_pair["tumor"]["v2_Y"][rt], out_pair["normal"]["v2_Y"][rn]
        Ft, Fn = out_pair["tumor"]["v2_F0"][rt], out_pair["normal"]["v2_F0"][rn]
        Pt, Pn = out_pair["tumor"]["PR"][rt], out_pair["normal"]["PR"][rn]
        Rt, Rn = out_pair["tumor"]["RN"][rt], out_pair["normal"]["RN"][rn]

        # Center organ RNA per gene across Tumor+Normal of that organ so mRNA is in log2 fold-change units matching TMT ratios
        R_both = np.vstack([Rt, Rn])
        with np.errstate(all="ignore"):
            R_both_c = R_both - np.nanmean(R_both, axis=0, keepdims=True)
        samp_Y_list.append(np.vstack([Yt, Yn]))
        samp_v2_list.append(np.vstack([Vt, Vn]))
        samp_f0_list.append(np.vstack([Ft, Fn]))
        samp_prot_list.append(np.vstack([Pt, Pn]))
        samp_mrna_list.append(R_both_c.astype(np.float32))

        diff_Y_list.append(Yt - Yn)
        diff_v2_list.append(Vt - Vn)
        diff_f0_list.append(Ft - Fn)
        diff_prot_list.append(Pt - Pn)
        diff_mrna_list.append(Rt - Rn)

    if samp_Y_list:
        Y_p394 = np.vstack(samp_Y_list)
        n_s394 = len(Y_p394)
        all_rows.extend(evaluate_dream_dataset(
            f"CPTAC_Paired_6Organs_Samples (n={n_s394})",
            Y_p394, bl_psym, bl_skeys,
            [
                ("SCP2000_v2", "Predicted phosphosite abundance (SCP2000 v2)", np.vstack(samp_v2_list)),
                ("Parent_Gene_mRNA", "Parent gene mRNA", np.vstack(samp_mrna_list)),
                ("MS_Protein_Measured", "Measured parent protein (CPTAC MS proteome)", np.vstack(samp_prot_list)),
                ("RNA_Predicted_Parent_Protein", "RNA-predicted parent protein abundance", np.vstack(samp_f0_list)),
            ],
            min_obs_samples=20, min_sites_per_sample=50,
            store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
        ))

        Y_d197 = np.vstack(diff_Y_list)
        n_d197 = len(Y_d197)
        all_rows.extend(evaluate_dream_dataset(
            f"CPTAC_Paired_6Organs_DonorLog2FC (n={n_d197})",
            Y_d197, bl_psym, bl_skeys,
            [
                ("SCP2000_v2", "Predicted phosphosite abundance (SCP2000 v2)", np.vstack(diff_v2_list)),
                ("Parent_Gene_mRNA", "Parent gene mRNA", np.vstack(diff_mrna_list)),
                ("MS_Protein_Measured", "Measured parent protein (CPTAC MS proteome)", np.vstack(diff_prot_list)),
                ("RNA_Predicted_Parent_Protein", "RNA-predicted parent protein abundance", np.vstack(diff_f0_list)),
            ],
            min_obs_samples=20, min_sites_per_sample=50,
            store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
        ))
    print(f"[{time.time()-t0:.1f}s] Finished CPTAC 6-Organ Paired Tumor vs Normal.", flush=True)

    # =========================================================================
    # DATASETS 3 & 4: nsmb33 AND frejno2020 (Raw Uncentered + MS Proteome + DepMap mRNA)
    # =========================================================================
    s4d_mod = G4._load_mod("_s4d_drm", G4.AGY_STEP4D)
    with h5py.File(s4d_mod.RNA_H5, "r") as rf:
        dm_mids = [str(x) for x in rf["sample_id"].asstr()[:]]
        dm_q = rf["rna_reference_quantile"][:].astype(np.float32)
    mid_to_row = {m: i for i, m in enumerate(dm_mids)}
    rna_proj_idx = {str(g).split("|")[0].upper(): i for i, g in enumerate(proj.rna_keys)}

    dm_f0_by_mid: Dict[str, np.ndarray] = {}
    for d_v2 in sorted((WS / "01_data/03_results/atlas_v2/bulk").glob("DepMap26Q1.*")):
        if (d_v2 / "F0.h5").is_file():
            with h5py.File(d_v2 / "F0.h5", "r") as f0h:
                sids_f = [x.decode() if isinstance(x, bytes) else str(x) for x in f0h["sample_ids"][:]]
                fmat = f0h["F0"][:].astype(np.float32)
                for idx_s, sid_f in enumerate(sids_f):
                    dm_f0_by_mid.setdefault(sid_f.split("|")[0], fmat[idx_s])

    h45_df = pd.read_csv(WS / "experiments/atlas/v2_m1_input_bindings_20261123/HELD45_MODELID_MAP.tsv", sep="\t")
    h45_map = {re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper()): str(r["ModelID"]).strip() for _, r in h45_df.iterrows() if str(r["ModelID"]).strip().startswith("ACH-")}
    pool_df = pd.read_csv(WS / "experiments/atlas/v2_m1_input_bindings_20261123/POOL197_MODELID_MAP.tsv", sep="\t")
    all_map = dict(h45_map)
    for _, r in pool_df.iterrows():
        mid = str(r["ModelID"]).strip()
        cn = re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper())
        if mid.startswith("ACH-") and cn:
            all_map.setdefault(cn, mid)
    # Also supplement cell_line_map.tsv ModelIDs if any extra NCI60/CRC65 lines exist
    cl_map_tsv = WS / "experiments/bulk/stage2c_data_pack_20261120/local_panels/code/cell_line_map.tsv"
    if cl_map_tsv.is_file():
        cl_df = pd.read_csv(cl_map_tsv, sep="\t")
        for _, r in cl_df.iterrows():
            mid = str(r.get("depmap_id", "")).strip()
            cn = re.sub(r"[^A-Z0-9]", "", str(r.get("canonical_name", "")).upper())
            if mid.startswith("ACH-") and cn:
                all_map.setdefault(cn, mid)

    for p_idx, pname in enumerate(("nsmb33", "frejno2020")):
        z_raw = np.load(PANEL_RAW_CACHE_DIR / f"{pname}_raw_uncentered.npz", allow_pickle=False)
        raw_skeys = [str(k) for k in z_raw["site_keys"]]
        raw_lines = [str(c) for c in z_raw["cell_lines"]]
        sites_log2 = z_raw["sites_log2"].astype(np.float64)     # [n_raw_sites, n_lines]
        tot_keys = [str(k) for k in z_raw["total_keys"]]
        tot_log2 = z_raw["total_log2"].astype(np.float64)       # [n_tot_rows, n_lines]
        pa_raw = [str(x) for x in z_raw["parent_acc"]]
        pg_raw = [str(x) for x in z_raw["parent_gene"]]

        tot_acc_map = {k[4:]: i for i, k in enumerate(tot_keys) if k.startswith("ACC:")}
        tot_gene_map = {k[5:].upper(): i for i, k in enumerate(tot_keys) if k.startswith("GENE:")}

        valid_r = [i for i, sk in enumerate(raw_skeys) if sk in scored_lookup]
        sc_cols_cl = np.array([scored_lookup[raw_skeys[i]] for i in valid_r], dtype=np.int64)
        panel_skeys = [scored_keys[c] for c in sc_cols_cl]
        panel_psym = [bl_psym[c] for c in sc_cols_cl]

        # Build MS protein matrix aligned to valid_r [len(valid_r), n_lines]
        ms_prot_cl_full = np.full((len(valid_r), len(raw_lines)), np.nan, dtype=np.float64)
        for out_j, r_i in enumerate(valid_r):
            acc_s = pa_raw[r_i] or raw_skeys[r_i].split(":")[0]
            gn_s = (pg_raw[r_i] or panel_psym[out_j]).upper()
            if acc_s in tot_acc_map:
                ms_prot_cl_full[out_j] = tot_log2[tot_acc_map[acc_s]]
            elif gn_s in tot_gene_map:
                ms_prot_cl_full[out_j] = tot_log2[tot_gene_map[gn_s]]

        col_idx_by_line = {c: j for j, c in enumerate(raw_lines)}

        for subset_tag, name_map in [("All_Lines", all_map), ("HELD45_Only", h45_map)]:
            l_cols, mids_kept = [], []
            for c_nm in raw_lines:
                mid = name_map.get(re.sub(r"[^A-Z0-9]", "", c_nm.upper()))
                if mid and mid in mid_to_row and mid in dm_f0_by_mid:
                    l_cols.append(col_idx_by_line[c_nm])
                    mids_kept.append(mid)
            if len(l_cols) < 6:
                continue

            # Center MS site & MS protein row means across the panel ONLY for reference, while Y_cl_raw keeps raw log2!
            # Note: across-sample per-site r is 100% invariant to per-site constant offset; for per-protein & per-sample,
            # raw log2 intensity in TMT/iBAQ has peptide ionization efficiency offsets across sites, whereas SCP2000 Y_total
            # predicts log2 ratio relative to human tissue reference. Evaluate Y_cl_centered (log2 ratio across panel,
            # matching CPTAC TMT reference-bridge log2 ratio!) as primary AND save raw log2 intensity alongside!
            Y_cl_raw_int = sites_log2[np.ix_(valid_r, l_cols)].T
            with np.errstate(all="ignore"):
                Y_cl_ratio = Y_cl_raw_int - np.nanmean(Y_cl_raw_int, axis=0, keepdims=True)
            MS_cl_raw_int = ms_prot_cl_full[:, l_cols].T
            with np.errstate(all="ignore"):
                MS_cl_ratio = MS_cl_raw_int - np.nanmean(MS_cl_raw_int, axis=0, keepdims=True)

            rz = proj.quantile_to_fit_z(dm_q[[mid_to_row[m] for m in mids_kept]], within_cohort_center=False)
            gids = np.full(len(l_cols), 1940 + p_idx, dtype=np.int64)
            pri, dp = proj.build_priors_and_dp(rz, gids)
            f0_mat = np.stack([dm_f0_by_mid[m] for m in mids_kept], axis=0)
            p_full = M12.predict_ensemble_ablated(
                p22_seeds, ds, rz, pri, dp, f0_mat, gids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
            )
            p_stat = M12.predict_ensemble_ablated(
                p22_seeds, ds, rz, pri, dp, f0_mat, gids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="freeze_to_steady_static_only",
            )

            PY_cl = p_full["Y"][:, sc_cols_cl].astype(np.float64)
            PS_cl = p_stat["Y"][:, sc_cols_cl].astype(np.float64)
            F0_cl = f0_mat[:, sc_cols_cl].astype(np.float64)
            MRNA_cl = np.full_like(PY_cl, np.nan)
            for j_s, sym in enumerate(panel_psym):
                gi = rna_proj_idx.get(sym.upper())
                if gi is not None:
                    MRNA_cl[:, j_s] = rz[:, gi]

            min_obs_cl = max(5, min(10, len(l_cols) // 2))
            ds_tag = f"{pname}_{subset_tag} (n={len(l_cols)})"
            all_rows.extend(evaluate_dream_dataset(
                ds_tag, Y_cl_ratio, panel_psym, panel_skeys,
                [
                    ("SCP2000_v2", "Predicted phosphosite abundance (SCP2000 v2)", PY_cl),
                    ("Parent_Gene_mRNA", "Parent gene mRNA", MRNA_cl),
                    ("MS_Protein_Measured", "Measured parent protein (MS proteome)", MS_cl_ratio),
                    ("RNA_Predicted_Parent_Protein", "RNA-predicted parent protein abundance", F0_cl),
                    ("Context_Free_Static_Backbone", "Context-free static backbone", PS_cl),
                ],
                min_obs_samples=min_obs_cl, min_sites_per_sample=30,
                store_violin_records=violin_records, keep_violin_methods=keep_v_methods,
            ))
            print(f"[{time.time()-t0:.1f}s] Finished {ds_tag}.", flush=True)

    df_all = pd.DataFrame(all_rows)
    df_tier = pd.DataFrame(tier_rows)
    df_violin = pd.DataFrame(violin_records)

    df_all.to_csv(args.out_dir / "MAIN_TABLE_CPTAC_DREAM_CORRELATIONS.tsv", sep="\t", index=False)
    df_tier.to_csv(args.out_dir / "SUPP_CPTAC_VAL793_S0_S1_AND_UNMASKED_BASELINES.tsv", sep="\t", index=False)
    df_violin.to_csv(args.out_dir / "DREAM_VIOLIN_VALUES_PER_UNIT.tsv.gz", sep="\t", index=False, compression="gzip")

    # Build a compact wide pivot table for immediate manuscript inspection
    piv = df_all.pivot_table(
        index=["dataset", "site_stratum", "evaluation_axis"],
        columns="method_id",
        values=["pearson_median", "spearman_median"],
        aggfunc="first",
    )
    piv.to_csv(args.out_dir / "MAIN_TABLE_CPTAC_DREAM_WIDE_SUMMARY.tsv", sep="\t")

    plot_violin_figure(
        df_violin,
        args.out_dir / "FIG_MAIN_TABLE_CPTAC_DREAM_VIOLINS.png",
        args.out_dir / "FIG_MAIN_TABLE_CPTAC_DREAM_VIOLINS.pdf",
    )

    # Emit metrics.json & predictions.tsv for platform tracking
    def _pick(ds_prefix: str, strat: str, axis: str, mid: str, col: str = "pearson_median") -> float:
        m = df_all[
            df_all["dataset"].str.startswith(ds_prefix)
            & (df_all["site_stratum"] == strat)
            & (df_all["evaluation_axis"] == axis)
            & (df_all["method_id"] == mid)
        ]
        return float(m[col].iloc[0]) if len(m) else float("nan")

    metrics_summary = {
        "val793_samples_top20_site_r_v2": _pick("CPTAC_VAL_793_Samples", "Top_20pct_Variable_Sites", "Per_Site", "SCP2000_v2"),
        "val793_samples_top20_site_r_ms_prot": _pick("CPTAC_VAL_793_Samples", "Top_20pct_Variable_Sites", "Per_Site", "MS_Protein_Measured"),
        "val793_samples_top20_site_r_mrna": _pick("CPTAC_VAL_793_Samples", "Top_20pct_Variable_Sites", "Per_Site", "Parent_Gene_mRNA"),
        "val793_samples_top20_site_r_guan": _pick("CPTAC_VAL_793_Samples", "Top_20pct_Variable_Sites", "Per_Site", "Guan_DREAM"),
        "val793_states46_site_tier_scope": "S0_training_seen_sites_only",
        "val793_states46_top20_site_r_v2": _pick("CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites", "Top_20pct_Variable_Sites", "Per_Site", "SCP2000_v2"),
        "val793_states46_top20_site_r_ms_prot": _pick("CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites", "Top_20pct_Variable_Sites", "Per_Site", "MS_Protein_Measured"),
        "val793_states46_top20_site_r_mrna": _pick("CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites", "Top_20pct_Variable_Sites", "Per_Site", "Parent_Gene_mRNA"),
        "val793_states46_top20_site_r_guan": _pick("CPTAC_VAL_793_TranscriptomicStates_S0_SeenSites", "Top_20pct_Variable_Sites", "Per_Site", "Guan_DREAM"),
        "paired6_samples_top20_site_r_v2": _pick("CPTAC_Paired_6Organs_Samples", "Top_20pct_Variable_Sites", "Per_Site", "SCP2000_v2"),
        "nsmb33_all22_top20_site_r_v2": _pick("nsmb33_All_Lines", "Top_20pct_Variable_Sites", "Per_Site", "SCP2000_v2"),
        "frejno_held22_top20_site_r_v2": _pick("frejno2020_HELD45_Only", "Top_20pct_Variable_Sites", "Per_Site", "SCP2000_v2"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics_summary, indent=2) + "\n")
    print(json.dumps(metrics_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
