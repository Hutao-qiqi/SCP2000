#!/usr/bin/env python3
"""Decode genome-wide Replogle Perturb-seq screens into calibrated virtual phosphoproteomes and validate against decryptM mass spectrometry.

Applies uncentered float32 ensemble inference with gemgroup depth de-trending and heteroscedastic cell-count variance calibration fitted on core non-targeting controls across K562 and RPE1 screens. This constructs a statistically calibrated atlas linking genetic knockdowns to predicted kinase and phosphosite shifts.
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
import torch
torch.set_num_threads(max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v2_inference as V2I
from shared_program.scripts import eval_v2_4d_gate as G4

DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"
REPLOGLE_DIR = WS / "01_data/01_raw/perturb_seq/replogle_2022_figshare20029387"
DECRYPTM_DIR = WS / "01_data/phospho_perturbation/intermediate/20260911_decryptm_bcrabl_expanded"
DEFAULT_OUT = WS / "experiments/bulk/perturbseq_virtual_phospho_20261129"


def bh_fdr_vec(pvals: np.ndarray) -> np.ndarray:
    flat = np.asarray(pvals, dtype=np.float64).ravel()
    out = np.full_like(flat, np.nan)
    ok = np.isfinite(flat)
    if not ok.any():
        return out.reshape(pvals.shape)
    pv = np.clip(flat[ok], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    rk = pv[order] * m / np.arange(1, m + 1, dtype=np.float64)
    rk = np.minimum.accumulate(rk[::-1])[::-1]
    res = np.empty_like(pv)
    res[order] = np.clip(rk, 0.0, 1.0)
    out[ok] = res
    return out.reshape(pvals.shape)


def parse_replogle_obs_id(obs_id: str) -> Tuple[str, bool]:
    s = str(obs_id).strip()
    if "non-targeting" in s.lower():
        return "NON_TARGETING", True
    parts = s.split("_")
    if len(parts) >= 2:
        return parts[1].strip().upper(), False
    return s.upper(), False


def compute_ksea_422_fast(site_mat: np.ndarray, kin_cols_422: Sequence[Optional[np.ndarray]]) -> np.ndarray:
    N = site_mat.shape[0]
    out = np.full((N, len(kin_cols_422)), np.nan, dtype=np.float32)
    X = site_mat.astype(np.float64, copy=False)
    fin = np.isfinite(X)
    cnt = fin.sum(axis=1)
    ok_r = cnt >= 50
    if not ok_r.any():
        return out
    sub = X[ok_r]
    f_sub = fin[ok_r]
    mu = np.where(f_sub, sub, 0.0).sum(axis=1) / cnt[ok_r]
    var = np.where(f_sub, (sub - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1)
    sd = np.sqrt(np.maximum(var, 1e-12))
    rows_ok = np.flatnonzero(ok_r)
    for j, cols in enumerate(kin_cols_422):
        if cols is None or len(cols) < 5:
            continue
        vv = sub[:, cols]
        fv = np.isfinite(vv)
        nv = fv.sum(axis=1)
        gd = (nv >= 5) & (sd > 1e-8)
        if gd.any():
            mv = np.where(fv[gd], vv[gd], 0.0).sum(axis=1) / nv[gd]
            zv = (mv - mu[gd]) * np.sqrt(nv[gd].astype(np.float64)) / sd[gd]
            out[rows_ok[gd], j] = zv.astype(np.float32)
    return out


def build_gemgroup_design(obs: pd.DataFrame, core_nt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Construct gemgroup-depth stratum dummy matrix + smooth technical lane covariates strictly orthogonal to biological UMI shift."""
    umi_unf = obs["UMI_count_unfiltered"].to_numpy(dtype=np.float64)
    z_gem = obs["z_gemgroup_UMI"].to_numpy(dtype=np.float64)
    te_rat = obs["TE_ratio"].to_numpy(dtype=np.float64)

    ok_fit = np.isfinite(umi_unf) & np.isfinite(z_gem) & (~core_nt)
    if ok_fit.sum() >= 20 and np.var(z_gem[ok_fit]) > 1e-8:
        slope = float(np.cov(umi_unf[ok_fit], z_gem[ok_fit])[0, 1] / np.var(z_gem[ok_fit]))
    else:
        slope = 0.0
    gem_umi = umi_unf - slope * z_gem
    gem_umi = np.where(np.isfinite(gem_umi), gem_umi, np.nanmedian(gem_umi[core_nt]))
    te_clean = np.where(np.isfinite(te_rat), te_rat, np.nanmedian(te_rat[core_nt]))

    n_nt = int(core_nt.sum())
    n_strata = min(8, max(2, n_nt // 35))
    qs = np.linspace(0.0, 100.0, n_strata + 1)[1:-1]
    cuts = np.percentile(gem_umi[core_nt], qs) if len(qs) > 0 else np.array([])
    strata = np.digitize(gem_umi, cuts)

    g_std = (gem_umi - np.mean(gem_umi[core_nt])) / max(float(np.std(gem_umi[core_nt])), 1e-6)
    t_std = (te_clean - np.mean(te_clean[core_nt])) / max(float(np.std(te_clean[core_nt])), 1e-6)
    g_std = np.clip(g_std, -4.0, 4.0)
    t_std = np.clip(t_std, -4.0, 4.0)

    cols = [np.ones(len(obs), dtype=np.float64)]
    for b in range(1, n_strata):
        cols.append((strata == b).astype(np.float64))
    cols.append(g_std)
    cols.append(t_std)
    X_batch = np.column_stack(cols)
    return X_batch, strata


def calibrate_readout_matrix(
    mat: np.ndarray,
    core_nt: np.ndarray,
    ncells: np.ndarray,
    X_batch: np.ndarray,
    cnv_z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Gemgroup-stratified baseline regression + cell-count heteroscedastic variance calibration (`sigma_0^2 + sigma_1^2 / n_i`).
    Returns `(delta_cal, z_cal, sigma_cal, sensor_stats)` where `core_control` LOO z-scores follow `N(0, 1)`.
    """
    Y = mat.astype(np.float64, copy=False)
    N, D = Y.shape
    nt_idx = np.flatnonzero(core_nt)
    n_safe = np.maximum(np.where(np.isfinite(ncells), ncells, np.nanmedian(ncells[core_nt])), 2.0)

    with np.errstate(all="ignore"):
        mu_raw = np.nanmean(Y[nt_idx], axis=0, keepdims=True)
        sd_raw = np.maximum(np.nanstd(Y[nt_idx], axis=0, ddof=1, keepdims=True), 1e-5)
    z_nt_raw = (Y[nt_idx] - mu_raw) / sd_raw

    has_nan = np.isnan(Y).any()
    if has_nan:
        col_med = np.nanmedian(Y[nt_idx], axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        Y_clean = np.where(np.isfinite(Y), Y, col_med[None, :])
    else:
        Y_clean = Y

    Xb_nt = X_batch[nt_idx]
    P = Xb_nt.shape[1]
    reg = np.zeros((P, P), dtype=np.float64)
    for p_i in range(1, P):
        reg[p_i, p_i] = 1.0
    gram_inv = np.linalg.inv(Xb_nt.T @ Xb_nt + reg)
    beta = gram_inv @ (Xb_nt.T @ Y_clean[nt_idx])
    hat_diag = np.clip(np.sum((Xb_nt @ gram_inv) * Xb_nt, axis=1), 0.0, 0.85)

    pred_bg = X_batch @ beta
    delta = Y_clean - pred_bg
    res_nt_loo = delta[nt_idx] / (1.0 - hat_diag[:, None])

    clean_var_nt = np.abs(np.where(np.isfinite(cnv_z[nt_idx]), cnv_z[nt_idx], 0.0)) <= 2.5
    if int(clean_var_nt.sum()) < 20:
        clean_var_nt = np.ones(len(nt_idx), dtype=bool)

    r2_fit = res_nt_loo[clean_var_nt] ** 2
    q98 = np.percentile(r2_fit, 98.0, axis=0, keepdims=True)
    r2_win = np.minimum(r2_fit, q98) / 0.9199

    inv_n = 1.0 / n_safe[nt_idx[clean_var_nt]]
    u_mean = float(np.mean(inv_n))
    u_var = max(float(np.var(inv_n)), 1e-12)
    r2_mean = np.mean(r2_win, axis=0)

    cov_u_r2 = np.mean((inv_n[:, None] - u_mean) * (r2_win - r2_mean[None, :]), axis=0)
    sig1_sq_raw = np.maximum(cov_u_r2 / u_var, 0.0)

    eta_max = 0.95 / max(u_mean, 1e-6)
    eta_raw = np.clip(sig1_sq_raw / np.maximum(r2_mean, 1e-12), 0.05 / max(u_mean, 1e-6), eta_max)
    fin_cols = np.isfinite(Y[nt_idx]).sum(axis=0) >= max(10, len(nt_idx) // 2) if has_nan else np.ones(D, dtype=bool)
    eta_med = float(np.median(eta_raw[fin_cols])) if fin_cols.any() else float(np.median(eta_raw))
    w_shrink = 0.65 if len(nt_idx) >= 300 else 0.35
    eta_eb = w_shrink * eta_raw + (1.0 - w_shrink) * eta_med

    sig1_sq = eta_eb * r2_mean
    sig0_sq = np.maximum(r2_mean * (1.0 - eta_eb * u_mean), 0.05 * r2_mean)

    sigma_nt_pre = np.sqrt(np.maximum(sig0_sq[None, :] + sig1_sq[None, :] / n_safe[nt_idx, None], 1e-12))
    z_nt_pre = res_nt_loo / sigma_nt_pre
    mad_scale = np.median(np.abs(z_nt_pre - np.median(z_nt_pre, axis=0, keepdims=True)), axis=0) / 0.67448975
    sd_scale = np.std(np.clip(z_nt_pre, -4.0, 4.0), axis=0, ddof=1) / 0.9779
    cal_factor = np.maximum(0.5 * mad_scale + 0.5 * sd_scale, 0.25)

    sig0_sq_final = sig0_sq * (cal_factor ** 2)
    sig1_sq_final = sig1_sq * (cal_factor ** 2)

    sigma_all = np.sqrt(np.maximum(sig0_sq_final[None, :] + sig1_sq_final[None, :] / n_safe[:, None], 1e-10))
    z_all = delta / sigma_all
    z_nt_cal = res_nt_loo / sigma_all[nt_idx]
    z_all[nt_idx] = z_nt_cal

    if has_nan:
        nan_m = np.isnan(Y)
        delta = np.where(nan_m, np.nan, delta)
        z_all = np.where(nan_m, np.nan, z_all)
        sigma_all = np.where(nan_m, np.nan, sigma_all)
        z_nt_cal = np.where(nan_m[nt_idx], np.nan, z_nt_cal)
        z_nt_raw = np.where(nan_m[nt_idx], np.nan, z_nt_raw)

    nc_nt = n_safe[nt_idx]
    lo_m = nc_nt <= np.percentile(nc_nt, 25.0)
    hi_m = nc_nt >= np.percentile(nc_nt, 75.0)

    def _dist_summary(zmat: np.ndarray, prefix: str) -> Dict[str, float]:
        zf = zmat[np.isfinite(zmat)]
        zlo = zmat[lo_m][np.isfinite(zmat[lo_m])]
        zhi = zmat[hi_m][np.isfinite(zmat[hi_m])]
        if len(zf) == 0:
            return {}
        return {
            f"{prefix}_mean": round(float(np.mean(zf)), 4),
            f"{prefix}_sd": round(float(np.std(zf, ddof=1)), 4),
            f"{prefix}_median_abs_z": round(float(np.median(np.abs(zf))), 4),
            f"{prefix}_q95_abs_z": round(float(np.percentile(np.abs(zf), 95.0)), 4),
            f"{prefix}_q99_abs_z": round(float(np.percentile(np.abs(zf), 99.0)), 4),
            f"{prefix}_frac_gt_196_pct": round(100.0 * float(np.mean(np.abs(zf) >= 1.96)), 3),
            f"{prefix}_frac_gt_300_pct": round(100.0 * float(np.mean(np.abs(zf) >= 3.00)), 4),
            f"{prefix}_low_ncells_sd": round(float(np.std(zlo, ddof=1)), 4) if len(zlo) > 10 else np.nan,
            f"{prefix}_high_ncells_sd": round(float(np.std(zhi, ddof=1)), 4) if len(zhi) > 10 else np.nan,
        }

    sensors = {
        "n_core_controls": int(len(nt_idx)),
        "median_eta_cells": round(float(eta_med), 2),
        **_dist_summary(z_nt_raw, "raw_nt"),
        **_dist_summary(z_nt_cal, "cal_nt"),
    }
    return delta.astype(np.float32), z_all.astype(np.float32), sigma_all.astype(np.float32), sensors


def aggregate_constructs_by_gene(
    kd_rows: np.ndarray,
    target_genes: np.ndarray,
    delta_mat: np.ndarray,
    sigma_mat: np.ndarray,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    gene_to_rows: Dict[str, List[int]] = defaultdict(list)
    for r_i in kd_rows:
        gene_to_rows[str(target_genes[r_i])].append(int(r_i))
    uniq_genes = sorted(gene_to_rows.keys())
    G = len(uniq_genes)
    D = delta_mat.shape[1]
    out_d = np.empty((G, D), dtype=np.float32)
    out_z = np.empty((G, D), dtype=np.float32)

    for gi, g in enumerate(uniq_genes):
        rr = gene_to_rows[g]
        if len(rr) == 1:
            r0 = rr[0]
            d_v = delta_mat[r0]
            s_v = sigma_mat[r0]
            out_d[gi] = d_v
            out_z[gi] = (d_v / np.maximum(s_v, 1e-8)).astype(np.float32)
        else:
            d_sub = delta_mat[rr].astype(np.float64)
            s_sub = sigma_mat[rr].astype(np.float64)
            ok = np.isfinite(d_sub) & np.isfinite(s_sub) & (s_sub > 1e-8)
            w = np.where(ok, 1.0 / np.maximum(s_sub ** 2, 1e-12), 0.0)
            w_sum = w.sum(axis=0)
            num = np.where(ok, w * d_sub, 0.0).sum(axis=0)
            has_w = w_sum > 0
            out_d[gi] = np.where(has_w, num / np.maximum(w_sum, 1e-12), np.nan).astype(np.float32)
            out_z[gi] = np.where(has_w, num / np.sqrt(np.maximum(w_sum, 1e-12)), np.nan).astype(np.float32)
    return uniq_genes, out_d, out_z


def parse_mod_offsets(mod_pep: str) -> List[Tuple[int, str]]:
    res: List[Tuple[int, str]] = []
    aa_idx = -1
    last_aa = ""
    i = 0
    n = len(mod_pep)
    while i < n:
        if mod_pep[i:i + 4] == "(ph)":
            if aa_idx >= 0 and last_aa in ("S", "T", "Y"):
                res.append((aa_idx, last_aa))
            i += 4
        elif mod_pep[i].isalpha():
            aa_idx += 1
            last_aa = mod_pep[i].upper()
            i += 1
        else:
            i += 1
    return res


def map_decryptm_sites(
    site_table_path: Path,
    uniprot_tsv_path: Path,
    scored_key_to_col: Mapping[str, int],
) -> Tuple[List[List[str]], List[List[int]], Dict[str, str]]:
    up = pd.read_csv(uniprot_tsv_path, sep="\t")
    acc_seq: Dict[str, str] = {}
    acc_gene: Dict[str, str] = {}
    gene_accs: Dict[str, List[str]] = defaultdict(list)
    for _, r in up.iterrows():
        acc = str(r["Entry"]).strip()
        seq = str(r["Sequence"]).strip()
        gn = str(r["Gene Names (primary)"]).strip().split()[0].split(";")[0].upper() if pd.notna(r["Gene Names (primary)"]) else ""
        if acc and seq:
            acc_seq[acc] = seq
            if gn:
                acc_gene[acc] = gn
                gene_accs[gn].append(acc)

    st = pd.read_csv(site_table_path, sep="\t")
    dm_to_skeys: List[List[str]] = []
    dm_to_sccols: List[List[int]] = []
    for _, r in st.iterrows():
        pep = str(r["sequence"]).strip().upper()
        offs = parse_mod_offsets(str(r["modified_peptide"]).strip())
        if not pep or not offs:
            dm_to_skeys.append([])
            dm_to_sccols.append([])
            continue
        cands: List[str] = []
        for raw_u in str(r["uniprot_id"]).split(";"):
            u = raw_u.split("-")[0].strip()
            if u in acc_seq and u not in cands:
                cands.append(u)
        if pd.notna(r["molecule"]):
            for mol_part in re.split(r"[/;,\s]+", str(r["molecule"]).strip().upper()):
                for u in gene_accs.get(mol_part, []):
                    if u not in cands:
                        cands.append(u)

        hit_sks: List[str] = []
        best_sks: List[str] = []
        for u in cands:
            pos0 = acc_seq[u].find(pep)
            if pos0 >= 0:
                sks = [f"{u}:{aa}{pos0 + off + 1}" for off, aa in offs]
                if not best_sks:
                    best_sks = sks
                for s in sks:
                    if s in scored_key_to_col and s not in hit_sks:
                        hit_sks.append(s)
        if not hit_sks:
            hit_sks = best_sks
        sc_cols = sorted({scored_key_to_col[s] for s in hit_sks if s in scored_key_to_col})
        dm_to_skeys.append(hit_sks)
        dm_to_sccols.append(sc_cols)
    return dm_to_skeys, dm_to_sccols, acc_gene


def compute_decryptm_ksea_422(
    dm_delta_mat: np.ndarray,
    dm_to_skeys: Sequence[Sequence[str]],
    kin_sk_sets_422: Sequence[Optional[Set[str]]],
    min_subs: int = 5,
) -> np.ndarray:
    sk_to_dm_cols: Dict[str, List[int]] = defaultdict(list)
    for j, sks in enumerate(dm_to_skeys):
        for sk in sks:
            sk_to_dm_cols[sk].append(j)
    uniq_sks = sorted(sk_to_dm_cols.keys())
    sk_pos = {sk: i for i, sk in enumerate(uniq_sks)}
    C_n = dm_delta_mat.shape[0]
    site_mat = np.full((C_n, len(uniq_sks)), np.nan, dtype=np.float64)
    for i_s, sk in enumerate(uniq_sks):
        cols = sk_to_dm_cols[sk]
        if len(cols) == 1:
            site_mat[:, i_s] = dm_delta_mat[:, cols[0]]
        else:
            with np.errstate(all="ignore"):
                site_mat[:, i_s] = np.nanmean(dm_delta_mat[:, cols], axis=1)
    kin_cols: List[Optional[np.ndarray]] = []
    for sk_set in kin_sk_sets_422:
        if not sk_set:
            kin_cols.append(None)
            continue
        c_idx = sorted(sk_pos[s] for s in sk_set if s in sk_pos)
        kin_cols.append(np.asarray(c_idx, dtype=np.int64) if len(c_idx) >= min_subs else None)
    return compute_ksea_422_fast(site_mat.astype(np.float32), kin_cols)


def run_missing_gene_audit(
    runner: V2I.V2Runner,
    h5ad_path: Path,
    depmap_h5_path: Path,
    obs_site_imatinib_k562: np.ndarray,
    is_smoke: bool = False,
) -> List[Dict[str, Any]]:
    adata = ad.read_h5ad(h5ad_path)
    X_raw = np.maximum(np.asarray(adata.X, dtype=np.float32), 0.0)
    obs = adata.obs
    obs_ids = [str(x) for x in obs.index]
    parsed = [parse_replogle_obs_id(oid) for oid in obs_ids]
    t_genes = np.array([p[0] for p in parsed], dtype=object)
    core_nt = obs["core_control"].to_numpy(dtype=bool)
    gene_names = [str(x).strip().upper() for x in adata.var["gene_name"]]

    if is_smoke:
        nt_i = np.flatnonzero(core_nt)[:8]
        kd_i = np.flatnonzero((~core_nt) & np.isin(t_genes, ["BCR", "MTOR", "RPTOR", "CDK1", "PLK1", "AURKB"]))[:6]
        if len(kd_i) < 4:
            kd_i = np.flatnonzero(~core_nt)[:16]
        keep = np.unique(np.concatenate([nt_i, kd_i]))
        X_raw = X_raw[keep]
        t_genes = t_genes[keep]
        core_nt = core_nt[keep]

    row_sums = np.maximum(np.nansum(X_raw, axis=1, keepdims=True), 1.0)
    X_cpm = (X_raw / row_sums * 1e6).astype(np.float32)

    with h5py.File(depmap_h5_path, "r") as hf:
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_id"][:]]
        k562_idx = [i for i, s in enumerate(sids) if "ACH-000551" in s][0]
        q_k562 = hf["rna_reference_quantile"][k562_idx].astype(np.float32)
    z_k562_bulk = runner.proj.quantile_to_fit_z(q_k562[None, :], within_cohort_center=False)[0]
    q_zero = np.interp(np.zeros(len(runner.proj.vocab), dtype=np.float32), runner.proj.src_knots, proj_dst := runner.proj.dst_knots).astype(np.float32)
    z_zero = runner.proj.quantile_to_fit_z(q_zero[None, :], within_cohort_center=False)[0]

    rna_z_default, _ = runner.map_rna_to_fit_z(X_cpm, gene_names, input_kind="cpm", within_cohort_center=False)
    in_vocab = np.zeros(len(runner.proj.vocab), dtype=bool)
    for sym in gene_names:
        s_up = sym.upper()
        ms = runner.proj.aliases.get(s_up, s_up)
        j = runner.proj.gene_lookup.get(ms)
        if j is not None:
            in_vocab[j] = True

    rna_z_zerofill = rna_z_default.copy()
    rna_z_zerofill[:, ~in_vocab] = z_zero[None, ~in_vocab]
    rna_z_depmap = rna_z_default.copy()
    rna_z_depmap[:, ~in_vocab] = z_k562_bulk[None, ~in_vocab]

    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    enz_in_cnt = sum(
        runner.proj.gene_lookup.get(runner.proj.aliases.get(h, h), -1) in set(np.flatnonzero(in_vocab))
        for h in raw_hgnc_422
    )

    gids = np.full(len(rna_z_default), 1899, dtype=np.int64)
    arms_out = {}
    arm_list = [
        ("Default_FitMedian_Imputation (NaN -> fit_z = 0.0)", rna_z_default, np.zeros_like(z_k562_bulk)),
        ("Zero_Count_Imputation (Missing -> CPM = 0.0)", rna_z_zerofill, z_zero),
        ("CellLine_BulkRNA_Anchor (Missing -> DepMap_K562)", rna_z_depmap, z_k562_bulk),
    ]
    if is_smoke:
        arm_list = arm_list[:1]
    for arm_name, rz_mat, bg_vec in arm_list:
        pred = runner.predict(rz_mat, gids, batch_size=256)
        d_kdir = pred["E"] - np.mean(pred["E"][core_nt], axis=0, keepdims=True)
        d_etr = pred["P_pathway"] - np.mean(pred["P_pathway"][core_nt], axis=0, keepdims=True)
        d_ytot = pred["Y"] - np.mean(pred["Y"][core_nt], axis=0, keepdims=True)
        arms_out[arm_name] = {
            "mse_dropped_vs_k562_bulk": round(float(np.mean((bg_vec[~in_vocab] - z_k562_bulk[~in_vocab]) ** 2)), 4),
            "dropped_fit_z_median": round(float(np.median(bg_vec[~in_vocab])), 4),
            "d_kdir": d_kdir,
            "d_etr": d_etr,
            "d_ytot": d_ytot,
        }
        del pred

    ref_arm = arms_out["Default_FitMedian_Imputation (NaN -> fit_z = 0.0)"]
    kd_mask = ~core_nt
    bcr_rows = np.flatnonzero(t_genes == "BCR")
    rows_audit = []
    for arm_name, ao in arms_out.items():
        self_hits, self_tot = 0, 0
        for ki, hk in enumerate(raw_hgnc_422):
            rr = np.flatnonzero(t_genes == hk)
            if len(rr) > 0:
                self_tot += 1
                if float(np.mean(ao["d_kdir"][rr, ki])) < 0:
                    self_hits += 1
        r_kdir = float(np.corrcoef(ref_arm["d_kdir"][kd_mask].ravel(), ao["d_kdir"][kd_mask].ravel())[0, 1])
        r_ytot = float(np.corrcoef(ref_arm["d_ytot"][kd_mask, :2000].ravel(), ao["d_ytot"][kd_mask, :2000].ravel())[0, 1])

        bcr_dir, bcr_r = np.nan, np.nan
        if len(bcr_rows) > 0:
            vy = np.mean(ao["d_ytot"][bcr_rows], axis=0)
            ok_im = np.isfinite(obs_site_imatinib_k562) & (np.abs(obs_site_imatinib_k562) >= 0.5) & np.isfinite(vy)
            if ok_im.sum() >= 10:
                bcr_dir = round(100.0 * float((np.sign(vy[ok_im]) == np.sign(obs_site_imatinib_k562[ok_im])).mean()), 2)
                bcr_r = round(float(stats.pearsonr(vy[ok_im], obs_site_imatinib_k562[ok_im])[0]), 4)

        rows_audit.append({
            "missing_gene_input_policy": arm_name,
            "n_vocab_total": int(len(runner.proj.vocab)),
            "n_genes_measured_in_h5ad": int(in_vocab.sum()),
            "n_genes_unmeasured_in_h5ad": int((~in_vocab).sum()),
            "n_enzymes_422_directly_measured": int(enz_in_cnt),
            "unmeasured_genes_median_fit_z": ao["dropped_fit_z_median"],
            "mse_vs_depmap_k562_bulk_on_unmeasured": ao["mse_dropped_vs_k562_bulk"],
            "self_knockdown_KDIR_decrease_pct": round(100.0 * self_hits / max(self_tot, 1), 2),
            "corr_delta_KDIR_vs_default": round(r_kdir, 5),
            "corr_delta_Ytotal_vs_default": round(r_ytot, 5),
            "k562_BCR_vs_Imatinib_MS_dir_pct_05": bcr_dir,
            "k562_BCR_vs_Imatinib_MS_pearson_r_05": bcr_r,
        })
    return rows_audit


def decode_and_calibrate_screen(
    runner: V2I.V2Runner,
    h5ad_path: Path,
    screen_name: str,
    gid: int,
    raw_hgnc_422: Sequence[str],
    kin_cols_422: Sequence[Optional[np.ndarray]],
    decryptm_target_genes: Set[str],
    overlap_sc_cols: np.ndarray,
    is_smoke: bool = False,
) -> Dict[str, Any]:
    t_s = time.time()
    adata = ad.read_h5ad(h5ad_path)
    X_raw = np.asarray(adata.X, dtype=np.float32)
    min_val = float(np.nanmin(X_raw))
    assert min_val >= -1e-7, f"CRITICAL: {h5ad_path.name} has negative values (min={min_val})!"
    X_raw = np.maximum(X_raw, 0.0)

    obs = adata.obs.copy()
    obs_ids = [str(x) for x in obs.index]
    gene_names = [str(x).strip().upper() for x in adata.var["gene_name"]]
    parsed = [parse_replogle_obs_id(oid) for oid in obs_ids]
    target_genes = np.array([p[0] for p in parsed], dtype=object)
    is_nt_any = np.array([p[1] for p in parsed], dtype=bool)
    core_nt = obs["core_control"].to_numpy(dtype=bool) & np.isfinite(obs["num_cells_filtered"].to_numpy(dtype=np.float64))

    if is_smoke:
        nt_i = np.flatnonzero(core_nt)[:12]
        want_i = np.flatnonzero((~is_nt_any) & np.isin(target_genes, list(decryptm_target_genes)))[:8]
        other_i = np.flatnonzero(~is_nt_any)[:6]
        keep_i = np.unique(np.concatenate([nt_i, want_i, other_i]))
        X_raw = X_raw[keep_i]
        obs = obs.iloc[keep_i].copy()
        obs_ids = [obs_ids[i] for i in keep_i]
        target_genes = target_genes[keep_i]
        is_nt_any = is_nt_any[keep_i]
        core_nt = core_nt[keep_i]

    ncells = obs["num_cells_filtered"].to_numpy(dtype=np.float64)
    fold_expr = obs["fold_expr"].to_numpy(dtype=np.float64)
    cnv_z = obs["cnv_score_z"].to_numpy(dtype=np.float64)

    row_sums = np.maximum(np.nansum(X_raw, axis=1, keepdims=True), 1.0)
    X_cpm = (X_raw / row_sums * 1e6).astype(np.float32)
    del X_raw

    rna_z, rna_audit = runner.map_rna_to_fit_z(X_cpm, gene_names, input_kind="cpm", within_cohort_center=False)
    g_to_col: Dict[str, List[int]] = defaultdict(list)
    for j, gn in enumerate(gene_names):
        g_to_col[gn].append(j)
    log2cpm_422 = np.full((len(obs_ids), len(raw_hgnc_422)), np.nan, dtype=np.float32)
    for k_i, hk in enumerate(raw_hgnc_422):
        if hk in g_to_col:
            cols_g = g_to_col[hk]
            cv = X_cpm[:, cols_g[0]] if len(cols_g) == 1 else np.mean(X_cpm[:, cols_g], axis=1)
            log2cpm_422[:, k_i] = np.log2(np.maximum(cv, 0.0) + 1.0)
    del X_cpm

    n_tot = len(rna_z)
    gids_all = np.full(n_tot, gid, dtype=np.int64)
    f0_all = runner.compute_f0_33k(rna_z)
    priors_all, dp_all = runner.proj.build_priors_and_dp(rna_z, gids_all)
    pred = runner.predict(rna_z, gids_all, f0_33k=f0_all, priors_dp=(priors_all, dp_all), batch_size=256)

    kdir_raw = pred["E"].astype(np.float32)
    ppath_raw = pred["P_pathway"].astype(np.float32)
    ksea_raw = compute_ksea_422_fast(pred["D_shared"], kin_cols_422)

    pred_dist_sensors = {
        "screen": screen_name,
        "gid": gid,
        "n_pseudobulks": int(n_tot),
        "n_core_controls": int(core_nt.sum()),
        "n_rejected_noncore_nt": int((is_nt_any & (~core_nt)).sum()),
        "K_direct_raw_mean": round(float(np.mean(kdir_raw)), 4),
        "K_direct_raw_sd": round(float(np.std(kdir_raw)), 4),
        "P_pathway_raw_mean": round(float(np.mean(ppath_raw)), 4),
        "P_pathway_raw_sd": round(float(np.std(ppath_raw)), 4),
        "Y_total_raw_mean": round(float(np.mean(pred["Y"])), 4),
        "Y_total_raw_sd": round(float(np.std(pred["Y"])), 4),
        "D_shared_raw_mean": round(float(np.mean(pred["D_shared"])), 4),
        "D_shared_raw_sd": round(float(np.std(pred["D_shared"])), 4),
        "F0_raw_mean": round(float(np.mean(f0_all)), 4),
        "F0_raw_sd": round(float(np.std(f0_all)), 4),
        **rna_audit,
    }

    X_batch, _ = build_gemgroup_design(obs, core_nt)

    d_kdir, z_kdir, s_kdir, sens_kdir = calibrate_readout_matrix(kdir_raw, core_nt, ncells, X_batch, cnv_z)
    d_etr, z_etr, s_etr, sens_etr = calibrate_readout_matrix(ppath_raw, core_nt, ncells, X_batch, cnv_z)
    d_ksea, z_ksea, s_ksea, sens_ksea = calibrate_readout_matrix(ksea_raw, core_nt, ncells, X_batch, cnv_z)
    d_mrna, z_mrna, s_mrna, sens_mrna = calibrate_readout_matrix(log2cpm_422, core_nt, ncells, X_batch, cnv_z)

    n_sites_cal_z3 = np.zeros(n_tot, dtype=np.int32)
    y_ov = pred["Y"][:, overlap_sc_cols].astype(np.float32)
    d_ov = pred["D_shared"][:, overlap_sc_cols].astype(np.float32)
    f_ov = f0_all[:, overlap_sc_cols].astype(np.float32)

    d_y_ov, z_y_ov, s_y_ov, sens_y_ov = calibrate_readout_matrix(y_ov, core_nt, ncells, X_batch, cnv_z)
    d_d_ov, z_d_ov, s_d_ov, sens_d_ov = calibrate_readout_matrix(d_ov, core_nt, ncells, X_batch, cnv_z)
    d_f_ov, z_f_ov, s_f_ov, _ = calibrate_readout_matrix(f_ov, core_nt, ncells, X_batch, cnv_z)

    for c0 in range(0, pred["Y"].shape[1], 4096):
        c1 = min(c0 + 4096, pred["Y"].shape[1])
        _, z_yc, _, _ = calibrate_readout_matrix(pred["Y"][:, c0:c1], core_nt, ncells, X_batch, cnv_z)
        n_sites_cal_z3 += (np.abs(z_yc) >= 3.0).sum(axis=1)

    del pred, f0_all, priors_all, dp_all

    kd_rows = np.flatnonzero(~is_nt_any)
    kd_genes, g_d_kdir, g_z_kdir = aggregate_constructs_by_gene(kd_rows, target_genes, d_kdir, s_kdir)
    _, g_d_etr, g_z_etr = aggregate_constructs_by_gene(kd_rows, target_genes, d_etr, s_etr)
    _, g_d_ksea, g_z_ksea = aggregate_constructs_by_gene(kd_rows, target_genes, d_ksea, s_ksea)
    _, g_d_mrna, g_z_mrna = aggregate_constructs_by_gene(kd_rows, target_genes, d_mrna, s_mrna)

    gene_to_kd_rows: Dict[str, List[int]] = defaultdict(list)
    for r_i in kd_rows:
        gene_to_kd_rows[str(target_genes[r_i])].append(int(r_i))

    g_fold_expr = np.array([float(np.nanmean(fold_expr[gene_to_kd_rows[g]])) for g in kd_genes], dtype=np.float32)
    g_ncells_sum = np.array([float(np.nansum(ncells[gene_to_kd_rows[g]])) for g in kd_genes], dtype=np.float32)
    g_n_sites_z3 = np.array([int(np.max(n_sites_cal_z3[gene_to_kd_rows[g]])) for g in kd_genes], dtype=np.int32)

    target_profiles: Dict[str, Dict[str, Any]] = {}
    kd_gene_to_idx = {g: i for i, g in enumerate(kd_genes)}
    for tg in sorted(decryptm_target_genes):
        if tg not in kd_gene_to_idx:
            continue
        gi = kd_gene_to_idx[tg]
        rr = gene_to_kd_rows[tg]
        _, ty_d, ty_z = aggregate_constructs_by_gene(np.array(rr, dtype=int), target_genes, d_y_ov, s_y_ov)
        _, td_d, td_z = aggregate_constructs_by_gene(np.array(rr, dtype=int), target_genes, d_d_ov, s_d_ov)
        _, tf_d, tf_z = aggregate_constructs_by_gene(np.array(rr, dtype=int), target_genes, d_f_ov, s_f_ov)
        target_profiles[tg] = {
            "obs_ids": ";".join(obs_ids[i] for i in rr),
            "fold_expr": float(g_fold_expr[gi]),
            "ncells": float(g_ncells_sum[gi]),
            "d_K_direct": g_d_kdir[gi],
            "z_K_direct": g_z_kdir[gi],
            "d_P_pathway": g_d_etr[gi],
            "z_P_pathway": g_z_etr[gi],
            "d_KSEA": g_d_ksea[gi],
            "z_KSEA": g_z_ksea[gi],
            "d_mRNA": g_d_mrna[gi],
            "z_mRNA": g_z_mrna[gi],
            "d_Y_ov": ty_d[0],
            "z_Y_ov": ty_z[0],
            "d_D_ov": td_d[0],
            "z_D_ov": td_z[0],
            "d_F0_ov": tf_d[0],
            "z_F0_ov": tf_z[0],
        }

    nt_idx = np.flatnonzero(core_nt)
    with np.errstate(all="ignore"):
        z_kdir_nt_raw = ((kdir_raw[nt_idx] - np.mean(kdir_raw[nt_idx], axis=0, keepdims=True)) /
                         np.maximum(np.std(kdir_raw[nt_idx], axis=0, ddof=1, keepdims=True), 1e-5)).astype(np.float32)
    z_kdir_nt_cal = z_kdir[nt_idx].astype(np.float32)

    cal_sensor_rows = [
        {"screen": screen_name, "readout": "K_direct (Full 422-Enzyme Model)", **sens_kdir},
        {"screen": screen_name, "readout": "P_pathway (mRNA-Independent Kinase Activity)", **sens_etr},
        {"screen": screen_name, "readout": "KSEA (Protein-Normalized Phosphosites)", **sens_ksea},
        {"screen": screen_name, "readout": "Y_total (Predicted Phosphosites)", **sens_y_ov},
        {"screen": screen_name, "readout": "D_shared (Protein-Normalized Sites)", **sens_d_ov},
        {"screen": screen_name, "readout": "Kinase_mRNA (log2CPM)", **sens_mrna},
    ]

    print(
        f"[{screen_name}] Decoded & calibrated {n_tot} pseudobulks ({len(kd_genes)} KDs, {int(core_nt.sum())} core_controls) "
        f"in {time.time()-t_s:.1f}s | K_direct NT cal SD={sens_kdir['cal_nt_sd']} (lowN={sens_kdir['cal_nt_low_ncells_sd']}, highN={sens_kdir['cal_nt_high_ncells_sd']})",
        flush=True,
    )
    return {
        "screen": screen_name,
        "gid": gid,
        "pred_dist_sensors": pred_dist_sensors,
        "cal_sensor_rows": cal_sensor_rows,
        "kd_genes": kd_genes,
        "kd_gene_to_idx": kd_gene_to_idx,
        "d_kdir": g_d_kdir,
        "z_kdir": g_z_kdir,
        "d_etr": g_d_etr,
        "z_etr": g_z_etr,
        "d_ksea": g_d_ksea,
        "z_ksea": g_z_ksea,
        "d_mrna": g_d_mrna,
        "z_mrna": g_z_mrna,
        "fold_expr": g_fold_expr,
        "ncells": g_ncells_sum,
        "n_sites_z3": g_n_sites_z3,
        "target_profiles": target_profiles,
        "z_kdir_nt_raw": z_kdir_nt_raw,
        "z_kdir_nt_cal": z_kdir_nt_cal,
        "nt_ncells": ncells[nt_idx].astype(np.float32),
    }


def combine_target_profiles(profiles: Mapping[str, Dict[str, Any]], genes: Sequence[str], weight_by_kd: bool = True) -> Optional[Dict[str, Any]]:
    present = [g for g in genes if g in profiles]
    if not present:
        return None
    if len(present) == 1:
        p = dict(profiles[present[0]])
        p["matched_genes"] = present[0]
        return p
    ws = np.array([
        max(0.05, 1.0 - min(float(profiles[g]["fold_expr"]), 0.95)) if (weight_by_kd and np.isfinite(profiles[g]["fold_expr"])) else 1.0
        for g in present
    ], dtype=np.float64)
    ws = ws / ws.sum()

    out: Dict[str, Any] = {
        "matched_genes": ";".join(present),
        "fold_expr": float(np.sum([w * profiles[g]["fold_expr"] for w, g in zip(ws, present)])),
        "ncells": float(np.sum([profiles[g]["ncells"] for g in present])),
    }
    for k in ("d_K_direct", "z_K_direct", "d_P_pathway", "z_P_pathway", "d_KSEA", "z_KSEA", "d_mRNA", "z_mRNA",
              "d_Y_ov", "z_Y_ov", "d_D_ov", "z_D_ov", "d_F0_ov", "z_F0_ov"):
        stack = np.stack([profiles[g][k] for g in present], axis=0).astype(np.float64)
        is_z = k.startswith("z_")
        with np.errstate(all="ignore"):
            ok = np.isfinite(stack)
            wm = np.where(ok, ws[:, None], 0.0)
            wsum = wm.sum(axis=0)
            wsq = np.sqrt(np.maximum((wm ** 2).sum(axis=0), 1e-12))
            denom = wsq if is_z else np.maximum(wsum, 1e-12)
            out[k] = np.where(wsum > 0, np.where(ok, stack * wm, 0.0).sum(axis=0) / denom, np.nan).astype(np.float32)
    return out


def eval_pair_metrics(pred_vec: np.ndarray, obs_vec: np.ndarray, active_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    ok = np.isfinite(pred_vec) & np.isfinite(obs_vec) & (np.abs(pred_vec) > 1e-8) & (np.abs(obs_vec) > 1e-8)
    if active_mask is not None:
        ok = ok & active_mask
    n = int(ok.sum())
    if n < 5:
        return {"n": n, "dir_pct": np.nan, "binom_p": np.nan, "pearson_r": np.nan, "pearson_p": np.nan, "spearman_r": np.nan}
    pv = pred_vec[ok].astype(np.float64)
    ov = obs_vec[ok].astype(np.float64)
    hits = int((np.sign(pv) == np.sign(ov)).sum())
    bp = float(stats.binomtest(hits, n, 0.5, alternative="greater").pvalue)
    pr, pp = stats.pearsonr(pv, ov) if (np.std(pv) > 1e-8 and np.std(ov) > 1e-8) else (np.nan, np.nan)
    sr = float(stats.spearmanr(pv, ov).statistic) if (np.std(pv) > 1e-8 and np.std(ov) > 1e-8) else np.nan
    return {
        "n": n,
        "dir_pct": round(100.0 * hits / n, 2),
        "binom_p": bp,
        "pearson_r": round(float(pr), 4) if np.isfinite(pr) else np.nan,
        "pearson_p": float(pp) if np.isfinite(pp) else np.nan,
        "spearman_r": round(sr, 4) if np.isfinite(sr) else np.nan,
    }


def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    uniprot_tsv = WS / "reference/uniprot_reviewed_human.tsv"
    depmap_rna_h5 = WS / "01_data/03_results/atlas/bulk/depmap_26q1_frozen_v1/rna_reference_quantile.h5"
    signor_tsv = WS / "01_data/01_raw/site_evidence_sources_20261115/signor/signor_human_all_20261115.tsv"
    kegg_json = WS / "01_data/02_processed/pathway_references_20261129/KEGG_2021_Human.json"
    react_json = WS / "01_data/02_processed/pathway_references_20261129/Reactome_2022.json"
    crispr_csv = WS / "01_data/functional_genomics/raw/depmap_26q1/CRISPRGeneEffect.csv"
    emap_tsv = (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv")

    for fp in (
        args.bundle,
        REPLOGLE_DIR / "K562_gwps_raw_bulk_01.h5ad",
        REPLOGLE_DIR / "K562_essential_raw_bulk_01.h5ad",
        REPLOGLE_DIR / "rpe1_raw_bulk_01.h5ad",
        DECRYPTM_DIR / "tables/comparison_table.tsv",
        DECRYPTM_DIR / "tables/site_table.tsv",
        DECRYPTM_DIR / "tables/source_responses.tsv",
        DECRYPTM_DIR / "arrays/source_responses.npz",
        uniprot_tsv,
        depmap_rna_h5,
        signor_tsv,
        kegg_json,
        react_json,
        crispr_csv,
        emap_tsv,
    ):
        with open(fp, "rb") as fh:
            fh.read(16)

    runner = V2I.V2Runner(bundle_path=args.bundle, ws=WS, code_root=CODE_ROOT, device=args.device)
    emap_df = pd.read_csv(emap_tsv, sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    dup_hgncs = {h for h, cnt in pd.Series(raw_hgnc_422).value_counts().items() if cnt > 1}
    kinases_422 = [
        f"{raw_hgnc_422[i]}_TYR" if bool(r["is_dual_specificity_tyr_channel"]) and raw_hgnc_422[i] in dup_hgncs else raw_hgnc_422[i]
        for i, (_, r) in enumerate(emap_df.iterrows())
    ]

    s3_mod = G4._load_mod("_s3_pseq", G4.AGY_STEP3)
    maps3 = s3_mod.build_site_and_kinase_maps()
    sc_lookup = runner.scored_key_to_col
    kin_to_sc_raw: Dict[str, np.ndarray] = {}
    kin_to_all_sk: Dict[str, Set[str]] = {}
    for kn, edges in maps3["kin_edges"].items():
        ku = str(kn).upper()
        sks_all = {str(maps3["site_keys"][int(c)]) for c in edges if int(c) < len(maps3["site_keys"])}
        if len(sks_all) >= 5:
            kin_to_all_sk[ku] = sks_all
        cols = [sc_lookup[maps3["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps3["site_keys"][int(c)] in sc_lookup]
        if len(cols) >= 5:
            kin_to_sc_raw[ku] = np.asarray(sorted(set(cols)), dtype=np.int64)

    kin_cols_422: List[Optional[np.ndarray]] = []
    kin_sk_sets_422: List[Optional[Set[str]]] = []
    for i, e_nm in enumerate(kdir_names):
        hk = raw_hgnc_422[i]
        kin_cols_422.append(kin_to_sc_raw.get(e_nm, kin_to_sc_raw.get(hk)))
        kin_sk_sets_422.append(kin_to_all_sk.get(e_nm, kin_to_all_sk.get(hk)))

    # STEP 1: decryptM Mapping
    ct_df = pd.read_csv(DECRYPTM_DIR / "tables/comparison_table.tsv", sep="\t")
    dm_npz = np.load(DECRYPTM_DIR / "arrays/source_responses.npz", allow_pickle=True)
    raw_delta = dm_npz["delta"].astype(np.float64)
    valid_m = dm_npz["target_valid_mask"].astype(bool)

    dm_to_skeys, dm_to_sccols, acc_gene = map_decryptm_sites(DECRYPTM_DIR / "tables/site_table.tsv", uniprot_tsv, sc_lookup)

    n_comp = len(ct_df)
    comp_dm_delta = np.full((n_comp, raw_delta.shape[1]), np.nan, dtype=np.float64)
    for ci, row in ct_df.iterrows():
        s_idx = [int(x) for x in str(row["source_indices"]).split(";") if str(x).strip()]
        sub_d = np.where(valid_m[s_idx], raw_delta[s_idx], np.nan)
        with np.errstate(all="ignore"):
            comp_dm_delta[ci] = np.nanmean(sub_d, axis=0)

    sc_to_dm_cols: Dict[int, List[int]] = defaultdict(list)
    for j_dm, scc in enumerate(dm_to_sccols):
        for sc_i in scc:
            sc_to_dm_cols[sc_i].append(j_dm)
    overlap_sc_cols = np.array(sorted(sc_to_dm_cols.keys()), dtype=np.int64)
    overlap_skeys = [str(runner.scored_site_keys[c]) for c in overlap_sc_cols]
    overlap_genes = [acc_gene.get(sk.split(":")[0], runner.uniprot_acc_to_gene.get(sk.split(":")[0], sk.split(":")[0])) for sk in overlap_skeys]
    overlap_residues = [sk.split(":", 1)[1] for sk in overlap_skeys]

    comp_ov_delta = np.full((n_comp, len(overlap_sc_cols)), np.nan, dtype=np.float32)
    for pos_j, sc_i in enumerate(overlap_sc_cols):
        dcols = sc_to_dm_cols[sc_i]
        if len(dcols) == 1:
            comp_ov_delta[:, pos_j] = comp_dm_delta[:, dcols[0]].astype(np.float32)
        else:
            with np.errstate(all="ignore"):
                comp_ov_delta[:, pos_j] = np.nanmean(comp_dm_delta[:, dcols], axis=1).astype(np.float32)

    comp_ksea_ms = compute_decryptm_ksea_422(comp_dm_delta, dm_to_skeys, kin_sk_sets_422, min_subs=5)
    print(f"[decryptM] Mapped {len(overlap_sc_cols)} / 33,101 scored phosphosites across {n_comp} conditions.", flush=True)

    im_hi_idx = ct_df[(ct_df["perturbation"] == "Imatinib") & (ct_df["cell_type"] == "K562") & (ct_df["dose_molar"] >= 1e-7)].index.to_numpy(int)
    obs_im_33k = np.full(33101, np.nan, dtype=np.float32)
    with np.errstate(all="ignore"):
        obs_im_33k[overlap_sc_cols] = np.nanmean(comp_ov_delta[im_hi_idx], axis=0)

    # STEP 2: Missing-Gene Input Audit
    missing_audit_rows = run_missing_gene_audit(
        runner, REPLOGLE_DIR / "K562_essential_raw_bulk_01.h5ad", depmap_rna_h5, obs_im_33k, is_smoke=is_smoke
    )
    pd.DataFrame(missing_audit_rows).to_csv(args.out_dir / "MISSING_GENE_INPUT_AUDIT.tsv", sep="\t", index=False)

    # STEP 3: Decode & Statistically Recalibrate All Three Replogle Screens
    wanted_genes: Set[str] = {
        "ABL1", "BCR", "MTOR", "RPTOR", "RICTOR",
        "AKT1", "AKT2", "AKT3",
        "MAP2K1", "MAP2K2",
        "PIK3CA", "PIK3CB", "PIK3CD", "PIK3R1",
        "EGFR", "ERBB2", "ERBB4",
        "GSK3B", "GSK3A",
        "SRC", "LYN", "YES1", "KIT", "PDGFRB", "FGFR1", "FGFR2",
    }
    for tstr in ct_df["target_genes"].dropna().astype(str):
        for g in re.split(r"[;,/\s]+", tstr):
            if g.strip():
                wanted_genes.add(g.strip().upper())

    sc_gwps = decode_and_calibrate_screen(
        runner, REPLOGLE_DIR / "K562_gwps_raw_bulk_01.h5ad", "K562_GWPS_9866Genes", 1801,
        raw_hgnc_422, kin_cols_422, wanted_genes, overlap_sc_cols, is_smoke=is_smoke,
    )
    sc_k562_ess = decode_and_calibrate_screen(
        runner, REPLOGLE_DIR / "K562_essential_raw_bulk_01.h5ad", "K562_Essential_2057Genes", 1802,
        raw_hgnc_422, kin_cols_422, wanted_genes, overlap_sc_cols, is_smoke=is_smoke,
    )
    sc_rpe1_ess = decode_and_calibrate_screen(
        runner, REPLOGLE_DIR / "rpe1_raw_bulk_01.h5ad", "RPE1_Essential_2393Genes", 1803,
        raw_hgnc_422, kin_cols_422, wanted_genes, overlap_sc_cols, is_smoke=is_smoke,
    )
    screens = [sc_gwps, sc_k562_ess, sc_rpe1_ess]

    pd.DataFrame([s["pred_dist_sensors"] for s in screens]).to_csv(args.out_dir / "PREDICTION_DISTRIBUTION_SENSORS.tsv", sep="\t", index=False)
    pd.DataFrame([r for s in screens for r in s["cal_sensor_rows"]]).to_csv(args.out_dir / "CONTROL_Z_CALIBRATION_SENSORS.tsv", sep="\t", index=False)

    h5_out = args.out_dir / "REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5"
    str_dt = h5py.string_dtype("utf-8")
    with h5py.File(h5_out, "w") as hf:
        hf.attrs["bundle_sha256"] = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
        hf.attrs["uncentered"] = "True"
        hf.attrs["null_calibration"] = "gemgroup_strata_LOO_plus_cellcount_heteroscedastic_WLS_N01"
        hf.create_dataset("kinases_422_hgnc", data=np.array(kinases_422, dtype=object), dtype=str_dt)
        for sc in screens:
            grp = hf.create_group(sc["screen"])
            grp.create_dataset("knockdown_genes", data=np.array(sc["kd_genes"], dtype=object), dtype=str_dt)
            grp.create_dataset("delta_K_direct", data=sc["d_kdir"], compression="gzip", compression_opts=4)
            grp.create_dataset("z_cal_K_direct", data=sc["z_kdir"], compression="gzip", compression_opts=4)
            grp.create_dataset("delta_P_pathway", data=sc["d_etr"], compression="gzip", compression_opts=4)
            grp.create_dataset("z_cal_P_pathway", data=sc["z_etr"], compression="gzip", compression_opts=4)
            grp.create_dataset("delta_KSEA_protNorm", data=sc["d_ksea"], compression="gzip", compression_opts=4)
            grp.create_dataset("z_cal_KSEA_protNorm", data=sc["z_ksea"], compression="gzip", compression_opts=4)
            grp.create_dataset("delta_kinase_log2CPM", data=sc["d_mrna"], compression="gzip", compression_opts=4)
            grp.create_dataset("z_cal_kinase_log2CPM", data=sc["z_mrna"], compression="gzip", compression_opts=4)
            grp.create_dataset("target_fold_expr", data=sc["fold_expr"])
            grp.create_dataset("ncells_total", data=sc["ncells"])
            grp.create_dataset("n_phosphosites_abs_z_ge_3", data=sc["n_sites_z3"])

    # STEP 4: Panorama, Replication, SIGNOR Causal & DepMap Co-Essentiality
    landscape_rows = []
    for sc in screens:
        not_self = np.ones_like(sc["z_kdir"], dtype=bool)
        self_hits_kdir, self_tot = 0, 0
        for gi, g in enumerate(sc["kd_genes"]):
            for ki, hk in enumerate(raw_hgnc_422):
                if g == hk:
                    not_self[gi, ki] = False
        for ki, hk in enumerate(raw_hgnc_422):
            if hk in sc["kd_gene_to_idx"]:
                self_tot += 1
                if sc["d_kdir"][sc["kd_gene_to_idx"][hk], ki] < 0:
                    self_hits_kdir += 1

        mrna_silent = np.isnan(sc["d_mrna"]) | (np.abs(sc["d_mrna"]) < 0.15)
        p_kdir = np.where(not_self, 2.0 * stats.norm.sf(np.abs(sc["z_kdir"])), np.nan)
        q_kdir = bh_fdr_vec(p_kdir)
        p_etr = np.where(not_self, 2.0 * stats.norm.sf(np.abs(sc["z_etr"])), np.nan)
        q_etr = bh_fdr_vec(p_etr)
        p_ksea = np.where(not_self & np.isfinite(sc["z_ksea"]), 2.0 * stats.norm.sf(np.abs(sc["z_ksea"])), np.nan)
        q_ksea = bh_fdr_vec(p_ksea)

        sig_e4_01 = not_self & (np.abs(sc["z_kdir"]) >= 3.0) & (q_kdir < 0.01)
        sig_e4_05 = not_self & (np.abs(sc["z_kdir"]) >= 3.0) & (q_kdir < 0.05)
        sig_et_01 = not_self & (np.abs(sc["z_etr"]) >= 3.0) & (q_etr < 0.01)
        sig_et_05 = not_self & (np.abs(sc["z_etr"]) >= 3.0) & (q_etr < 0.05)
        sig_ks_01 = not_self & np.isfinite(sc["z_ksea"]) & (np.abs(sc["z_ksea"]) >= 3.0) & (q_ksea < 0.01)

        landscape_rows.append({
            "screen": sc["screen"],
            "n_knockdown_genes": len(sc["kd_genes"]),
            "n_core_controls": sc["pred_dist_sensors"]["n_core_controls"],
            "median_target_mrna_remaining_fold": round(float(np.nanmedian(sc["fold_expr"])), 4),
            "self_knockdown_KDIR_decrease_count": f"{self_hits_kdir}/{self_tot}",
            "self_knockdown_KDIR_decrease_pct": round(100.0 * self_hits_kdir / max(self_tot, 1), 2),
            "trans_edges_KDIR_z3_fdr001": int(sig_e4_01.sum()),
            "trans_edges_KDIR_z3_fdr005": int(sig_e4_05.sum()),
            "mrna_silent_pct_KDIR_fdr001": round(100.0 * float((sig_e4_01 & mrna_silent).sum()) / max(int(sig_e4_01.sum()), 1), 2),
            "knockdowns_with_hit_KDIR_fdr001": int(sig_e4_01.any(axis=1).sum()),
            "trans_edges_ppath_z3_fdr001": int(sig_et_01.sum()),
            "trans_edges_ppath_z3_fdr005": int(sig_et_05.sum()),
            "mrna_silent_pct_ppath_fdr001": round(100.0 * float((sig_et_01 & mrna_silent).sum()) / max(int(sig_et_01.sum()), 1), 2),
            "knockdowns_with_hit_ppath_fdr001": int(sig_et_01.any(axis=1).sum()),
            "trans_edges_KSEA_z3_fdr001": int(sig_ks_01.sum()),
            "total_phosphosite_hits_z_ge_3": int(sc["n_sites_z3"].sum()),
        })
    pd.DataFrame(landscape_rows).to_csv(args.out_dir / "SCREEN_LANDSCAPE_SUMMARY.tsv", sep="\t", index=False)

    repro_rows = []
    for lbl_pair, sc_a, sc_b in [
        ("K562_GWPS_vs_K562_Essential_SameLineage", sc_gwps, sc_k562_ess),
        ("K562_Essential_vs_RPE1_Essential_CrossLineage", sc_k562_ess, sc_rpe1_ess),
        ("K562_GWPS_vs_RPE1_Essential_CrossLineage", sc_gwps, sc_rpe1_ess),
    ]:
        common_g = sorted(set(sc_a["kd_genes"]) & set(sc_b["kd_genes"]))
        if len(common_g) < 5:
            continue
        ia = np.array([sc_a["kd_gene_to_idx"][g] for g in common_g], dtype=int)
        ib = np.array([sc_b["kd_gene_to_idx"][g] for g in common_g], dtype=int)
        for rd_lbl, za, zb in [
            ("K_direct (Full Model Kinase/Phosphatase Activity)", sc_a["z_kdir"][ia], sc_b["z_kdir"][ib]),
            ("P_pathway (mRNA-Independent Kinase Activity)", sc_a["z_etr"][ia], sc_b["z_etr"][ib]),
            ("KSEA (Protein-Normalized Phosphosites)", sc_a["z_ksea"][ia], sc_b["z_ksea"][ib]),
            ("Kinase_mRNA (Control)", sc_a["z_mrna"][ia], sc_b["z_mrna"][ib]),
        ]:
            strong = np.isfinite(za) & np.isfinite(zb) & (np.abs(za) >= 3.0) & (np.abs(zb) >= 2.0)
            n_st = int(strong.sum())
            dir_acc = round(100.0 * float((np.sign(za[strong]) == np.sign(zb[strong])).mean()), 2) if n_st >= 5 else np.nan
            ok_all = np.isfinite(za) & np.isfinite(zb) & (np.maximum(np.abs(za), np.abs(zb)) >= 3.0)
            pr_all = round(float(stats.pearsonr(za[ok_all], zb[ok_all])[0]), 4) if int(ok_all.sum()) >= 10 else np.nan
            repro_rows.append({
                "comparison": lbl_pair,
                "n_shared_knockdowns": len(common_g),
                "readout": rd_lbl,
                "n_replicated_edges_z3_z2": n_st,
                "direction_concordance_pct": dir_acc,
                "pearson_r_active_edges": pr_all,
            })
    pd.DataFrame(repro_rows).to_csv(args.out_dir / "CROSS_SCREEN_REPLICATION.tsv", sep="\t", index=False)

    sig_df = pd.read_csv(signor_tsv, sep="\t", low_memory=False)
    sig_p = sig_df[(sig_df["TYPEA"] == "protein") & (sig_df["TYPEB"] == "protein")].copy()
    sig_p["A"] = sig_p["ENTITYA"].astype(str).str.strip().str.upper()
    sig_p["B"] = sig_p["ENTITYB"].astype(str).str.strip().str.upper()
    direct_sign: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for _, r in sig_p.iterrows():
        eff = str(r["EFFECT"]).lower()
        a, b = r["A"], r["B"]
        if not a or not b or a == b:
            continue
        if "up-regulates" in eff:
            direct_sign[(a, b)].append(-1)
        elif "down-regulates" in eff:
            direct_sign[(a, b)].append(+1)
    signor_1hop: Dict[Tuple[str, str], int] = {
        k: (+1 if set(v) == {1} else -1) for k, v in direct_sign.items() if len(set(v)) == 1
    }

    signor_rows = []
    signor_exemplars = []
    for sc in screens:
        kd_list = sc["kd_genes"]
        exp_sign = np.zeros((len(kd_list), len(raw_hgnc_422)), dtype=np.int8)
        for gi, g in enumerate(kd_list):
            for ki, hk in enumerate(raw_hgnc_422):
                if g != hk and (g, hk) in signor_1hop:
                    exp_sign[gi, ki] = signor_1hop[(g, hk)]

        for z_thr in (2.0, 2.5):
            for rd_lbl, z_m in [
                ("K_direct (Full Model)", sc["z_kdir"]),
                ("P_pathway (mRNA-Independent)", sc["z_etr"]),
                ("KSEA (Protein-Normalized Sites)", sc["z_ksea"]),
                ("Kinase_mRNA (Control)", sc["z_mrna"]),
            ]:
                m1 = (exp_sign != 0) & np.isfinite(z_m) & (np.abs(z_m) >= z_thr)
                n1 = int(m1.sum())
                if n1 < 5:
                    continue
                hits = int((np.sign(z_m[m1]) == exp_sign[m1]).sum())
                bp = float(stats.binomtest(hits, n1, 0.5, alternative="greater").pvalue)
                m_neg = m1 & (exp_sign == +1)
                neg_n = int(m_neg.sum())
                neg_pct = round(100.0 * float((z_m[m_neg] > 0).sum()) / neg_n, 2) if neg_n > 0 else np.nan
                signor_rows.append({
                    "screen": sc["screen"],
                    "z_threshold": z_thr,
                    "readout": rd_lbl,
                    "n_signor_1hop_edges": n1,
                    "n_concordant": hits,
                    "direction_concordance_pct": round(100.0 * hits / n1, 2),
                    "binomial_p": bp,
                    "n_negative_regulator_derepression_edges": neg_n,
                    "negative_regulator_derepression_pct": neg_pct,
                })

        m_ex = (exp_sign != 0) & np.isfinite(sc["z_kdir"]) & (np.abs(sc["z_kdir"]) >= 2.5) & (np.sign(sc["z_kdir"]) == exp_sign)
        for gi, ki in zip(*np.nonzero(m_ex)):
            signor_exemplars.append({
                "screen": sc["screen"],
                "knockdown_regulator": kd_list[gi],
                "downstream_kinase": kinases_422[ki],
                "signor_expected_shift": "+1 (De-repression)" if exp_sign[gi, ki] > 0 else "-1 (Loss of Activation)",
                "z_cal_K_direct": round(float(sc["z_kdir"][gi, ki]), 3),
                "z_cal_P_pathway": round(float(sc["z_etr"][gi, ki]), 3),
                "z_cal_KSEA": round(float(sc["z_ksea"][gi, ki]), 3) if np.isfinite(sc["z_ksea"][gi, ki]) else np.nan,
                "delta_downstream_kinase_log2CPM": round(float(sc["d_mrna"][gi, ki]), 4) if np.isfinite(sc["d_mrna"][gi, ki]) else 0.0,
                "target_remaining_fold": round(float(sc["fold_expr"][gi]), 3),
            })

    pd.DataFrame(signor_rows).to_csv(args.out_dir / "SIGNOR_DIRECTED_VALIDATION.tsv", sep="\t", index=False)
    df_sig_ex = pd.DataFrame(signor_exemplars)
    if not df_sig_ex.empty:
        df_sig_ex = df_sig_ex.sort_values("z_cal_K_direct", key=lambda s: s.abs(), ascending=False).head(300)
    df_sig_ex.to_csv(args.out_dir / "SIGNOR_SIGNED_EXEMPLARS.tsv", sep="\t", index=False)

    crispr_df = pd.read_csv(crispr_csv, index_col=0)
    crispr_df.columns = [str(c).split(" (")[0].strip().upper() for c in crispr_df.columns]
    crispr_df = crispr_df.loc[:, ~crispr_df.columns.duplicated()]
    signor_genes = set(sig_p["A"]) | set(sig_p["B"])

    coess_rows = []
    for sc in screens:
        for rd_tag, z_mat in [("K_direct", sc["z_kdir"]), ("P_pathway", sc["z_etr"])]:
            for subset_lbl, gf in [
                ("SIGNOR_Signaling_Network_Genes", lambda g: g in signor_genes),
                ("All_Signaling_Responsive_Knockdowns", lambda g: True),
            ]:
                thr = 2.5 if "SIGNOR" in subset_lbl else 3.5
                cand_idx = [
                    i for i, g in enumerate(sc["kd_genes"])
                    if g in crispr_df.columns and gf(g) and float(np.nanmax(np.abs(z_mat[i]))) >= thr
                ]
                if len(cand_idx) < 30:
                    continue
                if len(cand_idx) > 1200:
                    cand_idx = sorted(cand_idx, key=lambda i: -float(np.nanmax(np.abs(z_mat[i]))))[:1200]
                c_genes = [sc["kd_genes"][i] for i in cand_idx]
                cr_m = crispr_df[c_genes].to_numpy(dtype=np.float64)
                cr_m = np.where(np.isfinite(cr_m), cr_m - np.nanmean(cr_m, axis=0, keepdims=True), 0.0)
                cr_n = np.sqrt(np.maximum(np.sum(cr_m ** 2, axis=0, keepdims=True), 1e-12))
                coess_r = (cr_m.T @ cr_m) / (cr_n.T @ cr_n)

                ze = z_mat[cand_idx].astype(np.float64)
                ze = np.where(np.isfinite(ze), ze, 0.0)
                ze_c = ze - np.mean(ze, axis=1, keepdims=True)
                ze_n = np.sqrt(np.maximum(np.sum(ze_c ** 2, axis=1, keepdims=True), 1e-12))
                sig_sim = (ze_c @ ze_c.T) / (ze_n @ ze_n.T)

                iu, ju = np.triu_indices(len(c_genes), k=1)
                v_sim, v_co = sig_sim[iu, ju], coess_r[iu, ju]
                y_co = (v_co >= 0.25).astype(int)
                n_pos = int(y_co.sum())
                if n_pos < 5:
                    continue
                ord_s = np.argsort(-v_sim)
                yo = y_co[ord_s]
                base = n_pos / float(len(v_sim))
                k05 = max(1, int(round(0.005 * len(v_sim))))
                k10 = max(1, int(round(0.01 * len(v_sim))))
                k50 = max(1, int(round(0.05 * len(v_sim))))
                pr_c, pp_c = stats.pearsonr(v_sim, v_co)
                coess_rows.append({
                    "screen": sc["screen"],
                    "readout": rd_tag,
                    "gene_stratum": subset_lbl,
                    "n_genes": len(c_genes),
                    "n_pairs": len(v_sim),
                    "n_coessential_r_ge_025": n_pos,
                    "top_05pct_fold_enrichment": round(float(np.mean(yo[:k05])) / base, 3),
                    "top_1pct_fold_enrichment": round(float(np.mean(yo[:k10])) / base, 3),
                    "top_5pct_fold_enrichment": round(float(np.mean(yo[:k50])) / base, 3),
                    "pearson_r": round(float(pr_c), 4),
                    "pearson_p": float(pp_c),
                    "supplement_auroc": round(float(roc_auc_score(y_co, v_sim)), 4),
                })
    pd.DataFrame(coess_rows).to_csv(args.out_dir / "DEPMAP_CRISPR_COESSENTIALITY.tsv", sep="\t", index=False)

    # STEP 5: decryptM Measured Inhibitor MS Validation
    prompt_target_map: Dict[str, List[Tuple[str, List[str]]]] = {
        "Imatinib": [
            ("ABL1_Fusion_BCR_plus_ABL1", ["BCR", "ABL1"]),
            ("BCR_FusionPromoter_Only", ["BCR"]),
            ("ABL1_EndogenousPromoter_Only", ["ABL1"]),
        ],
        "Dasatinib": [
            ("ABL1_Fusion_BCR_plus_ABL1", ["BCR", "ABL1"]),
            ("BCR_FusionPromoter_Only", ["BCR"]),
            ("ABL1_EndogenousPromoter_Only", ["ABL1"]),
            ("Dasatinib_PolyTargets", ["BCR", "ABL1", "KIT", "LYN", "YES1", "SRC"]),
        ],
        "AZD8055": [("MTOR_PrimaryTarget", ["MTOR"]), ("MTOR_Complex_MTOR_RPTOR_RICTOR", ["MTOR", "RPTOR", "RICTOR"])],
        "MK2206": [("AKT_PrimaryTarget (AKT1;AKT2;AKT3)", ["AKT1", "AKT2", "AKT3"])],
        "PD325901": [("MEK_PrimaryTarget (MAP2K1;MAP2K2)", ["MAP2K1", "MAP2K2"])],
        "Refametinib": [("MEK_PrimaryTarget (MAP2K1;MAP2K2)", ["MAP2K1", "MAP2K2"])],
        "Pictilisib": [("PI3K_PrimaryTarget (PIK3CA;PIK3CB;PIK3CD)", ["PIK3CA", "PIK3CB", "PIK3CD"])],
        "Dactolisib": [("PI3K_MTOR_DualTarget", ["MTOR", "PIK3CA", "PIK3CB", "PIK3CD"]), ("PI3K_Only", ["PIK3CA", "PIK3CB", "PIK3CD"])],
        "Gefitinib": [("EGFR_PrimaryTarget", ["EGFR"])],
        "Afatinib": [("EGFR_PrimaryTarget", ["EGFR"]), ("ERBB_Family (EGFR;ERBB2;ERBB4)", ["EGFR", "ERBB2", "ERBB4"])],
        "Tideglusib": [("GSK3B_PrimaryTarget", ["GSK3B"])],
        "Nintedanib": [("FGFR_PDGFR_VEGFR_Targets", ["FGFR1", "FGFR2", "FGFR3", "FGFR4", "PDGFRA", "PDGFRB", "KDR", "FLT1", "FLT4"])],
    }

    dose_curve_rows: List[Dict[str, Any]] = []
    high_potency_rows: List[Dict[str, Any]] = []
    canonical_sub_rows: List[Dict[str, Any]] = []

    for (drug, cell_t), grp in ct_df.groupby(["perturbation", "cell_type"]):
        grp_sorted = grp.sort_values("dose_molar")
        specs = prompt_target_map.get(str(drug), [("Canonical_Targets", [g.strip().upper() for g in re.split(r"[;,/\s]+", str(grp_sorted["target_genes"].iloc[0])) if g.strip()])])
        for sc in screens:
            for spec_lbl, g_list in specs:
                if "Fusion" in spec_lbl and "RPE1" in sc["screen"]:
                    continue
                prof = combine_target_profiles(sc["target_profiles"], g_list, weight_by_kd=True)
                if prof is None:
                    continue
                for _, crow in grp_sorted.iterrows():
                    ci = int(crow.name)
                    obs_s = comp_ov_delta[ci]
                    obs_k = comp_ksea_ms[ci]
                    act_k = np.abs(obs_k) >= 1.5
                    act_s05 = np.abs(obs_s) >= 0.5
                    act_s10 = np.abs(obs_s) >= 1.0

                    m_e4_act = eval_pair_metrics(prof["z_K_direct"], obs_k, act_k)
                    m_e4_all = eval_pair_metrics(prof["z_K_direct"], obs_k)
                    m_et_act = eval_pair_metrics(prof["z_P_pathway"], obs_k, act_k)
                    m_ks_act = eval_pair_metrics(prof["z_KSEA"], obs_k, act_k)
                    m_ks_all = eval_pair_metrics(prof["z_KSEA"], obs_k)
                    m_mr_act = eval_pair_metrics(prof["z_mRNA"], obs_k, act_k)

                    s_y05 = eval_pair_metrics(prof["d_Y_ov"], obs_s, act_s05)
                    s_d05 = eval_pair_metrics(prof["d_D_ov"], obs_s, act_s05)
                    s_f05 = eval_pair_metrics(prof["d_F0_ov"], obs_s, act_s05)
                    s_y10 = eval_pair_metrics(prof["d_Y_ov"], obs_s, act_s10)
                    s_d10 = eval_pair_metrics(prof["d_D_ov"], obs_s, act_s10)
                    s_f10 = eval_pair_metrics(prof["d_F0_ov"], obs_s, act_s10)

                    dose_curve_rows.append({
                        "decryptm_drug": drug,
                        "decryptm_cell_type": cell_t,
                        "dose_molar": float(crow["dose_molar"]),
                        "time_hours": float(crow["time_hours"]),
                        "crispri_screen": sc["screen"],
                        "target_mapping": spec_lbl,
                        "matched_crispri_genes": prof["matched_genes"],
                        "crispri_remaining_mrna_fold": round(float(prof["fold_expr"]), 3),
                        "n_active_kinases_z15": m_e4_act["n"],
                        "K_direct_dir_pct_active": m_e4_act["dir_pct"],
                        "K_direct_binom_p_active": m_e4_act["binom_p"],
                        "K_direct_pearson_r_all": m_e4_all["pearson_r"],
                        "P_pathway_dir_pct_active": m_et_act["dir_pct"],
                        "KSEA_dir_pct_active": m_ks_act["dir_pct"],
                        "KSEA_pearson_r_all": m_ks_all["pearson_r"],
                        "Kinase_mRNA_ctrl_dir_pct_active": m_mr_act["dir_pct"],
                        "n_regulated_sites_05": s_y05["n"],
                        "Y_total_site_dir_pct_05": s_y05["dir_pct"],
                        "Y_total_site_binom_p_05": s_y05["binom_p"],
                        "Y_total_site_pearson_r_05": s_y05["pearson_r"],
                        "D_shared_site_dir_pct_05": s_d05["dir_pct"],
                        "D_shared_site_binom_p_05": s_d05["binom_p"],
                        "D_shared_site_pearson_r_05": s_d05["pearson_r"],
                        "F0_ctrl_site_dir_pct_05": s_f05["dir_pct"],
                        "F0_ctrl_site_pearson_r_05": s_f05["pearson_r"],
                        "n_strongly_regulated_sites_10": s_y10["n"],
                        "Y_total_site_dir_pct_10": s_y10["dir_pct"],
                        "D_shared_site_dir_pct_10": s_d10["dir_pct"],
                        "F0_ctrl_site_dir_pct_10": s_f10["dir_pct"],
                    })

        hi_grp = grp_sorted[(grp_sorted["dose_molar"] >= 1e-7) & (grp_sorted["dose_molar"] <= 1e-5)]
        if hi_grp.empty:
            continue
        c_idxs = hi_grp.index.to_numpy(dtype=int)
        with np.errstate(all="ignore"):
            obs_s_hi = np.nanmean(comp_ov_delta[c_idxs], axis=0)
            obs_k_hi = np.nanmean(comp_ksea_ms[c_idxs], axis=0)
        act_k_hi = np.abs(obs_k_hi) >= 1.5
        act_s05_hi = np.abs(obs_s_hi) >= 0.5
        act_s10_hi = np.abs(obs_s_hi) >= 1.0

        for sc in screens:
            for spec_lbl, g_list in specs:
                if "Fusion" in spec_lbl and "RPE1" in sc["screen"]:
                    continue
                prof = combine_target_profiles(sc["target_profiles"], g_list, weight_by_kd=True)
                if prof is None:
                    continue
                m_e4_act = eval_pair_metrics(prof["z_K_direct"], obs_k_hi, act_k_hi)
                m_e4_all = eval_pair_metrics(prof["z_K_direct"], obs_k_hi)
                m_et_act = eval_pair_metrics(prof["z_P_pathway"], obs_k_hi, act_k_hi)
                m_ks_act = eval_pair_metrics(prof["z_KSEA"], obs_k_hi, act_k_hi)
                m_ks_all = eval_pair_metrics(prof["z_KSEA"], obs_k_hi)
                m_mr_act = eval_pair_metrics(prof["z_mRNA"], obs_k_hi, act_k_hi)
                m_mr_all = eval_pair_metrics(prof["z_mRNA"], obs_k_hi)

                s_y05 = eval_pair_metrics(prof["d_Y_ov"], obs_s_hi, act_s05_hi)
                s_d05 = eval_pair_metrics(prof["d_D_ov"], obs_s_hi, act_s05_hi)
                s_f05 = eval_pair_metrics(prof["d_F0_ov"], obs_s_hi, act_s05_hi)
                s_y10 = eval_pair_metrics(prof["d_Y_ov"], obs_s_hi, act_s10_hi)
                s_d10 = eval_pair_metrics(prof["d_D_ov"], obs_s_hi, act_s10_hi)
                s_f10 = eval_pair_metrics(prof["d_F0_ov"], obs_s_hi, act_s10_hi)

                high_potency_rows.append({
                    "decryptm_drug": drug,
                    "decryptm_cell_type": cell_t,
                    "dose_window": f"1e-7M..1e-5M (n={len(c_idxs)})",
                    "crispri_screen": sc["screen"],
                    "target_mapping": spec_lbl,
                    "matched_crispri_genes": prof["matched_genes"],
                    "crispri_remaining_mrna_fold": round(float(prof["fold_expr"]), 3),
                    "n_overlapping_sites": int(np.isfinite(obs_s_hi).sum()),
                    "n_active_kinases_z15": m_e4_act["n"],
                    "K_direct_dir_pct_active": m_e4_act["dir_pct"],
                    "K_direct_binom_p_active": m_e4_act["binom_p"],
                    "K_direct_pearson_r_all": m_e4_all["pearson_r"],
                    "P_pathway_dir_pct_active": m_et_act["dir_pct"],
                    "KSEA_dir_pct_active": m_ks_act["dir_pct"],
                    "KSEA_binom_p_active": m_ks_act["binom_p"],
                    "KSEA_pearson_r_all": m_ks_all["pearson_r"],
                    "Kinase_mRNA_ctrl_dir_pct_active": m_mr_act["dir_pct"],
                    "Kinase_mRNA_ctrl_pearson_r_all": m_mr_all["pearson_r"],
                    "n_regulated_sites_05": s_y05["n"],
                    "Y_total_site_dir_pct_05": s_y05["dir_pct"],
                    "Y_total_site_binom_p_05": s_y05["binom_p"],
                    "Y_total_site_pearson_r_05": s_y05["pearson_r"],
                    "D_shared_site_dir_pct_05": s_d05["dir_pct"],
                    "D_shared_site_binom_p_05": s_d05["binom_p"],
                    "D_shared_site_pearson_r_05": s_d05["pearson_r"],
                    "F0_ctrl_site_dir_pct_05": s_f05["dir_pct"],
                    "F0_ctrl_site_pearson_r_05": s_f05["pearson_r"],
                    "n_strongly_regulated_sites_10": s_y10["n"],
                    "Y_total_site_dir_pct_10": s_y10["dir_pct"],
                    "D_shared_site_dir_pct_10": s_d10["dir_pct"],
                    "F0_ctrl_site_dir_pct_10": s_f10["dir_pct"],
                })

                if sc["screen"] == "K562_GWPS_9866Genes" and spec_lbl == specs[0][0]:
                    textbook_genes = {
                        "CRKL", "STAT5A", "STAT5B", "BCR", "ABL1", "GAB1", "GAB2", "SHC1", "CBL", "PXN",
                        "RPS6", "RPS6KB1", "EIF4EBP1", "AKT1S1", "LARP1", "ULK1", "CAD",
                        "MAPK1", "MAPK3", "RPS6KA1", "RPS6KA3", "BRAF", "RAF1", "MYC",
                        "GSK3B", "GSK3A", "FOXO3", "EGFR", "ERBB2",
                    }
                    cand_j = [
                        j for j in range(len(overlap_sc_cols))
                        if np.isfinite(obs_s_hi[j]) and np.isfinite(prof["d_Y_ov"][j])
                        and (overlap_genes[j] in textbook_genes or (abs(float(obs_s_hi[j])) >= 0.8 and abs(float(prof["z_Y_ov"][j])) >= 1.5))
                    ]
                    cand_j = sorted(cand_j, key=lambda j: -(3.0 * (overlap_genes[j] in textbook_genes) + abs(float(obs_s_hi[j]))))[:60]
                    for j in cand_j:
                        canonical_sub_rows.append({
                            "decryptm_condition": f"{drug}__{cell_t} (1e-7M..1e-5M)",
                            "crispri_knockdown": prof["matched_genes"],
                            "substrate_gene": overlap_genes[j],
                            "residue": overlap_residues[j],
                            "site_key": overlap_skeys[j],
                            "decryptm_measured_log2FC": round(float(obs_s_hi[j]), 4),
                            "pred_Y_total_delta": round(float(prof["d_Y_ov"][j]), 4),
                            "pred_Y_total_z": round(float(prof["z_Y_ov"][j]), 3),
                            "pred_D_shared_delta": round(float(prof["d_D_ov"][j]), 4),
                            "pred_D_shared_z": round(float(prof["z_D_ov"][j]), 3),
                            "ctrl_F0_delta": round(float(prof["d_F0_ov"][j]), 4),
                            "ctrl_F0_z": round(float(prof["z_F0_ov"][j]), 3),
                        })

    pd.DataFrame(dose_curve_rows).to_csv(args.out_dir / "DECRYPTM_DOSE_RESPONSE_CURVES.tsv", sep="\t", index=False)
    pd.DataFrame(high_potency_rows).to_csv(args.out_dir / "DECRYPTM_HIGH_POTENCY_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(canonical_sub_rows).to_csv(args.out_dir / "DECRYPTM_CANONICAL_SUBSTRATES.tsv", sep="\t", index=False)

    plot_dict: Dict[str, Any] = {
        "overlap_skeys": np.array(overlap_skeys, dtype="<U32"),
        "overlap_genes": np.array(overlap_genes, dtype="<U32"),
        "overlap_residues": np.array(overlap_residues, dtype="<U16"),
        "kinases_422": np.array(kinases_422, dtype="<U32"),
        "gwps_nt_z_raw": sc_gwps["z_kdir_nt_raw"],
        "gwps_nt_z_cal": sc_gwps["z_kdir_nt_cal"],
        "gwps_nt_ncells": sc_gwps["nt_ncells"],
        "rpe1_nt_z_raw": sc_rpe1_ess["z_kdir_nt_raw"],
        "rpe1_nt_z_cal": sc_rpe1_ess["z_kdir_nt_cal"],
        "rpe1_nt_ncells": sc_rpe1_ess["nt_ncells"],
    }

    showcase_specs = [
        ("Imatinib_K562", "Imatinib", "K562", ["BCR", "ABL1"], ["BCR"], ["ABL1"]),
        ("Dasatinib_K562", "Dasatinib", "K562", ["BCR", "ABL1"], ["BCR"], ["ABL1"]),
        ("AZD8055_A549_MTOR", "AZD8055", "A549", ["MTOR"], ["MTOR", "RPTOR", "RICTOR"], []),
        ("PD325901_A549_MEK", "PD325901", "A549", ["MAP2K1", "MAP2K2"], ["MAP2K1"], ["MAP2K2"]),
        ("Refametinib_A549_MEK", "Refametinib", "A549", ["MAP2K1", "MAP2K2"], ["MAP2K1"], ["MAP2K2"]),
        ("Pictilisib_A549_PI3K", "Pictilisib", "A549", ["PIK3CA", "PIK3CB", "PIK3CD"], ["PIK3CA", "PIK3CB"], []),
        ("Dactolisib_A549_PI3K_MTOR", "Dactolisib", "A549", ["MTOR", "PIK3CA", "PIK3CB", "PIK3CD"], ["PIK3CA", "PIK3CB", "PIK3CD"], []),
        ("MK2206_A549_AKT", "MK2206", "A549", ["AKT1", "AKT2", "AKT3"], ["AKT1", "AKT2"], []),
        ("Tideglusib_A549_GSK3B", "Tideglusib", "A549", ["GSK3B"], [], []),
    ]
    for tag, drug, cell_t, g_main, g_alt1, g_alt2 in showcase_specs:
        hi_idx = ct_df[(ct_df["perturbation"] == drug) & (ct_df["cell_type"] == cell_t) & (ct_df["dose_molar"] >= 1e-7) & (ct_df["dose_molar"] <= 1e-5)].index.to_numpy(int)
        if len(hi_idx) > 0:
            with np.errstate(all="ignore"):
                plot_dict[f"{tag}_obs_site"] = np.nanmean(comp_ov_delta[hi_idx], axis=0)
                plot_dict[f"{tag}_obs_ksea"] = np.nanmean(comp_ksea_ms[hi_idx], axis=0)
        all_d_df = ct_df[(ct_df["perturbation"] == drug) & (ct_df["cell_type"] == cell_t)].sort_values("dose_molar")
        if not all_d_df.empty:
            plot_dict[f"{tag}_doses"] = all_d_df["dose_molar"].to_numpy(dtype=np.float64)
            plot_dict[f"{tag}_dose_obs_sites"] = comp_ov_delta[all_d_df.index.to_numpy(int)]
            plot_dict[f"{tag}_dose_obs_ksea"] = comp_ksea_ms[all_d_df.index.to_numpy(int)]

        for sub_tag, gl in [("main", g_main), ("alt1", g_alt1), ("alt2", g_alt2)]:
            if not gl:
                continue
            p_gw = combine_target_profiles(sc_gwps["target_profiles"], gl, weight_by_kd=True)
            if p_gw is not None:
                for k in ("d_Y_ov", "z_Y_ov", "d_D_ov", "z_D_ov", "d_F0_ov", "z_F0_ov", "d_K_direct", "z_K_direct", "d_P_pathway", "z_P_pathway", "d_KSEA", "z_KSEA", "d_mRNA", "z_mRNA"):
                    plot_dict[f"{tag}_gwps_{sub_tag}_{k}"] = p_gw[k]
            p_es = combine_target_profiles(sc_k562_ess["target_profiles"], gl, weight_by_kd=True)
            if p_es is not None:
                for k in ("d_Y_ov", "z_Y_ov", "d_D_ov", "z_D_ov", "d_F0_ov", "d_K_direct", "z_K_direct", "d_P_pathway", "z_P_pathway", "d_KSEA", "z_KSEA"):
                    plot_dict[f"{tag}_k562ess_{sub_tag}_{k}"] = p_es[k]
            p_rp = combine_target_profiles(sc_rpe1_ess["target_profiles"], gl, weight_by_kd=True)
            if p_rp is not None:
                for k in ("d_Y_ov", "z_Y_ov", "d_D_ov", "z_D_ov", "d_F0_ov", "d_K_direct", "z_K_direct", "d_P_pathway", "z_P_pathway", "d_KSEA", "z_KSEA"):
                    plot_dict[f"{tag}_rpe1_{sub_tag}_{k}"] = p_rp[k]

    np.savez_compressed(args.out_dir / "FIG4_PLOTTING_DATA.npz", **plot_dict)

    metrics = {
        "gwps_nt_cal_sd": sc_gwps["cal_sensor_rows"][0]["cal_nt_sd"],
        "rpe1_nt_cal_sd": sc_rpe1_ess["cal_sensor_rows"][0]["cal_nt_sd"],
        "gwps_KDIR_fdr001": landscape_rows[0]["trans_edges_KDIR_z3_fdr001"],
        "gwps_KDIR_fdr005": landscape_rows[0]["trans_edges_KDIR_z3_fdr005"],
        "k562ess_KDIR_fdr001": landscape_rows[1]["trans_edges_KDIR_z3_fdr001"],
        "rpe1_KDIR_fdr001": landscape_rows[2]["trans_edges_KDIR_z3_fdr001"],
        "decryptm_ov_sites": int(len(overlap_sc_cols)),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Perturb-seq Virtual Phospho] ALL COMPLETE in {time.time()-t0:.1f}s: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
