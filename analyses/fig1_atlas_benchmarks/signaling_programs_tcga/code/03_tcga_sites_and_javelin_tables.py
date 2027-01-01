#!/usr/bin/env python3
"""Complete TCGA site-level survival tables and JAVELIN Renal 101 treatment-response analyses using a vectorized stratified Breslow Cox solver.

Computes Schoenfeld proportional-hazards checks, purity- and subtype-adjusted nested models, mRNA-matched survival splits, and immune-high rapid-progression dissections to test whether inferred signaling activity stratifies outcomes beyond clinical and transcriptomic baselines."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_reference_file

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"

import argparse
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats

warnings.filterwarnings("ignore")

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_ROOT = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
WORK_CACHE = OUT_ROOT / "_work_cache"
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
ENZ_MAP_TSV = resolve_reference_file("kinase_hgnc_reference.tsv", DATA_DIR)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_stratified_cox import fit_stratified_cox_fast


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1, dtype=np.float64)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1.0)
    out[ok] = tmp
    return out


class VectorizedStrataCox:
    """Zero-Python-loop stratified Breslow Cox using np.add.reduceat over reversed within-stratum sorted arrays."""

    def __init__(self, time_arr: np.ndarray, event_arr: np.ndarray, strata_arr: np.ndarray):
        _, inv = np.unique(strata_arr, return_inverse=True)
        order_s = np.argsort(inv, kind="mergesort")
        splits = np.flatnonzero(np.diff(inv[order_s])) + 1
        raw_groups = [g for g in np.split(order_s, splits) if event_arr[g].sum() > 0 and len(g) >= 2]

        rev_indices = []
        seg_starts = []
        ev_rev_pos = []
        d_ev_list = []
        c_strata = []
        offset = 0
        for g in raw_groups:
            tg = time_arr[g]
            eg = event_arr[g]
            og = np.argsort(tg, kind="mergesort")
            ts = tg[og]
            es = eg[og]
            uniq_t, first_idx, counts = np.unique(ts, return_index=True, return_counts=True)
            grp_id = np.repeat(np.arange(len(uniq_t)), counts)
            d_k = np.bincount(grp_id, weights=es.astype(np.float64), minlength=len(uniq_t))
            ev_grps = np.flatnonzero(d_k > 0)
            ng = len(g)
            # In reversed stratum g[og][::-1], ascending index `idx` corresponds to reversed index `ng - 1 - idx`,
            # and risk set sum (>= idx in ascending) equals prefix cumsum up to `ng - 1 - idx` in reversed order!
            g_rev = g[og][::-1]
            rev_indices.append(g_rev)
            seg_starts.append(offset)
            for k_grp in ev_grps:
                f_i = int(first_idx[k_grp])
                ev_rev_pos.append(offset + (ng - 1 - f_i))
                d_ev_list.append(float(d_k[k_grp]))
            if ng >= 5 and es.sum() >= 2:
                c_strata.append((g, float(es.sum() * ng)))
            offset += ng

        self.rev_idx = np.concatenate(rev_indices)
        self.ev_mask_rev = (event_arr[self.rev_idx] == 1)
        self.seg_starts = np.asarray(seg_starts, dtype=np.int64)
        self.seg_id_per_row = np.repeat(
            np.arange(len(seg_starts), dtype=np.int64),
            np.diff(np.append(self.seg_starts, len(self.rev_idx))),
        )
        self.ev_rev_pos = np.asarray(ev_rev_pos, dtype=np.int64)
        self.d_ev = np.asarray(d_ev_list, dtype=np.float64)
        self.time_arr = time_arr
        self.event_arr = event_arr
        self.c_strata = c_strata

    def _segmented_cumsum_1d(self, v: np.ndarray) -> np.ndarray:
        cs = np.cumsum(v)
        # Subtract cumulative sum prior to segment start
        prior = np.zeros(len(self.seg_starts), dtype=np.float64)
        nz = self.seg_starts > 0
        prior[nz] = cs[self.seg_starts[nz] - 1]
        return cs - prior[self.seg_id_per_row]

    def _segmented_cumsum_nd(self, M: np.ndarray) -> np.ndarray:
        cs = np.cumsum(M, axis=0)
        prior = np.zeros((len(self.seg_starts),) + M.shape[1:], dtype=np.float64)
        nz = self.seg_starts > 0
        prior[nz] = cs[self.seg_starts[nz] - 1]
        return cs - prior[self.seg_id_per_row]

    def _ll_grad_info(self, Xr: np.ndarray, XXr: np.ndarray, beta: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        eta = np.clip(Xr @ beta, -50.0, 50.0)
        w = np.exp(eta)
        S0_all = self._segmented_cumsum_1d(w)
        S1_all = self._segmented_cumsum_nd(w[:, None] * Xr)
        S2_all = self._segmented_cumsum_nd(w[:, None, None] * XXr)

        S0 = np.maximum(S0_all[self.ev_rev_pos], 1e-300)
        S1 = S1_all[self.ev_rev_pos]
        S2 = S2_all[self.ev_rev_pos]

        ll = float(np.sum(eta[self.ev_mask_rev]) - np.sum(self.d_ev * np.log(S0)))
        x_bar = S1 / S0[:, None]
        grad = Xr[self.ev_mask_rev].sum(axis=0) - np.sum(self.d_ev[:, None] * x_bar, axis=0)
        v_mat = (S2 / S0[:, None, None]) - (x_bar[:, :, None] * x_bar[:, None, :])
        info = np.sum(self.d_ev[:, None, None] * v_mat, axis=0)
        return ll, grad, info

    def fit(self, X: np.ndarray, l2_reg: float = 1e-6, max_iter: int = 35, compute_cindex: bool = False) -> Dict[str, Any]:
        Xr = np.asarray(X[self.rev_idx], dtype=np.float64)
        XXr = Xr[:, :, None] * Xr[:, None, :]
        p = Xr.shape[1]
        beta = np.zeros(p, dtype=np.float64)
        ll_curr = -np.inf

        for it in range(max_iter):
            ll_tot, grad_tot, info_tot = self._ll_grad_info(Xr, XXr, beta)
            ll_pen = ll_tot - 0.5 * l2_reg * float(beta @ beta)
            grad_pen = grad_tot - l2_reg * beta
            info_pen = info_tot + l2_reg * np.eye(p)
            if it == 0:
                ll_curr = ll_pen
            try:
                step = np.linalg.solve(info_pen, grad_pen)
            except np.linalg.LinAlgError:
                _ip = np.nan_to_num(info_pen, nan=0.0, posinf=1e6, neginf=-1e6) + 1e-4 * np.eye(p)
                _gp = np.nan_to_num(grad_pen, nan=0.0, posinf=1e6, neginf=-1e6)
                try:
                    step = np.linalg.solve(_ip, _gp)
                except np.linalg.LinAlgError:
                    from scipy import linalg as _sla
                    step = _sla.lstsq(_ip, _gp, lapack_driver="gelsy")[0]
            ms = float(np.max(np.abs(step)))
            if ms > 2.0:
                step *= 2.0 / ms
            alpha = 1.0
            accepted = False
            for _ in range(10):
                b_try = beta + alpha * step
                eta_t = np.clip(Xr @ b_try, -50.0, 50.0)
                S0_t = np.maximum(self._segmented_cumsum_1d(np.exp(eta_t))[self.ev_rev_pos], 1e-300)
                ll_try = float(np.sum(eta_t[self.ev_mask_rev]) - np.sum(self.d_ev * np.log(S0_t))) - 0.5 * l2_reg * float(b_try @ b_try)
                if ll_try >= ll_curr - 1e-9:
                    beta = b_try
                    ll_curr = ll_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or np.max(np.abs(alpha * step)) < 1e-7:
                break

        ll_final, _, info_final = self._ll_grad_info(Xr, XXr, beta)
        _if = np.nan_to_num(info_final, nan=0.0, posinf=1e6, neginf=-1e6) + max(l2_reg, 1e-8) * np.eye(p)
        try:
            cov = np.linalg.pinv(_if)
        except np.linalg.LinAlgError:
            from scipy import linalg as _sla
            cov = _sla.pinv(_if)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
        z = beta / se
        pvals = 2.0 * stats.norm.sf(np.abs(z))
        c_idx = np.nan
        if compute_cindex:
            eta_full = np.asarray(X, dtype=np.float64) @ beta
            cw, nw = 0.0, 0.0
            for g, wt in self.c_strata:
                try:
                    cw += concordance_index(self.time_arr[g], -eta_full[g], self.event_arr[g]) * wt
                    nw += wt
                except Exception:
                    pass
            c_idx = (cw / nw) if nw > 0 else 0.5
        return {"converged": True, "beta": beta, "se": se, "z": z, "p": pvals, "ll": ll_final, "c_index": float(c_idx), "info": info_final, "cov": cov}

    def schoenfeld_ph_p(self, X: np.ndarray, fit_res: Dict[str, Any], feature_col: int = 0) -> float:
        """Grambsch-Therneau (1994) scaled Schoenfeld residual PH test (KM time transform) for `feature_col`."""
        beta = np.asarray(fit_res["beta"], dtype=np.float64)
        cov = np.asarray(fit_res["cov"], dtype=np.float64)
        Xr = np.asarray(X[self.rev_idx], dtype=np.float64)
        eta = np.clip(Xr @ beta, -50.0, 50.0)
        w = np.exp(eta)
        S0_all = np.maximum(self._segmented_cumsum_1d(w), 1e-300)
        S1_all = self._segmented_cumsum_nd(w[:, None] * Xr)
        ev_idx = np.flatnonzero(self.ev_mask_rev)
        d_tot = len(ev_idx)
        if d_tot < 8:
            return float("nan")
        x_bar_ev = S1_all[ev_idx] / S0_all[ev_idx, None]
        resid = Xr[ev_idx] - x_bar_ev
        t_ev = self.time_arr[self.rev_idx[ev_idx]]
        kmf = KaplanMeierFitter().fit(self.time_arr, self.event_arr)
        sf = kmf.survival_function_
        sf_t = sf.index.to_numpy(dtype=np.float64)
        sf_v = sf.iloc[:, 0].to_numpy(dtype=np.float64)
        pos = np.clip(np.searchsorted(sf_t, t_ev, side="right") - 1, 0, len(sf_v) - 1)
        g_t = 1.0 - sf_v[pos]
        g_c = g_t - float(np.mean(g_t))
        g_ss = float(np.dot(g_c, g_c))
        if g_ss <= 1e-12:
            return float("nan")
        u_scaled = resid @ cov[:, feature_col]
        v_kk = float(cov[feature_col, feature_col])
        if v_kk <= 1e-16:
            return float("nan")
        num = float(np.dot(g_c, u_scaled))
        chi2 = (float(d_tot) * (num * num)) / (v_kk * g_ss)
        return float(stats.chi2.sf(max(0.0, chi2), df=1))


def conditional_sd(y: np.ndarray, Z: np.ndarray) -> float:
    A = np.column_stack([np.ones(len(y)), Z])
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return max(float(np.std(y - A @ coef, ddof=1)), 1e-6)


def compute_schoenfeld_ph_p_1d(t: np.ndarray, e: np.ndarray, x: np.ndarray, beta: float, se: float) -> float:
    """Grambsch-Therneau scaled Schoenfeld residual PH assumption p-value for a 1-covariate Cox model."""
    ord_t = np.argsort(t, kind="mergesort")
    ts, es, xs = t[ord_t], e[ord_t], x[ord_t]
    ev_pos = np.flatnonzero(es == 1)
    d_tot = len(ev_pos)
    if d_tot < 8 or se <= 1e-12:
        return float("nan")
    w = np.exp(np.clip(xs * beta, -50.0, 50.0))
    rcum_w = np.cumsum(w[::-1])[::-1]
    rcum_wx = np.cumsum((w * xs)[::-1])[::-1]
    first_ge = np.searchsorted(ts, ts[ev_pos], side="left")
    x_bar = rcum_wx[first_ge] / np.maximum(rcum_w[first_ge], 1e-300)
    resid = xs[ev_pos] - x_bar
    kmf = KaplanMeierFitter().fit(ts, es)
    sf = kmf.survival_function_
    sf_t = sf.index.to_numpy(dtype=np.float64)
    sf_v = sf.iloc[:, 0].to_numpy(dtype=np.float64)
    pos = np.clip(np.searchsorted(sf_t, ts[ev_pos], side="right") - 1, 0, len(sf_v) - 1)
    g_t = 1.0 - sf_v[pos]
    g_c = g_t - float(np.mean(g_t))
    g_ss = float(np.dot(g_c, g_c))
    if g_ss <= 1e-12:
        return float("nan")
    v_kk = se * se
    num = float(np.dot(g_c, resid * v_kk))
    chi2 = (float(d_tot) * (num * num)) / (v_kk * g_ss)
    return float(stats.chi2.sf(max(0.0, chi2), df=1))


def attach_purity_and_subtype_covariates(
    tcga: pd.DataFrame,
    data_dir: Path,
    purity_subtype_tsv: Optional[Path] = None,
    purity_col_override: Optional[str] = None,
    subtype_col_override: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[str], Optional[str]]:
    """Hook to attach tumor purity and molecular subtype covariates (inline or from optional external TSV)."""
    df = tcga.copy()
    ext_env = os.environ.get("TCGA_PURITY_SUBTYPE_TSV", "").strip()
    ext_path = purity_subtype_tsv or (Path(ext_env) if ext_env else (data_dir / "tcga_purity_subtype.tsv"))
    if ext_path is not None and ext_path.is_file():
        ext_df = pd.read_csv(ext_path, sep="\t")
        join_key = next((k for k in ("sample_id", "bcr_patient_barcode", "patient_id") if k in df.columns and k in ext_df.columns), None)
        if join_key is not None:
            add_cols = [c for c in ext_df.columns if c != join_key and c not in df.columns]
            if add_cols:
                df = df.merge(ext_df[[join_key] + add_cols].drop_duplicates(join_key), on=join_key, how="left")

    purity_candidates = ([purity_col_override] if purity_col_override else []) + [
        "tumor_purity", "purity", "CPE", "ABSOLUTE_purity", "ESTIMATE_purity", "purity_consensus"
    ]
    subtype_candidates = ([subtype_col_override] if subtype_col_override else []) + [
        "molecular_subtype", "Subtype_Selected", "subtype", "PAM50", "immune_subtype", "Subtype_mRNA"
    ]
    p_col = next((c for c in purity_candidates if c and c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().sum() >= 50), None)
    s_col = next((c for c in subtype_candidates if c and c in df.columns and df[c].dropna().nunique() >= 2), None)
    if p_col is not None:
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce")
    return df, p_col, s_col


def _build_purity_subtype_design(
    sub_df: pd.DataFrame, purity_col: Optional[str], subtype_col: Optional[str]
) -> Tuple[Optional[np.ndarray], np.ndarray, bool, bool]:
    """Return (extra_cov_mat, valid_mask, has_purity, has_subtype) for Cox purity/subtype adjustment."""
    n = len(sub_df)
    ok = np.ones(n, dtype=bool)
    cols: List[np.ndarray] = []
    has_p = False
    has_s = False
    if purity_col is not None and purity_col in sub_df.columns:
        pv = pd.to_numeric(sub_df[purity_col], errors="coerce").to_numpy(dtype=np.float64)
        if np.isfinite(pv).sum() >= 40 and float(np.nanstd(pv, ddof=1)) > 1e-7:
            ok &= np.isfinite(pv)
            cols.append(pv)
            has_p = True
    if subtype_col is not None and subtype_col in sub_df.columns:
        sv = sub_df[subtype_col].fillna("Unknown").astype(str)
        vc = sv[ok].value_counts()
        keep_lvls = vc[vc >= 10].index.tolist()
        if len(keep_lvls) >= 2:
            sv_clean = sv.where(sv.isin(keep_lvls), "Other")
            dum = pd.get_dummies(sv_clean, drop_first=True).to_numpy(dtype=np.float64)
            if dum.shape[1] > 0:
                cols.append(dum)
                has_s = True
    if not cols:
        return None, ok, False, False
    mat = np.column_stack(cols)
    for j in range(mat.shape[1]):
        sd = float(np.std(mat[ok, j], ddof=1)) if ok.sum() > 2 else 0.0
        if sd > 1e-7:
            mat[ok, j] = (mat[ok, j] - float(np.mean(mat[ok, j]))) / sd
    return mat, ok, has_p, has_s


def km_two_group_summary(
    df: pd.DataFrame,
    time_col: str,
    event_col: str,
    high_mask: np.ndarray,
    purity_col: Optional[str] = None,
    subtype_col: Optional[str] = None,
) -> Dict[str, Any]:
    t = df[time_col].to_numpy(dtype=np.float64)
    e = df[event_col].to_numpy(dtype=np.float64)
    h = high_mask.astype(np.float64)
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0.0, 1.0]) & np.isfinite(h)
    t_v, e_v, h_v = t[ok], e[ok].astype(np.int32), h[ok]
    hi, lo = (h_v == 1.0), (h_v == 0.0)
    if hi.sum() < 10 or lo.sum() < 10 or (e_v[hi].sum() + e_v[lo].sum()) < 8:
        return {"valid": False}
    km_hi = KaplanMeierFitter().fit(t_v[hi], e_v[hi])
    km_lo = KaplanMeierFitter().fit(t_v[lo], e_v[lo])
    lr = logrank_test(t_v[hi], t_v[lo], event_observed_A=e_v[hi], event_observed_B=e_v[lo])
    cph = fit_stratified_cox_fast(t_v, e_v, h_v[:, None], strata=None, l2_reg=1e-7, compute_cindex=False)
    b0, se0 = float(cph["beta"][0]), float(cph["se"][0])
    ph_p = compute_schoenfeld_ph_p_1d(t_v, e_v, h_v, b0, se0)

    ps_hr, ps_p = np.nan, np.nan
    sub_ok = df.loc[ok]
    ps_mat, ps_valid, has_p, has_s = _build_purity_subtype_design(sub_ok, purity_col, subtype_col)
    if ps_mat is not None and int(ps_valid.sum()) >= 30 and int(e_v[ps_valid].sum()) >= 10:
        cph_ps = fit_stratified_cox_fast(
            t_v[ps_valid], e_v[ps_valid], np.column_stack([h_v[ps_valid], ps_mat[ps_valid]]),
            strata=None, l2_reg=1e-6, compute_cindex=False,
        )
        if cph_ps["converged"]:
            ps_hr = round(math.exp(float(cph_ps["beta"][0])), 4)
            ps_p = float(cph_ps["p"][0])

    return {
        "valid": True,
        "n_high": int(hi.sum()),
        "events_high": int(e_v[hi].sum()),
        "median_high_months": round(float(km_hi.median_survival_time_), 2) if math.isfinite(km_hi.median_survival_time_) else np.inf,
        "n_low": int(lo.sum()),
        "events_low": int(e_v[lo].sum()),
        "median_low_months": round(float(km_lo.median_survival_time_), 2) if math.isfinite(km_lo.median_survival_time_) else np.inf,
        "hr_high_vs_low": round(math.exp(b0), 4),
        "ci95_lo": round(math.exp(b0 - 1.959964 * se0), 4),
        "ci95_hi": round(math.exp(b0 + 1.959964 * se0), 4),
        "logrank_p": float(lr.p_value),
        "schoenfeld_p": ph_p,
        "purity_subtype_adj_hr": ps_hr,
        "purity_subtype_adj_p": ps_p,
        "purity_adjusted": has_p,
        "subtype_adjusted": has_s,
    }


def mrna_matched_decile_split(pred_vec: np.ndarray, mrna_vec: np.ndarray, n_bins: int = 8) -> np.ndarray:
    q = min(n_bins, max(2, len(mrna_vec) // 20))
    bins = pd.qcut(mrna_vec, q=q, labels=False, duplicates="drop")
    high = np.zeros(len(pred_vec), dtype=bool)
    for b in np.unique(bins):
        sel = np.flatnonzero(bins == b)
        high[sel] = pred_vec[sel] > np.median(pred_vec[sel])
    return high


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--purity-subtype-tsv", type=Path, default=None)
    ap.add_argument("--purity-col", type=str, default=None)
    ap.add_argument("--subtype-col", type=str, default=None)
    cli_args, _ = ap.parse_known_args()
    # 0. Clean TABLE1B top_12_kinases_hgnc to strictly deduplicated official HGNC symbols
    t1b_path = OUT_ROOT / "tables/TABLE1B_ATLAS_8_SIGNALING_PROGRAMS_SUMMARY.tsv"
    t1c_path = OUT_ROOT / "tables/TABLE1C_ATLAS_PROGRAM_KINASE_LOADINGS_422X8.tsv"
    df_1b = pd.read_csv(t1b_path, sep="\t")
    df_1c = pd.read_csv(t1c_path, sep="\t")
    for idx_r, row in df_1b.iterrows():
        pid = row["program_id"]
        sub_c = df_1c[df_1c["program_id"] == pid].sort_values("orthogonal_loading", ascending=False)
        seen_hgnc = []
        for hsym in sub_c["hgnc_symbol"].astype(str):
            clean_h = hsym.split(" ")[0].strip()
            if clean_h and clean_h not in seen_hgnc:
                seen_hgnc.append(clean_h)
            if len(seen_hgnc) == 12:
                break
        df_1b.loc[idx_r, "top_12_kinases_hgnc"] = ", ".join(seen_hgnc)
    df_1b.to_csv(t1b_path, sep="\t", index=False)

    # Quick mathematical verification of VectorizedStrataCox vs fit_stratified_cox_fast
    rng = np.random.default_rng(7)
    tt = rng.exponential(12.0, 600) + 0.2
    ee = rng.binomial(1, 0.4, 600).astype(np.int32)
    XX = rng.normal(0, 1, (600, 3))
    ss = rng.integers(0, 12, 600).astype(str)
    ref_fit = fit_stratified_cox_fast(tt, ee, XX, strata=ss, compute_cindex=True)
    vec_fit = VectorizedStrataCox(tt, ee, ss).fit(XX, compute_cindex=True)
    assert np.max(np.abs(ref_fit["beta"] - vec_fit["beta"])) < 1e-8, "Beta mismatch!"
    assert abs(ref_fit["ll"] - vec_fit["ll"]) < 1e-8, "LL mismatch!"
    print(f"[{time.time()-t0:.2f}s] VectorizedStrataCox verified: max |delta_beta| = {np.max(np.abs(ref_fit['beta'] - vec_fit['beta'])):.2e}", flush=True)

    emap = pd.read_csv(ENZ_MAP_TSV, sep="\t")
    hgnc = emap["hgnc_symbol"].astype(str).tolist()
    kdir_nm = emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"].astype(str).tolist()
    h_to_j = {h: i for i, h in enumerate(hgnc)}
    for i, en in enumerate(kdir_nm):
        h_to_j[en] = i

    tcga = pd.read_csv(DATA_DIR / "tcga_primary_clinical_survival.tsv", sep="\t")
    tcga, purity_col, subtype_col = attach_purity_and_subtype_covariates(
        tcga, DATA_DIR, cli_args.purity_subtype_tsv, cli_args.purity_col, cli_args.subtype_col
    )
    print(f"[INFO] Purity/Subtype adjustment hooks: purity_col={purity_col}, subtype_col={subtype_col}", flush=True)
    rows_global = tcga["global_row"].to_numpy(dtype=np.int64)
    with h5py.File(DATA_DIR / "atlas_210662_matrices.h5", "r") as hm:
        E_tcga = np.asarray(hm["Y_KSEA_422"][:], dtype=np.float32)[rows_global]
        mRNA_tcga = np.asarray(hm["mRNA_z_422"][:], dtype=np.float32)[rows_global]
        F0_tcga = np.asarray(hm["F0_sub_422"][:], dtype=np.float32)[rows_global]
    with h5py.File(WORK_CACHE / "atlas_and_clinical_program_scores.h5", "r") as hp:
        prog_zh = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_zh"][:]]
        prog_en = [x.decode() if isinstance(x, bytes) else str(x) for x in hp["program_names_en"][:]]
        S_E = np.asarray(hp["atlas_S_KDIR"][:], dtype=np.float32)[rows_global]
        S_M = np.asarray(hp["atlas_S_mRNA_z"][:], dtype=np.float32)[rows_global]
        S_F = np.asarray(hp["atlas_S_F0_sub"][:], dtype=np.float32)[rows_global]
    with h5py.File(DATA_DIR / "tcga_9359_key_sites_ytotal_f0.h5", "r") as hs:
        site_labels = [x.decode() if isinstance(x, bytes) else str(x) for x in hs["site_labels"][:]]
        site_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in hs["site_genes"][:]]
        Y_sites = np.asarray(hs["Y_total"][:], dtype=np.float32)
        F0_sites = np.asarray(hs["F0"][:], dtype=np.float32)
        M_sites = np.asarray(hs["parent_mRNA_z"][:], dtype=np.float32)

    tcga["sex_male"] = np.where(tcga["sex"].isin(["M", "F"]), (tcga["sex"] == "M").astype(float), np.nan)
    tcga["stage_stratum"] = tcga["stage_major"].fillna("Unstaged").replace("", "Unstaged")
    tcga["grade_stratum"] = tcga["grade_num"].fillna(-1).astype(int).astype(str)
    for j in range(8):
        tcga[f"SP{j+1}_KDIR"] = S_E[:, j]
        tcga[f"SP{j+1}_mRNA"] = S_M[:, j]
        tcga[f"SP{j+1}_F0"] = S_F[:, j]

    # 1. TABLE2C: Druggable Kinases (K_direct) & Key Canonical Phosphosites (Y_total)
    druggable_kinases = [
        "CDK1", "CDK2", "CDK4", "CDK6", "AURKA", "AURKB", "PLK1", "CHEK1", "WEE1", "TTK", "BUB1", "MELK",
        "LCK", "ZAP70", "ITK", "JAK1", "JAK2", "JAK3", "BTK", "SYK",
        "EGFR", "ERBB2", "MET", "KDR", "FLT1", "FGFR1", "FGFR2", "FGFR3", "PDGFRB", "KIT", "FLT3", "AXL", "CSF1R", "TEK", "RET", "ALK",
        "RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "SRC", "PTK2", "ABL1",
        "AKT1", "AKT2", "MTOR", "RPS6KB1", "PRKAA1", "PRKAA2", "STK11",
        "ROCK1", "PAK1", "PAK2", "LIMK1", "TGFBR2", "ACVR1", "IRAK1", "RIPK1", "RIPK2",
    ]
    gene_site_cnt: Dict[str, int] = {}
    sel_s_idxs = []
    for idx_s, sg in enumerate(site_genes):
        if gene_site_cnt.get(sg, 0) < 3:
            sel_s_idxs.append(idx_s)
            gene_site_cnt[sg] = gene_site_cnt.get(sg, 0) + 1

    cands = []
    for kh in druggable_kinases:
        if kh in h_to_j:
            j = h_to_j[kh]
            cands.append(("Predicted_Kinase_Activity", kh, E_tcga[:, j], mRNA_tcga[:, j], F0_tcga[:, j]))
    for idx_s in sel_s_idxs:
        cands.append(("Predicted_Phosphosite_Level", site_labels[idx_s], Y_sites[:, idx_s], M_sites[:, idx_s], F0_sites[:, idx_s]))

    ks_rows = []
    for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
        base_ok = (
            tcga[t_col].notna() & (tcga[t_col] > 0) & tcga[e_col].isin([0, 1])
            & tcga["age"].notna() & tcga["sex_male"].notna()
        ).to_numpy()
        for rtype, feat, ve_all, vm_all, vf_all in cands:
            ok = base_ok & np.isfinite(ve_all) & np.isfinite(vm_all) & np.isfinite(vf_all)
            if ok.sum() < 200:
                continue
            t_v = tcga.loc[ok, t_col].to_numpy(dtype=np.float64)
            e_v = tcga.loc[ok, e_col].to_numpy(dtype=np.int32)
            st_v = (tcga.loc[ok, "cancer_code"] + "__" + tcga.loc[ok, "stage_stratum"] + "__" + tcga.loc[ok, "grade_stratum"]).to_numpy(dtype=str)
            age_s = tcga.loc[ok, "age"].to_numpy(dtype=np.float64)
            age_s = age_s / float(np.std(age_s, ddof=1))
            sex_v = tcga.loc[ok, "sex_male"].to_numpy(dtype=np.float64)

            xe = ve_all[ok].astype(np.float64)
            xm = vm_all[ok].astype(np.float64)
            xf = vf_all[ok].astype(np.float64)
            sde, sdm, sdf = float(np.std(xe, ddof=1)), float(np.std(xm, ddof=1)), float(np.std(xf, ddof=1))
            if sde < 1e-7 or sdm < 1e-7 or sdf < 1e-7:
                continue

            solver = VectorizedStrataCox(t_v, e_v, st_v)
            me = solver.fit(np.column_stack([xe / sde, age_s, sex_v]))
            mm = solver.fit(np.column_stack([xm / sdm, age_s, sex_v]))
            mf = solver.fit(np.column_stack([xf / sdf, age_s, sex_v]))

            sd_cond = conditional_sd(xe, np.column_stack([xm, xf]))
            X0 = np.column_stack([age_s, sex_v, xm / sdm, xf / sdf])
            X1 = np.column_stack([xe / sd_cond, age_s, sex_v, xm / sdm, xf / sdf])
            m0 = solver.fit(X0, compute_cindex=False)
            m1 = solver.fit(X1, compute_cindex=False)
            lrt_chi2 = max(0.0, 2.0 * float(m1["ll"] - m0["ll"]))
            lrt_p = float(stats.chi2.sf(lrt_chi2, df=1))
            b1, se1 = float(m1["beta"][0]), float(m1["se"][0])
            ph_p_joint = solver.schoenfeld_ph_p(X1, m1, feature_col=0)

            ps_hr, ps_lrt_p, ps_ph_p = np.nan, np.nan, np.nan
            ps_mat, ps_ok, has_p, has_s = _build_purity_subtype_design(tcga.loc[ok], purity_col, subtype_col)
            if ps_mat is not None and int(ps_ok.sum()) >= 150 and int(e_v[ps_ok].sum()) >= 25:
                solver_ps = VectorizedStrataCox(t_v[ps_ok], e_v[ps_ok], st_v[ps_ok])
                X0_ps = np.column_stack([X0[ps_ok], ps_mat[ps_ok]])
                X1_ps = np.column_stack([X1[ps_ok], ps_mat[ps_ok]])
                m0_ps = solver_ps.fit(X0_ps, compute_cindex=False)
                m1_ps = solver_ps.fit(X1_ps, compute_cindex=False)
                ps_hr = round(math.exp(float(m1_ps["beta"][0])), 4)
                ps_lrt_p = float(stats.chi2.sf(max(0.0, 2.0 * float(m1_ps["ll"] - m0_ps["ll"])), df=1))
                ps_ph_p = solver_ps.schoenfeld_ph_p(X1_ps, m1_ps, feature_col=0)

            ks_rows.append({
                "readout_type": rtype,
                "feature": feat,
                "endpoint": ep_name,
                "n": int(ok.sum()),
                "events": int(e_v.sum()),
                "clin_adj_hr_pred": round(math.exp(float(me["beta"][0])), 4),
                "clin_adj_p_pred": float(me["p"][0]),
                "clin_adj_hr_mrna": round(math.exp(float(mm["beta"][0])), 4),
                "clin_adj_hr_f0": round(math.exp(float(mf["beta"][0])), 4),
                "joint_hr_per_cond_sd": round(math.exp(b1), 4),
                "joint_ci95_lo": round(math.exp(b1 - 1.959964 * se1), 4),
                "joint_ci95_hi": round(math.exp(b1 + 1.959964 * se1), 4),
                "lrt_chi2_beyond_clin_mrna_f0": round(lrt_chi2, 3),
                "lrt_p_beyond_clin_mrna_f0": lrt_p,
                "schoenfeld_p": ph_p_joint,
                "ph_violation_flag": bool(math.isfinite(ph_p_joint) and ph_p_joint < 0.05),
                "purity_adjusted": has_p,
                "subtype_adjusted": has_s,
                "purity_subtype_adj_hr_per_cond_sd": ps_hr,
                "purity_subtype_adj_lrt_p": ps_lrt_p,
                "purity_subtype_adj_schoenfeld_p": ps_ph_p,
                "_ok_mask": ok,
                "_X0": X0,
                "_X1": X1,
            })

    ks_rows.sort(key=lambda r: r["lrt_p_beyond_clin_mrna_f0"])
    # Compute C-index on top 35 hits cleanly
    for i, r in enumerate(ks_rows):
        if i < 35:
            ok = r["_ok_mask"]
            ep_name = r["endpoint"]
            t_col, e_col = ("OS_months", "OS_event") if ep_name == "OS" else ("PFI_months", "PFI_event")
            solver = VectorizedStrataCox(
                tcga.loc[ok, t_col].to_numpy(dtype=np.float64),
                tcga.loc[ok, e_col].to_numpy(dtype=np.int32),
                (tcga.loc[ok, "cancer_code"] + "__" + tcga.loc[ok, "stage_stratum"] + "__" + tcga.loc[ok, "grade_stratum"]).to_numpy(dtype=str),
            )
            c0 = solver.fit(r["_X0"], compute_cindex=True)["c_index"]
            c1 = solver.fit(r["_X1"], compute_cindex=True)["c_index"]
            r["c_index_clin_mrna_f0"] = round(c0, 4)
            r["c_index_full"] = round(c1, 4)
            r["delta_c_index"] = round(c1 - c0, 4)
        else:
            r["c_index_clin_mrna_f0"] = np.nan
            r["c_index_full"] = np.nan
            r["delta_c_index"] = np.nan
        del r["_ok_mask"], r["_X0"], r["_X1"]

    df_2c = pd.DataFrame(ks_rows)
    df_2c["fdr_bh"] = bh_fdr(df_2c["lrt_p_beyond_clin_mrna_f0"])
    df_2c["clin_adj_fdr_pred"] = bh_fdr(df_2c["clin_adj_p_pred"])
    df_2c["purity_subtype_adj_fdr_bh"] = bh_fdr(df_2c["purity_subtype_adj_lrt_p"])
    df_2c = df_2c.sort_values(["fdr_bh", "lrt_p_beyond_clin_mrna_f0"]).reset_index(drop=True)
    df_2c.to_csv(OUT_ROOT / "tables/TABLE2C_TCGA_DRUGGABLE_KINASE_AND_SITE_INCREMENTAL_COX.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.2f}s] Saved TABLE2C (top 18):", flush=True)
    print(df_2c.head(18)[["readout_type", "feature", "endpoint", "n", "clin_adj_hr_pred", "joint_hr_per_cond_sd", "lrt_chi2_beyond_clin_mrna_f0", "lrt_p_beyond_clin_mrna_f0", "delta_c_index"]].to_string(index=False), flush=True)

    # 2. TABLE2D: Same-Stage & Zero-mRNA-Difference Median Survival Contrasts
    for kh in ("CDK1", "AURKA", "PLK1", "LCK", "ZAP70", "SRC", "EGFR", "MET", "KDR", "AKT1", "MAPK1", "PRKAA2"):
        j = h_to_j[kh]
        tcga[f"KIN_{kh}_KDIR"] = E_tcga[:, j]
        tcga[f"KIN_{kh}_mRNA"] = mRNA_tcga[:, j]

    features_to_check = [(f"SP{j+1}", prog_zh[j], f"SP{j+1}_KDIR", f"SP{j+1}_mRNA") for j in range(8)] + [
        (f"KIN_{kh}", f"{kh} ", f"KIN_{kh}_KDIR", f"KIN_{kh}_mRNA")
        for kh in ("CDK1", "AURKA", "PLK1", "LCK", "ZAP70", "SRC", "EGFR", "MET", "KDR", "AKT1")
    ]
    strat_km_rows = []
    cohorts_to_check = [("PanCancer", None)] + [(cc, cc) for cc in ["KIRC", "LUAD", "LUSC", "LIHC", "KIRP", "MESO", "PAAD", "BLCA", "HNSC", "SKCM", "BRCA", "STAD"]]
    for label_c, cc_filter in cohorts_to_check:
        base_c = tcga if cc_filter is None else tcga[tcga["cancer_code"] == cc_filter]
        if len(base_c) < 60:
            continue
        for st_filter in ["I", "II", "III", "IV", "I_II", "III_IV"]:
            if label_c == "PanCancer" and st_filter in ("I_II", "III_IV"):
                continue
            sub_st = base_c[base_c["stage_major"].isin(st_filter.split("_"))] if "_" in st_filter else base_c[base_c["stage_major"] == st_filter]
            if len(sub_st) < 55:
                continue
            for fid, fname_zh, ecol, mcol in features_to_check:
                for ep_nm, tc_c, ec_c in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
                    sub = sub_st[sub_st[tc_c].notna() & sub_st[ec_c].isin([0, 1]) & sub_st[ecol].notna() & sub_st[mcol].notna()]
                    if len(sub) < 55 or sub[ec_c].sum() < 18:
                        continue
                    e_arr = sub[ecol].to_numpy(dtype=np.float64)
                    m_arr = sub[mcol].to_numpy(dtype=np.float64)
                    hi_mm = mrna_matched_decile_split(e_arr, m_arr, n_bins=8)
                    km_mm = km_two_group_summary(sub, tc_c, ec_c, hi_mm, purity_col=purity_col, subtype_col=subtype_col)
                    if not km_mm["valid"]:
                        continue
                    km_raw = km_two_group_summary(sub, tc_c, ec_c, e_arr > np.median(e_arr), purity_col=purity_col, subtype_col=subtype_col)
                    if not km_raw["valid"]:
                        continue
                    m_hi, m_lo = m_arr[hi_mm], m_arr[~hi_mm]
                    sp_m = math.sqrt(((len(m_hi)-1)*m_hi.var(ddof=1) + (len(m_lo)-1)*m_lo.var(ddof=1)) / max(len(m_hi)+len(m_lo)-2, 1))
                    mrna_d = (m_hi.mean() - m_lo.mean()) / max(sp_m, 1e-8)
                    _, mrna_p = stats.mannwhitneyu(m_hi, m_lo, alternative="two-sided")
                    strat_km_rows.append({
                        "cohort": label_c,
                        "stage_stratum": st_filter,
                        "endpoint": ep_nm,
                        "feature_id": fid,
                        "feature_name_zh": fname_zh,
                        "n_total": len(sub),
                        "events_total": int(sub[ec_c].sum()),
                        "same_stage_med_high_months": km_raw["median_high_months"],
                        "same_stage_med_low_months": km_raw["median_low_months"],
                        "same_stage_hr": km_raw["hr_high_vs_low"],
                        "same_stage_ci95_lo": km_raw["ci95_lo"],
                        "same_stage_ci95_hi": km_raw["ci95_hi"],
                        "same_stage_logrank_p": km_raw["logrank_p"],
                        "same_stage_schoenfeld_p": km_raw["schoenfeld_p"],
                        "mrna_matched_mrna_cohens_d": round(mrna_d, 4),
                        "mrna_matched_mrna_mwu_p": round(float(mrna_p), 4),
                        "mrna_matched_med_high_months": km_mm["median_high_months"],
                        "mrna_matched_med_low_months": km_mm["median_low_months"],
                        "mrna_matched_hr": km_mm["hr_high_vs_low"],
                        "mrna_matched_ci95_lo": km_mm["ci95_lo"],
                        "mrna_matched_ci95_hi": km_mm["ci95_hi"],
                        "mrna_matched_logrank_p": km_mm["logrank_p"],
                        "schoenfeld_p": km_mm["schoenfeld_p"],
                        "ph_violation_flag": bool(math.isfinite(km_mm["schoenfeld_p"]) and km_mm["schoenfeld_p"] < 0.05),
                        "purity_adjusted": km_mm["purity_adjusted"],
                        "subtype_adjusted": km_mm["subtype_adjusted"],
                        "mrna_matched_purity_subtype_adj_hr": km_mm["purity_subtype_adj_hr"],
                        "mrna_matched_purity_subtype_adj_p": km_mm["purity_subtype_adj_p"],
                    })
    # Global BH-FDR across ALL scanned TCGA subgroup survival tests BEFORE ranking/filtering/plotting
    df_2d_all = pd.DataFrame(strat_km_rows)
    n_global_scanned = len(df_2d_all)
    if n_global_scanned > 0:
        df_2d_all["n_global_tests_scanned"] = n_global_scanned
        df_2d_all["same_stage_logrank_fdr"] = bh_fdr(df_2d_all["same_stage_logrank_p"].to_numpy())
        df_2d_all["mrna_matched_logrank_fdr"] = bh_fdr(df_2d_all["mrna_matched_logrank_p"].to_numpy())
        df_2d_all["mrna_matched_purity_subtype_adj_fdr"] = bh_fdr(df_2d_all["mrna_matched_purity_subtype_adj_p"].to_numpy())
        df_2d_all["passes_global_fdr05"] = df_2d_all["mrna_matched_logrank_fdr"] < 0.05
        df_2d_all = df_2d_all.sort_values(["mrna_matched_logrank_fdr", "mrna_matched_logrank_p"]).reset_index(drop=True)
    df_2d_all.to_csv(OUT_ROOT / "tables/TABLE2D_TCGA_SAME_STAGE_AND_MRNA_INVARIANT_MEDIAN_SURVIVAL_ALL_SCANNED.tsv", sep="\t", index=False)
    df_2d = df_2d_all.copy()
    df_2d.to_csv(OUT_ROOT / "tables/TABLE2D_TCGA_SAME_STAGE_AND_MRNA_INVARIANT_MEDIAN_SURVIVAL.tsv", sep="\t", index=False)
    n_fdr05 = int(df_2d["passes_global_fdr05"].sum()) if len(df_2d) > 0 else 0
    print(f"\n[{time.time()-t0:.2f}s] Saved TABLE2D (global scanned={n_global_scanned}, global BH-FDR<0.05={n_fdr05}; top 22):", flush=True)
    if len(df_2d) > 0:
        print(df_2d.head(22)[["cohort", "stage_stratum", "endpoint", "feature_id", "n_total", "mrna_matched_hr", "mrna_matched_logrank_p", "mrna_matched_logrank_fdr", "schoenfeld_p"]].to_string(index=False), flush=True)

    # 3. JAVELIN Renal 101 (TABLE3A..3C)
    from javelin_renal101_helper import run_javelin_renal101_analysis
    run_javelin_renal101_analysis()
    print(f"\n[ALL REMAINING TABLES COMPLETED IN {time.time()-t0:.2f}s!]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
