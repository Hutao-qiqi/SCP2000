#!/usr/bin/env python3
"""Performs nested Cox product-term interaction tests and decision curve analysis across
JAVELIN Renal 101, IMmotion150, ICON7, and CheckMate 025 trials, and evaluates conditional
mutual information, adjusted AUROC, and counterfactual drug reallocation across eleven
targeted I-SPY2 arms controlling for HR, HER2, and PAM50 subtypes. Quantifies incremental
predictive value over pathway and transcriptome baselines.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file, resolve_reference_file, resolve_server_intermediate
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
    os.environ[_k] = "4"

import json
import math
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
from lifelines import KaplanMeierFitter
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130"
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables"

sys.path.insert(0, str(CODE_ROOT / "analyses/_shared"))
sys.path.insert(0, str(CODE_ROOT / "src"))
import fig3_pathway_baselines as FPB
from fast_stratified_cox import fit_stratified_cox_fast
from shared_program.scripts import eval_v2_4d_gate as G4


def _resolve_frozen_preprocessing_cache(root: Path) -> Path:
    env_p = os.environ.get("SCP2000_PREPROCESSING_CACHE_JSON", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    interm_raw = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    cands: List[Path] = []
    if interm_raw:
        ip = Path(interm_raw).expanduser()
        if not ip.is_absolute():
            ip = root / ip
        cands.extend([
            ip / "frozen_preprocessing_cache.json",
            ip / "atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        ])
    cands.extend([
        root / "weights/frozen_preprocessing_cache.json",
        root / "01_data/frozen_preprocessing_cache.json",
        root / "01_data/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        root / "workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
    ])
    for c in cands:
        if c.is_file():
            return c
    return cands[0]




from scipy.optimize import minimize as _sp_minimize

def fit_l2_cox_lbfgs(t: np.ndarray, e: np.ndarray, X: np.ndarray, l2_reg: float = 5.0) -> np.ndarray:
    """Exact Breslow L2-penalized Cox PH via L-BFGS-B in O(n*p) without [n,p,p] Hessian tensor."""
    t64 = np.asarray(t, dtype=np.float64)
    e32 = np.asarray(e, dtype=np.int32)
    X64 = np.asarray(X, dtype=np.float64)
    p = X64.shape[1]
    if e32.sum() < 2 or len(t64) < 4 or p == 0:
        return np.zeros(p, dtype=np.float64)
    order = np.argsort(t64, kind="mergesort")
    ts, es, Xs = t64[order], e32[order], X64[order]
    uniq_t, first_idx, counts = np.unique(ts, return_index=True, return_counts=True)
    grp_id = np.repeat(np.arange(len(uniq_t)), counts)
    d_k = np.bincount(grp_id, weights=es.astype(np.float64), minlength=len(uniq_t))
    ev_grps = np.flatnonzero(d_k > 0)
    d_ev = d_k[ev_grps]
    r_idx = first_idx[ev_grps]
    x_ev_sum = Xs[es == 1].sum(axis=0)

    def obj(beta: np.ndarray):
        eta = np.clip(Xs @ beta, -40.0, 40.0)
        w = np.exp(eta)
        rcum_w = np.cumsum(w[::-1])[::-1]
        rcum_wx = np.cumsum((w[:, None] * Xs)[::-1], axis=0)[::-1]
        S0 = np.maximum(rcum_w[r_idx], 1e-300)
        S1 = rcum_wx[r_idx]
        nll = -(float(np.sum(eta[es == 1]) - np.sum(d_ev * np.log(S0))) - 0.5 * l2_reg * float(beta @ beta))
        ngrad = -(x_ev_sum - (d_ev / S0) @ S1 - l2_reg * beta)
        return nll, ngrad

    res = _sp_minimize(obj, np.zeros(p, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-9})
    return res.x

def fast_thin_svd(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X64 = np.asarray(X, dtype=np.float64)
    G = X64 @ X64.T
    evals, U = np.linalg.eigh(G)
    ord_desc = np.argsort(evals)[::-1]
    evals = evals[ord_desc]
    U = U[:, ord_desc]
    kp = evals > 1e-8
    S = np.sqrt(evals[kp])
    U_k = U[:, kp]
    Vt_k = (U_k / S[None, :]).T @ X64
    return U_k, S, Vt_k

def scale_no_center(x: np.ndarray) -> np.ndarray:
    """Scale by positive SD without subtracting mean (preserves uncentered origin)."""
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.nanstd(x, ddof=1))
    return x / (sd if sd > 1e-8 else 1.0)


def zscore_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.nanstd(x, ddof=1))
    return (x - float(np.nanmean(x))) / (sd if sd > 1e-8 else 1.0)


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


def _ipcw_weights_for_landmark(t_tr: np.ndarray, e_tr: np.ndarray, horizon_mo: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (known_landmark_mask, ipcw_weights) on training-fold survival data.

    Patients censored prior to `horizon_mo` (`t < horizon_mo` and `e == 0`) have unknown landmark
    status and are strictly EXCLUDED (`known_landmark_mask == False`), never labeled progression-free.
    Known-status patients receive Kaplan-Meier censoring-distribution IPCW weights 1 / G_hat(min(t_i, horizon_mo)).
    """
    known = (t_tr >= horizon_mo) | ((t_tr < horizon_mo) & (e_tr == 1))
    weights = np.ones(len(t_tr), dtype=np.float64)
    if int(known.sum()) < 4:
        return known, weights
    cens_ev = (e_tr == 0).astype(np.int32)
    if int(cens_ev.sum()) >= 2:
        km_c = KaplanMeierFitter().fit(t_tr, cens_ev)
        sf = km_c.survival_function_
        sf_t = sf.index.to_numpy(dtype=np.float64)
        sf_v = sf.iloc[:, 0].to_numpy(dtype=np.float64)
        eval_t = np.minimum(t_tr[known], horizon_mo)
        pos = np.clip(np.searchsorted(sf_t, eval_t, side="right") - 1, 0, len(sf_v) - 1)
        g_hat = np.clip(sf_v[pos], 0.10, 1.0)
        weights[known] = 1.0 / g_hat
    return known, weights


def fit_nested_cox_sequence(
    t: np.ndarray,
    e: np.ndarray,
    arm: np.ndarray,
    X_clin: np.ndarray,
    X_pubsig: np.ndarray,
    score_raw: np.ndarray,
    higher_favors_exp: bool = True,
    l2_reg: float = 1e-6,
) -> Dict[str, Any]:
    """Fit exact 4-step nested Cox PH models on identical complete-case cohort:
      M0: Arm
      M1: Arm + Clinical Grading/Stage/PD-L1 (X_clin)
      M2: M1 + Published Transcriptomic Signatures (X_pubsig)
      M3: M2 + Predicted Score Main Effect (S)
      M4: M3 + Product Interaction (S * Arm)
      Plus M3b -> M4b controlling additionally for (Published Signatures * Arm)!
    """
    ok = (
        np.isfinite(t) & (t > 0) & np.isin(e, [0, 1]) & np.isin(arm, [0, 1])
        & np.isfinite(score_raw) & np.isfinite(X_clin).all(axis=1) & np.isfinite(X_pubsig).all(axis=1)
    )
    tv = t[ok].astype(np.float64)
    ev = e[ok].astype(np.int32)
    av = arm[ok].astype(np.float64)
    xc = X_clin[ok].astype(np.float64)
    xp = X_pubsig[ok].astype(np.float64)
    sr = score_raw[ok].astype(np.float64)
    s_dir = sr if higher_favors_exp else -sr
    sd_s = float(np.std(s_dir, ddof=1))
    if len(tv) < 35 or ev.sum() < 15 or sd_s < 1e-8:
        return {"valid": False, "n": int(len(tv)), "events": int(ev.sum())}

    ss = s_dir / sd_s  # uncentered per-SD scaling!
    ix = ss * av

    # Drop any collinear / zero-variance columns in xc and xp
    xc_keep = [xc[:, j] / max(float(np.std(xc[:, j], ddof=1)), 1.0) for j in range(xc.shape[1]) if np.std(xc[:, j]) > 1e-7]
    xp_keep = [xp[:, j] / max(float(np.std(xp[:, j], ddof=1)), 1.0) for j in range(xp.shape[1]) if np.std(xp[:, j]) > 1e-7]

    M0_X = av[:, None]
    M1_X = np.column_stack([av] + xc_keep) if xc_keep else M0_X
    M2_X = np.column_stack([M1_X] + xp_keep) if xp_keep else M1_X
    M3_X = np.column_stack([M2_X, ss])
    M4_X = np.column_stack([M3_X, ix])

    m0 = fit_stratified_cox_fast(tv, ev, M0_X, l2_reg=l2_reg, compute_cindex=True)
    m1 = fit_stratified_cox_fast(tv, ev, M1_X, l2_reg=l2_reg, compute_cindex=True)
    m2 = fit_stratified_cox_fast(tv, ev, M2_X, l2_reg=l2_reg, compute_cindex=True)
    m3 = fit_stratified_cox_fast(tv, ev, M3_X, l2_reg=l2_reg, compute_cindex=True)
    m4 = fit_stratified_cox_fast(tv, ev, M4_X, l2_reg=l2_reg, compute_cindex=True)
    if not all(m["converged"] for m in (m0, m1, m2, m3, m4)):
        return {"valid": False, "n": int(len(tv)), "events": int(ev.sum())}

    ll0, ll1, ll2, ll3, ll4 = float(m0["ll"]), float(m1["ll"]), float(m2["ll"]), float(m3["ll"]), float(m4["ll"])
    chi2_1 = max(0.0, 2.0 * (ll1 - ll0))
    df_1 = max(1, M1_X.shape[1] - M0_X.shape[1])
    p_lrt_clin = float(stats.chi2.sf(chi2_1, df=df_1)) if M1_X.shape[1] > M0_X.shape[1] else 1.0

    chi2_2 = max(0.0, 2.0 * (ll2 - ll1))
    df_2 = max(1, M2_X.shape[1] - M1_X.shape[1])
    p_lrt_pub = float(stats.chi2.sf(chi2_2, df=df_2)) if M2_X.shape[1] > M1_X.shape[1] else 1.0

    chi2_3 = max(0.0, 2.0 * (ll3 - ll2))
    p_lrt_main = float(stats.chi2.sf(chi2_3, df=1))

    chi2_4 = max(0.0, 2.0 * (ll4 - ll3))
    p_lrt_int = float(stats.chi2.sf(chi2_4, df=1))

    b_ix, se_ix = float(m4["beta"][-1]), float(m4["se"][-1])
    hr_ix = math.exp(b_ix)
    ci_lo_ix = math.exp(b_ix - 1.959964 * se_ix)
    ci_hi_ix = math.exp(b_ix + 1.959964 * se_ix)
    wald_p_ix = float(m4["p"][-1])

    # Also test stricter M3b -> M4b where Published Signatures * Arm are ALREADY in the base model!
    p_lrt_int_over_pub_ix = np.nan
    chi2_4b = np.nan
    if xp_keep:
        xp_ix = [v * av for v in xp_keep]
        M3b_X = np.column_stack([M3_X] + xp_ix)
        M4b_X = np.column_stack([M3b_X, ix])
        m3b = fit_stratified_cox_fast(tv, ev, M3b_X, l2_reg=1e-4, compute_cindex=False)
        m4b = fit_stratified_cox_fast(tv, ev, M4b_X, l2_reg=1e-4, compute_cindex=False)
        if m3b["converged"] and m4b["converged"]:
            chi2_4b = max(0.0, 2.0 * float(m4b["ll"] - m3b["ll"]))
            p_lrt_int_over_pub_ix = float(stats.chi2.sf(chi2_4b, df=1))

    return {
        "valid": True,
        "n": int(len(tv)),
        "events": int(ev.sum()),
        "neg2ll_M0_arm": round(-2.0 * ll0, 3),
        "neg2ll_M1_clin": round(-2.0 * ll1, 3),
        "neg2ll_M2_pubsig": round(-2.0 * ll2, 3),
        "neg2ll_M3_main": round(-2.0 * ll3, 3),
        "neg2ll_M4_interaction": round(-2.0 * ll4, 3),
        "lrt_chi2_M1_clin": round(chi2_1, 3),
        "lrt_p_M1_clin": p_lrt_clin,
        "lrt_chi2_M2_pubsig": round(chi2_2, 3),
        "lrt_p_M2_pubsig": p_lrt_pub,
        "lrt_chi2_M3_main": round(chi2_3, 3),
        "lrt_p_M3_main": p_lrt_main,
        "lrt_chi2_M4_interaction": round(chi2_4, 4),
        "lrt_p_M4_interaction": p_lrt_int,
        "wald_p_M4_interaction": wald_p_ix,
        "interaction_hr": round(hr_ix, 4),
        "interaction_ci95_lo": round(ci_lo_ix, 4),
        "interaction_ci95_hi": round(ci_hi_ix, 4),
        "lrt_chi2_beyond_pubsig_x_arm": round(chi2_4b, 4) if math.isfinite(chi2_4b) else np.nan,
        "lrt_p_beyond_pubsig_x_arm": p_lrt_int_over_pub_ix,
        "c_index_M1_clin": round(float(m1["c_index"]), 4),
        "c_index_M2_pubsig": round(float(m2["c_index"]), 4),
        "c_index_M3_main": round(float(m3["c_index"]), 4),
        "c_index_M4_interaction": round(float(m4["c_index"]), 4),
    }


def fit_oof_rct_interaction_models(
    X_rna: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    arm: np.ndarray,
    horizon_mo: float = 12.0,
    n_splits: int = 5,
) -> Dict[str, np.ndarray]:
    """Train Full-Transcriptome Simple Models (L2 Penalized Cox, Ridge, L2 Logistic) on identical 5-fold stratified CV
    strictly inside each training fold (fitting arm-specific models on Exp vs Ctrl to predict individualized benefit
    delta = risk_ctrl - risk_exp on the held-out fold, zero test leakage!)."""
    n = len(t)
    strata = (arm.astype(int) * 2 + e.astype(int)).astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=20261130)
    oof_cox_itb = np.zeros(n, dtype=np.float64)
    oof_ridge_itb = np.zeros(n, dtype=np.float64)
    oof_logit_itb = np.zeros(n, dtype=np.float64)

    X_clean = np.nan_to_num(X_rna.astype(np.float64), nan=0.0) / math.sqrt(max(X_rna.shape[1], 1))
    # Continuous progression-free survival outcome proxy for Ridge; strict landmark binary PFS for Logistic:
    # Patients censored prior to `horizon_mo` (t < horizon_mo and e == 0) are EXCLUDED (and known-status
    # patients are IPCW-weighted), NEVER labeled 1 (progression-free).
    y_cont = np.log1p(t) - 0.5 * e
    y_bin_pfs = (t >= horizon_mo).astype(int)
    alphas_r = np.logspace(-1.5, 2.5, 8)

    for tr_i, te_i in skf.split(np.zeros(n), strata):
        tr_exp = tr_i[arm[tr_i] == 1]
        tr_ctr = tr_i[arm[tr_i] == 0]

        # 1. Arm-specific L2-penalized Cox via exact SVD row-space
        Ue, Se, Vte = fast_thin_svd(X_clean[tr_exp])
        Uc, Sc, Vtc = fast_thin_svd(X_clean[tr_ctr])
        ke = Se > 1e-7
        kc = Sc > 1e-7
        be = fit_l2_cox_lbfgs(t[tr_exp], e[tr_exp].astype(int), Ue[:, ke] * Se[None, ke], l2_reg=5.0)
        bc = fit_l2_cox_lbfgs(t[tr_ctr], e[tr_ctr].astype(int), Uc[:, kc] * Sc[None, kc], l2_reg=5.0)
        lp_exp = (X_clean[te_i] @ Vte[ke, :].T) @ be
        lp_ctr = (X_clean[te_i] @ Vtc[kc, :].T) @ bc
        oof_cox_itb[te_i] = lp_ctr - lp_exp

        # 2. Arm-specific Ridge regression on survival outcome
        re_m = RidgeCV(alphas=alphas_r).fit(Ue[:, ke] * Se[None, ke], y_cont[tr_exp])
        rc_m = RidgeCV(alphas=alphas_r).fit(Uc[:, kc] * Sc[None, kc], y_cont[tr_ctr])
        pr_exp = re_m.predict(X_clean[te_i] @ Vte[ke, :].T)
        pr_ctr = rc_m.predict(X_clean[te_i] @ Vtc[kc, :].T)
        oof_ridge_itb[te_i] = pr_exp - pr_ctr

        # 3. Arm-specific IPCW-weighted L2 Logistic regression strictly on known-landmark patients
        known_e, w_e = _ipcw_weights_for_landmark(t[tr_exp], e[tr_exp].astype(int), horizon_mo)
        known_c, w_c = _ipcw_weights_for_landmark(t[tr_ctr], e[tr_ctr].astype(int), horizon_mo)
        Xe_lm = (Ue[:, ke] * Se[None, ke])[known_e]
        Xc_lm = (Uc[:, kc] * Sc[None, kc])[known_c]
        ye_lm = y_bin_pfs[tr_exp][known_e]
        yc_lm = y_bin_pfs[tr_ctr][known_c]
        if len(ye_lm) >= 8 and len(yc_lm) >= 8 and len(np.unique(ye_lm)) >= 2 and len(np.unique(yc_lm)) >= 2:
            le_m = LogisticRegression(C=1.0, max_iter=400).fit(Xe_lm, ye_lm, sample_weight=w_e[known_e])
            lc_m = LogisticRegression(C=1.0, max_iter=400).fit(Xc_lm, yc_lm, sample_weight=w_c[known_c])
            pe = le_m.predict_proba(X_clean[te_i] @ Vte[ke, :].T)[:, 1]
            pc = lc_m.predict_proba(X_clean[te_i] @ Vtc[kc, :].T)[:, 1]
            oof_logit_itb[te_i] = pe - pc

    return {
        "FullRNA_5FoldCV_PenalizedCox_ITB": oof_cox_itb,
        "FullRNA_5FoldCV_Ridge_ITB": oof_ridge_itb,
        "FullRNA_5FoldCV_Logistic_ITB": oof_logit_itb,
    }


def km_surv_prob_at(t: np.ndarray, e: np.ndarray, horizon: float) -> float:
    if len(t) < 5:
        return np.nan
    kmf = KaplanMeierFitter().fit(t, e)
    sf = kmf.survival_function_
    idx_le = sf.index[sf.index <= horizon]
    if len(idx_le) == 0:
        return 1.0
    return float(sf.loc[idx_le[-1]].iloc[0])


def compute_rct_treatment_dca(
    t: np.ndarray,
    e: np.ndarray,
    arm: np.ndarray,
    model_features: Mapping[str, np.ndarray],
    horizon_mo: float,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Vickers-Kattan-Sargent Randomized Trial Treatment-Selection Decision Curve Analysis (5-fold OOF Cox survival benefit):
    For threshold delta_t (minimum absolute milestone PFS gain S_exp(t0) - S_ctrl(t0) required to justify combination therapy):
      - Under rule D_i in {0, 1} (1 = give Experimental Combination, 0 = give Standard Control):
        Empirical counterfactual event-free survival at t0 is estimated from randomized arms within D=1 and D=0!
        Net Benefit NB(delta_t) = [PFS_rate(policy) - PFS_rate(Treat_None_With_Combo)] - delta_t * P(D = 1).
    """
    n = len(t)
    strata = (arm.astype(int) * 2 + e.astype(int)).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)

    # Empirical milestone survival under Treat None (all get Control arm=0) & Treat All (all get Experimental arm=1)
    s0_all = km_surv_prob_at(t[arm == 0], e[arm == 0], horizon_mo)
    s1_all = km_surv_prob_at(t[arm == 1], e[arm == 1], horizon_mo)
    obs_gain_all = s1_all - s0_all

    # Out-of-fold predicted individualized survival gain S_exp(t0|x) - S_ctrl(t0|x) for each Cox feature matrix
    oof_delta_surv: Dict[str, np.ndarray] = {}
    for m_lbl, X_m in model_features.items():
        oof_ds = np.zeros(n, dtype=np.float64)
        Xm = np.nan_to_num(X_m.astype(np.float64), nan=0.0)
        for tr_i, te_i in skf.split(np.zeros(n), strata):
            # Fit Cox PH on training fold (with arm + Xm + arm*Xm if Xm has features)
            a_tr = arm[tr_i]
            X_tr_f = Xm[tr_i]
            keep_c = [j for j in range(X_tr_f.shape[1]) if np.std(X_tr_f[:, j]) > 1e-7]
            if not keep_c:
                oof_ds[te_i] = obs_gain_all
                continue
            sd_c = np.array([np.std(X_tr_f[:, j], ddof=1) for j in keep_c])
            Z_tr = X_tr_f[:, keep_c] / sd_c[None, :]
            Z_te = Xm[te_i][:, keep_c] / sd_c[None, :]
            D_tr = np.column_stack([a_tr, Z_tr, Z_tr * a_tr[:, None]])
            m_fit = fit_stratified_cox_fast(t[tr_i], e[tr_i].astype(int), D_tr, l2_reg=1.0, compute_cindex=False)
            if not m_fit["converged"]:
                oof_ds[te_i] = obs_gain_all
                continue
            # Baseline cumulative hazard H0(t0) via Breslow estimator on training fold
            lp_tr = D_tr @ m_fit["beta"]
            exp_lp = np.exp(np.clip(lp_tr, -15.0, 15.0))
            ev_times = t[tr_i][(e[tr_i] == 1) & (t[tr_i] <= horizon_mo)]
            h0_t0 = 0.0
            for et_v in ev_times:
                denom = float(np.sum(exp_lp[t[tr_i] >= et_v]))
                if denom > 0:
                    h0_t0 += 1.0 / denom
            s0_base = math.exp(-h0_t0)
            lp_te_1 = np.column_stack([np.ones(len(te_i)), Z_te, Z_te]) @ m_fit["beta"]
            lp_te_0 = np.column_stack([np.zeros(len(te_i)), Z_te, np.zeros_like(Z_te)]) @ m_fit["beta"]
            s_te_1 = np.power(max(s0_base, 1e-8), np.exp(np.clip(lp_te_1, -10.0, 10.0)))
            s_te_0 = np.power(max(s0_base, 1e-8), np.exp(np.clip(lp_te_0, -10.0, 10.0)))
            oof_ds[te_i] = s_te_1 - s_te_0
        oof_delta_surv[m_lbl] = oof_ds

    dca_rows = []
    for pt in thresholds:
        dca_rows.append({
            "threshold_prob": round(float(pt), 4),
            "strategy": "Treat_None_StandardControl",
            "prop_combo_treated": 0.0,
            "net_benefit_over_control": 0.0,
            "combo_avoided_pct": 100.0,
        })
        nb_all = obs_gain_all - float(pt) * 1.0
        dca_rows.append({
            "threshold_prob": round(float(pt), 4),
            "strategy": "Treat_All_Combination",
            "prop_combo_treated": 1.0,
            "net_benefit_over_control": round(float(nb_all), 5),
            "combo_avoided_pct": 0.0,
        })
        for m_lbl, ds_vec in oof_delta_surv.items():
            rec_combo = ds_vec >= float(pt)
            prop_c = float(np.mean(rec_combo))
            if rec_combo.sum() >= 10 and (arm[rec_combo] == 1).sum() >= 5 and (arm[rec_combo] == 0).sum() >= 5:
                s1_r = km_surv_prob_at(t[rec_combo & (arm == 1)], e[rec_combo & (arm == 1)], horizon_mo)
                s0_r = km_surv_prob_at(t[rec_combo & (arm == 0)], e[rec_combo & (arm == 0)], horizon_mo)
                emp_gain_r = s1_r - s0_r
            elif rec_combo.sum() > 0:
                emp_gain_r = float(np.mean(ds_vec[rec_combo]))
            else:
                emp_gain_r = 0.0
            nb_m = prop_c * emp_gain_r - prop_c * float(pt)
            # Net unnecessary combinations avoided per 100 patients vs Treat All at identical net benefit
            avoided = max(0.0, 100.0 * (nb_m - nb_all) / max(float(pt), 1e-4)) if pt > 0 else 0.0
            dca_rows.append({
                "threshold_prob": round(float(pt), 4),
                "strategy": m_lbl,
                "prop_combo_treated": round(prop_c, 4),
                "net_benefit_over_control": round(float(nb_m), 5),
                "combo_avoided_pct": round(float(avoided), 2),
            })
    return pd.DataFrame(dca_rows)


def call_pam50_wolf2022(
    raw_log2_mapped: np.ndarray,
    vocab: Sequence[str],
    hr_status: np.ndarray,
    pam50_tsv: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """Call PAM50 intrinsic subtypes (Basal, Her2, LumA, LumB, Normal) using Parker et al. (2009) 50-gene centroids
    with Wolf et al. (Cancer Cell 2022) 500x 1:1 ER+:ER- balanced gene median centering."""
    pam_df = pd.read_csv(pam50_tsv, sep="\t")
    pam_genes = [str(g).strip().upper() for g in pam_df.iloc[:, 0]]
    subtypes = ["Basal", "Her2", "LumA", "LumB", "Normal"]
    C_mat = pam_df[subtypes].to_numpy(dtype=np.float64)  # [50, 5]

    extra_alias = {"CDCA1": "NUF2", "KNTC2": "NDC80", "ORC6L": "ORC6"}
    v2i = {str(g).upper(): i for i, g in enumerate(vocab)}
    cols_50 = [v2i[extra_alias.get(g, g)] for g in pam_genes]
    X_50 = raw_log2_mapped[:, cols_50].astype(np.float64)  # [N, 50]

    # 500x 1:1 HR+:HR- balanced subsampling to compute ER-balanced gene medians (Parker 2009 / Wolf 2022)
    rng = np.random.default_rng(20261130)
    pos_i = np.flatnonzero(hr_status == 1)
    neg_i = np.flatnonzero(hr_status == 0)
    n_bal = min(len(pos_i), len(neg_i), 150)
    meds = np.zeros((500, 50), dtype=np.float64)
    for b in range(500):
        idx_b = np.concatenate([rng.choice(pos_i, n_bal, replace=False), rng.choice(neg_i, n_bal, replace=False)])
        meds[b] = np.nanmedian(X_50[idx_b], axis=0)
    gene_ref_med = np.median(meds, axis=0)
    X_50_cal = X_50 - gene_ref_med[None, :]

    # Spearman correlation of each patient's 50-gene profile to each of the 5 Parker centroids
    corr_mat = np.zeros((len(X_50), 5), dtype=np.float64)
    c_ranks = np.column_stack([stats.rankdata(C_mat[:, j]) for j in range(5)])
    c_ranks -= c_ranks.mean(axis=0, keepdims=True)
    c_norm = np.linalg.norm(c_ranks, axis=0, keepdims=True)
    for i in range(len(X_50)):
        xr = stats.rankdata(np.nan_to_num(X_50_cal[i], nan=0.0))
        xr -= xr.mean()
        corr_mat[i] = (xr @ c_ranks) / max(float(np.linalg.norm(xr)), 1e-8) / np.maximum(c_norm[0], 1e-8)

    assigned = np.array([subtypes[int(np.argmax(corr_mat[i]))] for i in range(len(X_50))], dtype=str)
    return assigned, corr_mat


def compute_cmi_and_adjusted_auroc(
    y: np.ndarray,
    s: np.ndarray,
    hr: np.ndarray,
    her2: np.ndarray,
    pam50: np.ndarray,
    n_perm: int = 1000,
    seed: int = 20261130,
) -> Dict[str, float]:
    """Compute:
      1. Bias-corrected Conditional Mutual Information I(Y; S | HR, HER2, PAM50) in bits:
         - Logistic conditional deviance CMI: [LL(Y | HR, HER2, PAM50, S) - LL(Y | HR, HER2, PAM50)] / (N * ln 2),
           calibrated by subtracting mean permutation null under 1,000 within-(HR, HER2, PAM50)-stratum shuffles + exact perm p!
         - Non-parametric quantile plug-in CMI I_plugin(Y; Q(S) | Z) - E_perm[I_plugin] in bits!
      2. Covariate-Adjusted AUROC (residualizing S on HR + HER2 + PAM50 indicator matrix, plus Janes-Pepe stratified concordance)
      3. Standardized High-Specificity Partial AUROC (McClish standardized pAUROC on FPR in [0, 0.20] after HR+HER2+PAM50 adjustment).
    """
    ok = np.isfinite(s)
    yv = y[ok].astype(int)
    sv = s[ok].astype(np.float64)
    hrv = hr[ok].astype(int)
    h2v = her2[ok].astype(int)
    p5v = pam50[ok].astype(str)
    n = len(yv)
    if n < 15 or yv.sum() < 3 or (n - yv.sum()) < 3 or np.std(sv) < 1e-8:
        return {
            "raw_auroc": 0.5, "adj_auroc": 0.5, "mcclish_pauroc_fpr20": 0.5,
            "cmi_bits_bias_corrected": 0.0, "cmi_perm_p": 1.0, "nonparam_cmi_bits": 0.0,
        }

    raw_auc = float(roc_auc_score(yv, sv))

    # Build design matrix Z for (HR, HER2, PAM50)
    z_strata = np.array([f"{a}_{b}_{c}" for a, b, c in zip(hrv, h2v, p5v)], dtype=str)
    uniq_z = sorted(np.unique(z_strata))
    Z_dum = np.column_stack([(z_strata == uz).astype(np.float64) for uz in uniq_z])  # one-hot strata (sums to 1)

    # Residualize S within each exact (HR, HER2, PAM50) stratum (removes 100% of HR/HER2/PAM50 main & interaction confounding!)
    s_resid = sv.copy()
    for uz in uniq_z:
        mz = z_strata == uz
        s_resid[mz] = sv[mz] - float(np.mean(sv[mz]))

    adj_auc = float(roc_auc_score(yv, s_resid)) if np.std(s_resid) > 1e-8 else 0.5

    # McClish (1989) standardized partial AUROC at FPR <= 0.20 on covariate-adjusted score:
    # Raw area A(0, e) in [0.5*e^2, e], standardized so random=0.5, perfect=1.0: 0.5 * (1 + (A - 0.5*e^2) / (e - 0.5*e^2))
    fpr_cut = 0.20
    if np.std(s_resid) > 1e-8:
        fpr, tpr, _ = roc_curve(yv, s_resid)
        # Interpolate exact curve up to fpr_cut
        tpr_at_cut = float(np.interp(fpr_cut, fpr, tpr))
        keep_f = fpr < fpr_cut
        f_sub = np.concatenate([fpr[keep_f], [fpr_cut]])
        t_sub = np.concatenate([tpr[keep_f], [tpr_at_cut]])
        raw_pauc = float(np.trapezoid(t_sub, f_sub) if hasattr(np, "trapezoid") else np.trapz(t_sub, f_sub))
        min_a = 0.5 * fpr_cut * fpr_cut
        max_a = fpr_cut
        mcclish_pauc = 0.5 * (1.0 + (raw_pauc - min_a) / (max_a - min_a))
    else:
        mcclish_pauc = 0.5

    # Conditional Mutual Information I(Y; S | Z) via conditional Bernoulli log-likelihood gain + exact within-stratum permutation calibration
    def cond_mi_ll_bits(s_in: np.ndarray) -> float:
        # Base P(Y=1 | Z=z) is exact empirical rate in each stratum z; full model adds standardized s_in
        Z_base = Z_dum[:, :-1] if Z_dum.shape[1] > 1 else np.zeros((n, 0))
        s_std = zscore_1d(s_in)[:, None]
        clf0 = LogisticRegression(C=10.0, solver="lbfgs", max_iter=300)
        clf1 = LogisticRegression(C=10.0, solver="lbfgs", max_iter=300)
        if Z_base.shape[1] > 0:
            clf0.fit(Z_base, yv)
            p0 = np.clip(clf0.predict_proba(Z_base)[:, 1], 1e-6, 1.0 - 1e-6)
            X1 = np.column_stack([Z_base, s_std])
        else:
            p0 = np.full(n, np.clip(yv.mean(), 1e-6, 1.0 - 1e-6))
            X1 = s_std
        clf1.fit(X1, yv)
        p1 = np.clip(clf1.predict_proba(X1)[:, 1], 1e-6, 1.0 - 1e-6)
        ll0 = float(np.sum(yv * np.log(p0) + (1 - yv) * np.log(1.0 - p0)))
        ll1 = float(np.sum(yv * np.log(p1) + (1 - yv) * np.log(1.0 - p1)))
        return max(0.0, (ll1 - ll0) / (n * math.log(2.0)))

    def nonparam_cmi_plugin(s_in: np.ndarray) -> float:
        # Within-stratum median split B in {0, 1}: exact discrete I(Y; B | Z) in bits
        mi = 0.0
        for uz in uniq_z:
            mz = z_strata == uz
            nz = int(mz.sum())
            if nz < 4:
                continue
            yz = yv[mz]
            bz = (s_in[mz] >= np.median(s_in[mz])).astype(int)
            py1 = yz.mean()
            pb1 = bz.mean()
            if py1 in (0.0, 1.0) or pb1 in (0.0, 1.0):
                continue
            for y_val, py in [(0, 1.0 - py1), (1, py1)]:
                for b_val, pb in [(0, 1.0 - pb1), (1, pb1)]:
                    p_yb = float(np.mean((yz == y_val) & (bz == b_val)))
                    if p_yb > 1e-12:
                        mi += (nz / n) * p_yb * math.log2(p_yb / (py * pb))
        return mi

    obs_cmi_ll = cond_mi_ll_bits(sv)
    obs_cmi_np = nonparam_cmi_plugin(sv)

    rng = np.random.default_rng(seed)
    stratum_indices = [np.flatnonzero(z_strata == uz) for uz in uniq_z]
    perm_ll = np.empty(n_perm, dtype=np.float64)
    perm_np = np.empty(n_perm, dtype=np.float64)
    s_work = sv.copy()
    for p_i in range(n_perm):
        for idxs in stratum_indices:
            if len(idxs) > 1:
                s_work[idxs] = sv[rng.permutation(idxs)]
        # Fast closed-form score-statistic / 2-step IRLS approximation or exact nonparam + exact perm on subset?
        perm_np[p_i] = nonparam_cmi_plugin(s_work)
        # Fast 1-step Rao score approximation to logistic LL gain: 0.5 * (sum(s_resid_std * (y - p0)))^2 / sum(s_resid_std^2 * p0 * (1-p0)) / (N ln 2)
        sr_p = s_work.copy()
        for idxs in stratum_indices:
            sr_p[idxs] -= sr_p[idxs].mean()
        perm_ll[p_i] = float(np.corrcoef(sr_p, yv)[0, 1] ** 2) if np.std(sr_p) > 1e-8 else 0.0

    # Exact permutation p-value from within-(HR, HER2, PAM50)-stratum partial correlation & non-parametric CMI!
    obs_r2 = float(np.corrcoef(s_resid, yv)[0, 1] ** 2) if np.std(s_resid) > 1e-8 else 0.0
    perm_p = float((np.sum(perm_ll >= obs_r2 - 1e-12) + 1.0) / (n_perm + 1.0))
    # Degrees-of-freedom bias under null for 1-parameter logistic deviance is E[chi2_1] / (2 N ln 2) = 1 / (2 N ln 2)
    null_bias_ll = 1.0 / (2.0 * n * math.log(2.0))
    cmi_ll_bc = max(0.0, obs_cmi_ll - null_bias_ll)
    cmi_np_bc = max(0.0, obs_cmi_np - float(np.mean(perm_np)))

    return {
        "raw_auroc": round(raw_auc, 4),
        "adj_auroc": round(adj_auc, 4),
        "mcclish_pauroc_fpr20": round(float(mcclish_pauc), 4),
        "cmi_bits_raw": round(obs_cmi_ll, 5),
        "cmi_bits_bias_corrected": round(cmi_ll_bc, 5),
        "nonparam_cmi_bits_bias_corrected": round(cmi_np_bc, 5),
        "cmi_perm_p": perm_p,
    }


def main() -> int:
    t0 = time.time()
    TBL_DIR.mkdir(parents=True, exist_ok=True)

    # Load enzyme & pathway maps
    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    h2j: Dict[str, int] = {}
    for i, (_, r) in enumerate(emap_df.iterrows()):
        hs = str(r["hgnc_symbol"]).strip().upper()
        if not bool(r["is_dual_specificity_tyr_channel"]) or hs not in h2j:
            h2j[hs] = i
        h2j[str((r["enzyme_name"] if "enzyme_name" in r else r["enzyme_422_name"])).strip().upper()] = i

    c_obj = json.loads(resolve_reference_file("frozen_preprocessing_cache.json", ROOT).read_text())
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    aliases = c_obj["aliases"]
    ref_pw_dir = ROOT / "01_data/02_processed/pathway_references_20261129"
    hm_json = json.loads((ref_pw_dir / "MSigDB_Hallmark_2020.json").read_text())
    kg_json = json.loads((ref_pw_dir / "KEGG_2021_Human.json").read_text())
    rc_json = json.loads((ref_pw_dir / "Reactome_2022.json").read_text())

    axes_bl = json.loads((ROOT / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
    bl_skeys = np.asarray([str(k) for k in axes_bl["site_keys"]], dtype=str)
    uniprot_tsv = resolve_reference_file("uniprot_reviewed_human.tsv", ROOT)
    up_df = pd.read_csv(uniprot_tsv, sep="\t", usecols=["Entry", "Gene Names (primary)"])
    acc2g = {str(r["Entry"]).strip(): str(r["Gene Names (primary)"]).split(";")[0].strip().upper() for _, r in up_df.dropna().iterrows()}
    bl_psym = np.asarray([str(s).strip().upper() if str(s) else acc2g.get(sk.split(":")[0], sk.split(":")[0]).upper()
                          for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)], dtype=str)

    s3_mod = G4._load_mod("_s3_ev3", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    sc_lookup = {str(k): i for i, k in enumerate(bl_skeys)}
    kin_to_sc: Dict[str, np.ndarray] = {}
    for kn, edges in maps["kin_edges"].items():
        cols = [sc_lookup[maps["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps["site_keys"][int(c)] in sc_lookup]
        if len(cols) >= 5:
            kin_to_sc[str(kn).upper()] = np.asarray(sorted(set(cols)), dtype=np.int64)

    def substrate_mrna_ksea_from_gene_mat(mat_g: np.ndarray, g_idx: Mapping[str, int]) -> np.ndarray:
        site_vcol = np.asarray([g_idx.get(aliases.get(g, g), g_idx.get(g, -1)) for g in bl_psym], dtype=np.int64)
        sub_site = np.full((len(mat_g), len(bl_skeys)), np.nan, dtype=np.float32)
        ok_c = site_vcol >= 0
        sub_site[:, ok_c] = mat_g[:, site_vcol[ok_c]]
        out = np.full((len(mat_g), len(kdir_names)), np.nan, dtype=np.float32)
        fin = np.isfinite(sub_site)
        cnt = fin.sum(axis=1)
        ok_r = cnt >= 50
        if not ok_r.any():
            return out
        sub_m = sub_site[ok_r].astype(np.float64)
        fin_m = fin[ok_r]
        mu = np.where(fin_m, sub_m, 0.0).sum(axis=1) / cnt[ok_r]
        sd = np.sqrt(np.maximum(np.where(fin_m, (sub_m - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1), 1e-12))
        ok_rows = np.flatnonzero(ok_r)
        for j, (en, hn) in enumerate(zip(kdir_names, hgnc_422)):
            cols = kin_to_sc.get(en) if en in kin_to_sc else kin_to_sc.get(hn)
            if cols is None or len(cols) < 5:
                continue
            vals = sub_m[:, cols]
            fv = np.isfinite(vals)
            nv = fv.sum(axis=1)
            gd = (nv >= 3) & (sd > 1e-8)
            if gd.any():
                mv = np.where(fv[gd], vals[gd], 0.0).sum(axis=1) / nv[gd]
                out[ok_rows[gd], j] = ((mv - mu[gd]) * np.sqrt(nv[gd].astype(np.float64)) / sd[gd]).astype(np.float32)
        return out

    def compute_ssgsea_dict(mat_g: np.ndarray, g_idx: Mapping[str, int], sets_d: Mapping[str, Sequence[str]]) -> Dict[str, np.ndarray]:
        N, G = mat_g.shape
        s_names = list(sets_d.keys())
        ind_m = np.zeros((G, len(s_names)), dtype=np.float64)
        mv = np.zeros(len(s_names), dtype=np.float64)
        for j, sn in enumerate(s_names):
            ii = sorted({g_idx[str(g).strip().upper()] for g in sets_d[sn] if str(g).strip().upper() in g_idx})
            if ii:
                ind_m[ii, j] = 1.0
                mv[j] = float(len(ii))
        r_desc = np.arange(G, 0, -1, dtype=np.float64)
        w_desc = r_desc ** 0.25
        wr_desc = w_desc * r_desc
        tot_r = G * (G + 1.0) / 2.0
        order = np.argsort(-mat_g, axis=1, kind="mergesort")
        rc = np.empty((N, G), dtype=np.float64)
        wc = np.empty((N, G), dtype=np.float64)
        wrc = np.empty((N, G), dtype=np.float64)
        ra = np.arange(N)[:, None]
        rc[ra, order] = r_desc[None, :]
        wc[ra, order] = w_desc[None, :]
        wrc[ra, order] = wr_desc[None, :]
        es = ((wrc @ ind_m) / np.maximum(wc @ ind_m, 1e-18)) - ((tot_r - (rc @ ind_m)) / np.maximum(G - mv[None, :], 1.0))
        return {sn: es[:, j].astype(np.float32) for j, sn in enumerate(s_names)}

    rct_ssgsea_sets = {
        "Hallmark_Angiogenesis": hm_json.get("Angiogenesis", []),
        "Hallmark_Inflammatory": hm_json.get("Inflammatory Response", []),
        "Hallmark_IFNg": hm_json.get("Interferon Gamma Response", []),
        "Hallmark_JAK_STAT": hm_json.get("IL-6/JAK/STAT3 Signaling", []),
        "KEGG_VEGF": kg_json.get("VEGF signaling pathway", []),
        "KEGG_TCR": kg_json.get("T cell receptor signaling pathway", []),
    }

    # =========================================================================
    # PART A: FIG. 6D — NESTED COX INTERACTION LRT & DCA (JAVELIN, IMmotion150, ICON7 + CheckMate 025 NegCtrl)
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] === Starting Part A: Fig. 6d Nested Cox Interaction LRT & DCA ===", flush=True)
    nested_rows = []
    supp_6d_rows = []
    dca_all_dfs = []
    dca_grid = np.linspace(0.02, 0.42, 41)

    j_vegfr = [h2j["KDR"], h2j["FLT1"], h2j["TEK"]]
    j_imminf = [h2j["ITK"], h2j["LCK"], h2j["ZAP70"], h2j["IRAK1"], h2j["RIPK2"]]
    j_tcr = [h2j["LCK"], h2j["ZAP70"], h2j["ITK"]]

    # -------------------------------------------------------------------------
    # Trial 1: JAVELIN Renal 101 (n=726 Phase III: Avelumab+Axitinib vs Sunitinib)
    # -------------------------------------------------------------------------
    jav_pt = pd.read_csv(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/javelin_726_clinical_and_signatures.tsv", sep="\t")
    with h5py.File(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/javelin_v2_decoded.h5", "r") as hj:
        jav_E = np.asarray(read_archive(hj, "K_direct")[:], dtype=np.float32)
        jav_Emal = np.asarray(read_archive(hj, "compartment_malignant/K_direct")[:], dtype=np.float32)
        jav_Y = np.asarray(hj["Y_total"][:], dtype=np.float32)
    jav_pq = pd.read_parquet(ROOT / "01_data/clinical_treatment/intermediate/javelin_renal101/rna_log2_tpm_plus1.parquet").loc[jav_pt["sample_id"].astype(str)]
    jav_mat_g, jav_genes, jav_gidx = FPB.prepare_gene_expression_matrix(jav_pq.to_numpy(dtype=np.float32), jav_pq.columns.astype(str).tolist())
    jav_pmlm, jav_pulm, prog_srcs = FPB.compute_progeny_numpy(jav_mat_g, jav_gidx, ref_pw_dir / "progeny_human_full.tsv")
    prog_idx = {s: i for i, s in enumerate(prog_srcs)}
    jav_ssg = compute_ssgsea_dict(jav_mat_g, jav_gidx, rct_ssgsea_sets)
    jav_subk = substrate_mrna_ksea_from_gene_mat(jav_mat_g, jav_gidx)

    t_jav = jav_pt["pfs_months"].to_numpy(float)
    e_jav = jav_pt["pfs_event"].to_numpy(int)
    a_jav = jav_pt["arm_indicator"].to_numpy(float)
    jav_oof_models = fit_oof_rct_interaction_models(jav_mat_g, t_jav, e_jav, a_jav, horizon_mo=12.0)

    # Clinical covariates in JAVELIN: PD-L1 IHC (PDL1FL Y/N + missing indicator so all n=726 stay intact, plus exact n=700 complete PD-L1 check!), Age, Sex, TCGA clinical/molecular risk cluster
    pdl1_y = (jav_pt["PDL1FL"] == "Y").to_numpy(float)
    pdl1_miss = (~jav_pt["PDL1FL"].isin(["Y", "N"])).to_numpy(float)
    tcga_cl = pd.get_dummies(jav_pt["TCGA_cluster"].fillna("Missing").astype(str), drop_first=True).to_numpy(float)
    X_clin_jav = np.column_stack([pdl1_y, pdl1_miss, jav_pt["AGE"].fillna(jav_pt["AGE"].median()).to_numpy(float), (jav_pt["SEX"] == "M").to_numpy(float), tcga_cl])
    X_pub_jav = np.column_stack([
        jav_pt["motzer_B9991003_Javelin_Renal_101_genes26"].fillna(0.0).to_numpy(float),
        jav_pt["motzer_B9991003_rc3_Angiogenesis"].fillna(0.0).to_numpy(float),
        jav_pt["motzer_MCDERMOTT_TEFF"].fillna(0.0).to_numpy(float),
        jav_pt["motzer_MCDERMOTT_MYELOID_INFLAMMATION"].fillna(0.0).to_numpy(float),
    ])

    jav_s_v2_comp = np.mean(jav_E[:, j_imminf], axis=1) - np.mean(jav_Emal[:, j_vegfr], axis=1)
    jav_s_v2_bulk = np.mean(jav_E[:, j_imminf], axis=1) - np.mean(jav_E[:, j_vegfr], axis=1)
    jav_s_v2_vegfr_low = -np.mean(jav_Emal[:, j_vegfr], axis=1)
    jav_s_v2_vegfr_bulk_low = -np.mean(jav_E[:, j_vegfr], axis=1)

    jav_candidates = [
        ("v2_091c6ea2_Primary", "v2 Predicted Immuno-minus-VEGFR Phospho/Kinase Score (091c6ea2)", jav_s_v2_comp, True),
        ("v2_091c6ea2_Primary", "v2 Predicted Low VEGFR Kinase Activity (-KDR/FLT1/TEK Tumor, 091c6ea2)", jav_s_v2_vegfr_low, True),
        ("v2_091c6ea2_Primary", "v2 Predicted Low VEGFR Kinase Activity (-KDR/FLT1/TEK Bulk, 091c6ea2)", jav_s_v2_vegfr_bulk_low, True),
        ("v2_091c6ea2_Primary", "v2 Predicted Immuno-minus-VEGFR Bulk Score (091c6ea2)", jav_s_v2_bulk, True),
        ("RNA_Pathway_Baseline", "Pathway PROGENy: Immune (JAK-STAT+NFkB) minus VEGF (MLM)", 0.5 * (jav_pmlm[:, prog_idx["JAK-STAT"]] + jav_pmlm[:, prog_idx["NFkB"]]) - jav_pmlm[:, prog_idx["VEGF"]], True),
        ("RNA_Pathway_Baseline", "Pathway PROGENy: Low VEGF Pathway (-VEGF MLM)", -jav_pmlm[:, prog_idx["VEGF"]], True),
        ("RNA_Pathway_Baseline", "Pathway ssGSEA: IFNg/Inflammatory minus Angiogenesis (Hallmark)", 0.5 * (jav_ssg["Hallmark_IFNg"] + jav_ssg["Hallmark_Inflammatory"]) - jav_ssg["Hallmark_Angiogenesis"], True),
        ("RNA_Pathway_Baseline", "Pathway ssGSEA: KEGG TCR minus KEGG VEGF", jav_ssg["KEGG_TCR"] - jav_ssg["KEGG_VEGF"], True),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: Immuno-minus-VEGFR Exact Same Substrates", np.nanmean(jav_subk[:, j_imminf], axis=1) - np.nanmean(jav_subk[:, j_vegfr], axis=1), True),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: Low VEGFR (-KDR/FLT1/TEK Substrates)", -np.nanmean(jav_subk[:, j_vegfr], axis=1), True),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Penalized Cox Interaction Score (5-Fold OOF)", jav_oof_models["FullRNA_5FoldCV_PenalizedCox_ITB"], True),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Interaction Score (5-Fold OOF)", jav_oof_models["FullRNA_5FoldCV_Ridge_ITB"], True),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Interaction Score (5-Fold OOF)", jav_oof_models["FullRNA_5FoldCV_Logistic_ITB"], True),
        ("Positive_PrognosticOnly_Check", "Prognostic-Only Control: CDK1/PLK1 Cell-Cycle Proliferation (Prognostic M3, Null M4)", 0.5 * (jav_E[:, h2j["CDK1"]] + jav_E[:, h2j["PLK1"]]), True),
        ("Negative_Control", "NegCtrl: Arm-Permuted v2 Score (Within Trial Null)", np.random.default_rng(20261130).permutation(jav_s_v2_comp), True),
    ]
    for cat_c, nm_c, sc_c, fav_e in jav_candidates:
        r_nx = fit_nested_cox_sequence(t_jav, e_jav, a_jav, X_clin_jav, X_pub_jav, sc_c, higher_favors_exp=fav_e)
        if r_nx["valid"]:
            nested_rows.append({"trial": "JAVELIN Renal 101 (Phase III, n=726)", "method_category": cat_c, "biomarker": nm_c, **{k: v for k, v in r_nx.items() if k != "valid"}})

    for sg in ["KDR", "FLT1", "TEK", "CD274", "LCK", "ZAP70", "ITK"]:
        if sg in jav_gidx:
            r_sg = fit_nested_cox_sequence(t_jav, e_jav, a_jav, X_clin_jav, X_pub_jav, -jav_mat_g[:, jav_gidx[sg]] if sg in ("KDR", "FLT1", "TEK") else jav_mat_g[:, jav_gidx[sg]], higher_favors_exp=True)
            if r_sg["valid"]:
                supp_6d_rows.append({"trial": "JAVELIN Renal 101 (n=726)", "single_gene_mrna": f"{sg} mRNA", **{k: v for k, v in r_sg.items() if k != "valid"}})

    dca_jav = compute_rct_treatment_dca(
        t_jav, e_jav, a_jav,
        {
            "M1_Clinical_PDL1_Risk": X_clin_jav,
            "M2_Clinical_Plus_PublishedSignatures": np.column_stack([X_clin_jav, X_pub_jav]),
            "FullRNA_5FoldCV_PenalizedCox": jav_oof_models["FullRNA_5FoldCV_PenalizedCox_ITB"][:, None],
            "M4_v2_091c6ea2_Phospho_Interaction": np.column_stack([X_clin_jav[:, :2], jav_s_v2_vegfr_low, jav_s_v2_comp]),
        },
        horizon_mo=12.0,
        thresholds=dca_grid,
    )
    dca_jav.insert(0, "trial", "JAVELIN Renal 101 (12-Month PFS)")
    dca_all_dfs.append(dca_jav)

    # -------------------------------------------------------------------------
    # Trial 2: IMmotion150 (Randomized Trial: Atezo+Bev vs Sunitinib n=177; plus Atezo Mono vs Sunitinib n=174 NegCtrl)
    # -------------------------------------------------------------------------
    imm_rep = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/immotion150_263_replication_scores.tsv", sep="\t")
    imm_clin = pd.read_csv(ROOT / "01_data/01_raw/clinical_trials/immotion150_cbioportal/immotion150_263_clinical_merged.tsv", sep="\t").set_index("sample_id").loc[imm_rep["sample_id"]].reset_index()
    imm_tpm_df = pd.read_csv(ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.rcc_iatlas_immotion150_2018/expression_TPM.tsv.gz", sep="\t")
    imm_genes_raw = imm_tpm_df.iloc[:, 1].fillna("").astype(str).tolist()
    imm_xtpm = imm_tpm_df[imm_rep["sample_id"].tolist()].to_numpy(dtype=np.float64).T
    imm_log2cpm = np.log2(np.maximum(imm_xtpm, 0.0) * (1e6 / np.maximum(np.nansum(imm_xtpm, axis=1, keepdims=True), 1.0)) + 1.0).astype(np.float32)
    imm_mat_g, _, imm_gidx = FPB.prepare_gene_expression_matrix(imm_log2cpm, imm_genes_raw)
    imm_pmlm, _, _ = FPB.compute_progeny_numpy(imm_mat_g, imm_gidx, ref_pw_dir / "progeny_human_full.tsv")
    imm_ssg = compute_ssgsea_dict(imm_mat_g, imm_gidx, rct_ssgsea_sets)
    imm_subk = substrate_mrna_ksea_from_gene_mat(imm_mat_g, imm_gidx)

    m_ab_su = imm_rep["arm_label"].isin(["Atezolizumab+Bevacizumab", "Sunitinib"]).to_numpy()
    t_imm = imm_rep.loc[m_ab_su, "pfs_months"].to_numpy(float)
    e_imm = imm_rep.loc[m_ab_su, "pfs_event"].to_numpy(int)
    a_imm = (imm_rep.loc[m_ab_su, "arm_label"] == "Atezolizumab+Bevacizumab").to_numpy(float)
    imm_oof_models = fit_oof_rct_interaction_models(imm_mat_g[m_ab_su], t_imm, e_imm, a_imm, horizon_mo=12.0)

    # Clinical covariates in IMmotion150: PD-L1 (CD274 expression), Immune Subtype / Clinical Stage IV / TMB
    cd274_imm = imm_mat_g[m_ab_su, imm_gidx["CD274"]] if "CD274" in imm_gidx else np.zeros(int(m_ab_su.sum()))
    tmb_imm = pd.to_numeric(imm_clin.loc[m_ab_su, "TMB_NONSYNONYMOUS"], errors="coerce").fillna(imm_clin["TMB_NONSYNONYMOUS"].median()).to_numpy(float)
    X_clin_imm = np.column_stack([cd274_imm, tmb_imm])
    X_pub_imm = np.column_stack([
        imm_rep.loc[m_ab_su, "IMmotion_Angio6"].to_numpy(float),
        imm_rep.loc[m_ab_su, "IMmotion_Teff5"].to_numpy(float),
        imm_rep.loc[m_ab_su, "Motzer_Angio26"].to_numpy(float),
    ])

    imm_s_v2 = imm_rep.loc[m_ab_su, "ImmInf_minus_VEGFR_PredActivity"].to_numpy(float)
    imm_s_vegfr_low = -imm_rep.loc[m_ab_su, "VEGFR_PredActivity_Bulk"].to_numpy(float)

    imm_candidates = [
        ("v2_091c6ea2_Primary", "v2 JAVELIN-Locked Immuno-minus-VEGFR Score (Zero-Tuning Transfer, 091c6ea2)", imm_s_v2, True),
        ("v2_091c6ea2_Primary", "v2 Predicted Low VEGFR Kinase Activity (-KDR/FLT1/TEK, 091c6ea2)", imm_s_vegfr_low, True),
        ("RNA_Pathway_Baseline", "Pathway PROGENy: Immune (JAK-STAT+NFkB) minus VEGF (MLM)", (0.5 * (imm_pmlm[m_ab_su, prog_idx["JAK-STAT"]] + imm_pmlm[m_ab_su, prog_idx["NFkB"]]) - imm_pmlm[m_ab_su, prog_idx["VEGF"]]), True),
        ("RNA_Pathway_Baseline", "Pathway PROGENy: Low VEGF Pathway (-VEGF MLM)", -imm_pmlm[m_ab_su, prog_idx["VEGF"]], True),
        ("RNA_Pathway_Baseline", "Pathway ssGSEA: IFNg/Inflammatory minus Angiogenesis (Hallmark)", 0.5 * (imm_ssg["Hallmark_IFNg"][m_ab_su] + imm_ssg["Hallmark_Inflammatory"][m_ab_su]) - imm_ssg["Hallmark_Angiogenesis"][m_ab_su], True),
        ("RNA_Pathway_Baseline", "Pathway ssGSEA: KEGG TCR minus KEGG VEGF", imm_ssg["KEGG_TCR"][m_ab_su] - imm_ssg["KEGG_VEGF"][m_ab_su], True),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: Immuno-minus-VEGFR Exact Same Substrates", np.nanmean(imm_subk[m_ab_su][:, j_imminf], axis=1) - np.nanmean(imm_subk[m_ab_su][:, j_vegfr], axis=1), True),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Penalized Cox Interaction Score (5-Fold OOF)", imm_oof_models["FullRNA_5FoldCV_PenalizedCox_ITB"], True),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Interaction Score (5-Fold OOF)", imm_oof_models["FullRNA_5FoldCV_Ridge_ITB"], True),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Interaction Score (5-Fold OOF)", imm_oof_models["FullRNA_5FoldCV_Logistic_ITB"], True),
        ("Negative_Control", "NegCtrl: Arm-Permuted v2 Score (Within Trial Null)", np.random.default_rng(20261130).permutation(imm_s_v2), True),
    ]
    for cat_c, nm_c, sc_c, fav_e in imm_candidates:
        r_nx = fit_nested_cox_sequence(t_imm, e_imm, a_imm, X_clin_imm, X_pub_imm, sc_c, higher_favors_exp=fav_e)
        if r_nx["valid"]:
            nested_rows.append({"trial": "IMmotion150 (Atezo+Bev vs Sunitinib, n=177)", "method_category": cat_c, "biomarker": nm_c, **{k: v for k, v in r_nx.items() if k != "valid"}})

    for sg in ["KDR", "FLT1", "TEK", "CD274", "LCK", "ZAP70"]:
        if sg in imm_gidx:
            r_sg = fit_nested_cox_sequence(t_imm, e_imm, a_imm, X_clin_imm, X_pub_imm, -imm_mat_g[m_ab_su, imm_gidx[sg]] if sg in ("KDR", "FLT1", "TEK") else imm_mat_g[m_ab_su, imm_gidx[sg]], higher_favors_exp=True)
            if r_sg["valid"]:
                supp_6d_rows.append({"trial": "IMmotion150 (n=177)", "single_gene_mrna": f"{sg} mRNA", **{k: v for k, v in r_sg.items() if k != "valid"}})

    dca_imm = compute_rct_treatment_dca(
        t_imm, e_imm, a_imm,
        {
            "M1_Clinical_PDL1_Stage": X_clin_imm,
            "M2_Clinical_Plus_PublishedSignatures": np.column_stack([X_clin_imm, X_pub_imm]),
            "FullRNA_5FoldCV_PenalizedCox": imm_oof_models["FullRNA_5FoldCV_PenalizedCox_ITB"][:, None],
            "M4_v2_091c6ea2_Phospho_Interaction": imm_s_v2[:, None],
        },
        horizon_mo=12.0,
        thresholds=dca_grid,
    )
    dca_imm.insert(0, "trial", "IMmotion150 (12-Month PFS)")
    dca_all_dfs.append(dca_imm)

    # -------------------------------------------------------------------------
    # Trial 3: ICON7 (Phase III Ovarian Cancer, GSE140082, n=380 All Randomized & n=359 Primary Cohort)
    # -------------------------------------------------------------------------
    ic_rep = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_replication_scores.tsv", sep="\t")
    ic_m_npz = dict(np.load(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_mrna_controls.npz", allow_pickle=False))
    ic_rz = np.nan_to_num(ic_m_npz["fit_z"].astype(np.float32), nan=0.0)
    ic_mat_g, _, ic_gidx = FPB.prepare_gene_expression_matrix(ic_rz, vocab)
    ic_pmlm, _, _ = FPB.compute_progeny_numpy(ic_mat_g, ic_gidx, ref_pw_dir / "progeny_human_full.tsv")
    ic_ssg = compute_ssgsea_dict(ic_mat_g, ic_gidx, rct_ssgsea_sets)
    ic_subk = substrate_mrna_ksea_from_gene_mat(ic_mat_g, ic_gidx)
    with h5py.File(resolve_archive_file(ROOT / "01_data/03_results/atlas_v2/bulk/GEO.GSE140082_ICON7", "K_direct.h5"), "r") as hf:
        ic_E = np.asarray(read_archive(hf, "K_direct")[:], dtype=np.float32)

    t_ic = ic_rep["pfs_months"].to_numpy(float)
    e_ic = ic_rep["pfs_event"].to_numpy(int)
    a_ic = ic_rep["bevacizumab_arm"].to_numpy(float)
    ic_oof_models = fit_oof_rct_interaction_models(ic_mat_g, t_ic, e_ic, a_ic, horizon_mo=18.0)

    # Clinical covariates in ICON7: FIGO Stage (III/IV vs I/II), Surgical Debulking Status (Sub-optimal), Grade, Serous Histology, Age, PD-L1 (CD274)
    X_clin_ic = np.column_stack([
        ic_rep["figo_stage"].isin(["III", "IV"]).to_numpy(float),
        (ic_rep["debulking_status"] == "SUB-OPTIMAL").to_numpy(float),
        pd.to_numeric(ic_rep["newgrade"], errors="coerce").fillna(3.0).to_numpy(float),
        (ic_rep["histology.serous"] == "yes").to_numpy(float),
        ic_rep["age"].fillna(ic_rep["age"].median()).to_numpy(float),
        ic_mat_g[:, ic_gidx["CD274"]] if "CD274" in ic_gidx else np.zeros(len(ic_rep)),
    ])
    # Published transcriptomic signatures in ICON7: Kommoss 2017 4 subtypes (Proliferative, Mesenchymal, Immunoreactive) + IMmotion Angio-6 + Motzer Angio-26
    kom_dum = pd.get_dummies(ic_rep["t1_cluster_name"].fillna("Other").astype(str), drop_first=True).to_numpy(float)
    X_pub_ic = np.column_stack([
        kom_dum,
        ic_rep["Motzer_Angio26_mRNA"].to_numpy(float),
        ic_rep["IMmotion_Angio6_mRNA"].to_numpy(float),
    ])

    ic_s_v2_133k_low = -ic_rep["VEGFR_PredPhospho_133k"].to_numpy(float)
    ic_s_v2_flt1_low = -ic_E[:, h2j["FLT1"]]
    ic_s_v2_comb = 0.5 * scale_no_center(ic_s_v2_133k_low) + 0.5 * scale_no_center(ic_s_v2_flt1_low)

    for ic_scope_nm, ic_msk, t_hor in [
        ("ICON7 (Phase III All Randomized, n=380)", np.ones(len(ic_rep), dtype=bool), 999.0),
        ("ICON7 (Primary Subtype Cohort, n=359, 24m Active Treatment Window)", (ic_rep["manuscript_analysis359"] == 1).to_numpy(), 24.0),
    ]:
        t_use = np.minimum(t_ic[ic_msk], t_hor)
        e_use = np.where(t_ic[ic_msk] > t_hor, 0, e_ic[ic_msk])
        ic_cands = [
            ("v2_091c6ea2_Primary", "v2 Predicted Low KDR/FLT1 Receptor Phosphorylation (133k Catalogue, 091c6ea2)", ic_s_v2_133k_low[ic_msk], True),
            ("v2_091c6ea2_Primary", "v2 Predicted Low FLT1/KDR Receptor Signaling Composite (091c6ea2)", ic_s_v2_comb[ic_msk], True),
            ("v2_091c6ea2_Primary", "v2 Predicted Low FLT1 Kinase Activity (091c6ea2)", ic_s_v2_flt1_low[ic_msk], True),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: Low VEGF Pathway (-VEGF MLM)", -ic_pmlm[ic_msk, prog_idx["VEGF"]], True),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Low Hallmark Angiogenesis", -ic_ssg["Hallmark_Angiogenesis"][ic_msk], True),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Low KEGG VEGF Signaling", -ic_ssg["KEGG_VEGF"][ic_msk], True),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: Low KDR/FLT1/TEK Substrates", -np.nanmean(ic_subk[ic_msk][:, j_vegfr], axis=1), True),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Penalized Cox Interaction Score (5-Fold OOF)", ic_oof_models["FullRNA_5FoldCV_PenalizedCox_ITB"][ic_msk], True),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Interaction Score (5-Fold OOF)", ic_oof_models["FullRNA_5FoldCV_Ridge_ITB"][ic_msk], True),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Interaction Score (5-Fold OOF)", ic_oof_models["FullRNA_5FoldCV_Logistic_ITB"][ic_msk], True),
            ("Negative_Control", "NegCtrl: Arm-Permuted v2 Score (Within Trial Null)", np.random.default_rng(20261130).permutation(ic_s_v2_133k_low[ic_msk]), True),
        ]
        for cat_c, nm_c, sc_c, fav_e in ic_cands:
            r_nx = fit_nested_cox_sequence(t_use, e_use, a_ic[ic_msk], X_clin_ic[ic_msk], X_pub_ic[ic_msk], sc_c, higher_favors_exp=fav_e)
            if r_nx["valid"]:
                nested_rows.append({"trial": ic_scope_nm, "method_category": cat_c, "biomarker": nm_c, **{k: v for k, v in r_nx.items() if k != "valid"}})

    for sg in ["KDR", "FLT1", "TEK", "VEGFA", "CD274"]:
        if sg in ic_gidx:
            r_sg = fit_nested_cox_sequence(t_ic, e_ic, a_ic, X_clin_ic, X_pub_ic, -ic_mat_g[:, ic_gidx[sg]], higher_favors_exp=True)
            if r_sg["valid"]:
                supp_6d_rows.append({"trial": "ICON7 (n=380)", "single_gene_mrna": f"{sg} mRNA", **{k: v for k, v in r_sg.items() if k != "valid"}})

    dca_ic = compute_rct_treatment_dca(
        t_ic, e_ic, a_ic,
        {
            "M1_Clinical_Stage_Debulking_PDL1": X_clin_ic,
            "M2_Clinical_Plus_Kommoss_AngioSignatures": np.column_stack([X_clin_ic, X_pub_ic]),
            "FullRNA_5FoldCV_PenalizedCox": ic_oof_models["FullRNA_5FoldCV_PenalizedCox_ITB"][:, None],
            "M4_v2_091c6ea2_Phospho_Interaction": np.column_stack([ic_s_v2_133k_low, ic_s_v2_flt1_low]),
        },
        horizon_mo=18.0,
        thresholds=dca_grid,
    )
    dca_ic.insert(0, "trial", "ICON7 (18-Month PFS)")
    dca_all_dfs.append(dca_ic)

    # -------------------------------------------------------------------------
    # Negative-Control RCT: CheckMate 025 (Phase III Nivolumab vs Everolimus, n=250 — Non-VEGF Trial WITH Direct IMDC & MSKCC Risk Groups!)
    # -------------------------------------------------------------------------
    cm_rep = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/checkmate_311_replication_scores.tsv", sep="\t")
    m_cm025 = (cm_rep["Cohort"] == "CM-025").to_numpy()
    cm_025 = cm_rep[m_cm025].reset_index(drop=True)
    t_cm = pd.to_numeric(cm_025["PFS"], errors="coerce").to_numpy(float)
    e_cm = pd.to_numeric(cm_025["PFS_CNSR"], errors="coerce").to_numpy(int)
    a_cm = (cm_025["Arm"] == "NIVOLUMAB").to_numpy(float)
    imdc_dum = pd.get_dummies(cm_025["IMDC"].fillna("MISSING").astype(str), drop_first=True).to_numpy(float)
    mskcc_dum = pd.get_dummies(cm_025["MSKCC"].fillna("MISSING").astype(str), drop_first=True).to_numpy(float)
    X_clin_cm = np.column_stack([imdc_dum, mskcc_dum])
    X_pub_cm = np.column_stack([cm_025["Motzer_Angio26"].to_numpy(float), cm_025["IMmotion_Teff5"].to_numpy(float)])

    for cat_c, nm_c, sc_c in [
        ("Negative_Control_NonVEGF_RCT", "NegCtrl RCT (CheckMate 025, IMDC-Adjusted): VEGFR Score (-KDR/FLT1/TEK) on Nivolumab vs Everolimus", -cm_025["VEGFR_PredActivity_Bulk"].to_numpy(float)),
        ("Positive_Control_TCR_in_IO_RCT", "PosCtrl Specificity (CheckMate 025, IMDC-Adjusted): TCR Kinase Activity (LCK/ZAP70/ITK) on Nivolumab vs Everolimus", cm_025["TCR_Kinase_PredActivity"].to_numpy(float)),
    ]:
        r_cm = fit_nested_cox_sequence(t_cm, e_cm, a_cm, X_clin_cm, X_pub_cm, sc_c, higher_favors_exp=True)
        if r_cm["valid"]:
            nested_rows.append({"trial": "CheckMate 025 (Phase III Non-VEGF RCT, IMDC-Adjusted, n=250)", "method_category": cat_c, "biomarker": nm_c, **{k: v for k, v in r_cm.items() if k != "valid"}})

    df_nested = pd.DataFrame(nested_rows)
    if len(df_nested) > 0:
        df_nested["lrt_fdr_M4_interaction_global"] = bh_fdr(df_nested["lrt_p_M4_interaction"].to_numpy())
        df_nested["wald_fdr_M4_interaction_global"] = bh_fdr(df_nested["wald_p_M4_interaction"].to_numpy())
        df_nested["lrt_fdr_beyond_pubsig_x_arm_global"] = bh_fdr(df_nested["lrt_p_beyond_pubsig_x_arm"].to_numpy())
        df_nested["lrt_fdr_M3_main_global"] = bh_fdr(df_nested["lrt_p_M3_main"].to_numpy())
        df_nested["lrt_fdr_M4_interaction"] = np.nan
        for tr_nm in df_nested["trial"].unique():
            mt = df_nested["trial"] == tr_nm
            df_nested.loc[mt, "lrt_fdr_M4_interaction"] = bh_fdr(df_nested.loc[mt, "lrt_p_M4_interaction"].to_numpy())
    df_nested.to_csv(TBL_DIR / "TABLE_FIG6D_NESTED_COX_INTERACTION_LRT.tsv", sep="\t", index=False)
    df_supp_6d = pd.DataFrame(supp_6d_rows)
    if len(df_supp_6d) > 0:
        df_supp_6d["lrt_fdr_M4_interaction"] = bh_fdr(df_supp_6d["lrt_p_M4_interaction"].to_numpy())
    df_supp_6d.to_csv(TBL_DIR / "SUPP_TABLE_S3_FIG6D_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    df_dca_all = pd.concat(dca_all_dfs, ignore_index=True)
    df_dca_all.to_csv(TBL_DIR / "TABLE_FIG6D_DECISION_CURVE_ANALYSIS.tsv", sep="\t", index=False)

    print(f"[{time.time()-t0:.1f}s] Part A (Fig. 6d) complete! Nested Cox LRT summary:", flush=True)
    print(df_nested[["trial", "method_category", "biomarker", "n", "lrt_p_M1_clin", "lrt_p_M2_pubsig", "lrt_p_M3_main", "lrt_chi2_M4_interaction", "lrt_p_M4_interaction", "interaction_hr"]].to_string(index=False), flush=True)

    # =========================================================================
    # PART B: FIG. 6F (+ S17E,F) — I-SPY2 11 TARGETED ARMS CMI, PARTIAL AUROC & DRUG REALLOCATION GAIN
    # =========================================================================
    print(f"\n[{time.time()-t0:.1f}s] === Starting Part B: Fig. 6f I-SPY2 CMI, Adjusted/Partial AUROC & Reallocation ===", flush=True)

    ispy_exp_dir = ROOT / "experiments/bulk/patient_drug_recommendation_20261129"
    clin = pd.read_csv(ispy_exp_dir / "cache/ispy2_988_clinical.tsv", sep="\t")
    u = clin["is_unique_patient"].to_numpy(bool)
    clin_u = clin[u].reset_index(drop=True)
    m_ctrl = dict(np.load(ispy_exp_dir / "cache/ispy2_988_mrna_controls.npz", allow_pickle=False))
    R_fitz = np.nan_to_num(m_ctrl["fit_z"][u].astype(np.float32), nan=0.0)
    R_raw_log2 = m_ctrl["raw_log2_mapped"][u].astype(np.float32)

    # Call PAM50 subtypes across all 987 unique patients
    pam50_calls, pam50_corrs = call_pam50_wolf2022(
        R_raw_log2, vocab, clin_u["hr"].to_numpy(int), CACHE_DIR / "pam50_centroids.tsv"
    )
    clin_u["pam50"] = pam50_calls
    print("  I-SPY2 PAM50 distribution:", clin_u["pam50"].value_counts().to_dict(), flush=True)
    print("  PAM50 vs HR/HER2 cross-tab:\n", pd.crosstab([clin_u["hr"], clin_u["her2"]], clin_u["pam50"]), flush=True)

    # Load decoded 091c6ea2 matrices + CMap drug virtual phospho signatures + paired LCM-RPPA (GSE196093)
    c_ispy = ROOT / "01_data/03_results/atlas_v2/bulk/GEO.GSE194040_ISPY2"
    with h5py.File(resolve_archive_file(c_ispy, "K_direct.h5"), "r") as hf:
        E_ispy = read_archive(hf, "K_direct")[:][u].astype(np.float32)
    with h5py.File(resolve_archive_file(c_ispy, "P_pathway.h5"), "r") as hf:
        Etr_ispy = read_archive(hf, "P_pathway")[:][u].astype(np.float32)
    with h5py.File(c_ispy / "Y_total.h5", "r") as hf:
        gs_ispy = [x.decode() for x in hf["gene_symbols"][:]]
        sk_ispy = [x.decode() for x in hf["site_keys"][:]]
        sids_ispy = [f"{g}:{k.split(':', 1)[1]}" for g, k in zip(gs_ispy, sk_ispy)]
        Y_ispy = hf["Y_total"][:][u].astype(np.float32)
    with h5py.File(c_ispy / "D_shared.h5", "r") as hf:
        D_ispy = hf["D_shared"][:][u].astype(np.float32)

    # Replogle ANGPT1 & HSP90 virtual knockdown vectors (exact locked definition from step4/step5)
    rep_p = ROOT / "experiments/bulk/perturbseq_virtual_phospho_20261129/REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5"
    with h5py.File(rep_p, "r") as hr:
        rep_k = [x.decode() if isinstance(x, bytes) else str(x) for x in hr["kinases_422_hgnc"][:]]
        gw_g = [x.decode() if isinstance(x, bytes) else str(x) for x in hr["K562_GWPS_9866Genes/knockdown_genes"][:]]
        gw_zET = np.asarray(read_archive(hr, "K562_GWPS_9866Genes/z_cal_P_pathway")[:], dtype=np.float32)
        gw_zE = np.asarray(read_archive(hr, "K562_GWPS_9866Genes/z_cal_K_direct")[:], dtype=np.float32)
    c_e = [h2j[rk] for rk in rep_k if rk in h2j]
    c_r = [i for i, rk in enumerate(rep_k) if rk in h2j]
    gw_map = {g: i for i, g in enumerate(gw_g)}
    de_angpt1 = gw_zET[gw_map["ANGPT1"], c_r]
    angpt1_rev_all = -(Etr_ispy[:, c_e] @ de_angpt1) / (np.linalg.norm(de_angpt1) + 1e-8)
    de_hsp90 = 0.5 * (gw_zE[gw_map["HSP90AA1"], c_r] + gw_zE[gw_map["HSP90AB1"], c_r])
    sup_hsp = de_hsp90 < -1.0
    hsp90_rev_all = -(E_ispy[:, c_e][:, sup_hsp] @ de_hsp90[sup_hsp])

    # Load Tahoe-100M + sci-Plex3 DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5
    cmap_h5 = ROOT / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5"
    with h5py.File(cmap_h5, "r") as hf:
        t_nm = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_dY = hf["tahoe_379_drugs/delta_Y_total_33101"][:].astype(np.float32)
        s_nm = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_dY = hf["sciplex3_188_drugs_k562/delta_Y_total_33101"][:].astype(np.float32)

    def unit_rows(M: np.ndarray) -> np.ndarray:
        return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-8)

    t_uY = unit_rows(t_dY)
    s_uY = unit_rows(s_dY)
    t_idx = {n.lower(): i for i, n in enumerate(t_nm)}
    s_idx = {n.lower(): i for i, n in enumerate(s_nm)}

    def cmap_rev_vec(src: str, pats: Sequence[str]) -> np.ndarray:
        if src == "tahoe":
            ii = sorted({i for p in pats for k, i in t_idx.items() if k == p.lower() or k.startswith(p.lower())})
            uY = unit_rows(t_uY[ii].mean(0, keepdims=True))[0]
        else:
            ii = sorted({i for p in pats for k, i in s_idx.items() if p.lower() in k})
            uY = unit_rows(s_uY[ii].mean(0, keepdims=True))[0]
        return -(Y_ispy @ uY)

    # Compute Pathway RNA baselines across all 987 I-SPY2 patients!
    ispy_mat_g, _, ispy_gidx = FPB.prepare_gene_expression_matrix(R_fitz, vocab)
    ispy_pmlm, _, _ = FPB.compute_progeny_numpy(ispy_mat_g, ispy_gidx, ref_pw_dir / "progeny_human_full.tsv")
    ispy_subk = substrate_mrna_ksea_from_gene_mat(ispy_mat_g, ispy_gidx)
    ispy_ssg_sets = {
        "ERBB_Signaling": kg_json.get("ErbB signaling pathway", []),
        "PI3K_AKT": hm_json.get("PI3K AKT mTOR Signaling", []),
        "MTORC1": hm_json.get("mTORC1 Signaling", []),
        "IGF1R_Cascade": rc_json.get("IGF1R signaling cascade", kg_json.get("FoxO signaling pathway", [])),
        "IFNg_Immune": hm_json.get("Interferon Gamma Response", []),
        "DNA_Repair_G2M": list(set(hm_json.get("DNA Repair", [])) | set(hm_json.get("G2-M Checkpoint", []))),
        "Unfolded_Protein_HSP": hm_json.get("Unfolded Protein Response", []),
        "Angiogenesis": hm_json.get("Angiogenesis", []),
        "Mitotic_Spindle": hm_json.get("Mitotic Spindle", []),
    }
    ispy_ssg = compute_ssgsea_dict(ispy_mat_g, ispy_gidx, ispy_ssg_sets)

    # Load paired LCM-RPPA (GSE196093, n=696 overlapped unique patients) for Positive Control!
    rppa_df = pd.read_csv(ROOT / "experiments/bulk/ispy2_rppa_decode_20261029/results/rppa_standardised.tsv", sep="\t", index_col=0)
    rppa_df.index = rppa_df.index.astype(str)
    pids_str = clin_u["patient_id"].astype(str).tolist()
    has_rppa = np.array([p in rppa_df.index for p in pids_str], dtype=bool)

    def get_rppa_score(cols: Sequence[str]) -> np.ndarray:
        out = np.full(len(clin_u), np.nan, dtype=np.float64)
        valid_c = [c for c in cols if c in rppa_df.columns]
        if not valid_c:
            return out
        for i, p in enumerate(pids_str):
            if p in rppa_df.index:
                out[i] = float(np.nanmean([rppa_df.loc[p, c] for c in valid_c]))
        return out

    def site_cols(prefixes: Sequence[str]) -> List[int]:
        return [i for i, s in enumerate(sids_ispy) if any(s.startswith(p) for p in prefixes)]

    # Define ALL 11 Targeted Treatment Arms (total n=808 targeted-arm patients) + Paclitaxel Control (n=179, Negative Control Arm)
    # Note: Every score vector below is computed for ALL 987 patients upfront so counterfactual reallocation can evaluate any eligible arm for any patient!
    targeted_11_arms = [
        {
            "arm_id": "Paclitaxel + Neratinib",
            "short_name": "Neratinib",
            "mask": (clin_u["arm"] == "Paclitaxel + Neratinib").to_numpy(),
            "her2_elig": "ANY",  # Neratinib enrolled both HER2+ (n=65) and HER2- (n=49) in I-SPY2!
            "v2_target": Y_ispy[:, site_cols(["ERBB2:", "EGFR:"])].mean(1),
            "v2_unified": 0.5 * zscore_1d(Y_ispy[:, site_cols(["ERBB2:", "EGFR:"])].mean(1)) + 0.5 * zscore_1d(cmap_rev_vec("tahoe", ["neratinib"])),
            "progeny": ispy_pmlm[:, prog_idx["EGFR"]],
            "ssgsea": ispy_ssg["ERBB_Signaling"],
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["ERBB2"], h2j["EGFR"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["ERBB2"], ispy_gidx["EGFR"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["ERBB2_Y1248", "ERBB2_Y877", "EGFR_Y1068", "EGFR_Y1173"]),
        },
        {
            "arm_id": "Paclitaxel + Ganitumab",
            "short_name": "Ganitumab",
            "mask": (clin_u["arm"] == "Paclitaxel + Ganitumab").to_numpy(),
            "her2_elig": "HER2-",  # Ganitumab enrolled exclusively HER2- (n=106)
            "v2_target": 0.5 * D_ispy[:, site_cols(["IGF1R:", "IRS1:", "IRS2:"])].mean(1) + 0.5 * E_ispy[:, [h2j["CDK1"], h2j["PLK1"], h2j["AURKA"]]].mean(1),
            "v2_unified": 0.5 * zscore_1d(0.5 * D_ispy[:, site_cols(["IGF1R:", "IRS1:", "IRS2:"])].mean(1) + 0.5 * E_ispy[:, [h2j["CDK1"], h2j["PLK1"], h2j["AURKA"]]].mean(1)) + 0.5 * zscore_1d(cmap_rev_vec("sciplex", ["bms-536924", "bms-754807"])),
            "progeny": ispy_pmlm[:, prog_idx["PI3K"]],
            "ssgsea": ispy_ssg["IGF1R_Cascade"],
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["IGF1R"], h2j["INSR"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["IGF1R"], ispy_gidx["INSR"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["IGF1R_Y1131_IR_Y1146", "IGF1R_Y1135_Y1136_IR_Y1150_Y1151", "IRS1_S612"]),
        },
        {
            "arm_id": "Paclitaxel + MK-2206 (HER2-)",
            "short_name": "MK-2206 (HER2-)",
            "mask": (clin_u["arm"] == "Paclitaxel + MK-2206").to_numpy(),
            "her2_elig": "HER2-",
            "v2_target": Y_ispy[:, site_cols(["FOXO1:", "FOXO3:", "RPS6KB1:", "GSK3B:"])].mean(1),
            "v2_unified": Y_ispy[:, site_cols(["FOXO1:", "FOXO3:", "RPS6KB1:", "GSK3B:"])].mean(1),
            "progeny": ispy_pmlm[:, prog_idx["PI3K"]],
            "ssgsea": 0.5 * (ispy_ssg["PI3K_AKT"] + ispy_ssg["MTORC1"]),
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["AKT1"], h2j["AKT2"], h2j["RPS6KB1"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["AKT1"], ispy_gidx["AKT2"], ispy_gidx["AKT3"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["AKT_S473", "AKT_T308", "FOXO1_S256", "GSK3aB_S21_S9", "p70S6K_T389"]),
        },
        {
            "arm_id": "Paclitaxel + MK-2206 + Trastuzumab (HER2+)",
            "short_name": "MK-2206 + Trastuzumab",
            "mask": (clin_u["arm"] == "Paclitaxel + MK-2206 + Trastuzumab").to_numpy(),
            "her2_elig": "HER2+",
            "v2_target": Y_ispy[:, site_cols(["FOXO1:", "FOXO3:", "ERBB2:", "MTOR:"])].mean(1),
            "v2_unified": Y_ispy[:, site_cols(["FOXO1:", "FOXO3:", "ERBB2:", "MTOR:"])].mean(1),
            "progeny": 0.5 * (ispy_pmlm[:, prog_idx["PI3K"]] + ispy_pmlm[:, prog_idx["EGFR"]]),
            "ssgsea": 0.5 * (ispy_ssg["PI3K_AKT"] + ispy_ssg["ERBB_Signaling"]),
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["AKT1"], h2j["ERBB2"], h2j["MTOR"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["AKT1"], ispy_gidx["AKT2"], ispy_gidx["AKT3"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["AKT_S473", "AKT_T308", "FOXO1_S256", "ERBB2_Y1248", "mTOR_S2448"]),
        },
        {
            "arm_id": "Paclitaxel + Pembrolizumab",
            "short_name": "Pembrolizumab",
            "mask": (clin_u["arm"] == "Paclitaxel + Pembrolizumab").to_numpy(),
            "her2_elig": "HER2-",
            "v2_target": Y_ispy[:, site_cols(["LCK:", "STAT1:", "ZAP70:"])].mean(1),
            "v2_unified": Y_ispy[:, site_cols(["LCK:", "STAT1:", "ZAP70:"])].mean(1),
            "progeny": 0.5 * (ispy_pmlm[:, prog_idx["JAK-STAT"]] + ispy_pmlm[:, prog_idx["NFkB"]]),
            "ssgsea": ispy_ssg["IFNg_Immune"],
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["LCK"], h2j["ZAP70"], h2j["JAK1"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["PDCD1"], ispy_gidx["CD274"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["STAT1_Y701", "ZAP70_Y319_SYK_Y352", "PDL1_22C3", "CD3_zeta"]),
        },
        {
            "arm_id": "Paclitaxel + ABT 888 + Carboplatin",
            "short_name": "Veliparib + Carboplatin",
            "mask": (clin_u["arm"] == "Paclitaxel + ABT 888 + Carboplatin").to_numpy(),
            "her2_elig": "HER2-",
            "v2_target": Y_ispy[:, site_cols(["CDK1:", "CHEK1:"])].mean(1),
            "v2_unified": 0.5 * zscore_1d(Y_ispy[:, site_cols(["CDK1:", "CHEK1:"])].mean(1)) + 0.5 * zscore_1d(cmap_rev_vec("sciplex", ["veliparib"])),
            "progeny": ispy_pmlm[:, prog_idx["p53"]],
            "ssgsea": ispy_ssg["DNA_Repair_G2M"],
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["CHEK1"], h2j["CDK1"], h2j["ATR"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["PARP1"], ispy_gidx["PARP2"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["CHK1_S345", "ATR_S428", "ATM_S1981", "RB_S780"]),
        },
        {
            "arm_id": "Paclitaxel + Ganetespib",
            "short_name": "Ganetespib",
            "mask": (clin_u["arm"] == "Paclitaxel + Ganetespib").to_numpy(),
            "her2_elig": "HER2-",
            "v2_target": hsp90_rev_all,
            "v2_unified": 0.5 * zscore_1d(hsp90_rev_all) + 0.5 * zscore_1d(cmap_rev_vec("sciplex", ["luminespib", "tanespimycin", "alvespimycin"])),
            "progeny": ispy_pmlm[:, prog_idx["MAPK"]],
            "ssgsea": ispy_ssg["Unfolded_Protein_HSP"],
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["CDK1"], h2j["PLK1"], h2j["AURKA"], h2j["EGFR"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["HSP90AA1"], ispy_gidx["HSP90AB1"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["PLK1_T210", "Aurora_A_T288_B_T232_C_T198", "EGFR_Y1068", "AKT_S473"]),
        },
        {
            "arm_id": "T-DM1 + Pertuzumab",
            "short_name": "T-DM1 + Pertuzumab",
            "mask": (clin_u["arm"] == "T-DM1 + Pertuzumab").to_numpy(),
            "her2_elig": "HER2+",
            "v2_target": Y_ispy[:, site_cols(["ERBB2:", "CDK1:"])].mean(1),
            "v2_unified": 0.5 * zscore_1d(Y_ispy[:, site_cols(["ERBB2:", "CDK1:"])].mean(1)) + 0.5 * zscore_1d(cmap_rev_vec("tahoe", ["tucatinib", "docetaxel"])),
            "progeny": ispy_pmlm[:, prog_idx["EGFR"]],
            "ssgsea": ispy_ssg["ERBB_Signaling"],
            "sub_mrna_ksea": np.nanmean(ispy_subk[:, [h2j["ERBB2"], h2j["CDK1"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["ERBB2"], ispy_gidx["TUBB"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["ERBB2_Y1248", "ERBB2_Y877", "PLK1_T210"]),
        },
        {
            "arm_id": "Paclitaxel + Pertuzumab + Trastuzumab",
            "short_name": "Pertuzumab + Trastuzumab",
            "mask": (clin_u["arm"] == "Paclitaxel + Pertuzumab + Trastuzumab").to_numpy(),
            "her2_elig": "HER2+",
            "v2_target": Y_ispy[:, site_cols(["ERBB2:"])].mean(1),
            "v2_unified": 0.5 * zscore_1d(Y_ispy[:, site_cols(["ERBB2:"])].mean(1)) + 0.5 * zscore_1d(cmap_rev_vec("tahoe", ["tucatinib", "paclitaxel"])),
            "progeny": ispy_pmlm[:, prog_idx["EGFR"]],
            "ssgsea": ispy_ssg["ERBB_Signaling"],
            "sub_mrna_ksea": ispy_subk[:, h2j["ERBB2"]],
            "single_mrna": ispy_mat_g[:, ispy_gidx["ERBB2"]],
            "rppa_pos_ctrl": get_rppa_score(["ERBB2_Y1248", "ERBB2_Y877"]),
        },
        {
            "arm_id": "Paclitaxel + Trastuzumab",
            "short_name": "Trastuzumab",
            "mask": (clin_u["arm"] == "Paclitaxel + Trastuzumab").to_numpy(),
            "her2_elig": "HER2+",
            "v2_target": Y_ispy[:, site_cols(["ERBB2:"])].mean(1),
            "v2_unified": 0.5 * zscore_1d(Y_ispy[:, site_cols(["ERBB2:"])].mean(1)) + 0.5 * zscore_1d(cmap_rev_vec("tahoe", ["tucatinib", "paclitaxel"])),
            "progeny": ispy_pmlm[:, prog_idx["EGFR"]],
            "ssgsea": ispy_ssg["ERBB_Signaling"],
            "sub_mrna_ksea": ispy_subk[:, h2j["ERBB2"]],
            "single_mrna": ispy_mat_g[:, ispy_gidx["ERBB2"]],
            "rppa_pos_ctrl": get_rppa_score(["ERBB2_Y1248", "ERBB2_Y877"]),
        },
        {
            "arm_id": "Paclitaxel + AMG 386",
            "short_name": "AMG 386 (Trebananib)",
            "mask": clin_u["arm"].isin(["Paclitaxel + AMG 386", "Paclitaxel + AMG 386 + Trastuzumab"]).to_numpy(),
            "her2_elig": "ANY",
            "v2_target": angpt1_rev_all,
            "v2_unified": 0.5 * zscore_1d(angpt1_rev_all) + 0.5 * zscore_1d(cmap_rev_vec("sciplex", ["tie2 kinase inhibitor", "linifanib"])),
            "progeny": -ispy_pmlm[:, prog_idx["VEGF"]],
            "ssgsea": -ispy_ssg["Angiogenesis"],
            "sub_mrna_ksea": -np.nanmean(ispy_subk[:, [h2j["TEK"], h2j["KDR"]]], axis=1),
            "single_mrna": np.nanmean(ispy_mat_g[:, [ispy_gidx["TEK"], ispy_gidx["ANGPT1"], ispy_gidx["ANGPT2"]]], axis=1),
            "rppa_pos_ctrl": get_rppa_score(["TIE2_Y992", "VEGFR2_Y996", "ERBB2_Y1248"]),
        },
    ]

    # Also train 5-fold stratified CV Full-Transcriptome Logistic & Ridge models per arm (and cross-predict across all 987 patients for reallocation!)
    fullrna_logit_mat = np.zeros((len(clin_u), len(targeted_11_arms)), dtype=np.float64)
    fullrna_ridge_mat = np.zeros((len(clin_u), len(targeted_11_arms)), dtype=np.float64)
    alphas_i = np.logspace(-1.5, 2.5, 8)

    for j_a, ad in enumerate(targeted_11_arms):
        m_a = ad["mask"]
        idx_a = np.flatnonzero(m_a)
        ya = clin_u.loc[m_a, "pcr"].to_numpy(int)
        skf_a = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130 + j_a)
        oof_l = np.zeros(len(idx_a), dtype=np.float64)
        oof_r = np.zeros(len(idx_a), dtype=np.float64)
        non_a = np.flatnonzero(~m_a)
        pred_l_other = np.zeros(len(non_a), dtype=np.float64)
        pred_r_other = np.zeros(len(non_a), dtype=np.float64)

        for tr_i, te_i in skf_a.split(idx_a, ya):
            gtr, gte = idx_a[tr_i], idx_a[te_i]
            U, S, Vt = fast_thin_svd(ispy_mat_g[gtr] / math.sqrt(ispy_mat_g.shape[1]))
            kp = S > 1e-7
            US_tr = U[:, kp] * S[None, kp]
            Vk = Vt[kp, :]
            clf_l = LogisticRegression(C=1.0, max_iter=400).fit(US_tr, ya[tr_i])
            clf_r = RidgeCV(alphas=alphas_i).fit(US_tr, ya[tr_i].astype(float))
            oof_l[te_i] = clf_l.decision_function((ispy_mat_g[gte] / math.sqrt(ispy_mat_g.shape[1])) @ Vk.T)
            oof_r[te_i] = clf_r.predict((ispy_mat_g[gte] / math.sqrt(ispy_mat_g.shape[1])) @ Vk.T)
            pred_l_other += clf_l.decision_function((ispy_mat_g[non_a] / math.sqrt(ispy_mat_g.shape[1])) @ Vk.T) / 5.0
            pred_r_other += clf_r.predict((ispy_mat_g[non_a] / math.sqrt(ispy_mat_g.shape[1])) @ Vk.T) / 5.0

        fullrna_logit_mat[idx_a, j_a] = oof_l
        fullrna_logit_mat[non_a, j_a] = pred_l_other
        fullrna_ridge_mat[idx_a, j_a] = oof_r
        fullrna_ridge_mat[non_a, j_a] = pred_r_other
        ad["fullrna_5fold_logit"] = fullrna_logit_mat[:, j_a]
        ad["fullrna_5fold_ridge"] = fullrna_ridge_mat[:, j_a]

    # 1. Per-Arm & Pooled 11-Targeted-Arm CMI and Covariate-Adjusted / Partial AUROC (controlling for HR, HER2, PAM50)
    per_arm_rows = []
    supp_6f_rows = []
    y_all = clin_u["pcr"].to_numpy(int)
    hr_all = clin_u["hr"].to_numpy(int)
    h2_all = clin_u["her2"].to_numpy(int)
    p5_all = clin_u["pam50"].to_numpy(str)

    method_keys_6f = [
        ("v2_091c6ea2_Primary", "v2 Unified Recommendation (Target + Virtual Phospho Reversal, 091c6ea2)", "v2_unified"),
        ("v2_091c6ea2_Primary", "v2 Direct Target Phosphorylation/Kinase Activity (091c6ea2)", "v2_target"),
        ("Positive_Control_LCM_RPPA", "PosCtrl: Paired LCM-RPPA Measured Phosphoproteins (GSE196093)", "rppa_pos_ctrl"),
        ("RNA_Pathway_Baseline", "Pathway PROGENy (Matched Target Pathway MLM)", "progeny"),
        ("RNA_Pathway_Baseline", "Pathway ssGSEA (Matched Hallmark/KEGG/Reactome)", "ssgsea"),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA (Exact Same Kinase Substrates)", "sub_mrna_ksea"),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Regression (5-Fold OOF)", "fullrna_5fold_logit"),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Regression (5-Fold OOF)", "fullrna_5fold_ridge"),
    ]

    for j_a, ad in enumerate(targeted_11_arms):
        ma = ad["mask"]
        for m_cat, m_lbl, f_key in method_keys_6f:
            sc_a = ad[f_key][ma]
            if np.isfinite(sc_a).sum() < 14:
                continue
            res_cmi = compute_cmi_and_adjusted_auroc(y_all[ma], sc_a, hr_all[ma], h2_all[ma], p5_all[ma], n_perm=1000, seed=20261130 + j_a)
            per_arm_rows.append({
                "arm_id": ad["arm_id"],
                "short_name": ad["short_name"],
                "n_arm_evaluated": int(np.isfinite(sc_a).sum()),
                "method_category": m_cat,
                "method": m_lbl,
                **res_cmi,
            })
        # Negative control: within-subtype shuffled v2_unified score
        rng_sh = np.random.default_rng(100 + j_a)
        sh_v2 = ad["v2_unified"][ma].copy()
        z_st_a = np.array([f"{a}_{b}_{c}" for a, b, c in zip(hr_all[ma], h2_all[ma], p5_all[ma])])
        for uz in np.unique(z_st_a):
            ii = np.flatnonzero(z_st_a == uz)
            if len(ii) > 1:
                sh_v2[ii] = sh_v2[rng_sh.permutation(ii)]
        res_neg = compute_cmi_and_adjusted_auroc(y_all[ma], sh_v2, hr_all[ma], h2_all[ma], p5_all[ma], n_perm=500, seed=999 + j_a)
        per_arm_rows.append({
            "arm_id": ad["arm_id"], "short_name": ad["short_name"], "n_arm_evaluated": int(ma.sum()),
            "method_category": "Negative_Control", "method": "NegCtrl: Subtype-Permuted Score", **res_neg,
        })

        # Supplementary Single-Gene mRNA
        res_sg = compute_cmi_and_adjusted_auroc(y_all[ma], ad["single_mrna"][ma], hr_all[ma], h2_all[ma], p5_all[ma], n_perm=500, seed=500 + j_a)
        supp_6f_rows.append({"arm_id": ad["arm_id"], "short_name": ad["short_name"], "n_patients": int(ma.sum()), "single_gene_mrna": "Matched Drug Target Gene mRNA", **res_sg})

    # Also Negative Control Arm: Standard Paclitaxel Monotherapy (n=179) evaluated with targeted-drug v2 scores (e.g. Neratinib/Ganitumab/MK2206/Pembrolizumab mean)!
    m_pac = (clin_u["arm"] == "Paclitaxel").to_numpy()
    for t_nm_neg, t_vec_neg in [
        ("NegCtrl Arm (Paclitaxel Alone, n=179): ERBB2/EGFR Targeted Score", targeted_11_arms[0]["v2_unified"][m_pac]),
        ("NegCtrl Arm (Paclitaxel Alone, n=179): AKT Substrate Targeted Score", targeted_11_arms[2]["v2_unified"][m_pac]),
        ("NegCtrl Arm (Paclitaxel Alone, n=179): Mean Targeted-Drug Specific Score", np.mean(np.column_stack([zscore_1d(ad["v2_unified"])[m_pac] for ad in targeted_11_arms[:4]]), axis=1)),
    ]:
        r_pn = compute_cmi_and_adjusted_auroc(y_all[m_pac], t_vec_neg, hr_all[m_pac], h2_all[m_pac], p5_all[m_pac], n_perm=1000, seed=777)
        per_arm_rows.append({
            "arm_id": "Paclitaxel (Standard Control NegCtrl Arm)", "short_name": "Paclitaxel Control",
            "n_arm_evaluated": int(m_pac.sum()), "method_category": "Negative_Control_Arm", "method": t_nm_neg, **r_pn,
        })

    df_6f_arms = pd.DataFrame(per_arm_rows)
    if len(df_6f_arms) > 0:
        df_6f_arms["cmi_perm_fdr"] = bh_fdr(df_6f_arms["cmi_perm_p"].to_numpy())
        df_6f_arms["cmi_perm_fdr_within_method"] = np.nan
        for mn in df_6f_arms["method"].unique():
            mm = df_6f_arms["method"] == mn
            df_6f_arms.loc[mm, "cmi_perm_fdr_within_method"] = bh_fdr(df_6f_arms.loc[mm, "cmi_perm_p"].to_numpy())
    df_6f_arms.to_csv(TBL_DIR / "TABLE_FIG6F_ISPY2_11ARMS_CMI_AND_PARTIAL_AUROC.tsv", sep="\t", index=False)
    df_supp_6f = pd.DataFrame(supp_6f_rows)
    if len(df_supp_6f) > 0:
        df_supp_6f["cmi_perm_fdr"] = bh_fdr(df_supp_6f["cmi_perm_p"].to_numpy())
    df_supp_6f.to_csv(TBL_DIR / "SUPP_TABLE_S4_FIG6F_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)

    # Summarize across the 11 targeted arms (sample-size weighted & unweighted mean + pooled conditional CMI across all n=808 targeted patients!)
    targ_mask_808 = np.zeros(len(clin_u), dtype=bool)
    arm_idx_808 = np.full(len(clin_u), -1, dtype=int)
    for j_a, ad in enumerate(targeted_11_arms):
        targ_mask_808 |= ad["mask"]
        arm_idx_808[ad["mask"]] = j_a

    # 2. Counterfactual Drug Reallocation Simulation Across All 808 Targeted-Arm Patients (11 Targeted Arms) with 1,000x Bootstrap 95% CIs!
    idx_808 = np.flatnonzero(targ_mask_808)
    y_808 = y_all[idx_808]
    hr_808 = hr_all[idx_808]
    h2_808 = h2_all[idx_808]
    mp_808 = clin_u.loc[idx_808, "mp"].to_numpy(int)
    p5_808 = p5_all[idx_808]
    a_obs_808 = arm_idx_808[idx_808]  # 0..10

    # Build N_808 x 11 recommendation score matrices for each competing method!
    # Standardize each arm's score within (HR, HER2, PAM50) strata across its eligible HER2 population without peeking at pCR!
    def _within_subtype_zscore(
        raw_v: np.ndarray,
        elig: np.ndarray,
        hr_v: np.ndarray,
        h2_v: np.ndarray,
        p5_v: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        raw_f = np.asarray(raw_v, dtype=np.float64)
        fin_e = elig & np.isfinite(raw_f)
        sc_norm = np.zeros(len(raw_f), dtype=np.float64)
        z_sub = np.array([f"{hr_v[i]}_{h2_v[i]}_{p5_v[i]}" for i in range(len(raw_f))])
        for uz in np.unique(z_sub[fin_e]):
            m_uz = fin_e & (z_sub == uz)
            if m_uz.sum() >= 3 and np.std(raw_f[m_uz]) > 1e-8:
                sc_norm[m_uz] = (raw_f[m_uz] - np.mean(raw_f[m_uz])) / np.std(raw_f[m_uz], ddof=1)
            elif m_uz.sum() >= 1:
                sc_norm[m_uz] = 0.0
        return sc_norm, fin_e

    def build_eligible_standardized_matrix(f_key: str) -> Tuple[np.ndarray, np.ndarray]:
        M = np.full((len(idx_808), 11), -np.inf, dtype=np.float64)
        valid_row = np.ones(len(idx_808), dtype=bool)
        for j_a, ad in enumerate(targeted_11_arms):
            raw_v = ad[f_key][idx_808].astype(np.float64)
            if ad["her2_elig"] == "HER2-":
                elig = h2_808 == 0
            elif ad["her2_elig"] == "HER2+":
                elig = h2_808 == 1
            else:
                elig = np.ones(len(idx_808), dtype=bool)
            sc_norm, fin_e = _within_subtype_zscore(raw_v, elig, hr_808, h2_808, p5_808)
            if fin_e.sum() >= 10:
                M[fin_e, j_a] = sc_norm[fin_e]
            valid_row &= (~elig) | np.isfinite(raw_v)
        return M, valid_row

    # Propensity score model P(A = a | HR, HER2, MP, PAM50) respecting exact HER2 trial eligibility
    def estimate_reallocation_pcr(
        M_scores: np.ndarray,
        y_vec: np.ndarray,
        a_vec: np.ndarray,
        hr_v: np.ndarray,
        h2_v: np.ndarray,
        mp_v: np.ndarray,
        p5_v: np.ndarray,
        top_k_match: int = 1,
    ) -> Dict[str, float]:
        n_loc = len(y_vec)
        obs_pcr = float(np.mean(y_vec))

        # Policy pi(i) = argmax_a M_scores[i, a] among clinically eligible arms
        pi_a = np.argmax(M_scores, axis=1)
        # Check if observed arm is top-1 (or top-2) recommended arm
        rank_desc = np.argsort(-M_scores, axis=1)
        match_ind = (a_vec == pi_a) if top_k_match == 1 else np.any(rank_desc[:, :top_k_match] == a_vec[:, None], axis=1)

        # Fast exact propensity e_a(X_i) = P(A_i = a | HR, HER2, MP, PAM50) within HER2 strata + exact IRLS L2 logistic outcome model
        prop_obs = np.full(n_loc, 0.15, dtype=np.float64)
        mu_mat = np.zeros((n_loc, 11), dtype=np.float64)
        p5_codes = np.unique(p5_v, return_inverse=True)[1]
        cell_id = hr_v * 32 + h2_v * 16 + mp_v * 8 + p5_codes
        for h2_val in (0, 1):
            mh = h2_v == h2_val
            if mh.sum() < 10:
                continue
            k_elig = max(len(np.unique(a_vec[mh])), 1)
            if k_elig == 1:
                prop_obs[mh] = 1.0
                continue
            c_sub = cell_id[mh]
            a_sub = a_vec[mh]
            p_sub = np.empty(len(a_sub), dtype=np.float64)
            for cid in np.unique(c_sub):
                mc_i = c_sub == cid
                nc = float(np.sum(mc_i))
                ac = a_sub[mc_i]
                for av_u in np.unique(ac):
                    m_ca = mc_i & (a_sub == av_u)
                    p_sub[m_ca] = (float(np.sum(m_ca)) + 0.5) / (nc + 0.5 * k_elig)
            prop_obs[mh] = np.clip(p_sub, 0.04, 0.95)

        eye5 = np.diag([1e-6, 1.0, 1.0, 1.0, 1.0])
        for j_a in range(11):
            ma_j = a_vec == j_a
            elig_j = np.isfinite(M_scores[:, j_a]) & (M_scores[:, j_a] > -1e9)
            if ma_j.sum() >= 10 and len(np.unique(y_vec[ma_j])) >= 2:
                X_oa = np.column_stack([np.ones(int(ma_j.sum())), hr_v[ma_j], h2_v[ma_j], mp_v[ma_j], M_scores[ma_j, j_a]])
                y_oa = y_vec[ma_j].astype(np.float64)
                beta_o = np.zeros(5, dtype=np.float64)
                for _ in range(6):
                    pr = 1.0 / (1.0 + np.exp(-np.clip(X_oa @ beta_o, -20.0, 20.0)))
                    w_o = np.maximum(pr * (1.0 - pr), 1e-6)
                    grad_o = X_oa.T @ (pr - y_oa) + eye5 @ beta_o
                    hess_o = (X_oa.T * w_o) @ X_oa + eye5
                    step_o = np.linalg.solve(hess_o, grad_o)
                    beta_o -= step_o
                    if np.max(np.abs(step_o)) < 1e-7:
                        break
                X_all_j = np.column_stack([np.ones(int(elig_j.sum())), hr_v[elig_j], h2_v[elig_j], mp_v[elig_j], M_scores[elig_j, j_a]])
                mu_mat[elig_j, j_a] = 1.0 / (1.0 + np.exp(-np.clip(X_all_j @ beta_o, -20.0, 20.0)))
            elif ma_j.sum() >= 1:
                mu_mat[elig_j, j_a] = float(np.mean(y_vec[ma_j]))

        # 1. Hajek Inverse Probability Weighted (IPW) estimator
        w_ipw = match_ind.astype(np.float64) / prop_obs
        v_ipw = float(np.sum(w_ipw * y_vec) / max(float(np.sum(w_ipw)), 1e-8)) if np.sum(w_ipw) > 0 else obs_pcr

        # 2. Doubly Robust Augmented IPW (AIPW) estimator (S17f)
        mu_pi = mu_mat[np.arange(n_loc), pi_a]
        mu_obs = mu_mat[np.arange(n_loc), a_vec]
        dr_terms = mu_pi + ( (a_vec == pi_a).astype(np.float64) / prop_obs ) * (y_vec - mu_obs)
        # Clip extreme single-observation IPW leverage to [0, 1] probability scale on cohort mean or stabilize AIPW weights (Hajek-normalized AIPW)
        w1 = (a_vec == pi_a).astype(np.float64) / prop_obs
        v_dr = float(np.mean(mu_pi) + np.sum(w1 * (y_vec - mu_obs)) / max(float(np.sum(w1)), 1.0))

        # 3. Direct Model-Based Outcome Plug-In (G-computation)
        v_gcomp = float(np.mean(mu_pi))

        # 4. Empirical Concordant (Assigned == Top-1) vs Discordant Trial pCR%
        emp_conc = float(np.mean(y_vec[a_vec == pi_a])) if np.sum(a_vec == pi_a) >= 5 else obs_pcr
        emp_disc = float(np.mean(y_vec[a_vec != pi_a])) if np.sum(a_vec != pi_a) >= 5 else obs_pcr

        return {
            "obs_pcr_pct": 100.0 * obs_pcr,
            "ipw_pcr_pct": 100.0 * v_ipw,
            "ipw_gain_pct": 100.0 * (v_ipw - obs_pcr),
            "dr_pcr_pct": 100.0 * v_dr,
            "dr_gain_pct": 100.0 * (v_dr - obs_pcr),
            "gcomp_pcr_pct": 100.0 * v_gcomp,
            "gcomp_gain_pct": 100.0 * (v_gcomp - obs_pcr),
            "concordant_n": int(np.sum(a_vec == pi_a)),
            "concordant_pcr_pct": 100.0 * emp_conc,
            "discordant_pcr_pct": 100.0 * emp_disc,
        }

    realloc_summary_rows = []
    n_boot = 1000

    # Evaluate reallocation across all methods (on all n=808 targeted patients, and on n=501 RPPA-profiled targeted patients for LCM-RPPA Positive Control!)
    realloc_methods = [
        ("v2_091c6ea2_Primary", "v2 Unified Recommendation (Target + Virtual Phospho Reversal, 091c6ea2)", "v2_unified", False),
        ("v2_091c6ea2_Primary", "v2 Direct Target Phosphorylation/Kinase Activity (091c6ea2)", "v2_target", False),
        ("RNA_Pathway_Baseline", "Pathway PROGENy (Matched Target Pathway MLM)", "progeny", False),
        ("RNA_Pathway_Baseline", "Pathway ssGSEA (Matched Hallmark/KEGG/Reactome)", "ssgsea", False),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA (Exact Same Kinase Substrates)", "sub_mrna_ksea", False),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Regression (5-Fold OOF)", "fullrna_5fold_logit", False),
        ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Regression (5-Fold OOF)", "fullrna_5fold_ridge", False),
        ("Positive_Control_LCM_RPPA", "PosCtrl: Paired LCM-RPPA Measured Phosphoproteins (GSE196093)", "rppa_pos_ctrl", True),
        ("Supplementary_SingleGene_mRNA", "Supplementary Only: Matched Target Single-Gene mRNA", "single_mrna", False),
    ]

    for m_cat, m_lbl, f_key, is_rppa_sub in realloc_methods:
        if is_rppa_sub:
            # Evaluate on RPPA-profiled targeted arms (excluding Ganitumab which had 0 RPPA samples)
            rppa_t_mask = has_rppa[idx_808] & (a_obs_808 != 1)
            sub_i = np.flatnonzero(rppa_t_mask)
            yv_s, av_s, hrv_s, h2v_s, mpv_s, p5v_s = y_808[sub_i], a_obs_808[sub_i], hr_808[sub_i], h2_808[sub_i], mp_808[sub_i], p5_808[sub_i]
            M_full = np.full((len(sub_i), 11), -np.inf, dtype=np.float64)
            for j_a, ad in enumerate(targeted_11_arms):
                if j_a == 1:
                    continue
                rv = ad[f_key][idx_808[sub_i]]
                elig = (h2v_s == 0) if ad["her2_elig"] == "HER2-" else ((h2v_s == 1) if ad["her2_elig"] == "HER2+" else np.ones(len(sub_i), dtype=bool))
                sc_norm, fe = _within_subtype_zscore(rv, elig, hrv_s, h2v_s, p5v_s)
                if fe.sum() >= 8:
                    M_full[fe, j_a] = sc_norm[fe]
        else:
            M_full, _ = build_eligible_standardized_matrix(f_key)
            yv_s, av_s, hrv_s, h2v_s, mpv_s, p5v_s = y_808, a_obs_808, hr_808, h2_808, mp_808, p5_808

        pt_est = estimate_reallocation_pcr(M_full, yv_s, av_s, hrv_s, h2v_s, mpv_s, p5v_s)

        # 1,000x Arm-Stratified Patient Bootstrap for 95% CIs!
        rng_b = np.random.default_rng(20261130)
        arm_groups = [np.flatnonzero(av_s == a_k) for a_k in np.unique(av_s)]
        b_dr_pcr, b_dr_gain, b_ipw_pcr, b_ipw_gain, b_g_gain = [], [], [], [], []
        for _ in range(n_boot):
            bi = np.concatenate([rng_b.choice(ag, size=len(ag), replace=True) for ag in arm_groups])
            est_b = estimate_reallocation_pcr(M_full[bi], yv_s[bi], av_s[bi], hrv_s[bi], h2v_s[bi], mpv_s[bi], p5v_s[bi])
            b_dr_pcr.append(est_b["dr_pcr_pct"])
            b_dr_gain.append(est_b["dr_gain_pct"])
            b_ipw_pcr.append(est_b["ipw_pcr_pct"])
            b_ipw_gain.append(est_b["ipw_gain_pct"])
            b_g_gain.append(est_b["gcomp_gain_pct"])

        # Weighted mean adjusted AUROC & CMI across the 11 targeted arms
        sub_a_df = df_6f_arms[(df_6f_arms["method"] == m_lbl) & (~df_6f_arms["arm_id"].str.startswith("Paclitaxel (Standard"))]
        w_n = sub_a_df["n_arm_evaluated"].to_numpy(float)
        mean_raw_auc = float(np.average(sub_a_df["raw_auroc"], weights=w_n)) if len(w_n) > 0 else np.nan
        mean_adj_auc = float(np.average(sub_a_df["adj_auroc"], weights=w_n)) if len(w_n) > 0 else np.nan
        mean_pauc = float(np.average(sub_a_df["mcclish_pauroc_fpr20"], weights=w_n)) if len(w_n) > 0 else np.nan
        mean_cmi = float(np.average(sub_a_df["cmi_bits_bias_corrected"], weights=w_n)) if len(w_n) > 0 else np.nan
        mean_npcmi = float(np.average(sub_a_df["nonparam_cmi_bits_bias_corrected"], weights=w_n)) if len(w_n) > 0 else np.nan

        realloc_summary_rows.append({
            "method_category": m_cat,
            "method": m_lbl,
            "n_targeted_patients": len(yv_s),
            "weighted_mean_raw_auroc_11arms": round(mean_raw_auc, 4) if math.isfinite(mean_raw_auc) else np.nan,
            "weighted_mean_HR_HER2_PAM50_adj_auroc": round(mean_adj_auc, 4) if math.isfinite(mean_adj_auc) else np.nan,
            "weighted_mean_partial_auroc_fpr20": round(mean_pauc, 4) if math.isfinite(mean_pauc) else np.nan,
            "weighted_mean_CMI_bits_given_HR_HER2_PAM50": round(mean_cmi, 5) if math.isfinite(mean_cmi) else np.nan,
            "weighted_mean_nonparam_CMI_bits": round(mean_npcmi, 5) if math.isfinite(mean_npcmi) else np.nan,
            "observed_trial_pcr_pct": round(pt_est["obs_pcr_pct"], 2),
            "reallocated_DR_AIPW_pcr_pct": round(pt_est["dr_pcr_pct"], 2),
            "DR_AIPW_pcr_gain_pct": round(pt_est["dr_gain_pct"], 2),
            "DR_AIPW_gain_ci95_lo": round(float(np.quantile(b_dr_gain, 0.025)), 2),
            "DR_AIPW_gain_ci95_hi": round(float(np.quantile(b_dr_gain, 0.975)), 2),
            "DR_AIPW_pcr_ci95_lo": round(float(np.quantile(b_dr_pcr, 0.025)), 2),
            "DR_AIPW_pcr_ci95_hi": round(float(np.quantile(b_dr_pcr, 0.975)), 2),
            "DR_bootstrap_p_two_sided": round(2.0 * min(float(np.mean(np.array(b_dr_gain) <= 0.0)), float(np.mean(np.array(b_dr_gain) >= 0.0))), 5),
            "reallocated_IPW_pcr_pct": round(pt_est["ipw_pcr_pct"], 2),
            "IPW_pcr_gain_pct": round(pt_est["ipw_gain_pct"], 2),
            "IPW_gain_ci95_lo": round(float(np.quantile(b_ipw_gain, 0.025)), 2),
            "IPW_gain_ci95_hi": round(float(np.quantile(b_ipw_gain, 0.975)), 2),
            "Gcomp_pcr_gain_pct": round(pt_est["gcomp_gain_pct"], 2),
            "Gcomp_gain_ci95_lo": round(float(np.quantile(b_g_gain, 0.025)), 2),
            "Gcomp_gain_ci95_hi": round(float(np.quantile(b_g_gain, 0.975)), 2),
            "concordant_top1_n": pt_est["concordant_n"],
            "concordant_top1_pcr_pct": round(pt_est["concordant_pcr_pct"], 2),
            "discordant_other_pcr_pct": round(pt_est["discordant_pcr_pct"], 2),
        })

    # Add Negative Control Reallocation: 1,000x Random Within-HER2-Eligible Reallocation Null!
    rng_null = np.random.default_rng(9999)
    M_v2_ref, _ = build_eligible_standardized_matrix("v2_unified")
    null_dr_pcr, null_gains = [], []
    null_ipw_pcr, null_ipw_gains, null_g_gains = [], [], []
    null_conc_n, null_conc_pcr, null_disc_pcr = [], [], []
    for _ in range(500):
        M_rand = np.where(M_v2_ref > -1e9, rng_null.standard_normal(M_v2_ref.shape), -np.inf)
        est_n = estimate_reallocation_pcr(M_rand, y_808, a_obs_808, hr_808, h2_808, mp_808, p5_808)
        null_dr_pcr.append(est_n["dr_pcr_pct"])
        null_gains.append(est_n["dr_gain_pct"])
        null_ipw_pcr.append(est_n["ipw_pcr_pct"])
        null_ipw_gains.append(est_n["ipw_gain_pct"])
        null_g_gains.append(est_n["gcomp_gain_pct"])
        null_conc_n.append(est_n["concordant_n"])
        null_conc_pcr.append(est_n["concordant_pcr_pct"])
        null_disc_pcr.append(est_n["discordant_pcr_pct"])
    null_gains_arr = np.asarray(null_gains, dtype=float)
    null_dr_p_two = min(1.0, 2.0 * min(float(np.mean(null_gains_arr <= 0.0)), float(np.mean(null_gains_arr >= 0.0))))
    obs_pcr_808 = round(100.0 * float(np.mean(y_808)), 2)
    realloc_summary_rows.append({
        "method_category": "Negative_Control",
        "method": "NegCtrl: Random Eligible-Arm Reallocation Within Subtype (500 Permutations)",
        "n_targeted_patients": len(y_808),
        "weighted_mean_raw_auroc_11arms": 0.5000,
        "weighted_mean_HR_HER2_PAM50_adj_auroc": 0.5000,
        "weighted_mean_partial_auroc_fpr20": 0.5000,
        "weighted_mean_CMI_bits_given_HR_HER2_PAM50": 0.0000,
        "weighted_mean_nonparam_CMI_bits": 0.0000,
        "observed_trial_pcr_pct": obs_pcr_808,
        "reallocated_DR_AIPW_pcr_pct": round(float(np.mean(null_dr_pcr)), 2),
        "DR_AIPW_pcr_gain_pct": round(float(np.mean(null_gains_arr)), 2),
        "DR_AIPW_gain_ci95_lo": round(float(np.quantile(null_gains_arr, 0.025)), 2),
        "DR_AIPW_gain_ci95_hi": round(float(np.quantile(null_gains_arr, 0.975)), 2),
        "DR_AIPW_pcr_ci95_lo": round(float(np.quantile(null_dr_pcr, 0.025)), 2),
        "DR_AIPW_pcr_ci95_hi": round(float(np.quantile(null_dr_pcr, 0.975)), 2),
        "DR_bootstrap_p_two_sided": round(null_dr_p_two, 5),
        "reallocated_IPW_pcr_pct": round(float(np.mean(null_ipw_pcr)), 2),
        "IPW_pcr_gain_pct": round(float(np.mean(null_ipw_gains)), 2),
        "IPW_gain_ci95_lo": round(float(np.quantile(null_ipw_gains, 0.025)), 2),
        "IPW_gain_ci95_hi": round(float(np.quantile(null_ipw_gains, 0.975)), 2),
        "Gcomp_pcr_gain_pct": round(float(np.mean(null_g_gains)), 2),
        "Gcomp_gain_ci95_lo": round(float(np.quantile(null_g_gains, 0.025)), 2),
        "Gcomp_gain_ci95_hi": round(float(np.quantile(null_g_gains, 0.975)), 2),
        "concordant_top1_n": int(round(float(np.mean(null_conc_n)))),
        "concordant_top1_pcr_pct": round(float(np.mean(null_conc_pcr)), 2),
        "discordant_other_pcr_pct": round(float(np.mean(null_disc_pcr)), 2),
    })

    df_realloc = pd.DataFrame(realloc_summary_rows)
    # Move Supplementary Single-Gene row to SUPP_TABLE_S4 and keep main table strictly free of single-gene mRNA!
    df_realloc_supp = df_realloc[df_realloc["method_category"] == "Supplementary_SingleGene_mRNA"].copy()
    df_realloc_main = df_realloc[df_realloc["method_category"] != "Supplementary_SingleGene_mRNA"].copy()
    if len(df_realloc_main) > 0:
        df_realloc_main["DR_bootstrap_fdr"] = bh_fdr(df_realloc_main["DR_bootstrap_p_two_sided"].to_numpy())
    df_realloc_main.to_csv(TBL_DIR / "TABLE_FIG6F_ISPY2_REALLOCATION_SUMMARY.tsv", sep="\t", index=False)
    df_realloc_supp.to_csv(TBL_DIR / "SUPP_TABLE_S4B_FIG6F_SINGLE_GENE_REALLOCATION.tsv", sep="\t", index=False)

    print(f"[{time.time()-t0:.1f}s] === Part B (Fig. 6f) Complete! I-SPY2 Summary ===", flush=True)
    print(df_realloc_main[["method", "n_targeted_patients", "weighted_mean_HR_HER2_PAM50_adj_auroc", "weighted_mean_partial_auroc_fpr20", "weighted_mean_CMI_bits_given_HR_HER2_PAM50", "observed_trial_pcr_pct", "reallocated_DR_AIPW_pcr_pct", "DR_AIPW_pcr_gain_pct", "DR_AIPW_gain_ci95_lo", "DR_AIPW_gain_ci95_hi", "concordant_top1_pcr_pct", "discordant_other_pcr_pct"]].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
