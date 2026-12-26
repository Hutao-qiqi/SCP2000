"""Vectorized stratified Breslow Cox proportional hazards solver and concordance index.

Maximizes the exact Breslow partial log-likelihood with mild L2 ridge stabilization
via damped Newton-Raphson in NumPy. Returns unpenalized log-likelihood, log-hazard
coefficients, standard errors, two-sided Wald z-scores and P values, and weighted
within-stratum Harrell concordance. Enables rapid, numerically stable clinical
survival modeling across multi-cohort cancer strata.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
import numpy as np
import pandas as pd
from scipy import stats


def _stratum_ll_grad_hess(
    t: np.ndarray, e: np.ndarray, X: np.ndarray, beta: np.ndarray
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute exact Breslow partial log-likelihood, gradient [p], and negative Hessian (information matrix) [p, p]
    for a single stratum grouped by unique ascending event times."""
    n, p = X.shape
    if e.sum() == 0 or n < 2:
        return 0.0, np.zeros(p, dtype=np.float64), np.zeros((p, p), dtype=np.float64)

    eta = np.clip(X @ beta, -50.0, 50.0)
    w = np.exp(eta)
    wx = w[:, None] * X

    order = np.argsort(t, kind="mergesort")
    ts = t[order]
    es = e[order]
    Xs = X[order]
    etas = eta[order]
    ws = w[order]
    wxs = wx[order]

    uniq_t, first_idx, counts = np.unique(ts, return_index=True, return_counts=True)

    rcum_w = np.cumsum(ws[::-1])[::-1]
    rcum_wx = np.cumsum(wxs[::-1], axis=0)[::-1]
    wxxs = ws[:, None, None] * (Xs[:, :, None] * Xs[:, None, :])
    rcum_wxx = np.cumsum(wxxs[::-1], axis=0)[::-1]

    ev_mask = es == 1
    if not ev_mask.any():
        return 0.0, np.zeros(p, dtype=np.float64), np.zeros((p, p), dtype=np.float64)

    grp_id = np.repeat(np.arange(len(uniq_t)), counts)
    d_k = np.bincount(grp_id, weights=es.astype(np.float64), minlength=len(uniq_t))
    ev_grps = np.flatnonzero(d_k > 0)

    d_ev = d_k[ev_grps]
    r_idx = first_idx[ev_grps]

    S0 = np.maximum(rcum_w[r_idx], 1e-300)
    S1 = rcum_wx[r_idx]
    S2 = rcum_wxx[r_idx]

    ll = float(np.sum(etas[ev_mask]) - np.sum(d_ev * np.log(S0)))
    x_bar = S1 / S0[:, None]
    grad = Xs[ev_mask].sum(axis=0) - np.sum(d_ev[:, None] * x_bar, axis=0)
    v_mat = (S2 / S0[:, None, None]) - (x_bar[:, :, None] * x_bar[:, None, :])
    info = np.sum(d_ev[:, None, None] * v_mat, axis=0)
    return ll, grad, info


def fit_stratified_cox_fast(
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    strata: Optional[np.ndarray] = None,
    l2_reg: float = 1e-6,
    max_iter: int = 40,
    compute_cindex: bool = True,
) -> Dict[str, Any]:
    """Fit stratified Breslow Cox PH via damped Newton-Raphson with ridge stabilization (`l2_reg`).

    Returns exact unpenalized partial log-likelihood (`ll`), log-hazard coefficients (`beta`),
    ridge-stabilized standard errors (`se`), two-sided Wald z-scores and P values (`z`, `p`),
    and `event * sample`-weighted within-stratum Harrell's C-index (`c_index`).
    """
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.int32)
    X64 = np.asarray(X, dtype=np.float64)
    n, p = X64.shape

    if strata is None:
        s_groups = [np.arange(n, dtype=np.int64)]
    else:
        _, inv = np.unique(strata, return_inverse=True)
        order_s = np.argsort(inv, kind="mergesort")
        splits = np.flatnonzero(np.diff(inv[order_s])) + 1
        s_groups = [g for g in np.split(order_s, splits) if e[g].sum() > 0 and len(g) >= 2]

    if not s_groups:
        return {"converged": False}

    beta = np.zeros(p, dtype=np.float64)
    ll_curr = -np.inf

    for it in range(max_iter):
        ll_tot = 0.0
        grad_tot = np.zeros(p, dtype=np.float64)
        info_tot = np.zeros((p, p), dtype=np.float64)
        for g in s_groups:
            ll_g, gr_g, in_g = _stratum_ll_grad_hess(t[g], e[g], X64[g], beta)
            ll_tot += ll_g
            grad_tot += gr_g
            info_tot += in_g
        ll_pen = ll_tot - 0.5 * l2_reg * float(beta @ beta)
        grad_pen = grad_tot - l2_reg * beta
        info_pen = info_tot + l2_reg * np.eye(p, dtype=np.float64)

        if it == 0:
            ll_curr = ll_pen

        try:
            step = np.linalg.solve(info_pen, grad_pen)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(info_pen + 1e-4 * np.eye(p), grad_pen, rcond=None)[0]

        max_step = float(np.max(np.abs(step)))
        if max_step > 2.0:
            step = step * (2.0 / max_step)

        alpha = 1.0
        accepted = False
        for _ in range(12):
            b_try = beta + alpha * step
            ll_try = -0.5 * l2_reg * float(b_try @ b_try)
            for g in s_groups:
                lg, _, _ = _stratum_ll_grad_hess(t[g], e[g], X64[g], b_try)
                ll_try += lg
            if ll_try >= ll_curr - 1e-9:
                beta = b_try
                ll_curr = ll_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted or np.max(np.abs(alpha * step)) < 1e-7:
            break

    ll_final = 0.0
    info_final = np.zeros((p, p), dtype=np.float64)
    for g in s_groups:
        lg, _, ing = _stratum_ll_grad_hess(t[g], e[g], X64[g], beta)
        ll_final += lg
        info_final += ing

    cov = np.linalg.pinv(info_final + max(l2_reg, 1e-8) * np.eye(p))
    se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    z = beta / se
    pvals = 2.0 * stats.norm.sf(np.abs(z))

    c_idx = np.nan
    if compute_cindex:
        eta_all = X64 @ beta
        num_pairs = 0.0
        c_weighted = 0.0
        for g in s_groups:
            if len(g) >= 5 and e[g].sum() >= 2:
                try:
                    cg = concordance_index(t[g], -eta_all[g], e[g])
                    wt = float(e[g].sum() * len(g))
                    c_weighted += cg * wt
                    num_pairs += wt
                except (ValueError, ZeroDivisionError):
                    continue
        c_idx = (c_weighted / num_pairs) if num_pairs > 0 else 0.5

    return {
        "converged": True,
        "beta": beta,
        "se": se,
        "z": z,
        "p": pvals,
        "ll": ll_final,
        "c_index": float(c_idx),
    }


if __name__ == "__main__":
    # Self-test on continuous untied event times (where exact Breslow and lifelines default Efron coincide)
    rng = np.random.default_rng(42)
    df_t = pd.DataFrame({
        "T": rng.exponential(15.0, 500) + 0.5,
        "E": rng.binomial(1, 0.45, 500),
        "x1": rng.normal(0, 1, 500),
        "x2": rng.normal(0, 1, 500),
        "s": rng.integers(0, 5, 500),
    })
    f = fit_stratified_cox_fast(df_t["T"].values, df_t["E"].values, df_t[["x1", "x2"]].values, df_t["s"].values)
    m = CoxPHFitter().fit(df_t, "T", "E", strata=["s"])
    print("Fast (Breslow) beta:", np.round(f["beta"], 5), "Lifelines (Efron, untied) beta:", np.round(m.params_.values, 5))
    print("Fast SE:            ", np.round(f["se"], 5), "Lifelines SE:                  ", np.round(m.standard_errors_.values, 5))
    print("Fast weighted C:    ", round(f["c_index"], 4), "Lifelines C:                   ", round(m.concordance_index_, 4))
