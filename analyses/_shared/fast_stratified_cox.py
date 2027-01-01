"""Provides a vectorized stratified Breslow Cox proportional hazards solver using damped Newton-Raphson with ridge stabilization, alongside inverse-variance fixed-effect and DerSimonian-Laird random-effects meta-analysis. Outputs log-hazard coefficients, Wald statistics, unpenalized partial log-likelihood, convergence flags, and weighted within-stratum concordance for reproducible survival modeling across multi-cohort clinical oncology studies."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import stats


def _fallback_concordance_index(event_times: np.ndarray, predicted_scores: np.ndarray, event_observed: np.ndarray) -> float:
    """Pure-NumPy Harrell's C-index fallback if lifelines is unavailable."""
    t = np.asarray(event_times, dtype=np.float64)
    s = np.asarray(predicted_scores, dtype=np.float64)
    e = np.asarray(event_observed, dtype=np.int32)
    concordant = 0.0
    permissible = 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        for j in range(n):
            if t[j] > t[i]:
                permissible += 1.0
                if s[j] > s[i]:
                    concordant += 1.0
                elif s[j] == s[i]:
                    concordant += 0.5
    if permissible == 0.0:
        raise ZeroDivisionError("No comparable pairs")
    return concordant / permissible


def _compute_cindex(event_times: np.ndarray, predicted_scores: np.ndarray, event_observed: np.ndarray) -> float:
    try:
        from lifelines.utils import concordance_index
        return float(concordance_index(event_times, predicted_scores, event_observed))
    except ImportError:
        return _fallback_concordance_index(event_times, predicted_scores, event_observed)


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
    tol: float = 1e-6,
    compute_cindex: bool = True,
) -> Dict[str, Any]:
    """Fit stratified Breslow Cox PH via damped Newton-Raphson with ridge stabilization (`l2_reg`).

    Returns exact unpenalized partial log-likelihood (`ll`), log-hazard coefficients (`beta`),
    ridge-stabilized standard errors (`se`), two-sided Wald z-scores and P values (`z`, `p`),
    true Newton-Raphson convergence status (`converged`), and `event * sample`-weighted
    within-stratum Harrell's C-index (`c_index`).
    """
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.int32)
    X64 = np.asarray(X, dtype=np.float64)
    if X64.ndim == 1:
        X64 = X64[:, None]
    n, p = X64.shape

    if strata is None:
        s_groups = [np.arange(n, dtype=np.int64)] if (e.sum() > 0 and n >= 2) else []
    else:
        _, inv = np.unique(strata, return_inverse=True)
        order_s = np.argsort(inv, kind="mergesort")
        splits = np.flatnonzero(np.diff(inv[order_s])) + 1
        s_groups = [g for g in np.split(order_s, splits) if e[g].sum() > 0 and len(g) >= 2]

    if not s_groups or p == 0:
        return {"converged": False}

    beta = np.zeros(p, dtype=np.float64)
    ll_curr = -np.inf
    max_step = float("inf")
    grad_norm = float("inf")
    step_stop_tol = min(float(tol), 1e-7)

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
        grad_norm = float(np.max(np.abs(grad_pen)))

        if it == 0:
            ll_curr = ll_pen

        try:
            step = np.linalg.solve(info_pen, grad_pen)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(info_pen + 1e-4 * np.eye(p), grad_pen, rcond=None)[0]

        raw_step = float(np.max(np.abs(step)))
        if raw_step > 2.0:
            step = step * (2.0 / raw_step)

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

        if not accepted:
            max_step = float(np.max(np.abs(step)))
            break

        max_step = float(np.max(np.abs(alpha * step)))
        if max_step < step_stop_tol and grad_norm < tol:
            break

    ll_final = 0.0
    grad_final = np.zeros(p, dtype=np.float64)
    info_final = np.zeros((p, p), dtype=np.float64)
    for g in s_groups:
        lg, grg, ing = _stratum_ll_grad_hess(t[g], e[g], X64[g], beta)
        ll_final += lg
        grad_final += grg
        info_final += ing

    grad_pen_final = grad_final - l2_reg * beta
    grad_norm = float(np.max(np.abs(grad_pen_final)))
    converged = bool(max_step < tol and grad_norm < tol)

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
                    cg = _compute_cindex(t[g], -eta_all[g], e[g])
                    wt_g = float(e[g].sum() * len(g))
                    c_weighted += cg * wt_g
                    num_pairs += wt_g
                except (ValueError, ZeroDivisionError):
                    continue
        c_idx = (c_weighted / num_pairs) if num_pairs > 0 else 0.5

    return {
        "converged": converged,
        "beta": beta,
        "se": se,
        "z": z,
        "p": pvals,
        "ll": ll_final,
        "c_index": float(c_idx),
        "max_step": float(max_step),
        "grad_norm": float(grad_norm),
    }


def dersimonian_laird_meta(log_hrs, ses):
    """Inverse-variance fixed-effect (IV-FE) and DerSimonian-Laird random-effects (DL-RE) meta-analysis."""
    from scipy.stats import norm
    y = np.asarray(log_hrs, dtype=float)
    se = np.asarray(ses, dtype=float)
    ok = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[ok], se[ok]
    k = len(y)
    if k == 0:
        return {"k": 0, "hr_fe": math.nan, "hr_re": math.nan, "i2_pct": math.nan}
    w = 1.0 / (se ** 2)
    mu_fe = float(np.sum(w * y) / np.sum(w))
    se_fe = float(math.sqrt(1.0 / np.sum(w)))
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df = max(k - 1, 1)
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if (k > 1 and C > 0) else 0.0
    i2 = max(0.0, (Q - df) / Q * 100.0) if (k > 1 and Q > 0) else 0.0
    w_re = 1.0 / (se ** 2 + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    return {
        "k": k,
        "hr_fe": math.exp(mu_fe), "ci95_lo_fe": math.exp(mu_fe - 1.96 * se_fe), "ci95_hi_fe": math.exp(mu_fe + 1.96 * se_fe),
        "p_fe": float(2.0 * norm.sf(abs(mu_fe / se_fe))),
        "hr_re": math.exp(mu_re), "ci95_lo_re": math.exp(mu_re - 1.96 * se_re), "ci95_hi_re": math.exp(mu_re + 1.96 * se_re),
        "p_re": float(2.0 * norm.sf(abs(mu_re / se_re))),
        "Q": Q, "tau2": tau2, "i2_pct": i2,
    }
