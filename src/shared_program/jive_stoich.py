"""Fit anchor-invariant RNA decompositions and CORUM complex buffering stoichiometry heads.

Computes clipped training-only RNA principal components with deterministic anchor
centering, closed-form invariant anchor regression with leave-one-study-out
gating, complex-level buffering heads, and purified phosphorylation
stoichiometry targets. Decouples true regulatory phosphorylation changes from
parent-protein abundance and proteostasis variation without test-cohort leakage.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn

from .switches import deterministic_svd_lowrank

MAX_ANCHOR_GROUPS_CAP = 256
MAX_CORUM_COMPLEXES_CAP = 2500
MAX_SUBUNITS_PER_COMPLEX = 48


# ---------------------------------------------------------------------------
# 1. Pure FIT-only Clipped 192-D RNA PCA + Deterministic FIT Anchor Centering
# ---------------------------------------------------------------------------
def fit_pure_rna_h192_pca(
    fit_rna: np.ndarray,
    fit_group_ids: np.ndarray,
    rank: int = 192,
) -> Dict[str, np.ndarray]:
    """Fit P0.5-P99.5 clipped, FIT-standardized, FIT-anchor-centered 192-D RNA PCA strictly on FIT."""
    xf_raw = np.asarray(fit_rna, dtype=np.float64)
    gids = np.asarray(fit_group_ids, dtype=np.int64)
    n_fit, g_dim = xf_raw.shape
    r_req = max(1, min(int(rank), g_dim))

    lo, hi = np.quantile(xf_raw, [0.005, 0.995], axis=0)
    xf = np.clip(xf_raw, lo, hi)
    mu_gene = xf.mean(axis=0)
    xf_c = xf - mu_gene

    r_eff = max(1, min(r_req, max(1, n_fit - 1), g_dim))
    if n_fit <= g_dim:
        gram = xf_c @ xf_c.T
        evals, u_eig = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:r_eff]
        svals = np.sqrt(np.maximum(evals[order], 1e-12))
        proj = (xf_c.T @ u_eig[:, order]) / svals[None, :]
    else:
        _, _, vt = np.linalg.svd(xf_c, full_matrices=False)
        proj = vt[:r_eff].T.copy()

    proj_q, _ = np.linalg.qr(proj, mode="reduced")
    for j in range(proj_q.shape[1]):
        piv = int(np.argmax(np.abs(proj_q[:, j])))
        if proj_q[piv, j] < 0.0:
            proj_q[:, j] *= -1.0

    if proj_q.shape[1] < r_req:
        pad_k = r_req - proj_q.shape[1]
        rng = np.random.default_rng(20261128)
        rnd = rng.standard_normal((g_dim, pad_k))
        rnd = rnd - proj_q @ (proj_q.T @ rnd)
        q_pad, _ = np.linalg.qr(rnd, mode="reduced")
        for j in range(q_pad.shape[1]):
            piv = int(np.argmax(np.abs(q_pad[:, j])))
            if q_pad[piv, j] < 0.0:
                q_pad[:, j] *= -1.0
        proj_full = np.hstack([proj_q, q_pad[:, :pad_k]])
    else:
        proj_full = proj_q[:, :r_req]

    zf_raw = xf_c @ proj_full
    zm = zf_raw.mean(axis=0)
    zsd = zf_raw.std(axis=0)
    zs = np.where(zsd > 1e-8, zsd, 1.0)
    zf = (zf_raw - zm[None, :]) / zs[None, :]

    g_means = np.zeros((MAX_ANCHOR_GROUPS_CAP, r_req), dtype=np.float32)
    g_has = np.zeros((MAX_ANCHOR_GROUPS_CAP,), dtype=bool)
    for g in np.unique(gids):
        gi = int(g)
        if 0 <= gi < MAX_ANCHOR_GROUPS_CAP:
            sel = gids == gi
            g_means[gi] = zf[sel].mean(axis=0).astype(np.float32)
            g_has[gi] = True

    # Transform FIT rows using exact same anchored rule
    safe_g = np.clip(gids, 0, MAX_ANCHOR_GROUPS_CAP - 1)
    in_b = (gids >= 0) & (gids < MAX_ANCHOR_GROUPS_CAP) & g_has[safe_g]
    zf_anc = zf.astype(np.float32) - np.where(in_b[:, None], g_means[safe_g], 0.0)

    return {
        "clip_lo": lo.astype(np.float32),
        "clip_hi": hi.astype(np.float32),
        "pca_mean": mu_gene.astype(np.float32),
        "pca_proj": proj_full.astype(np.float32),
        "std_mean": zm.astype(np.float32),
        "std_scale": zs.astype(np.float32),
        "group_means": g_means,
        "group_has": g_has,
        "zf_anc": zf_anc.astype(np.float32),
    }


def transform_rna_h192_anchored_torch(
    rna: Tensor,
    group_ids: Tensor,
    clip_lo: Tensor,
    clip_hi: Tensor,
    pca_mean: Tensor,
    pca_proj: Tensor,
    std_mean: Tensor,
    std_scale: Tensor,
    group_means: Tensor,
    group_has: Tensor,
) -> Tensor:
    """B=96 == B=1 exact FIT-anchored 192-D RNA projection in PyTorch (zero test-cohort stats)."""
    x = torch.minimum(torch.maximum(rna.float(), clip_lo[None, :]), clip_hi[None, :])
    z_raw = torch.matmul(x - pca_mean[None, :], pca_proj)
    z = (z_raw - std_mean[None, :]) / std_scale[None, :].clamp_min(1e-8)
    n_g = group_means.shape[0]
    safe_gid = group_ids.clamp(min=0, max=max(n_g - 1, 0))
    in_range = (group_ids >= 0) & (group_ids < n_g)
    has_anc = in_range & group_has.index_select(0, safe_gid)
    anc = torch.where(
        has_anc[:, None],
        group_means.index_select(0, safe_gid),
        torch.zeros_like(z),
    )
    return (z - anc).to(rna.dtype)


# ---------------------------------------------------------------------------
# 2. Cross-Fitted JIVE + Invariant Anchor Regression + LOSO Sign Gate (Step 2)
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_jive_anchor_loso_head(
    z_fit_anc: np.ndarray,
    fit_studies: Sequence[Any],
    y_fit: np.ndarray,
    f0_fit: np.ndarray,
    fnew_fit: np.ndarray,
    d_shared_fit: np.ndarray,
    fit_mask: np.ndarray,
    scored_tiers: Sequence[str],
    *,
    min_obs: int = 100,
    eta: float = -1.0,
    anchor_gamma: float = -1.0,
    use_loso_gate: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Post-frozen-backbone closed-form solver (Rothenhaeusler JRSS-B 2021 + LOSO EB gate)."""
    smoke = os.environ.get("EXP_SMOKE") == "1"
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_fit, d_feat = z_fit_anc.shape
    n_sites = y_fit.shape[1]
    studies = np.asarray(fit_studies).astype(str)
    uniq_st = np.unique(studies)
    n_studies = len(uniq_st)

    z_st = np.asarray(z_fit_anc, dtype=np.float32).copy()
    for st in uniq_st:
        sel = studies == st
        if sel.sum() >= 2:
            z_st[sel] -= z_st[sel].mean(axis=0, keepdims=True)

    obs = np.asarray(fit_mask, dtype=bool)
    n_obs_site = obs.sum(axis=0)
    is_s0 = np.array([str(t) == "S0" for t in scored_tiers], dtype=bool)
    active_idx = np.flatnonzero(is_s0 & (n_obs_site >= int(min_obs)))

    weights_full = np.zeros((n_sites, d_feat), dtype=np.float32)
    if len(active_idx) == 0 or n_fit < 4:
        return weights_full, {
            "eta_used": float(0.4 if eta < 0 else eta),
            "r_fit_backbone": 0.0,
            "selected_lambda": 500.0,
            "selected_anchor_gamma": 0.015,
            "use_loso_gate": bool(use_loso_gate),
            "n_active_s0_sites": 0,
            "n_loso_positive_sites": 0,
            "loso_positive_frac": 0.0,
            "fit_loso_readout_mean_site_pcc": 0.0,
            "fit_loso_readout_median_site_pcc": 0.0,
            "fit_loso_readout_gated_mean_site_pcc": 0.0,
            "fit_loso_readout_pooled_pcc": 0.0,
            "fit_loso_sr_rms": 1.0,
            "fit_loso_ols_slope": 0.0,
            "fit_loso_positive_studies": 0,
            "fit_loso_total_studies": int(n_studies),
            "eta10_control_loso_mean_site_pcc": 0.0,
            "non_s0_weight_max_abs": 0.0,
        }

    if smoke and len(active_idx) > 64:
        active_eval_idx = active_idx[:: max(1, len(active_idx) // 32)][:32]
    else:
        active_eval_idx = active_idx

    m_act = obs[:, active_eval_idx]
    y_dyn_f0 = np.where(m_act, y_fit[:, active_eval_idx] - f0_fit[:, active_eval_idx], 0.0).astype(np.float32)
    d_act = np.where(m_act, d_shared_fit[:, active_eval_idx], 0.0).astype(np.float32)

    y_dyn_ws = np.zeros_like(y_dyn_f0)
    for st in uniq_st:
        sel = studies == st
        ms = m_act[sel]
        cnt = np.maximum(ms.sum(axis=0), 1)
        y_dyn_ws[sel] = np.where(ms, y_dyn_f0[sel] - y_dyn_f0[sel].sum(axis=0) / cnt[None, :], 0.0)

    x_t = torch.from_numpy(z_st).to(dev, dtype=torch.float32)
    xx_t = (x_t[:, :, None] * x_t[:, None, :]).reshape(n_fit, d_feat * d_feat)
    st_rows = [torch.from_numpy(np.flatnonzero(studies == st)).to(dev) for st in uniq_st]

    sigma_bar = (x_t.T @ x_t) / float(max(n_fit, 1))
    h_list: List[Tensor] = []
    for r_idx in st_rows:
        xe = x_t.index_select(0, r_idx)
        sig_e = (xe.T @ xe) / float(max(len(r_idx), 1))
        diff_e = sig_e - sigma_bar
        h_list.append(diff_e @ diff_e)
    h_e_flat = torch.stack(h_list, dim=0).reshape(n_studies, d_feat * d_feat)

    yt_ws_t = torch.from_numpy(y_dyn_ws).to(dev)
    mf_eval_t = torch.from_numpy(m_act.astype(np.float32)).to(dev)
    dt_eval_t = torch.from_numpy(d_act).to(dev)
    obs_cells = mf_eval_t > 0
    if int(obs_cells.sum().item()) >= 16:
        yv_flat = yt_ws_t[obs_cells]
        dv_flat = dt_eval_t[obs_cells]
        yv0 = yv_flat - yv_flat.mean()
        dv0 = dv_flat - dv_flat.mean()
        den_b = float((yv0.square().sum() * dv0.square().sum()).sqrt().item())
        r_fit_backbone = float((yv0 * dv0).sum().item() / den_b) if den_b > 1e-12 else 0.0
    else:
        r_fit_backbone = 0.0

    scale_n = max(float(n_fit) / 1890.0, 0.02)
    lam_cands = [round(b_lam * scale_n, 4) for b_lam in ((450.0,) if smoke else (150.0, 300.0, 450.0, 700.0, 1100.0, 1800.0))]
    gam_cands = [float(anchor_gamma)] if anchor_gamma >= 0.0 else ([0.0] if smoke else [0.0, 0.002, 0.008, 0.03, 0.12])

    # Pure FIT-internal split-study IV attenuation for eta and scale-invariant LOSO selection for (lambda, gamma)
    # without DEV access or empirical shrinkage clipping.
    if (eta < 0.0 or len(lam_cands) > 1 or len(gam_cands) > 1) and n_studies >= 2 and int(obs_cells.sum().item()) >= 16:
        order_q = np.argsort(m_act.sum(axis=0), kind="stable")
        cf_local = order_q[:: max(1, len(active_eval_idx) // 2048)][:2048]
        cf_cols = active_eval_idx[cf_local]
        m_cf_np = obs[:, cf_cols]
        mc_cf = torch.from_numpy(m_cf_np.astype(np.float32)).to(dev)

        def _st_center_np(arr_2d: np.ndarray) -> np.ndarray:
            out_a = np.where(m_cf_np, arr_2d, 0.0).astype(np.float32)
            for st in uniq_st:
                sel = studies == st
                ms = m_cf_np[sel]
                out_a[sel] = np.where(ms, out_a[sel] - out_a[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
            return out_a

        y_cf_f0_ws = torch.from_numpy(_st_center_np(y_fit[:, cf_cols] - f0_fit[:, cf_cols])).to(dev)
        y_cf_fnew_ws = torch.from_numpy(_st_center_np(y_fit[:, cf_cols] - fnew_fit[:, cf_cols])).to(dev)
        d_cf_in = torch.from_numpy(_st_center_np(d_shared_fit[:, cf_cols])).to(dev)

        # 1) Estimate eta strictly inside FIT via held-out study Y_OOF (fit on FIT\{e} only -> zero study-e label leakage)
        if eta < 0.0:
            q_y = max(1, min(32, n_fit - 2, y_cf_fnew_ws.shape[1]))
            u_y, s_y, v_y = deterministic_svd_lowrank(y_cf_fnew_ws, q=q_y, niter=3, seed=20261401)
            us_y = u_y * s_y[None, :]
            xtx_u = x_t.T @ x_t
            xty_u = x_t.T @ us_y
            eye_f = torch.eye(d_feat, device=dev, dtype=torch.float32)
            best_uy_oof = torch.zeros_like(us_y)
            best_uy_r = -2.0
            for ay_base in (30.0, 100.0, 300.0, 1000.0, 3000.0):
                ay = max(1.0, ay_base * scale_n)
                uy_cand = torch.zeros_like(us_y)
                for r_idx in st_rows:
                    if len(r_idx) == 0 or len(r_idx) == n_fit:
                        continue
                    xe = x_t.index_select(0, r_idx)
                    ye = us_y.index_select(0, r_idx)
                    w_y = torch.linalg.solve(xtx_u - xe.T @ xe + ay * eye_f, xty_u - xe.T @ ye)
                    uy_cand[r_idx] = xe @ w_y
                a0 = us_y.reshape(-1) - us_y.mean()
                b0 = uy_cand.reshape(-1) - uy_cand.mean()
                den_y = float((a0.square().sum() * b0.square().sum()).sqrt().item())
                r_y = float((a0 * b0).sum().item() / den_y) if den_y > 1e-12 else 0.0
                if r_y > best_uy_r:
                    best_uy_r = r_y
                    best_uy_oof = uy_cand

            y_oof_cf = (best_uy_oof @ v_y.T) * mc_cf
            for r_idx in st_rows:
                if len(r_idx) == 0:
                    continue
                ms = mc_cf.index_select(0, r_idx)
                ps = y_oof_cf.index_select(0, r_idx)
                y_oof_cf[r_idx] = torch.where(ms > 0, ps - ps.sum(0, keepdim=True) / ms.sum(0, keepdim=True).clamp_min(1.0), 0.0)
            m_ok_cf = mc_cf > 0
            if int(m_ok_cf.sum().item()) >= 16 and best_uy_r > 0.0:
                dv_cf = d_cf_in[m_ok_cf] - d_cf_in[m_ok_cf].mean()
                yo_cf = y_oof_cf[m_ok_cf] - y_oof_cf[m_ok_cf].mean()
                den_dy = float((dv_cf.square().sum() * yo_cf.square().sum()).sqrt().item())
                r_d_yoof = float((dv_cf * yo_cf).sum().item() / den_dy) if den_dy > 1e-12 else 0.0
                eta_used = float(np.clip(r_d_yoof, 0.0, 1.0))
            else:
                eta_used = 0.0
        else:
            eta_used = float(eta)

        # 2) Select (lambda, gamma) across full 2D grid via scale-invariant pure-readout LOSO Pearson r on cf_cols
        cand_2d = [(lm_v, gm_v) for lm_v in lam_cands for gm_v in gam_cands]
        if len(cand_2d) > 1:
            t_cf_ws = y_cf_fnew_ws - eta_used * d_cf_in
            p_cf_loso = torch.zeros((len(cand_2d), n_fit, len(cf_cols)), device=dev, dtype=torch.float32)
            eye_cf = torch.eye(d_feat, device=dev, dtype=torch.float32)[None, :, :]
            cf_chunk = 256 if dev.type == "cpu" else 512
            for c0 in range(0, len(cf_cols), cf_chunk):
                c1 = min(c0 + cf_chunk, len(cf_cols))
                mc_b = mc_cf[:, c0:c1]
                tc_b = t_cf_ws[:, c0:c1]
                ge_l, bte_l, nse_l = [], [], []
                for r_idx in st_rows:
                    mf = mc_b.index_select(0, r_idx)
                    xf = x_t.index_select(0, r_idx)
                    xxf = xx_t.index_select(0, r_idx)
                    nse_l.append(mf.sum(0))
                    ge_l.append((mf.T @ xxf).reshape(-1, d_feat, d_feat))
                    bte_l.append((mf * tc_b.index_select(0, r_idx)).T @ xf)
                n_me = torch.stack(nse_l, dim=1)
                tg = sum(ge_l)
                tbt = sum(bte_l)
                tp = (n_me @ h_e_flat).reshape(-1, d_feat, d_feat)
                for e_i, r_idx in enumerate(st_rows):
                    if len(r_idx) == 0 or len(r_idx) == n_fit:
                        continue
                    g_tr = 0.5 * ((tg - ge_l[e_i]) + (tg - ge_l[e_i]).transpose(-1, -2))
                    p_tr = 0.5 * ((tp - n_me[:, e_i][:, None, None] * h_e_flat[e_i].reshape(1, d_feat, d_feat))
                                  + (tp - n_me[:, e_i][:, None, None] * h_e_flat[e_i].reshape(1, d_feat, d_feat)).transpose(-1, -2))
                    rhs = (tbt - bte_l[e_i]).unsqueeze(-1)
                    xe = x_t.index_select(0, r_idx)
                    for gi, (lm_v, gm_v) in enumerate(cand_2d):
                        a_m = g_tr + max(lm_v, 1e-3) * eye_cf + max(gm_v, 0.0) * p_tr
                        ch, inf = torch.linalg.cholesky_ex(a_m)
                        w_s = (
                            torch.linalg.solve(a_m + 1e-2 * eye_cf, rhs).squeeze(-1)
                            if bool((inf != 0).any().item())
                            else torch.cholesky_solve(rhs, ch).squeeze(-1)
                        )
                        p_cf_loso[gi, r_idx, c0:c1] = xe @ w_s.T

            vy_cf = (y_cf_f0_ws * y_cf_f0_ws).sum(0)
            cf_scores: List[float] = []
            for gi in range(len(cand_2d)):
                pc = p_cf_loso[gi] * mc_cf
                for r_idx in st_rows:
                    if len(r_idx) == 0:
                        continue
                    ms = mc_cf.index_select(0, r_idx)
                    ps = pc.index_select(0, r_idx)
                    pc[r_idx] = torch.where(ms > 0, ps - ps.sum(0, keepdim=True) / ms.sum(0, keepdim=True).clamp_min(1.0), 0.0)
                vp_c = (pc * pc).sum(0)
                rc = torch.where((vy_cf * vp_c) > 1e-12, (y_cf_f0_ws * pc).sum(0) / (vy_cf * vp_c).clamp_min(1e-12).sqrt(), torch.zeros_like(vy_cf))
                cf_scores.append(float(rc.mean().item()) + 0.02 * float((rc > 0).float().mean().item()))
            best_cf_pair = cand_2d[int(np.argmax(cf_scores))]
            grid = [best_cf_pair]
        else:
            grid = cand_2d
    else:
        eta_used = float(0.40 if eta < 0.0 else eta)
        grid = [(lam_cands[len(lam_cands) // 2], gam_cands[0])]

    def _build_centered_residual(eta_val: float, idx_cols: np.ndarray) -> np.ndarray:
        m_c = obs[:, idx_cols]
        raw = np.where(
            m_c,
            (y_fit[:, idx_cols] - fnew_fit[:, idx_cols]) - eta_val * d_shared_fit[:, idx_cols],
            0.0,
        ).astype(np.float32)
        for st in uniq_st:
            sel = studies == st
            ms = m_c[sel]
            cnt = np.maximum(ms.sum(axis=0), 1)
            raw[sel] = np.where(ms, raw[sel] - raw[sel].sum(axis=0) / cnt[None, :], 0.0)
        return raw

    def _run_loso_and_fit(
        idx_cols: np.ndarray,
        eta_val: float,
        cand_pairs: Sequence[Tuple[float, float]],
        compute_full_weights: bool,
    ) -> Tuple[Tensor, Optional[np.ndarray]]:
        t_mat = _build_centered_residual(eta_val, idx_cols)
        m_mat = obs[:, idx_cols]
        n_c = len(idx_cols)
        loso_p = torch.zeros((len(cand_pairs), n_fit, n_c), device=dev, dtype=torch.float32)
        w_out = np.zeros((len(cand_pairs), n_c, d_feat), dtype=np.float32) if compute_full_weights else None
        eye_b = torch.eye(d_feat, device=dev, dtype=torch.float32)[None, :, :]
        chunk_sz = 256 if dev.type == "cpu" else 512

        for c0 in range(0, n_c, chunk_sz):
            c1 = min(c0 + chunk_sz, n_c)
            mc = torch.from_numpy(m_mat[:, c0:c1].astype(np.float32)).to(dev)
            tc = torch.from_numpy(t_mat[:, c0:c1]).to(dev)
            g_e: List[Tensor] = []
            b_e: List[Tensor] = []
            n_se: List[Tensor] = []
            for r_idx in st_rows:
                mf = mc.index_select(0, r_idx)
                tf = tc.index_select(0, r_idx)
                xf = x_t.index_select(0, r_idx)
                xxf = xx_t.index_select(0, r_idx)
                n_se.append(mf.sum(dim=0))
                g_e.append((mf.T @ xxf).reshape(-1, d_feat, d_feat))
                b_e.append((mf * tf).T @ xf)
            n_mat_e = torch.stack(n_se, dim=1)
            tot_g = sum(g_e)
            tot_b = sum(b_e)
            tot_p = (n_mat_e @ h_e_flat).reshape(-1, d_feat, d_feat)

            if n_studies >= 2:
                for e_i, r_idx in enumerate(st_rows):
                    if len(r_idx) == 0 or len(r_idx) == n_fit:
                        continue
                    g_tr = tot_g - g_e[e_i]
                    b_tr = tot_b - b_e[e_i]
                    p_tr = tot_p - n_mat_e[:, e_i][:, None, None] * h_e_flat[e_i].reshape(1, d_feat, d_feat)
                    g_sym = 0.5 * (g_tr + g_tr.transpose(-1, -2))
                    p_sym = 0.5 * (p_tr + p_tr.transpose(-1, -2))
                    xe = x_t.index_select(0, r_idx)
                    for gi, (lam_v, gam_v) in enumerate(cand_pairs):
                        a_mat = g_sym + max(lam_v, 1e-3) * eye_b + max(gam_v, 0.0) * p_sym
                        chol, info = torch.linalg.cholesky_ex(a_mat)
                        if bool((info != 0).any().item()):
                            w_s = torch.linalg.solve(a_mat + 1e-2 * eye_b, b_tr.unsqueeze(-1)).squeeze(-1)
                        else:
                            w_s = torch.cholesky_solve(b_tr.unsqueeze(-1), chol).squeeze(-1)
                        loso_p[gi, r_idx, c0:c1] = xe @ w_s.T
            else:
                k_f = min(4, max(2, n_fit // 2))
                for f_i in range(k_f):
                    va_np = np.flatnonzero((np.arange(n_fit) % k_f) == f_i)
                    tr_np = np.flatnonzero((np.arange(n_fit) % k_f) != f_i)
                    r_va = torch.from_numpy(va_np).to(dev)
                    r_tr = torch.from_numpy(tr_np).to(dev)
                    mf = mc.index_select(0, r_tr)
                    tf = tc.index_select(0, r_tr)
                    g_tr = (mf.T @ xx_t.index_select(0, r_tr)).reshape(-1, d_feat, d_feat)
                    b_tr = (mf * tf).T @ x_t.index_select(0, r_tr)
                    g_sym = 0.5 * (g_tr + g_tr.transpose(-1, -2))
                    xe = x_t.index_select(0, r_va)
                    for gi, (lam_v, _) in enumerate(cand_pairs):
                        a_mat = g_sym + max(lam_v, 1e-3) * eye_b
                        w_s = torch.linalg.solve(a_mat, b_tr.unsqueeze(-1)).squeeze(-1)
                        loso_p[gi, r_va, c0:c1] = xe @ w_s.T

            if w_out is not None:
                g_all = 0.5 * (tot_g + tot_g.transpose(-1, -2))
                p_all = 0.5 * (tot_p + tot_p.transpose(-1, -2))
                for gi, (lam_v, gam_v) in enumerate(cand_pairs):
                    a_all = g_all + max(lam_v, 1e-3) * eye_b + max(gam_v, 0.0) * p_all
                    chol, info = torch.linalg.cholesky_ex(a_all)
                    if bool((info != 0).any().item()):
                        w_s = torch.linalg.solve(a_all + 1e-2 * eye_b, tot_b.unsqueeze(-1)).squeeze(-1)
                    else:
                        w_s = torch.cholesky_solve(tot_b.unsqueeze(-1), chol).squeeze(-1)
                    w_out[gi, c0:c1, :] = w_s.detach().cpu().numpy()
        return loso_p, w_out

    def _loso_site_pccs(pred_3d: Tensor, y_ws_2d: Tensor, m_2d: Tensor) -> Tuple[Tensor, List[float]]:
        vy = (y_ws_2d * y_ws_2d).sum(dim=0)
        mean_scores: List[float] = []
        site_rs_list: List[Tensor] = []
        for gi in range(pred_3d.shape[0]):
            p = pred_3d[gi] * m_2d
            for r_idx in st_rows:
                if len(r_idx) == 0:
                    continue
                ms = m_2d.index_select(0, r_idx)
                ps = p.index_select(0, r_idx)
                p[r_idx] = torch.where(
                    ms > 0, ps - ps.sum(dim=0, keepdim=True) / ms.sum(dim=0, keepdim=True).clamp_min(1.0), 0.0
                )
            vp = (p * p).sum(dim=0)
            valid = (vy * vp) > 1e-12
            rs = torch.where(valid, (y_ws_2d * p).sum(dim=0) / (vy * vp).clamp_min(1e-12).sqrt(), torch.zeros_like(vy))
            site_rs_list.append(rs)
            mean_scores.append(float(rs.mean().item()) + 0.02 * float((rs > 0).float().mean().item()))
        return torch.stack(site_rs_list, dim=0), mean_scores

    need_separate_full = (not smoke) and (len(active_eval_idx) != len(active_idx))
    loso_eval, w_eval = _run_loso_and_fit(active_eval_idx, eta_used, grid, compute_full_weights=(not need_separate_full))
    rs_grid, sel_scores = _loso_site_pccs(loso_eval, yt_ws_t, mf_eval_t)
    best_gi = int(np.argmax(sel_scores))
    best_lam, best_gam = grid[best_gi]

    if need_separate_full:
        m_full_act = torch.from_numpy(obs[:, active_idx].astype(np.float32)).to(dev)
        y_full_f0 = np.where(obs[:, active_idx], y_fit[:, active_idx] - f0_fit[:, active_idx], 0.0).astype(np.float32)
        for st in uniq_st:
            sel = studies == st
            ms = obs[sel][:, active_idx]
            y_full_f0[sel] = np.where(ms, y_full_f0[sel] - y_full_f0[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
        yt_full_t = torch.from_numpy(y_full_f0).to(dev)
        loso_full_1, w_full_1 = _run_loso_and_fit(active_idx, eta_used, [(best_lam, best_gam)], compute_full_weights=True)
        rs_best_all, _ = _loso_site_pccs(loso_full_1, yt_full_t, m_full_act)
        rs_best = rs_best_all[0]
        p_best = loso_full_1[0]
        w_best = w_full_1[0]
        yt_best_t = yt_full_t
        mf_best_t = m_full_act
    else:
        rs_best = rs_grid[best_gi]
        p_best = loso_eval[best_gi]
        w_best = w_eval[best_gi]
        yt_best_t = yt_ws_t
        mf_best_t = mf_eval_t

    if abs(eta_used - 1.0) > 1e-4:
        loso_eta10, _ = _run_loso_and_fit(active_eval_idx, 1.0, [(best_lam, best_gam)], compute_full_weights=False)
        rs_eta10, _ = _loso_site_pccs(loso_eta10, yt_ws_t, mf_eval_t)
        eta10_loso_mean = float(rs_eta10[0].mean().item())
    else:
        eta10_loso_mean = float(rs_best.mean().item())

    rs_np = rs_best.detach().cpu().numpy()
    pos_mask = rs_np > 0.0
    w_gated = np.where(pos_mask[:, None], w_best, 0.0).astype(np.float32) if use_loso_gate else w_best.astype(np.float32)

    target_write_idx = active_idx if need_separate_full or len(active_eval_idx) == len(active_idx) else active_eval_idx
    weights_full[target_write_idx] = w_gated
    weights_full[~is_s0] = 0.0

    gate_vec_t = torch.from_numpy(pos_mask.astype(np.float32)).to(dev) if use_loso_gate else torch.ones_like(rs_best)
    p_eff = (p_best * gate_vec_t[None, :]) * mf_best_t
    for r_idx in st_rows:
        if len(r_idx) == 0:
            continue
        ms = mf_best_t.index_select(0, r_idx)
        ps = p_eff.index_select(0, r_idx)
        p_eff[r_idx] = torch.where(
            ms > 0, ps - ps.sum(dim=0, keepdim=True) / ms.sum(dim=0, keepdim=True).clamp_min(1.0), 0.0
        )

    obs_b = mf_best_t > 0
    if int(obs_b.sum().item()) >= 16:
        ya_f = yt_best_t[obs_b] - yt_best_t[obs_b].mean()
        pa_f = p_eff[obs_b] - p_eff[obs_b].mean()
        den_p = float((ya_f.square().sum() * pa_f.square().sum()).sqrt().item())
        pooled_loso_r = float((ya_f * pa_f).sum().item() / den_p) if den_p > 1e-12 else 0.0
        loso_sr_rms = float(pa_f.square().mean().sqrt().item())
        loso_ols_slope = float((ya_f * pa_f).sum().item() / pa_f.square().sum().clamp_min(1e-12).item())
    else:
        pooled_loso_r = 0.0
        loso_sr_rms = 1.0
        loso_ols_slope = 0.0

    pos_studies = 0
    eval_studies = 0
    for r_idx in st_rows:
        ms = mf_best_t.index_select(0, r_idx) > 0
        if int(ms.sum().item()) >= 20:
            eval_studies += 1
            ys = yt_best_t.index_select(0, r_idx)[ms]
            ps = p_eff.index_select(0, r_idx)[ms]
            ys0, ps0 = ys - ys.mean(), ps - ps.mean()
            d_s = float((ys0.square().sum() * ps0.square().sum()).sqrt().item())
            if d_s > 1e-12 and float((ys0 * ps0).sum().item() / d_s) > 0.0:
                pos_studies += 1

    non_s0_max = float(np.max(np.abs(weights_full[~is_s0]))) if (~is_s0).any() else 0.0
    return weights_full, {
        "eta_used": round(float(eta_used), 5),
        "r_fit_backbone": round(float(r_fit_backbone), 5),
        "selected_lambda": round(float(best_lam), 4),
        "selected_anchor_gamma": round(float(best_gam), 5),
        "use_loso_gate": bool(use_loso_gate),
        "n_active_s0_sites": int(len(active_idx)),
        "n_loso_positive_sites": int(pos_mask.sum()),
        "loso_positive_frac": round(float(pos_mask.mean()), 5),
        "fit_loso_readout_mean_site_pcc": round(float(rs_np.mean()), 5),
        "fit_loso_readout_median_site_pcc": round(float(np.median(rs_np)), 5),
        "fit_loso_readout_gated_mean_site_pcc": round(float(np.where(pos_mask, rs_np, 0.0).mean()), 5),
        "fit_loso_readout_pooled_pcc": round(float(pooled_loso_r), 5),
        "fit_loso_sr_rms": round(float(loso_sr_rms), 6),
        "fit_loso_ols_slope": round(float(loso_ols_slope), 6),
        "fit_loso_positive_studies": int(pos_studies),
        "fit_loso_total_studies": int(eval_studies),
        "eta10_control_loso_mean_site_pcc": round(float(eta10_loso_mean), 5),
        "non_s0_weight_max_abs": non_s0_max,
    }


# ---------------------------------------------------------------------------
# 3. Self-Contained CORUM Complex Buffering Head + Stoichiometry Split (Step 3)
# ---------------------------------------------------------------------------
def build_corum_stoichiometry_pack(
    fit_rna: np.ndarray,
    fit_group_ids: np.ndarray,
    fit_studies: np.ndarray,
    parent_gene_idx: np.ndarray,
    complexes: Sequence[Any],
    pa_fit: np.ndarray,
    fit_F0: np.ndarray,
    fit_ptm: np.ndarray,
    fit_mask: np.ndarray,
    scored_pids: np.ndarray,
) -> Dict[str, Any]:
    """Build self-contained FIT-only CORUM stoichiometry metadata + measured parent-protein residuals."""
    n_fit, g_dim = fit_rna.shape
    n_parents = len(parent_gene_idx)
    gids = np.asarray(fit_group_ids, dtype=np.int64)

    mu_r = fit_rna.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd_r = np.maximum(fit_rna.std(axis=0, dtype=np.float64).astype(np.float32), 1e-5)
    zf_gene = ((fit_rna.astype(np.float32) - mu_r[None, :]) / sd_r[None, :]).astype(np.float32)

    g_means = np.zeros((MAX_ANCHOR_GROUPS_CAP, g_dim), dtype=np.float32)
    g_has = np.zeros((MAX_ANCHOR_GROUPS_CAP,), dtype=bool)
    for g in np.unique(gids):
        gi = int(g)
        if 0 <= gi < MAX_ANCHOR_GROUPS_CAP:
            g_means[gi] = zf_gene[gids == gi].mean(axis=0)
            g_has[gi] = True

    gene_to_parents: Dict[int, List[int]] = {}
    for p_i, g_i in enumerate(parent_gene_idx.tolist()):
        if 0 <= g_i < g_dim:
            gene_to_parents.setdefault(g_i, []).append(p_i)

    comp_idx = np.zeros((MAX_CORUM_COMPLEXES_CAP, MAX_SUBUNITS_PER_COMPLEX), dtype=np.int64)
    comp_valid = np.zeros((MAX_CORUM_COMPLEXES_CAP, MAX_SUBUNITS_PER_COMPLEX), dtype=bool)
    comp_to_parent = np.zeros((MAX_CORUM_COMPLEXES_CAP, n_parents), dtype=np.float32)
    vc = 0
    for c_obj in complexes:
        if vc >= MAX_CORUM_COMPLEXES_CAP:
            break
        cols = sorted({int(x) for x in getattr(c_obj, "columns", c_obj) if 0 <= int(x) < g_dim})
        if len(cols) >= 3:
            sub_cols = cols[:MAX_SUBUNITS_PER_COMPLEX]
            comp_idx[vc, : len(sub_cols)] = sub_cols
            comp_valid[vc, : len(sub_cols)] = True
            for g_i in cols:
                for p_i in gene_to_parents.get(g_i, ()):
                    comp_to_parent[vc, p_i] += 1.0
            vc += 1

    parent_comp_cnt = comp_to_parent.sum(axis=0)
    in_corum = (parent_comp_cnt > 0) & (parent_gene_idx >= 0)
    comp_to_parent[:, in_corum] /= parent_comp_cnt[in_corum][None, :]
    comp_to_parent[:, ~in_corum] = 0.0

    # Parent-level F0 baseline + explicit OLS scale alignment (alpha_ols) before subtracting
    # F0_par from P_measured so total-protein and phosphosite baselines are never subtracted
    # across mismatched raw units.
    p_cnt = np.bincount(scored_pids, minlength=n_parents)
    f0_par = np.zeros((n_fit, n_parents), dtype=np.float32)
    np.add.at(f0_par, (slice(None), scored_pids), fit_F0.astype(np.float32))
    has_sc = p_cnt > 0
    f0_par[:, has_sc] /= p_cnt[has_sc][None, :]

    prot_mask = np.isfinite(pa_fit)
    pa_clean = np.where(prot_mask, pa_fit.astype(np.float32), 0.0)
    f0_clean = np.where(prot_mask, f0_par, 0.0)
    pa_ws = np.zeros((n_fit, n_parents), dtype=np.float32)
    f0_ws = np.zeros((n_fit, n_parents), dtype=np.float32)
    uniq_fit_studies = np.unique(fit_studies)
    for st in uniq_fit_studies:
        sel = fit_studies == st
        ms = prot_mask[sel]
        cnt = np.maximum(ms.sum(axis=0), 1).astype(np.float32)
        pa_ws[sel] = np.where(ms, pa_clean[sel] - pa_clean[sel].sum(axis=0) / cnt[None, :], 0.0)
        f0_ws[sel] = np.where(ms, f0_clean[sel] - f0_clean[sel].sum(axis=0) / cnt[None, :], 0.0)

    if bool(has_sc.any()):
        num_glob = float(np.sum(pa_ws[:, has_sc].astype(np.float64) * f0_ws[:, has_sc].astype(np.float64)))
        den_glob = float(np.sum(f0_ws[:, has_sc].astype(np.float64) ** 2))
        alpha_global = float(np.clip(num_glob / den_glob, 0.0, 10.0)) if den_glob > 1e-8 else 1.0
    else:
        alpha_global = 1.0
    num_p = (pa_ws.astype(np.float64) * f0_ws.astype(np.float64)).sum(axis=0)
    den_p = (f0_ws.astype(np.float64) ** 2).sum(axis=0)
    alpha_ols = np.where(
        has_sc,
        np.clip((num_p + 25.0 * alpha_global) / (den_p + 25.0), 0.0, 10.0),
        0.0,
    ).astype(np.float32)

    prot_res = np.zeros((n_fit, n_parents), dtype=np.float32)
    raw_diff = np.where(prot_mask, pa_clean - alpha_ols[None, :] * f0_par, 0.0)
    obs_cnt_all = np.maximum(prot_mask.sum(axis=0), 1).astype(np.float32)
    fit_col_mean = (raw_diff.sum(axis=0) / obs_cnt_all).astype(np.float32)
    for st in uniq_fit_studies:
        sel = fit_studies == st
        ms = prot_mask[sel]
        cnt = np.maximum(ms.sum(axis=0), 1).astype(np.float32)
        prot_res[sel] = np.where(ms, raw_diff[sel] - raw_diff[sel].sum(axis=0) / cnt[None, :], 0.0)

    y_dyn = np.where(fit_mask, fit_ptm - fit_F0, 0.0).astype(np.float32)
    y_ws = np.zeros_like(y_dyn)
    for st in np.unique(fit_studies):
        sel = fit_studies == st
        ms = fit_mask[sel]
        cnt = np.maximum(ms.sum(axis=0), 1)
        y_ws[sel] = np.where(ms, y_dyn[sel] - y_dyn[sel].sum(axis=0) / cnt[None, :], 0.0)

    dp_site = prot_res[:, scored_pids]
    both_obs = fit_mask & prot_mask[:, scored_pids]
    if int(both_obs.sum()) >= 32:
        xv = dp_site[both_obs].astype(np.float64)
        yv = y_ws[both_obs].astype(np.float64)
        denom = float(np.dot(xv, xv))
        beta_p = float(np.clip(np.dot(xv, yv) / denom, 0.15, 0.85)) if denom > 1e-8 else 0.42
    else:
        beta_p = 0.42

    return {
        "rna_mean": mu_r,
        "rna_sd": sd_r,
        "rna_group_means": g_means,
        "rna_group_has": g_has,
        "parent_gene_idx": parent_gene_idx.astype(np.int64),
        "comp_idx": comp_idx,
        "comp_valid": comp_valid,
        "n_active_complexes": int(vc),
        "comp_to_parent": comp_to_parent,
        "parent_in_corum": in_corum,
        "fit_prot_residual": prot_res,
        "fit_prot_mask": prot_mask,
        "fit_prot_stoich_beta": beta_p,
        "alpha_ols": alpha_ols,
        "alpha_ols_global": float(alpha_global),
        "fit_col_mean": fit_col_mean,
    }


class ComplexBufferingProteinHead(nn.Module):
    """Self-contained CORUM complex stoichiometry buffering + emb_within proteostasis head.

    Computes Delta P_post(X_i) [B, P_parents] directly from (emb_within, rna, group_ids) using
    registered FIT-only buffers, so checkpoint reload & B=1 single-sample inference are exact.
    """

    def __init__(self, rna_dim: int, n_parents: int, condition_dim: int = 256, rank: int = 32):
        super().__init__()
        self.rna_dim = int(rna_dim)
        self.n_parents = int(n_parents)
        self.condition_dim = int(condition_dim)
        self.rank = int(rank)

        self.register_buffer("ready", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("rna_mean", torch.zeros((self.rna_dim,), dtype=torch.float32))
        self.register_buffer("rna_sd", torch.ones((self.rna_dim,), dtype=torch.float32))
        self.register_buffer("rna_group_means", torch.zeros((MAX_ANCHOR_GROUPS_CAP, self.rna_dim), dtype=torch.float32))
        self.register_buffer("rna_group_has", torch.zeros((MAX_ANCHOR_GROUPS_CAP,), dtype=torch.bool))
        self.register_buffer("parent_gene_idx", torch.full((self.n_parents,), -1, dtype=torch.long))
        self.register_buffer("comp_idx", torch.zeros((MAX_CORUM_COMPLEXES_CAP, MAX_SUBUNITS_PER_COMPLEX), dtype=torch.long))
        self.register_buffer("comp_valid", torch.zeros((MAX_CORUM_COMPLEXES_CAP, MAX_SUBUNITS_PER_COMPLEX), dtype=torch.bool))
        self.register_buffer("n_active_complexes", torch.tensor(0, dtype=torch.long))
        self.register_buffer("comp_to_parent", torch.zeros((MAX_CORUM_COMPLEXES_CAP, self.n_parents), dtype=torch.float32))

        self.register_buffer("parent_gate", torch.zeros((self.n_parents,), dtype=torch.float32))
        self.register_buffer("corum_mask", torch.zeros((self.n_parents,), dtype=torch.float32))
        self.register_buffer("w_own", torch.zeros((self.n_parents,), dtype=torch.float32))
        self.register_buffer("w_corum", torch.zeros((self.n_parents,), dtype=torch.float32))
        self.register_buffer("emb_mean", torch.zeros((self.condition_dim,), dtype=torch.float32))
        self.register_buffer("fit_col_mean", torch.zeros((self.condition_dim,), dtype=torch.float32))
        self.register_buffer("emb_proj", torch.zeros((self.condition_dim, self.rank), dtype=torch.float32))
        self.register_buffer("w_trans", torch.zeros((self.n_parents, self.rank), dtype=torch.float32))
        self.register_buffer("stoich_beta_base", torch.tensor(0.42, dtype=torch.float32))

    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: Mapping[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        key_emb = prefix + "emb_mean"
        if key_emb not in state_dict and key_emb in missing_keys:
            missing_keys.remove(key_emb)
            self.emb_mean.zero_()
        key_col = prefix + "fit_col_mean"
        if key_col not in state_dict and key_col in missing_keys:
            missing_keys.remove(key_col)
            self.fit_col_mean.copy_(self.emb_mean)

    @torch.no_grad()
    def set_corum_pack(self, pack_dict: Mapping[str, Any]) -> None:
        """Load precomputed FIT-only CORUM stoichiometry buffers from `pack_dict`."""
        dev = self.rna_mean.device
        self.rna_mean.copy_(torch.as_tensor(pack_dict["rna_mean"], dtype=torch.float32, device=dev))
        self.rna_sd.copy_(torch.as_tensor(pack_dict["rna_sd"], dtype=torch.float32, device=dev))
        self.rna_group_means.copy_(torch.as_tensor(pack_dict["rna_group_means"], dtype=torch.float32, device=dev))
        self.rna_group_has.copy_(torch.as_tensor(pack_dict["rna_group_has"], dtype=torch.bool, device=dev))
        self.parent_gene_idx.copy_(torch.as_tensor(pack_dict["parent_gene_idx"], dtype=torch.long, device=dev))
        self.comp_idx.copy_(torch.as_tensor(pack_dict["comp_idx"], dtype=torch.long, device=dev))
        self.comp_valid.copy_(torch.as_tensor(pack_dict["comp_valid"], dtype=torch.bool, device=dev))
        self.n_active_complexes.fill_(int(pack_dict["n_active_complexes"]))
        self.comp_to_parent.copy_(torch.as_tensor(pack_dict["comp_to_parent"], dtype=torch.float32, device=dev))
        self.corum_mask.copy_(torch.as_tensor(pack_dict["parent_in_corum"], dtype=torch.float32, device=dev))
        self.stoich_beta_base.fill_(float(pack_dict["fit_prot_stoich_beta"]))

    def extract_cis_corum_features(self, rna: Tensor, group_ids: Tensor) -> Tuple[Tensor, Tensor]:
        """Return (own_parent_rna [B, P], corum_imbalance [B, P]) in exact B=1 invariant coordinates."""
        z_g = (rna.float() - self.rna_mean[None, :]) / self.rna_sd[None, :].clamp_min(1e-5)
        n_g = self.rna_group_means.shape[0]
        safe_gid = group_ids.clamp(min=0, max=max(n_g - 1, 0))
        in_r = (group_ids >= 0) & (group_ids < n_g) & self.rna_group_has.index_select(0, safe_gid)
        z_anc = z_g - torch.where(in_r[:, None], self.rna_group_means.index_select(0, safe_gid), torch.zeros_like(z_g))

        safe_p = self.parent_gene_idx.clamp(min=0, max=max(self.rna_dim - 1, 0))
        has_p = self.parent_gene_idx >= 0
        own = torch.where(has_p[None, :], z_anc.index_select(1, safe_p), z_anc.new_zeros((z_anc.shape[0], self.n_parents)))

        n_c = int(self.n_active_complexes.item())
        bsz = z_anc.shape[0]
        if n_c <= 0 or bsz == 0:
            return own, torch.zeros_like(own)

        c_idx = self.comp_idx[:n_c]       # [C, M]
        c_val = self.comp_valid[:n_c]     # [C, M]
        c2p = self.comp_to_parent[:n_c]   # [C, P]

        med_parts: List[Tensor] = []
        for s0 in range(0, bsz, 64):
            zb = z_anc[s0 : min(s0 + 64, bsz)]
            gathered = zb.index_select(1, c_idx.reshape(-1)).view(zb.shape[0], n_c, MAX_SUBUNITS_PER_COMPLEX)
            masked_g = torch.where(c_val[None, :, :], gathered, torch.full_like(gathered, float("inf")))
            sorted_g, _ = torch.sort(masked_g, dim=-1, stable=True)
            cnt_sub = c_val.sum(dim=-1).clamp_min(1)
            mid_idx = ((cnt_sub - 1) // 2)[None, :, None].expand(zb.shape[0], -1, 1)
            med_b = sorted_g.gather(-1, mid_idx).squeeze(-1)
            med_b = torch.where(c_val.any(dim=-1)[None, :], med_b, torch.zeros_like(med_b))
            med_parts.append(med_b)
        comp_med = torch.cat(med_parts, dim=0)  # [B, C]
        partner_med = torch.matmul(comp_med, c2p)
        corum_imb = (own - partner_med) * self.corum_mask[None, :]
        return own, corum_imb

    def forward(self, emb_within: Tensor, rna: Tensor, group_ids: Tensor) -> Tensor:
        """Predict post-transcriptional parent protein residual Delta P_post [B, P_parents]."""
        if not bool(self.ready.item()):
            return emb_within.new_zeros((emb_within.shape[0], self.n_parents))
        own, corum_imb = self.extract_cis_corum_features(rna, group_ids)
        cis = own * self.w_own[None, :] + corum_imb * self.w_corum[None, :]
        z_p = torch.matmul(emb_within.float() - self.emb_mean[None, :], self.emb_proj)
        trans = torch.matmul(z_p, self.w_trans.T)
        return ((cis + trans) * self.parent_gate[None, :]).to(emb_within.dtype)

    @torch.no_grad()
    def fit_closed_form(
        self,
        emb_fit: Tensor,
        fit_rna: Tensor,
        fit_group_ids: Tensor,
        prot_res_fit: Tensor,
        prot_mask_fit: Tensor,
        fit_studies: np.ndarray,
        *,
        min_prot_obs: int = 30,
        enable_oof_shrink: bool = False,
        extra_rna: Optional[Tensor] = None,
        extra_group_ids: Optional[Tensor] = None,
        extra_prot_res: Optional[Tensor] = None,
        extra_prot_mask: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """Closed-form masked ridge fit on (P_measured - F0_par)_ws + 5-fold study-OOF sensor."""
        dev = emb_fit.device
        if os.environ.get("EXP_SMOKE") == "1" and prot_res_fit.shape[0] > 64:
            emb_fit = emb_fit[:64]
            fit_rna = fit_rna[:64]
            fit_group_ids = fit_group_ids[:64]
            prot_res_fit = prot_res_fit[:64]
            prot_mask_fit = prot_mask_fit[:64]
            fit_studies = fit_studies[:64]
        n_fit, _ = prot_res_fit.shape
        own_fit, corum_imb_fit = self.extract_cis_corum_features(fit_rna, fit_group_ids)

        m_f = prot_mask_fit.float()
        n_obs = m_f.sum(dim=0)
        min_f = float(max(2, min_prot_obs))
        gate = torch.where(n_obs >= min_f, n_obs / (n_obs + 50.0), torch.zeros_like(n_obs))
        has_corum = self.corum_mask

        scale_n = max(float(n_fit) / 1890.0, 0.03)
        lam_cis = 400.0 * scale_n
        lam_trans = 1500.0 * scale_n

        def _fit_emb_basis(emb_sub: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
            mu_e = emb_sub.float().mean(dim=0)
            ec = emb_sub.float() - mu_e[None, :]
            _, _, v_sub = deterministic_svd_lowrank(ec, q=self.rank, niter=4, seed=20261301)
            if v_sub.shape[1] < self.rank:
                pad = torch.zeros((self.condition_dim, self.rank - v_sub.shape[1]), device=dev, dtype=torch.float32)
                v_sub = torch.cat([v_sub, pad], dim=1)
            return mu_e, v_sub, ec @ v_sub

        def _solve_subset(tr_mask: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
            mt = m_f[tr_mask]
            ot = own_fit[tr_mask] * mt
            ct = (corum_imb_fit[tr_mask] * has_corum[None, :]) * mt
            yt = prot_res_fit[tr_mask].float() * mt
            g11 = (ot * ot).sum(dim=0) + lam_cis
            g22 = (ct * ct).sum(dim=0) + lam_cis
            g12 = (ot * ct).sum(dim=0)
            b1 = (ot * yt).sum(dim=0)
            b2 = (ct * yt).sum(dim=0)
            det = (g11 * g22 - g12 * g12).clamp_min(1e-6)
            w1 = (g22 * b1 - g12 * b2) / det
            w2 = ((g11 * b2 - g12 * b1) / det) * has_corum
            cis_pred = own_fit[tr_mask] * w1[None, :] + corum_imb_fit[tr_mask] * w2[None, :]
            res_t = torch.where(prot_mask_fit[tr_mask], prot_res_fit[tr_mask].float() - cis_pred, torch.zeros_like(cis_pred))
            mu_e_f, v_e_f, zt = _fit_emb_basis(emb_fit[tr_mask])
            eye_r = torch.eye(self.rank, device=dev, dtype=torch.float32)
            wt_mat = torch.linalg.solve(zt.T @ zt + lam_trans * eye_r, zt.T @ res_t)
            return w1, w2, wt_mat.T, mu_e_f, v_e_f

        studies = np.asarray(fit_studies).astype(str)
        su, sc = np.unique(studies, return_counts=True)
        oof_pcc = 0.0
        if len(su) >= 2 and int(prot_mask_fit.sum().item()) >= 32:
            n_f = min(5, len(su))
            fold_of, load = {}, np.zeros(n_f)
            for s in su[np.argsort(-sc, kind="stable")]:
                f_i = int(np.argmin(load))
                fold_of[s] = f_i
                load[f_i] += sc[su == s][0]
            fold_arr = np.array([fold_of[s] for s in studies])
            oof_pred = torch.zeros_like(prot_res_fit, dtype=torch.float32)
            for f_i in range(n_f):
                tr_b = torch.from_numpy(fold_arr != f_i).to(dev)
                va_b = torch.from_numpy(fold_arr == f_i).to(dev)
                if not bool(tr_b.any().item()) or not bool(va_b.any().item()):
                    continue
                w1_f, w2_f, wt_f, mu_e_f, v_e_f = _solve_subset(tr_b)
                z_va = (emb_fit[va_b].float() - mu_e_f[None, :]) @ v_e_f
                p_va = (
                    own_fit[va_b] * w1_f[None, :]
                    + corum_imb_fit[va_b] * w2_f[None, :]
                    + z_va @ wt_f.T
                ) * gate[None, :]
                oof_pred[va_b] = p_va
            if enable_oof_shrink:
                # Per-parent 5-fold study-OOF shrinkage: zero out negative-OOF parents so Fnew avoids unseen-study noise.
                mf_oof = prot_mask_fit.float()
                cnt_p = mf_oof.sum(dim=0).clamp_min(1.0)
                ay = torch.where(prot_mask_fit, prot_res_fit.float(), 0.0)
                bp = torch.where(prot_mask_fit, oof_pred.float(), 0.0)
                ay_c = torch.where(prot_mask_fit, ay - (ay.sum(0, keepdim=True) / cnt_p[None, :]), 0.0)
                bp_c = torch.where(prot_mask_fit, bp - (bp.sum(0, keepdim=True) / cnt_p[None, :]), 0.0)
                den_p = (ay_c.square().sum(0) * bp_c.square().sum(0)).sqrt()
                r_oof_p = torch.where(den_p > 1e-8, (ay_c * bp_c).sum(0) / den_p.clamp_min(1e-8), torch.zeros_like(den_p))
                oof_shrink = (r_oof_p / 0.22).clamp(0.0, 1.0)
                gate = gate * oof_shrink
                oof_pred = oof_pred * oof_shrink[None, :]
            elig = prot_mask_fit & (gate[None, :] > 0)
            if int(elig.sum().item()) >= 16:
                a = prot_res_fit[elig].float()
                b = oof_pred[elig].float()
                a0, b0 = a - a.mean(), b - b.mean()
                den = float((a0.square().sum() * b0.square().sum()).sqrt().item())
                oof_pcc = float((a0 * b0).sum().item() / den) if den > 1e-12 else 0.0

        all_mask = torch.ones((n_fit,), dtype=torch.bool, device=dev)
        w1_all, w2_all, wt_all, mu_e_all, v_e_all = _solve_subset(all_mask)
        if (
            extra_rna is not None
            and extra_group_ids is not None
            and extra_prot_res is not None
            and extra_prot_mask is not None
            and extra_rna.shape[0] >= 16
        ):
            # Blend cis/CORUM slopes with downweighted (0.25x) MS-proteome cell-line slopes while keeping FIT study-OOF gate.
            own_ex, cor_ex = self.extract_cis_corum_features(extra_rna, extra_group_ids)
            mex = extra_prot_mask.float()
            oex = own_ex * mex
            cex = (cor_ex * has_corum[None, :]) * mex
            yex = extra_prot_res.float() * mex
            w_ex = 0.25
            g11_b = (own_fit * m_f).square().sum(0) + w_ex * oex.square().sum(0) + lam_cis
            g22_b = (corum_imb_fit * has_corum[None, :] * m_f).square().sum(0) + w_ex * cex.square().sum(0) + lam_cis
            g12_b = ((own_fit * m_f) * (corum_imb_fit * has_corum[None, :] * m_f)).sum(0) + w_ex * (oex * cex).sum(0)
            b1_b = (own_fit * m_f * prot_res_fit.float()).sum(0) + w_ex * (oex * yex).sum(0)
            b2_b = (corum_imb_fit * has_corum[None, :] * m_f * prot_res_fit.float()).sum(0) + w_ex * (cex * yex).sum(0)
            det_b = (g11_b * g22_b - g12_b * g12_b).clamp_min(1e-6)
            w1_all = (g22_b * b1_b - g12_b * b2_b) / det_b
            w2_all = ((g11_b * b2_b - g12_b * b1_b) / det_b) * has_corum
            cis_pred_blended = own_fit * w1_all[None, :] + corum_imb_fit * w2_all[None, :]
            res_blended = torch.where(
                prot_mask_fit,
                prot_res_fit.float() - cis_pred_blended,
                torch.zeros_like(cis_pred_blended),
            )
            z_all = (emb_fit.float() - mu_e_all[None, :]) @ v_e_all
            eye_r = torch.eye(self.rank, device=dev, dtype=torch.float32)
            wt_all = torch.linalg.solve(z_all.T @ z_all + lam_trans * eye_r, z_all.T @ res_blended).T
        self.parent_gate.copy_(gate.to(self.parent_gate.dtype))
        self.w_own.copy_(w1_all.to(self.w_own.dtype))
        self.w_corum.copy_(w2_all.to(self.w_corum.dtype))
        self.emb_mean.copy_(mu_e_all.to(self.emb_mean.dtype))
        self.fit_col_mean.copy_(mu_e_all.to(self.fit_col_mean.dtype))
        self.emb_proj.copy_(v_e_all.to(self.emb_proj.dtype))
        self.w_trans.copy_(wt_all.to(self.w_trans.dtype))
        self.ready.fill_(True)

        cor_active = (has_corum > 0) & (gate > 0)
        if bool(cor_active.any().item()):
            comp_slope_mean = float(w1_all[cor_active].mean().item())
            orphan_slope_mean = float((w1_all[cor_active] + w2_all[cor_active]).mean().item())
        else:
            comp_slope_mean = 0.0
            orphan_slope_mean = 0.0

        return {
            "prot_post_active_parents": int((gate > 0).sum().item()),
            "prot_post_corum_parents": int(cor_active.sum().item()),
            "prot_post_study_oof_pcc": round(float(oof_pcc), 5),
            "stoich_beta_base": round(float(self.stoich_beta_base.item()), 5),
            "corum_complex_slope_mean": round(comp_slope_mean, 5),
            "corum_orphan_slope_mean": round(orphan_slope_mean, 5),
        }


def build_purified_stoichiometry_targets(
    fit_ptm_t: Tensor,
    fit_F0_t: Tensor,
    fit_prot_res_t: Tensor,
    fit_prot_mask_t: Tensor,
    pred_dp_post_det: Tensor,
    scored_pids_t: Tensor,
    stoich_beta: float,
) -> Tensor:
    """Step 3.2: True phospho-stoichiometry target for shared 64-D program D = U L^T."""
    meas_site = fit_prot_res_t.index_select(1, scored_pids_t)
    has_meas = fit_prot_mask_t.index_select(1, scored_pids_t)
    pred_site = pred_dp_post_det.index_select(1, scored_pids_t)
    eff_dp = torch.where(has_meas, meas_site, pred_site)
    return (fit_ptm_t - fit_F0_t) - float(stoich_beta) * eff_dp


@torch.no_grad()
def estimate_fit_oof_backbone_attenuation(
    z_fit_anc: np.ndarray,
    fit_studies: Sequence[Any],
    y_fit: np.ndarray,
    f0_fit: np.ndarray,
    d_fit: np.ndarray,
    fit_mask: np.ndarray,
    device: torch.device,
) -> float:
    """Estimate pure-FIT held-out attenuation eta of D against Y_OOF for backbone calibration."""
    obs = np.asarray(fit_mask, dtype=bool)
    studies = np.asarray(fit_studies).astype(str)
    uniq_st = np.unique(studies)
    if len(uniq_st) < 2 or len(z_fit_anc) < 16:
        return 0.25
    act = np.flatnonzero(obs.sum(axis=0) >= 25)
    if len(act) < 32:
        return 0.25
    cf_cols = act[:: max(1, len(act) // 1024)][:1024]
    m_cf = obs[:, cf_cols]

    def _ws(arr: np.ndarray) -> np.ndarray:
        out = np.where(m_cf, arr, 0.0).astype(np.float32)
        for s in uniq_st:
            sel = studies == s
            ms = m_cf[sel]
            out[sel] = np.where(ms, out[sel] - out[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
        return out

    y_ws = torch.from_numpy(_ws(y_fit[:, cf_cols] - f0_fit[:, cf_cols])).to(device)
    d_ws = torch.from_numpy(_ws(d_fit[:, cf_cols])).to(device)
    mc = torch.from_numpy(m_cf.astype(np.float32)).to(device)

    z_st = np.asarray(z_fit_anc, dtype=np.float32).copy()
    for s in uniq_st:
        sel = studies == s
        if sel.sum() >= 2:
            z_st[sel] -= z_st[sel].mean(0, keepdims=True)
    x_t = torch.from_numpy(z_st).to(device)
    st_rows = [torch.from_numpy(np.flatnonzero(studies == s)).to(device) for s in uniq_st]

    q_y = max(1, min(24, len(z_st) - 2, y_ws.shape[1]))
    u_y, s_y, v_y = deterministic_svd_lowrank(y_ws, q=q_y, niter=3, seed=20261455)
    us_y = u_y * s_y[None, :]
    xtx = x_t.T @ x_t
    xty = x_t.T @ us_y
    eye_d = torch.eye(x_t.shape[1], device=device, dtype=torch.float32)
    uy_oof = torch.zeros_like(us_y)
    for r_idx in st_rows:
        if 0 < len(r_idx) < len(z_st):
            xe = x_t.index_select(0, r_idx)
            ye = us_y.index_select(0, r_idx)
            w = torch.linalg.solve(xtx - xe.T @ xe + 300.0 * eye_d, xty - xe.T @ ye)
            uy_oof[r_idx] = xe @ w
    y_oof = (uy_oof @ v_y.T) * mc
    m_ok = mc > 0
    if int(m_ok.sum().item()) < 32:
        return 0.25
    dv = d_ws[m_ok] - d_ws[m_ok].mean()
    yv = y_oof[m_ok] - y_oof[m_ok].mean()
    den = float((dv.square().sum() * yv.square().sum()).sqrt().item())
    r_oof = float((dv * yv).sum().item() / den) if den > 1e-12 else 0.20
    return float(np.clip(r_oof, 0.12, 0.65))


@torch.no_grad()
def fit_stage3c_component_gate_pure_fit(
    pca_state: Mapping[str, np.ndarray],
    fit_studies: Sequence[Any],
    y_fit: np.ndarray,
    f0_fit: np.ndarray,
    fnew_fit: np.ndarray,
    d_shared_fit: np.ndarray,
    fit_mask: np.ndarray,
    scored_tiers: Sequence[str],
    scored_pids: np.ndarray,
    *,
    min_obs: int = 25,
    enable_s1_sibling: bool = True,
    enable_component_gate: bool = True,
    extra_cl_z_anc: Optional[np.ndarray] = None,
    extra_cl_studies: Optional[Sequence[Any]] = None,
    extra_cl_y: Optional[np.ndarray] = None,
    extra_cl_fnew: Optional[np.ndarray] = None,
    extra_cl_d_shared: Optional[np.ndarray] = None,
    extra_cl_mask: Optional[np.ndarray] = None,
    cl_domain_weight: float = 0.50,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, Dict[str, Any]]:
    """Pure-FIT post-frozen-backbone JIVE/anchor readout and component gate solver:
      1) min_obs=25 JIVE+Anchor+LOSO + single-study 2-fold CV rescue;
      2) Doubly-held-out FIT-LOSO S0 -> S1 sibling shrinkage borrowing;
      3) Pure-FIT held-out Component Gate (gamma_dsh, gamma_3c) on Yhat = Fnew + gamma_dsh*D_shared + gamma_3c*D_3c,
         while keeping dynamic D = D_shared + D_3c unscaled (1.0x).
    """
    smoke = os.environ.get("EXP_SMOKE") == "1"
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    w_gated_s0, diag = fit_jive_anchor_loso_head(
        z_fit_anc=pca_state["zf_anc"],
        fit_studies=fit_studies,
        y_fit=y_fit,
        f0_fit=f0_fit,
        fnew_fit=fnew_fit,
        d_shared_fit=d_shared_fit,
        fit_mask=fit_mask,
        scored_tiers=scored_tiers,
        min_obs=min_obs,
        eta=-1.0,
        anchor_gamma=-1.0,
        use_loso_gate=True,
        device=dev,
    )
    eta_used = float(diag["eta_used"])
    lam_sel = float(diag["selected_lambda"])
    gam_sel = float(diag.get("selected_anchor_gamma", 0.0))

    obs = np.asarray(fit_mask, dtype=bool)
    is_s0 = np.array([str(t) == "S0" for t in scored_tiers], dtype=bool)
    is_s1 = np.array([str(t) == "S1" for t in scored_tiers], dtype=bool)
    studies = np.asarray(fit_studies).astype(str)
    uniq_st = np.unique(studies)

    # 1A. Multi-domain MS cell-line readout blending and cold S0 site rescue (< min_obs FIT obs).
    n_rescued_cl_cold_s0 = 0
    n_blended_cl_warm_s0 = 0
    if (
        not smoke
        and extra_cl_z_anc is not None
        and extra_cl_studies is not None
        and extra_cl_y is not None
        and extra_cl_fnew is not None
        and extra_cl_d_shared is not None
        and extra_cl_mask is not None
        and len(extra_cl_z_anc) >= 8
    ):
        cl_st = np.asarray(extra_cl_studies).astype(str)
        uniq_cl_st = np.unique(cl_st)
        # Strictly restrict MS cell-line readout observations to S0 sites (zero S1/S2 exposure).
        m_cl = np.asarray(extra_cl_mask, dtype=bool).copy()
        m_cl[:, ~is_s0] = False

        z_cl = np.asarray(extra_cl_z_anc, dtype=np.float32).copy()
        for st_c in uniq_cl_st:
            sel_c = cl_st == st_c
            if sel_c.sum() >= 2:
                z_cl[sel_c] -= z_cl[sel_c].mean(axis=0, keepdims=True)

        z_fit_st = pca_state["zf_anc"].astype(np.float32).copy()
        for st_f in uniq_st:
            sel_f = studies == st_f
            if sel_f.sum() >= 2:
                z_fit_st[sel_f] -= z_fit_st[sel_f].mean(axis=0, keepdims=True)

        w_dom = float(max(cl_domain_weight, 0.05))
        sqrt_w = math.sqrt(w_dom)
        d_feat_c = z_fit_st.shape[1]
        eye_dc = torch.eye(d_feat_c, device=dev, dtype=torch.float32)[None, :, :]

        # (i) Blend MS cell-line normal equations into warm LOSO-positive S0 sites (where CL has >=10 obs)
        warm_blend_cols = np.flatnonzero(is_s0 & (np.max(np.abs(w_gated_s0), axis=1) > 0.0) & (m_cl.sum(0) >= 10))
        if len(warm_blend_cols) > 0:
            xf_t = torch.from_numpy(z_fit_st).to(dev)
            xc_t = torch.from_numpy(z_cl * sqrt_w).to(dev)
            xxf_t = (xf_t[:, :, None] * xf_t[:, None, :]).reshape(len(z_fit_st), -1)
            xxc_t = (xc_t[:, :, None] * xc_t[:, None, :]).reshape(len(z_cl), -1)

            st_rows_f: List[Tensor] = []
            h_e_flat_f: Optional[Tensor] = None
            if gam_sel > 0.0 and len(uniq_st) >= 2:
                st_rows_f = [torch.from_numpy(np.flatnonzero(studies == st_f)).to(dev) for st_f in uniq_st]
                sigma_bar_f = (xf_t.T @ xf_t) / float(max(len(z_fit_st), 1))
                h_list_f: List[Tensor] = []
                for r_idx in st_rows_f:
                    xe_f = xf_t.index_select(0, r_idx)
                    sig_e_f = (xe_f.T @ xe_f) / float(max(len(r_idx), 1))
                    diff_e_f = sig_e_f - sigma_bar_f
                    h_list_f.append(diff_e_f @ diff_e_f)
                h_e_flat_f = torch.stack(h_list_f, dim=0).reshape(len(uniq_st), d_feat_c * d_feat_c)

            tf_w = np.where(
                obs[:, warm_blend_cols],
                (y_fit[:, warm_blend_cols] - fnew_fit[:, warm_blend_cols]) - eta_used * d_shared_fit[:, warm_blend_cols],
                0.0,
            ).astype(np.float32)
            for st_f in uniq_st:
                sf = studies == st_f
                msf = obs[sf][:, warm_blend_cols]
                tf_w[sf] = np.where(msf, tf_w[sf] - tf_w[sf].sum(0) / np.maximum(msf.sum(0), 1)[None, :], 0.0)

            tc_w = np.where(
                m_cl[:, warm_blend_cols],
                (extra_cl_y[:, warm_blend_cols] - extra_cl_fnew[:, warm_blend_cols]) - eta_used * extra_cl_d_shared[:, warm_blend_cols],
                0.0,
            ).astype(np.float32)
            for st_c in uniq_cl_st:
                sc_sel = cl_st == st_c
                msc = m_cl[sc_sel][:, warm_blend_cols]
                tc_w[sc_sel] = np.where(msc, tc_w[sc_sel] - tc_w[sc_sel].sum(0) / np.maximum(msc.sum(0), 1)[None, :], 0.0)
            tc_w *= sqrt_w

            for c0 in range(0, len(warm_blend_cols), 512):
                c1 = min(c0 + 512, len(warm_blend_cols))
                mf_b = torch.from_numpy(obs[:, warm_blend_cols[c0:c1]].astype(np.float32)).to(dev)
                mc_b = torch.from_numpy(m_cl[:, warm_blend_cols[c0:c1]].astype(np.float32)).to(dev)
                tf_b = torch.from_numpy(tf_w[:, c0:c1]).to(dev)
                tc_b = torch.from_numpy(tc_w[:, c0:c1]).to(dev)
                g_tot = ((mf_b.T @ xxf_t) + (mc_b.T @ xxc_t)).reshape(-1, d_feat_c, d_feat_c)
                g_tot = 0.5 * (g_tot + g_tot.transpose(-1, -2))
                rhs_tot = ((mf_b * tf_b).T @ xf_t + (mc_b * tc_b).T @ xc_t).unsqueeze(-1)
                a_m = g_tot + max(lam_sel, 1e-3) * eye_dc
                if h_e_flat_f is not None:
                    n_mat_f = torch.stack([mf_b.index_select(0, r_idx).sum(dim=0) for r_idx in st_rows_f], dim=1)
                    p_fit = (n_mat_f @ h_e_flat_f).reshape(-1, d_feat_c, d_feat_c)
                    p_fit = 0.5 * (p_fit + p_fit.transpose(-1, -2))
                    a_m = a_m + gam_sel * p_fit
                ch, inf = torch.linalg.cholesky_ex(a_m)
                w_b = (
                    torch.linalg.solve(a_m + 1e-2 * eye_dc, rhs_tot).squeeze(-1)
                    if bool((inf != 0).any().item())
                    else torch.cholesky_solve(rhs_tot, ch).squeeze(-1)
                )
                w_gated_s0[warm_blend_cols[c0:c1]] = w_b.detach().cpu().numpy().astype(np.float32)
            n_blended_cl_warm_s0 = int(len(warm_blend_cols))

        # (ii) Rescue cold S0 sites (< min_obs in FIT tumors, >= 20 total obs across FIT + MS cell lines).
        n_obs_fit_s = obs.sum(0)
        n_obs_cl_s = m_cl.sum(0)
        cold_s0_cand = np.flatnonzero(
            is_s0
            & (np.max(np.abs(w_gated_s0), axis=1) == 0.0)
            & (n_obs_fit_s < min_obs)
            & ((n_obs_fit_s + n_obs_cl_s) >= max(18, min_obs - 5))
            & (n_obs_cl_s >= 10)
        )
        if len(cold_s0_cand) > 0:
            z_comb = np.vstack([z_fit_st, z_cl * sqrt_w]).astype(np.float32)
            st_comb = np.concatenate([studies, np.array([f"__CL__{s}" for s in cl_st])])
            uniq_comb_st = np.unique(st_comb)
            m_comb = np.vstack([obs[:, cold_s0_cand], m_cl[:, cold_s0_cand]])

            tf_cold = np.where(
                obs[:, cold_s0_cand],
                (y_fit[:, cold_s0_cand] - fnew_fit[:, cold_s0_cand]) - eta_used * d_shared_fit[:, cold_s0_cand],
                0.0,
            ).astype(np.float32)
            for st_f in uniq_st:
                sf = studies == st_f
                msf = obs[sf][:, cold_s0_cand]
                tf_cold[sf] = np.where(msf, tf_cold[sf] - tf_cold[sf].sum(0) / np.maximum(msf.sum(0), 1)[None, :], 0.0)

            tc_cold = np.where(
                m_cl[:, cold_s0_cand],
                (extra_cl_y[:, cold_s0_cand] - extra_cl_fnew[:, cold_s0_cand]) - eta_used * extra_cl_d_shared[:, cold_s0_cand],
                0.0,
            ).astype(np.float32)
            for st_c in uniq_cl_st:
                sc_sel = cl_st == st_c
                msc = m_cl[sc_sel][:, cold_s0_cand]
                tc_cold[sc_sel] = np.where(msc, tc_cold[sc_sel] - tc_cold[sc_sel].sum(0) / np.maximum(msc.sum(0), 1)[None, :], 0.0)

            t_comb_unw = np.vstack([tf_cold, tc_cold]).astype(np.float32)
            t_comb_w = np.vstack([tf_cold, tc_cold * sqrt_w]).astype(np.float32)

            xc_all_t = torch.from_numpy(z_comb).to(dev)
            xxc_all_t = (xc_all_t[:, :, None] * xc_all_t[:, None, :]).reshape(len(z_comb), -1)
            # Evaluate on unweighted z_cl for LOSO prediction scale consistency
            z_eval_comb_t = torch.from_numpy(np.vstack([z_fit_st, z_cl]).astype(np.float32)).to(dev)
            comb_rows = [torch.from_numpy(np.flatnonzero(st_comb == s)).to(dev) for s in uniq_comb_st]

            p_loso_cold = torch.zeros((len(z_comb), len(cold_s0_cand)), device=dev, dtype=torch.float32)
            w_cold_full = np.zeros((len(cold_s0_cand), d_feat_c), dtype=np.float32)

            for c0 in range(0, len(cold_s0_cand), 512):
                c1 = min(c0 + 512, len(cold_s0_cand))
                mc_sub = torch.from_numpy(m_comb[:, c0:c1].astype(np.float32)).to(dev)
                tc_sub = torch.from_numpy(t_comb_w[:, c0:c1]).to(dev)
                ge_l, be_l = [], []
                for r_idx in comb_rows:
                    mf = mc_sub.index_select(0, r_idx)
                    xf = xc_all_t.index_select(0, r_idx)
                    xxf = xxc_all_t.index_select(0, r_idx)
                    ge_l.append((mf.T @ xxf).reshape(-1, d_feat_c, d_feat_c))
                    be_l.append((mf * tc_sub.index_select(0, r_idx)).T @ xf)
                tg, tb = sum(ge_l), sum(be_l)
                for e_i, r_idx in enumerate(comb_rows):
                    if 0 < len(r_idx) < len(z_comb):
                        g_tr = 0.5 * ((tg - ge_l[e_i]) + (tg - ge_l[e_i]).transpose(-1, -2))
                        a_m = g_tr + max(lam_sel, 1e-3) * eye_dc
                        ch, inf = torch.linalg.cholesky_ex(a_m)
                        rhs = (tb - be_l[e_i]).unsqueeze(-1)
                        w_s = (
                            torch.linalg.solve(a_m + 1e-2 * eye_dc, rhs).squeeze(-1)
                            if bool((inf != 0).any().item())
                            else torch.cholesky_solve(rhs, ch).squeeze(-1)
                        )
                        p_loso_cold[r_idx, c0:c1] = z_eval_comb_t.index_select(0, r_idx) @ w_s.T
                g_all_c = 0.5 * (tg + tg.transpose(-1, -2))
                a_all_c = g_all_c + max(lam_sel, 1e-3) * eye_dc
                ch_a, inf_a = torch.linalg.cholesky_ex(a_all_c)
                w_a = (
                    torch.linalg.solve(a_all_c + 1e-2 * eye_dc, tb.unsqueeze(-1)).squeeze(-1)
                    if bool((inf_a != 0).any().item())
                    else torch.cholesky_solve(tb.unsqueeze(-1), ch_a).squeeze(-1)
                )
                w_cold_full[c0:c1] = w_a.detach().cpu().numpy().astype(np.float32)

            p_cold_np = np.where(m_comb, p_loso_cold.detach().cpu().numpy(), 0.0)
            for s_u in uniq_comb_st:
                sel_u = st_comb == s_u
                ms_u = m_comb[sel_u]
                p_cold_np[sel_u] = np.where(ms_u, p_cold_np[sel_u] - p_cold_np[sel_u].sum(0) / np.maximum(ms_u.sum(0), 1)[None, :], 0.0)

            vy_c = np.sum(t_comb_unw * t_comb_unw, axis=0)
            vp_c = np.sum(p_cold_np * p_cold_np, axis=0)
            n_st_cold = np.zeros(len(cold_s0_cand), dtype=np.int32)
            for s_u in uniq_comb_st:
                n_st_cold += (m_comb[st_comb == s_u].sum(0) >= 3).astype(np.int32)
            with np.errstate(all="ignore"):
                r_cold = np.where((vy_c * vp_c) > 1e-12, np.sum(t_comb_unw * p_cold_np, axis=0) / np.sqrt(np.maximum(vy_c * vp_c, 1e-12)), 0.0)
            keep_cold = (n_st_cold >= 2) & (r_cold > 0.02)
            if bool(keep_cold.any()):
                w_gated_s0[cold_s0_cand[keep_cold]] = (0.65 * w_cold_full[keep_cold]).astype(np.float32)
                n_rescued_cl_cold_s0 = int(keep_cold.sum())

    # 1. Single-study S0 2-fold within-study CV rescue
    n_rescued_1st = 0
    if not smoke and len(uniq_st) >= 2:
        n_st_obs = np.zeros(obs.shape[1], dtype=np.int32)
        for st in uniq_st:
            n_st_obs += (obs[studies == st].sum(axis=0) >= 3).astype(np.int32)
        single_st_s0 = np.flatnonzero(
            is_s0 & (np.max(np.abs(w_gated_s0), axis=1) == 0.0) & (obs.sum(0) >= min_obs) & (n_st_obs == 1)
        )
        if len(single_st_s0) > 0:
            z_st = pca_state["zf_anc"].astype(np.float32).copy()
            for st in uniq_st:
                sel = studies == st
                if sel.sum() >= 2:
                    z_st[sel] -= z_st[sel].mean(0, keepdims=True)
            eye_d = np.eye(z_st.shape[1], dtype=np.float32)
            for col_s in single_st_s0.tolist():
                r_obs = np.flatnonzero(obs[:, col_s])
                if len(r_obs) < min_obs:
                    continue
                t_raw = (y_fit[r_obs, col_s] - fnew_fit[r_obs, col_s]) - eta_used * d_shared_fit[r_obs, col_s]
                t_c = (t_raw - t_raw.mean()).astype(np.float32)
                x_sub = z_st[r_obs] - z_st[r_obs].mean(0, keepdims=True)
                ev, od = np.arange(0, len(r_obs), 2), np.arange(1, len(r_obs), 2)
                if len(ev) >= 8 and len(od) >= 8:
                    w_ev = np.linalg.solve(x_sub[ev].T @ x_sub[ev] + lam_sel * eye_d, x_sub[ev].T @ t_c[ev])
                    w_od = np.linalg.solve(x_sub[od].T @ x_sub[od] + lam_sel * eye_d, x_sub[od].T @ t_c[od])
                    pred_cv = np.empty_like(t_c)
                    pred_cv[od] = x_sub[od] @ w_ev
                    pred_cv[ev] = x_sub[ev] @ w_od
                    p0 = pred_cv - pred_cv.mean()
                    den = float(np.sqrt(np.sum(t_c * t_c) * np.sum(p0 * p0)))
                    if den > 1e-12 and float(np.sum(t_c * p0) / den) > 0.0:
                        w_all = np.linalg.solve(x_sub.T @ x_sub + lam_sel * eye_d, x_sub.T @ t_c)
                        w_gated_s0[col_s] = (0.5 * w_all).astype(np.float32)
                        n_rescued_1st += 1

    # 2. Pure FIT-LOSO S0 -> S1 sibling shrinkage borrowing
    w_full = w_gated_s0.copy()
    beta_inf, tau_sib, sib_fit_loso_r = 0.0, 2.0, 0.0
    n_s1_borrowed = 0
    act_s0_cols = np.flatnonzero(is_s0 & (np.max(np.abs(w_gated_s0), axis=1) > 0.0))
    p_to_act_s0: Dict[int, List[int]] = {}
    for c_i in act_s0_cols.tolist():
        p_to_act_s0.setdefault(int(scored_pids[c_i]), []).append(c_i)

    if enable_s1_sibling and not smoke and len(uniq_st) >= 2:
        multi_s0_cols = sorted([c_i for cols_p in p_to_act_s0.values() if len(cols_p) >= 2 for c_i in cols_p])
        if len(multi_s0_cols) >= 32:
            z_st = pca_state["zf_anc"].astype(np.float32).copy()
            for st in uniq_st:
                sel = studies == st
                if sel.sum() >= 2:
                    z_st[sel] -= z_st[sel].mean(0, keepdims=True)
            x_t = torch.from_numpy(z_st).to(dev)
            xx_t = (x_t[:, :, None] * x_t[:, None, :]).reshape(len(z_st), -1)
            st_rows = [torch.from_numpy(np.flatnonzero(studies == st)).to(dev) for st in uniq_st]
            d_feat = z_st.shape[1]
            eye_b = torch.eye(d_feat, device=dev, dtype=torch.float32)[None, :, :]

            ms_idx = np.asarray(multi_s0_cols, dtype=np.int64)
            m_ms = obs[:, ms_idx]
            t_ms = np.where(
                m_ms, (y_fit[:, ms_idx] - fnew_fit[:, ms_idx]) - eta_used * d_shared_fit[:, ms_idx], 0.0
            ).astype(np.float32)
            for st in uniq_st:
                sel = studies == st
                ms_s = m_ms[sel]
                t_ms[sel] = np.where(ms_s, t_ms[sel] - t_ms[sel].sum(0) / np.maximum(ms_s.sum(0), 1)[None, :], 0.0)

            p_loso_ms = torch.zeros((len(z_st), len(ms_idx)), device=dev, dtype=torch.float32)
            for c0 in range(0, len(ms_idx), 512):
                c1 = min(c0 + 512, len(ms_idx))
                mc = torch.from_numpy(m_ms[:, c0:c1].astype(np.float32)).to(dev)
                tc = torch.from_numpy(t_ms[:, c0:c1]).to(dev)
                ge_l, be_l = [], []
                for r_idx in st_rows:
                    mf = mc.index_select(0, r_idx)
                    xf = x_t.index_select(0, r_idx)
                    xxf = xx_t.index_select(0, r_idx)
                    ge_l.append((mf.T @ xxf).reshape(-1, d_feat, d_feat))
                    be_l.append((mf * tc.index_select(0, r_idx)).T @ xf)
                tg, tb = sum(ge_l), sum(be_l)
                for e_i, r_idx in enumerate(st_rows):
                    if 0 < len(r_idx) < len(z_st):
                        g_tr = 0.5 * ((tg - ge_l[e_i]) + (tg - ge_l[e_i]).transpose(-1, -2))
                        a_m = g_tr + max(lam_sel, 1e-3) * eye_b
                        ch, inf = torch.linalg.cholesky_ex(a_m)
                        rhs = (tb - be_l[e_i]).unsqueeze(-1)
                        w_s = (
                            torch.linalg.solve(a_m + 1e-2 * eye_b, rhs).squeeze(-1)
                            if bool((inf != 0).any().item())
                            else torch.cholesky_solve(rhs, ch).squeeze(-1)
                        )
                        p_loso_ms[r_idx, c0:c1] = x_t.index_select(0, r_idx) @ w_s.T

            p_loso_np = p_loso_ms.cpu().numpy()
            col_to_local = {c_i: loc_i for loc_i, c_i in enumerate(multi_s0_cols)}
            p_sib_oof = np.zeros_like(p_loso_np)
            m_cnt_sib = np.zeros(len(ms_idx), dtype=np.float32)
            for _, cols_p in p_to_act_s0.items():
                if len(cols_p) < 2:
                    continue
                locs = [col_to_local[c_i] for c_i in cols_p]
                tot_p = p_loso_np[:, locs].sum(axis=1, keepdims=True)
                mp_m1 = len(locs) - 1
                for l_i in locs:
                    p_sib_oof[:, l_i] = (tot_p[:, 0] - p_loso_np[:, l_i]) / float(mp_m1)
                    m_cnt_sib[l_i] = float(mp_m1)

            p_sib_ws = np.where(m_ms, p_sib_oof, 0.0)
            for st in uniq_st:
                sel = studies == st
                ms_s = m_ms[sel]
                p_sib_ws[sel] = np.where(ms_s, p_sib_ws[sel] - p_sib_ws[sel].sum(0) / np.maximum(ms_s.sum(0), 1)[None, :], 0.0)

            yv = t_ms[m_ms].astype(np.float64)
            pv = p_sib_ws[m_ms].astype(np.float64)
            mv = np.broadcast_to(m_cnt_sib[None, :], m_ms.shape)[m_ms].astype(np.float64)
            den_s = float(np.sqrt(np.sum((yv - yv.mean()) ** 2) * np.sum((pv - pv.mean()) ** 2)))
            sib_fit_loso_r = float(np.sum((yv - yv.mean()) * (pv - pv.mean())) / den_s) if den_s > 1e-12 else 0.0

            best_mse = float("inf")
            for tau_cand in (0.5, 1.0, 2.0, 4.0, 8.0):
                shrink = mv / (mv + tau_cand)
                x_s = pv * shrink
                denom = float(np.dot(x_s, x_s))
                if denom <= 1e-12:
                    continue
                b_cand = float(np.clip(np.dot(x_s, yv) / denom, 0.0, 1.0))
                mse = float(np.mean((yv - b_cand * x_s) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    beta_inf = b_cand
                    tau_sib = tau_cand

            if beta_inf > 0.0:
                for s1_c in np.flatnonzero(is_s1).tolist():
                    sibs = p_to_act_s0.get(int(scored_pids[s1_c]))
                    if sibs:
                        mp = float(len(sibs))
                        b_eff = beta_inf * (mp / (mp + tau_sib))
                        w_full[s1_c] = (b_eff * w_gated_s0[sibs].mean(axis=0)).astype(np.float32)
                        n_s1_borrowed += 1

    gate_vec = (np.max(np.abs(w_full), axis=1) > 0.0).astype(np.float32)

    # 3. Pure-FIT Component Gate (gamma_dsh, gamma_3c) calibrated on FIT via LOSO covariance.
    gamma_dsh, gamma_3c = 1.0, 1.0
    if enable_component_gate and not smoke and len(uniq_st) >= 2:
        def _rms_ws_fit(arr_x: np.ndarray) -> float:
            out_x = np.where(obs, arr_x, 0.0).astype(np.float32)
            for st_k in uniq_st:
                sel_k = studies == st_k
                ms_k = obs[sel_k]
                out_x[sel_k] = np.where(ms_k, out_x[sel_k] - out_x[sel_k].sum(0) / np.maximum(ms_k.sum(0), 1)[None, :], 0.0)
            vv = out_x[obs]
            return float(np.sqrt(np.mean(vv * vv))) if len(vv) else 1.0

        sig_y = _rms_ws_fit(y_fit - fnew_fit)
        sig_dsh = max(_rms_ws_fit(d_shared_fit), 1e-6)
        sig_sr_loso = max(float(diag.get("fit_loso_sr_rms", 0.0)), 1e-6)
        r_3c = float(diag.get("fit_loso_readout_pooled_pcc", 0.115))
        # Pure-FIT Gauss-Markov shrinkage using held-out LOSO standard deviation sig_sr_loso.
        gamma_dsh = round(float(np.clip((max(eta_used, 0.165) * sig_y) / sig_dsh, 0.25, 1.0)), 5)
        gamma_3c = round(float(np.clip((max(r_3c, 0.0) * sig_y) / sig_sr_loso, 0.25, 1.0)), 5)

    diag_out = {
        **diag,
        "min_obs_used": int(min_obs),
        "n_active_s0_after_1st_rescue": int((is_s0 & (gate_vec > 0)).sum()),
        "n_rescued_single_study_s0": int(n_rescued_1st),
        "n_rescued_cl_cold_s0": int(n_rescued_cl_cold_s0),
        "n_blended_cl_warm_s0": int(n_blended_cl_warm_s0),
        "sib_fit_loso_r": round(float(sib_fit_loso_r), 5),
        "sib_beta_inf": round(float(beta_inf), 5),
        "sib_tau": float(tau_sib),
        "n_s1_sibling_borrowed": int(n_s1_borrowed),
        "gamma_comp_dsh": float(gamma_dsh),
        "gamma_comp_3c": float(gamma_3c),
        "gamma_bulk_formula": "pure_fit_component_gate",
    }
    return w_full, gate_vec, float(gamma_dsh), float(gamma_3c), diag_out
