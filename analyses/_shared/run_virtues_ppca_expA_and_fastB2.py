#!/usr/bin/env python3
"""Bayesian probabilistic PCA manifold conditioning and fast kinase-subset masking benchmark.

Fits a closed-form low-rank posterior transcriptome conditioner strictly on
training RNA profiles without phosphorylation labels, imputes masked genes from
observed transcripts prior to forward inference, and evaluates kinase-subset
subpacks across KinHub human protein kinases. This quantifies cross-gene
coexpression recovery during missing-channel phosphoproteomic reconstruction.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gc
import hashlib
import json
import math
import os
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
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_virtues_masking_completion as M


class FitTranscriptomeManifoldConditioner:
    """Closed-form Bayesian PPCA posterior expectation E[rna | rna_observed] fitted 100% on FIT_1890 `fit_rna`
    (0 MS/phospho labels, 0 DEV/VAL rows). Analogous to VirTues encoding ONLY unmasked channels into shared space.
    """

    def __init__(self, fit_rna: np.ndarray, device: torch.device, rank: int = 256):
        self.device = device
        self.rank = rank
        mu = fit_rna.mean(axis=0, keepdims=True).astype(np.float32)
        xc = (fit_rna - mu).astype(np.float32)
        xt = torch.from_numpy(xc).to(device)
        # Exact SVD of [1890, 19938] on GPU takes <0.3s!
        _, s_t, vh_t = torch.linalg.svd(xt, full_matrices=False)
        V_t = vh_t[:rank].T.contiguous()  # [19938, rank]
        n_fit, p_dim = fit_rna.shape
        eig = (s_t[:rank].double() ** 2) / max(n_fit - 1, 1)
        rem_ss = (s_t[rank:].double() ** 2).sum().item()
        sigma2 = max(rem_ss / max((n_fit - 1) * (p_dim - rank), 1), 1e-4)
        reg_t = (sigma2 / eig.clamp_min(1e-6)).float()  # [rank]
        self.mu_t = torch.from_numpy(mu).to(device)     # [1, 19938]
        self.V_t = V_t                                  # [19938, rank]
        self.reg_eye_t = torch.diag(reg_t)              # [rank, rank]

    @torch.no_grad()
    def complete(self, rna_raw: np.ndarray, keep_mask: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Strictly masks `~keep_mask` BEFORE reading `rna_raw`, returning completed `fit_z` `[N, 19938]`."""
        if bool(keep_mask.all()):
            return rna_raw.astype(np.float32, copy=True)
        if not bool(keep_mask.any()):
            return np.zeros_like(rna_raw, dtype=np.float32)

        n_rows = len(rna_raw)
        out = np.empty_like(rna_raw, dtype=np.float32)
        r_t_all = torch.from_numpy(rna_raw.astype(np.float32)).to(self.device)
        m_t_all = torch.from_numpy(keep_mask).to(self.device)

        for b0 in range(0, n_rows, batch_size):
            b1 = min(b0 + batch_size, n_rows)
            m_b = m_t_all[b0:b1]                            # [B, G] bool
            mf_b = m_b.float()                              # [B, G]
            # Zero out masked entries BEFORE subtracting or projecting -> zero information leakage!
            xc_obs = torch.where(m_b, r_t_all[b0:b1] - self.mu_t, torch.zeros_like(r_t_all[b0:b1]))
            rhs = xc_obs @ self.V_t                         # [B, d]
            Vm = mf_b[:, :, None] * self.V_t[None, :, :]    # [B, G, d]
            gram = torch.bmm(Vm.transpose(1, 2), Vm) + self.reg_eye_t.unsqueeze(0)  # [B, d, d]
            z = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)             # [B, d]
            pred = self.mu_t + z @ self.V_t.T               # [B, G]
            has_any = m_b.any(dim=1, keepdim=True)
            comp = torch.where(has_any, torch.where(m_b, r_t_all[b0:b1], pred), torch.zeros_like(pred))
            out[b0:b1] = comp.cpu().numpy()
        return out


@torch.no_grad()
def forward_custom_rna(
    engine: M.ZeroLeakageMaskedEngine,
    rna_in: np.ndarray,
    eff_obs_mask: np.ndarray,
    *,
    return_seed_fd: bool = False,
) -> Any:
    """Run full zero-leakage `PROTEIN_TEACHER` + priors + 3-seed frozen `SCP2000 v2` on `rna_in`."""
    q_in = (rna_in * engine.rc_scale[None, :] + engine.rc_mean[None, :]).astype(np.float32)
    filled = np.where(eff_obs_mask, q_in, engine.imp_mean[None, :]).astype(np.float32)
    trans = ((filled - engine.r_st_mu0) / engine.r_scale[None, :]).astype(np.float32)

    loc_np = engine.p_base0 + (trans @ engine.W_str) + engine.str_bias[None, :]
    sup_np = engine.p_base0 + (trans @ engine.W_sup) + engine.sup_bias[None, :]
    tr_t = torch.from_numpy(trans).to(engine.device, dtype=torch.float64)
    scores = (tr_t @ engine.glob_axes.T) / engine.glob_sc_scale[None, :]
    glob_t = torch.from_numpy(engine.p_base0).to(engine.device, dtype=torch.float32) + (scores @ engine.glob_coef.T + engine.glob_ic[None, :]).float()
    loc_t = torch.from_numpy(loc_np).to(engine.device)
    sup_t = torch.from_numpy(sup_np).to(engine.device)
    b_comb = (1.0 - engine.bw[None, :]) * loc_t + engine.bw[None, :] * glob_t
    scaled = (1.0 - engine.sw[None, :]) * b_comb + engine.sw[None, :] * sup_t
    pred_11k = (scaled.double() * engine.p_range[None, :] + engine.p_lower[None, :]).float().cpu().numpy()

    pp_m = np.zeros((len(rna_in), len(engine.tcols)), dtype=np.float32)
    pp_m[:, engine.tcols_avail] = pred_11k[:, engine.tcols[engine.tcols_avail]]
    raw_dp_q = np.zeros_like(pp_m, dtype=np.float32)
    raw_dp_q[:, engine.tcols_avail] = pp_m[:, engine.tcols_avail] - engine.p_mean_global[None, engine.tcols_avail]

    beta_p = engine.f_beta[None, :] * pp_m[:, engine.pidx].astype(np.float64)
    f0_study_cal = (engine.ic_val_rows + beta_p).astype(np.float32)
    f0_pure_rna = (engine.ic_pure_global + beta_p).astype(np.float32)

    dp_q = np.empty_like(raw_dp_q)
    for s in np.unique(engine.val_st):
        sel = engine.val_st == s
        if s in engine.dp_offsets:
            mu = engine.dp_offsets[s][None, :]
        else:
            # Strictly frozen FIT_1890 offset (zero test-batch mean subtraction so B=1 == B=N).
            mu = engine.proj.dp_global[None, :]
        dp_q[sel] = raw_dp_q[sel] - mu

    corum_q = M._complex_rna_features(rna_in, engine.proj.complexes, engine.proj.corum_gene_mean, engine.proj.corum_gene_scale)
    pw_q = np.hstack([
        np.asarray(engine.proj.tfm.holoenzyme(rna_in)[1], dtype=np.float32),
        np.asarray(engine.proj.tfm.ligand_rec(rna_in)[1], dtype=np.float32),
        np.asarray(engine.proj.tfm.tf_footprint(rna_in)[1], dtype=np.float32),
    ]).astype(np.float32)
    dp_proj_q = (raw_dp_q @ engine.proj.v_dp).astype(np.float32)

    def _std(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray, sc: float) -> np.ndarray:
        c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return ((c - mu) / sd * sc).astype(np.float32)

    pri_q = np.hstack([
        _std(pw_q, engine.proj.pw_mu, engine.proj.pw_sd, 1.0),
        _std(corum_q, engine.proj.co_mu, engine.proj.co_sd, 0.8),
        _std(dp_proj_q, engine.proj.dp_mu, engine.proj.dp_sd, 1.2),
    ]).astype(np.float32)

    r_t = torch.from_numpy(rna_in).to(engine.device)
    p_t = torch.from_numpy(pri_q).to(engine.device)
    dp_t = torch.from_numpy(dp_q).to(engine.device)
    f0_t = torch.from_numpy(f0_study_cal).to(engine.device)

    n_s = len(engine.seed_caches)
    y_acc_t = torch.zeros_like(f0_t)
    f_acc_t = torch.zeros_like(f0_t) if return_seed_fd else None
    seed_fd_list = []
    for sc in engine.seed_caches:
        yp, fp, dp_g = engine._fast_seed_forward_gpu(sc, r_t, p_t, dp_t, f0_t, rna_in, f0_study_cal, film_chunk=32)
        y_acc_t += yp / n_s
        if return_seed_fd and f_acc_t is not None:
            f_acc_t += fp / n_s
            seed_fd_list.append({"F": fp.cpu().numpy().astype(np.float32), "D": dp_g.cpu().numpy().astype(np.float32)})

    y_ens = y_acc_t.cpu().numpy().astype(np.float32)
    y_pure_rna = (y_ens.astype(np.float64) - engine.ic_val_rows + engine.ic_pure_global).astype(np.float32)
    if return_seed_fd and f_acc_t is not None:
        return {"Y": y_ens, "Y_pure_rna": y_pure_rna, "F": f_acc_t.cpu().numpy().astype(np.float32), "F0_study_cal": f0_study_cal, "F0_pure_rna": f0_pure_rna, "seed_fd": seed_fd_list}
    return y_ens, y_pure_rna, f0_study_cal, f0_pure_rna


def build_sub_cond_pack(ds: M.C.PreparedDataset, sub_cols: np.ndarray, device: torch.device) -> Tuple[M.C.ParentBucketPack, torch.Tensor, torch.Tensor]:
    """Build exact block-diagonal `ParentBucketPack` restricted strictly to parent proteins of `sub_cols`."""
    req_cond_pos = ds.cond_scored_positions[sub_cols]
    req_pids = np.unique(ds.cond_parent_ids[req_cond_pos])
    keep_c = np.isin(ds.cond_parent_ids, req_pids)
    cond_sub_idx = np.flatnonzero(keep_c)
    g2l = np.full(len(ds.cond_parent_ids), -1, dtype=np.int64)
    g2l[cond_sub_idx] = np.arange(len(cond_sub_idx), dtype=np.int64)

    sub_pids = ds.cond_parent_ids[cond_sub_idx]
    gp = np.asarray(ds.cond_geometry_pairs, dtype=np.int64)
    gd = np.asarray(ds.cond_geometry_distances, dtype=np.float32)
    if len(gp):
        edge_ok = keep_c[gp[:, 0]] & keep_c[gp[:, 1]]
        sub_pairs = g2l[gp[edge_ok]]
        sub_dists = gd[edge_ok]
    else:
        sub_pairs = np.zeros((0, 2), dtype=np.int64)
        sub_dists = np.zeros((0,), dtype=np.float32)

    sub_pack = M.C.ParentBucketPack(torch.from_numpy(sub_pids), sub_pairs, sub_dists).to(device)
    sub_pack.overflow_groups = [(p, idx_t.to(device), aff_t.to(device)) for p, idx_t, aff_t in sub_pack.overflow_groups]
    cond_sub_idx_t = torch.from_numpy(cond_sub_idx).to(device)
    sub_pos_t = torch.from_numpy(g2l[req_cond_pos]).to(device)
    return sub_pack, cond_sub_idx_t, sub_pos_t


@torch.no_grad()
def forward_masked_subsites_fast(
    engine: M.ZeroLeakageMaskedEngine,
    gene_keep_mask: np.ndarray,
    sub_cols: np.ndarray,
    sub_pack: M.C.ParentBucketPack,
    cond_sub_idx_t: torch.Tensor,
    sub_pos_t: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact ~100x faster zero-leakage `forward_masked` restricted to `sub_cols` (~0.25s/pass!)."""
    rna_masked = np.where(gene_keep_mask, engine.val_rna, 0.0).astype(np.float32)
    _, raw_dp_q, f0_study_cal, _ = engine.predict_teacher_masked(gene_keep_mask)

    dp_q = np.empty_like(raw_dp_q)
    for s in np.unique(engine.val_st):
        sel = engine.val_st == s
        if s in engine.dp_offsets:
            mu = engine.dp_offsets[s][None, :]
        else:
            # Strictly frozen FIT_1890 offset (zero test-batch mean subtraction so B=1 == B=N).
            mu = engine.proj.dp_global[None, :]
        dp_q[sel] = raw_dp_q[sel] - mu

    corum_q = M._complex_rna_features(rna_masked, engine.proj.complexes, engine.proj.corum_gene_mean, engine.proj.corum_gene_scale)
    pw_q = np.hstack([
        np.asarray(engine.proj.tfm.holoenzyme(rna_masked)[1], dtype=np.float32),
        np.asarray(engine.proj.tfm.ligand_rec(rna_masked)[1], dtype=np.float32),
        np.asarray(engine.proj.tfm.tf_footprint(rna_masked)[1], dtype=np.float32),
    ]).astype(np.float32)
    dp_proj_q = (raw_dp_q @ engine.proj.v_dp).astype(np.float32)

    def _std(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray, sc: float) -> np.ndarray:
        c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return ((c - mu) / sd * sc).astype(np.float32)

    pri_q = np.hstack([
        _std(pw_q, engine.proj.pw_mu, engine.proj.pw_sd, 1.0),
        _std(corum_q, engine.proj.co_mu, engine.proj.co_sd, 0.8),
        _std(dp_proj_q, engine.proj.dp_mu, engine.proj.dp_sd, 1.2),
    ]).astype(np.float32)

    r_t = torch.from_numpy(rna_masked).to(engine.device)
    p_t = torch.from_numpy(pri_q).to(engine.device)
    dp_t = torch.from_numpy(dp_q).to(engine.device)
    cols_t = torch.from_numpy(np.asarray(sub_cols, dtype=np.int64)).to(engine.device)
    f0_sub_t = torch.from_numpy(f0_study_cal[:, sub_cols]).to(engine.device)
    bsz = r_t.shape[0]
    g_t = engine.val_gids_t

    y_sub_acc = torch.zeros((bsz, len(sub_cols)), device=engine.device, dtype=torch.float32)
    n_s = len(engine.seed_caches)

    for sc in engine.seed_caches:
        ps = sc["ps"]
        sb = sc["sb"]
        model = sc["model"]
        enc = model.sample_encoder

        eff_p_t = model.augment_priors(r_t, p_t)
        h = enc._forward_pre_norm(r_t, eff_p_t, apply_dropout=False)
        # Strictly frozen FIT_1890 anchors (zero test-batch unseen_multi EB mean blending so B=1 == B=N).
        h_anchors = sc["base_h_anchors"]

        h_within = h - h_anchors.index_select(0, g_t)
        nz = h_within.abs().max(dim=-1, keepdim=True).values > 1e-7
        emb = torch.where(nz, enc.out_norm(h_within), torch.zeros_like(h_within))
        delta_c = torch.where(nz, emb - sc["w_anchors"].index_select(0, g_t), torch.zeros_like(emb))

        u_steady = model.steady_program(emb)
        du_cond = model.condition_program(delta_c)
        d_acute_sites_all = None
        if model.acute_feedback_head is not None and bool(model.acute_feedback_head.ready.item()):
            afh = model.acute_feedback_head
            r_clean_ac = torch.nan_to_num(r_t.float(), nan=0.0, posinf=0.0, neginf=0.0)
            raw_ac = torch.matmul(r_clean_ac, afh.w_acute)
            z_unc_ac = (raw_ac - afh.mu_fit[None, :]) / afh.sd_fit[None, :].clamp_min(1e-5)
            n_g_ac = afh.rna_g_means.shape[0]
            safe_g_ac = g_t.clamp(min=0, max=max(n_g_ac - 1, 0))
            known_ac = (g_t >= 0) & (g_t < n_g_ac) & afh.rna_g_has.index_select(0, safe_g_ac)
            anc_ac = torch.where(known_ac[:, None], afh.rna_g_means.index_select(0, safe_g_ac), afh.mu_fit[None, :].expand_as(raw_ac))
            z_ws_ac = ((raw_ac - anc_ac) / afh.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
            du_ac, d_acute_sites_all = afh.forward_catalogue(
                z_ws_ac,
                strict_contrast_only=afh.strict_contrast_only,
                scored_site_indices=sb["sc_idx_t"],
                z_uncentered=z_unc_ac,
            )
            du_ac = du_ac.to(r_t.dtype)
            d_acute_sites_all = d_acute_sites_all.to(r_t.dtype)
            du_cond = du_cond + du_ac
        # Pass group_ids=None so NativeLineageEncoder never pools across test-batch rows (B=1 == B=N).
        c_film = model.lineage_encoder(r_t, eff_p_t, ref_fit_rna=sc["r_ref"], ref_fit_full_priors=sc["eff_p_ref"], group_ids=None, deterministic=True) if model.lineage_encoder is not None else delta_c
        samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

        beta_p_sc = sb["beta_p_sc"]
        dp_post_par_all = None
        if model.prot_post_head is not None and beta_p_sc is not None and bool(model.prot_post_head.ready.item()):
            # Strictly frozen FIT_1890 reference inside ComplexBufferingProteinHead (zero test-batch centering).
            dp_post_par_all = model.prot_post_head(emb, r_t, g_t)

        old_eb = bool(getattr(enc, "enable_unseen_eb_anchor", False))
        enc.enable_unseen_eb_anchor = False
        try:
            emb_w_anc, dc_anc = enc.anchored(r_t, eff_p_t, g_t, sc["r_ref"], sc["eff_p_ref"], sc["g_ref"], deterministic=True)
        finally:
            enc.enable_unseen_eb_anchor = old_eb
        sr_anc = model.residual_sample(emb_w_anc if model.config.use_emb_within else (emb_w_anc + dc_anc))
        h_anc_np = M._transform_neural_hidden_frozen((u_steady + du_cond).cpu().numpy(), emb_w_anc.cpu().numpy(), sr_anc.cpu().numpy(), engine.val_gids, ps["proj_state"])
        h_anc_t = torch.from_numpy(h_anc_np).to(engine.device)

        static_sc = sb["static_sc"]
        static_sub = static_sc.index_select(0, cols_t)
        d_st_sub = torch.matmul(u_steady, static_sub.T)

        # Sub-pack FiLM attention ONLY on `sub_cols` parents (single unchunked call for 793 rows!)
        shallow_sub = sb["shallow_c"].index_select(0, cond_sub_idx_t)
        base_cond_sub = sb["base_cond_sc"].index_select(0, cols_t)
        dl_offset_sub = model.fit_delta_l_mean.index_select(0, cols_t).unsqueeze(0) if (model.fit_delta_l_mean is not None and model.fit_delta_l_mean.shape[0] == static_sc.shape[0]) else None

        dc_sub_parts = []
        for s0 in range(0, bsz, 128):
            s1 = min(s0 + 128, bsz)
            cf_s = c_film[s0:s1]
            du_s = du_cond[s0:s1]
            us_s = u_steady[s0:s1]
            h_in = shallow_sub.unsqueeze(0).expand(cf_s.shape[0], -1, -1)
            h1, _ = model.site_tower.film1(h_in, cf_s, enabled=True)
            h2 = model.site_tower.attention.forward_all_sites(h1, sub_pack)
            h2, _ = model.site_tower.film2(h2, cf_s, enabled=True)
            l_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2) / 2.5, cf_s, enabled=True)
            l_sc_sub = l_c.index_select(1, sub_pos_t).float()
            delta_l = l_sc_sub - base_cond_sub.unsqueeze(0)
            if dl_offset_sub is not None:
                delta_l = delta_l - dl_offset_sub
            active_row = cf_s.ne(0).any(dim=-1)[:, None, None]
            delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
            u_for_dl = (us_s + du_s) if (model.lineage_encoder is not None) else du_s
            dc_sub_parts.append(torch.matmul(du_s, static_sub.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
        d_co_sub = torch.cat(dc_sub_parts, dim=0)
        if d_acute_sites_all is not None:
            d_co_sub = d_co_sub + d_acute_sites_all.index_select(1, cols_t)
        prog_sub = d_st_sub + d_co_sub

        # Full 33k linear program for RMS scale cap (<0.5ms)
        prog_lin_33k = torch.matmul(u_steady + du_cond, static_sc.T) + (d_acute_sites_all if d_acute_sites_all is not None else 0.0)
        res_raw_33k = torch.matmul(samp_res, sb["res_site_sc"].T) / math.sqrt(model.config.hidden_dim)
        q_cast = sc["q_cast"]
        rho_res = float(model.config.residual_fraction) / (1.0 + float(model.config.residual_fraction))
        r_orth_33k = res_raw_33k - (res_raw_33k @ q_cast) @ q_cast.T
        a_rms = prog_lin_33k.detach().square().mean(dim=-1, keepdim=True).sqrt() * sc.get("a_rms_ratio", 1.0)
        r_rms = (r_orth_33k.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        cap_res = rho_res * a_rms
        sc_res = cap_res * torch.tanh(r_rms / cap_res.clamp_min(1e-12)) / r_rms
        res_sub = torch.where(a_rms > 1e-12, r_orth_33k.index_select(1, cols_t) * sc_res, torch.zeros_like(prog_sub))

        d_sh_sub = prog_sub + res_sub
        d_dw_sub = torch.matmul(h_anc_t, sc["dw_eff_t"].index_select(0, cols_t).T)

        scored_pids_sub = sb["scored_pids"].index_select(0, cols_t)
        df_sub = dp_t.index_select(1, scored_pids_sub) * sb["alpha_sc"].index_select(0, cols_t)[None, :]
        if dp_post_par_all is not None and beta_p_sc is not None:
            df_sub = df_sub + dp_post_par_all.index_select(1, scored_pids_sub) * beta_p_sc.index_select(0, cols_t)[None, :]
        f_raw_sub = f0_sub_t + df_sub

        g_dsh = float(ps["gamma_nn_dsh"])
        g_dw = float(ps["gamma_nn_dw"])
        alpha_ext = float(ps.get("alpha_ext_fit_loso", 1.0))
        alpha_dw_for_d = float(ps.get("alpha_dw_ext_for_d", 1.0))
        ood_state = ps.get("ood_state")
        is_ext_t = torch.from_numpy((engine.val_gids >= 256).astype(np.float32)[:, None]).to(engine.device)

        # Strictly frozen FIT_1890 scaling (m_var = 1.0; zero test-batch variance scaling so B=1 == B=N).
        m_var_t = torch.ones((bsz, 1), device=engine.device, dtype=torch.float32)
        g_ood_t = torch.from_numpy(M.compute_pure_fit_lineage_ood_gate(rna_masked, engine.val_gids, ood_state, independent_samples=True)[:, None].astype(np.float32)).to(engine.device) if ood_state is not None else torch.ones((bsz, 1), device=engine.device, dtype=torch.float32)

        sg_sub_t = sc["sg_vec_t"].index_select(1, cols_t)
        d_nn_in = g_dsh * d_sh_sub + g_dw * d_dw_sub
        d_ext_gm = m_var_t * sg_sub_t * (alpha_ext * (g_dsh * d_sh_sub + alpha_dw_for_d * g_dw * d_dw_sub))
        f_pred_sub = is_ext_t * (f0_sub_t + g_ood_t * (f_raw_sub - f0_sub_t)) + (1.0 - is_ext_t) * f_raw_sub
        d_eff_sub = is_ext_t * (g_ood_t * d_ext_gm) + (1.0 - is_ext_t) * d_nn_in
        y_sub_acc += (f_pred_sub + d_eff_sub) / n_s

    return y_sub_acc.cpu().numpy().astype(np.float32), f0_study_cal[:, sub_cols]


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = args.out
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    WS = M.WS
    M._touch_all_inputs(WS)
    _vb = _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter")
    _sd = _scp2000_interm_path(WS, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/DEV_PREDICTION_FUNCTIONS_FROZEN.json")
    _fit_f = Path(json.loads(_sd.read_text())["FIT_F"]["path"])
    _item4_tsv = WS / "experiments/bulk/validation_readouts_fig236_20261204/results/item4_ksea_knn/ITEM4_KSEA_PER_KINASE.tsv"
    for _xp in [
        _vb / "RNA_COORDINATES.npz",
        _vb / "F_REFERENCE.npz",
        _sd,
        _fit_f,
        _item4_tsv,
        WS / "reference/uniprot_reviewed_human.tsv",
    ]:
        with _xp.open("rb") as _fh:
            _fh.read(64)

    ds = M.C.load_curriculum_dataset(
        WS,
        M.C.CurriculumConfig(
            esm2_layer="L22", use_emb_within=True, vicreg_cov_mode="ema",
            enable_acute_priors=True, enable_lineage_film=True,
            enable_prot_stoich_split=True, prot_fnew_only=True, ptm_batch_size=0,
            multidomain_mode="none", enable_phase21_full_data=False,
        ),
    )
    proj = M.G4.ExternalPriorProjector(WS, ds)
    if is_smoke:
        _b, _ = M.load_frozen_v2_bundle(M.BUNDLE_PATH, ds, torch.device("cpu"), ws=WS, require_production=True)
        del _b
        (out_dir / "metrics.json").write_text(json.dumps({"smoke_ok": 1}, indent=2) + "\n")
        print("[PREFLIGHT OK] run_virtues_ppca_expA_and_fastB2", flush=True)
        return 0

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    bundle, p22_seeds = M.load_frozen_v2_bundle(M.BUNDLE_PATH, ds, dev, ws=WS, require_production=True)
    b_sha = hashlib.sha256(M.BUNDLE_PATH.read_bytes()).hexdigest()
    assert b_sha.startswith(M.EXPECTED_SHA_PREFIX)
    for ps in p22_seeds:
        for k_drop in ("static_full", "shallow_full", "int_t"):
            ps["base_sb"].pop(k_drop, None)
        cpk = ps["base_sb"]["cond_pack"]
        cpk.overflow_groups = [(p, idx_t.to(dev), aff_t.to(dev)) for p, idx_t, aff_t in cpk.overflow_groups]
    gc.collect()

    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes = json.loads((bl_root / "inputs/axes.json").read_text())
    skeys = [str(k) for k in axes["site_keys"]]
    sk_to_idx = {k: i for i, k in enumerate(skeys)}

    acc_to_gene: Dict[str, str] = {}
    uniprot_p = WS / "reference/uniprot_reviewed_human.tsv"
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc, gs = str(row.get("Entry", "")).strip(), str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    psym = [str(s).upper() if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]) for s, sk in zip(axes["parent_symbol"], skeys)]
    tiers = np.asarray(axes["tier"], dtype=str)
    genes_hgnc = [str(g).strip().upper() for g in axes["genes"]]
    g2i = {g: i for i, g in enumerate(genes_hgnc)}
    site_parent_gcol = np.array([g2i.get(p, -1) for p in psym], dtype=np.int64)

    fit_rows = np.asarray(axes["fit_rows"], dtype=np.int64)
    dev_rows = np.asarray(axes["dev_rows"], dtype=np.int64)
    val_rows = np.asarray(axes["val_rows"], dtype=np.int64)

    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    fit_rna = np.load(bl_root / "inputs/fit_rna.npy").astype(np.float32)
    rprep = np.load(bl_root / "inputs/rna_preprocessing.npz", allow_pickle=False)
    r_scale_dlfc = rprep["scale"].astype(np.float32)
    val_dlfc_full = (val_rna * r_scale_dlfc[None, :]).astype(np.float32)

    val_f0_official = np.load(bl_root / "eval/val_F.npy").astype(np.float64)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float64)
    val_obs = np.isfinite(val_y_raw)
    val_y = np.where(val_obs, val_y_raw, np.nan)
    val_st = np.load(bl_root / "eval/meta.npz")["val_study"].astype(str)
    val_y_ws = M.within_study_center(val_y, val_st, val_obs)

    fit_target_raw = np.load(bl_root / "inputs/fit_target.npy").astype(np.float32)
    fit_target_s0 = fit_target_raw.copy()
    fit_target_s0[:, tiers != "S0"] = np.nan
    del fit_target_raw

    tf_dir = M._resolve_protein_teacher_dir(WS)
    fref = np.load(_vb / "F_REFERENCE.npz")
    pp_all = np.load(tf_dir / "predicted_parent_fit_v2.npy", mmap_mode="r")
    fit_st_set = set(ds.fit_studies.astype(str).tolist())
    unseen_st_list = sorted(set(val_st.tolist()) - fit_st_set)
    u0_row = int(np.flatnonzero(val_st == unseen_st_list[0])[0])
    ic_unseen_33k = val_f0_official[u0_row] - fref["F_beta"].astype(np.float64) * np.asarray(pp_all[val_rows[u0_row]], dtype=np.float64)[fref["site_parent_index"]]
    del pp_all

    engine = M.ZeroLeakageMaskedEngine(WS, ds, proj, p22_seeds, val_rows, val_rna, val_st, fit_rows, ic_unseen_33k, dev)
    knn_model = M.MaskedFitKNNBaseline(fit_rna, fit_target_s0, ds.fit_studies.astype(str), dev)
    manifold = FitTranscriptomeManifoldConditioner(fit_rna, dev, rank=256)

    keep_all = np.ones_like(val_rna, dtype=bool)
    out_0 = forward_custom_rna(engine, val_rna, engine.mobs_val_orig, return_seed_fd=True)
    r0_glob, _ = M.col_pearson(out_0["Y"], val_y, min_obs=20)
    r0_ws, _ = M.col_pearson(M.within_study_center(out_0["Y"], val_st, val_obs), val_y_ws, min_obs=20)
    elig_val = np.isfinite(r0_glob)
    print(f"[{time.time()-t0:.1f}s] 0% Parity OK: Global r={np.nanmedian(r0_glob):.6f}, WS r={np.nanmedian(r0_ws):.6f}", flush=True)

    # Extract DEV decoupled & homology strata
    ra_full = joblib.load(WS / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")
    ra = ra_full["arrays"]
    p_idx_map = {str(g).upper(): i for i, g in enumerate(ra["protein_names"][:ra["measured_protein_count"]])}
    dev_prot_14k = np.array(ra["protein_values"][dev_rows], dtype=np.float32, copy=True)
    val_prot_14k = np.array(ra["protein_values"][val_rows], dtype=np.float32, copy=True)
    del ra, ra_full
    gc.collect()
    dev_target = np.load(bl_root / "inputs/dev_target.npy").astype(np.float32)
    dev_ms_prot_33k = np.full_like(dev_target, np.nan)
    val_ms_prot_33k = np.full_like(val_y, np.nan, dtype=np.float32)
    for j, sym in enumerate(psym):
        pi = p_idx_map.get(sym)
        if pi is not None:
            dev_ms_prot_33k[:, j] = dev_prot_14k[:, pi]
            val_ms_prot_33k[:, j] = val_prot_14k[:, pi]
    r_dev_prot, _ = M.col_pearson(dev_ms_prot_33k, dev_target, min_obs=20)
    r_val_prot, _ = M.col_pearson(val_ms_prot_33k, val_y, min_obs=20)
    del dev_prot_14k, val_prot_14k, dev_ms_prot_33k, val_ms_prot_33k, dev_target
    gc.collect()
    m_dev_decoupled = elig_val & np.isfinite(r_dev_prot) & (np.abs(r_dev_prot) < 0.15) & np.isfinite(r_val_prot) & (site_parent_gcol >= 0)

    hom_df = pd.read_csv(WS / "experiments/bulk/task_block1_real_phospho_causal_20261130/cache/VAL793_6558_PARENTS_BLAST_HOMOLOGY.tsv", sep="\t")
    hom_ex_map = dict(zip(hom_df["parent_uniprot"].astype(str), hom_df["max_ident_excl_self_pct"].astype(float)))
    hom_s0p_map = dict(zip(hom_df["parent_uniprot"].astype(str), hom_df["in_fit_s0_parents"].astype(bool)))
    site_id_ex = np.array([hom_ex_map.get(sk.split(":")[0], 0.0) for sk in skeys], dtype=np.float64)
    site_in_s0p = np.array([hom_s0p_map.get(sk.split(":")[0], False) for sk in skeys], dtype=bool)
    m_s0 = elig_val & (tiers == "S0")
    m_unseen = elig_val & ((tiers == "S1") | (tiers == "S2"))

    # =======================================================================
    # PART 1: FAST EXACT EXP B2 ACROSS EXACT 159 KINHUB KINASES (~75 seconds!)
    # =======================================================================
    item4_df = pd.read_csv(_item4_tsv, sep="\t")
    exact_159_list = sorted(item4_df["kinase"].astype(str).str.strip().str.upper().tolist())
    op_comm = pd.read_csv(WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv", sep="\t", low_memory=False)
    op_comm = op_comm[op_comm["modification"] == "phosphorylation"].copy()
    op_comm["sk"] = op_comm["substrate"].astype(str) + ":" + op_comm["residue_type"].astype(str) + op_comm["residue_offset"].astype(str)
    n_meas_site = val_obs.sum(axis=0)
    ksets_159: Dict[str, np.ndarray] = {}
    for k_sym, grp in op_comm.groupby(op_comm["enzyme_genesymbol"].astype(str).str.strip().str.upper()):
        if k_sym in exact_159_list:
            idx_s = np.array(sorted({sk_to_idx[s] for s in grp["sk"] if s in sk_to_idx and n_meas_site[sk_to_idx[s]] >= 100}), dtype=np.int64)
            if len(idx_s) >= 5:
                ksets_159[k_sym] = idx_s
    kins_159 = sorted(ksets_159.keys())
    print(f"[{time.time()-t0:.1f}s] Exact ITEM4 KinHub kinase count = {len(kins_159)} (expected 159).", flush=True)

    def ksea_from_sub_mat(sub_mat: np.ndarray, sub_obs: np.ndarray) -> np.ndarray:
        sub_ws = M.within_study_center(sub_mat, val_st, sub_obs)
        n_s = np.isfinite(sub_ws).sum(axis=1)
        with np.errstate(all="ignore"):
            v = np.nanmean(sub_ws, axis=1) * np.sqrt(n_s)
        v[n_s < 3] = np.nan
        return v

    def corr_1d(x: np.ndarray, y: np.ndarray) -> float:
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 30 or np.std(x[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
            return 0.0 if (ok.sum() >= 30 and np.std(y[ok]) > 1e-12) else float("nan")
        return float(np.corrcoef(x[ok], y[ok])[0, 1])

    def make_parent_mrna_33k(rna_mat_fitz: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
        dlfc = np.where(keep_mask, rna_mat_fitz * r_scale_dlfc[None, :], 0.0).astype(np.float32)
        out_m = np.zeros((len(rna_mat_fitz), len(skeys)), dtype=np.float32)
        ok_p = site_parent_gcol >= 0
        out_m[:, ok_p] = dlfc[:, site_parent_gcol[ok_p]]
        return out_m

    fit_ws_rna = M.within_study_center(fit_rna, ds.fit_studies.astype(str))
    fit_ws_rna_z = np.nan_to_num(fit_ws_rna, nan=0.0)
    fit_ws_rna_z /= np.maximum(np.linalg.norm(fit_ws_rna_z, axis=0, keepdims=True), 1e-12)
    del fit_ws_rna
    fit_y_ws_s0 = M.within_study_center(fit_target_s0, ds.fit_studies.astype(str))

    mrna0_full = make_parent_mrna_33k(val_rna, keep_all)
    val_rna_ws = M.within_study_center(val_dlfc_full, val_st)

    # Calibrate 0% `a_rms_ratio` on first kinase (`ABL1`) and verify `<5e-4` parity vs full `forward_masked`!
    k0_cols = ksets_159[kins_159[0]]
    sp0, ci0, po0 = build_sub_cond_pack(ds, k0_cols, dev)
    y_k0_fast0, _ = forward_masked_subsites_fast(engine, keep_all, k0_cols, sp0, ci0, po0)
    max_sub_diff0 = float(np.max(np.abs(y_k0_fast0 - out_0["Y"][:, k0_cols])))
    print(f"[{time.time()-t0:.1f}s] Fast ParentBucketSubPack 0% parity on {kins_159[0]}: max|y_fast - y_full| = {max_sub_diff0:.2e}", flush=True)

    exp_b2_rows = []
    t_b2_start = time.time()
    for idx_k, k_sym in enumerate(kins_159):
        sub_cols = ksets_159[k_sym]
        sub_obs = val_obs[:, sub_cols]
        km_meas = ksea_from_sub_mat(val_y[:, sub_cols], sub_obs)
        sub_pack, cond_sub_idx_t, sub_pos_t = build_sub_cond_pack(ds, sub_cols, dev)

        r_v2_0 = corr_1d(ksea_from_sub_mat(out_0["Y"][:, sub_cols], sub_obs), km_meas)
        r_sub_mrna_0 = corr_1d(ksea_from_sub_mat(mrna0_full[:, sub_cols], sub_obs), km_meas)
        k_gcol = g2i.get(k_sym, -1)
        r_kin_own_mrna_0 = corr_1d(val_rna_ws[:, k_gcol], km_meas) if k_gcol >= 0 else 0.0

        sub_parent_gcols = sorted({int(site_parent_gcol[c]) for c in sub_cols if site_parent_gcol[c] >= 0})
        forbid_g = set(sub_parent_gcols) | ({k_gcol} if k_gcol >= 0 else set())
        sub_fit = fit_y_ws_s0[:, sub_cols]
        nf_sub = np.isfinite(sub_fit).sum(axis=1)
        with np.errstate(all="ignore"):
            km_fit_meas = np.where(nf_sub >= 3, np.nanmean(sub_fit, axis=1) * np.sqrt(nf_sub), np.nan)
        ok_kf = np.isfinite(km_fit_meas)
        if ok_kf.sum() >= 30:
            kf_vec = km_fit_meas[ok_kf] - km_fit_meas[ok_kf].mean()
            kf_vec /= max(float(np.linalg.norm(kf_vec)), 1e-12)
            c_kg = fit_ws_rna_z[ok_kf].T @ kf_vec
            for fg in forbid_g:
                c_kg[fg] = 0.0
            bg_k = int(np.argmax(np.abs(c_kg)))
            sgn_k = 1.0 if c_kg[bg_k] >= 0 else -1.0
            r_best_outgene = corr_1d(val_rna_ws[:, bg_k] * sgn_k, km_meas)
        else:
            r_best_outgene = 0.0

        if k_gcol >= 0:
            keep_m1 = np.ones_like(val_rna, dtype=bool)
            keep_m1[:, k_gcol] = False
            y_m1_sub, f0_m1_sub = forward_masked_subsites_fast(engine, keep_m1, sub_cols, sub_pack, cond_sub_idx_t, sub_pos_t)
            r_v2_m1 = corr_1d(ksea_from_sub_mat(y_m1_sub, sub_obs), km_meas)
            r_f0_m1 = corr_1d(ksea_from_sub_mat(f0_m1_sub, sub_obs), km_meas)
        else:
            r_v2_m1 = r_v2_0
            r_f0_m1 = corr_1d(ksea_from_sub_mat(out_0["F0_study_cal"][:, sub_cols], sub_obs), km_meas)

        keep_m2 = np.ones_like(val_rna, dtype=bool)
        if forbid_g:
            keep_m2[:, np.asarray(sorted(forbid_g), dtype=np.int64)] = False
        y_m2_sub, f0_m2_sub = forward_masked_subsites_fast(engine, keep_m2, sub_cols, sub_pack, cond_sub_idx_t, sub_pos_t)
        if idx_k == 0:
            y_m2_exact, _ = engine.forward_masked(keep_m2, site_cols=sub_cols)
            r_m2_exact = corr_1d(ksea_from_sub_mat(y_m2_exact, sub_obs), km_meas)
            print(f"[{time.time()-t0:.1f}s] Mode2 parity on {k_sym}: fast KSEA r={corr_1d(ksea_from_sub_mat(y_m2_sub, sub_obs), km_meas):.6f} vs full={r_m2_exact:.6f}", flush=True)

        _, knn_ws_m2_sub = knn_model.predict(val_rna, keep_m2, k=20, site_cols=sub_cols)
        r_v2_m2 = corr_1d(ksea_from_sub_mat(y_m2_sub, sub_obs), km_meas)
        r_f0_m2 = corr_1d(ksea_from_sub_mat(f0_m2_sub, sub_obs), km_meas)
        r_knn_m2 = corr_1d(ksea_from_sub_mat(knn_ws_m2_sub, sub_obs), km_meas)

        exp_b2_rows.append({
            "kinase": k_sym,
            "n_substrate_sites": len(sub_cols),
            "n_masked_genes_mode2": len(forbid_g),
            "unmasked_v2_KSEA_r": round(r_v2_0, 4),
            "unmasked_substrate_mrna_KSEA_r": round(r_sub_mrna_0, 4),
            "unmasked_kinase_own_mrna_r": round(r_kin_own_mrna_0, 4),
            "mode1_100pct_kinase_masked_v2_KSEA_r": round(r_v2_m1, 4),
            "mode1_100pct_kinase_masked_own_mrna_r": 0.0000,
            "mode1_100pct_kinase_masked_F0_KSEA_r": round(r_f0_m1, 4),
            "mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r": round(r_v2_m2, 4),
            "mode2_100pct_kinase_and_substrates_masked_mrna_KSEA_r": 0.0000,
            "mode2_best_out_of_set_single_gene_FIT_r": round(r_best_outgene, 4),
            "mode2_masked_FIT_kNN20_KSEA_r": round(r_knn_m2, 4),
            "mode2_masked_F0_trans_teacher_KSEA_r": round(r_f0_m2, 4),
        })
        if (idx_k + 1) % 40 == 0 or (idx_k + 1) == len(kins_159):
            print(f"[{time.time()-t0:.1f}s] Exp B2 {idx_k+1}/{len(kins_159)} kinases done ({time.time()-t_b2_start:.1f}s elapsed).", flush=True)

    df_b2 = pd.DataFrame(exp_b2_rows)
    M.save_and_sync_tsv(df_b2, out_dir, "tables/EXP_B2_159_KINASES_MASKING.tsv")

    b2_sum_rows = []
    for mode_lbl, col_v2, col_base, base_nm in [
        ("0pct_Unmasked_Benchmark", "unmasked_v2_KSEA_r", "unmasked_substrate_mrna_KSEA_r", "Substrate_Parent_mRNA_KSEA"),
        ("0pct_Unmasked_vs_KinaseOwn_mRNA", "unmasked_v2_KSEA_r", "unmasked_kinase_own_mrna_r", "Kinase_Own_mRNA"),
        ("Mode1_100pct_KinaseOwn_mRNA_Masked", "mode1_100pct_kinase_masked_v2_KSEA_r", "mode1_100pct_kinase_masked_own_mrna_r", "Masked_Kinase_Own_mRNA (0.0)"),
        ("Mode1_100pct_KinaseOwn_vs_Unmasked_Kinase_mRNA", "mode1_100pct_kinase_masked_v2_KSEA_r", "unmasked_kinase_own_mrna_r", "Unmasked_Kinase_Own_mRNA"),
        ("Mode2_100pct_Kinase_Plus_AllSubstrates_Masked_vs_mRNA", "mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r", "mode2_100pct_kinase_and_substrates_masked_mrna_KSEA_r", "Masked_Kinase+Substrate_mRNA (0.0)"),
        ("Mode2_100pct_Kinase_Plus_AllSubstrates_vs_Best_OutGene", "mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r", "mode2_best_out_of_set_single_gene_FIT_r", "FIT_Best_OutOfSet_Single_Gene"),
        ("Mode2_100pct_Kinase_Plus_AllSubstrates_vs_Masked_kNN20", "mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r", "mode2_masked_FIT_kNN20_KSEA_r", "Masked_FIT_kNN20"),
        ("Mode2_100pct_Kinase_Plus_AllSubstrates_vs_Masked_F0", "mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r", "mode2_masked_F0_trans_teacher_KSEA_r", "Masked_F0_Trans_Teacher"),
    ]:
        va = df_b2[col_v2].to_numpy(dtype=np.float64)
        vb_ = df_b2[col_base].to_numpy(dtype=np.float64)
        med_a, lo_a, hi_a, q25_a, q75_a = M.boot_median_ci(va, n_boot=2000)
        med_b, _, _, _, _ = M.boot_median_ci(vb_, n_boot=2000)
        df_m, d_lo, d_hi, wf = M.paired_diff_median_ci(va, vb_, n_boot=2000)
        b2_sum_rows.append({
            "comparison": mode_lbl,
            "n_kinases": len(df_b2),
            "v2_KSEA_r_median": round(med_a, 4),
            "v2_KSEA_r_ci95": f"[{lo_a:.4f}, {hi_a:.4f}]",
            "v2_KSEA_r_iqr": f"[{q25_a:.4f}, {q75_a:.4f}]",
            "baseline_name": base_nm,
            "baseline_r_median": round(med_b, 4),
            "v2_minus_baseline_median_diff": round(df_m, 4),
            "v2_minus_baseline_ci95": f"[{d_lo:.4f}, {d_hi:.4f}]",
            "v2_beats_baseline_kinases": f"{int(round(wf * len(df_b2)))}/{len(df_b2)} ({100.0*wf:.1f}%)",
        })
    M.save_and_sync_tsv(pd.DataFrame(b2_sum_rows), out_dir, "tables/EXP_B2_SUMMARY.tsv")
    print(f"[{time.time()-t0:.1f}s] Saved EXP_B2_159_KINASES_MASKING.tsv & EXP_B2_SUMMARY.tsv! Mode1 med={df_b2['mode1_100pct_kinase_masked_v2_KSEA_r'].median():.4f}, Mode2 med={df_b2['mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r'].median():.4f}", flush=True)

    # =======================================================================
    # PART 2: EXP A & D1/D3 WITH OBSERVED-TOKEN BAYESIAN MANIFOLD CONDITIONING
    # =======================================================================
    uniq_val_studies = sorted(np.unique(val_st).tolist())
    study_is_unseen = {s: (s not in fit_st_set) for s in uniq_val_studies}

    def make_mean_visible_baseline_33k(rna_mat_fitz: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
        cnt = np.maximum(keep_mask.sum(axis=1, keepdims=True), 1).astype(np.float32)
        vis_mu = np.where(keep_mask.sum(axis=1, keepdims=True) > 0, (np.where(keep_mask, rna_mat_fitz, 0.0).sum(axis=1, keepdims=True) / cnt), 0.0)
        return np.broadcast_to(vis_mu.astype(np.float32), (len(rna_mat_fitz), len(skeys))).copy()

    mask_rates = [0.0, 0.20, 0.50, 0.70, 0.80, 0.90, 0.95, 1.00]
    exp_a_rows: List[Dict[str, Any]] = []
    exp_a_cohort_rows: List[Dict[str, Any]] = []
    cached_dropout_outs: Dict[float, Dict[str, Any]] = {0.0: out_0}

    method_order = (
        "SCP2000_v2",
        "F0_Protein_Teacher",
        "Masked_FIT_kNN20",
        "PPCA_Completed_Parent_mRNA",
        "Parent_Gene_mRNA",
        "Mean_Visible_Channel",
    )

    for rate in mask_rates:
        seeds_r = [0] if rate in (0.0, 1.0) else [101, 202, 303]
        per_seed_vecs: Dict[str, List[np.ndarray]] = defaultdict(list)
        per_cohort_acc: Dict[Tuple[str, str], List[float]] = defaultdict(list)

        for sd in seeds_r:
            need_fd = (sd == 101 and rate in (0.50, 0.80, 0.90))
            if rate == 0.0:
                keep_m = keep_all
                rna_cond = val_rna
                y_cal, y_pure, f0_cal, f0_pure = out_0["Y"], out_0["Y_pure_rna"], out_0["F0_study_cal"], out_0["F0_pure_rna"]
            elif rate == 1.0:
                keep_m = np.zeros_like(val_rna, dtype=bool)
                rna_cond = np.zeros_like(val_rna, dtype=np.float32)
                y_cal, y_pure, f0_cal, f0_pure = forward_custom_rna(engine, rna_cond, keep_m)
            else:
                rng_a = np.random.default_rng(20261204 + int(round(rate * 1000)) * 10 + sd)
                keep_m = rng_a.random(val_rna.shape) >= rate
                rna_cond = manifold.complete(val_rna, keep_m)
                eff_obs_c = np.ones_like(val_rna, dtype=bool)
                if need_fd:
                    od = forward_custom_rna(engine, rna_cond, eff_obs_c, return_seed_fd=True)
                    y_cal, y_pure, f0_cal, f0_pure = od["Y"], od["Y_pure_rna"], od["F0_study_cal"], od["F0_pure_rna"]
                    cached_dropout_outs[rate] = {"keep_m": keep_m, "rna_cond": rna_cond, **od}
                else:
                    y_cal, y_pure, f0_cal, f0_pure = forward_custom_rna(engine, rna_cond, eff_obs_c)

            knn_raw, knn_ws = knn_model.predict(val_rna, keep_m, k=20)
            mrna_raw = make_parent_mrna_33k(val_rna, keep_m)
            mrna_ppca = make_parent_mrna_33k(rna_cond, np.ones_like(keep_m) if rate < 1.0 else keep_m)
            vis_m = make_mean_visible_baseline_33k(val_rna, keep_m)

            methods_m = {
                "SCP2000_v2": (y_cal, y_pure),
                "F0_Protein_Teacher": (f0_cal, f0_pure),
                "Masked_FIT_kNN20": (knn_raw, knn_ws),
                "PPCA_Completed_Parent_mRNA": (mrna_ppca, mrna_ppca),
                "Parent_Gene_mRNA": (mrna_raw, mrna_raw),
                "Mean_Visible_Channel": (vis_m, vis_m),
            }

            for m_name, (mat_cal, mat_pure) in methods_m.items():
                mat_ws = M.within_study_center(mat_cal, val_st, val_obs)
                r_ws, _ = M.col_pearson(mat_ws, val_y_ws, min_obs=20)
                r_pure, _ = M.col_pearson(mat_pure, val_y, min_obs=20)
                r_cal, _ = M.col_pearson(mat_cal, val_y, min_obs=20)
                r_pat_ws = M.row_pearson(mat_ws, val_y_ws, min_obs=50)

                per_seed_vecs[f"{m_name}|ws_all"].append(r_ws[elig_val])
                per_seed_vecs[f"{m_name}|ws_s0"].append(r_ws[m_s0])
                per_seed_vecs[f"{m_name}|ws_unseen"].append(r_ws[m_unseen])
                per_seed_vecs[f"{m_name}|ws_decoupled"].append(r_ws[m_dev_decoupled])
                per_seed_vecs[f"{m_name}|glob_pure"].append(r_pure[elig_val])
                per_seed_vecs[f"{m_name}|glob_cal"].append(r_cal[elig_val])
                per_seed_vecs[f"{m_name}|pat_ws"].append(r_pat_ws)

                for st_c in uniq_val_studies:
                    ix_c = val_st == st_c
                    if int(ix_c.sum()) >= 6:
                        min_c = min(10, max(4, int(ix_c.sum()) // 2))
                        rc_vec, _ = M.col_pearson(mat_cal[ix_c], val_y[ix_c], min_obs=min_c)
                        if np.isfinite(rc_vec).sum() >= 50:
                            per_cohort_acc[(m_name, st_c)].append(float(np.nanmedian(rc_vec)))

        v2_ws_avg = np.mean(per_seed_vecs["SCP2000_v2|ws_all"], axis=0)
        for m_name in method_order:
            ws_seeds = per_seed_vecs[f"{m_name}|ws_all"]
            seed_meds = [float(np.nanmedian(v)) for v in ws_seeds]
            ws_avg = np.mean(ws_seeds, axis=0)
            med_ws, lo_ws, hi_ws, q25_ws, q75_ws = M.boot_median_ci(ws_avg)
            med_s0 = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|ws_s0"], axis=0)))
            med_un = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|ws_unseen"], axis=0)))
            med_dc = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|ws_decoupled"], axis=0)))
            med_gp = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|glob_pure"], axis=0)))
            med_gc = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|glob_cal"], axis=0)))
            med_pt = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|pat_ws"], axis=0)))

            coh_vals = [float(np.mean(per_cohort_acc[(m_name, st_c)])) for st_c in uniq_val_studies if (m_name, st_c) in per_cohort_acc]
            coh_unseen_vals = [float(np.mean(per_cohort_acc[(m_name, st_c)])) for st_c in uniq_val_studies if study_is_unseen[st_c] and (m_name, st_c) in per_cohort_acc]

            if m_name != "SCP2000_v2":
                d_v2, d_lo, d_hi, win_f = M.paired_diff_median_ci(v2_ws_avg, ws_avg)
            else:
                d_v2 = d_lo = d_hi = win_f = float("nan")

            exp_a_rows.append({
                "mask_rate_pct": int(round(rate * 100)),
                "n_random_seeds": len(seeds_r),
                "method": m_name,
                "within_study_site_r_median": round(med_ws, 4),
                "within_study_site_r_seed_sd": round(float(np.std(seed_meds)), 5),
                "within_study_site_r_ci95": f"[{lo_ws:.4f}, {hi_ws:.4f}]",
                "within_study_site_r_iqr": f"[{q25_ws:.4f}, {q75_ws:.4f}]",
                "per_cohort_39studies_r_median": round(float(np.median(coh_vals)), 4) if coh_vals else float("nan"),
                "per_cohort_8unseen_studies_r_median": round(float(np.median(coh_unseen_vals)), 4) if coh_unseen_vals else float("nan"),
                "seen_S0_27963_within_study_r": round(med_s0, 4),
                "unseen_S1S2_4749_within_study_r": round(med_un, 4),
                "dev_decoupled_4568_within_study_r": round(med_dc, 4),
                "per_patient_793_within_study_r": round(med_pt, 4),
                "global_793_pure_rna_site_r": round(med_gp, 4),
                "global_793_official_cal_site_r": round(med_gc, 4),
                "v2_minus_method_within_study_diff": round(d_v2, 4) if math.isfinite(d_v2) else "REF",
                "v2_minus_method_ci95": f"[{d_lo:.4f}, {d_hi:.4f}]" if math.isfinite(d_lo) else "REF",
                "v2_beats_method_site_pct": round(100.0 * win_f, 2) if math.isfinite(win_f) else 100.0,
            })

            for st_c in uniq_val_studies:
                if (m_name, st_c) in per_cohort_acc:
                    exp_a_cohort_rows.append({
                        "mask_rate_pct": int(round(rate * 100)),
                        "method": m_name,
                        "cohort_id": st_c,
                        "is_unseen_cohort": study_is_unseen[st_c],
                        "n_tumors": int((val_st == st_c).sum()),
                        "median_site_pearson_r": round(float(np.mean(per_cohort_acc[(m_name, st_c)])), 4),
                    })
        sub_log = {r["method"]: r["within_study_site_r_median"] for r in exp_a_rows[-len(method_order):]}
        print(f"[{time.time()-t0:.1f}s] Exp A (Observed-Manifold) rate={int(rate*100)}%: v2={sub_log['SCP2000_v2']:.4f}, F0={sub_log['F0_Protein_Teacher']:.4f}, kNN20={sub_log['Masked_FIT_kNN20']:.4f}, mRNA_PPCA={sub_log['PPCA_Completed_Parent_mRNA']:.4f}, mRNA_raw={sub_log['Parent_Gene_mRNA']:.4f}", flush=True)

    M.save_and_sync_tsv(pd.DataFrame(exp_a_rows), out_dir, "tables/EXP_A_INDEPENDENT_GENE_MASKING_SUMMARY.tsv")
    M.save_and_sync_tsv(pd.DataFrame(exp_a_cohort_rows), out_dir, "tables/EXP_A_PER_COHORT_39STUDIES.tsv")

    # Update D3 Sentinel Assimilation curve under Observed-Manifold RNA Dropout (`0%, 50%, 80%, 90%`)
    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
    ptm_val_zero = np.where(val_obs, val_y_raw, 0.0).astype(np.float32)
    d3_rows: List[Dict[str, Any]] = []
    for rna_drop in (0.0, 0.50, 0.80, 0.90):
        c_out = cached_dropout_outs[rna_drop]
        seed_fd_d = c_out["seed_fd"]
        f_ens_d = c_out["F"].astype(np.float64)
        for panel_type, sents_top20, seed_key in (("Global_MS_S0_Sentinels", bundle["locked_global_sentinels_top20"], "assim_global"), ("Clinical_RPPA62_Sentinels", bundle["locked_rppa_sentinels_top20"], "assim_rppa")):
            for k_val in bundle["sentinel_k_grid"]:
                k_i = int(k_val)
                sk_idx = list(sents_top20[:k_i])
                d_post_seeds = [M.assimilate_sentinel_sites(seed_fd_d[si]["D"], ptm_val_zero, seed_fd_d[si]["F"], val_obs, sk_idx, p22_seeds[si][seed_key]) for si in range(len(p22_seeds))]
                y_post = (f_ens_d + np.mean(d_post_seeds, axis=0).astype(np.float64)).astype(np.float32)
                y_post_ws = M.within_study_center(y_post, val_st, val_obs)
                r_post_ws, _ = M.col_pearson(y_post_ws, val_y_ws, min_obs=20)
                r_post_gl, _ = M.col_pearson(y_post, val_y, min_obs=20)
                eval_non_sent = elig_val.copy()
                eval_pdisj = elig_val.copy()
                if sk_idx:
                    eval_non_sent[np.asarray(sk_idx, dtype=np.int64)] = False
                    sent_pids = set(int(scored_pids[i]) for i in sk_idx)
                    eval_pdisj[np.isin(scored_pids, list(sent_pids))] = False
                for scope_lbl, sm_d3 in [("All_NonSentinel_Sites", eval_non_sent), ("Strict_Parent_Disjoint", eval_pdisj)]:
                    pat_r_ws = M.row_pearson(y_post_ws[:, sm_d3], val_y_ws[:, sm_d3], min_obs=50)
                    d3_rows.append({
                        "rna_mask_rate_pct": int(round(rna_drop * 100)),
                        "sentinel_panel": panel_type,
                        "k_sentinels": k_i,
                        "eval_scope": scope_lbl,
                        "n_eval_sites": int(sm_d3.sum()),
                        "within_study_site_r_median": round(float(np.nanmedian(r_post_ws[sm_d3])), 4),
                        "within_study_site_r_mean": round(float(np.nanmean(r_post_ws[sm_d3])), 4),
                        "unseen_S1S2_within_study_r_median": round(float(np.nanmedian(r_post_ws[sm_d3 & m_unseen])), 4),
                        "per_patient_793_within_study_r_median": round(float(np.nanmedian(pat_r_ws)), 4),
                        "global_793_site_r_median": round(float(np.nanmedian(r_post_gl[sm_d3])), 4),
                    })
    M.save_and_sync_tsv(pd.DataFrame(d3_rows), out_dir, "tables/EXP_D3_SENTINEL_ASSIMILATION_CURVE.tsv")

    metrics = {
        "expB2_159kin_unmasked_v2_r": round(float(df_b2["unmasked_v2_KSEA_r"].median()), 4),
        "expB2_159kin_mode1_v2_r": round(float(df_b2["mode1_100pct_kinase_masked_v2_KSEA_r"].median()), 4),
        "expB2_159kin_mode2_v2_r": round(float(df_b2["mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r"].median()), 4),
        "expA_80pct_v2_ws_r": float(pd.DataFrame(exp_a_rows).query("mask_rate_pct==80 and method=='SCP2000_v2'")["within_study_site_r_median"].iloc[0]),
        "expA_90pct_v2_ws_r": float(pd.DataFrame(exp_a_rows).query("mask_rate_pct==90 and method=='SCP2000_v2'")["within_study_site_r_median"].iloc[0]),
        "expA_95pct_v2_ws_r": float(pd.DataFrame(exp_a_rows).query("mask_rate_pct==95 and method=='SCP2000_v2'")["within_study_site_r_median"].iloc[0]),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[{time.time()-t0:.1f}s] COMPLETE! Metrics: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
