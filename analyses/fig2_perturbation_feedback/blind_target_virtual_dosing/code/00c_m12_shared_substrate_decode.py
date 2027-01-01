#!/usr/bin/env python3
"""Run inference-only cell-state conditioning ablations, cross-state log-fold-change variance benchmarks, and shared-substrate kinase-handoff evaluations on the frozen SCP2000 ensemble.

Tests condition-program and sequence-modulation ablations across tumor, cell-line, single-cell, and perturbation cohorts, quantifying dynamic context switching on promiscuous substrates where static sequence-based predictors cannot distinguish competing active kinases."""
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
import csv
import json
import math
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from collections import defaultdict
from pathlib import Path
import re
import sqlite3
import sys
import time
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = _scp2000_raw_cohorts_root()
for _p in (str(Path(__file__).resolve().parents[4] / "src"), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_program import curriculum as C
from shared_program.phase22_post_backbone import (
    encode_drug_target_vector,
    predict_named_enzyme_bypass,
    transform_neural_hidden,
)
from shared_program.phase24_sc_drug_and_rtk import (
    build_official_hgnc_to_enzyme_index,
    compute_pure_fit_lineage_ood_gate,
    encode_universal_signor_drug_vector,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_phase22_23_unified_pipeline import predict_unified_seed
from shared_program.scripts.run_v2_final_release_eval import (
    _per_site_pcc_vec,
    _uncentered_4vecs,
    build_cptac_split_priors_dp_gids,
    load_frozen_v2_bundle,
)

DEFAULT_FROZEN_BUNDLE = (
    WS / "weights/scp2000_frozen_ensemble.pt"
)


def _transform_neural_hidden_frozen(
    u_prog: np.ndarray,
    emb_within: np.ndarray,
    samp_res: np.ndarray,
    group_ids: np.ndarray,
    proj_state: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Transform frozen neural states into 160-D coordinates using strictly frozen FIT_1890 parameters (B=1 == B=N)."""
    u_x = np.asarray(u_prog, dtype=np.float32)
    e_x = np.asarray(emb_within, dtype=np.float32)
    r_x = np.asarray(samp_res, dtype=np.float32)
    gids = np.asarray(group_ids, dtype=np.int64)

    h_raw = np.hstack([
        u_x,
        (e_x - proj_state["e_mu"][None, :]) @ proj_state["ve_proj"],
        (r_x - proj_state["r_mu"][None, :]) @ proj_state["vr_proj"],
    ]).astype(np.float32)
    h_z = np.clip((h_raw - proj_state["h_mu"][None, :]) / np.maximum(proj_state["h_sd"][None, :], 1e-5), -8.0, 8.0)

    g_means = proj_state["g_means"]
    g_has = proj_state["g_has"]
    max_g = len(g_has)
    out = h_z.copy()
    known = np.array([(0 <= int(g) < max_g) and bool(g_has[int(g)]) for g in gids], dtype=bool)
    for i in np.flatnonzero(known).tolist():
        out[i] -= g_means[int(gids[i])]
    # Strictly frozen FIT_1890 reference: zero test-batch mean subtraction for unseen groups so B=1 == B=N.
    return out.astype(np.float32)


@torch.no_grad()
def forward_backbone_ablated(
    bundle_sb: Mapping[str, Any],
    ds: C.PreparedDataset,
    rna_z: np.ndarray,
    priors: np.ndarray,
    delta_protein: np.ndarray,
    F0_33k: np.ndarray,
    group_ids: np.ndarray,
    *,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    ablation: str = "full",
    batch_rows: int = 16,
) -> Dict[str, np.ndarray]:
    """Exact forward_v2_external with inference-time switches:
      - 'full': exact v2 (0 diff vs predict_unified_seed)
      - 'freeze_cond_prog': zero out du_cond (condition_program + acute_feedback_head = 0)
      - 'freeze_cond_and_film': zero out du_cond AND c_film (delta_l = 0)
      - 'freeze_to_steady_static_only': keep ONLY u_steady @ static_sc.T (du_cond=0, c_film=0, samp_res=0, emb_within_bypass=0)
      - 'freeze_all_context': zero out all dynamic neural context (D = 0, Y = F0)
    """
    model: C.BatchedSharedProgram = bundle_sb["model"]
    device = next(model.parameters()).device
    old_jive_ready = bool(model.jive_ready.item()) if model.jive_ready is not None else False
    if model.jive_ready is not None:
        model.jive_ready.fill_(False)
    try:
        cond_pack: C.ParentBucketPack = bundle_sb["cond_pack"]
        cond_pos_t: torch.Tensor = bundle_sb["cond_pos_t"]
        shallow_c: torch.Tensor = bundle_sb["shallow_c"]
        base_cond_sc: torch.Tensor = bundle_sb["base_cond_sc"]
        static_sc: torch.Tensor = bundle_sb["static_sc"]
        alpha_sc: torch.Tensor = bundle_sb["alpha_sc"]
        beta_p_sc: Optional[torch.Tensor] = bundle_sb["beta_p_sc"]
        res_site_sc: torch.Tensor = bundle_sb["res_site_sc"]
        scored_pids: torch.Tensor = bundle_sb["scored_pids"]

        r_t = torch.from_numpy(rna_z.astype(np.float32)).to(device)
        p_t = torch.from_numpy(priors.astype(np.float32)).to(device)
        g_t = torch.from_numpy(group_ids.astype(np.int64)).to(device)
        r_ref = torch.from_numpy(ref_rna.astype(np.float32)).to(device) if ref_rna is not None else bundle_sb["r_fit_t"]
        p_ref = torch.from_numpy(ref_priors.astype(np.float32)).to(device) if ref_priors is not None else bundle_sb["p_fit_t"]
        g_ref = torch.from_numpy(ref_group_ids.astype(np.int64)).to(device) if ref_group_ids is not None else bundle_sb["g_fit_t"]
        f0_t = torch.from_numpy(F0_33k.astype(np.float32)).to(device)
        dp_t = torch.from_numpy(delta_protein.astype(np.float32)).to(device)

        eff_p_t = model.augment_priors(r_t, p_t)
        eff_p_ref = model.augment_priors(r_ref, p_ref)
        enc = model.sample_encoder
        h = enc._forward_pre_norm(r_t, eff_p_t, apply_dropout=False)
        h_ref = enc._forward_pre_norm(r_ref, eff_p_ref, apply_dropout=False)
        max_g = int(max(g_t.max().item(), g_ref.max().item())) + 1
        g_sum = h.new_zeros((max_g, enc.condition_dim))
        g_cnt = h.new_zeros((max_g, 1))
        g_sum.index_add_(0, g_ref, h_ref)
        g_cnt.index_add_(0, g_ref, h.new_ones((h_ref.shape[0], 1)))
        global_h_anchor = h_ref.mean(dim=0, keepdim=True)
        # Strictly frozen FIT_1890 anchors (zero test-batch unseen_multi EB mean blending so B=1 == B=N).
        h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)

        h_within = h - h_anchors.index_select(0, g_t)
        nz = h_within.abs().max(dim=-1, keepdim=True).values > 1e-7
        emb = torch.where(nz, enc.out_norm(h_within), torch.zeros_like(h_within))

        h_ref_w = h_ref - h_anchors.index_select(0, g_ref)
        nz_r = h_ref_w.abs().max(dim=-1, keepdim=True).values > 1e-7
        ref_emb_w = torch.where(nz_r, enc.out_norm(h_ref_w), torch.zeros_like(h_ref_w))
        w_sum = h.new_zeros((max_g, enc.condition_dim))
        w_sum.index_add_(0, g_ref, ref_emb_w)
        global_w_anchor = ref_emb_w.mean(dim=0, keepdim=True)
        w_anchors = torch.where(g_cnt > 0, w_sum / g_cnt.clamp_min(1.0), global_w_anchor)
        delta_c = torch.where(nz, emb - w_anchors.index_select(0, g_t), torch.zeros_like(emb))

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
            # Strictly frozen FIT_1890 anchors (zero test-batch q_mu blending so B=1 == B=N).
            anc_ac = torch.where(known_ac[:, None], afh.rna_g_means.index_select(0, safe_g_ac), afh.mu_fit[None, :].expand_as(raw_ac))
            z_ws_ac = ((raw_ac - anc_ac) / afh.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
            du_ac, d_acute_sites_all = afh.forward_catalogue(
                z_ws_ac,
                strict_contrast_only=afh.strict_contrast_only,
                scored_site_indices=bundle_sb["sc_idx_t"],
                z_uncentered=z_unc_ac,
            )
            du_ac = du_ac.to(r_t.dtype)
            d_acute_sites_all = d_acute_sites_all.to(r_t.dtype)
            du_cond = du_cond + du_ac
        if model.lineage_encoder is not None:
            # Pass group_ids=None so NativeLineageEncoder never pools across test-batch rows (B=1 == B=N).
            c_film = model.lineage_encoder(
                r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref, group_ids=None, deterministic=True
            )
        else:
            c_film = delta_c
        samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

        # Always anchor against strictly frozen FIT_1890 reference (never test-batch self-anchoring or EB blending).
        old_eb = bool(getattr(enc, "enable_unseen_eb_anchor", False))
        enc.enable_unseen_eb_anchor = False
        try:
            emb_w_anc, dc_anc = enc.anchored(r_t, eff_p_t, g_t, r_ref, eff_p_ref, g_ref, deterministic=True)
        finally:
            enc.enable_unseen_eb_anchor = old_eb
        samp_res_anc = model.residual_sample(emb_w_anc if model.config.use_emb_within else (emb_w_anc + dc_anc))
        c_lin_out = (
            model.lineage_encoder(r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref, group_ids=None, deterministic=True)
            if model.lineage_encoder is not None
            else dc_anc
        )

        if ablation == "freeze_cond_prog":
            du_cond = torch.zeros_like(du_cond)
            d_acute_sites_all = None
        elif ablation == "freeze_cond_and_film":
            du_cond = torch.zeros_like(du_cond)
            d_acute_sites_all = None
            c_film = torch.zeros_like(c_film)
            c_lin_out = torch.zeros_like(c_lin_out)
        elif ablation == "freeze_to_steady_static_only":
            du_cond = torch.zeros_like(du_cond)
            d_acute_sites_all = None
            c_film = torch.zeros_like(c_film)
            c_lin_out = torch.zeros_like(c_lin_out)
            samp_res = torch.zeros_like(samp_res)
            emb_w_anc = torch.zeros_like(emb_w_anc)
            samp_res_anc = torch.zeros_like(samp_res_anc)
        elif ablation == "freeze_all_context":
            u_steady = torch.zeros_like(u_steady)
            du_cond = torch.zeros_like(du_cond)
            d_acute_sites_all = None
            c_film = torch.zeros_like(c_film)
            c_lin_out = torch.zeros_like(c_lin_out)
            samp_res = torch.zeros_like(samp_res)
            emb_w_anc = torch.zeros_like(emb_w_anc)
            samp_res_anc = torch.zeros_like(samp_res_anc)
        elif ablation != "full":
            raise ValueError(f"Unknown ablation: {ablation}")

        bsz = r_t.shape[0]
        has_prot_post = (
            model.prot_post_head is not None
            and beta_p_sc is not None
            and bool(model.prot_post_head.ready.item())
        )
        dp_post_par_all = None
        if has_prot_post and ablation != "freeze_all_context":
            # Strictly frozen FIT_1890 reference inside ComplexBufferingProteinHead (zero test-batch centering).
            dp_post_par_all = model.prot_post_head(emb, r_t, g_t)

        n_sc = static_sc.shape[0]
        prog_np = np.empty((bsz, n_sc), dtype=np.float32)
        dsh_np = np.empty((bsz, n_sc), dtype=np.float32)
        fnew_np = np.empty((bsz, n_sc), dtype=np.float32)

        has_cond = bool(c_film.ne(0).any().item() or du_cond.ne(0).any().item())
        use_lin_film = model.lineage_encoder is not None
        dl_offset = (
            model.fit_delta_l_mean.unsqueeze(0)
            if (model.fit_delta_l_mean is not None and model.fit_delta_l_mean.shape[0] == static_sc.shape[0])
            else None
        )
        film_chunk = max(1, min(int(batch_rows), 8))
        l_basis_sc = static_sc if model.config.residual_mode == "orth_rms" else None
        outer_chunk = 1024
        for r0 in range(0, bsz, outer_chunk):
            r1 = min(r0 + outer_chunk, bsz)
            d_st_c = torch.matmul(u_steady[r0:r1], static_sc.T)
            if has_cond:
                dc_parts = []
                for s0 in range(r0, r1, film_chunk):
                    s1 = min(s0 + film_chunk, r1)
                    cf_sub = c_film[s0:s1]
                    du_sub = du_cond[s0:s1]
                    us_sub = u_steady[s0:s1]
                    if bool(cf_sub.ne(0).any().item()):
                        h_in = shallow_c.unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                        h1, _ = model.site_tower.film1(h_in, cf_sub, enabled=True)
                        h2 = model.site_tower.attention.forward_all_sites(h1, cond_pack)
                        h2, _ = model.site_tower.film2(h2, cf_sub, enabled=True)
                        l_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2) / 2.5, cf_sub, enabled=True)
                        l_sc = l_c.index_select(1, cond_pos_t).float()
                        delta_l = l_sc - base_cond_sc.unsqueeze(0)
                        if dl_offset is not None:
                            delta_l = delta_l - dl_offset
                        active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                        delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
                        u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                        dc_parts.append(torch.matmul(du_sub, static_sc.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
                    else:
                        dc_parts.append(torch.matmul(du_sub, static_sc.T))
                d_co_c = torch.cat(dc_parts, dim=0)
            else:
                d_co_c = torch.zeros_like(d_st_c)
            if d_acute_sites_all is not None:
                d_co_c = d_co_c + d_acute_sites_all[r0:r1]
            prog_c = d_st_c + d_co_c

            if ablation == "freeze_all_context":
                fn_c = f0_t[r0:r1]
                dsh_c = torch.zeros_like(prog_c)
            else:
                df_c = dp_t[r0:r1].index_select(1, scored_pids) * alpha_sc[None, :]
                if dp_post_par_all is not None:
                    df_c = df_c + dp_post_par_all[r0:r1].index_select(1, scored_pids) * beta_p_sc[None, :]
                fn_c = f0_t[r0:r1] + df_c
                if ablation == "freeze_to_steady_static_only":
                    dsh_c = prog_c
                else:
                    res_raw_c = torch.matmul(samp_res[r0:r1], res_site_sc.T) / math.sqrt(model.config.hidden_dim)
                    res_c = C.bounded_residual(
                        prog_c, res_raw_c, model.config.residual_fraction, mode=model.config.residual_mode, l_basis=l_basis_sc
                    )
                    dsh_c = prog_c + res_c

            prog_np[r0:r1] = prog_c.detach().cpu().numpy()
            dsh_np[r0:r1] = dsh_c.detach().cpu().numpy()
            fnew_np[r0:r1] = fn_c.detach().cpu().numpy()

        u_st_np = u_steady.detach().cpu().numpy().astype(np.float32)
        du_np = du_cond.detach().cpu().numpy().astype(np.float32)
        return {
            "D_prog": prog_np,
            "D_shared": dsh_np,
            "Fnew": fnew_np,
            "emb_256": emb.detach().cpu().numpy().astype(np.float32),
            "Usteady": u_st_np,
            "deltaU": du_np,
            "u_prog": (u_st_np + du_np).astype(np.float32),
            "emb_within": emb_w_anc.detach().cpu().numpy().astype(np.float32),
            "samp_res": samp_res_anc.detach().cpu().numpy().astype(np.float32),
            "c_lineage": c_lin_out.detach().cpu().numpy().astype(np.float32),
        }
    finally:
        if model.jive_ready is not None:
            model.jive_ready.fill_(old_jive_ready)


@torch.no_grad()
def predict_ensemble_ablated(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    rna_z: np.ndarray,
    priors: np.ndarray,
    dp: np.ndarray,
    f0: np.ndarray,
    group_ids: np.ndarray,
    *,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    ablation: str = "full",
) -> Dict[str, np.ndarray]:
    """3-seed ensemble forward pass under inference-time ablation."""
    gids_arr = np.asarray(group_ids, dtype=np.int64)
    has_ext_rows = len(gids_arr) > 0 and bool((gids_arr >= 256).any())
    n_seeds = len(p22_seeds)
    n_rows, n_sc = len(rna_z), len(ds.scored_site_keys)
    n_enz = p22_seeds[0]["enzyme_bypass"]["w_enz_hidden"].shape[0]

    f_acc = np.zeros((n_rows, n_sc), dtype=np.float64)
    dsh_acc = np.zeros((n_rows, n_sc), dtype=np.float64)
    d_acc = np.zeros((n_rows, n_sc), dtype=np.float64)
    y_acc = np.zeros((n_rows, n_sc), dtype=np.float64)
    e_acc = np.zeros((n_rows, n_enz), dtype=np.float64)
    et_acc = np.zeros((n_rows, n_enz), dtype=np.float64)

    for ps in p22_seeds:
        nn_out = forward_backbone_ablated(
            ps["base_sb"], ds, rna_z, priors, dp, f0, gids_arr,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids,
            ablation=ablation,
        )
        if ablation == "freeze_all_context":
            h_anc = np.zeros((n_rows, ps["delta_w"].shape[1]), dtype=np.float32)
            f_pred = f0.astype(np.float32)
            d_sh_out = np.zeros((n_rows, n_sc), dtype=np.float32)
            d_gated_p22 = np.zeros((n_rows, n_sc), dtype=np.float32)
            y_pred = f_pred
            p_pathway = np.zeros((n_rows, n_enz), dtype=np.float32)
            e_pred = predict_named_enzyme_bypass(h_anc, rna_z, ps["enzyme_bypass"]).astype(np.float32)
        else:
            h_anc = _transform_neural_hidden_frozen(
                nn_out["u_prog"], nn_out["emb_within"], nn_out["samp_res"], gids_arr, ps["proj_state"]
            )
            if ablation == "freeze_to_steady_static_only":
                h_anc[:, 64:] = 0.0
                d_dw = np.zeros((n_rows, n_sc), dtype=np.float32)
            else:
                d_dw = ((h_anc @ ps["delta_w"].T) * ps["gate_vec"][None, :]).astype(np.float32)

            f_raw = nn_out["Fnew"].astype(np.float32)
            d_sh = nn_out["D_shared"].astype(np.float32)
            g_dsh = float(ps["gamma_nn_dsh"])
            g_dw = float(ps["gamma_nn_dw"])
            site_ext_gate = ps.get("site_ext_gate")
            ood_state = ps.get("ood_state")
            alpha_ext = float(ps.get("alpha_ext_fit_loso", 1.0))
            alpha_dw_for_d = float(ps.get("alpha_dw_ext_for_d", 1.0))

            if has_ext_rows and (site_ext_gate is not None or alpha_ext < 0.9999):
                is_ext = (gids_arr >= 256).astype(np.float32)[:, None]
                sg_vec = (
                    np.asarray(site_ext_gate, dtype=np.float32)[None, :]
                    if site_ext_gate is not None
                    else np.ones((1, n_sc), dtype=np.float32)
                )
                # Strictly frozen FIT_1890 scaling (m_var = 1.0; zero test-batch variance scaling so B=1 == B=N).
                m_var_1d = np.ones((n_rows, 1), dtype=np.float32)

                d_sh_out = d_sh
                d_nn_in = (g_dsh * d_sh + g_dw * d_dw).astype(np.float32)
                d_ext_gm = (m_var_1d * sg_vec * (alpha_ext * (g_dsh * d_sh + alpha_dw_for_d * g_dw * d_dw))).astype(np.float32)
                d_gated_p22 = (is_ext * d_ext_gm + (1.0 - is_ext) * d_nn_in).astype(np.float32)
                g_ood = (
                    compute_pure_fit_lineage_ood_gate(rna_z, gids_arr, ood_state, independent_samples=True)[:, None]
                    if ood_state is not None
                    else np.ones((n_rows, 1), dtype=np.float32)
                )
                f_pred = (is_ext * (f0.astype(np.float32) + g_ood * (f_raw - f0.astype(np.float32))) + (1.0 - is_ext) * f_raw).astype(np.float32)
                d_eff_for_y = (is_ext * (g_ood * d_ext_gm) + (1.0 - is_ext) * d_nn_in).astype(np.float32)
            else:
                f_pred = f_raw
                d_sh_out = d_sh
                d_gated_p22 = (g_dsh * d_sh + g_dw * d_dw).astype(np.float32)
                d_eff_for_y = d_gated_p22

            y_pred = (f_pred + d_eff_for_y).astype(np.float32)
            e_pred = predict_named_enzyme_bypass(h_anc, rna_z, ps["enzyme_bypass"]).astype(np.float32)
            w_hid = ps["enzyme_bypass"]["w_enz_hidden"].astype(np.float32)
            p_pathway = (h_anc @ w_hid.T).astype(np.float32)

        f_acc += f_pred / n_seeds
        dsh_acc += d_sh_out / n_seeds
        d_acc += d_gated_p22 / n_seeds
        y_acc += y_pred / n_seeds
        e_acc += e_pred / n_seeds
        et_acc += p_pathway / n_seeds

    return {
        "F": f_acc.astype(np.float32),
        "D_shared": dsh_acc.astype(np.float32),
        "D": d_acc.astype(np.float32),
        "Y": y_acc.astype(np.float32),
        "E": e_acc.astype(np.float32),
        "P_pathway": et_acc.astype(np.float32),
    }


def _boot_diff_ci(v_full: np.ndarray, v_abl: np.ndarray, stat: str = "mean", n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float, float, float]:
    ok = np.isfinite(v_full) & np.isfinite(v_abl)
    a, b = v_full[ok].astype(np.float64), v_abl[ok].astype(np.float64)
    if len(a) < 3:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    fn = np.median if stat == "median" else np.mean
    pt_a, pt_b = float(fn(a)), float(fn(b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = fn(a[idx], axis=1) - fn(b[idx], axis=1)
    return pt_a, pt_b, pt_a - pt_b, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def compute_ag2_lfc_metrics(
    Y_cond: np.ndarray,
    P_cond: np.ndarray,
    *,
    min_conds_per_site: int = 4,
    min_sites_per_cond: int = 30,
) -> Dict[str, Any]:
    """Compute AlphaGenome 2 Fig. 2a-b cross-condition LFC metrics (Gayoso et al. 2026 Eq. 7-8)."""
    T, S = Y_cond.shape
    obs = np.isfinite(Y_cond) & np.isfinite(P_cond)
    keep_s = obs.sum(axis=0) >= min(min_conds_per_site, T)
    if int(keep_s.sum()) < min_sites_per_cond:
        return {"n_conditions": T, "n_sites": int(keep_s.sum()), "r2_lfc_raw_pct": float("nan"), "r2_lfc_aligned_pct": float("nan"), "cond_pcc_med": float("nan"), "cond_pcc_mean": float("nan"), "site_pcc_med": float("nan"), "site_pcc_mean": float("nan")}

    Ym = np.where(obs[:, keep_s], Y_cond[:, keep_s], np.nan).astype(np.float64)
    Pm = np.where(obs[:, keep_s], P_cond[:, keep_s], np.nan).astype(np.float64)
    with np.errstate(all="ignore"):
        dY = Ym - np.nanmean(Ym, axis=0, keepdims=True)
        dP = Pm - np.nanmean(Pm, axis=0, keepdims=True)

    valid = np.isfinite(dY) & np.isfinite(dP)
    vy = dY[valid]
    vp = dP[valid]
    den = float(np.sum(vy ** 2))
    if den <= 1e-12:
        return {"n_conditions": T, "n_sites": int(keep_s.sum()), "r2_lfc_raw_pct": float("nan"), "r2_lfc_aligned_pct": float("nan"), "cond_pcc_med": float("nan"), "cond_pcc_mean": float("nan"), "site_pcc_med": float("nan"), "site_pcc_mean": float("nan")}

    if float(np.sum(vp ** 2)) <= 1e-16:
        r2_raw = 0.0
        r2_aligned = 0.0
        cond_rs = np.zeros(T, dtype=np.float64)
        site_rs = np.zeros(int(keep_s.sum()), dtype=np.float64)
    else:
        r2_raw = 100.0 * (1.0 - float(np.sum((vy - vp) ** 2)) / den)
        alpha_star = max(0.0, float(np.dot(vy, vp) / max(float(np.dot(vp, vp)), 1e-12)))
        r2_aligned = 100.0 * (1.0 - float(np.sum((vy - alpha_star * vp) ** 2)) / den)

        cond_list = []
        for t in range(T):
            ok_t = valid[t]
            if int(ok_t.sum()) >= min_sites_per_cond and np.std(dY[t, ok_t]) > 1e-8:
                if np.std(dP[t, ok_t]) > 1e-8:
                    cond_list.append(float(np.corrcoef(dY[t, ok_t], dP[t, ok_t])[0, 1]))
                else:
                    cond_list.append(0.0)
        cond_rs = np.asarray(cond_list, dtype=np.float64)
        site_rs = _per_site_pcc_vec(dY, dP, min_obs=min(min_conds_per_site, T))

    return {
        "n_conditions": int(T),
        "n_sites": int(keep_s.sum()),
        "r2_lfc_raw_pct": round(float(r2_raw), 3),
        "r2_lfc_aligned_pct": round(float(r2_aligned), 3),
        "cond_pcc_med": round(float(np.nanmedian(cond_rs)), 4) if len(cond_rs) else float("nan"),
        "cond_pcc_mean": round(float(np.nanmean(cond_rs)), 4) if len(cond_rs) else float("nan"),
        "site_pcc_med": round(float(np.nanmedian(site_rs)), 4) if np.isfinite(site_rs).any() else float("nan"),
        "site_pcc_mean": round(float(np.nanmean(site_rs)), 4) if np.isfinite(site_rs).any() else float("nan"),
    }


def _load_held45_cellline_panels(ws: Path, ds: C.PreparedDataset, proj: G4.ExternalPriorProjector) -> List[Dict[str, Any]]:
    """Load strictly held-out HELD45 cell lines across the 5 MS phosphoproteomics panels."""
    s4d_mod = G4._load_mod("_s4d_m12", G4.AGY_STEP4D)
    with h5py.File(s4d_mod.RNA_H5, "r") as rf:
        dm_mids = [str(x) for x in rf["sample_id"].asstr()[:]]
        dm_q = rf["rna_reference_quantile"][:].astype(np.float32)
    mid_to_row = {m: i for i, m in enumerate(dm_mids)}

    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    dm_idx = idx_df[idx_df["cohort_id"].str.startswith("DepMap26Q1.")].copy()
    s3_mod = G4._load_mod("_s3_m12", G4.AGY_STEP3)
    maps3 = s3_mod.build_site_and_kinase_maps()
    scored_lookup = {str(k): i for i, k in enumerate(ds.scored_site_keys)}
    axis_keys_33 = np.asarray(maps3["site_keys"][:33101], dtype=str)
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)

    mids_f_list, f_prof_list = [], []
    for _, r in dm_idx.iterrows():
        with h5py.File(r["h5_path"], "r") as f:
            sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
            mids_f_list.extend([s.split("|")[0] for s in sids])
            f_prof_list.append(f["F"][:, :33101].astype(np.float32))
    F_prof_all = np.vstack(f_prof_list)
    f_grp = pd.DataFrame({"mid": mids_f_list, "idx": np.arange(len(mids_f_list))}).groupby("mid")["idx"].apply(list)
    dm_f0_by_mid: Dict[str, np.ndarray] = {}
    for mid_k, idxs_k in f_grp.items():
        f_vec = np.zeros((len(ds.scored_site_keys),), dtype=np.float32)
        f_vec[sc_idx_for_valid] = F_prof_all[idxs_k].mean(axis=0)[axis33_valid_cols]
        dm_f0_by_mid[str(mid_k)] = f_vec

    h45_df = pd.read_csv(ws / "experiments/atlas/v2_m1_input_bindings_20261123/HELD45_MODELID_MAP.tsv", sep="\t")
    h45_name_to_mid = {
        re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper()): str(r["ModelID"]).strip()
        for _, r in h45_df.iterrows()
        if str(r["ModelID"]).strip().startswith("ACH-")
    }
    pool_df = pd.read_csv(ws / "experiments/atlas/v2_m1_input_bindings_20261123/POOL197_MODELID_MAP.tsv", sep="\t")
    all_name_to_mid = dict(h45_name_to_mid)
    for _, r in pool_df.iterrows():
        mid = str(r["ModelID"]).strip()
        cn = re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper())
        if mid.startswith("ACH-") and cn:
            all_name_to_mid.setdefault(cn, mid)

    panels_out = []
    for p_idx, pname in enumerate(("nsmb33", "frejno2020", "pan54", "kras43", "roumeliotis2017")):
        p_dir = ws / f"experiments/bulk/stage2c_data_pack_20261120/local_panels/{pname}"
        df_c = pd.read_csv(p_dir / "SITES_CENTERED.tsv.gz", sep="\t")
        df_s = pd.read_csv(p_dir / "SITES_STOICH_RESID.tsv.gz", sep="\t")
        skeys_c = df_c["site_key"].astype(str).tolist()
        skeys_s = df_s["site_key"].astype(str).tolist()
        s_map = {k: i for i, k in enumerate(skeys_s)}

        valid_rows_c = [i for i, k in enumerate(skeys_c) if k in scored_lookup and k in s_map]
        sc_cols = np.array([scored_lookup[skeys_c[i]] for i in valid_rows_c], dtype=np.int64)
        s_rows = np.array([s_map[skeys_c[i]] for i in valid_rows_c], dtype=np.int64)

        for subset_tag, name_map in [("HELD45_Only", h45_name_to_mid), ("All_Lines", all_name_to_mid)]:
            if subset_tag == "All_Lines" and pname != "nsmb33":
                continue
            lines_kept, mids_kept = [], []
            for col in df_c.columns[1:]:
                cn = re.sub(r"[^A-Z0-9]", "", str(col).upper())
                mid = name_map.get(cn)
                if mid and mid in mid_to_row and mid in dm_f0_by_mid and col in df_s.columns:
                    lines_kept.append(col)
                    mids_kept.append(mid)
            if len(lines_kept) < 4:
                continue
            Yc = df_c[lines_kept].to_numpy(dtype=np.float64)[valid_rows_c].T
            Ys = df_s[lines_kept].to_numpy(dtype=np.float64)[s_rows].T
            q_mat = dm_q[[mid_to_row[m] for m in mids_kept]]
            rz = proj.quantile_to_fit_z(q_mat, within_cohort_center=False)
            gids = np.full(len(lines_kept), 1940 + p_idx, dtype=np.int64)
            pri, dp = proj.build_priors_and_dp(rz, gids)
            f0_mat = np.stack([dm_f0_by_mid[m] for m in mids_kept], axis=0)
            panels_out.append({
                "panel": pname,
                "subset": subset_tag,
                "lines": lines_kept,
                "mids": mids_kept,
                "sc_cols": sc_cols,
                "Y_centered": Yc,
                "Y_stoich": Ys,
                "rz": rz,
                "pri": pri,
                "dp": dp,
                "f0_33k": f0_mat,
                "gids": gids,
            })
    return panels_out


@torch.no_grad()
def run_part3_kinase_handoff(
    ws: Path,
    bundle: Mapping[str, Any],
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify cross-context Kinase Handoff on promiscuous shared substrates in PXD015943 (230 exps) & 85 GEO."""
    bk_dir = ws / "01_data/01_raw/benchmarkin_20261119/exported"
    axes = json.loads((ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
    akeys, asym = np.asarray(axes["site_keys"], str), np.asarray(axes["parent_symbol"], str)
    gs = np.array([f"{s}_{k.split(':')[1]}" for s, k in zip(asym, akeys)])
    first_g: Dict[str, int] = {}
    for i, g in enumerate(gs):
        first_g.setdefault(g, i)

    mat = pd.read_csv(bk_dir / "perturbation_matrix.tsv", sep="\t", index_col=0)
    meta = list(csv.DictReader(open(bk_dir / "perturbation_metadata.tsv"), delimiter="\t"))
    prior = list(csv.DictReader(open(bk_dir / "curated_prior_edges.tsv"), delimiter="\t"))
    kh = list(csv.DictReader(open(ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv"), delimiter="\t"))
    kgroup_map = {r["HGNC"]: r["Group"] for r in kh}

    bid = np.array([i.split("|")[0] for i in mat.index])
    Y_bk = mat.to_numpy(dtype=np.float64)
    exps: Dict[str, Dict[str, Any]] = {}
    for r in meta:
        e = exps.setdefault(r["experiment_id"], {
            "targets": [], "sign": set(), "dataset": r.get("dataset", ""),
            "pert": r.get("treatment", r.get("perturbation", "")),
            "cell_line": r.get("cell_line", ""),
        })
        e["targets"].append(r["target_kinase"])
        e["sign"].add(int(r["direction"]))
    for e, v in exps.items():
        v["sign"] = next(iter(v["sign"]))
        v["targets"] = sorted(set(v["targets"]))

    enzyme_names = list(bundle["enzyme_names_422"])
    enz_idx_map = {**build_official_hgnc_to_enzyme_index(ws, enzyme_names), **{str(e).upper(): i for i, e in enumerate(enzyme_names)}}
    signor_graph = bundle.get("signor_graph")

    bk_kins = sorted({r["kinase"] for r in prior})
    bk_kix = {k: i for i, k in enumerate(bk_kins)}
    site_to_kins: Dict[str, set] = defaultdict(set)
    for r in prior:
        site_to_kins[r["site_id"]].add(bk_kix[r["kinase"]])
    amem_all = [np.array([j for j, g in enumerate(gs) if k_i in site_to_kins.get(g, ())], dtype=int) for k_i in range(len(bk_kins))]
    axis_of_b = np.array([first_g.get(g, -1) for g in bid])
    bk_kgroup = np.array([kgroup_map.get(k, "unmapped") for k in bk_kins])

    sc_to_ax = pd.Index(ds.scored_site_keys).get_indexer(akeys)
    bm = bundle["benchmarkin_fit_bases"]
    b_f0_24 = bm["F0_basis_r24"][sc_to_ax].astype(np.float64)
    b_v2_64 = bm["v2_D_basis_r64"][sc_to_ax].astype(np.float64)
    l_stat_seeds = [ps["base_sb"]["static_sc"].detach().cpu().numpy()[sc_to_ax].astype(np.float64) for ps in p22_seeds]
    w_enz_seeds = [
        (ps["enzyme_bypass"]["w_enz_hidden"][:, :64] / np.maximum(ps["proj_state"]["h_sd"][:64], 1e-5)[None, :]).astype(np.float64)
        for ps in p22_seeds
    ]

    def _fit_tpl(L_m: np.ndarray, y_v: np.ndarray, par_v: np.ndarray) -> np.ndarray:
        _, inv, cnt = np.unique(par_v, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]
        w /= w.sum()
        sc = np.sqrt(w @ (L_m ** 2)).clip(1e-8)
        x = L_m / sc
        return np.linalg.solve(x.T @ (w[:, None] * x) + 0.05 * np.eye(L_m.shape[1]), x.T @ (w * y_v)) / sc

    def _zscore_bk(x: np.ndarray) -> np.ndarray:
        ok = np.isfinite(x)
        out = np.full(len(bk_kins), np.nan)
        if ok.sum() < 10:
            return out
        mu, sd = x[ok].mean(), x[ok].std(ddof=1)
        if not sd > 0:
            return out
        for ki, idx_k in enumerate(amem_all):
            if len(idx_k) == 0:
                continue
            vv = x[idx_k]
            vv = vv[np.isfinite(vv)]
            if len(vv) >= 5:
                out[ki] = (vv.mean() - mu) * math.sqrt(len(vv)) / sd
        return out

    l_stat_ens = np.mean(l_stat_seeds, axis=0)
    kin_proto = np.zeros((len(bk_kins), l_stat_ens.shape[1]), dtype=np.float64)
    for ki, idx_k in enumerate(amem_all):
        if len(idx_k) > 0:
            v_m = l_stat_ens[idx_k].mean(axis=0)
            kin_proto[ki] = v_m / max(np.linalg.norm(v_m), 1e-8)

    ecols = [e for e in mat.columns if e in exps]
    exp_act: Dict[str, Dict[str, np.ndarray]] = {}
    exp_site_lfc: Dict[str, Dict[str, float]] = {}

    for e in ecols:
        y = Y_bk[:, mat.columns.get_loc(e)]
        on = np.isfinite(y) & (axis_of_b >= 0)
        upos, fix = np.unique(axis_of_b[on], return_index=True)
        pos, yv = upos, y[on][fix]
        par = asym[pos]
        if len(np.unique(par)) < 20:
            continue
        folds = np.array([zlib.crc32(p.encode()) % 5 for p in par])
        sgn = int(exps[e]["sign"])

        s_lfc_map = {gs[p_i]: float(yv[idx_i] * sgn) for idx_i, p_i in enumerate(pos)}
        exp_site_lfc[e] = s_lfc_map

        arm_z: Dict[str, np.ndarray] = {}
        for anm, B_m in (("f0_r24", b_f0_24), ("v2_r64", b_v2_64)):
            yh = np.full(len(pos), np.nan)
            for fd in range(5):
                te, tr = folds == fd, folds != fd
                if te.any() and len(np.unique(par[tr])) >= 20:
                    yh[te] = B_m[pos][te] @ _fit_tpl(B_m[pos][tr], yv[tr], par[tr])
            xp = np.full(len(akeys), np.nan)
            xp[pos] = yh
            arm_z[anm] = _zscore_bk(xp) * sgn

        de_seeds = []
        for L_s, W_s in zip(l_stat_seeds, w_enz_seeds):
            du_folds = [_fit_tpl(L_s[pos][folds != fd], yv[folds != fd], par[folds != fd]) for fd in range(5) if len(np.unique(par[folds != fd])) >= 20]
            if du_folds:
                de_seeds.append(np.mean(du_folds, axis=0) @ W_s.T)
        dk_direct = np.mean(de_seeds, axis=0) * sgn if de_seeds else np.full(len(enzyme_names), np.nan)
        kdir_bk = np.full(len(bk_kins), np.nan)
        for ki, kn in enumerate(bk_kins):
            if kn.upper() in enz_idx_map:
                kdir_bk[ki] = dk_direct[enz_idx_map[kn.upper()]]
        arm_z["v2_kdir"] = kdir_bk

        pert_str = str(exps[e]["pert"] or ";".join(exps[e]["targets"]))
        kv_bk = (
            encode_universal_signor_drug_vector(pert_str, enzyme_names, signor_graph)[0][None, :]
            if signor_graph is not None
            else encode_drug_target_vector(pert_str, enzyme_names)[None, :]
        )
        if kv_bk.sum() == 0:
            for tk in exps[e]["targets"]:
                if tk.upper() in enz_idx_map:
                    kv_bk[0, enz_idx_map[tk.upper()]] = 1.0
        d_drug_l = []
        for ps in p22_seeds:
            dh = ps["drug_head"]
            dv_i = next(dh.parameters()).device
            d_fw, _ = dh(
                torch.zeros((1, 64), device=dv_i), torch.zeros((1, 256), device=dv_i),
                torch.from_numpy(kv_bk).to(dv_i), torch.zeros((1, 1), device=dv_i),
                ps["base_sb"]["static_sc"], has_post_rna=torch.zeros((1, 1), device=dv_i),
            )
            d_drug_l.append(d_fw.cpu().numpy()[0][sc_to_ax])
        arm_z["v2_drug_head"] = _zscore_bk(np.mean(d_drug_l, axis=0)) * sgn

        for k_arm, vec in list(arm_z.items()):
            ok_v = np.isfinite(vec)
            rms = math.sqrt(float(np.mean(vec[ok_v] ** 2))) if ok_v.sum() > 2 else 1.0
            arm_z[k_arm] = vec / max(rms, 1e-8)
        exp_act[e] = arm_z

    handoff_rows = []
    exemplar_rows = []
    scored_exps = sorted(exp_act.keys())

    site_exp_events: Dict[str, List[Tuple[str, List[int], List[int], float]]] = defaultdict(list)
    for s_id, cand_set in site_to_kins.items():
        if len(cand_set) < 2 or s_id not in first_g:
            continue
        for e in scored_exps:
            lfc_val = exp_site_lfc[e].get(s_id, float("nan"))
            if not math.isfinite(lfc_val) or abs(lfc_val) < 0.35:
                continue
            t_set = {bk_kix[t] for t in exps[e]["targets"] if t in bk_kix}
            pos_k = sorted(cand_set & t_set)
            neg_k = sorted(cand_set - t_set)
            if pos_k and neg_k:
                site_exp_events[s_id].append((e, pos_k, neg_k, lfc_val))

    for scope_name, cross_group_only in [
        ("All_Promiscuous_Shared_Substrates (>=2 Kinases)", False),
        ("Cross_Family_Shared_Substrates (>=2 KinHub Groups)", True),
    ]:
        for arm_name in ("static_sequence_prior", "f0_r24", "v2_r64", "v2_kdir", "v2_drug_head"):
            within_wins, within_tot = 0.0, 0
            triad_pair_wins, triad_dual_switches, triad_tot = 0.0, 0, 0

            for s_id, ev_list in site_exp_events.items():
                ax_j = first_g[s_id]
                s_vec = l_stat_ens[ax_j]
                s_norm = s_vec / max(np.linalg.norm(s_vec), 1e-8)

                def _get_score(e_id: str, ki: int) -> float:
                    if arm_name == "static_sequence_prior":
                        return float(np.dot(kin_proto[ki], s_norm))
                    return float(exp_act[e_id][arm_name][ki])

                for e_id, pos_k, neg_k, _ in ev_list:
                    for kp in pos_k:
                        sp = _get_score(e_id, kp)
                        if not math.isfinite(sp):
                            continue
                        for kn in neg_k:
                            if cross_group_only and bk_kgroup[kp] == bk_kgroup[kn]:
                                continue
                            sn = _get_score(e_id, kn)
                            if not math.isfinite(sn):
                                continue
                            within_tot += 1
                            if sp > sn:
                                within_wins += 1.0
                            elif sp == sn:
                                within_wins += 0.5

                if len(ev_list) >= 2:
                    for i1 in range(len(ev_list)):
                        e1, pos1, neg1, lfc1 = ev_list[i1]
                        for i2 in range(i1 + 1, len(ev_list)):
                            e2, pos2, neg2, lfc2 = ev_list[i2]
                            for k1 in pos1:
                                if k1 not in neg2:
                                    continue
                                for k2 in pos2:
                                    if k2 not in neg1 or k1 == k2:
                                        continue
                                    if cross_group_only and bk_kgroup[k1] == bk_kgroup[k2]:
                                        continue
                                    s1_k1, s1_k2 = _get_score(e1, k1), _get_score(e1, k2)
                                    s2_k1, s2_k2 = _get_score(e2, k1), _get_score(e2, k2)
                                    if not all(math.isfinite(x) for x in (s1_k1, s1_k2, s2_k1, s2_k2)):
                                        continue
                                    triad_tot += 1
                                    w1 = 1.0 if s1_k1 > s1_k2 else (0.5 if s1_k1 == s1_k2 else 0.0)
                                    w2 = 1.0 if s2_k2 > s2_k1 else (0.5 if s2_k2 == s2_k1 else 0.0)
                                    triad_pair_wins += 0.5 * (w1 + w2)
                                    if (s1_k1 > s1_k2) and (s2_k2 > s2_k1):
                                        triad_dual_switches += 1
                                        if cross_group_only and arm_name == "v2_r64" and len(exemplar_rows) < 80:
                                            exemplar_rows.append({
                                                "shared_site": s_id,
                                                "n_annotated_kinases": len(site_to_kins[s_id]),
                                                "exp_1": e1,
                                                "pert_1": exps[e1]["pert"],
                                                "driver_kinase_1": bk_kins[k1],
                                                "group_1": bk_kgroup[k1],
                                                "site_lfc_1": round(lfc1, 3),
                                                "v2_r64_margin_e1": round(s1_k1 - s1_k2, 3),
                                                "exp_2": e2,
                                                "pert_2": exps[e2]["pert"],
                                                "driver_kinase_2": bk_kins[k2],
                                                "group_2": bk_kgroup[k2],
                                                "site_lfc_2": round(lfc2, 3),
                                                "v2_r64_margin_e2": round(s2_k2 - s2_k1, 3),
                                            })

            handoff_rows.append({
                "benchmark": "PXD015943_benchmarKIN_230Exps",
                "substrate_scope": scope_name,
                "arm": arm_name,
                "n_within_site_competitor_pairs": within_tot,
                "within_site_driver_auroc": round(within_wins / max(within_tot, 1), 4),
                "n_symmetric_handoff_triads": triad_tot,
                "triad_pairwise_accuracy": round(triad_pair_wins / max(triad_tot, 1), 4),
                "triad_bidirectional_switch_rate": round(triad_dual_switches / max(triad_tot, 1), 4),
            })

    # Pure-RNA Kinase Handoff across the 85 Unseen GEO Kinase-Inhibitor Contrasts
    s4b_mod = G4._load_mod("_s4b_ho", G4.AGY_STEP4B)
    s4d_mod = G4._load_mod("_s4d_ho", G4.AGY_STEP4D)
    s3_mod = G4._load_mod("_s3_ho", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    cur = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))
    rna_gene_idx = {str(g).split("|")[0].upper(): i for i, g in enumerate(proj.rna_keys)}

    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)
    kins_geo = sorted([k for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_to_col33 = {k: np.asarray([c for c in maps["kin_edges"][k] if c < 33101], dtype=np.int32) for k in kins_geo}
    kin_idx_geo = {k: j for j, k in enumerate(kins_geo)}

    col33_to_kins: Dict[int, set] = defaultdict(set)
    for kn, cols in kin_to_col33.items():
        for c in cols:
            col33_to_kins[int(c)].add(kn)

    geo_cache = {}
    geo_events = []
    for _, row in cur.iterrows():
        cohort = str(row["cohort"])
        cls = str(row["cls"])
        if cohort not in geo_cache:
            hp = h5_by_cohort.get(cohort)
            rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort}.h5"
            if not hp or not Path(hp).exists() or not rna_p.exists():
                geo_cache[cohort] = None
            else:
                with h5py.File(hp, "r") as f:
                    sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
                    F_mat = f["F"][:, :33101].astype(np.float32)
                with h5py.File(rna_p, "r") as rf:
                    rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
                    R_mat = rf["rna_reference_quantile"][:].astype(np.float32)
                r_pos = {s: i for i, s in enumerate(rsids)}
                if not all(s in r_pos for s in sids):
                    geo_cache[cohort] = None
                else:
                    rz = proj.quantile_to_fit_z(R_mat[[r_pos[s] for s in sids]], within_cohort_center=False)
                    gids = np.full(len(sids), 1960 + len(geo_cache), dtype=np.int64)
                    f0_sc = np.zeros((len(sids), len(ds.scored_site_keys)), dtype=np.float32)
                    f0_sc[:, sc_idx_for_valid] = F_mat[:, axis33_valid_cols]
                    pri_c, dp_c = proj.build_priors_and_dp(rz, gids)
                    out_ens = predict_ensemble_ablated(p22_seeds, ds, rz, pri_c, dp_c, f0_sc, gids, ablation="full")
                    d33 = np.zeros((len(sids), 33101), dtype=np.float32)
                    d33[:, axis33_valid_cols] = out_ens["D"][:, sc_idx_for_valid]
                    geo_cache[cohort] = {
                        "pos": {s: i for i, s in enumerate(sids)},
                        "rz": rz,
                        "d33": d33,
                        "kdir": out_ens["E"],
                        "ppath": out_ens["P_pathway"],
                        "f33": F_mat,
                    }
        gc = geo_cache[cohort]
        if gc is None:
            continue
        ti = [gc["pos"][s.strip()] for s in str(row["treated_ids"]).split(";") if s.strip() in gc["pos"]]
        ci = [gc["pos"][s.strip()] for s in str(row["control_ids"]).split(";") if s.strip() in gc["pos"]]
        t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_geo] or [k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_geo]
        if not ti or not ci or not t_strict:
            continue
        shared_comp = set()
        for tk in t_strict:
            for c_sub in kin_to_col33[tk]:
                shared_comp.update(col33_to_kins[int(c_sub)])
        shared_comp -= set(t_strict)
        if not shared_comp:
            continue

        dz_ksea = -s4b_mod.ksea_matrix((gc["d33"][ti].mean(0) - gc["d33"][ci].mean(0))[None, :], kin_to_col33, kins_geo)[0]
        dz_f0 = -s4b_mod.ksea_matrix((gc["f33"][ti].mean(0) - gc["f33"][ci].mean(0))[None, :], kin_to_col33, kins_geo)[0]
        dk_direct = -(gc["kdir"][ti].mean(0) - gc["kdir"][ci].mean(0))
        de_tr = -(gc["ppath"][ti].mean(0) - gc["ppath"][ci].mean(0))
        dr_rna = -(gc["rz"][ti].mean(0) - gc["rz"][ci].mean(0))

        geo_events.append({
            "cid": str(row["contrast_id"]),
            "pos_kins": t_strict,
            "comp_kins": sorted(shared_comp),
            "ksea_v2": {kins_geo[i]: float(dz_ksea[i]) for i in range(len(kins_geo))},
            "ksea_f0": {kins_geo[i]: float(dz_f0[i]) for i in range(len(kins_geo))},
            "kdir": {kn: float(dk_direct[enz_idx_map[kn.upper()]]) for kn in kins_geo if kn.upper() in enz_idx_map},
            "ppath": {kn: float(de_tr[enz_idx_map[kn.upper()]]) for kn in kins_geo if kn.upper() in enz_idx_map},
            "kinase_mrna": {kn: float(dr_rna[rna_gene_idx[kn.upper()]]) for kn in kins_geo if kn.upper() in rna_gene_idx},
            "static_seq": {kn: 0.0 for kn in kins_geo},
        })

    for arm_g in ("static_seq", "kinase_mrna", "ksea_f0", "ksea_v2", "ppath", "kdir"):
        wins_g, tot_g = 0.0, 0
        tri_w, tri_sw, tri_tot = 0.0, 0, 0
        for ev in geo_events:
            sc_map = ev[arm_g]
            for kp in ev["pos_kins"]:
                if kp not in sc_map or not math.isfinite(sc_map[kp]):
                    continue
                for kn in ev["comp_kins"]:
                    if kn not in sc_map or not math.isfinite(sc_map[kn]):
                        continue
                    tot_g += 1
                    wins_g += 1.0 if sc_map[kp] > sc_map[kn] else (0.5 if sc_map[kp] == sc_map[kn] else 0.0)
        for i1 in range(len(geo_events)):
            for i2 in range(i1 + 1, len(geo_events)):
                ev1, ev2 = geo_events[i1], geo_events[i2]
                for k1 in ev1["pos_kins"]:
                    if k1 not in ev2["comp_kins"]:
                        continue
                    for k2 in ev2["pos_kins"]:
                        if k2 not in ev1["comp_kins"] or k1 == k2:
                            continue
                        m1, m2 = ev1[arm_g], ev2[arm_g]
                        if k1 in m1 and k2 in m1 and k1 in m2 and k2 in m2:
                            s11, s12, s21, s22 = m1[k1], m1[k2], m2[k1], m2[k2]
                            if all(math.isfinite(v) for v in (s11, s12, s21, s22)):
                                tri_tot += 1
                                w1 = 1.0 if s11 > s12 else (0.5 if s11 == s12 else 0.0)
                                w2 = 1.0 if s22 > s21 else (0.5 if s22 == s21 else 0.0)
                                tri_w += 0.5 * (w1 + w2)
                                if (s11 > s12) and (s22 > s21):
                                    tri_sw += 1
        handoff_rows.append({
            "benchmark": "GEO_85_Inhibitor_Contrasts_PureRNA",
            "substrate_scope": "Shared_Substrate_CoKinase_Competitors",
            "arm": arm_g,
            "n_within_site_competitor_pairs": tot_g,
            "within_site_driver_auroc": round(wins_g / max(tot_g, 1), 4),
            "n_symmetric_handoff_triads": tri_tot,
            "triad_pairwise_accuracy": round(tri_w / max(tri_tot, 1), 4),
            "triad_bidirectional_switch_rate": round(tri_sw / max(tri_tot, 1), 4),
        })

    df_ho_all = pd.DataFrame(handoff_rows)
    df_ho = df_ho_all[df_ho_all["arm"] != "v2_drug_head"].copy()
    df_ho_supp = df_ho_all[df_ho_all["arm"] == "v2_drug_head"].copy()
    df_ho_supp.insert(0, "task_category", "Known-target virtual dosing: downstream phosphorylation shift")
    df_ex = pd.DataFrame(exemplar_rows).sort_values("v2_r64_margin_e1", ascending=False) if exemplar_rows else pd.DataFrame()
    df_ho.to_csv(out_dir / "KINASE_HANDOFF_SHARED_SUBSTRATES.tsv", sep="\t", index=False)
    df_ho_supp.to_csv(out_dir / "SUPP_VIRTUAL_DOSING_SHARED_SUBSTRATES.tsv", sep="\t", index=False)
    df_ex.to_csv(out_dir / "KINASE_HANDOFF_EXEMPLARS.tsv", sep="\t", index=False)
    return df_ho, df_ex


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_FROZEN_BUNDLE)
    ap.add_argument("--out-dir", type=Path, default=WS / "experiments/bulk/scp2000_release/v2_context_and_species_paper_20261128/results")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ds = C.load_curriculum_dataset(
        WS,
        C.CurriculumConfig(
            esm2_layer="L22",
            use_emb_within=True,
            vicreg_cov_mode="ema",
            enable_acute_priors=True,
            enable_lineage_film=True,
            enable_prot_stoich_split=True,
            prot_fnew_only=True,
            ptm_batch_size=0,
            multidomain_mode="none",
            enable_phase21_full_data=False,
        ),
    )
    print(f"[M12] ds loaded in {time.time()-t0:.1f}s", flush=True)
    proj = G4.ExternalPriorProjector(WS, ds)
    print(f"[M12] proj loaded in {time.time()-t0:.1f}s", flush=True)
    bundle, p22_seeds = load_frozen_v2_bundle(args.bundle, ds, dev, ws=WS, require_production=False)

    ref_s0 = predict_unified_seed(
        p22_seeds[0], ds, ds.dev_rna[:16], ds.dev_priors[:16], ds.dev_delta_protein[:16], ds.dev_F0[:16], ds.dev_group_ids[:16],
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
    )
    abl_s0 = predict_ensemble_ablated(
        [p22_seeds[0]], ds, ds.dev_rna[:16], ds.dev_priors[:16], ds.dev_delta_protein[:16], ds.dev_F0[:16], ds.dev_group_ids[:16],
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
    )
    max_diff_y = float(np.max(np.abs(ref_s0["Y"] - abl_s0["Y"])))
    max_diff_e = float(np.max(np.abs(ref_s0["E"] - abl_s0["E"])))
    print(f"[ParityCheck] full vs predict_unified_seed max_abs_diff Y={max_diff_y:.2e}, E={max_diff_e:.2e}", flush=True)
    assert max_diff_y < 1e-4 and max_diff_e < 1e-4, f"Parity mismatch: Y={max_diff_y}, E={max_diff_e}"

    arms = ["full", "freeze_cond_prog", "freeze_cond_and_film", "freeze_to_steady_static_only", "freeze_all_context"]
    ablation_rows: List[Dict[str, Any]] = []
    ag2_rows: List[Dict[str, Any]] = []

    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
    val_pri, val_dp, val_gids = build_cptac_split_priors_dp_gids(WS, ds, proj, val_rna, val_st)
    val_f0 = np.load(bl_root / "eval/val_F.npy").astype(np.float32)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_m = np.isfinite(val_y_raw)

    b2 = ds.b2_in_scored
    tiers_b2 = np.asarray(ds.b2_tiers, dtype=str)

    for split_name, r_ev, p_ev, dp_ev, f0_ev, g_ev, y_ev, m_ev, st_ev in [
        ("CPTAC_VAL_793", val_rna, val_pri, val_dp, val_f0, val_gids, np.where(val_m, val_y_raw, np.nan), val_m, val_st),
        ("CPTAC_DEV_475", ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids, np.where(ds.dev_mask, ds.dev_ptm, np.nan), ds.dev_mask, ds.dev_studies),
    ]:
        preds_sp = {
            a: predict_ensemble_ablated(
                p22_seeds, ds, r_ev, p_ev, dp_ev, f0_ev, g_ev,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation=a,
            )
            for a in arms
        }
        yt_b2 = y_ev[:, b2].astype(np.float64)
        f0_b2 = f0_ev[:, b2].astype(np.float64)
        yd_b2 = yt_b2 - f0_b2
        r_y_f0 = _per_site_pcc_vec(yt_b2, f0_b2, min_obs=20)
        eval_ok = np.isfinite(r_y_f0)
        p_cnt = pd.Series(ds.b2_parents[eval_ok]).value_counts()
        in_multi = np.array([p in set(p_cnt[p_cnt >= 2].index) for p in ds.b2_parents], dtype=bool) & eval_ok
        anti_mask = in_multi & (r_y_f0 < 0.0)
        dec_mask = in_multi & (np.abs(r_y_f0) < 0.15)

        vec_cache: Dict[str, Dict[str, Tuple[np.ndarray, str]]] = {}
        for a in arms:
            yb = preds_sp[a]["Y"][:, b2].astype(np.float64)
            db = (yb - f0_b2).astype(np.float64)
            d_mod = preds_sp[a]["D"][:, b2].astype(np.float64)
            u_s0 = _uncentered_4vecs(np.where(m_ev[:, b2][:, tiers_b2 == "S0"], yt_b2[:, tiers_b2 == "S0"], 0.0), yb[:, tiers_b2 == "S0"], m_ev[:, b2][:, tiers_b2 == "S0"])
            r_dyn_all = _per_site_pcc_vec(yd_b2, d_mod, min_obs=20)
            vec_cache[a] = {
                "S0_Total_Site_PCC": (_per_site_pcc_vec(yt_b2[:, tiers_b2 == "S0"], yb[:, tiers_b2 == "S0"], min_obs=20), "mean"),
                "S0_ProteinNormalized_Site_PCC": (_per_site_pcc_vec(yd_b2[:, tiers_b2 == "S0"], db[:, tiers_b2 == "S0"], min_obs=20), "mean"),
                "S1_UnseenSite_ProteinNormalized_Site_PCC": (_per_site_pcc_vec(yd_b2[:, tiers_b2 == "S1"], db[:, tiers_b2 == "S1"], min_obs=20), "mean"),
                "S2_UnseenParent_ProteinNormalized_Site_PCC": (_per_site_pcc_vec(yd_b2[:, tiers_b2 == "S2"], db[:, tiers_b2 == "S2"], min_obs=8), "mean"),
                "S0_Uncentered_Patient_Pearson_Med": (u_s0["patient_pearson"], "median"),
                "IntraProtein_AntiPhase_Switch_Site_PCC": (r_dyn_all[anti_mask], "mean"),
                "IntraProtein_Decoupled_Switch_Site_PCC": (r_dyn_all[dec_mask], "mean"),
            }

        for m_name, (_, st_kind) in vec_cache["full"].items():
            vf = vec_cache["full"][m_name][0]
            for a in arms:
                va = vec_cache[a][m_name][0]
                pt_f, pt_a, diff, lo, hi = _boot_diff_ci(vf, va, stat=st_kind)
                ablation_rows.append({
                    "dataset": split_name,
                    "metric": m_name,
                    "arm": a,
                    "n_units": int(np.isfinite(va).sum()),
                    "value": round(pt_a, 4) if math.isfinite(pt_a) else float("nan"),
                    "full_minus_arm": round(diff, 4) if math.isfinite(diff) else 0.0,
                    "ci95_lo": round(lo, 4) if math.isfinite(lo) else 0.0,
                    "ci95_hi": round(hi, 4) if math.isfinite(hi) else 0.0,
                })

        if split_name == "CPTAC_VAL_793":
            state_labels = np.full(len(r_ev), "", dtype="<U64")
            for st_u in sorted(np.unique(st_ev)):
                idx_st = np.flatnonzero(st_ev == st_u)
                if len(idx_st) >= 32:
                    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(r_ev[idx_st, :500])
                    for loc_i, r_i in enumerate(idx_st):
                        state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
                elif len(idx_st) >= 16:
                    km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(r_ev[idx_st, :500])
                    for loc_i, r_i in enumerate(idx_st):
                        state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
            u_states = [s for s in sorted(np.unique(state_labels)) if s and int((state_labels == s).sum()) >= 6]
            s0_cols_b2 = b2[tiers_b2 == "S0"]
            Y_st_tot = np.full((len(u_states), len(s0_cols_b2)), np.nan, dtype=np.float64)
            Y_st_dyn = np.full((len(u_states), len(s0_cols_b2)), np.nan, dtype=np.float64)
            F0_st = np.full((len(u_states), len(s0_cols_b2)), np.nan, dtype=np.float64)
            P_st_tot = {a: np.full((len(u_states), len(s0_cols_b2)), np.nan, dtype=np.float64) for a in arms}
            P_st_dyn = {a: np.full((len(u_states), len(s0_cols_b2)), np.nan, dtype=np.float64) for a in arms}

            for ti, st_lbl in enumerate(u_states):
                sel = state_labels == st_lbl
                obs_cnt = m_ev[sel][:, s0_cols_b2].sum(axis=0)
                ok_c = obs_cnt >= 4
                with np.errstate(all="ignore"):
                    Y_st_tot[ti, ok_c] = np.nanmean(y_ev[sel][:, s0_cols_b2][:, ok_c], axis=0)
                    F0_st[ti, ok_c] = np.nanmean(f0_ev[sel][:, s0_cols_b2][:, ok_c], axis=0)
                    Y_st_dyn[ti, ok_c] = Y_st_tot[ti, ok_c] - F0_st[ti, ok_c]
                    for a in arms:
                        P_st_tot[a][ti, ok_c] = np.nanmean(preds_sp[a]["Y"][sel][:, s0_cols_b2][:, ok_c], axis=0)
                        P_st_dyn[a][ti, ok_c] = P_st_tot[a][ti, ok_c] - F0_st[ti, ok_c]

            zero_st = np.zeros_like(Y_st_tot)
            for layer_lbl, Y_mat, arm_mats in [
                ("Total_Phosphorylation", Y_st_tot, {"static_sequence_only": zero_st, "parent_abundance_F0": F0_st, **{a: P_st_tot[a] for a in arms if a != "freeze_all_context"}}),
                ("Protein_Normalized_Phosphorylation", Y_st_dyn, {"static_sequence_only": zero_st, "parent_abundance_F0": zero_st, **{a: P_st_dyn[a] for a in arms if a != "freeze_all_context"}}),
            ]:
                for a_lbl, P_mat in arm_mats.items():
                    res_ag = compute_ag2_lfc_metrics(Y_mat, P_mat, min_conds_per_site=10, min_sites_per_cond=100)
                    ag2_rows.append({"dataset": f"CPTAC_VAL_793_TranscriptomicStates (T={len(u_states)})", "readout_layer": layer_lbl, "arm": a_lbl, **res_ag})

    print(f"[M12] CPTAC VAL/DEV done in {time.time()-t0:.1f}s", flush=True)
    cl_panels = _load_held45_cellline_panels(WS, ds, proj)
    h45_site_r_sto: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
    h45_site_r_tot: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
    for pan in cl_panels:
        preds_cl = {
            a: predict_ensemble_ablated(
                p22_seeds, ds, pan["rz"], pan["pri"], pan["dp"], pan["f0_33k"], pan["gids"],
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation=a,
            )
            for a in arms
        }
        sc_c = pan["sc_cols"]
        Yc = pan["Y_centered"]
        Ys = pan["Y_stoich"]
        f0_c = pan["f0_33k"][:, sc_c].astype(np.float64)
        min_l = max(4, min(8, len(pan["lines"]) // 2))

        if pan["subset"] == "HELD45_Only":
            for a in arms:
                yp = preds_cl[a]["Y"][:, sc_c].astype(np.float64)
                dp_m = preds_cl[a]["D"][:, sc_c].astype(np.float64)
                h45_site_r_tot[a].append(_per_site_pcc_vec(Yc, yp, min_obs=min_l))
                h45_site_r_sto[a].append(_per_site_pcc_vec(Ys, dp_m, min_obs=min_l))

        if (pan["panel"] == "nsmb33" and pan["subset"] == "All_Lines") or (pan["panel"] in ("frejno2020", "nsmb33") and pan["subset"] == "HELD45_Only" and len(pan["lines"]) >= 8):
            ds_tag = f"CellLine_{pan['panel']}_{pan['subset']} (T={len(pan['lines'])})"
            zero_cl = np.zeros_like(Yc)
            for layer_lbl, Y_m, arm_mats in [
                ("Total_Phosphorylation", Yc, {"static_sequence_only": zero_cl, "parent_abundance_F0": f0_c, **{a: preds_cl[a]["Y"][:, sc_c].astype(np.float64) for a in ("freeze_to_steady_static_only", "freeze_cond_and_film", "freeze_cond_prog", "full")}}),
                ("Measured_Stoichiometry_Normalized", Ys, {"static_sequence_only": zero_cl, "parent_abundance_F0": zero_cl, **{a: preds_cl[a]["D"][:, sc_c].astype(np.float64) for a in ("freeze_to_steady_static_only", "freeze_cond_and_film", "freeze_cond_prog", "full")}}),
            ]:
                for a_lbl, P_m in arm_mats.items():
                    res_ag = compute_ag2_lfc_metrics(Y_m, P_m, min_conds_per_site=min_l, min_sites_per_cond=50)
                    ag2_rows.append({"dataset": ds_tag, "readout_layer": layer_lbl, "arm": a_lbl, **res_ag})

    if h45_site_r_tot["full"]:
        for m_lbl, d_dict in [
            ("HELD45_Total_Centered_Site_PCC_Med", h45_site_r_tot),
            ("HELD45_Measured_Stoichiometry_Site_PCC_Med", h45_site_r_sto),
        ]:
            vf = np.concatenate(d_dict["full"])
            for a in arms:
                va = np.concatenate(d_dict[a])
                pt_f, pt_a, diff, lo, hi = _boot_diff_ci(vf, va, stat="median")
                ablation_rows.append({
                    "dataset": "HELD45_Unseen_CellLines (5 MS Panels)",
                    "metric": m_lbl,
                    "arm": a,
                    "n_units": int(np.isfinite(va).sum()),
                    "value": round(pt_a, 4),
                    "full_minus_arm": round(diff, 4),
                    "ci95_lo": round(lo, 4),
                    "ci95_hi": round(hi, 4),
                })

    print(f"[M12] CellLine HELD45/nsmb33 done in {time.time()-t0:.1f}s", flush=True)
    from shared_program.phase21_upgrades import resolve_frozen_release_metacell_holdout_npz
    mc_p = resolve_frozen_release_metacell_holdout_npz(WS)
    cd4_p = WS / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz"
    q_p = WS / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/QURIE_SITEFILM_NATIVE.tsv"
    if mc_p.is_file() and cd4_p.is_file() and q_p.is_file():
        mc_in = np.load(mc_p, allow_pickle=False)
        cd4_tr = np.load(cd4_p, allow_pickle=False)
        q_df = pd.read_csv(q_p, sep="\t")
        mc_z = mc_in["z"].astype(np.float32)
        mc_f0 = np.nan_to_num(mc_in["F"].astype(np.float32), nan=0.0)
        mc_ids = list(mc_in["sample_ids"].astype(str))
        mc_gid = np.array([1980 if str(s).startswith("cd4:") else 1981 for s in mc_ids], dtype=np.int64)
        mc_pri, mc_dp = proj.build_priors_and_dp(mc_z, mc_gid)

        keys_idx = pd.Index(mc_in["scored_site_keys"].astype(str))
        cc = keys_idx.get_indexer(cd4_tr["site_keys"].astype(str))
        t_cd4 = cd4_tr["truth"][0].astype(np.float64)
        pairs = [(mc_ids.index(f"cd4:{p}:control"), mc_ids.index(f"cd4:{p}:activated")) for p in ("DIG", "LLL")]
        epi = {"p-S6": ("P62753:S235", "P62753:S236"), "p-p38": ("Q16539:T180", "Q16539:Y182")}

        cd4_preds = {}
        for a in arms:
            out_m = predict_ensemble_ablated(p22_seeds, ds, mc_z, mc_pri, mc_dp, mc_f0, mc_gid, ablation=a)
            d_m = out_m["D"].astype(np.float64)
            v_cd4 = np.mean([d_m[b_i, cc] - d_m[a_i, cc] for a_i, b_i in pairs], axis=0)
            if a == "freeze_all_context":
                v_cd4 = np.mean([mc_f0[b_i, cc] - mc_f0[a_i, cc] for a_i, b_i in pairs], axis=0).astype(np.float64)
            cd4_preds[a] = (v_cd4, d_m)

        mok_c = np.isfinite(t_cd4) & (cc >= 0)
        tv = t_cd4[mok_c]
        rng_c = np.random.default_rng(42)
        draws_c = rng_c.integers(0, len(tv), size=(1000, len(tv)))
        pf_v = cd4_preds["full"][0][mok_c]
        r_full = float(np.corrcoef(tv, pf_v)[0, 1])

        for a in arms:
            pa_v, d_m = cd4_preds[a][0][mok_c], cd4_preds[a][1]
            r_a = float(np.corrcoef(tv, pa_v)[0, 1]) if np.std(pa_v) > 1e-8 else 0.0
            bs_diff = []
            for ii in draws_c:
                rf_i = float(np.corrcoef(tv[ii], pf_v[ii])[0, 1]) if np.std(pf_v[ii]) > 1e-8 else 0.0
                ra_i = float(np.corrcoef(tv[ii], pa_v[ii])[0, 1]) if np.std(pa_v[ii]) > 1e-8 else 0.0
                bs_diff.append(rf_i - ra_i)
            ablation_rows.append({
                "dataset": "SingleCell_CD4_Metacell_Activation (138 Sites)",
                "metric": "TCR_Activation_ProteinNormalized_PCC",
                "arm": a,
                "n_units": int(len(tv)),
                "value": round(r_a, 4),
                "full_minus_arm": round(r_full - r_a, 4),
                "ci95_lo": round(float(np.percentile(bs_diff, 2.5)), 4),
                "ci95_hi": round(float(np.percentile(bs_diff, 97.5)), 4),
            })

            sg = []
            for rd in q_df.itertuples(index=False):
                a_i, b_i = [mc_ids.index("qurie:" + k) for k in rd.condition.split(" → ")]
                cols_e = keys_idx.get_indexer(epi[rd.epitope])
                mat_q = mc_f0 if a == "freeze_all_context" else d_m
                pv_q = float(np.nanmean(mat_q[b_i, cols_e] - mat_q[a_i, cols_e]))
                sg.append(1.0 if np.sign(pv_q) == np.sign(rd.truth) else 0.0)
            ablation_rows.append({
                "dataset": "SingleCell_QuRIE_BCell_Stimulation (6 Contrasts)",
                "metric": "Contrast_Direction_Accuracy",
                "arm": a,
                "n_units": len(sg),
                "value": round(float(np.mean(sg)), 4),
                "full_minus_arm": 0.0,
                "ci95_lo": 0.0,
                "ci95_hi": 0.0,
            })

            Y_cd4_2 = np.vstack([-0.5 * tv, 0.5 * tv])
            P_cd4_2 = np.zeros_like(Y_cd4_2) if a == "freeze_all_context" else np.vstack([-0.5 * pa_v, 0.5 * pa_v])
            if a == "freeze_all_context":
                ag2_rows.append({"dataset": "SingleCell_CD4_TCR_Activation (T=2, 138 Sites)", "readout_layer": "Protein_Normalized_Phosphorylation", "arm": "static_sequence_only", **compute_ag2_lfc_metrics(Y_cd4_2, np.zeros_like(Y_cd4_2), min_conds_per_site=2, min_sites_per_cond=30)})
                P_f0_2 = np.vstack([-0.5 * pa_v, 0.5 * pa_v])
                ag2_rows.append({"dataset": "SingleCell_CD4_TCR_Activation (T=2, 138 Sites)", "readout_layer": "Total_Phosphorylation_F0_Baseline", "arm": "parent_abundance_F0", **compute_ag2_lfc_metrics(Y_cd4_2, P_f0_2, min_conds_per_site=2, min_sites_per_cond=30)})
            else:
                ag2_rows.append({"dataset": "SingleCell_CD4_TCR_Activation (T=2, 138 Sites)", "readout_layer": "Protein_Normalized_Phosphorylation", "arm": a, **compute_ag2_lfc_metrics(Y_cd4_2, P_cd4_2, min_conds_per_site=2, min_sites_per_cond=30)})

    q_full_val = next((r["value"] for r in ablation_rows if r["dataset"].startswith("SingleCell_QuRIE") and r["arm"] == "full"), 0.0)
    for r in ablation_rows:
        if r["dataset"].startswith("SingleCell_QuRIE"):
            r["full_minus_arm"] = round(q_full_val - r["value"], 4)

    print(f"[M12] SingleCell CD4/QuRIE done in {time.time()-t0:.1f}s", flush=True)
    s4b_mod = G4._load_mod("_s4b_ab", G4.AGY_STEP4B)
    s4d_mod = G4._load_mod("_s4d_ab", G4.AGY_STEP4D)
    s3_mod = G4._load_mod("_s3_ab", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    enzyme_names = list(bundle["enzyme_names_422"])
    enz_idx_map = build_official_hgnc_to_enzyme_index(WS, enzyme_names)

    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)
    kins = sorted([k for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_to_col33 = {k: np.asarray([c for c in maps["kin_edges"][k] if c < 33101], dtype=np.int32) for k in kins}
    kin_idx_map = {k: j for j, k in enumerate(kins)}

    cur = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))
    geo_c: Dict[str, Any] = {}
    geo_rk_ksea: Dict[str, List[float]] = {a: [] for a in arms}
    geo_dn_ksea: Dict[str, List[float]] = {a: [] for a in arms}
    geo_rk_etr: Dict[str, List[float]] = {a: [] for a in arms}
    geo_dn_etr: Dict[str, List[float]] = {a: [] for a in arms}

    for _, row in cur.iterrows():
        cohort = str(row["cohort"])
        cls = str(row["cls"])
        if cohort not in geo_c:
            hp = h5_by_cohort.get(cohort)
            rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort}.h5"
            if not hp or not Path(hp).exists() or not rna_p.exists():
                geo_c[cohort] = None
            else:
                with h5py.File(hp, "r") as f:
                    sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
                    F_mat = f["F"][:, :33101].astype(np.float32)
                with h5py.File(rna_p, "r") as rf:
                    rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
                    R_mat = rf["rna_reference_quantile"][:].astype(np.float32)
                r_pos = {s: i for i, s in enumerate(rsids)}
                if not all(s in r_pos for s in sids):
                    geo_c[cohort] = None
                else:
                    rz = proj.quantile_to_fit_z(R_mat[[r_pos[s] for s in sids]], within_cohort_center=False)
                    gids = np.full(len(sids), 1960 + len(geo_c), dtype=np.int64)
                    f0_sc = np.zeros((len(sids), len(ds.scored_site_keys)), dtype=np.float32)
                    f0_sc[:, sc_idx_for_valid] = F_mat[:, axis33_valid_cols]
                    pri_c, dp_c = proj.build_priors_and_dp(rz, gids)
                    arm_outs = {}
                    for a in arms:
                        o_a = predict_ensemble_ablated(p22_seeds, ds, rz, pri_c, dp_c, f0_sc, gids, ablation=a)
                        d33 = F_mat if a == "freeze_all_context" else np.zeros((len(sids), 33101), dtype=np.float32)
                        if a != "freeze_all_context":
                            d33[:, axis33_valid_cols] = o_a["D"][:, sc_idx_for_valid]
                        arm_outs[a] = (d33, o_a["P_pathway"])
                    geo_c[cohort] = {"pos": {s: i for i, s in enumerate(sids)}, "arms": arm_outs}
        gc = geo_c[cohort]
        if gc is None:
            continue
        ti = [gc["pos"][s.strip()] for s in str(row["treated_ids"]).split(";") if s.strip() in gc["pos"]]
        ci = [gc["pos"][s.strip()] for s in str(row["control_ids"]).split(";") if s.strip() in gc["pos"]]
        t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_map] or [k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_map]
        if not ti or not ci or not t_strict:
            continue
        t_idx = [kin_idx_map[k] for k in t_strict]
        t_enz = [enz_idx_map[k.upper()] for k in (s4b_mod.STRICT_TARGETS.get(cls, []) or s4b_mod.TARGETS.get(cls, [])) if k.upper() in enz_idx_map]
        for a in arms:
            d33_a, etr_a = gc["arms"][a]
            diff_d = d33_a[ti].mean(0) - d33_a[ci].mean(0)
            dz = s4b_mod.ksea_matrix(diff_d[None, :], kin_to_col33, kins)[0]
            rk = float(np.mean((stats.rankdata(dz) / len(dz))[t_idx])) if np.std(dz) > 1e-8 else 0.50
            dn = float(np.mean(dz[t_idx]) < 0.0) if np.std(dz) > 1e-8 else 0.0
            geo_rk_ksea[a].append(rk)
            geo_dn_ksea[a].append(dn)
            if t_enz:
                de_tr = etr_a[ti].mean(0) - etr_a[ci].mean(0)
                rk_e = float(np.mean((stats.rankdata(de_tr) / len(de_tr))[t_enz])) if np.std(de_tr) > 1e-8 else 0.50
                dn_e = float(np.mean(de_tr[t_enz]) < 0.0) if np.std(de_tr) > 1e-8 else 0.0
                geo_rk_etr[a].append(rk_e)
                geo_dn_etr[a].append(dn_e)

    for m_lbl, dct, st_k in [
        ("KSEA_Target_Rank_Percentile_Med (Lower=Better)", geo_rk_ksea, "median"),
        ("KSEA_Target_Downregulation_Frac", geo_dn_ksea, "mean"),
        ("PredKinase_NoSelfRNA_Rank_Percentile_Med (Lower=Better)", geo_rk_etr, "median"),
        ("PredKinase_NoSelfRNA_Downregulation_Frac", geo_dn_etr, "mean"),
    ]:
        vf = np.asarray(dct["full"], dtype=np.float64)
        for a in arms:
            va = np.asarray(dct[a], dtype=np.float64)
            pt_f, pt_a, diff, lo, hi = _boot_diff_ci(vf, va, stat=st_k)
            ablation_rows.append({
                "dataset": "GEO_85_Acute_Kinase_Inhibitors (RNA-Only)",
                "metric": m_lbl,
                "arm": a,
                "n_units": len(va),
                "value": round(pt_a, 4),
                "full_minus_arm": round(diff, 4),
                "ci95_lo": round(lo, 4),
                "ci95_hi": round(hi, 4),
            })

    print(f"[M12] GEO 85 done in {time.time()-t0:.1f}s", flush=True)
    mpp = G4._load_mod("_mpp_m12", G4.MPP_BENCH)
    agy = mpp.load_agy()
    maps_m = agy.build_site_and_kinase_maps()
    n_axis = len(maps_m["site_keys"])
    acc2gene = maps_m["acc2gene"]
    axis_gene = np.array([str(x) for x in maps_m["axes"]["parent_symbol"]], dtype=object)
    gene_of_col = {int(c): gname for c, gname in zip(maps_m["axes"]["cols"], axis_gene)}
    con = sqlite3.connect(f"file:{mpp.DB}?mode=ro", uri=True)
    osi_map = defaultdict(list)
    for mid, fi, acc, res, pos in con.execute(
        "select matrix_id, feature_index, canonical_accession, residue, canonical_position from omics_site_identity "
        "where canonical_accession is not null and residue is not null and canonical_position is not null"
    ):
        osi_map[mid].append((int(fi), f"{acc}:{res}{int(pos)}"))
    phos_mid = {pid: mid for mid, pid in con.execute("select matrix_id, product_id from omics_matrix where assay_type='ms_phosphoproteome'")}
    idx_map_m = {r["cohort_id"]: r for r in csv.DictReader(open(mpp.INDEX), delimiter="\t")}
    man_df = pd.read_csv(WS / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/ATLAS_BULK_MANIFEST.tsv", sep="\t")
    expr_by_cid = dict(zip(man_df["cohort_id"], man_df["expression_path"]))
    packed_mod = G4._load_mod("_packed_m12", WS / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/run_atlas_batch_packed.py")
    _, nat_set, _, _, _ = mpp.split_identities({}, args.out_dir)
    nat204_loose = {mpp.loose(k) for k in nat_set}
    tn_arms = ("freeze_to_steady_static_only", "freeze_cond_and_film", "freeze_cond_prog", "full")

    def _load_tn_organ(bst: str) -> Optional[Dict[str, Any]]:
        out_pair = {}
        for t_want, d_fn in [("tumor", lambda d: True), ("normal", lambda d: (d in nat_set) or (mpp.loose(d) in nat204_loose))]:
            cid = f"Paired.{bst}.{t_want}"
            if cid not in mpp.COHORTS or cid not in idx_map_m or cid not in expr_by_cid:
                return None
            study, phos, prot = mpp.COHORTS[cid]
            h5 = idx_map_m[cid]["h5_path"]
            protman, phosman = mpp.read_manifest(prot), mpp.read_manifest(phos)
            with h5py.File(h5, "r") as f:
                sids = [x.decode() for x in f["sample_ids"][:]]
            alias = {}
            for man in (protman, phosman):
                for s, r in man.items():
                    alias.setdefault(s, r)
                    if r["src"]:
                        alias.setdefault(r["src"], r)
            sub = cid.split(".")[-1] if cid.count(".") >= 2 else ""
            resolved, _ = mpp.resolve_pred(sids, alias, sub)
            kept = [(i, d, t_want) for i, d, t in resolved if ("normal" if t == "normal" else "tumor") == t_want and d_fn(d)]
            with h5py.File(mpp.PC / phos / "matrices" / f"{phos}.native.h5", "r") as f:
                ps_s = [x.decode() for x in f["sample_id"][:]]
            rowmap = defaultdict(list)
            for j, s in enumerate(ps_s):
                r = phosman.get(s)
                if r and r["donor"]:
                    rowmap[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(j)
            with h5py.File(mpp.PC / prot / "matrices" / f"{prot}.native.h5", "r") as f:
                qs_s = [x.decode() for x in f["sample_id"][:]]
            protmap = defaultdict(list)
            for j, s in enumerate(qs_s):
                r = protman.get(s)
                if r and r["donor"]:
                    protmap[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(j)
            trip, seen = [], set()
            for i, d, tn in kept:
                pr, ph = protmap.get((d, tn)), rowmap.get((d, tn))
                if pr and ph and d not in seen:
                    seen.add(d)
                    trip.append((i, d, ph, pr))
            if len(trip) < 6:
                return None
            PRv, ptid, _ = mpp.native_rows(prot, "protein", [x[3][0] for x in trip])
            prot_by_gene = defaultdict(list)
            for j, gname in enumerate(ptid):
                if gname:
                    prot_by_gene[gname].append(j)
            flat = sorted({j for x in trip for j in x[2]})
            V, tid, fid = mpp.native_rows(phos, "phosphosite", flat)
            pos_m = {j: n for n, j in enumerate(flat)}
            with np.errstate(all="ignore"):
                V = np.vstack([np.nanmean(V[[pos_m[j] for j in x[2]]], 0) for x in trip])
            f2col = agy.map_native_phospho_features(phos_mid.get(phos, ""), fid, tid, osi_map, maps_m["key_to_col"], maps_m["gene_site_to_col"])
            Pv, cols = mpp.to_axis(V, f2col, n_axis)
            rna_q_all, tpm_sids, _ = packed_mod.read_tpm_to_frozen_rna(Path(expr_by_cid[cid]), proj.vocab, proj.aliases, proj.src_knots, proj.dst_knots)
            tpm_pos = {s: idx_s for idx_s, s in enumerate(tpm_sids)}
            keep_m = np.array([sids[x[0]] in tpm_pos for x in trip], dtype=bool)
            trip = [x for x, km in zip(trip, keep_m) if km]
            PRv, Pv = PRv[keep_m], Pv[keep_m]
            with h5py.File(h5, "r") as f:
                pk = {x.decode(): n for n, x in enumerate(f["site_keys"][:])}
                prow = np.asarray([x[0] for x in trip])
                u = np.unique(prow)
                back = np.searchsorted(u, prow)
                f_v1 = f["F"][u, :][back]
                f0_33k = np.zeros((len(trip), len(ds.scored_site_keys)), dtype=np.float32)
                for sk_i, sk_str in enumerate(ds.scored_site_keys):
                    if sk_str in pk:
                        f0_33k[:, sk_i] = f_v1[:, pk[sk_str]]
            rz = proj.quantile_to_fit_z(rna_q_all[[tpm_pos[sids[x[0]]] for x in trip]], within_cohort_center=False)
            gids = np.full(len(trip), 900, dtype=np.int64)
            pri_e, dp_e = proj.build_priors_and_dp(rz, gids)
            arm_p = {a: predict_ensemble_ablated(p22_seeds, ds, rz, pri_e, dp_e, f0_33k, gids, ablation=a) for a in tn_arms}
            out_pair[t_want] = {"donors": [x[1] for x in trip], "Pv": Pv, "cols": cols, "PRv": PRv, "prot_by_gene": prot_by_gene, "f0_33k": f0_33k, "arm_p": arm_p}

        common_d = sorted(set(out_pair["tumor"]["donors"]) & set(out_pair["normal"]["donors"]))
        if len(common_d) < 6:
            return None
        dt_p = {d: i for i, d in enumerate(out_pair["tumor"]["donors"])}
        dn_p = {d: i for i, d in enumerate(out_pair["normal"]["donors"])}
        rt, rn = [dt_p[d] for d in common_d], [dn_p[d] for d in common_d]
        ct_map = {int(c): n for n, c in enumerate(out_pair["tumor"]["cols"])}
        cn_map = {int(c): n for n, c in enumerate(out_pair["normal"]["cols"])}
        common_cols = [c for c in out_pair["tumor"]["cols"] if int(c) in cn_map and maps_m["site_keys"][int(c)] in scored_lookup]
        valid_items = []
        for c in common_cols:
            sk = maps_m["site_keys"][int(c)]
            gn = gene_of_col.get(int(c)) or acc2gene.get(sk.split(":")[0], "")
            if gn in out_pair["tumor"]["prot_by_gene"] and gn in out_pair["normal"]["prot_by_gene"]:
                valid_items.append((int(c), sk, gn, scored_lookup[sk]))
        if len(valid_items) < 80:
            return None

        dY_mean = np.full(len(valid_items), np.nan)
        dSto_mean = np.full(len(valid_items), np.nan)
        dF0_mean = np.full(len(valid_items), np.nan)
        dPred_Y = {a: np.full(len(valid_items), np.nan) for a in tn_arms}
        dPred_D = {a: np.full(len(valid_items), np.nan) for a in tn_arms}

        for j_out, (ccol, sk, gn, sc_j) in enumerate(valid_items):
            pt = out_pair["tumor"]["Pv"][rt, ct_map[ccol]].astype(np.float64)
            pn = out_pair["normal"]["Pv"][rn, cn_map[ccol]].astype(np.float64)
            prt = np.nanmean(out_pair["tumor"]["PRv"][rt][:, out_pair["tumor"]["prot_by_gene"][gn]], axis=1).astype(np.float64)
            prn = np.nanmean(out_pair["normal"]["PRv"][rn][:, out_pair["normal"]["prot_by_gene"][gn]], axis=1).astype(np.float64)
            ok = np.isfinite(pt) & np.isfinite(pn) & np.isfinite(prt) & np.isfinite(prn)
            if int(ok.sum()) >= 6:
                dY_mean[j_out] = float(np.mean(pt[ok] - pn[ok]))
                dSto_mean[j_out] = float(np.mean((pt[ok] - prt[ok]) - (pn[ok] - prn[ok])))
                dF0_mean[j_out] = float(np.mean(out_pair["tumor"]["f0_33k"][rt, sc_j][ok] - out_pair["normal"]["f0_33k"][rn, sc_j][ok]))
                for a in tn_arms:
                    dPred_Y[a][j_out] = float(np.mean(out_pair["tumor"]["arm_p"][a]["Y"][rt, sc_j][ok] - out_pair["normal"]["arm_p"][a]["Y"][rn, sc_j][ok]))
                    dPred_D[a][j_out] = float(np.mean(out_pair["tumor"]["arm_p"][a]["D"][rt, sc_j][ok] - out_pair["normal"]["arm_p"][a]["D"][rn, sc_j][ok]))

        return {"study": bst, "n_pairs": len(common_d), "site_keys": [x[1] for x in valid_items], "dY": dY_mean, "dSto": dSto_mean, "dF0": dF0_mean, "dPred_Y": dPred_Y, "dPred_D": dPred_D}

    tn_organs = []
    for bst in ("uterus_dou2020", "pancreas_cao2021", "throat_huang2021", "kidney_clark2019", "lung_satpathy2021", "lung_gilette2020"):
        res_o = _load_tn_organ(bst)
        if res_o is not None:
            tn_organs.append(res_o)

    if tn_organs:
        all_sk_tn = sorted({sk for o in tn_organs for sk in o["site_keys"]})
        sk_to_col = {sk: i for i, sk in enumerate(all_sk_tn)}
        T_tn = 2 * len(tn_organs)
        Y_tn_tot = np.full((T_tn, len(all_sk_tn)), np.nan)
        Y_tn_sto = np.full((T_tn, len(all_sk_tn)), np.nan)
        F0_tn = np.full((T_tn, len(all_sk_tn)), np.nan)
        PY_tn = {a: np.full((T_tn, len(all_sk_tn)), np.nan) for a in tn_arms}
        PD_tn = {a: np.full((T_tn, len(all_sk_tn)), np.nan) for a in tn_arms}
        for oi, o in enumerate(tn_organs):
            cols_o = np.array([sk_to_col[sk] for sk in o["site_keys"]], dtype=np.int64)
            Y_tn_tot[2 * oi, cols_o] = 0.5 * o["dY"]
            Y_tn_tot[2 * oi + 1, cols_o] = -0.5 * o["dY"]
            Y_tn_sto[2 * oi, cols_o] = 0.5 * o["dSto"]
            Y_tn_sto[2 * oi + 1, cols_o] = -0.5 * o["dSto"]
            F0_tn[2 * oi, cols_o] = 0.5 * o["dF0"]
            F0_tn[2 * oi + 1, cols_o] = -0.5 * o["dF0"]
            for a in tn_arms:
                PY_tn[a][2 * oi, cols_o] = 0.5 * o["dPred_Y"][a]
                PY_tn[a][2 * oi + 1, cols_o] = -0.5 * o["dPred_Y"][a]
                PD_tn[a][2 * oi, cols_o] = 0.5 * o["dPred_D"][a]
                PD_tn[a][2 * oi + 1, cols_o] = -0.5 * o["dPred_D"][a]

        zero_tn = np.zeros_like(Y_tn_tot)
        for layer_lbl, Y_m, arm_mats in [
            ("Total_Phosphorylation_Tumor_vs_NAT", Y_tn_tot, {"static_sequence_only": zero_tn, "parent_abundance_F0": F0_tn, **PY_tn}),
            ("Measured_Stoichiometry_Tumor_vs_NAT", Y_tn_sto, {"static_sequence_only": zero_tn, "parent_abundance_F0": zero_tn, **PD_tn}),
        ]:
            for a_lbl, P_m in arm_mats.items():
                res_ag = compute_ag2_lfc_metrics(Y_m, P_m, min_conds_per_site=2, min_sites_per_cond=80)
                ag2_rows.append({"dataset": f"CPTAC_Paired_Tumor_vs_Normal_6Organs (T={T_tn})", "readout_layer": layer_lbl, "arm": a_lbl, **res_ag})

    df_abl = pd.DataFrame(ablation_rows)
    df_ag2 = pd.DataFrame(ag2_rows)
    df_abl.to_csv(args.out_dir / "ABLATION_CONTEXT_MODULATION.tsv", sep="\t", index=False)
    df_ag2.to_csv(args.out_dir / "AG2_LFC_VARIANCE_EXPLAINED.tsv", sep="\t", index=False)

    print(f"[M12] Paired Tumor-NAT done in {time.time()-t0:.1f}s", flush=True)
    df_ho, df_ex = run_part3_kinase_handoff(WS, bundle, p22_seeds, ds, proj, args.out_dir)

    print("\n=== PART 1: CONTEXT MODULATION ABLATION ===")
    print(df_abl.to_string(index=False))
    print("\n=== PART 2: ALPHAGENOME 2 CROSS-STATE LFC VARIANCE EXPLAINED ===")
    print(df_ag2.to_string(index=False))
    print("\n=== PART 3: KINASE HANDOFF ON SHARED SUBSTRATES ===")
    print(df_ho.to_string(index=False))
    if len(df_ex) > 0:
        print("\n=== TOP KINASE HANDOFF EXEMPLARS ===")
        print(df_ex.head(15).to_string(index=False))
    print(f"\n[M12] Completed in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
