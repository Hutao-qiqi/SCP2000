#!/usr/bin/env python3
"""Four-layer transcriptomic masking completion and zero-shot reconstruction benchmark on held-out CPTAC tumors.

When input genes are masked, the engine zeroes their standardized RNA values and
marks them unobserved in the protein teacher before recomputing complex,
holoenzyme, ligand-receptor, and transcription-factor priors. Comparing full
model predictions against k-nearest-neighbor baselines evaluates phosphosite
recovery under missing transcriptomic information without test-label leakage.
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
import gc
import hashlib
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
import shutil
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import joblib
import numpy as np
import pandas as pd
from scipy import sparse as sp
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = _scp2000_raw_cohorts_root()
for _p in (str((Path(__file__).resolve().parents[2] / "src")), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_program import curriculum as C
from shared_program.biological_prior import _complex_rna_features
from shared_program.phase22_post_backbone import assimilate_sentinel_sites, transform_neural_hidden
from shared_program.phase24_sc_drug_and_rtk import compute_pure_fit_lineage_ood_gate
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_v2_final_release_eval import load_frozen_v2_bundle

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from scripts.scp2000_pipeline.bundle import DEFAULT_BUNDLE_SHA256, resolve_bundle_path, verify_active_bundle_sha256

BUNDLE_PATH = resolve_bundle_path(root=WS)
EXPECTED_SHA_PREFIX = DEFAULT_BUNDLE_SHA256[:8]
PERM_OUT_DIR = WS / "experiments/bulk/scp2000_masking_completion_20261204"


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


# ---------------------------------------------------------------------------
# Fast Vectorized Metrics & Bootstrap Helpers
# ---------------------------------------------------------------------------
def col_pearson(a: np.ndarray, b: np.ndarray, min_obs: int = 20, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Column-wise Pearson r between `a` and `b` `[N, S]` with exact finite-pair masking."""
    m = (np.isfinite(a) & np.isfinite(b)) if mask is None else (mask & np.isfinite(a) & np.isfinite(b))
    n = m.sum(axis=0)
    with np.errstate(all="ignore"):
        a0 = np.where(m, a.astype(np.float64), 0.0)
        b0 = np.where(m, b.astype(np.float64), 0.0)
        cnt = np.maximum(n, 1).astype(np.float64)
        ma = a0.sum(axis=0) / cnt
        mb = b0.sum(axis=0) / cnt
        da = np.where(m, a0 - ma[None, :], 0.0)
        db = np.where(m, b0 - mb[None, :], 0.0)
        va = (da * da).sum(axis=0)
        vb = (db * db).sum(axis=0)
        r = (da * db).sum(axis=0) / np.sqrt(np.maximum(va * vb, 1e-28))
    const_a = (n >= min_obs) & (vb > 1e-12) & (va <= 1e-14)
    bad = (n < min_obs) | (vb <= 1e-12) | (~np.isfinite(r))
    r = np.where(const_a, 0.0, r)
    r[bad & (~const_a)] = np.nan
    return r, n


def row_pearson(a: np.ndarray, b: np.ndarray, min_obs: int = 50) -> np.ndarray:
    """Row-wise (per-patient) Pearson r across sites."""
    r, _ = col_pearson(a.T, b.T, min_obs=min_obs)
    return r


def within_study_center(mat: np.ndarray, studies: np.ndarray, obs_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Center each column within each study using only `obs_mask` entries (identical support)."""
    out = np.asarray(mat, dtype=np.float64).copy()
    m = np.isfinite(out) if obs_mask is None else (obs_mask & np.isfinite(out))
    out[~m] = np.nan
    for st in np.unique(studies):
        ix = studies == st
        ms = m[ix]
        cnt = ms.sum(axis=0, keepdims=True)
        s_sum = np.where(ms, out[ix], 0.0).sum(axis=0, keepdims=True)
        mu = np.divide(s_sum, cnt, out=np.zeros_like(s_sum), where=cnt > 0)
        out[ix] = np.where(ms, out[ix] - mu, np.nan)
    return out


def boot_median_ci(vec: np.ndarray, n_boot: int = 1000, seed: int = 20261204) -> Tuple[float, float, float, float, float]:
    """Return `(median, lo95, hi95, q25, q75)` over finite entries of `vec`."""
    v = vec[np.isfinite(vec)].astype(np.float64)
    if len(v) == 0:
        return (float("nan"),) * 5
    med = float(np.median(v))
    q25, q75 = float(np.percentile(v, 25.0)), float(np.percentile(v, 75.0))
    if len(v) < 5:
        return med, float("nan"), float("nan"), q25, q75
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    b_med = np.median(v[idx], axis=1)
    return med, float(np.percentile(b_med, 2.5)), float(np.percentile(b_med, 97.5)), q25, q75


def paired_diff_median_ci(v_model: np.ndarray, v_base: np.ndarray, n_boot: int = 1000, seed: int = 20261204) -> Tuple[float, float, float, float]:
    """Return `(diff_of_medians, lo95, hi95, win_frac)` on paired finite units."""
    ok = np.isfinite(v_model) & np.isfinite(v_base)
    a = v_model[ok].astype(np.float64)
    b = v_base[ok].astype(np.float64)
    if len(a) < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    pt = float(np.median(a) - np.median(b))
    win = float((a > b).mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = np.median(a[idx], axis=1) - np.median(b[idx], axis=1)
    return pt, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), win


def save_and_sync_tsv(df: pd.DataFrame, out_dir: Path, rel_path: str) -> None:
    p = out_dir / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    kw = {"compression": "gzip"} if rel_path.endswith(".gz") else {}
    df.to_csv(p, sep="\t", index=False, **kw)
    if PERM_OUT_DIR.parent.is_dir() and out_dir.resolve() != PERM_OUT_DIR.resolve():
        dst = PERM_OUT_DIR / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)


# ---------------------------------------------------------------------------
# GPU-Resident BF16 Zero-Leakage Masked Forward Engine (~1.6s per 793-tumor pass!)
# ---------------------------------------------------------------------------
class ZeroLeakageMaskedEngine:
    """Recomputes `(F0, priors, dp)` and runs 3-seed frozen `SCP2000 v2` from masked `val_rna` with 0 leakage."""

    def __init__(
        self,
        ws: Path,
        ds: C.PreparedDataset,
        proj: G4.ExternalPriorProjector,
        p22_seeds: Sequence[Mapping[str, Any]],
        val_rows: np.ndarray,
        val_rna: np.ndarray,
        val_st: np.ndarray,
        fit_rows: np.ndarray,
        ic_unseen_33k: np.ndarray,
        device: torch.device,
    ):
        self.ws = ws
        self.ds = ds
        self.proj = proj
        self.p22_seeds = p22_seeds
        self.val_rna = val_rna.astype(np.float32)
        self.val_st = val_st.astype(str)
        self.device = device
        self.use_bf16 = False

        base_dir = ws / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_full_seed1"
        mat_h5 = Path(json.loads((base_dir / "calibration_binding.json").read_text())["h5"])
        with h5py.File(mat_h5, "r") as fh:
            self.mobs_val_orig = np.isfinite(fh["rna"][val_rows]).astype(bool)

        vb = _scp2000_interm_path(ws, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter")
        tf_dir = _resolve_protein_teacher_dir(ws)
        pt = dict(np.load(tf_dir / "scp2000_rna_to_total_protein_fit_only_v2.npz", allow_pickle=False))
        rc = dict(np.load(vb / "RNA_COORDINATES.npz", allow_pickle=False))
        fref = dict(np.load(vb / "F_REFERENCE.npz", allow_pickle=False))

        self.rc_mean = rc["mean"].astype(np.float32)
        self.rc_scale = rc["scale"].astype(np.float32)
        self.q_val_orig = (self.val_rna * self.rc_scale[None, :] + self.rc_mean[None, :]).astype(np.float32)

        self.imp_mean = pt["rna_imputation_mean"].astype(np.float32)
        self.r_st_mu0 = pt["rna_study_gene_mean"][0:1].astype(np.float32)
        self.r_scale = pt["rna_gene_scale"].astype(np.float32)
        self.p_base0 = pt["protein_study_mean"][0:1].astype(np.float32)
        self.str_bias = pt["string_bias"].astype(np.float32)
        self.sup_bias = pt["supervised_bias"].astype(np.float32)
        self.glob_axes = torch.from_numpy(pt["global_axes"].astype(np.float64)).to(device)
        self.glob_sc_scale = torch.from_numpy(pt["global_score_scale"].astype(np.float64)).to(device)
        self.glob_coef = torch.from_numpy(pt["global_coefficient"].astype(np.float64)).to(device)
        self.glob_ic = torch.from_numpy(pt["global_intercept"].astype(np.float64)).to(device)
        self.bw = torch.from_numpy(pt["base_global_weight"].astype(np.float32)).to(device)
        self.sw = torch.from_numpy(pt["supervised_fusion_weight"].astype(np.float32)).to(device)
        self.p_range = torch.from_numpy(pt["protein_safe_range"].astype(np.float64)).to(device)
        self.p_lower = torch.from_numpy(pt["protein_lower"].astype(np.float64)).to(device)

        def _make_csc(g_idx: np.ndarray, g_mask: np.ndarray, weight: np.ndarray) -> sp.csc_matrix:
            rows, cols, vals = [], [], []
            for p in range(g_idx.shape[0]):
                ps = np.flatnonzero(g_mask[p])
                if ps.size:
                    rows.extend(g_idx[p, ps].tolist())
                    cols.extend([p] * int(ps.size))
                    vals.extend(weight[p, ps].tolist())
            return sp.csc_matrix((vals, (rows, cols)), shape=(19938, g_idx.shape[0]), dtype=np.float32)

        self.W_str = _make_csc(pt["string_gene_index"], pt["string_gene_mask"], pt["string_weight"])
        self.W_sup = _make_csc(pt["supervised_gene_index"], pt["supervised_gene_mask"], pt["supervised_weight"])

        self.tcols = fref["teacher_columns"].astype(np.int64)
        self.tcols_avail = self.tcols >= 0
        self.p_mean_global = fref["parent_mean"].astype(np.float32)
        self.pidx = fref["site_parent_index"].astype(np.int64)
        self.f_mean_global = fref["F_mean"].astype(np.float64)
        self.f_beta = fref["F_beta"].astype(np.float64)

        seal_doc = json.loads((_scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/DEV_PREDICTION_FUNCTIONS_FROZEN.json")).read_text())
        F_fit = np.load(seal_doc["FIT_F"]["path"]).astype(np.float64)
        pp_all = np.load(tf_dir / "predicted_parent_fit_v2.npy", mmap_mode="r")
        p_fit = np.asarray(pp_all[fit_rows], dtype=np.float64)
        fit_st = ds.fit_studies.astype(str)
        ic_fit_rows = F_fit - self.f_beta[None, :] * p_fit[:, self.pidx]
        self.bg_by_study: Dict[str, np.ndarray] = {str(s): ic_fit_rows[fit_st == s][0] for s in np.unique(fit_st)}
        self.ic_val_rows = np.stack([self.bg_by_study.get(str(s), ic_unseen_33k) for s in self.val_st], axis=0).astype(np.float64)
        self.ic_pure_global = (self.f_mean_global - self.f_beta * self.p_mean_global[self.pidx].astype(np.float64))[None, :]

        st_to_fit_gid = {str(s): int(g) for s, g in zip(fit_st, ds.fit_group_ids.tolist())}
        unseen_sts = sorted(set(self.val_st.tolist()) - set(st_to_fit_gid.keys()))
        unseen_gid_map = {s: 920 + i for i, s in enumerate(unseen_sts)}
        self.val_gids = np.array([st_to_fit_gid.get(s, unseen_gid_map.get(s, 950)) for s in self.val_st], dtype=np.int64)
        self.val_gids_t = torch.from_numpy(self.val_gids).to(device)
        self.s0_cols_mask = np.asarray(ds.scored_tiers, dtype=str) == "S0"

        raw_dp_fit = np.zeros_like(p_fit, dtype=np.float32)
        raw_dp_fit[:, self.tcols_avail] = (p_fit[:, self.tcols_avail] - self.p_mean_global[None, self.tcols_avail]).astype(np.float32)
        self.dp_offsets: Dict[str, np.ndarray] = {
            str(s): raw_dp_fit[fit_st == s].mean(axis=0, dtype=np.float64).astype(np.float32)
            for s in np.unique(fit_st)
        }

        # Precompute GPU seed caches ONCE (`eff_p_ref`, `h_ref`, `q_cast`, `dw_t`, `sg_vec_t`)
        self.seed_caches: List[Dict[str, Any]] = []
        max_g = int(max(self.val_gids.max(), ds.fit_group_ids.max())) + 1
        for ps in self.p22_seeds:
            sb = ps["base_sb"]
            model = sb["model"]
            if model.jive_ready is not None:
                model.jive_ready.fill_(False)
            enc = model.sample_encoder
            r_ref = sb["r_fit_t"]
            p_ref = sb["p_fit_t"]
            g_ref = sb["g_fit_t"]
            eff_p_ref = model.augment_priors(r_ref, p_ref)
            h_ref = enc._forward_pre_norm(r_ref, eff_p_ref, apply_dropout=False)

            g_sum = h_ref.new_zeros((max_g, enc.condition_dim))
            g_cnt = h_ref.new_zeros((max_g, 1))
            g_sum.index_add_(0, g_ref, h_ref)
            g_cnt.index_add_(0, g_ref, h_ref.new_ones((h_ref.shape[0], 1)))
            global_h_anchor = h_ref.mean(dim=0, keepdim=True)
            base_h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)

            h_ref_w = h_ref - base_h_anchors.index_select(0, g_ref)
            nz_r = h_ref_w.abs().max(dim=-1, keepdim=True).values > 1e-7
            ref_emb_w = torch.where(nz_r, enc.out_norm(h_ref_w), torch.zeros_like(h_ref_w))
            w_sum = h_ref.new_zeros((max_g, enc.condition_dim))
            w_sum.index_add_(0, g_ref, ref_emb_w)
            global_w_anchor = ref_emb_w.mean(dim=0, keepdim=True)
            w_anchors = torch.where(g_cnt > 0, w_sum / g_cnt.clamp_min(1.0), global_w_anchor)

            q_cast = None
            if model.config.residual_mode == "orth_rms" and float(model.config.residual_fraction) > 0.0:
                lf_cpu = sb["static_sc"].detach().float().cpu()
                l_aug_cpu = torch.cat((lf_cpu, torch.ones((lf_cpu.shape[0], 1), dtype=torch.float32)), dim=1)
                q_cpu, _ = torch.linalg.qr(l_aug_cpu, mode="reduced")
                q_cast = q_cpu.to(device=device, dtype=torch.float32)

            dw_eff = (ps["delta_w"].astype(np.float32) * ps["gate_vec"].astype(np.float32)[:, None])
            sg_vec = np.asarray(ps["site_ext_gate"], dtype=np.float32) if ps.get("site_ext_gate") is not None else np.ones(len(ds.scored_site_keys), dtype=np.float32)

            self.seed_caches.append({
                "ps": ps,
                "sb": sb,
                "model": model,
                "r_ref": r_ref,
                "eff_p_ref": eff_p_ref,
                "g_ref": g_ref,
                "g_cnt": g_cnt,
                "global_h_anchor": global_h_anchor,
                "base_h_anchors": base_h_anchors,
                "w_anchors": w_anchors,
                "max_g": max_g,
                "q_cast": q_cast,
                "dw_eff_t": torch.from_numpy(dw_eff).to(device),
                "sg_vec_t": torch.from_numpy(sg_vec[None, :]).to(device),
            })

    @torch.no_grad()
    def predict_teacher_masked(self, gene_keep_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        eff_obs = self.mobs_val_orig & gene_keep_mask
        filled = np.where(eff_obs, self.q_val_orig, self.imp_mean[None, :]).astype(np.float32)
        trans = ((filled - self.r_st_mu0) / self.r_scale[None, :]).astype(np.float32)

        loc_np = self.p_base0 + (trans @ self.W_str) + self.str_bias[None, :]
        sup_np = self.p_base0 + (trans @ self.W_sup) + self.sup_bias[None, :]

        tr_t = torch.from_numpy(trans).to(self.device, dtype=torch.float64)
        scores = (tr_t @ self.glob_axes.T) / self.glob_sc_scale[None, :]
        glob_t = torch.from_numpy(self.p_base0).to(self.device, dtype=torch.float32) + (scores @ self.glob_coef.T + self.glob_ic[None, :]).float()

        loc_t = torch.from_numpy(loc_np).to(self.device)
        sup_t = torch.from_numpy(sup_np).to(self.device)
        b_comb = (1.0 - self.bw[None, :]) * loc_t + self.bw[None, :] * glob_t
        scaled = (1.0 - self.sw[None, :]) * b_comb + self.sw[None, :] * sup_t
        pred_11k = (scaled.double() * self.p_range[None, :] + self.p_lower[None, :]).float().cpu().numpy()

        pp_masked = np.zeros((len(self.val_rna), len(self.tcols)), dtype=np.float32)
        pp_masked[:, self.tcols_avail] = pred_11k[:, self.tcols[self.tcols_avail]]

        raw_dp = np.zeros_like(pp_masked, dtype=np.float32)
        raw_dp[:, self.tcols_avail] = pp_masked[:, self.tcols_avail] - self.p_mean_global[None, self.tcols_avail]

        beta_p = self.f_beta[None, :] * pp_masked[:, self.pidx].astype(np.float64)
        f0_study_cal = (self.ic_val_rows + beta_p).astype(np.float32)
        f0_pure_rna = (self.ic_pure_global + beta_p).astype(np.float32)
        return pp_masked, raw_dp, f0_study_cal, f0_pure_rna

    @torch.no_grad()
    def _fast_seed_forward_gpu(
        self,
        sc: Mapping[str, Any],
        r_t: torch.Tensor,
        p_t: torch.Tensor,
        dp_t: torch.Tensor,
        f0_t: torch.Tensor,
        rna_masked_np: np.ndarray,
        f0_study_cal_np: np.ndarray,
        film_chunk: int = 24,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return GPU tensors `(y_pred_t, f_pred_t, d_gated_p22_t)` matching `predict_unified_seed`."""
        ps = sc["ps"]
        sb = sc["sb"]
        model = sc["model"]
        enc = model.sample_encoder
        g_t = self.val_gids_t
        bsz = r_t.shape[0]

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
        if model.lineage_encoder is not None:
            # Pass group_ids=None so NativeLineageEncoder never pools across test-batch rows (B=1 == B=N).
            c_film = model.lineage_encoder(
                r_t, eff_p_t, ref_fit_rna=sc["r_ref"], ref_fit_full_priors=sc["eff_p_ref"], group_ids=None, deterministic=True
            )
        else:
            c_film = delta_c
        samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

        beta_p_sc = sb["beta_p_sc"]
        dp_post_par_all = None
        if model.prot_post_head is not None and beta_p_sc is not None and bool(model.prot_post_head.ready.item()):
            # Strictly frozen FIT_1890 reference inside ComplexBufferingProteinHead (zero test-batch centering).
            dp_post_par_all = model.prot_post_head(emb, r_t, g_t)

        # Anchored neural hidden state `h_anc` for delta_w computation (strictly frozen FIT_1890 reference).
        old_eb = bool(getattr(enc, "enable_unseen_eb_anchor", False))
        enc.enable_unseen_eb_anchor = False
        try:
            emb_w_anc, dc_anc = enc.anchored(r_t, eff_p_t, g_t, sc["r_ref"], sc["eff_p_ref"], sc["g_ref"], deterministic=True)
        finally:
            enc.enable_unseen_eb_anchor = old_eb
        sr_anc = model.residual_sample(emb_w_anc if model.config.use_emb_within else (emb_w_anc + dc_anc))
        h_anc_np = _transform_neural_hidden_frozen(
            (u_steady + du_cond).cpu().numpy(),
            emb_w_anc.cpu().numpy(),
            sr_anc.cpu().numpy(),
            self.val_gids,
            ps["proj_state"],
        )
        h_anc_t = torch.from_numpy(h_anc_np).to(self.device)

        static_sc = sb["static_sc"]
        d_st = torch.matmul(u_steady, static_sc.T)
        has_cond = bool(delta_c.ne(0).any().item() or c_film.ne(0).any().item() or du_cond.ne(0).any().item())
        use_lin_film = model.lineage_encoder is not None
        dl_offset = (
            model.fit_delta_l_mean.unsqueeze(0)
            if (model.fit_delta_l_mean is not None and model.fit_delta_l_mean.shape[0] == static_sc.shape[0])
            else None
        )
        if has_cond:
            dc_parts = []
            for s0 in range(0, bsz, film_chunk):
                s1 = min(s0 + film_chunk, bsz)
                cf_sub = c_film[s0:s1]
                du_sub = du_cond[s0:s1]
                us_sub = u_steady[s0:s1]
                h_in = sb["shallow_c"].unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                h1, _ = model.site_tower.film1(h_in, cf_sub, enabled=True)
                h2 = model.site_tower.attention.forward_all_sites(h1, sb["cond_pack"])
                h2, _ = model.site_tower.film2(h2, cf_sub, enabled=True)
                l_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2) / 2.5, cf_sub, enabled=True)
                l_sc = l_c.index_select(1, sb["cond_pos_t"]).float()
                delta_l = l_sc - sb["base_cond_sc"].unsqueeze(0)
                if dl_offset is not None:
                    delta_l = delta_l - dl_offset
                active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
                u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                dc_parts.append(torch.matmul(du_sub, static_sc.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
            d_co = torch.cat(dc_parts, dim=0)
        else:
            d_co = torch.zeros_like(d_st)
        if d_acute_sites_all is not None:
            d_co = d_co + d_acute_sites_all
        prog = d_st + d_co

        scored_pids = sb["scored_pids"]
        df_c = dp_t.index_select(1, scored_pids) * sb["alpha_sc"][None, :]
        if dp_post_par_all is not None and beta_p_sc is not None:
            df_c = df_c + dp_post_par_all.index_select(1, scored_pids) * beta_p_sc[None, :]
        f_raw = f0_t + df_c

        res_raw = torch.matmul(samp_res, sb["res_site_sc"].T) / math.sqrt(model.config.hidden_dim)
        q_cast = sc["q_cast"]
        if q_cast is not None:
            rho_res = float(model.config.residual_fraction) / (1.0 + float(model.config.residual_fraction))
            r_orth = res_raw - (res_raw @ q_cast) @ q_cast.T
            a_rms = prog.detach().square().mean(dim=-1, keepdim=True).sqrt()
            r_rms = (r_orth.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            cap_res = rho_res * a_rms
            sc_res = cap_res * torch.tanh(r_rms / cap_res.clamp_min(1e-12)) / r_rms
            res_c = torch.where(a_rms > 1e-12, r_orth * sc_res, torch.zeros_like(res_raw))
        else:
            res_c = C.bounded_residual(prog, res_raw, model.config.residual_fraction, mode=model.config.residual_mode, l_basis=static_sc)
        d_sh = prog + res_c
        d_dw = torch.matmul(h_anc_t, sc["dw_eff_t"].T)

        g_dsh = float(ps["gamma_nn_dsh"])
        g_dw = float(ps["gamma_nn_dw"])
        alpha_ext = float(ps.get("alpha_ext_fit_loso", 1.0))
        alpha_dw_for_d = float(ps.get("alpha_dw_ext_for_d", 1.0))
        ood_state = ps.get("ood_state")

        is_ext_np = (self.val_gids >= 256).astype(np.float32)[:, None]
        is_ext_t = torch.from_numpy(is_ext_np).to(self.device)

        # Strictly frozen FIT_1890 scaling (m_var = 1.0; zero test-batch variance scaling so B=1 == B=N).
        m_var_t = torch.ones((bsz, 1), device=self.device, dtype=torch.float32)

        if ood_state is not None:
            g_ood_np = compute_pure_fit_lineage_ood_gate(rna_masked_np, self.val_gids, ood_state, independent_samples=True)[:, None]
            g_ood_t = torch.from_numpy(g_ood_np.astype(np.float32)).to(self.device)
        else:
            g_ood_t = torch.ones((bsz, 1), device=self.device, dtype=torch.float32)

        d_nn_in = g_dsh * d_sh + g_dw * d_dw
        d_ext_gm = m_var_t * sc["sg_vec_t"] * (alpha_ext * (g_dsh * d_sh + alpha_dw_for_d * g_dw * d_dw))
        d_gated_p22 = is_ext_t * d_ext_gm + (1.0 - is_ext_t) * d_nn_in
        f_pred = is_ext_t * (f0_t + g_ood_t * (f_raw - f0_t)) + (1.0 - is_ext_t) * f_raw
        d_eff_for_y = is_ext_t * (g_ood_t * d_ext_gm) + (1.0 - is_ext_t) * d_nn_in
        y_pred = f_pred + d_eff_for_y
        return y_pred, f_pred, d_gated_p22

    @torch.no_grad()
    def forward_masked(
        self,
        gene_keep_mask: np.ndarray,
        *,
        return_seed_fd: bool = False,
        site_cols: Optional[np.ndarray] = None,
    ) -> Any:
        """Full zero-leakage forward pass on `VAL_793` under boolean `gene_keep_mask [793, 19938]`."""
        rna_masked = np.where(gene_keep_mask, self.val_rna, 0.0).astype(np.float32)
        _, raw_dp_q, f0_study_cal, f0_pure_rna = self.predict_teacher_masked(gene_keep_mask)

        dp_q = np.empty_like(raw_dp_q)
        for s in np.unique(self.val_st):
            sel = self.val_st == s
            if s in self.dp_offsets:
                mu = self.dp_offsets[s][None, :]
            else:
                # Strictly frozen FIT_1890 offset (zero test-batch mean subtraction so B=1 == B=N).
                mu = self.proj.dp_global[None, :]
            dp_q[sel] = raw_dp_q[sel] - mu

        corum_q = _complex_rna_features(rna_masked, self.proj.complexes, self.proj.corum_gene_mean, self.proj.corum_gene_scale)
        pw_q = np.hstack([
            np.asarray(self.proj.tfm.holoenzyme(rna_masked)[1], dtype=np.float32),
            np.asarray(self.proj.tfm.ligand_rec(rna_masked)[1], dtype=np.float32),
            np.asarray(self.proj.tfm.tf_footprint(rna_masked)[1], dtype=np.float32),
        ]).astype(np.float32)
        dp_proj_q = (raw_dp_q @ self.proj.v_dp).astype(np.float32)

        def _std(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray, sc: float) -> np.ndarray:
            c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            return ((c - mu) / sd * sc).astype(np.float32)

        pri_q = np.hstack([
            _std(pw_q, self.proj.pw_mu, self.proj.pw_sd, 1.0),
            _std(corum_q, self.proj.co_mu, self.proj.co_sd, 0.8),
            _std(dp_proj_q, self.proj.dp_mu, self.proj.dp_sd, 1.2),
        ]).astype(np.float32)

        r_t = torch.from_numpy(rna_masked).to(self.device)
        p_t = torch.from_numpy(pri_q).to(self.device)
        dp_t = torch.from_numpy(dp_q).to(self.device)
        f0_t = torch.from_numpy(f0_study_cal).to(self.device)

        n_s = len(self.seed_caches)
        if site_cols is not None and not return_seed_fd:
            cols_t = torch.from_numpy(np.asarray(site_cols, dtype=np.int64)).to(self.device)
            y_acc_t = torch.zeros((len(rna_masked), len(site_cols)), device=self.device, dtype=torch.float32)
            for sc in self.seed_caches:
                yp, _, _ = self._fast_seed_forward_gpu(sc, r_t, p_t, dp_t, f0_t, rna_masked, f0_study_cal)
                y_acc_t += yp.index_select(1, cols_t) / n_s
            return y_acc_t.cpu().numpy().astype(np.float32), f0_study_cal[:, site_cols]

        y_acc_t = torch.zeros_like(f0_t)
        f_acc_t = torch.zeros_like(f0_t) if return_seed_fd else None
        seed_fd_list = []
        for sc in self.seed_caches:
            yp, fp, dp_g = self._fast_seed_forward_gpu(sc, r_t, p_t, dp_t, f0_t, rna_masked, f0_study_cal)
            y_acc_t += yp / n_s
            if return_seed_fd and f_acc_t is not None:
                f_acc_t += fp / n_s
                seed_fd_list.append({"F": fp.cpu().numpy().astype(np.float32), "D": dp_g.cpu().numpy().astype(np.float32)})

        y_ens = y_acc_t.cpu().numpy().astype(np.float32)
        y_pure_rna = (y_ens.astype(np.float64) - self.ic_val_rows + self.ic_pure_global).astype(np.float32)
        if return_seed_fd and f_acc_t is not None:
            return {
                "Y": y_ens,
                "Y_pure_rna": y_pure_rna,
                "F": f_acc_t.cpu().numpy().astype(np.float32),
                "F0_study_cal": f0_study_cal,
                "F0_pure_rna": f0_pure_rna,
                "seed_fd": seed_fd_list,
            }
        return y_ens, y_pure_rna, f0_study_cal, f0_pure_rna


# ---------------------------------------------------------------------------
# Masked FIT-1890 kNN (k = 20) Baseline (Zero Test Leakage)
# ---------------------------------------------------------------------------
class MaskedFitKNNBaseline:
    """Computes kNN (k=20) completion from `FIT_1890` strictly on unmasked genes (`BL4_MASK_HELD=1` compliant)."""

    def __init__(self, fit_rna: np.ndarray, fit_target_s0_masked: np.ndarray, fit_studies: np.ndarray, device: torch.device):
        self.device = device
        self.fit_rna_t = torch.from_numpy(fit_rna.astype(np.float32)).to(device)
        obs = np.isfinite(fit_target_s0_masked)
        self.obs_t = torch.from_numpy(obs.astype(np.float32)).to(device)
        self.y_raw_t = torch.from_numpy(np.where(obs, fit_target_s0_masked, 0.0).astype(np.float32)).to(device)
        y_ws = within_study_center(fit_target_s0_masked, fit_studies)
        obs_ws = np.isfinite(y_ws)
        self.obs_ws_t = torch.from_numpy(obs_ws.astype(np.float32)).to(device)
        self.y_ws_t = torch.from_numpy(np.where(obs_ws, y_ws, 0.0).astype(np.float32)).to(device)

    @torch.no_grad()
    def predict(self, val_rna: np.ndarray, gene_keep_mask: np.ndarray, k: int = 20, site_cols: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        m_t = torch.from_numpy(gene_keep_mask.astype(np.float32)).to(self.device)
        v_t = torch.from_numpy(val_rna.astype(np.float32)).to(self.device) * m_t
        dots = v_t @ self.fit_rna_t.T
        v_norm = (v_t * v_t).sum(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
        f_sq_masked = m_t @ (self.fit_rna_t * self.fit_rna_t).T
        denom = v_norm * f_sq_masked.clamp_min(1e-12).sqrt()
        has_genes = m_t.sum(dim=1, keepdim=True) >= 1.0
        sim = torch.where(has_genes, dots / denom, torch.zeros_like(dots))

        vals, idx = torch.topk(sim, k=k, dim=1, largest=True, sorted=True)
        w = vals.clamp_min(0.0)
        w = torch.where(w.sum(dim=1, keepdim=True) > 1e-8, w, torch.ones_like(w))
        w = torch.where(has_genes, w, torch.zeros_like(w))

        W_mat = torch.zeros_like(sim)
        W_mat.scatter_(1, idx, w)

        if site_cols is not None:
            ct = torch.from_numpy(np.asarray(site_cols, dtype=np.int64)).to(self.device)
            yr_s = self.y_raw_t.index_select(1, ct)
            or_s = self.obs_t.index_select(1, ct)
            yw_s = self.y_ws_t.index_select(1, ct)
            ow_s = self.obs_ws_t.index_select(1, ct)
        else:
            yr_s, or_s, yw_s, ow_s = self.y_raw_t, self.obs_t, self.y_ws_t, self.obs_ws_t

        num_raw = W_mat @ yr_s
        den_raw = W_mat @ or_s
        pred_raw = torch.where(den_raw > 1e-6, num_raw / den_raw.clamp_min(1e-6), torch.zeros_like(num_raw))

        num_ws = W_mat @ yw_s
        den_ws = W_mat @ ow_s
        pred_ws = torch.where(den_ws > 1e-6, num_ws / den_ws.clamp_min(1e-6), torch.zeros_like(num_ws))
        return pred_raw.cpu().numpy().astype(np.float32), pred_ws.cpu().numpy().astype(np.float32)


def _resolve_protein_teacher_dir(ws: Path) -> Path:
    env_dir = os.environ.get("SCP2000_PROTEIN_TEACHER_DIR", "").strip()
    path = Path(env_dir).expanduser().resolve() if env_dir else (ws / "reference" / "protein_teacher")
    if path.exists() and not path.is_dir():
        raise ValueError(f"SCP2000_PROTEIN_TEACHER_DIR must be a directory, got file: {path}")
    return path


def _touch_all_inputs(ws: Path) -> None:
    paths = [
        BUNDLE_PATH,
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/val_rna.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/fit_rna.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/fit_target.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/dev_target.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/rna_preprocessing.npz",
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json",
        ws / "experiments/paper_materials_20261116/baselines_v4split/eval/val_F.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/eval/val_truth.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/eval/meta.npz",
        ws / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_full_seed1/calibration_binding.json",
        ws / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/retrain_v1/calibration/harmonized_bulk.h5",
        ws / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib",
        _resolve_protein_teacher_dir(ws) / "scp2000_rna_to_total_protein_fit_only_v2.npz",
        _resolve_protein_teacher_dir(ws) / "predicted_parent_fit_v2.npy",
        ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv",
        ws / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv",
        ws / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv",
        ws / "01_data/pathway_prior/raw/ochoa2020_phospho_functional_score/functional_score.tsv",
        ws / "01_data/external_phosphoproteomics/olsen33_pxd068583/Table6_ActivationLoopSites.txt",
        ws / "experiments/bulk/task_block1_real_phospho_causal_20261130/cache/VAL793_6558_PARENTS_BLAST_HOMOLOGY.tsv",
    ]
    for p in paths:
        if p.is_file():
            with p.open("rb") as fh:
                fh.read(64)


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = args.out
    for sub in ("tables", "umap"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    _touch_all_inputs(WS)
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
    if is_smoke:
        _b, _ = load_frozen_v2_bundle(BUNDLE_PATH, ds, torch.device("cpu"), ws=WS, require_production=True)
        del _b
        (out_dir / "metrics.json").write_text(json.dumps({"smoke_ok": 1, "n_sites": len(ds.scored_site_keys)}, indent=2) + "\n")
        print("[PREFLIGHT OK] VirTues 4-layer masking completion suite preflight passed.", flush=True)
        return 0

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    bundle, p22_seeds = load_frozen_v2_bundle(BUNDLE_PATH, ds, dev, ws=WS, require_production=True)
    b_sha = verify_active_bundle_sha256(BUNDLE_PATH, root=WS)
    # Free multi-GB full-133k CPU tensors stored in base_sb that are unused for 33,101-site evaluation
    for ps in p22_seeds:
        for k_drop in ("static_full", "shallow_full", "int_t"):
            ps["base_sb"].pop(k_drop, None)
    gc.collect()
    print(f"[{time.time()-t0:.1f}s] Loaded frozen SCP2000 v2 bundle {b_sha[:8]} on {dev}.", flush=True)

    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes = json.loads((bl_root / "inputs/axes.json").read_text())
    skeys = [str(k) for k in axes["site_keys"]]
    assert skeys == [str(k) for k in ds.scored_site_keys]
    sk_to_idx = {k: i for i, k in enumerate(skeys)}

    acc_to_gene: Dict[str, str] = {}
    uniprot_p = WS / "reference/uniprot_reviewed_human.tsv"
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc, gs = str(row.get("Entry", "")).strip(), str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    psym = [str(s).upper() if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]) for s, sk in zip(axes["parent_symbol"], skeys)]
    psym_arr = np.asarray(psym, dtype=str)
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

    val_f0_official = np.load(bl_root / "eval/val_F.npy").astype(np.float64)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float64)
    val_obs = np.isfinite(val_y_raw)
    val_y = np.where(val_obs, val_y_raw, np.nan)
    val_st = np.load(bl_root / "eval/meta.npz")["val_study"].astype(str)
    val_y_ws = within_study_center(val_y, val_st, val_obs)

    fit_target_raw = np.load(bl_root / "inputs/fit_target.npy").astype(np.float32)
    fit_target_s0 = fit_target_raw.copy()
    fit_target_s0[:, tiers != "S0"] = np.nan
    del fit_target_raw
    dev_target = np.load(bl_root / "inputs/dev_target.npy").astype(np.float32)

    tf_dir = _resolve_protein_teacher_dir(WS)
    fref = np.load(_scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/F_REFERENCE.npz"))
    pp_all = np.load(tf_dir / "predicted_parent_fit_v2.npy", mmap_mode="r")
    fit_st_set = set(ds.fit_studies.astype(str).tolist())
    unseen_st_list = sorted(set(val_st.tolist()) - fit_st_set)
    u0_row = int(np.flatnonzero(val_st == unseen_st_list[0])[0])
    ic_unseen_33k = val_f0_official[u0_row] - fref["F_beta"].astype(np.float64) * np.asarray(pp_all[val_rows[u0_row]], dtype=np.float64)[fref["site_parent_index"]]
    del pp_all

    engine = ZeroLeakageMaskedEngine(WS, ds, proj, p22_seeds, val_rows, val_rna, val_st, fit_rows, ic_unseen_33k, dev)
    knn_model = MaskedFitKNNBaseline(fit_rna, fit_target_s0, ds.fit_studies.astype(str), dev)

    # Verify 0% mask exact parity & BF16 GPU speed!
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_v0 = time.time()
    keep_all = np.ones_like(val_rna, dtype=bool)
    out_0 = engine.forward_masked(keep_all, return_seed_fd=True)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt_single_pass = time.time() - t_v0
    f0_diff_0 = float(np.max(np.abs(out_0["F0_study_cal"] - val_f0_official)))
    r0_glob, n_val_obs = col_pearson(out_0["Y"], val_y, min_obs=20)
    r0_ws, _ = col_pearson(within_study_center(out_0["Y"], val_st, val_obs), val_y_ws, min_obs=20)
    print(
        f"[{time.time()-t0:.1f}s] 0% Unmasked Parity Check ({dt_single_pass:.2f}s/pass): "
        f"max|F0 - val_F|={f0_diff_0:.2e}, Global med r={np.nanmedian(r0_glob):.6f} (expected 0.436613), "
        f"Within-Study med r={np.nanmedian(r0_ws):.6f} (n_eval={int(np.isfinite(r0_glob).sum())}).",
        flush=True,
    )
    assert f0_diff_0 < 1e-4, f"0% F0 parity check failed: {f0_diff_0}"
    assert float(np.nanmedian(r0_glob)) >= 0.435, f"0% v2 global PCC too low: {float(np.nanmedian(r0_glob)):.6f}"

    # Extract DEV_475 4,568 non-circular decoupled sites, then immediately release `arrays.joblib` to save RAM!
    ra_full = joblib.load(WS / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")
    ra = ra_full["arrays"]
    p_idx_map = {str(g).upper(): i for i, g in enumerate(ra["protein_names"][:ra["measured_protein_count"]])}
    dev_prot_14k = np.array(ra["protein_values"][dev_rows], dtype=np.float32, copy=True)
    val_prot_14k = np.array(ra["protein_values"][val_rows], dtype=np.float32, copy=True)
    del ra, ra_full
    gc.collect()

    dev_ms_prot_33k = np.full_like(dev_target, np.nan)
    val_ms_prot_33k = np.full_like(val_y, np.nan, dtype=np.float32)
    for j, sym in enumerate(psym):
        pi = p_idx_map.get(sym)
        if pi is not None:
            dev_ms_prot_33k[:, j] = dev_prot_14k[:, pi]
            val_ms_prot_33k[:, j] = val_prot_14k[:, pi]
    r_dev_prot, _ = col_pearson(dev_ms_prot_33k, dev_target, min_obs=20)
    r_val_prot, _ = col_pearson(val_ms_prot_33k, val_y, min_obs=20)
    del dev_prot_14k, val_prot_14k, dev_ms_prot_33k, val_ms_prot_33k, dev_target
    gc.collect()

    elig_val = np.isfinite(r0_glob)
    m_dev_decoupled = elig_val & np.isfinite(r_dev_prot) & (np.abs(r_dev_prot) < 0.15) & np.isfinite(r_val_prot) & (site_parent_gcol >= 0)

    ochoa_df = pd.read_csv(WS / "01_data/pathway_prior/raw/ochoa2020_phospho_functional_score/functional_score.tsv", sep="\t")
    ochoa_map = dict(zip(ochoa_df["key"].astype(str), pd.to_numeric(ochoa_df["functional_score"], errors="coerce")))
    ochoa_sc = np.array([ochoa_map.get(sk, np.nan) for sk in skeys], dtype=np.float64)
    m_ochoa_hi = elig_val & np.isfinite(ochoa_sc) & (ochoa_sc > 0.5)

    act_df = pd.read_csv(WS / "01_data/external_phosphoproteomics/olsen33_pxd068583/Table6_ActivationLoopSites.txt", sep="\t")
    act_c = act_df.dropna(subset=["T-loop-start", "T-loop-stop"]).drop_duplicates("Uniprot")
    tl_up = {str(r["Uniprot"]).split("-")[0]: (int(r["T-loop-start"]), int(r["T-loop-stop"])) for _, r in act_c.iterrows()}
    act_g = act_df.dropna(subset=["T-loop-start", "T-loop-stop"]).drop_duplicates("Gene")
    tl_gn = {str(r["Gene"]).upper(): (int(r["T-loop-start"]), int(r["T-loop-stop"])) for _, r in act_g.iterrows()}
    act_df["pos_int"] = pd.to_numeric(act_df["AA p-site"], errors="coerce").fillna(-1).astype(int)
    exact_act_up = set(zip(act_df["Uniprot"].astype(str).str.split("-").str[0], act_df["pos_int"]))
    exact_act_gn = set(zip(act_df["Gene"].astype(str).str.upper(), act_df["pos_int"]))

    is_act_exact = np.zeros(len(skeys), dtype=bool)
    is_act_tloop = np.zeros(len(skeys), dtype=bool)
    for j, (sk, sym) in enumerate(zip(skeys, psym)):
        up_b = sk.split(":", 1)[0].split("-")[0]
        positions = [int(x) for x in re.findall(r"\d+", sk.split(":", 1)[1])]
        if any(((up_b, p) in exact_act_up) or ((sym, p) in exact_act_gn) for p in positions):
            is_act_exact[j] = True
        if any((up_b in tl_up and tl_up[up_b][0] <= p <= tl_up[up_b][1]) or (sym in tl_gn and tl_gn[sym][0] <= p <= tl_gn[sym][1]) for p in positions):
            is_act_tloop[j] = True

    hom_df = pd.read_csv(WS / "experiments/bulk/task_block1_real_phospho_causal_20261130/cache/VAL793_6558_PARENTS_BLAST_HOMOLOGY.tsv", sep="\t")
    hom_ex_map = dict(zip(hom_df["parent_uniprot"].astype(str), hom_df["max_ident_excl_self_pct"].astype(float)))
    hom_s0p_map = dict(zip(hom_df["parent_uniprot"].astype(str), hom_df["in_fit_s0_parents"].astype(bool)))
    site_id_ex = np.array([hom_ex_map.get(sk.split(":")[0], 0.0) for sk in skeys], dtype=np.float64)
    site_in_s0p = np.array([hom_s0p_map.get(sk.split(":")[0], False) for sk in skeys], dtype=bool)

    m_s0 = elig_val & (tiers == "S0")
    m_unseen = elig_val & ((tiers == "S1") | (tiers == "S2"))
    m_cold_parent = elig_val & (~site_in_s0p)
    m_unseen_lt30 = m_unseen & (site_id_ex < 30.0)
    print(
        f"[{time.time()-t0:.1f}s] Site strata verified: All={int(elig_val.sum())}, S0={int(m_s0.sum())}, "
        f"Unseen={int(m_unseen.sum())}, ColdParents={int(m_cold_parent.sum())}, Unseen<30%={int(m_unseen_lt30.sum())}, "
        f"DEV_Decoupled={int(m_dev_decoupled.sum())}, T_Loop={int((elig_val & is_act_tloop).sum())}, ActExact={int((elig_val & is_act_exact).sum())}.",
        flush=True,
    )

    def make_parent_mrna_33k(rna_mat_fitz: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
        dlfc = np.where(keep_mask, rna_mat_fitz * r_scale_dlfc[None, :], 0.0).astype(np.float32)
        out_m = np.zeros((len(rna_mat_fitz), len(skeys)), dtype=np.float32)
        ok_p = site_parent_gcol >= 0
        out_m[:, ok_p] = dlfc[:, site_parent_gcol[ok_p]]
        return out_m

    def make_mean_visible_baseline_33k(rna_mat_fitz: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
        cnt = np.maximum(keep_mask.sum(axis=1, keepdims=True), 1).astype(np.float32)
        vis_mu = np.where(keep_mask.sum(axis=1, keepdims=True) > 0, (np.where(keep_mask, rna_mat_fitz, 0.0).sum(axis=1, keepdims=True) / cnt), 0.0)
        return np.broadcast_to(vis_mu.astype(np.float32), (len(rna_mat_fitz), len(skeys))).copy()

    uniq_val_studies = sorted(np.unique(val_st).tolist())
    study_is_unseen = {s: (s not in fit_st_set) for s in uniq_val_studies}

    # =======================================================================
    # EXPERIMENT A: High-Rate Independent Random Gene Masking (0% .. 95%, 100%)
    # =======================================================================
    mask_rates = [0.0, 0.20, 0.50, 0.70, 0.80, 0.90, 0.95, 1.00]
    exp_a_rows: List[Dict[str, Any]] = []
    exp_a_cohort_rows: List[Dict[str, Any]] = []
    cached_dropout_outs: Dict[float, Dict[str, Any]] = {0.0: out_0}

    for rate in mask_rates:
        seeds_r = [0] if rate in (0.0, 1.0) else [101, 202, 303]
        per_seed_vecs: Dict[str, List[np.ndarray]] = defaultdict(list)
        per_cohort_acc: Dict[Tuple[str, str], List[float]] = defaultdict(list)

        for sd in seeds_r:
            need_fd = (sd == 101 and rate in (0.50, 0.80, 0.90))
            if rate == 0.0:
                keep_m = keep_all
                y_cal, y_pure, f0_cal, f0_pure = out_0["Y"], out_0["Y_pure_rna"], out_0["F0_study_cal"], out_0["F0_pure_rna"]
            elif rate == 1.0:
                keep_m = np.zeros_like(val_rna, dtype=bool)
                y_cal, y_pure, f0_cal, f0_pure = engine.forward_masked(keep_m)
            else:
                rng_a = np.random.default_rng(20261204 + int(round(rate * 1000)) * 10 + sd)
                keep_m = rng_a.random(val_rna.shape) >= rate
                if need_fd:
                    od = engine.forward_masked(keep_m, return_seed_fd=True)
                    y_cal, y_pure, f0_cal, f0_pure = od["Y"], od["Y_pure_rna"], od["F0_study_cal"], od["F0_pure_rna"]
                    cached_dropout_outs[rate] = {"keep_m": keep_m, **od}
                else:
                    y_cal, y_pure, f0_cal, f0_pure = engine.forward_masked(keep_m)

            knn_raw, knn_ws = knn_model.predict(val_rna, keep_m, k=20)
            mrna_m = make_parent_mrna_33k(val_rna, keep_m)
            vis_m = make_mean_visible_baseline_33k(val_rna, keep_m)

            methods_m = {
                "SCP2000_v2": (y_cal, y_pure),
                "F0_Protein_Teacher": (f0_cal, f0_pure),
                "Masked_FIT_kNN20": (knn_raw, knn_ws),
                "Parent_Gene_mRNA": (mrna_m, mrna_m),
                "Mean_Visible_Channel": (vis_m, vis_m),
            }

            for m_name, (mat_cal, mat_pure) in methods_m.items():
                mat_ws = within_study_center(mat_cal, val_st, val_obs)
                r_ws, _ = col_pearson(mat_ws, val_y_ws, min_obs=20)
                r_pure, _ = col_pearson(mat_pure, val_y, min_obs=20)
                r_cal, _ = col_pearson(mat_cal, val_y, min_obs=20)
                r_pat_ws = row_pearson(mat_ws, val_y_ws, min_obs=50)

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
                        rc_vec, _ = col_pearson(mat_cal[ix_c], val_y[ix_c], min_obs=min_c)
                        if np.isfinite(rc_vec).sum() >= 50:
                            per_cohort_acc[(m_name, st_c)].append(float(np.nanmedian(rc_vec)))

        v2_ws_avg = np.mean(per_seed_vecs["SCP2000_v2|ws_all"], axis=0)
        for m_name in ("SCP2000_v2", "F0_Protein_Teacher", "Masked_FIT_kNN20", "Parent_Gene_mRNA", "Mean_Visible_Channel"):
            ws_seeds = per_seed_vecs[f"{m_name}|ws_all"]
            seed_meds = [float(np.nanmedian(v)) for v in ws_seeds]
            ws_avg = np.mean(ws_seeds, axis=0)
            med_ws, lo_ws, hi_ws, q25_ws, q75_ws = boot_median_ci(ws_avg)
            med_s0 = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|ws_s0"], axis=0)))
            med_un = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|ws_unseen"], axis=0)))
            med_dc = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|ws_decoupled"], axis=0)))
            med_gp = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|glob_pure"], axis=0)))
            med_gc = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|glob_cal"], axis=0)))
            med_pt = float(np.nanmedian(np.mean(per_seed_vecs[f"{m_name}|pat_ws"], axis=0)))

            coh_vals = [float(np.mean(per_cohort_acc[(m_name, st_c)])) for st_c in uniq_val_studies if (m_name, st_c) in per_cohort_acc]
            coh_unseen_vals = [float(np.mean(per_cohort_acc[(m_name, st_c)])) for st_c in uniq_val_studies if study_is_unseen[st_c] and (m_name, st_c) in per_cohort_acc]

            if m_name != "SCP2000_v2":
                d_v2, d_lo, d_hi, win_f = paired_diff_median_ci(v2_ws_avg, ws_avg)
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
        print(f"[{time.time()-t0:.1f}s] Exp A rate={int(rate*100)}% done: v2 ws_r={exp_a_rows[-5]['within_study_site_r_median']:.4f}, mrna={exp_a_rows[-2]['within_study_site_r_median']:.4f}, knn20={exp_a_rows[-3]['within_study_site_r_median']:.4f}", flush=True)

    save_and_sync_tsv(pd.DataFrame(exp_a_rows), out_dir, "tables/EXP_A_INDEPENDENT_GENE_MASKING_SUMMARY.tsv")
    save_and_sync_tsv(pd.DataFrame(exp_a_cohort_rows), out_dir, "tables/EXP_A_PER_COHORT_39STUDIES.tsv")

    # =======================================================================
    # EXPERIMENT B1: 10-Fold Disjoint 100% Parent-Gene Masking (VirTues Fig. 2b)
    # =======================================================================
    uniq_parents = sorted(set(psym))
    rng_b1 = np.random.default_rng(20261204)
    perm_parents = rng_b1.permutation(len(uniq_parents))
    parent_to_fold = {uniq_parents[idx]: (i % 10) for i, idx in enumerate(perm_parents)}
    site_fold = np.array([parent_to_fold[p] for p in psym], dtype=np.int64)

    fit_ws_rna = within_study_center(fit_rna, ds.fit_studies.astype(str))
    fit_ws_rna_z = np.nan_to_num(fit_ws_rna, nan=0.0)
    fit_ws_rna_z /= np.maximum(np.linalg.norm(fit_ws_rna_z, axis=0, keepdims=True), 1e-12)
    del fit_ws_rna
    fr_t = torch.from_numpy(fit_ws_rna_z.astype(np.float32)).to(dev)
    corr_gg_t = fr_t.T @ fr_t
    corr_gg_t.fill_diagonal_(0.0)
    best_coexp_partner_gene = torch.argmax(corr_gg_t.abs(), dim=1).cpu().numpy()
    best_coexp_sign = np.where(corr_gg_t[torch.arange(len(genes_hgnc), device=dev), torch.from_numpy(best_coexp_partner_gene).to(dev)].cpu().numpy() >= 0, 1.0, -1.0).astype(np.float32)
    del corr_gg_t

    fit_y_ws_s0 = within_study_center(fit_target_s0, ds.fit_studies.astype(str))
    obs_fy = np.isfinite(fit_y_ws_s0)
    fy_0 = np.where(obs_fy, fit_y_ws_s0, 0.0)
    fy_norm = np.maximum(np.linalg.norm(fy_0, axis=0, keepdims=True), 1e-12)
    best_ms_partner_g = np.zeros(len(skeys), dtype=np.int64)
    best_ms_partner_sgn = np.ones(len(skeys), dtype=np.float32)
    for c0 in range(0, len(skeys), 2048):
        c1 = min(c0 + 2048, len(skeys))
        ym_c = torch.from_numpy((fy_0[:, c0:c1] / fy_norm[:, c0:c1]).astype(np.float32)).to(dev)
        c_mat = (fr_t.T @ ym_c).cpu().numpy()
        for loc_j, glob_j in enumerate(range(c0, c1)):
            pg = site_parent_gcol[glob_j]
            if pg >= 0:
                c_mat[pg, loc_j] = 0.0
            if tiers[glob_j] == "S0" and obs_fy[:, glob_j].sum() >= 20:
                bg_abs = int(np.argmax(np.abs(c_mat[:, loc_j])))
                best_ms_partner_g[glob_j] = bg_abs
                best_ms_partner_sgn[glob_j] = 1.0 if c_mat[bg_abs, loc_j] >= 0 else -1.0
            elif pg >= 0:
                best_ms_partner_g[glob_j] = int(best_coexp_partner_gene[pg])
                best_ms_partner_sgn[glob_j] = float(best_coexp_sign[pg])

    val_dlfc_full = (val_rna * r_scale_dlfc[None, :]).astype(np.float32)
    partner_coexp_pred = np.zeros((len(val_rna), len(skeys)), dtype=np.float32)
    ok_pg = site_parent_gcol >= 0
    partner_coexp_pred[:, ok_pg] = val_dlfc_full[:, best_coexp_partner_gene[site_parent_gcol[ok_pg]]] * best_coexp_sign[site_parent_gcol[ok_pg]][None, :]
    partner_ms_pred = val_dlfc_full[:, best_ms_partner_g] * best_ms_partner_sgn[None, :]

    Y_b1_cal = np.empty((len(val_rna), len(skeys)), dtype=np.float32)
    Y_b1_pure = np.empty((len(val_rna), len(skeys)), dtype=np.float32)
    F0_b1_cal = np.empty((len(val_rna), len(skeys)), dtype=np.float32)
    KNN_b1_raw = np.empty((len(val_rna), len(skeys)), dtype=np.float32)
    KNN_b1_ws = np.empty((len(val_rna), len(skeys)), dtype=np.float32)

    for fold_i in range(10):
        fold_sites = np.flatnonzero(site_fold == fold_i)
        fold_gcols = sorted({int(site_parent_gcol[j]) for j in fold_sites if site_parent_gcol[j] >= 0})
        keep_f = np.ones_like(val_rna, dtype=bool)
        if fold_gcols:
            keep_f[:, np.asarray(fold_gcols, dtype=np.int64)] = False
        y_c, y_p, f0_c, _ = engine.forward_masked(keep_f)
        kr_f, kw_f = knn_model.predict(val_rna, keep_f, k=20, site_cols=fold_sites)
        Y_b1_cal[:, fold_sites] = y_c[:, fold_sites]
        Y_b1_pure[:, fold_sites] = y_p[:, fold_sites]
        F0_b1_cal[:, fold_sites] = f0_c[:, fold_sites]
        KNN_b1_raw[:, fold_sites] = kr_f
        KNN_b1_ws[:, fold_sites] = kw_f
    print(f"[{time.time()-t0:.1f}s] Exp B1 10-fold 100% Parent-Gene Masking stitched across all 33,101 sites.", flush=True)

    r_b1_v2_ws, _ = col_pearson(within_study_center(Y_b1_cal, val_st, val_obs), val_y_ws, min_obs=20)
    r_b1_f0_ws, _ = col_pearson(within_study_center(F0_b1_cal, val_st, val_obs), val_y_ws, min_obs=20)
    r_b1_knn_ws, _ = col_pearson(within_study_center(KNN_b1_ws, val_st, val_obs), val_y_ws, min_obs=20)
    r_b1_pco_ws, _ = col_pearson(within_study_center(partner_coexp_pred, val_st, val_obs), val_y_ws, min_obs=20)
    r_b1_pms_ws, _ = col_pearson(within_study_center(partner_ms_pred, val_st, val_obs), val_y_ws, min_obs=20)

    r_b1_v2_gl, _ = col_pearson(Y_b1_cal, val_y, min_obs=20)
    r_b1_v2_gp, _ = col_pearson(Y_b1_pure, val_y, min_obs=20)
    r_b1_pms_gl, _ = col_pearson(partner_ms_pred, val_y, min_obs=20)
    r_b1_knn_gl, _ = col_pearson(KNN_b1_raw, val_y, min_obs=20)
    r0_unmasked_ws = r0_ws

    b1_strata = [
        ("All_Evaluable_Sites", elig_val),
        ("Seen_Sites_S0", m_s0),
        ("ZeroShot_Unseen_Sites_S1_S2", m_unseen),
        ("ZeroShot_ColdStart_Unseen_Parents_296", m_cold_parent),
        ("ZeroShot_Unseen_NonHomologous_lt30pct", m_unseen_lt30),
        ("DEV475_Locked_Parent_Decoupled_Sites", m_dev_decoupled),
        ("Kinase_Catalytic_T_Loop_DFG_APE", elig_val & is_act_tloop),
        ("Kinase_Activation_Loop_Exact", elig_val & is_act_exact),
        ("High_Function_Ochoa_gt0.5", m_ochoa_hi),
    ]
    exp_b1_rows: List[Dict[str, Any]] = []
    for st_lbl, sm in b1_strata:
        med_v2_ws, lo_v2, hi_v2, _, _ = boot_median_ci(r_b1_v2_ws[sm])
        med_0_ws = float(np.nanmedian(r0_unmasked_ws[sm]))
        med_0_gl = float(np.nanmedian(r0_glob[sm]))
        med_v2_gl = float(np.nanmedian(r_b1_v2_gl[sm]))
        med_v2_gp = float(np.nanmedian(r_b1_v2_gp[sm]))
        med_f0_ws = float(np.nanmedian(r_b1_f0_ws[sm]))
        med_knn_ws = float(np.nanmedian(r_b1_knn_ws[sm]))
        med_pco_ws = float(np.nanmedian(r_b1_pco_ws[sm]))
        med_pms_ws = float(np.nanmedian(r_b1_pms_ws[sm]))
        d_pms, d_pms_lo, d_pms_hi, win_pms = paired_diff_median_ci(r_b1_v2_ws[sm], r_b1_pms_ws[sm])
        _, _, _, win_pco = paired_diff_median_ci(r_b1_v2_ws[sm], r_b1_pco_ws[sm])

        exp_b1_rows.append({
            "stratum": st_lbl,
            "n_sites": int(sm.sum()),
            "unmasked_0pct_v2_within_study_r": round(med_0_ws, 4),
            "parent_100pct_masked_v2_within_study_r": round(med_v2_ws, 4),
            "parent_100pct_masked_v2_ws_ci95": f"[{lo_v2:.4f}, {hi_v2:.4f}]",
            "retention_vs_unmasked_ws_pct": round(100.0 * med_v2_ws / max(med_0_ws, 1e-6), 1),
            "parent_mrna_100pct_masked_r": 0.0000,
            "best_partner_gene_FIT_RNA_ws_r": round(med_pco_ws, 4),
            "best_partner_gene_FIT_MS_ws_r": round(med_pms_ws, 4),
            "parent_masked_FIT_kNN20_ws_r": round(med_knn_ws, 4),
            "parent_masked_F0_trans_teacher_ws_r": round(med_f0_ws, 4),
            "v2_minus_best_MS_partner_ws_diff": round(d_pms, 4),
            "v2_minus_best_MS_partner_ci95": f"[{d_pms_lo:.4f}, {d_pms_hi:.4f}]",
            "v2_beats_best_MS_partner_pct": round(100.0 * win_pms, 2),
            "v2_beats_best_RNA_partner_pct": round(100.0 * win_pco, 2),
            "unmasked_0pct_v2_global_r": round(med_0_gl, 4),
            "parent_100pct_masked_v2_global_cal_r": round(med_v2_gl, 4),
            "parent_100pct_masked_v2_global_pure_r": round(med_v2_gp, 4),
            "best_partner_gene_FIT_MS_global_r": round(float(np.nanmedian(r_b1_pms_gl[sm])), 4),
            "parent_masked_FIT_kNN20_global_r": round(float(np.nanmedian(r_b1_knn_gl[sm])), 4),
        })
    save_and_sync_tsv(pd.DataFrame(exp_b1_rows), out_dir, "tables/EXP_B1_10FOLD_PARENT_MASKING_STRATA.tsv")

    b1_cohort_rows = []
    for m_name, mat_b1 in (
        ("SCP2000_v2", Y_b1_cal),
        ("F0_Protein_Teacher", F0_b1_cal),
        ("Best_Partner_Gene_FIT_MS", partner_ms_pred),
        ("Best_Partner_Gene_FIT_RNA", partner_coexp_pred),
        ("Masked_FIT_kNN20", KNN_b1_raw),
        ("Parent_Gene_mRNA_Masked", np.zeros_like(Y_b1_cal)),
    ):
        for st_c in uniq_val_studies:
            ix_c = val_st == st_c
            if int(ix_c.sum()) >= 6:
                min_c = min(10, max(4, int(ix_c.sum()) // 2))
                rc_v, _ = col_pearson(mat_b1[ix_c], val_y[ix_c], min_obs=min_c)
                if np.isfinite(rc_v).sum() >= 50:
                    b1_cohort_rows.append({
                        "mask_mode": "ExpB1_100pct_Parent_Gene_Masked",
                        "method": m_name,
                        "cohort_id": st_c,
                        "is_unseen_cohort": study_is_unseen[st_c],
                        "n_tumors": int(ix_c.sum()),
                        "median_site_pearson_r": round(float(np.nanmedian(rc_v)), 4),
                    })
    save_and_sync_tsv(pd.DataFrame(b1_cohort_rows), out_dir, "tables/EXP_B1_PER_COHORT_39STUDIES.tsv")

    landmark_genes = {"EGFR", "ERBB2", "MAPK1", "MAPK3", "MAP2K1", "AKT1", "MTOR", "RPS6", "RPS6KB1", "EIF4EBP1", "RB1", "CDK1", "CDK2", "STAT1", "STAT3", "PTK2", "SRC", "CTNNB1", "JUN", "MYC", "CHEK1", "ATM"}
    rep_rows = []
    for j in np.flatnonzero(elig_val):
        if psym[j] in landmark_genes or is_act_tloop[j]:
            rep_rows.append({
                "site_key": skeys[j],
                "parent_gene": psym[j],
                "tier": tiers[j],
                "is_tloop": bool(is_act_tloop[j]),
                "n_tumors_obs": int(n_val_obs[j]),
                "unmasked_v2_ws_r": round(float(r0_unmasked_ws[j]), 4),
                "parent_100pct_masked_v2_ws_r": round(float(r_b1_v2_ws[j]), 4),
                "best_partner_gene_ws_r": round(float(r_b1_pms_ws[j]), 4),
                "parent_masked_knn20_ws_r": round(float(r_b1_knn_ws[j]), 4),
                "parent_100pct_masked_v2_global_r": round(float(r_b1_v2_gl[j]), 4),
            })
    save_and_sync_tsv(pd.DataFrame(rep_rows).sort_values("parent_100pct_masked_v2_ws_r", ascending=False), out_dir, "tables/EXP_B1_LANDMARK_SIGNALING_SITES.tsv")

    # =======================================================================
    # EXPERIMENT B2: 159 Pure Human Protein Kinases — Exact 1-by-1 100% Masking
    # =======================================================================
    kh_df = pd.read_csv(WS / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv", sep="\t")
    kh_set = set(kh_df["HGNC"].dropna().astype(str).str.strip().str.upper()) | set(kh_df.iloc[:, 0].dropna().astype(str).str.strip().str.upper())
    op_comm = pd.read_csv(WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv", sep="\t", low_memory=False)
    op_comm = op_comm[op_comm["modification"] == "phosphorylation"].copy()
    op_comm["sk"] = op_comm["substrate"].astype(str) + ":" + op_comm["residue_type"].astype(str) + op_comm["residue_offset"].astype(str)
    n_meas_site = val_obs.sum(axis=0)
    ksets_159: Dict[str, np.ndarray] = {}
    for k_sym, grp in op_comm.groupby(op_comm["enzyme_genesymbol"].astype(str).str.strip().str.upper()):
        if k_sym not in kh_set:
            continue
        idx_s = np.array(sorted({sk_to_idx[s] for s in grp["sk"] if s in sk_to_idx and n_meas_site[sk_to_idx[s]] >= 100}), dtype=np.int64)
        if len(idx_s) >= 5:
            ksets_159[k_sym] = idx_s
    kins_159 = sorted(ksets_159.keys())
    print(f"[{time.time()-t0:.1f}s] Exp B2 exact KinHub kinase count = {len(kins_159)} (expected 159).", flush=True)

    def ksea_from_sub_mat(sub_mat: np.ndarray, sub_obs: np.ndarray) -> np.ndarray:
        sub_ws = within_study_center(sub_mat, val_st, sub_obs)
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

    mrna0_full = make_parent_mrna_33k(val_rna, keep_all)
    val_rna_ws = within_study_center(val_dlfc_full, val_st)

    exp_b2_rows: List[Dict[str, Any]] = []
    for idx_k, k_sym in enumerate(kins_159):
        sub_cols = ksets_159[k_sym]
        sub_obs = val_obs[:, sub_cols]
        km_meas = ksea_from_sub_mat(val_y[:, sub_cols], sub_obs)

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

        # Mode 1: 100% Kinase-Own mRNA Masked (exact 1-by-1, slice sub_cols on GPU!)
        if k_gcol >= 0:
            keep_m1 = np.ones_like(val_rna, dtype=bool)
            keep_m1[:, k_gcol] = False
            y_m1_sub, f0_m1_sub = engine.forward_masked(keep_m1, site_cols=sub_cols)
            r_v2_m1 = corr_1d(ksea_from_sub_mat(y_m1_sub, sub_obs), km_meas)
            r_f0_m1 = corr_1d(ksea_from_sub_mat(f0_m1_sub, sub_obs), km_meas)
        else:
            r_v2_m1 = r_v2_0
            r_f0_m1 = corr_1d(ksea_from_sub_mat(out_0["F0_study_cal"][:, sub_cols], sub_obs), km_meas)

        # Mode 2: 100% Kinase-Own mRNA + ALL Substrate Parent Genes' mRNAs Simultaneously Masked (exact 1-by-1!)
        keep_m2 = np.ones_like(val_rna, dtype=bool)
        if forbid_g:
            keep_m2[:, np.asarray(sorted(forbid_g), dtype=np.int64)] = False
        y_m2_sub, f0_m2_sub = engine.forward_masked(keep_m2, site_cols=sub_cols)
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
        if (idx_k + 1) % 30 == 0 or (idx_k + 1) == len(kins_159):
            print(f"[{time.time()-t0:.1f}s] Exp B2 {idx_k+1}/{len(kins_159)} kinases complete.", flush=True)

    df_b2 = pd.DataFrame(exp_b2_rows)
    save_and_sync_tsv(df_b2, out_dir, "tables/EXP_B2_159_KINASES_MASKING.tsv")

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
        med_a, lo_a, hi_a, q25_a, q75_a = boot_median_ci(va, n_boot=2000)
        med_b, _, _, _, _ = boot_median_ci(vb_, n_boot=2000)
        df_m, d_lo, d_hi, wf = paired_diff_median_ci(va, vb_, n_boot=2000)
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
    save_and_sync_tsv(pd.DataFrame(b2_sum_rows), out_dir, "tables/EXP_B2_SUMMARY.tsv")

    # =======================================================================
    # EXPERIMENT C: Whole-Pathway Block 100% Masking across 7 Canonical Pathways
    # =======================================================================
    PATHWAY_BLOCKS: List[Tuple[str, List[str], List[str]]] = [
        ("MAPK_ERK_Cascade", ["EGFR", "ERBB2", "GRB2", "SOS1", "SOS2", "KRAS", "NRAS", "HRAS", "ARAF", "BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1", "RPS6KA2", "RPS6KA3", "DUSP1", "DUSP4", "DUSP6"], ["ARAF", "BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1", "RPS6KA3"]),
        ("PI3K_AKT_mTOR_Pathway", ["IGF1R", "INSR", "IRS1", "IRS2", "PIK3CA", "PIK3CB", "PIK3CD", "PIK3R1", "PIK3R2", "PTEN", "PDPK1", "AKT1", "AKT2", "AKT3", "TSC1", "TSC2", "RHEB", "MTOR", "RPTOR", "RICTOR", "AKT1S1", "RPS6KB1", "RPS6KB2", "RPS6", "EIF4EBP1", "GSK3A", "GSK3B", "FOXO1", "FOXO3"], ["AKT1", "AKT2", "AKT3", "PDPK1", "MTOR", "RPS6KB1", "GSK3A", "GSK3B"]),
        ("CellCycle_CDK_Mitotic_Checkpoints", ["CCND1", "CCND2", "CCND3", "CCNE1", "CCNE2", "CCNA2", "CCNB1", "CCNB2", "CDK1", "CDK2", "CDK4", "CDK6", "CDK7", "RB1", "RBL1", "RBL2", "E2F1", "WEE1", "PKMYT1", "CDC25A", "CDC25B", "CDC25C", "AURKA", "AURKB", "PLK1", "BUB1", "TTK"], ["CDK1", "CDK2", "CDK4", "CDK6", "CDK7", "WEE1", "AURKA", "AURKB", "PLK1", "BUB1", "TTK"]),
        ("DNA_Damage_Response_ATM_ATR_CHK", ["ATM", "ATR", "PRKDC", "CHEK1", "CHEK2", "BRCA1", "BRCA2", "TP53", "TP53BP1", "MDC1", "H2AX", "H2AFX", "RPA1", "RPA2", "NBN", "RAD50", "MRE11", "ATRIP", "TOPBP1", "CLSPN", "PPM1D"], ["ATM", "ATR", "PRKDC", "CHEK1", "CHEK2"]),
        ("JAK_STAT_Cytokine_Signaling", ["JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT2", "STAT3", "STAT4", "STAT5A", "STAT5B", "STAT6", "IL6R", "IL6ST", "IFNGR1", "IFNGR2", "IFNAR1", "IFNAR2", "SOCS1", "SOCS3", "PTPN1", "PTPN2", "PTPN6", "PTPN11", "SYK", "LCK", "LYN", "BTK"], ["JAK1", "JAK2", "JAK3", "TYK2", "SYK", "LCK", "LYN", "BTK"]),
        ("RTK_GrowthFactor_Hub", ["EGFR", "ERBB2", "ERBB3", "ERBB4", "MET", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "IGF1R", "INSR", "PDGFRA", "PDGFRB", "KIT", "FLT1", "KDR", "FLT3", "FLT4", "RET", "ALK", "AXL", "MERTK", "EPHA2", "EPHB2", "GAB1", "FRS2", "SHC1", "PLCG1"], ["EGFR", "ERBB2", "MET", "FGFR1", "IGF1R", "INSR", "PDGFRA", "PDGFRB", "KIT", "KDR", "FLT3", "RET", "ALK", "AXL", "EPHA2"]),
        ("Rho_ROCK_PAK_Cytoskeleton_Adhesion", ["RHOA", "RAC1", "CDC42", "ROCK1", "ROCK2", "PAK1", "PAK2", "PAK4", "LIMK1", "LIMK2", "CFL1", "MYLK", "MYH9", "PPP1R12A", "PTK2", "SRC", "FYN", "YES1", "ABL1", "PXN", "VCL", "CTNND1"], ["ROCK1", "ROCK2", "PAK1", "PAK2", "PAK4", "LIMK1", "PTK2", "SRC", "FYN", "YES1", "ABL1"]),
    ]

    kin_all_op_sites: Dict[str, Set[int]] = defaultdict(set)
    for _, r_op in op_comm.iterrows():
        sk_s = str(r_op["sk"])
        if sk_s in sk_to_idx:
            kin_all_op_sites[str(r_op["enzyme_genesymbol"]).strip().upper()].add(sk_to_idx[sk_s])

    exp_c_rows: List[Dict[str, Any]] = []
    exp_c_cohort_rows: List[Dict[str, Any]] = []

    for pw_name, seed_genes, core_kins in PATHWAY_BLOCKS:
        pw_site_set: Set[int] = set()
        for kg in core_kins:
            pw_site_set.update(kin_all_op_sites.get(kg.upper(), set()))
        seed_set_up = {g.upper() for g in seed_genes}
        for j, sym in enumerate(psym):
            if sym in seed_set_up:
                pw_site_set.add(j)
        pw_sites_eval = np.array(sorted(j for j in pw_site_set if elig_val[j]), dtype=np.int64)

        pw_all_genes_up = set(seed_set_up) | {psym[j] for j in pw_site_set}
        pw_gcols = np.array(sorted({g2i[g] for g in pw_all_genes_up if g in g2i}), dtype=np.int64)

        keep_pw = np.ones_like(val_rna, dtype=bool)
        keep_pw[:, pw_gcols] = False
        y_pw, _, f0_pw, _ = engine.forward_masked(keep_pw)
        knn_pw_raw, knn_pw_ws = knn_model.predict(val_rna, keep_pw, k=20, site_cols=pw_sites_eval)

        out_of_pw_mask = np.ones(len(genes_hgnc), dtype=bool)
        out_of_pw_mask[pw_gcols] = False
        allowed_out_g = np.flatnonzero(out_of_pw_mask)
        ym_pw_fit = (fy_0[:, pw_sites_eval] / fy_norm[:, pw_sites_eval]).astype(np.float32)
        c_out = (fit_ws_rna_z[:, allowed_out_g].astype(np.float32).T @ ym_pw_fit)
        best_pos_out = np.argmax(np.abs(c_out), axis=0)
        best_g_out = allowed_out_g[best_pos_out]
        best_sgn_out = np.where(c_out[best_pos_out, np.arange(len(pw_sites_eval))] >= 0, 1.0, -1.0).astype(np.float32)
        best_outgene_pred = val_dlfc_full[:, best_g_out] * best_sgn_out[None, :]

        r_pw_v2_ws, _ = col_pearson(within_study_center(y_pw[:, pw_sites_eval], val_st, val_obs[:, pw_sites_eval]), val_y_ws[:, pw_sites_eval], min_obs=20)
        r_pw_0_ws = r0_unmasked_ws[pw_sites_eval]
        r_pw_f0_ws, _ = col_pearson(within_study_center(f0_pw[:, pw_sites_eval], val_st, val_obs[:, pw_sites_eval]), val_y_ws[:, pw_sites_eval], min_obs=20)
        r_pw_knn_ws, _ = col_pearson(within_study_center(knn_pw_ws, val_st, val_obs[:, pw_sites_eval]), val_y_ws[:, pw_sites_eval], min_obs=20)
        r_pw_outg_ws, _ = col_pearson(within_study_center(best_outgene_pred, val_st, val_obs[:, pw_sites_eval]), val_y_ws[:, pw_sites_eval], min_obs=20)
        r_pw_v2_gl, _ = col_pearson(y_pw[:, pw_sites_eval], val_y[:, pw_sites_eval], min_obs=20)

        pw_kins_159 = [k for k in core_kins if k.upper() in ksets_159]
        ksea_rs_pw = [
            corr_1d(
                ksea_from_sub_mat(y_pw[:, ksets_159[k.upper()]], val_obs[:, ksets_159[k.upper()]]),
                ksea_from_sub_mat(val_y[:, ksets_159[k.upper()]], val_obs[:, ksets_159[k.upper()]]),
            )
            for k in pw_kins_159
        ]
        ksea_rs_0 = [
            corr_1d(
                ksea_from_sub_mat(out_0["Y"][:, ksets_159[k.upper()]], val_obs[:, ksets_159[k.upper()]]),
                ksea_from_sub_mat(val_y[:, ksets_159[k.upper()]], val_obs[:, ksets_159[k.upper()]]),
            )
            for k in pw_kins_159
        ]

        med_pw, lo_pw, hi_pw, _, _ = boot_median_ci(r_pw_v2_ws)
        d_og, d_og_lo, d_og_hi, win_og = paired_diff_median_ci(r_pw_v2_ws, r_pw_outg_ws)

        exp_c_rows.append({
            "pathway": pw_name,
            "n_masked_pathway_genes": len(pw_gcols),
            "n_evaluable_pathway_sites": len(pw_sites_eval),
            "n_evaluable_pathway_kinases": len(pw_kins_159),
            "unmasked_0pct_v2_within_study_site_r": round(float(np.nanmedian(r_pw_0_ws)), 4),
            "pathway_100pct_masked_v2_within_study_site_r": round(med_pw, 4),
            "pathway_100pct_masked_v2_ws_ci95": f"[{lo_pw:.4f}, {hi_pw:.4f}]",
            "site_retention_vs_unmasked_pct": round(100.0 * med_pw / max(float(np.nanmedian(r_pw_0_ws)), 1e-6), 1),
            "in_pathway_mrna_100pct_masked_r": 0.0000,
            "best_out_of_pathway_single_gene_FIT_ws_r": round(float(np.nanmedian(r_pw_outg_ws)), 4),
            "pathway_masked_FIT_kNN20_ws_r": round(float(np.nanmedian(r_pw_knn_ws)), 4),
            "pathway_masked_F0_trans_teacher_ws_r": round(float(np.nanmedian(r_pw_f0_ws)), 4),
            "v2_minus_best_outgene_ws_diff": round(d_og, 4),
            "v2_minus_best_outgene_ci95": f"[{d_og_lo:.4f}, {d_og_hi:.4f}]",
            "v2_beats_best_outgene_site_pct": round(100.0 * win_og, 2),
            "unmasked_pathway_kinases_KSEA_r_median": round(float(np.nanmedian(ksea_rs_0)), 4) if ksea_rs_0 else float("nan"),
            "pathway_100pct_masked_kinases_KSEA_r_median": round(float(np.nanmedian(ksea_rs_pw)), 4) if ksea_rs_pw else float("nan"),
            "pathway_100pct_masked_v2_global_site_r": round(float(np.nanmedian(r_pw_v2_gl)), 4),
        })

        for m_nm, mat_sub in (
            ("SCP2000_v2", y_pw[:, pw_sites_eval]),
            ("Best_OutOfPathway_Gene", best_outgene_pred),
            ("Masked_FIT_kNN20", knn_pw_raw),
            ("F0_Protein_Teacher", f0_pw[:, pw_sites_eval]),
        ):
            for st_c in uniq_val_studies:
                ix_c = val_st == st_c
                if int(ix_c.sum()) >= 6:
                    min_c = min(10, max(4, int(ix_c.sum()) // 2))
                    rc_v, _ = col_pearson(mat_sub[ix_c], val_y[ix_c][:, pw_sites_eval], min_obs=min_c)
                    if np.isfinite(rc_v).sum() >= 15:
                        exp_c_cohort_rows.append({
                            "pathway": pw_name,
                            "method": m_nm,
                            "cohort_id": st_c,
                            "is_unseen_cohort": study_is_unseen[st_c],
                            "n_tumors": int(ix_c.sum()),
                            "median_site_pearson_r": round(float(np.nanmedian(rc_v)), 4),
                        })
        print(f"[{time.time()-t0:.1f}s] Exp C {pw_name} ({len(pw_gcols)}g/{len(pw_sites_eval)}s): v2 ws_r={med_pw:.4f}, KSEA_r={exp_c_rows[-1]['pathway_100pct_masked_kinases_KSEA_r_median']:.4f}", flush=True)

    save_and_sync_tsv(pd.DataFrame(exp_c_rows), out_dir, "tables/EXP_C_7PATHWAYS_BLOCK_MASKING.tsv")
    save_and_sync_tsv(pd.DataFrame(exp_c_cohort_rows), out_dir, "tables/EXP_C_PER_COHORT_39STUDIES.tsv")

    # =======================================================================
    # EXPERIMENT D: Zero-Shot Unseen Sites / Unseen Cohorts, ESM-2 UMAP & Sentinels
    # =======================================================================
    seen_cohort_rows = np.isin(val_st, list(fit_st_set))
    unseen_cohort_rows = ~seen_cohort_rows

    d1_rows: List[Dict[str, Any]] = []
    cond_mats_d1 = [
        ("0pct_Unmasked", out_0["Y"], keep_all),
        ("50pct_Random_Gene_Masked", cached_dropout_outs[0.50]["Y"], cached_dropout_outs[0.50]["keep_m"]),
        ("80pct_Random_Gene_Masked", cached_dropout_outs[0.80]["Y"], cached_dropout_outs[0.80]["keep_m"]),
        ("90pct_Random_Gene_Masked", cached_dropout_outs[0.90]["Y"], cached_dropout_outs[0.90]["keep_m"]),
        ("100pct_Parent_Gene_Masked_B1", Y_b1_cal, np.zeros_like(val_rna, dtype=bool)),
    ]
    for cond_lbl, y_mat_d, km_d in cond_mats_d1:
        _, knn_ws_d = knn_model.predict(val_rna, km_d, k=20) if "Parent_Gene" not in cond_lbl else (KNN_b1_raw, KNN_b1_ws)
        mrna_d = make_parent_mrna_33k(val_rna, km_d) if "Parent_Gene" not in cond_lbl else np.zeros_like(y_mat_d)
        y_ws_d = within_study_center(y_mat_d, val_st, val_obs)
        k_ws_d = within_study_center(knn_ws_d, val_st, val_obs)
        m_ws_d = within_study_center(mrna_d, val_st, val_obs)

        for cohort_split, row_sel in [
            ("All_39_Cohorts_n793", np.ones(len(val_rna), dtype=bool)),
            ("SeenStudy_31_Cohorts_n627", seen_cohort_rows),
            ("ZeroShot_Unseen_8_Cohorts_n166", unseen_cohort_rows),
        ]:
            min_o_d = 20 if row_sel.sum() > 200 else 10
            rv2_s, _ = col_pearson(y_ws_d[row_sel], val_y_ws[row_sel], min_obs=min_o_d)
            rkn_s, _ = col_pearson(k_ws_d[row_sel], val_y_ws[row_sel], min_obs=min_o_d)
            rmr_s, _ = col_pearson(m_ws_d[row_sel], val_y_ws[row_sel], min_obs=min_o_d)
            rv2_gl, _ = col_pearson(y_mat_d[row_sel], val_y[row_sel], min_obs=min_o_d)

            for site_grp, s_mask in [
                ("Seen_Sites_S0", tiers == "S0"),
                ("ZeroShot_Unseen_Sites_S1_S2", (tiers == "S1") | (tiers == "S2")),
                ("ZeroShot_ColdStart_Unseen_Parents_296", ~site_in_s0p),
                ("ZeroShot_Unseen_NonHomologous_lt30pct", ((tiers == "S1") | (tiers == "S2")) & (site_id_ex < 30.0)),
            ]:
                ok_g = s_mask & np.isfinite(rv2_s)
                med_v2, lo_v2, hi_v2, _, _ = boot_median_ci(rv2_s[ok_g], n_boot=500)
                d1_rows.append({
                    "mask_condition": cond_lbl,
                    "cohort_split": cohort_split,
                    "n_tumors": int(row_sel.sum()),
                    "site_stratum": site_grp,
                    "n_evaluable_sites": int(ok_g.sum()),
                    "v2_within_study_r_median": round(med_v2, 4),
                    "v2_within_study_r_ci95": f"[{lo_v2:.4f}, {hi_v2:.4f}]",
                    "FIT_kNN20_within_study_r_median": round(float(np.nanmedian(rkn_s[ok_g])), 4) if np.isfinite(rkn_s[ok_g]).any() else 0.0000,
                    "parent_mrna_within_study_r_median": round(float(np.nanmedian(rmr_s[ok_g])), 4) if np.isfinite(rmr_s[ok_g]).any() else 0.0000,
                    "v2_global_r_median": round(float(np.nanmedian(rv2_gl[ok_g])), 4),
                })
    save_and_sync_tsv(pd.DataFrame(d1_rows), out_dir, "tables/EXP_D1_ZEROSHOT_UNSEEN_SITES_AND_COHORTS.tsv")

    # D3: Sentinel Assimilation (`K = 0, 3, 6, 12, 20`) under 0%, 50%, 80%, 90% RNA Dropout (run BEFORE UMAP, then free cached_dropout_outs!)
    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
    ptm_val_zero = np.where(val_obs, val_y_raw, 0.0).astype(np.float32)
    d3_rows: List[Dict[str, Any]] = []

    for rna_drop in (0.0, 0.50, 0.80, 0.90):
        c_out = cached_dropout_outs[rna_drop]
        seed_fd_d = c_out["seed_fd"]
        f_ens_d = c_out["F"].astype(np.float64)

        for panel_type, sents_top20, seed_key in (
            ("Global_MS_S0_Sentinels", bundle["locked_global_sentinels_top20"], "assim_global"),
            ("Clinical_RPPA62_Sentinels", bundle["locked_rppa_sentinels_top20"], "assim_rppa"),
        ):
            for k_val in bundle["sentinel_k_grid"]:
                k_i = int(k_val)
                sk_idx = list(sents_top20[:k_i])
                d_post_seeds = [
                    assimilate_sentinel_sites(
                        seed_fd_d[si]["D"], ptm_val_zero, seed_fd_d[si]["F"], val_obs, sk_idx, p22_seeds[si][seed_key]
                    )
                    for si in range(len(p22_seeds))
                ]
                y_post = (f_ens_d + np.mean(d_post_seeds, axis=0).astype(np.float64)).astype(np.float32)
                y_post_ws = within_study_center(y_post, val_st, val_obs)
                r_post_ws, _ = col_pearson(y_post_ws, val_y_ws, min_obs=20)
                r_post_gl, _ = col_pearson(y_post, val_y, min_obs=20)

                eval_non_sent = elig_val.copy()
                eval_pdisj = elig_val.copy()
                if sk_idx:
                    eval_non_sent[np.asarray(sk_idx, dtype=np.int64)] = False
                    sent_pids = set(int(scored_pids[i]) for i in sk_idx)
                    eval_pdisj[np.isin(scored_pids, list(sent_pids))] = False

                for scope_lbl, sm_d3 in [("All_NonSentinel_Sites", eval_non_sent), ("Strict_Parent_Disjoint", eval_pdisj)]:
                    pat_r_ws = row_pearson(y_post_ws[:, sm_d3], val_y_ws[:, sm_d3], min_obs=50)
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
    save_and_sync_tsv(pd.DataFrame(d3_rows), out_dir, "tables/EXP_D3_SENTINEL_ASSIMILATION_CURVE.tsv")
    cached_dropout_outs.clear()
    gc.collect()
    print(f"[{time.time()-t0:.1f}s] Exp D1 & D3 Sentinel Assimilation complete.", flush=True)

    # D2: Frozen ESM-2 L22 (`1,280-D`) & Site-Tower (`static_sc` `64-D`) UMAP + Nearest-Seen Similarity Decay
    import umap
    esm2_sc = ds.esm2_mid_z[ds.scored_site_indices].astype(np.float32)
    static_sc_ens = np.mean([ps["base_sb"]["static_sc"].detach().cpu().numpy().astype(np.float32) for ps in p22_seeds], axis=0)

    esm_norm = esm2_sc / np.maximum(np.linalg.norm(esm2_sc, axis=1, keepdims=True), 1e-12)
    s0_idx_all = np.flatnonzero(tiers == "S0")
    esm_s0_t = torch.from_numpy(esm_norm[s0_idx_all]).to(dev)
    s0_p_arr = psym_arr[s0_idx_all]
    max_esm_cos_s0_excl_self_parent = np.zeros(len(skeys), dtype=np.float32)
    for c0 in range(0, len(skeys), 2048):
        c1 = min(c0 + 2048, len(skeys))
        q_t = torch.from_numpy(esm_norm[c0:c1]).to(dev)
        sim_c = (q_t @ esm_s0_t.T).cpu().numpy()
        for loc_j, glob_j in enumerate(range(c0, c1)):
            sim_c[loc_j, s0_p_arr == psym_arr[glob_j]] = -2.0
            max_esm_cos_s0_excl_self_parent[glob_j] = float(np.max(sim_c[loc_j]))

    print(f"[{time.time()-t0:.1f}s] Running UMAP on 32,712 evaluable ESM-2 L22 & Site-Tower embeddings...", flush=True)
    eval_idx = np.flatnonzero(elig_val)
    um_esm = umap.UMAP(n_neighbors=30, min_dist=0.15, metric="cosine", random_state=42).fit_transform(esm_norm[eval_idx])
    st_norm = static_sc_ens / np.maximum(np.linalg.norm(static_sc_ens, axis=1, keepdims=True), 1e-12)
    um_twr = umap.UMAP(n_neighbors=30, min_dist=0.15, metric="cosine", random_state=42).fit_transform(st_norm[eval_idx])

    res_types = [re.sub(r"[^STY]", "", sk.split(":", 1)[1])[:1] or "S" for sk in np.asarray(skeys)[eval_idx]]
    df_umap = pd.DataFrame({
        "site_index": eval_idx,
        "site_key": np.asarray(skeys)[eval_idx],
        "parent_gene": psym_arr[eval_idx],
        "tier": tiers[eval_idx],
        "seen_status": np.where(tiers[eval_idx] == "S0", "Seen_S0", "ZeroShot_Unseen_S1S2"),
        "is_cold_parent": (~site_in_s0p)[eval_idx],
        "residue_type": res_types,
        "max_blast_homolog_excl_self_pct": np.round(site_id_ex[eval_idx], 2),
        "max_esm2_cos_to_S0_excl_self_parent": np.round(max_esm_cos_s0_excl_self_parent[eval_idx], 4),
        "esm2_umap_1": np.round(um_esm[:, 0], 4),
        "esm2_umap_2": np.round(um_esm[:, 1], 4),
        "sitetower_umap_1": np.round(um_twr[:, 0], 4),
        "sitetower_umap_2": np.round(um_twr[:, 1], 4),
        "unmasked_v2_ws_r": np.round(r0_unmasked_ws[eval_idx], 4),
        "parent_100pct_masked_B1_v2_ws_r": np.round(r_b1_v2_ws[eval_idx], 4),
        "unmasked_v2_global_r": np.round(r0_glob[eval_idx], 4),
    })
    save_and_sync_tsv(df_umap, out_dir, "umap/EXP_D2_SITE_EMBEDDINGS_UMAP.tsv.gz")

    q_edges = np.quantile(max_esm_cos_s0_excl_self_parent[m_unseen], [0.0, 0.25, 0.50, 0.75, 1.0])
    d2_sim_rows = []
    for qi in range(4):
        lo_q, hi_q = float(q_edges[qi]), float(q_edges[qi + 1])
        for grp_lbl, base_m in [("Seen_S0", m_s0), ("ZeroShot_Unseen_S1S2", m_unseen)]:
            if qi < 3:
                bm = base_m & (max_esm_cos_s0_excl_self_parent >= (lo_q if qi > 0 else -2.0)) & (max_esm_cos_s0_excl_self_parent < hi_q)
            else:
                bm = base_m & (max_esm_cos_s0_excl_self_parent >= lo_q)
            if int(bm.sum()) >= 10:
                d2_sim_rows.append({
                    "axis": "ESM2_L22_Nearest_S0_Cosine_Quartile",
                    "bin": f"Q{qi+1} [{lo_q:.3f}, {hi_q:.3f}]",
                    "seen_status": grp_lbl,
                    "n_sites": int(bm.sum()),
                    "unmasked_v2_ws_r_median": round(float(np.nanmedian(r0_unmasked_ws[bm])), 4),
                    "parent_100pct_masked_B1_ws_r_median": round(float(np.nanmedian(r_b1_v2_ws[bm])), 4),
                    "unmasked_v2_global_r_median": round(float(np.nanmedian(r0_glob[bm])), 4),
                })
    for b_lbl, hm in [("<30%_NonHomologous", site_id_ex < 30.0), ("30-50%_Superfamily", (site_id_ex >= 30.0) & (site_id_ex <= 50.0)), (">50%_CloseParalog", site_id_ex > 50.0)]:
        for grp_lbl, base_m in [("Seen_S0", m_s0), ("ZeroShot_Unseen_S1S2", m_unseen)]:
            bm = base_m & hm
            if int(bm.sum()) >= 10:
                d2_sim_rows.append({
                    "axis": "BLAST_Sequence_Identity_Excl_Self",
                    "bin": b_lbl,
                    "seen_status": grp_lbl,
                    "n_sites": int(bm.sum()),
                    "unmasked_v2_ws_r_median": round(float(np.nanmedian(r0_unmasked_ws[bm])), 4),
                    "parent_100pct_masked_B1_ws_r_median": round(float(np.nanmedian(r_b1_v2_ws[bm])), 4),
                    "unmasked_v2_global_r_median": round(float(np.nanmedian(r0_glob[bm])), 4),
                })
    save_and_sync_tsv(pd.DataFrame(d2_sim_rows), out_dir, "tables/EXP_D2_SIMILARITY_DECAY.tsv")

    df_a = pd.DataFrame(exp_a_rows)
    df_b1 = pd.DataFrame(exp_b1_rows)
    df_c = pd.DataFrame(exp_c_rows)
    df_d3 = pd.DataFrame(d3_rows)

    def _get_a(rt: int, m: str, col: str) -> float:
        sub = df_a[(df_a["mask_rate_pct"] == rt) & (df_a["method"] == m)]
        return float(sub[col].iloc[0]) if len(sub) else float("nan")

    metrics = {
        "bundle_sha8": b_sha[:8],
        "n_val_tumors": 793,
        "n_evaluable_sites": int(elig_val.sum()),
        "single_pass_sec": round(dt_single_pass, 2),
        "expA_0pct_v2_ws_r": _get_a(0, "SCP2000_v2", "within_study_site_r_median"),
        "expA_0pct_v2_global_r": _get_a(0, "SCP2000_v2", "global_793_official_cal_site_r"),
        "expA_50pct_v2_ws_r": _get_a(50, "SCP2000_v2", "within_study_site_r_median"),
        "expA_50pct_mrna_ws_r": _get_a(50, "Parent_Gene_mRNA", "within_study_site_r_median"),
        "expA_80pct_v2_ws_r": _get_a(80, "SCP2000_v2", "within_study_site_r_median"),
        "expA_80pct_knn20_ws_r": _get_a(80, "Masked_FIT_kNN20", "within_study_site_r_median"),
        "expA_90pct_v2_ws_r": _get_a(90, "SCP2000_v2", "within_study_site_r_median"),
        "expA_95pct_v2_ws_r": _get_a(95, "SCP2000_v2", "within_study_site_r_median"),
        "expA_100pct_v2_ws_r": _get_a(100, "SCP2000_v2", "within_study_site_r_median"),
        "expB1_parent100pct_all32712_v2_ws_r": float(df_b1.loc[df_b1["stratum"] == "All_Evaluable_Sites", "parent_100pct_masked_v2_within_study_r"].iloc[0]),
        "expB1_parent100pct_all32712_partner_ws_r": float(df_b1.loc[df_b1["stratum"] == "All_Evaluable_Sites", "best_partner_gene_FIT_MS_ws_r"].iloc[0]),
        "expB1_parent100pct_decoupled4568_v2_ws_r": float(df_b1.loc[df_b1["stratum"] == "DEV475_Locked_Parent_Decoupled_Sites", "parent_100pct_masked_v2_within_study_r"].iloc[0]),
        "expB1_parent100pct_tloop161_v2_ws_r": float(df_b1.loc[df_b1["stratum"] == "Kinase_Catalytic_T_Loop_DFG_APE", "parent_100pct_masked_v2_within_study_r"].iloc[0]),
        "expB2_159kin_unmasked_v2_r": float(df_b2["unmasked_v2_KSEA_r"].median()),
        "expB2_159kin_mode1_own_masked_v2_r": float(df_b2["mode1_100pct_kinase_masked_v2_KSEA_r"].median()),
        "expB2_159kin_mode2_kin_and_sub_masked_v2_r": float(df_b2["mode2_100pct_kinase_and_substrates_masked_v2_KSEA_r"].median()),
        "expC_7pathways_100pct_masked_site_ws_r_median": round(float(df_c["pathway_100pct_masked_v2_within_study_site_r"].median()), 4),
        "expC_7pathways_100pct_masked_ksea_r_median": round(float(df_c["pathway_100pct_masked_kinases_KSEA_r_median"].median()), 4),
        "expD3_sentinel_k20_pdisj_0pct_pat_r": float(df_d3[(df_d3["rna_mask_rate_pct"] == 0) & (df_d3["sentinel_panel"] == "Global_MS_S0_Sentinels") & (df_d3["k_sentinels"] == 20) & (df_d3["eval_scope"] == "Strict_Parent_Disjoint")]["per_patient_793_within_study_r_median"].iloc[0]),
        "expD3_sentinel_k20_pdisj_80pct_pat_r": float(df_d3[(df_d3["rna_mask_rate_pct"] == 80) & (df_d3["sentinel_panel"] == "Global_MS_S0_Sentinels") & (df_d3["k_sentinels"] == 20) & (df_d3["eval_scope"] == "Strict_Parent_Disjoint")]["per_patient_793_within_study_r_median"].iloc[0]),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if PERM_OUT_DIR.parent.is_dir() and out_dir.resolve() != PERM_OUT_DIR.resolve():
        shutil.copy2(out_dir / "metrics.json", PERM_OUT_DIR / "metrics.json")

    print(f"[{time.time()-t0:.1f}s] ALL 4 VIRTUES MASKING EXPERIMENTS COMPLETE! Metrics:\n{json.dumps(metrics, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
