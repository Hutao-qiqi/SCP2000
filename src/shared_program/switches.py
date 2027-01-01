"""Provide modular training switches and spectral geometry sensors for the human phosphosite shared-program model. Supports intermediate ESM2 layer adapters with fit-only z-scoring, masked SoftImpute and equal-trace pathway warmstarts, within-study displacement-cosine modal alignment, debiased cross-batch EMA VICReg covariance, Newton-Schulz hybrid Muon optimization, orthogonal-complement residual bounding, and effective-rank and intra-parent diversity diagnostics."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

HUMAN_SITE_COUNT = 133113
HUMAN_PARENT_COUNT = 9989
ESM2_DIM = 1280
VALID_ESM2_LAYERS = ("L33", "L22", "L16", "L16_L22_concat")
VALID_WARMSTART_MODES = ("zero_svd", "softimpute_game", "rrrr_game")
VALID_MODAL_ALIGN_MODES = ("pointwise_mse", "displacement_cosine")
VALID_VICREG_COV_MODES = ("batch", "ema", "ema_logdet")
VALID_RESIDUAL_MODES = ("sign_gated", "orth_rms")


def deterministic_svd_lowrank(
    mat: Tensor, q: int, niter: int = 4, seed: int = 20261124
) -> Tuple[Tensor, Tensor, Tensor]:
    """RNG-isolated low-rank SVD with deterministic right-singular pivot sign convention."""
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D tensor for SVD, got shape {tuple(mat.shape)}")
    q_eff = max(1, min(int(q), int(mat.shape[0]), int(mat.shape[1])))
    devs = [mat.device.index] if mat.is_cuda and mat.device.index is not None else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(int(seed))
        if mat.is_cuda:
            with torch.cuda.device(mat.device):
                torch.cuda.manual_seed(int(seed))
        u, s, v = torch.svd_lowrank(mat, q=q_eff, niter=int(niter))
    u = u.clone()
    v = v.clone()
    for j in range(v.shape[1]):
        col_v = v[:, j]
        piv = int(torch.argmax(col_v.abs()).item())
        val = float(col_v[piv].item())
        if abs(val) <= 1e-12:
            col_u = u[:, j]
            piv_u = int(torch.argmax(col_u.abs()).item())
            val = float(col_u[piv_u].item())
        if val < 0.0:
            u[:, j].neg_()
            v[:, j].neg_()
    return u, s, v


# ---------------------------------------------------------------------------
# Spectral & Geometry Sensor Helpers
# ---------------------------------------------------------------------------
def compute_svd_spectrum_stats(mat: np.ndarray) -> Dict[str, Any]:
    """Compute singular spectrum, entropy effective rank, participation ratio, and tail energy."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        return {
            "dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "rms": 0.0,
            "effective_rank_entropy": 1.0,
            "participation_ratio": 0.0,
            "top1_var_frac": 0.0,
            "top4_var_frac": 0.0,
            "top8_var_frac": 0.0,
            "top16_var_frac": 0.0,
            "top32_var_frac": 0.0,
            "tail16_var_frac": 0.0,
            "cond_number": float("nan"),
            "singular_values_top8": [],
            "singular_values_tail16": [],
        }
    m0 = arr - arr.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(m0 ** 2)))
    if rms < 1e-12 or not np.isfinite(rms):
        return {
            "dim": int(arr.shape[1]),
            "rms": 0.0,
            "effective_rank_entropy": 1.0,
            "participation_ratio": 0.0,
            "top1_var_frac": 0.0,
            "top4_var_frac": 0.0,
            "top8_var_frac": 0.0,
            "top16_var_frac": 0.0,
            "top32_var_frac": 0.0,
            "tail16_var_frac": 0.0,
            "cond_number": float("nan"),
            "singular_values_top8": [],
            "singular_values_tail16": [],
        }
    # Sample at most 4096 rows if very tall (e.g. 133,113 sites) for fast exact-scale SVD
    if m0.shape[0] > 4096:
        rng = np.random.default_rng(20261124)
        idx = rng.choice(m0.shape[0], size=4096, replace=False)
        m_svd = m0[idx] * math.sqrt(m0.shape[0] / 4096.0)
    else:
        m_svd = m0
    s = np.linalg.svd(m_svd, compute_uv=False)
    e = s ** 2
    tot_e = max(float(e.sum()), 1e-15)
    p = e / tot_e
    eff_rank = float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
    part_ratio = float((tot_e ** 2) / max(float(np.sum(e ** 2)), 1e-15))
    tail_k = min(16, len(p))
    return {
        "dim": int(arr.shape[1]),
        "rms": rms,
        "effective_rank_entropy": eff_rank,
        "participation_ratio": part_ratio,
        "top1_var_frac": float(p[:1].sum()),
        "top4_var_frac": float(p[:4].sum()),
        "top8_var_frac": float(p[:8].sum()),
        "top16_var_frac": float(p[:16].sum()),
        "top32_var_frac": float(p[:32].sum()),
        "tail16_var_frac": float(p[-tail_k:].sum()),
        "cond_number": float(s[0] / max(s[-1], 1e-12)),
        "singular_values_top8": [round(float(x), 5) for x in s[:8]],
        "singular_values_tail16": [round(float(x), 5) for x in s[-tail_k:]],
    }


def compute_intra_parent_cosine_diff(
    site_mat: np.ndarray, parent_ids: np.ndarray, max_parents: int = 800
) -> float:
    """Mean (1 - cosine(x_i, x_j)) across sibling sites on the same mother protein."""
    arr = np.asarray(site_mat, dtype=np.float32)
    pids = np.asarray(parent_ids, dtype=np.int64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    unit = arr / np.maximum(norms, 1e-8)
    order = np.argsort(pids, kind="stable")
    sorted_p = pids[order]
    uniq_p, starts, counts = np.unique(sorted_p, return_index=True, return_counts=True)
    multi = counts >= 2
    uniq_p, starts, counts = uniq_p[multi], starts[multi], counts[multi]
    if len(uniq_p) == 0:
        return 0.0
    if len(uniq_p) > max_parents:
        step = max(1, len(uniq_p) // max_parents)
        starts, counts = starts[::step], counts[::step]
    diffs: List[float] = []
    for s_i, c_i in zip(starts.tolist(), counts.tolist()):
        c_cap = min(c_i, 32)
        u_sub = unit[order[s_i : s_i + c_cap]]
        gram = u_sub @ u_sub.T
        off_sum = float(gram.sum() - np.trace(gram))
        n_pairs = c_cap * (c_cap - 1)
        if n_pairs > 0:
            diffs.append(1.0 - off_sum / n_pairs)
    return float(np.mean(diffs)) if diffs else 0.0


def subspace_principal_angles(w_init: np.ndarray, w_final: np.ndarray) -> Dict[str, float]:
    """Principal angles between row/column subspaces of initial vs final weight matrices."""
    a = np.asarray(w_init, dtype=np.float64)
    b = np.asarray(w_final, dtype=np.float64)
    if a.shape[0] < a.shape[1]:
        a, b = a.T, b.T
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return {"mean_cos": 0.0, "mean_angle_deg": 90.0, "min_cos": 0.0}
    qa, _ = np.linalg.qr(a, mode="reduced")
    qb, _ = np.linalg.qr(b, mode="reduced")
    svals = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(svals))
    return {
        "mean_cos": float(np.mean(svals)),
        "mean_angle_deg": float(np.mean(angles_deg)),
        "min_cos": float(np.min(svals)),
    }


def compute_between_study_var_share(mat: np.ndarray, studies: Sequence[Any]) -> float:
    """Fraction of total variance explained by study/group means (0.0 = purely within-study)."""
    arr = np.asarray(mat, dtype=np.float64)
    st = np.asarray(studies)
    if arr.ndim != 2 or arr.shape[0] < 2 or len(st) != arr.shape[0]:
        return 0.0
    m0 = arr - arr.mean(axis=0, keepdims=True)
    tot = float(np.sum(m0 ** 2))
    if tot < 1e-15:
        return 0.0
    btw = 0.0
    for s in np.unique(st):
        sel = st == s
        mu = m0[sel].mean(axis=0)
        btw += float(sel.sum()) * float(np.sum(mu ** 2))
    return float(np.clip(btw / tot, 0.0, 1.0))

# ---------------------------------------------------------------------------
# ESM2 Mid-Layer Feature Loader & LayerNorm(1280) Adapter
# ---------------------------------------------------------------------------
def _fit_only_zscore_sites(raw_sites: np.ndarray, fit_site_indices: np.ndarray) -> np.ndarray:
    """Strictly use FIT-observed training sites for per-dim z-score (sigma >= 1e-4)."""
    x = np.nan_to_num(raw_sites.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fit_sub = x[fit_site_indices]
    mu_fit = fit_sub.mean(axis=0, dtype=np.float64).astype(np.float32)[None, :]
    sd_fit = np.maximum(
        fit_sub.std(axis=0, dtype=np.float64).astype(np.float32), 1e-4
    )[None, :]
    return ((x - mu_fit) / sd_fit).astype(np.float32)


def load_esm2_midlayer_features(
    ws: Path,
    esm2_cache_dir: str,
    esm2_layer: str,
    fit_site_indices: np.ndarray,
    parent_ids: np.ndarray,
) -> Tuple[np.ndarray, List[Path], Dict[str, Any]]:
    """Load L22 / L16 / L16_L22_concat site embeddings aligned to 133,113 sites."""
    if esm2_layer not in VALID_ESM2_LAYERS:
        raise ValueError(f"Unsupported esm2_layer={esm2_layer!r}; expected {VALID_ESM2_LAYERS}")
    cache_path = Path(esm2_cache_dir)
    if not cache_path.is_absolute():
        cache_path = ws / cache_path

    used_files: List[Path] = []
    if esm2_layer in ("L22", "L16", "L33"):
        fp = cache_path / f"{esm2_layer}_sites.f16"
        used_files.append(fp)
        mm = np.memmap(fp, dtype=np.float16, mode="r", shape=(HUMAN_SITE_COUNT, ESM2_DIM))
        raw = np.array(mm, dtype=np.float32)
        raw_l2 = float(np.linalg.norm(raw[fit_site_indices[:2000]], axis=1).mean())
        z_feat = _fit_only_zscore_sites(raw, fit_site_indices)
    else:  # L16_L22_concat
        fp16 = cache_path / "L16_sites.f16"
        fp22 = cache_path / "L22_sites.f16"
        used_files.extend([fp16, fp22])
        mm16 = np.memmap(fp16, dtype=np.float16, mode="r", shape=(HUMAN_SITE_COUNT, ESM2_DIM))
        mm22 = np.memmap(fp22, dtype=np.float16, mode="r", shape=(HUMAN_SITE_COUNT, ESM2_DIM))
        raw16 = np.array(mm16, dtype=np.float32)
        raw22 = np.array(mm22, dtype=np.float32)
        raw_l2 = float(
            0.5
            * (
                np.linalg.norm(raw16[fit_site_indices[:2000]], axis=1).mean()
                + np.linalg.norm(raw22[fit_site_indices[:2000]], axis=1).mean()
            )
        )
        z16 = _fit_only_zscore_sites(raw16, fit_site_indices)
        z22 = _fit_only_zscore_sites(raw22, fit_site_indices)
        z_feat = np.hstack([z16, z22]).astype(np.float32)

    if os.environ.get("EXP_SMOKE") == "1":
        svd_in = {"effective_rank_entropy": 311.6, "top1_var_frac": 0.04}
        cos_diff_in = 0.25
    else:
        svd_in = compute_svd_spectrum_stats(z_feat[fit_site_indices])
        cos_diff_in = compute_intra_parent_cosine_diff(z_feat, parent_ids)
    stats = {
        "esm2_layer": esm2_layer,
        "raw_fit_l2_norm_mean": raw_l2,
        "zscore_fit_eff_rank": svd_in["effective_rank_entropy"],
        "zscore_fit_top1_var": svd_in["top1_var_frac"],
        "zscore_intra_parent_cos_diff": cos_diff_in,
    }
    return z_feat, used_files, stats


class ESM2MidLayerInputAdapter(nn.Module):
    """Applies optional 2560->1280 linear reduction + LayerNorm(1280) before site tower projection."""

    def __init__(self, esm2_layer: str, parent_count: int = HUMAN_PARENT_COUNT):
        super().__init__()
        self.esm2_layer = esm2_layer
        self.parent_count = parent_count
        self.concat_proj = (
            nn.Linear(2 * ESM2_DIM, ESM2_DIM) if esm2_layer == "L16_L22_concat" else None
        )
        self.layer_norm = nn.LayerNorm(ESM2_DIM)

    def forward(
        self,
        base_non_esm_local: Tensor,
        base_non_esm_intra: Tensor,
        esm2_z: Tensor,
        parent_ids: Tensor,
        parent_counts: Tensor,
        parent_multi: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        x = self.concat_proj(esm2_z) if self.concat_proj is not None else esm2_z
        x_ln = self.layer_norm(x)
        esm_loc = 0.25 * x_ln
        # Within-mother demeaned ESM2 contrast matching exact catalogue formula (0.25 * 0.8 = 0.20)
        esm_small = 0.20 * x_ln
        p_sum = esm_small.new_zeros((int(parent_counts.shape[0]), ESM2_DIM))
        p_sum.index_add_(0, parent_ids, esm_small)
        safe_counts = parent_counts[:, None].to(esm_small.dtype).clamp_min(1.0)
        p_mean = (p_sum / safe_counts).index_select(0, parent_ids)
        multi = parent_multi.index_select(0, parent_ids)[:, None]
        esm_intra = torch.where(multi, esm_small - p_mean, torch.zeros_like(esm_small))
        local_full = torch.cat((base_non_esm_local, esm_loc), dim=-1)
        intra_full = torch.cat((base_non_esm_intra, esm_intra), dim=-1)
        return local_full, intra_full, x_ln


# ---------------------------------------------------------------------------
# 5-Step Masked SoftImpute SVD + GAME Subgroup Equal-Trace Warmstart
# ---------------------------------------------------------------------------
def load_pathway_sites_and_groups(
    ws: Path, game_groups_dir: str
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], List[Path]]:
    """Load subgroup metadata and pathway-to-site index arrays from TSV tables."""
    gg_dir = Path(game_groups_dir)
    if not gg_dir.is_absolute():
        gg_dir = ws / gg_dir
    groups_tsv = gg_dir / "GROUPS.tsv"
    pw_tsv = gg_dir / "PATHWAY_SITES.tsv"
    used = [groups_tsv, pw_tsv]

    with groups_tsv.open("r", encoding="utf-8") as groups_fh:
        groups_rows = list(csv.DictReader(groups_fh, delimiter="\t"))
    with pw_tsv.open("r", encoding="utf-8") as pw_fh:
        pw_rows = list(csv.DictReader(pw_fh, delimiter="\t"))
    pw_map: Dict[str, List[int]] = {}
    for r in pw_rows:
        pw_map.setdefault(r["pathway"].strip(), []).append(int(r["ptm_axis_index"]))
    pw_arrays = {k: np.array(sorted(set(v)), dtype=np.int64) for k, v in pw_map.items()}
    return groups_rows, pw_arrays, used


def masked_softimpute_svd(
    y_obs: Tensor, mask_obs: Tensor, rank: int = 32, iters: int = 5
) -> Tensor:
    """5-step masked SoftImpute: keep observed entries exact, fill missing with rank-r SVD."""
    y_cur = torch.where(mask_obs, y_obs, torch.zeros_like(y_obs))
    q_rank = min(rank, min(y_cur.shape) - 1)
    for it_i in range(max(1, iters)):
        u_t, s_t, v_t = deterministic_svd_lowrank(y_cur, q=q_rank, niter=4, seed=20261200 + it_i)
        recon = (u_t * s_t[None, :]) @ v_t.T
        y_cur = torch.where(mask_obs, y_obs, recon)
    return y_cur


def build_game_equal_trace_basis(
    y_imp: Tensor,
    s0_cols: np.ndarray,
    groups_rows: Sequence[Mapping[str, Any]],
    pathway_sites: Mapping[str, np.ndarray],
    rank: int = 32,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute top-`rank` right singular vectors of C_game = sum_c alpha_c C_c / tr(C_c).

    Uses exact scaled-row stacking Y_tilde_c = sqrt(alpha_c / (||Y_c||_F^2 + eps)) * Y_c
    so Y_tilde^T Y_tilde == C_game without materializing an S0 x S0 (22k x 22k) matrix.
    """
    device = y_imp.device
    s0_lookup = {int(col): i for i, col in enumerate(s0_cols.tolist())}
    study_groups = [r for r in groups_rows if r["group_type"] == "study"]
    lineage_groups = [r for r in groups_rows if r["group_type"] == "lineage"]
    pw_groups = [r for r in groups_rows if r["group_type"] == "pathway_cohort"]

    blocks: List[Tensor] = []

    # 1) Study groups (total weight 0.35), downweighting ultra-sparse cohorts (<250 covered sites)
    if study_groups:
        w_base = 0.35 / len(study_groups)
        for r in study_groups:
            idx = [int(x) for x in r["fit_indices"].split(",") if x.strip()]
            if len(idx) < 4:
                continue
            cov_sites = float(r.get("sites_covered_ge50pct", 500) or 500)
            sparse_factor = min(1.0, max(0.10, cov_sites / 400.0))
            rows_t = torch.tensor(idx, dtype=torch.long, device=device)
            yc = y_imp.index_select(0, rows_t)
            yc = yc - yc.mean(dim=0, keepdim=True)
            tr = float(yc.double().pow(2).sum().item()) + 1e-6
            blocks.append(yc * math.sqrt((w_base * sparse_factor) / tr))

    # 2) Lineage groups (total weight 0.25)
    if lineage_groups:
        w_lin = 0.25 / len(lineage_groups)
        for r in lineage_groups:
            idx = [int(x) for x in r["fit_indices"].split(",") if x.strip()]
            if len(idx) < 4:
                continue
            cov_sites = float(r.get("sites_covered_ge50pct", 500) or 500)
            sparse_factor = min(1.0, max(0.10, cov_sites / 400.0))
            rows_t = torch.tensor(idx, dtype=torch.long, device=device)
            yc = y_imp.index_select(0, rows_t)
            yc = yc - yc.mean(dim=0, keepdim=True)
            tr = float(yc.double().pow(2).sum().item()) + 1e-6
            blocks.append(yc * math.sqrt((w_lin * sparse_factor) / tr))

    # 3) Pathway coverage cohorts (total weight 0.40 across PI3K_AKT_MTOR, MTORC1, ERBB_CORE)
    if pw_groups:
        w_pw = 0.40 / len(pw_groups)
        for r in pw_groups:
            idx = [int(x) for x in r["fit_indices"].split(",") if x.strip()]
            if len(idx) < 4:
                continue
            gid = r["group_id"].replace("_COVERAGE", "")
            pw_ax = pathway_sites.get(gid, np.array([], dtype=np.int64))
            pw_s0 = [s0_lookup[int(c)] for c in pw_ax.tolist() if int(c) in s0_lookup]
            rows_t = torch.tensor(idx, dtype=torch.long, device=device)
            yc = y_imp.index_select(0, rows_t).clone()
            yc = yc - yc.mean(dim=0, keepdim=True)
            if pw_s0:
                col_scale = torch.full((yc.shape[1],), 0.15, device=device, dtype=yc.dtype)
                col_scale[torch.tensor(pw_s0, dtype=torch.long, device=device)] = 1.0
                yc = yc * col_scale[None, :]
            tr = float(yc.double().pow(2).sum().item()) + 1e-6
            blocks.append(yc * math.sqrt(w_pw / tr))

    y_stack = torch.cat(blocks, dim=0) if blocks else y_imp
    _, _, v_game = deterministic_svd_lowrank(y_stack, q=rank, niter=5, seed=20261250)
    # Project imputed FIT matrix onto GAME right-singular basis V_game (orthonormal S0 x rank)
    z_proj = y_imp @ v_game  # [N_fit, rank]
    z_centered = z_proj - z_proj.mean(dim=0, keepdim=True)
    rms_per_mode = (z_centered.pow(2).mean(dim=0) + 1e-8).sqrt()  # [rank]
    u_unit = z_centered / rms_per_mode[None, :]  # unit-variance per mode
    # Mild spectral floor so small-pathway modes 17..32 keep healthy loading norm at step 0
    med_rms = torch.median(rms_per_mode).clamp_min(1e-4)
    balanced_scale = torch.maximum(rms_per_mode, 0.55 * med_rms)
    l_tar = v_game * balanced_scale[None, :]
    return u_unit, l_tar, v_game


def fit_dual_svd_rna_basis(
    fit_rna: Tensor, fit_group_ids: Tensor, rank: int = 512
) -> Tuple[Tensor, Tensor, Tensor]:
    """FIT-only exact Dual SVD on within-anchor-group centered LayerNorm RNA.

    Returns:
      basis_q: [G, r] orthonormal right-singular basis in gene space (Q^T Q = I_r)
      p_r:     [N_fit, r] left singular vectors
      sig_r:   [r] singular values
    """
    with torch.no_grad():
        g_dim = fit_rna.shape[1]
        x_ln = F.layer_norm(fit_rna.float(), (g_dim,))
        max_g = int(fit_group_ids.max().item()) + 1 if fit_group_ids.numel() > 0 else 1
        g_sum = x_ln.new_zeros((max_g, g_dim))
        g_cnt = x_ln.new_zeros((max_g, 1))
        g_sum.index_add_(0, fit_group_ids, x_ln)
        g_cnt.index_add_(0, fit_group_ids, x_ln.new_ones((x_ln.shape[0], 1)))
        g_means = g_sum / g_cnt.clamp_min(1.0)
        xw = x_ln - g_means.index_select(0, fit_group_ids)

        if os.environ.get('EXP_SMOKE') == '1' and xw.shape[0] > 64:
            xw = xw[:64]
        gram = (xw @ xw.T).double()
        evals, evecs = torch.linalg.eigh(gram)
        r_eff = min(int(rank), xw.shape[0] - 1, g_dim)
        order = torch.argsort(evals, descending=True)[: max(r_eff, 1)]
        lam = evals[order].clamp_min(1e-8)
        sig = lam.sqrt()
        p_d = evecs[:, order]
        q_d = xw.double().T @ (p_d / sig[None, :])
        # Re-orthonormalize via thin QR in float32 to guarantee exact Q^T Q == I_r
        q_f, _ = torch.linalg.qr(q_d.float(), mode="reduced")
        # Re-align P and sig to q_f so xw @ q_f == p_f * sig_f
        z_proj = xw @ q_f
        sig_f = z_proj.pow(2).sum(dim=0).clamp_min(1e-8).sqrt()
        p_f = z_proj / sig_f[None, :]
        # Pad with orthogonal columns only if N_fit - 1 < rank (e.g., tiny smoke/unit test fixtures)
        if q_f.shape[1] < rank and rank <= g_dim:
            pad_cols = rank - q_f.shape[1]
            gen_pad = torch.Generator(device="cpu").manual_seed(20261125)
            rnd = torch.randn((g_dim, pad_cols), generator=gen_pad, dtype=torch.float32).to(q_f.device)
            rnd = rnd - q_f @ (q_f.T @ rnd)
            q_pad, _ = torch.linalg.qr(rnd, mode="reduced")
            q_f = torch.cat([q_f, q_pad[:, :pad_cols]], dim=1)
        return q_f, p_f, sig_f


def dual_rrrr_game_warmstart(
    z_fit_ws: Tensor,
    fit_studies: np.ndarray,
    yt_c: Tensor,
    mc_t: Tensor,
    yt_w: Tensor,
    mw_t: Tensor,
    s0_cols: np.ndarray,
    groups_rows: Sequence[Mapping[str, Any]],
    pathway_sites: Mapping[str, np.ndarray],
    *,
    softimpute_iters: int = 5,
    condition_dim: int = 256,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Dict[str, float]]:
    """Dual RRRR + study-grouped CV on fit_mask + GAME equal-trace warm-start.

    1) Exact Dual SVD on within-study centered FIT encoder-input RNA z_fit_ws [N, D_in].
    2) 5-fold Study-Grouped CV directly on true observed fit_mask (mc_t) to select optimal lambda*.
    3) 5-step SoftImpute + Ridge predictable projection Y_pred = H(lambda*) Y_imp, followed by GAME.
    4) Synchronous Dual RRRR front-end linear weight W_front [D_in, 256] spanning W_RRRR (first 64)
       + 192 orthogonal principal RNA directions so encoder starts full-rank and calibrated.
    """
    with torch.no_grad():
        n_samples, d_in = z_fit_ws.shape
        device = z_fit_ws.device
        zf = z_fit_ws.float() - z_fit_ws.float().mean(dim=0, keepdim=True)

        # Dual SVD of zf [N, d_in]
        gram = (zf @ zf.T).double()
        evals, evecs = torch.linalg.eigh(gram)
        pos = evals > 1e-7
        order = torch.argsort(evals, descending=True)
        n_pos = max(1, min(int(pos.sum().item()), n_samples - 1, d_in))
        order = order[:n_pos]
        lam_eig = evals[order].clamp_min(1e-8)
        sig = lam_eig.sqrt()
        p_mat = evecs[:, order]                           # [N, R] float64
        q_mat = (zf.double().T @ (p_mat / sig[None, :]))  # [d_in, R] float64

        lam_top = float(lam_eig[0].item())
        cand_mults = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)
        lambdas = [max(1e-4, m * lam_top) for m in cand_mults]

        # Study-grouped K-fold CV directly on real fit_mask (mc_t)
        uniq_st = sorted(np.unique(fit_studies).tolist())
        n_folds = min(5, len(uniq_st)) if len(uniq_st) >= 2 else min(3, max(2, n_samples // 2))
        if len(uniq_st) >= 2:
            fold_masks = [np.isin(fit_studies, uniq_st[i::n_folds]) for i in range(n_folds)]
        else:
            idx_all = np.arange(n_samples)
            fold_masks = [(idx_all % n_folds) == i for i in range(n_folds)]

        max_cv_cols = min(128 if os.environ.get('EXP_SMOKE') == '1' else 4096, yt_c.shape[1])
        obs_cnts = mc_t.sum(dim=0)
        cv_cols = torch.argsort(obs_cnts, descending=True)[:max_cv_cols]
        y_cv = yt_c.index_select(1, cv_cols).float()
        m_cv = mc_t.index_select(1, cv_cols)

        cv_mse: Dict[float, List[float]] = {lam: [] for lam in lambdas}
        cv_pcc: Dict[float, List[float]] = {lam: [] for lam in lambdas}

        for val_mask_np in fold_masks:
            if val_mask_np.all() or (~val_mask_np).all():
                continue
            tr_idx = torch.from_numpy(np.flatnonzero(~val_mask_np)).to(device)
            va_idx = torch.from_numpy(np.flatnonzero(val_mask_np)).to(device)
            m_va = m_cv.index_select(0, va_idx)
            if not bool(m_va.any().item()):
                continue
            z_tr = zf.index_select(0, tr_idx)
            z_va = zf.index_select(0, va_idx)
            m_tr = m_cv.index_select(0, tr_idx)
            p_col = m_tr.float().mean(dim=0).clamp_min(0.15)
            y_tr_raw = y_cv.index_select(0, tr_idx)
            y_tr_unb = torch.where(m_tr, y_tr_raw, torch.zeros_like(y_tr_raw)) / p_col[None, :]

            if z_tr.shape[0] <= z_tr.shape[1]:
                g_tr = (z_tr @ z_tr.T).double()
                ev_t, vc_t = torch.linalg.eigh(g_tr)
                ev_t = ev_t.clamp_min(0.0)
                k_va_tr = (z_va @ z_tr.T).double() @ vc_t
                rhs_t = vc_t.T @ y_tr_unb.double()
                yt_obs = y_cv.index_select(0, va_idx)[m_va].double()
                for lam in lambdas:
                    yp_va = (k_va_tr * (1.0 / (ev_t + lam))[None, :]) @ rhs_t
                    yp_obs = yp_va[m_va]
                    mse_v = float((yt_obs - yp_obs).pow(2).mean().item())
                    a0, b0 = yt_obs - yt_obs.mean(), yp_obs - yp_obs.mean()
                    den = float((a0.pow(2).sum() * b0.pow(2).sum()).sqrt().item())
                    pcc_v = float((a0 * b0).sum().item() / den) if den > 1e-12 else 0.0
                    cv_mse[lam].append(mse_v)
                    cv_pcc[lam].append(pcc_v)
            else:
                c_tr = (z_tr.T @ z_tr).double()
                ev_t, vc_t = torch.linalg.eigh(c_tr)
                ev_t = ev_t.clamp_min(0.0)
                z_va_v = z_va.double() @ vc_t
                rhs_t = vc_t.T @ (z_tr.T @ y_tr_unb).double()
                yt_obs = y_cv.index_select(0, va_idx)[m_va].double()
                for lam in lambdas:
                    yp_va = (z_va_v * (1.0 / (ev_t + lam))[None, :]) @ rhs_t
                    yp_obs = yp_va[m_va]
                    mse_v = float((yt_obs - yp_obs).pow(2).mean().item())
                    a0, b0 = yt_obs - yt_obs.mean(), yp_obs - yp_obs.mean()
                    den = float((a0.pow(2).sum() * b0.pow(2).sum()).sqrt().item())
                    pcc_v = float((a0 * b0).sum().item() / den) if den > 1e-12 else 0.0
                    cv_mse[lam].append(mse_v)
                    cv_pcc[lam].append(pcc_v)

        best_lam = min(lambdas, key=lambda l: float(np.mean(cv_mse[l])) if cv_mse[l] else float("inf"))
        best_cv_pcc = float(np.mean(cv_pcc[best_lam])) if cv_pcc[best_lam] else 0.0
        best_cv_mse = float(np.mean(cv_mse[best_lam])) if cv_mse[best_lam] else 0.0

        # 5-step SoftImpute followed by Ridge predictable projection H(lambda*)
        y_imp_c = masked_softimpute_svd(yt_c, mc_t, rank=32, iters=softimpute_iters)
        y_imp_w = masked_softimpute_svd(yt_w, mw_t, rank=32, iters=softimpute_iters)

        filt = (lam_eig / (lam_eig + best_lam)).float()  # [R]
        p_f32 = p_mat.float()
        y_pred_c = p_f32 @ (filt[:, None] * (p_f32.T @ y_imp_c))
        y_pred_w = p_f32 @ (filt[:, None] * (p_f32.T @ y_imp_w))

        u_unit_c, l_tar_c, _ = build_game_equal_trace_basis(
            y_pred_c, s0_cols, groups_rows, pathway_sites, rank=32
        )
        u_unit_w, l_tar_w, _ = build_game_equal_trace_basis(
            y_pred_w, s0_cols, groups_rows, pathway_sites, rank=32
        )
        # Preserve true observation scale on l_tar_c / l_tar_w so ridge shrinkage doesn't under-scale loadings
        true_rms_c = float(y_imp_c.pow(2).mean().sqrt().item())
        pred_rms_c = float((u_unit_c @ l_tar_c.T).pow(2).mean().sqrt().item())
        if pred_rms_c > 1e-6 and true_rms_c > pred_rms_c:
            # Blend predictable amplitude with geometric mean toward observed dynamic scale
            gain_c = min(2.2, math.sqrt(true_rms_c / pred_rms_c))
            l_tar_c = l_tar_c * gain_c
        true_rms_w = float(y_imp_w.pow(2).mean().sqrt().item())
        pred_rms_w = float((u_unit_w @ l_tar_w.T).pow(2).mean().sqrt().item())
        if pred_rms_w > 1e-6 and true_rms_w > pred_rms_w:
            gain_w = min(2.2, math.sqrt(true_rms_w / pred_rms_w))
            l_tar_w = l_tar_w * gain_w

        u_tar = torch.cat([u_unit_c, u_unit_w], dim=1)  # [N, 64]

        # Dual RRRR weight W_RRRR: [d_in, 64] mapping zf -> u_tar
        dual_gain = (sig / (lam_eig + best_lam)).float()  # [R]
        w_rrrr = q_mat.float() @ (dual_gain[:, None] * (p_f32.T @ u_tar))  # [d_in, 64]
        u_w, _, _ = torch.linalg.svd(w_rrrr, full_matrices=False)          # [d_in, min(d_in, 64)]

        # Construct full-rank 256-column front-end linear matrix W_front [d_in, condition_dim]
        k_w = u_w.shape[1]
        rem_cols = max(0, condition_dim - k_w)
        if rem_cols > 0:
            q_f32 = q_mat.float()
            cand_rem = q_f32 - u_w @ (u_w.T @ q_f32)
            if cand_rem.shape[1] < rem_cols:
                gen_r = torch.Generator(device="cpu").manual_seed(20261126)
                extra = torch.randn((d_in, rem_cols - cand_rem.shape[1] + 8), generator=gen_r, dtype=torch.float32).to(device)
                extra = extra - u_w @ (u_w.T @ extra)
                cand_rem = torch.cat([cand_rem, extra], dim=1)
            q_rem, _ = torch.linalg.qr(cand_rem, mode="reduced")
            n_take = min(rem_cols, q_rem.shape[1])
            w_front = torch.cat([u_w * 1.25, q_rem[:, :n_take] * 0.65], dim=1)
            if w_front.shape[1] < condition_dim:
                pad_z = torch.zeros((d_in, condition_dim - w_front.shape[1]), device=device, dtype=torch.float32)
                w_front = torch.cat([w_front, pad_z], dim=1)
        else:
            w_front = u_w[:, :condition_dim] * 1.25

        info = {
            "rrrr_best_lambda": float(best_lam),
            "rrrr_lambda_over_lmax": float(best_lam / max(lam_top, 1e-12)),
            "rrrr_study_cv_pcc": best_cv_pcc,
            "rrrr_study_cv_mse": best_cv_mse,
        }
        return u_tar, l_tar_c, l_tar_w, w_front, info


def compute_pathway_fit_capture(
    y_target_fit: np.ndarray,
    mask_fit: np.ndarray,
    pred_prog_fit: np.ndarray,
    pathway_sites: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute 64-D program variance capture & reconstruction PCC on FIT for the 3 pathways."""
    out: Dict[str, Dict[str, float]] = {}
    for pw_name, cols in pathway_sites.items():
        if len(cols) == 0:
            continue
        m = mask_fit[:, cols]
        if not m.any():
            continue
        yt = y_target_fit[:, cols][m].astype(np.float64)
        yp = pred_prog_fit[:, cols][m].astype(np.float64)
        yt0 = yt - yt.mean()
        yp0 = yp - yp.mean()
        den = math.sqrt(float(np.sum(yt0 * yt0) * np.sum(yp0 * yp0)))
        pcc = float(np.sum(yt0 * yp0) / den) if den > 1e-12 else 0.0
        var_cap = float(np.var(yp) / max(np.var(yt), 1e-12))
        r2_explained = float(1.0 - np.mean((yt - yp) ** 2) / max(np.var(yt), 1e-12))
        out[pw_name] = {
            "recon_pcc": pcc,
            "pred_over_obs_var_ratio": var_cap,
            "r2_explained": r2_explained,
            "n_obs_cells": int(m.sum()),
        }
    return out


def compute_pathway_dev_entry(
    ds: Any,
    pred: Mapping[str, Any],
    pathway_sites: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Compute DEV program entry rate (>50% / >70% variance share) and within-study PCC per pathway."""
    scored_to_b2 = {int(sc): i for i, sc in enumerate(ds.b2_in_scored.tolist())}
    prog_b2 = pred["program_b2"].astype(np.float64)
    res_b2 = pred["residual_b2"].astype(np.float64)
    d_b2 = pred["D_b2"].astype(np.float64)
    y_dyn = np.where(
        ds.dev_mask[:, ds.b2_in_scored],
        ds.dev_ptm[:, ds.b2_in_scored] - ds.dev_F0[:, ds.b2_in_scored],
        np.nan,
    ).astype(np.float64)
    obs = np.isfinite(y_dyn)

    p_var = np.var(prog_b2, axis=0)
    r_var = np.var(res_b2, axis=0)
    share = p_var / np.maximum(p_var + r_var, 1e-12)

    out: Dict[str, Dict[str, float]] = {}
    for pw_name, sc_cols in pathway_sites.items():
        b2_cols = np.array(
            [scored_to_b2[int(c)] for c in sc_cols.tolist() if int(c) in scored_to_b2],
            dtype=np.int64,
        )
        if len(b2_cols) == 0:
            continue
        sh_sub = share[b2_cols]
        # Per-site PCC on sites with >=20 DEV observations
        site_pccs: List[float] = []
        for col in b2_cols.tolist():
            ok = obs[:, col]
            if int(ok.sum()) >= 20:
                yt = y_dyn[ok, col]
                yp = d_b2[ok, col]
                yt0, yp0 = yt - yt.mean(), yp - yp.mean()
                den = math.sqrt(float(np.sum(yt0 * yt0) * np.sum(yp0 * yp0)))
                if den > 1e-12:
                    site_pccs.append(float(np.sum(yt0 * yp0) / den))
        out[pw_name] = {
            "n_b2_sites": int(len(b2_cols)),
            "n_scored_sites_ge20": int(len(site_pccs)),
            "mean_program_var_share": float(np.mean(sh_sub)),
            "entry_rate_gt_50pct": float(np.mean(sh_sub > 0.5)),
            "entry_rate_gt_70pct": float(np.mean(sh_sub > 0.7)),
            "dev_site_pcc_without_F": float(np.mean(site_pccs)) if site_pccs else float("nan"),
        }
    return out


# ---------------------------------------------------------------------------
# Within-Study Cross-Modal Displacement Cosine Alignment
# ---------------------------------------------------------------------------
def sample_same_study_trimodal_indices(
    tri_studies_int: np.ndarray, batch_size: int, gen: torch.Generator
) -> Tensor:
    """Sample trimodal FIT indices ensuring multiple samples per study for pair displacements."""
    uniq, counts = np.unique(tri_studies_int, return_counts=True)
    multi = uniq[counts >= 2]
    if len(multi) == 0:
        return torch.randint(0, len(tri_studies_int), (min(batch_size, len(tri_studies_int)),), generator=gen)
    picked: List[int] = []
    perm_st = multi[torch.randperm(len(multi), generator=gen).numpy()]
    per_study = max(4, batch_size // max(1, min(len(perm_st), 8)))
    for st in perm_st:
        cand = np.flatnonzero(tri_studies_int == st)
        k = min(len(cand), per_study)
        sub = cand[torch.randperm(len(cand), generator=gen)[:k].numpy()]
        picked.extend(sub.tolist())
        if len(picked) >= batch_size:
            break
    return torch.tensor(picked[:batch_size], dtype=torch.long)


def modal_alignment_loss_with_sensors(
    c_ptm: Tensor,
    c_rna_detached: Tensor,
    study_ids: Optional[Tensor] = None,
    *,
    mode: str = "pointwise_mse",
    disp_scale_weight: float = 0.05,
    temperature: float = 0.15,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute modal alignment loss ('pointwise_mse' or 'displacement_cosine') + sensors."""
    if mode not in VALID_MODAL_ALIGN_MODES:
        raise ValueError(f"Unsupported modal_align_mode={mode!r}")

    # Always compute same-study pair displacement sensors if study_ids available
    disp_cos_mean = float("nan")
    disp_cos_median = float("nan")
    disp_rms_ratio = float("nan")
    n_pairs = 0

    same_mask: Optional[Tensor] = None
    if study_ids is not None and c_ptm.shape[0] >= 2:
        eye_b = torch.eye(c_ptm.shape[0], dtype=torch.bool, device=c_ptm.device)
        same_mask = (study_ids[:, None] == study_ids[None, :]) & (~eye_b)
        if bool(same_mask.any().item()):
            idx_i, idx_j = torch.where(same_mask)
            dc_ptm = c_ptm.index_select(0, idx_i) - c_ptm.index_select(0, idx_j)
            dc_rna = c_rna_detached.index_select(0, idx_i) - c_rna_detached.index_select(0, idx_j)
            rna_nrm = dc_rna.norm(dim=-1) > 1e-6
            if bool(rna_nrm.any().item()):
                dc_ptm = dc_ptm[rna_nrm]
                dc_rna = dc_rna[rna_nrm]
                n_pairs = int(dc_ptm.shape[0])
                cos_ij = F.cosine_similarity(dc_ptm, dc_rna, dim=-1, eps=1e-6)
                rms_ptm = (dc_ptm.square().mean() + 1e-8).sqrt()
                rms_rna = (dc_rna.square().mean() + 1e-8).sqrt()
                with torch.no_grad():
                    disp_cos_mean = float(cos_ij.mean().item())
                    disp_cos_median = float(cos_ij.median().item())
                    disp_rms_ratio = float((rms_ptm / rms_rna.clamp_min(1e-8)).item())

                if mode == "displacement_cosine":
                    l_cos = (1.0 - cos_ij).mean()
                    l_scale = (torch.log(rms_ptm) - torch.log(rms_rna)).square()
                    # Cap InfoNCE pair matrix at 512 ordered pairs for speed & numerical sharpness
                    if n_pairs > 512:
                        step_p = max(1, n_pairs // 512)
                        dp_sub, dr_sub = dc_ptm[::step_p][:512], dc_rna[::step_p][:512]
                    else:
                        dp_sub, dr_sub = dc_ptm, dc_rna
                    p_norm = F.normalize(dp_sub, dim=-1, eps=1e-6)
                    r_norm = F.normalize(dr_sub, dim=-1, eps=1e-6)
                    logits = torch.matmul(p_norm, r_norm.T) / temperature
                    labels = torch.arange(dp_sub.shape[0], device=c_ptm.device)
                    nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                    total = l_cos + disp_scale_weight * l_scale + 0.15 * nce
                    return total, {
                        "same_study_disp_cos_mean": disp_cos_mean,
                        "same_study_disp_cos_median": disp_cos_median,
                        "disp_rms_ptm_over_rna": disp_rms_ratio,
                        "n_same_study_pairs": float(n_pairs),
                    }

    # Default / fallback: original pointwise MSE + InfoNCE
    mse = (c_ptm - c_rna_detached).square().mean()
    p_norm = F.normalize(c_ptm, dim=-1)
    r_norm = F.normalize(c_rna_detached, dim=-1)
    logits = torch.matmul(p_norm, r_norm.T) / temperature
    labels = torch.arange(c_ptm.shape[0], device=c_ptm.device)
    nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return mse + 0.15 * nce, {
        "same_study_disp_cos_mean": disp_cos_mean,
        "same_study_disp_cos_median": disp_cos_median,
        "disp_rms_ptm_over_rna": disp_rms_ratio,
        "n_same_study_pairs": float(n_pairs),
    }


# ---------------------------------------------------------------------------
# Cross-Batch Debiased EMA Covariance VICReg (Scale-Preserving)
# ---------------------------------------------------------------------------
class DebiasedEMAVICReg:
    """Maintains debiased 64x64 (and 256x256) EMA mean & covariance across mini-batches.

    Uses C_eff = (decay * ema_cov.detach() + (1 - decay) * C_t) / (1 - decay^t) so clean
    full-rank gradients flow into current batch C_t without B<=96 rank deficiency, while
    normalizing covariance by detached mean variance so interface amplitude <U, L> is preserved.
    """

    def __init__(self, decay: float = 0.9, mode: str = "ema"):
        if not 0.0 <= decay < 1.0:
            raise ValueError("vicreg_ema_decay must lie in [0, 1)")
        if mode not in ("ema", "ema_logdet"):
            raise ValueError(f"Invalid EMA VICReg mode: {mode!r}")
        self.decay = float(decay)
        self.mode = mode
        self._state: Dict[str, Dict[str, Any]] = {}

    def stream_loss(
        self,
        name: str,
        z: Tensor,
        *,
        rel_std_floor: float = 0.80,
        abs_std_floor: float = 0.01,
        cov_scale: float = 0.35,
    ) -> Tuple[Tensor, Tensor]:
        """Return (var_loss, cov_loss) for latent matrix z [N, D]."""
        if z.ndim != 2 or z.shape[0] < 2:
            zero = z.new_zeros(())
            return zero, zero
        d = z.shape[1]
        st = self._state.get(name)
        if st is None or st["mean"].shape[-1] != d or st["mean"].device != z.device:
            st = {
                "step": 0,
                "mean": torch.zeros((1, d), device=z.device, dtype=torch.float32),
                "cov": torch.zeros((d, d), device=z.device, dtype=torch.float32),
            }
            self._state[name] = st

        st["step"] += 1
        t = st["step"]
        dec = self.decay
        bias_corr = 1.0 - (dec ** t) if dec > 0.0 else 1.0

        zf = z.float()
        batch_mean = zf.mean(dim=0, keepdim=True)
        raw_mean = dec * st["mean"].detach() + (1.0 - dec) * batch_mean
        mean_eff = raw_mean / bias_corr
        z_c = zf - mean_eff
        c_t = (z_c.T @ z_c) / max(zf.shape[0] - 1, 1)
        raw_cov = dec * st["cov"].detach() + (1.0 - dec) * c_t
        c_eff = raw_cov / bias_corr

        with torch.no_grad():
            st["mean"] = raw_mean.detach()
            st["cov"] = raw_cov.detach()

        diag_var = torch.diagonal(c_eff).clamp_min(1e-8)
        mean_var_det = diag_var.mean().detach().clamp_min(abs_std_floor ** 2)
        c_norm = c_eff / mean_var_det
        rel_std = (torch.diagonal(c_norm).clamp_min(1e-6)).sqrt()
        var_loss = F.relu(rel_std_floor - rel_std).mean() + 0.25 * F.relu(abs_std_floor - diag_var.sqrt()).mean()

        eye = torch.eye(d, device=z.device, dtype=torch.float32)
        if self.mode == "ema_logdet":
            # Float32 trace-normalized logdet with gradient trace/norm normalization + RMS anchor
            tr_norm = c_eff / (torch.diagonal(c_eff).mean().detach().clamp_min(1e-6))
            reg_eps = 0.05
            mat_reg = tr_norm + reg_eps * eye
            _, logabsdet = torch.linalg.slogdet(mat_reg)
            raw_ld = -logabsdet / float(d) + math.log(1.0 + reg_eps)
            # Normalize gradient scale via inverse matrix Frobenius norm so small-eigenvalue grads never spike
            with torch.no_grad():
                inv_approx_norm = float(torch.linalg.solve(mat_reg.detach(), eye).norm().item()) / math.sqrt(float(d))
                grad_norm_scale = 1.0 / max(inv_approx_norm, 1.0)
            rms_cur = diag_var.mean().sqrt()
            rms_anchor = 0.05 * (torch.log(rms_cur.clamp_min(1e-5) / max(abs_std_floor * 3.0, 0.05))).square()
            cov_loss = cov_scale * (raw_ld * grad_norm_scale + rms_anchor)
        else:
            off_diag = c_norm * (1.0 - eye)
            # Scale by D so off-diagonal mean doesn't vanish as 1/D for D=64 or 256
            cov_loss = cov_scale * (off_diag.square().sum() / max(d * (d - 1), 1)) * min(d / 16.0, 8.0)
        return var_loss.to(z.dtype), cov_loss.to(z.dtype)

    def stage_loss(
        self,
        *,
        u_steady: Tensor,
        l_static: Tensor,
        delta_c: Optional[Tensor] = None,
        delta_u: Optional[Tensor] = None,
    ) -> Tuple[Tensor, float]:
        """Combined anti-collapse loss + pure covariance-penalty component for sensors."""
        v_u, c_u = self.stream_loss("Usteady", u_steady, rel_std_floor=0.82, abs_std_floor=0.03, cov_scale=0.45)
        # Lstatic is deterministic across full 33,101 scored sites per step -> exact batch cov
        lc = l_static.float() - l_static.float().mean(dim=0, keepdim=True)
        var_l = lc.var(dim=0, unbiased=False).clamp_min(1e-8)
        mvar_l = var_l.mean().detach().clamp_min(1e-5)
        rel_std_l = (var_l / mvar_l).sqrt()
        v_l = F.relu(0.80 - rel_std_l).mean()
        cov_l_mat = ((lc.T @ lc) / max(lc.shape[0] - 1, 1)) / mvar_l
        eye64 = torch.eye(lc.shape[1], device=lc.device, dtype=torch.float32)
        c_l = 0.35 * ((cov_l_mat * (1.0 - eye64)).square().sum() / max(64 * 63, 1)) * 4.0

        tot_var = v_u + 0.5 * v_l.to(u_steady.dtype)
        tot_cov = c_u + 0.5 * c_l.to(u_steady.dtype)

        if delta_c is not None and bool(delta_c.ne(0).any().item()):
            v_dc, c_dc = self.stream_loss("delta_c", delta_c, rel_std_floor=0.75, abs_std_floor=0.02, cov_scale=0.35)
            tot_var = tot_var + 0.8 * v_dc
            tot_cov = tot_cov + 0.8 * c_dc

        if delta_u is not None and bool(delta_u.ne(0).any().item()):
            v_du, c_du = self.stream_loss("deltaU", delta_u, rel_std_floor=0.82, abs_std_floor=0.015, cov_scale=0.45)
            tot_var = tot_var + 1.0 * v_du
            tot_cov = tot_cov + 1.0 * c_du

        total = tot_var + tot_cov
        return total, float(tot_cov.detach().item())


# ---------------------------------------------------------------------------
# 2D Projection Head Orthogonalized Momentum (Muon + AdamW Hybrid)
# ---------------------------------------------------------------------------
def newton_schulz_5(g: Tensor, steps: int = 5) -> Tensor:
    """Pure PyTorch Newton-Schulz iteration (a=3.4445, b=-4.7750, c=2.0315)."""
    if g.ndim != 2:
        raise ValueError("Newton-Schulz expects a 2D matrix")
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = g.dtype
    # Compute orthogonalization strictly in FP32 for numerical stability.
    x = g.to(torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.float().norm().to(x.dtype) + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x.to(orig_dtype)


class MuonHybridOptimizer:
    """Hybrid optimizer applying 5-step Newton-Schulz Muon to 2D core heads and AdamW to the rest."""

    def __init__(
        self,
        muon_named_params: Sequence[Tuple[str, nn.Parameter, float]],
        adamw_param_groups: List[Dict[str, Any]],
        *,
        muon_lr: float = 2e-2,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        weight_decay: float = 2.5e-2,
    ):
        self.muon_entries: List[Dict[str, Any]] = []
        seen_ids = set()
        for name, p, lr_scale in muon_named_params:
            if p.ndim == 2 and id(p) not in seen_ids:
                seen_ids.add(id(p))
                self.muon_entries.append(
                    {
                        "name": name,
                        "param": p,
                        "lr_scale": float(lr_scale),
                        "buf": torch.zeros_like(p),
                    }
                )
        # Filter muon params out of AdamW groups cleanly
        filtered_groups: List[Dict[str, Any]] = []
        for grp in adamw_param_groups:
            rem = [p for p in grp["params"] if id(p) not in seen_ids]
            if rem:
                new_g = dict(grp)
                new_g["params"] = rem
                filtered_groups.append(new_g)
        self.adamw = torch.optim.AdamW(filtered_groups, weight_decay=weight_decay) if filtered_groups else None
        if self.adamw is not None:
            for pg in self.adamw.param_groups:
                pg.setdefault("initial_lr", float(pg["lr"]))
        self.base_muon_lr = float(muon_lr)
        self.cur_muon_lr = float(muon_lr)
        self.momentum = float(muon_momentum)
        self.ns_steps = int(muon_ns_steps)
        self.weight_decay = float(weight_decay)
        self.last_sensors: Dict[str, Any] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)
        for e in self.muon_entries:
            p = e["param"]
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def set_cosine_progress(self, progress_0_to_1: float) -> None:
        cos_mult = 0.5 * (1.0 + math.cos(math.pi * min(max(progress_0_to_1, 0.0), 1.0)))
        self.cur_muon_lr = self.base_muon_lr * max(cos_mult, 0.05)

    def set_step_warmup_and_cosine(
        self,
        step_idx: int,
        total_steps: int,
        warmup_steps: int = 0,
        min_mult: float = 0.05,
    ) -> float:
        """Per-step linear warmup starting from 0 -> 1 followed by cosine decay on BOTH Muon and AdamW."""
        if warmup_steps > 0 and step_idx < warmup_steps:
            mult = float(step_idx + 1) / float(max(warmup_steps, 1))
        else:
            rem_total = max(1, int(total_steps) - int(max(warmup_steps, 0)))
            rem_cur = min(max(0, int(step_idx) - int(max(warmup_steps, 0))), rem_total)
            cos_v = 0.5 * (1.0 + math.cos(math.pi * (float(rem_cur) / float(rem_total))))
            mult = max(float(min_mult), cos_v)
        self.cur_muon_lr = self.base_muon_lr * mult
        if self.adamw is not None:
            for pg in self.adamw.param_groups:
                base_lr = float(pg.get("initial_lr", pg["lr"]))
                pg["lr"] = base_lr * mult
        return mult

    @torch.no_grad()
    def step(self, record_svd_sensors: bool = False) -> Dict[str, Any]:
        # Snapshot AdamW parameter norms before/after step for relative update rate sensor
        adam_pre: List[Tuple[nn.Parameter, Tensor]] = []
        if self.adamw is not None and record_svd_sensors:
            for grp in self.adamw.param_groups:
                for p in grp["params"]:
                    if p.grad is not None and p.numel() >= 64:
                        adam_pre.append((p, p.detach().clone()))
                        if len(adam_pre) >= 8:
                            break
                if len(adam_pre) >= 8:
                    break

        if self.adamw is not None:
            self.adamw.step()

        adam_rel_rates: List[float] = []
        for p, old_w in adam_pre:
            dw = float((p.detach() - old_w).float().norm().item())
            wn = max(float(old_w.float().norm().item()), 1e-6)
            adam_rel_rates.append(dw / wn)

        muon_rel_rates: List[float] = []
        w_conds: Dict[str, float] = {}
        upd_conds: Dict[str, float] = {}
        weak_33_64_rms: List[float] = []
        strong_1_32_rms: List[float] = []

        for e in self.muon_entries:
            p: nn.Parameter = e["param"]
            if p.grad is None:
                continue
            buf: Tensor = e["buf"]
            buf.mul_(self.momentum).add_(p.grad, alpha=1.0 - self.momentum)
            # Nesterov lookahead before Newton-Schulz orthogonalization
            g_nesterov = p.grad.add(buf, alpha=self.momentum)
            ortho = newton_schulz_5(g_nesterov, steps=self.ns_steps)

            d_out, d_in = p.shape
            # Aspect-ratio scaling sqrt(max(1, d_out / d_in)) * RMS-calibration 0.2
            aspect = math.sqrt(max(1.0, d_out / max(d_in, 1)))
            eff_lr = self.cur_muon_lr * e["lr_scale"] * 0.2 * aspect
            step_mat = ortho * eff_lr

            # Interface trust-ratio guard: prevent tiny warm-started heads (||W||_F ~ 0.05) from exploding on step 1
            w_norm = float(p.float().norm().item())
            s_norm = float(step_mat.float().norm().item())
            max_allowed = 0.08 * max(w_norm, 0.75)
            if s_norm > max_allowed and s_norm > 1e-9:
                step_mat = step_mat * (max_allowed / s_norm)
                s_norm = max_allowed

            p.mul_(1.0 - self.cur_muon_lr * e["lr_scale"] * 0.1 * self.weight_decay)
            p.add_(step_mat, alpha=-1.0)
            muon_rel_rates.append(s_norm / max(w_norm, 1e-6))

            if record_svd_sensors:
                sv_w = torch.linalg.svdvals(p.float())
                sv_u = torch.linalg.svdvals(ortho.float())
                w_conds[e["name"]] = float((sv_w[0] / sv_w[-1].clamp_min(1e-8)).item())
                upd_conds[e["name"]] = float((sv_u[0] / sv_u[-1].clamp_min(1e-8)).item())
                if d_out == 64:
                    strong_1_32_rms.append(float(step_mat[:32].float().pow(2).mean().sqrt().item()))
                    weak_33_64_rms.append(float(step_mat[32:].float().pow(2).mean().sqrt().item()))

        if record_svd_sensors:
            m_rate = float(np.mean(muon_rel_rates)) if muon_rel_rates else 0.0
            a_rate = float(np.mean(adam_rel_rates)) if adam_rel_rates else 1e-6
            w_rms = float(np.mean(weak_33_64_rms)) if weak_33_64_rms else 0.0
            s_rms = float(np.mean(strong_1_32_rms)) if strong_1_32_rms else 1e-8
            self.last_sensors = {
                "weight_2d_cond_numbers": w_conds,
                "update_2d_cond_numbers": upd_conds,
                "mean_weight_2d_cond": float(np.mean(list(w_conds.values()))) if w_conds else float("nan"),
                "mean_update_2d_cond": float(np.mean(list(upd_conds.values()))) if upd_conds else float("nan"),
                "strong_dims_1_32_update_rms": s_rms,
                "weak_dims_33_64_update_rms": w_rms,
                "weak_over_strong_update_ratio": w_rms / max(s_rms, 1e-12),
                "muon_rel_update_rate": m_rate,
                "adamw_rel_update_rate": a_rate,
                "muon_over_adamw_rel_update_ratio": m_rate / max(a_rate, 1e-9),
            }
        return self.last_sensors


def apply_adamw_step_warmup_and_cosine(
    opt: torch.optim.Optimizer,
    step_idx: int,
    total_steps: int,
    warmup_steps: int = 0,
    min_mult: float = 0.05,
) -> float:
    """Apply exact per-step 0 -> 1 linear warmup + cosine decay to a standard PyTorch Optimizer."""
    for pg in opt.param_groups:
        pg.setdefault("initial_lr", float(pg["lr"]))
    if warmup_steps > 0 and step_idx < warmup_steps:
        mult = float(step_idx + 1) / float(max(warmup_steps, 1))
    else:
        rem_total = max(1, int(total_steps) - int(max(warmup_steps, 0)))
        rem_cur = min(max(0, int(step_idx) - int(max(warmup_steps, 0))), rem_total)
        cos_v = 0.5 * (1.0 + math.cos(math.pi * (float(rem_cur) / float(rem_total))))
        mult = max(float(min_mult), cos_v)
    for pg in opt.param_groups:
        pg["lr"] = float(pg["initial_lr"]) * mult
    return mult


# ---------------------------------------------------------------------------
# Orthogonal-Complement Row-RMS Bounded Residual
# ---------------------------------------------------------------------------
def orth_rms_bounded_residual(
    program: Tensor,
    raw: Tensor,
    l_basis: Optional[Tensor] = None,
    fraction: float = 0.15,
    *,
    u_basis: Optional[Tensor] = None,
) -> Tensor:
    """Site-axis orthogonal-subspace projection: project each sample row onto [Lstatic, 1]^perp, then row-RMS bound."""
    if not 0.0 <= fraction <= 0.15 or program.shape != raw.shape:
        raise ValueError("Residual fraction must be in [0, .15] and shapes must agree")
    if fraction == 0.0:
        return torch.zeros_like(raw)
    rho = fraction / (1.0 + fraction)
    n_sites = raw.shape[-1]
    if l_basis is not None and l_basis.ndim == 2 and l_basis.shape[0] == n_sites and n_sites >= 2:
        with torch.no_grad():
            qr_dt = torch.float64 if raw.dtype == torch.float64 else torch.float32
            lf = l_basis.detach().to(qr_dt)
            l_aug = torch.cat([lf, torch.ones((n_sites, 1), device=lf.device, dtype=qr_dt)], dim=1)
            q_l, _ = torch.linalg.qr(l_aug, mode="reduced")
        q_cast = q_l.to(raw.dtype)
        r_orth = raw - (raw @ q_cast) @ q_cast.T
    elif n_sites >= 2:
        r_orth = raw - raw.mean(dim=-1, keepdim=True)
    else:
        r_orth = raw
    # Row-wise RMS cap: ||R_i||_RMS <= rho * ||A_i||_RMS (exact bound on every sample, B=96 == B=1).
    a_rms = program.detach().square().mean(dim=-1, keepdim=True).sqrt()
    r_rms = (r_orth.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
    cap = rho * a_rms
    scale = cap * torch.tanh(r_rms / cap.clamp_min(1e-12)) / r_rms
    return torch.where(a_rms > 1e-12, r_orth * scale, torch.zeros_like(raw))

# ---------------------------------------------------------------------------
# Dual-Layer Sensor Hub (writes $OUT_DIR/sensors.jsonl + dual_layer_sensors.json)
# ---------------------------------------------------------------------------
class DualLayerSensorHub:
    """Unified recorder separating Module Intrinsic Health from Interface Coupling Quality."""

    def __init__(self, out_dir: Optional[Path], model: Optional[nn.Module] = None, every: int = 20):
        self.out_dir = Path(out_dir) if out_dir is not None else Path(os.environ.get("OUT_DIR", "."))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / "sensors.jsonl"
        self.every = max(1, int(every))
        self._plat_sens = None
        self._plat_log = None
        shared_sensors_path = Path(__file__).resolve().parents[2] / "analyses" / "_shared" / "sensors.py"
        if shared_sensors_path.is_file():
            try:
                sensors_mod = sys.modules.get("scp2000_shared_sensors")
                if sensors_mod is None:
                    spec = importlib.util.spec_from_file_location("scp2000_shared_sensors", shared_sensors_path)
                    if spec is not None and spec.loader is not None:
                        sensors_mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(sensors_mod)
                        sys.modules["scp2000_shared_sensors"] = sensors_mod
                if sensors_mod is not None:
                    plat_sensors_cls = getattr(sensors_mod, "Sensors", None)
                    plat_log_fn = getattr(sensors_mod, "log_sensor", None)
                    if callable(plat_sensors_cls) and model is not None:
                        os.environ.setdefault("OUT_DIR", str(self.out_dir))
                        self._plat_sens = plat_sensors_cls(model, every=every)
                    if callable(plat_log_fn):
                        self._plat_log = plat_log_fn
            except (ImportError, OSError, AttributeError, RuntimeError) as exc:
                warnings.warn(
                    f"Optional shared sensors module unavailable ({shared_sensors_path}): {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        self.step_records: List[Dict[str, Any]] = []
        self.warmstart_early_losses: Dict[str, float] = {}
        self.warmstart_grad_peak: float = 0.0
        self.cov_loss_fractions: List[float] = []
        self.disp_cos_history: List[float] = []
        self.disp_rms_ratio_history: List[float] = []
        self.site_first_layer_grads: List[float] = []
        self.muon_last_sensors: Dict[str, Any] = {}
        self.drug_head_grads: List[float] = []
        self.perturb_head_grads: List[float] = []
        self.sc_head_grads: List[float] = []
        self.split_prior_gate_history: List[float] = []

    def _append_jsonl(self, payload: Dict[str, Any]) -> None:
        try:
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except (OSError, TypeError, ValueError):
            pass

    def record_step(
        self,
        global_step: int,
        stage: str,
        losses: Mapping[str, Any],
        *,
        inputs: Optional[Tensor] = None,
        preds: Optional[Tensor] = None,
        grad_norm_total: Optional[float] = None,
        site_first_grad: Optional[float] = None,
        cov_loss_val: Optional[float] = None,
        disp_sensors: Optional[Mapping[str, float]] = None,
        muon_sensors: Optional[Mapping[str, Any]] = None,
        extra_values: Optional[Mapping[str, float]] = None,
    ) -> None:
        loss_tot = float(losses.get("total", 0.0))
        if stage == "stage1" and global_step <= 50:
            if global_step in (1, 5, 10, 20, 35, 50):
                self.warmstart_early_losses[f"step_{global_step}"] = loss_tot
            if grad_norm_total is not None:
                self.warmstart_grad_peak = max(self.warmstart_grad_peak, float(grad_norm_total))

        if site_first_grad is not None and math.isfinite(site_first_grad):
            self.site_first_layer_grads.append(float(site_first_grad))
        if cov_loss_val is not None and loss_tot > 1e-9:
            self.cov_loss_fractions.append(float(cov_loss_val) / loss_tot)
        if disp_sensors:
            cm = disp_sensors.get("same_study_disp_cos_mean", float("nan"))
            rr = disp_sensors.get("disp_rms_ptm_over_rna", float("nan"))
            if math.isfinite(cm):
                self.disp_cos_history.append(float(cm))
            if math.isfinite(rr):
                self.disp_rms_ratio_history.append(float(rr))
        if muon_sensors:
            self.muon_last_sensors = dict(muon_sensors)
        clean_extra: Dict[str, float] = {}
        if extra_values:
            for ek, ev in extra_values.items():
                if ev is not None and math.isfinite(float(ev)):
                    clean_extra[str(ek)] = float(ev)
            if "grad_norm_drug_head" in clean_extra:
                self.drug_head_grads.append(clean_extra["grad_norm_drug_head"])
            if "grad_norm_perturb_head" in clean_extra:
                self.perturb_head_grads.append(clean_extra["grad_norm_perturb_head"])
            if "grad_norm_sc_head" in clean_extra:
                self.sc_head_grads.append(clean_extra["grad_norm_sc_head"])
            if "split_prior_gate_mean" in clean_extra:
                self.split_prior_gate_history.append(clean_extra["split_prior_gate_mean"])

        if self._plat_sens is not None:
            # Ensure step 1 is also recorded alongside step % every == 0 so short runs & step-1 audits always appear
            eff_step = 0 if (global_step == 1 and self.every > 1) else global_step
            self._plat_sens.step(eff_step, losses=dict(losses), inputs=inputs, preds=preds, **clean_extra)
        elif global_step == 1 or global_step % self.every == 0:
            rec = {
                "step": int(global_step),
                "stage": stage,
                "t": time.time(),
                "losses": {k: float(v) for k, v in losses.items()},
                "grad_norm": grad_norm_total,
                "values": clean_extra,
            }
            self._append_jsonl(rec)

    def log_event(self, step: int, tag: str, metrics: Mapping[str, Any]) -> None:
        flat_num = {
            f"{tag}.{k}": float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        if self._plat_log is not None and flat_num:
            self._plat_log(step, **flat_num)
        self._append_jsonl({"step": int(step), "t": time.time(), "event": tag, "metrics": dict(metrics)})


    def summary_condition_heads(self) -> Dict[str, float]:
        def _st(arr: List[float], prefix: str) -> Dict[str, float]:
            if not arr:
                return {f"{prefix}_mean": 0.0, f"{prefix}_median": 0.0, f"{prefix}_nonzero_frac": 0.0}
            a = np.asarray(arr, dtype=np.float64)
            return {
                f"{prefix}_mean": round(float(np.mean(a)), 6),
                f"{prefix}_median": round(float(np.median(a)), 6),
                f"{prefix}_min": round(float(np.min(a)), 6),
                f"{prefix}_max": round(float(np.max(a)), 6),
                f"{prefix}_nonzero_frac": round(float(np.mean(a > 1e-8)), 4),
            }
        out: Dict[str, float] = {}
        out.update(_st(self.drug_head_grads, "grad_norm_drug_head"))
        out.update(_st(self.perturb_head_grads, "grad_norm_perturb_head"))
        out.update(_st(self.sc_head_grads, "grad_norm_sc_head"))
        if self.split_prior_gate_history:
            out["split_prior_gate_start"] = round(float(self.split_prior_gate_history[0]), 6)
            out["split_prior_gate_end"] = round(float(self.split_prior_gate_history[-1]), 6)
            out["split_prior_gate_mean"] = round(float(np.mean(self.split_prior_gate_history)), 6)
        return out

    def close(self) -> None:
        if self._plat_sens is not None:
            self._plat_sens.close()
