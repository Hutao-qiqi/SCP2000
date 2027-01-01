#!/usr/bin/env python3
"""Evaluates shared cellular program predictions against frozen baselines across four
orthogonal non-bulk and de-abundance dimensions. It separates pure program, shared residual,
and total dynamic forecasts to score measured stoichiometry, signaling bifurcation, cell-
line perturbation sensitivity, and single-cell transfer on non-sealed cohorts. This tests
whether inferred phosphorylation states reflect genuine signaling rather than protein
abundance.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import csv
import dataclasses
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_SRC_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _SRC_ROOT.parent
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import h5py
import numpy as np
import pandas as pd
from scipy import stats
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from shared_program import curriculum as C
from shared_program.biological_prior import (
    PORTABLE_MANIFEST,
    RNA_ASSETS,
    _complex_rna_features,
    _corum_memberships,
    _gene_axis,
    _ordered_indices,
)


def _scp2000_raw_cohorts_root() -> Path:
    for env_key in ("SCP2000_RAW_COHORTS_ROOT", "SCP_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


def resolve_intermediates_path(
    ws: Path,
    rel_subpath: str,
    *,
    default_base: str = "experiments/bulk/human_shared_program_20261123/intermediates",
) -> Path:
    """Resolve an intermediates path cleanly whether `SCP2000_INTERMEDIATES_ROOT` is unset, relative, or absolute."""
    sub = rel_subpath.lstrip("/")
    ws_path = Path(ws)
    ws_default = ws_path / default_base / sub
    env_raw = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if not env_raw:
        return ws_default

    env_path = Path(env_raw).expanduser()
    base_path = env_path if env_path.is_absolute() else (ws_path / env_path)
    candidates: List[Path] = [base_path / sub, base_path / default_base / sub]
    if default_base.endswith("human_shared_program_20261123/intermediates"):
        candidates.extend([
            base_path / "human_shared_program_20261123/intermediates" / sub,
            base_path / "bulk/human_shared_program_20261123/intermediates" / sub,
        ])
    elif default_base.endswith("expert_runs"):
        candidates.append(base_path / "expert_runs" / sub)
    candidates.append(ws_default)

    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _resolve_workspace_asset(
    ws: Path,
    canonical_rels: str | Path | Sequence[str],
    legacy_rels: str | Path | Sequence[str] = (),
) -> Path:
    """Prefer canonical workspace/repo asset paths; fall back to legacy paths only if present on disk."""
    ws_path = Path(ws)
    canon_list = (str(canonical_rels),) if isinstance(canonical_rels, (str, Path)) else tuple(str(r) for r in canonical_rels)
    leg_list = (str(legacy_rels),) if isinstance(legacy_rels, (str, Path)) else tuple(str(r) for r in legacy_rels)
    for rel in canon_list:
        cand_ws = ws_path / rel
        if cand_ws.exists():
            return cand_ws
        cand_repo = _REPO_ROOT / rel
        if cand_repo.exists():
            return cand_repo
    for rel in leg_list:
        cand_leg = ws_path / rel
        if cand_leg.exists():
            return cand_leg
    return ws_path / canon_list[0]


def resolve_cross_host_ckpt_path(
    raw_path: str | Path,
    ws: Path,
    bundle_path: Optional[Path] = None,
) -> Path:
    """Resolve checkpoint paths safely even when stored as absolute paths from another host."""
    raw_str = str(raw_path).strip()
    p = Path(raw_str)
    if p.is_file():
        return p
    ws_path = Path(ws)
    if not p.is_absolute():
        ws_cand = ws_path / p
        if ws_cand.is_file():
            return ws_cand
        if bundle_path is not None:
            rel_b = Path(bundle_path).parent / p
            if rel_b.is_file():
                return rel_b
        return ws_cand

    posix = p.as_posix()
    for anchor in ("experiments/", "checkpoints/", "runs/", "models/", "data/"):
        idx = posix.find(anchor)
        if idx >= 0:
            ws_cand = ws_path / posix[idx:]
            if ws_cand.is_file():
                return ws_cand
    if bundle_path is not None:
        b_dir = Path(bundle_path).parent
        for cand in (b_dir / p.name, b_dir / p.parent.name / p.name):
            if cand.is_file():
                return cand
    ws_base = ws_path / p.name
    if ws_base.is_file():
        return ws_base
    return p


def _atlas_asset_path(ws: Path, rel_inside_atlas: str) -> Path:
    bname = Path(rel_inside_atlas).name
    hit = _resolve_workspace_asset(
        ws,
        (
            f"atlas/atlas_v1_0/{rel_inside_atlas}",
            f"experiments/atlas/atlas_v1_0/{rel_inside_atlas}",
            f"reference/{bname}",
            bname,
        ),
        (f"03_code/scp2000_release/workspaces/atlas/atlas_v1_0/{rel_inside_atlas}",),
    )
    if hit.exists():
        return hit
    for env_k in ("SCP2000_SOURCE_DATA_ROOT", "SCP2000_DATA_ROOT", "REPRO_DATA_DIR"):
        ev = os.environ.get(env_k, "").strip()
        if ev:
            ep = Path(os.path.expandvars(ev)).expanduser()
            for cand in (ep / "reference" / bname, ep / bname):
                if cand.exists():
                    return cand
    return hit


WS = _scp2000_raw_cohorts_root()
EXCLUSION_TSV = WS / "experiments/bulk/measured_parent_benchmark_20261125/MEASURED_PARENT_PROTEIN_EXCLUSION_LIST.tsv"
NAT_DENY_TSV = WS / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv"
_BUNDLED_HELPERS = Path(__file__).resolve().parent / "_atlas_helpers"
AGY_STEP3 = (_BUNDLED_HELPERS / "step3_paired_multiomics_anchor.py") if (_BUNDLED_HELPERS / "step3_paired_multiomics_anchor.py").is_file() else _atlas_asset_path(WS, "discovery/step3_paired_multiomics_anchor.py")
AGY_STEP4B = (_BUNDLED_HELPERS / "step4b_geo_treatment_perturbations.py") if (_BUNDLED_HELPERS / "step4b_geo_treatment_perturbations.py").is_file() else _atlas_asset_path(WS, "discovery/step4b_geo_treatment_perturbations.py")
AGY_STEP4D = (_BUNDLED_HELPERS / "step4d_depmap_drug_sensitivity.py") if (_BUNDLED_HELPERS / "step4d_depmap_drug_sensitivity.py").is_file() else _atlas_asset_path(WS, "discovery/step4d_depmap_drug_sensitivity.py")
MPP_BENCH = (_BUNDLED_HELPERS / "mpp_bench.py") if (_BUNDLED_HELPERS / "mpp_bench.py").is_file() else (WS / "experiments/bulk/measured_parent_benchmark_20261125/code/mpp_bench.py")


def _load_mod(name: str, path: Path):
    mod_path = Path(path)
    if not mod_path.is_file():
        raise FileNotFoundError(f"Required external module not found: {mod_path}")
    sys_saved = list(sys.path)
    try:
        sys.path.insert(0, str(mod_path.parent))
        spec = importlib.util.spec_from_file_location(name, mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module {name} from {mod_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = sys_saved


class ExternalPriorProjector:
    """Exact FIT-calibrated RNA -> (rna_fit_z, sample_priors, delta_protein) projector for external cohorts."""

    def __init__(self, ws: Path, ds: C.PreparedDataset):
        self.ws = Path(ws)
        self.ds = ds
        prep_fitdev = resolve_intermediates_path(
            self.ws,
            "preparation/45128484768_1/prepare-fitdev",
            default_base="experiments/bulk/human_shared_program_20261123/intermediates",
        )
        with np.load(prep_fitdev / "fit_inputs.npz", allow_pickle=False) as fit_npz:
            self.rna_keys = fit_npz["rna_keys"].astype(str)
            fit_rna = fit_npz["rna"].astype(np.float32)

        vb = resolve_intermediates_path(
            self.ws,
            "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter",
            default_base="experiments/expert_runs",
        )
        with np.load(vb / "RNA_COORDINATES.npz", allow_pickle=False) as coord:
            self.c_mean = coord["mean"].astype(np.float32)
            self.c_scale = np.maximum(coord["scale"].astype(np.float32), 1e-5)

        # Frozen TPM->reference quantile cache
        cache_json = _atlas_asset_path(self.ws, "frozen_preprocessing_cache.json")
        c_obj = json.loads(cache_json.read_text(encoding="utf-8"))
        self.vocab = np.asarray(c_obj["vocab"], dtype=str)
        self.aliases = c_obj["aliases"]
        self.src_knots = np.asarray(c_obj["src_knots"], dtype=np.float64)
        self.dst_knots = np.asarray(c_obj["dst_knots"], dtype=np.float64)
        self.gene_lookup = {g: j for j, g in enumerate(self.vocab)}

        # Reconstruct exact FIT standardization statistics for pw, corum, dp_proj
        raw_dp_fit, _, _ = C._predict_rna_proteins(self.ws, fit_rna, self.rna_keys)
        self.dp_global = raw_dp_fit.mean(axis=0, dtype=np.float64).astype(np.float32)

        corum_path = resolve_intermediates_path(
            self.ws,
            "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt",
            default_base="experiments/bulk/human_shared_program_20261123/intermediates",
        )
        coord_rel, _ = RNA_ASSETS["coordinate"]
        with np.load(self.ws / PORTABLE_MANIFEST.parent / coord_rel, allow_pickle=False) as coordinate:
            genes_axis = _gene_axis(self.rna_keys)
            ordered = _ordered_indices(_gene_axis(coordinate["genes"]), genes_axis, "CORUM frozen RNA gene axis")
            self.corum_gene_mean = np.asarray(coordinate["mean"], dtype=np.float32)[ordered]
            self.corum_gene_scale = np.asarray(coordinate["scale"], dtype=np.float32)[ordered]
        self.complexes, _ = _corum_memberships(corum_path.read_bytes(), self.rna_keys)
        corum_fit = _complex_rna_features(fit_rna, self.complexes, self.corum_gene_mean, self.corum_gene_scale)

        feat_py = self.ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py"
        mod_f = _load_mod("_trans_features_4d", feat_py)
        dorothea_p = vb / "dorothea/dorothea_hs.tsv"
        uniprot_path = self.ws / "reference/uniprot_reviewed_human.tsv"
        pp_path = resolve_intermediates_path(
            self.ws,
            "v2_full_parent_pool/parent_pool.npz",
            default_base="experiments/bulk/human_shared_program_20261123/intermediates",
        )
        with np.load(pp_path, allow_pickle=False) as pp:
            parent_keys_arr = pp["parent_keys"].astype(str)
        acc_to_gene = {}
        with uniprot_path.open("r", encoding="utf-8") as fh_uni:
            for row in csv.DictReader(fh_uni, delimiter="\t"):
                acc = str(row.get("Entry", "")).strip()
                gstr = str(row.get("Gene Names (primary)", "")).strip()
                if acc and gstr and gstr != "nan":
                    acc_to_gene[acc] = gstr.split()[0].split(";")[0].upper()
        parent_genes = {acc_to_gene[a] for a in parent_keys_arr if a in acc_to_gene}
        self.tfm = mod_f.Transform(self.rna_keys, fit_rna, exclude_from_targets=parent_genes, dorothea=dorothea_p)
        pw_fit = np.hstack([
            np.asarray(self.tfm.holoenzyme(fit_rna)[1], dtype=np.float32),
            np.asarray(self.tfm.ligand_rec(fit_rna)[1], dtype=np.float32),
            np.asarray(self.tfm.tf_footprint(fit_rna)[1], dtype=np.float32),
        ]).astype(np.float32)

        _, _, v_dp = C._deterministic_svd_lowrank(torch.from_numpy(raw_dp_fit), q=192, niter=4, seed=20261124)
        self.v_dp = v_dp.numpy().astype(np.float32)
        dp_proj_fit = (raw_dp_fit @ self.v_dp).astype(np.float32)

        def _stats(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            return c.mean(axis=0, keepdims=True), np.maximum(c.std(axis=0, keepdims=True), 1e-5)

        self.pw_mu, self.pw_sd = _stats(pw_fit)
        self.co_mu, self.co_sd = _stats(corum_fit)
        self.dp_mu, self.dp_sd = _stats(dp_proj_fit)

    def quantile_to_fit_z(self, rna_q: np.ndarray, within_cohort_center: bool = False) -> np.ndarray:
        """Convert rna_reference_quantile [N, 19938] to rna_fit_z [N, 19938]."""
        q_clean = np.where(np.isfinite(rna_q), rna_q, self.c_mean[None, :]).astype(np.float32)
        z = ((q_clean - self.c_mean[None, :]) / self.c_scale[None, :]).astype(np.float32)
        if within_cohort_center and len(z) >= 2:
            z = z - z.mean(axis=0, keepdims=True)
        return z

    def build_priors_and_dp(
        self,
        rna_fit_z: np.ndarray,
        group_ids: Optional[np.ndarray] = None,
        *,
        within_cohort_center: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        raw_dp, _, _ = C._predict_rna_proteins(self.ws, rna_fit_z, self.rna_keys)
        if within_cohort_center and group_ids is not None and len(rna_fit_z) >= 2 and len(group_ids) == len(rna_fit_z):
            dp_c = np.empty_like(raw_dp)
            for g in np.unique(group_ids):
                sel = group_ids == g
                mu = raw_dp[sel].mean(axis=0, keepdims=True) if sel.sum() >= 2 else self.dp_global[None, :]
                dp_c[sel] = raw_dp[sel] - mu
        elif within_cohort_center and len(raw_dp) >= 2:
            mu = raw_dp.mean(axis=0, keepdims=True)
            dp_c = raw_dp - mu
        else:
            dp_c = raw_dp - self.dp_global[None, :]

        corum_ext = _complex_rna_features(rna_fit_z, self.complexes, self.corum_gene_mean, self.corum_gene_scale)
        pw_ext = np.hstack([
            np.asarray(self.tfm.holoenzyme(rna_fit_z)[1], dtype=np.float32),
            np.asarray(self.tfm.ligand_rec(rna_fit_z)[1], dtype=np.float32),
            np.asarray(self.tfm.tf_footprint(rna_fit_z)[1], dtype=np.float32),
        ]).astype(np.float32)
        dp_proj_ext = (raw_dp @ self.v_dp).astype(np.float32)

        def _apply(arr, mu, sd, scale):
            c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            return ((c - mu) / sd * scale).astype(np.float32)

        priors = np.hstack([
            _apply(pw_ext, self.pw_mu, self.pw_sd, 1.0),
            _apply(corum_ext, self.co_mu, self.co_sd, 0.8),
            _apply(dp_proj_ext, self.dp_mu, self.dp_sd, 1.2),
        ]).astype(np.float32)
        return priors, dp_c.astype(np.float32)


@torch.no_grad()
def _calibrate_fit_loso_bulk_gates(
    bundle_core: Mapping[str, Any],
    ds: C.PreparedDataset,
    device: torch.device,
) -> Tuple[float, float]:
    """Fit scalar bulk synthesis gates (gamma_bulk_dsh, gamma_bulk_dtot) strictly on FIT via exact LOSO covariance."""
    raw_cp = bundle_core.get("ckpt_path")
    ck_path: Optional[Path] = Path(raw_cp) if isinstance(raw_cp, (str, Path)) else None
    if ck_path is not None and (ck_path.parent / "metrics.json").exists():
        m_js = json.loads((ck_path.parent / "metrics.json").read_text(encoding="utf-8"))
        if m_js.get("gamma_bulk_formula") == "exact_fit_loso_cov":
            return float(m_js["gamma_bulk_dsh"]), float(m_js["gamma_bulk_dtot"])

    fit_out = forward_v2_external(
        {**bundle_core, "gamma_bulk_dsh": 1.0, "gamma_bulk_dtot": 1.0},
        ds,
        ds.fit_rna,
        ds.fit_priors,
        ds.fit_delta_protein,
        ds.fit_F0,
        ds.fit_group_ids,
        ref_rna=ds.fit_rna,
        ref_priors=ds.fit_priors,
        ref_group_ids=ds.fit_group_ids,
    )
    obs = np.asarray(ds.fit_mask, dtype=bool)
    studies = np.asarray(ds.fit_studies).astype(str)
    uniq_st = np.unique(studies)

    def _obs_ws_rms(arr: np.ndarray) -> float:
        x = np.where(obs, arr, 0.0).astype(np.float32)
        for st in uniq_st:
            sel = studies == st
            ms = obs[sel]
            x[sel] = np.where(ms, x[sel] - x[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
        v = x[obs]
        return float(np.sqrt(np.mean(v * v))) if len(v) else 1.0

    sig_y = _obs_ws_rms(ds.fit_ptm - fit_out["Fnew"])
    sig_dsh = max(_obs_ws_rms(fit_out["D_shared"]), 1e-6)
    sig_dtot = max(_obs_ws_rms(fit_out["D_total"]), 1e-6)
    sig_sr = _obs_ws_rms(fit_out["D_total"] - fit_out["D_shared"])

    eta_u = 0.15
    r_3c = 0.115
    if ck_path is not None and (ck_path.parent / "metrics.json").exists():
        m_js = json.loads((ck_path.parent / "metrics.json").read_text(encoding="utf-8"))
        eta_u = float(m_js.get("eta_used", m_js.get("site_readout_eta_used", 0.15)))
        r_3c = float(m_js.get("fit_loso_readout_pooled_pcc", 0.115))

    cov_dsh = max(eta_u, 0.0) * sig_y * sig_dsh
    cov_3c = max(r_3c, 0.0) * sig_y * sig_sr
    g_dsh = float(np.clip(cov_dsh / (sig_dsh * sig_dsh), 0.25, 1.0))
    g_dtot = float(np.clip((cov_dsh + cov_3c) / (sig_dtot * sig_dtot), 0.25, 1.0))
    return round(g_dsh, 5), round(g_dtot, 5)


@torch.no_grad()
def load_v2_model(
    ckpt_path: Any,
    ds: C.PreparedDataset,
    device: torch.device,
    *,
    ws: Optional[Path] = None,
) -> Dict[str, Any]:
    ck_path: Optional[Path] = Path(ckpt_path) if isinstance(ckpt_path, (str, Path)) else None
    ck = ckpt_path if isinstance(ckpt_path, dict) else torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg_fields = {f.name for f in dataclasses.fields(C.CurriculumConfig)}
    cfg_kw = {k: v for k, v in ck["config"].items() if k in cfg_fields}
    cfg = C.CurriculumConfig(**cfg_kw)
    model_state = ck["model_state"]
    if any(str(k).startswith("sample_encoder.split_prior_gate.") for k in model_state) and not cfg.split_prior_gated:
        cfg = dataclasses.replace(cfg, split_prior_gated=True)

    model = C.BatchedSharedProgram(
        ds.fit_rna.shape[1],
        ds.fit_priors.shape[1],
        ds.local_site_feat.shape[1],
        ds.intra_site_feat.shape[1],
        ds.parent_ctx_feat.shape[1],
        config=cfg,
        n_scored_sites=len(ds.scored_site_keys),
    ).to(device)
    model.load_state_dict(model_state, strict=True)
    model.eval()
    pack = C.ParentBucketPack(
        torch.from_numpy(ds.catalogue_parent_ids), ds.geometry_pairs, ds.geometry_distances
    ).to(device)
    cond_pack = C.ParentBucketPack(
        torch.from_numpy(ds.cond_parent_ids), ds.cond_geometry_pairs, ds.cond_geometry_distances
    ).to(device)

    # Precompute static 133,113-site tower outputs & c=0 baseline of 3-layer FiLM + cond_head ONCE per checkpoint!
    ws_root = Path(ws) if ws is not None else WS
    loc_t = torch.from_numpy(ds.local_site_feat).to(device)
    int_t = torch.from_numpy(ds.intra_site_feat).to(device)
    pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
    if model.site_tower.esm2_adapter is not None and cfg.esm2_layer != "L33":
        from shared_program.switches import load_esm2_midlayer_features
        fit_obs_cols_g4 = np.flatnonzero(ds.fit_mask.any(axis=0))
        fit_cat_idx_g4 = ds.scored_site_indices[fit_obs_cols_g4]
        esm2_z_np, _, _ = load_esm2_midlayer_features(ws_root, cfg.esm2_cache_dir, cfg.esm2_layer, fit_cat_idx_g4, ds.catalogue_parent_ids)
        non_esm_loc_t = torch.from_numpy(ds.local_site_feat[:, :501].copy()).to(device)
        non_esm_int_t = torch.from_numpy(ds.intra_site_feat[:, :501].copy()).to(device)
        esm2_z_t = torch.from_numpy(esm2_z_np).to(device)
        loc_t, int_t, _ = model.site_tower.esm2_adapter(
            non_esm_loc_t, non_esm_int_t, esm2_z_t, pack.parent_ids, pack.parent_counts, pack.parent_multi
        )
    sc_idx_t = torch.from_numpy(ds.scored_site_indices).to(device)
    cond_pos_t = torch.from_numpy(ds.cond_scored_positions).to(device)
    cond_full_t = torch.from_numpy(ds.cond_full_indices).to(device)

    shallow_full = model.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack.parent_ids)
    zero_c1 = shallow_full.new_zeros((1, 256))
    h1_0, _ = model.site_tower.film1(shallow_full.unsqueeze(0), zero_c1, enabled=True)
    h2_0 = model.site_tower.attention.forward_all_sites(h1_0, pack)
    h2_0, _ = model.site_tower.film2(h2_0, zero_c1, enabled=True)
    common_full, intra_full = model.site_tower.split_full_catalogue(
        model.site_tower.common_head(h2_0[0]), model.site_tower.intra_head(h2_0[0]), pack
    )
    static_full = common_full + model.site_tower.tau_div * intra_full
    static_sc = static_full.index_select(0, sc_idx_t)
    shallow_sc = shallow_full.index_select(0, sc_idx_t)
    intra_feat_sc = int_t.index_select(0, sc_idx_t)

    # Conditional 3-layer FiLM + cond_head c=0 baseline on cond_pack
    shallow_c = shallow_full.index_select(0, cond_full_t)
    hc1_0, _ = model.site_tower.film1(
        shallow_c.unsqueeze(0), zero_c1, enabled=True, collect_stats=False
    )
    hc2_0 = model.site_tower.attention.forward_all_sites(
        hc1_0, cond_pack, query_positions=cond_pos_t
    )
    hc2_0, _ = model.site_tower.film2(
        hc2_0, zero_c1, enabled=True, collect_stats=False
    )
    lc_0, _ = model.site_tower.film3(
        model.site_tower.cond_head(hc2_0) / 2.5, zero_c1,
        enabled=True, collect_stats=False,
    )
    base_cond_sc = lc_0[0]

    alpha_sc = model.alpha_head(torch.cat((shallow_sc, intra_feat_sc), dim=-1)).squeeze(-1)
    # Include model.prot_post_head.stoich_beta_base (0.42) per curriculum.py
    beta_p_sc = (
        model.prot_post_head.stoich_beta_base
        + model.alpha_post_head(torch.cat((shallow_sc, intra_feat_sc), dim=-1)).squeeze(-1)
        if (model.prot_post_head is not None and model.alpha_post_head is not None)
        else None
    )
    res_site_sc = model.residual_site(shallow_sc)
    scored_pids = pack.parent_ids.index_select(0, sc_idx_t)

    # Precompute FIT reference encoder anchors once per checkpoint
    r_fit_t = torch.from_numpy(ds.fit_rna).to(device)
    p_fit_t = torch.from_numpy(ds.fit_priors).to(device)
    g_fit_t = torch.from_numpy(ds.fit_group_ids).to(device)

    core = {
        "ckpt_path": ck_path,
        "model": model,
        "cfg": cfg,
        "cond_pack": cond_pack,
        "cond_pos_t": cond_pos_t,
        "shallow_c": shallow_c,
        "base_cond_sc": base_cond_sc,
        "static_sc": static_sc,
        "shallow_sc": shallow_sc,
        "alpha_sc": alpha_sc,
        "beta_p_sc": beta_p_sc,
        "res_site_sc": res_site_sc,
        "scored_pids": scored_pids,
        "r_fit_t": r_fit_t,
        "p_fit_t": p_fit_t,
        "g_fit_t": g_fit_t,
    }
    core["sc_idx_t"] = sc_idx_t
    ckpt_label = f"{ck_path.parent.name}/{ck_path.name}" if ck_path is not None else "<in-memory-ckpt>"
    if model.comp_gamma_dsh is not None and model.comp_gamma_3c is not None:
        g_dsh = float(model.comp_gamma_dsh.item())
        g_3c = float(model.comp_gamma_3c.item())
        core["gamma_bulk_dsh"] = g_dsh
        core["gamma_bulk_dtot"] = g_3c
        core["use_component_gate"] = True
        print(f"[4D-Gate] {ckpt_label}: Pure-FIT Component Gate gamma_dsh={g_dsh:.4f}, gamma_3c={g_3c:.4f}", flush=True)
    else:
        g_dsh, g_dtot = _calibrate_fit_loso_bulk_gates(core, ds, device)
        core["gamma_bulk_dsh"] = g_dsh
        core["gamma_bulk_dtot"] = g_dtot
        core["use_component_gate"] = False
        print(f"[4D-Gate] {ckpt_label}: FIT-LOSO gamma_bulk_dsh={g_dsh:.4f}, gamma_bulk_dtot={g_dtot:.4f}", flush=True)
    return core


@torch.no_grad()
def forward_v2_external(
    bundle: Mapping[str, Any],
    ds: C.PreparedDataset,
    rna_z: np.ndarray,
    priors: np.ndarray,
    delta_protein: np.ndarray,
    F0_33k: np.ndarray,
    group_ids: np.ndarray,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    batch_rows: int = 16,
    within_cohort_center: bool = False,
) -> Dict[str, np.ndarray]:
    """Exact V2 forward pass with strict single-sample-invariant (`within_cohort_center=False`, B=1 == B=N) default."""
    model: C.BatchedSharedProgram = bundle["model"]
    device = next(model.parameters()).device
    cond_pack: C.ParentBucketPack = bundle["cond_pack"]
    cond_pos_t: torch.Tensor = bundle["cond_pos_t"]
    shallow_c: torch.Tensor = bundle["shallow_c"]
    base_cond_sc: torch.Tensor = bundle["base_cond_sc"]
    static_sc: torch.Tensor = bundle["static_sc"]
    alpha_sc: torch.Tensor = bundle["alpha_sc"]
    beta_p_sc: Optional[torch.Tensor] = bundle["beta_p_sc"]
    res_site_sc: torch.Tensor = bundle["res_site_sc"]
    scored_pids: torch.Tensor = bundle["scored_pids"]
    gamma_dsh = float(bundle.get("gamma_bulk_dsh", 1.0))
    gamma_dtot = float(bundle.get("gamma_bulk_dtot", 1.0))

    r_t = torch.from_numpy(np.asarray(rna_z, dtype=np.float32)).to(device)
    p_t = torch.from_numpy(np.asarray(priors, dtype=np.float32)).to(device)
    g_t = torch.from_numpy(np.asarray(group_ids, dtype=np.int64)).to(device)
    r_ref = torch.from_numpy(np.asarray(ref_rna, dtype=np.float32)).to(device) if ref_rna is not None else bundle["r_fit_t"]
    p_ref = torch.from_numpy(np.asarray(ref_priors, dtype=np.float32)).to(device) if ref_priors is not None else bundle["p_fit_t"]
    g_ref = torch.from_numpy(np.asarray(ref_group_ids, dtype=np.int64)).to(device) if ref_group_ids is not None else bundle["g_fit_t"]
    f0_t = torch.from_numpy(np.asarray(F0_33k, dtype=np.float32)).to(device)
    dp_t = torch.from_numpy(np.asarray(delta_protein, dtype=np.float32)).to(device)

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
    h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)

    # Under strict single-sample invariance (within_cohort_center=False), unseen groups
    # use strictly the frozen FIT global_h_anchor with zero test-batch mean/EB adaptation.
    if within_cohort_center:
        q_sum = h.new_zeros((max_g, enc.condition_dim))
        q_cnt = h.new_zeros((max_g, 1))
        q_sum.index_add_(0, g_t, h)
        q_cnt.index_add_(0, g_t, h.new_ones((h.shape[0], 1)))
        unseen_multi = (g_cnt == 0) & (q_cnt >= 2)
        w_eb = q_cnt / (q_cnt + 8.0)
        q_mean = q_sum / q_cnt.clamp_min(1.0)
        h_anchors = torch.where(unseen_multi, w_eb * q_mean + (1.0 - w_eb) * global_h_anchor, h_anchors)
        eff_g_t = g_t
    else:
        known_ref_row = (g_t >= 0) & (g_t < max_g) & (g_cnt.squeeze(-1).index_select(0, g_t.clamp(0, max_g - 1)) > 0)
        uniq_unseen = max(max_g, 10000) + torch.arange(g_t.shape[0], device=device, dtype=torch.long)
        eff_g_t = torch.where(known_ref_row, g_t, uniq_unseen)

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
    if model.acute_feedback_head is not None:
        du_ac, d_acute_sites_all = model.acute_feedback_head.forward_du_and_site_delta(
            r_t, eff_g_t, bundle["sc_idx_t"]
        )
        du_cond = du_cond + du_ac
    if model.lineage_encoder is not None:
        c_film = model.lineage_encoder(
            r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref, group_ids=eff_g_t, deterministic=True
        )
    else:
        c_film = delta_c
    samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

    # Precompute r_for_prot and z_h192 (strictly single-sample-invariant unless within_cohort_center=True)
    bsz = r_t.shape[0]
    has_prot_post = (
        model.prot_post_head is not None
        and beta_p_sc is not None
        and bool(model.prot_post_head.ready.item())
    )
    dp_post_par_all = None
    if has_prot_post:
        r_for_prot = r_t
        if within_cohort_center and bsz >= 2:
            n_g_p = model.prot_post_head.rna_group_has.shape[0]
            safe_gp = g_t.clamp(min=0, max=max(n_g_p - 1, 0))
            has_gp = (g_t >= 0) & (g_t < n_g_p) & model.prot_post_head.rna_group_has.index_select(0, safe_gp)
            if bool((~has_gp).any().item()):
                r_for_prot = r_t.clone()
                for ug in torch.unique(g_t[~has_gp]).tolist():
                    sel_u = g_t == int(ug)
                    nu = int(sel_u.sum().item())
                    if nu >= 2:
                        w_u = float(nu) / (float(nu) + 8.0)
                        mu_fit = model.prot_post_head.rna_mean[None, :]
                        r_for_prot[sel_u] = r_for_prot[sel_u] - w_u * (r_for_prot[sel_u].mean(0, keepdim=True) - mu_fit)
        dp_post_par_all = model.prot_post_head(emb, r_for_prot, eff_g_t)

    has_jive = (
        model.config.site_readout_mode == "jive_anchor_loso"
        and model.jive_ready is not None
        and bool(model.jive_ready.item())
        and model.site_readout_gate is not None
    )
    z_h192_all = None
    w_jive_eff = None
    active_gate = None
    if has_jive:
        active_gate = model.site_readout_gate > 0
        z_h192_all = C.transform_rna_h192_anchored_torch(
            r_t, eff_g_t, model.jive_clip_lo, model.jive_clip_hi,
            model.jive_pca_mean, model.jive_pca_proj,
            model.jive_std_mean, model.jive_std_scale,
            model.jive_group_means, model.jive_group_has,
        )
        if within_cohort_center and bsz >= 2:
            n_gj = model.jive_group_has.shape[0]
            safe_gj = g_t.clamp(min=0, max=max(n_gj - 1, 0))
            has_gj = (g_t >= 0) & (g_t < n_gj) & model.jive_group_has.index_select(0, safe_gj)
            if bool((~has_gj).any().item()):
                z_h192_all = z_h192_all.clone()
                for ug in torch.unique(g_t[~has_gj]).tolist():
                    sel_u = g_t == int(ug)
                    nu = int(sel_u.sum().item())
                    if nu >= 2:
                        w_u = float(nu) / (float(nu) + 8.0)
                        z_h192_all[sel_u] = z_h192_all[sel_u] - w_u * z_h192_all[sel_u].mean(0, keepdim=True)
        w_jive_eff = torch.where(active_gate[:, None], model.jive_site_w, torch.zeros_like(model.jive_site_w))

    n_sc = static_sc.shape[0]
    prog_np = np.empty((bsz, n_sc), dtype=np.float32)
    res_np = np.empty((bsz, n_sc), dtype=np.float32)
    dsh_np = np.empty((bsz, n_sc), dtype=np.float32)
    dtot_np = np.empty((bsz, n_sc), dtype=np.float32)
    fnew_np = np.empty((bsz, n_sc), dtype=np.float32)

    has_cond = bool(delta_c.ne(0).any().item() or c_film.ne(0).any().item() or du_cond.ne(0).any().item())
    use_lin_film = model.lineage_encoder is not None
    dl_offset = (
        model.fit_delta_l_mean.unsqueeze(0)
        if (model.fit_delta_l_mean is not None and model.fit_delta_l_mean.shape[0] == static_sc.shape[0])
        else None
    )
    film_chunk = max(1, min(int(batch_rows), 4))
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
                h_in = shallow_c.unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                h1, _ = model.site_tower.film1(
                    h_in, cf_sub, enabled=True, collect_stats=False
                )
                h2 = model.site_tower.attention.forward_all_sites(
                    h1, cond_pack, query_positions=cond_pos_t
                )
                h2, _ = model.site_tower.film2(
                    h2, cf_sub, enabled=True, collect_stats=False
                )
                l_c, _ = model.site_tower.film3(
                    model.site_tower.cond_head(h2) / 2.5, cf_sub,
                    enabled=True, collect_stats=False,
                )
                l_sc = l_c.float()
                delta_l = l_sc - base_cond_sc.unsqueeze(0)
                if dl_offset is not None:
                    delta_l = delta_l - dl_offset
                active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
                u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                dc_parts.append(torch.matmul(du_sub, static_sc.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
            d_co_c = torch.cat(dc_parts, dim=0)
        else:
            d_co_c = torch.zeros_like(d_st_c)
        if d_acute_sites_all is not None:
            d_co_c = d_co_c + d_acute_sites_all[r0:r1]
        prog_c = d_st_c + d_co_c

        df_c = dp_t[r0:r1].index_select(1, scored_pids) * alpha_sc[None, :]
        if dp_post_par_all is not None:
            df_c = df_c + dp_post_par_all[r0:r1].index_select(1, scored_pids) * beta_p_sc[None, :]
        fn_c = f0_t[r0:r1] + df_c

        res_raw_c = torch.matmul(samp_res[r0:r1], res_site_sc.T) / math.sqrt(model.config.hidden_dim)
        res_c = C.bounded_residual(
            prog_c, res_raw_c, model.config.residual_fraction, mode=model.config.residual_mode, l_basis=l_basis_sc
        )
        dsh_c = prog_c + res_c
        if z_h192_all is not None and w_jive_eff is not None and active_gate is not None:
            sr_c = torch.where(active_gate[None, :], torch.matmul(z_h192_all[r0:r1], w_jive_eff.T), torch.zeros_like(prog_c))
            dtot_c = dsh_c + sr_c
        else:
            dtot_c = dsh_c

        prog_np[r0:r1] = prog_c.detach().cpu().numpy()
        res_np[r0:r1] = res_c.detach().cpu().numpy()
        dsh_np[r0:r1] = dsh_c.detach().cpu().numpy()
        dtot_np[r0:r1] = dtot_c.detach().cpu().numpy()
        fnew_np[r0:r1] = fn_c.detach().cpu().numpy()

    return {
        "D_prog": prog_np,
        "D_res": res_np,
        "D_shared": dsh_np,
        "D_total": dtot_np,
        "Fnew": fnew_np,
        "Yhat_prog_F0": F0_33k + gamma_dsh * prog_np,
        "Yhat_shared_F0": F0_33k + gamma_dsh * dsh_np,
        "Yhat_shared_Fnew": fnew_np + gamma_dsh * dsh_np,
        "Yhat_total": (
            fnew_np + gamma_dsh * dsh_np + gamma_dtot * (dtot_np - dsh_np)
            if bool(bundle.get("use_component_gate", False))
            else (fnew_np + gamma_dtot * dtot_np)
        ),
        "emb_256": emb.detach().cpu().numpy().astype(np.float32),
        "Usteady": u_steady.detach().cpu().numpy().astype(np.float32),
        "deltaU": du_cond.detach().cpu().numpy().astype(np.float32),
        "gamma_bulk_dsh": gamma_dsh,
        "gamma_bulk_dtot": gamma_dtot,
    }


# ==============================================================================
# DIMENSION 1: TRUE MEASURED STOICHIOMETRY (Y - P_measured) ON NON-SEALED COHORTS
# ==============================================================================
@torch.no_grad()
def eval_dimension1_stoichiometry(
    models: Mapping[str, Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: ExternalPriorProjector,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate V2 (D_prog=U*L, D_shared=U*L+R, D_total, Fnew) vs V1 on measured stoichiometry R = Y - P_measured."""
    ws = proj.ws
    # 1A. CPTAC DEV paired measured parent protein (PARENT_ABUNDANCE_DEV.npy, 0 VAL/NAT204 donors)
    pa_dev = np.load(ws / "experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE/PARENT_ABUNDANCE_DEV.npy").astype(np.float64)
    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
    p_meas_dev_33k = pa_dev[:, scored_pids]
    y_dev_33k = np.where(ds.dev_mask, ds.dev_ptm, np.nan).astype(np.float64)
    f0_dev_33k = ds.dev_F0.astype(np.float64)

    # V1 DEV prediction on B2 (mapped into 33k)
    v1_dev_33k = np.full_like(y_dev_33k, np.nan)
    v1_dev_33k[:, ds.b2_in_scored] = ds.v101_dev_base

    # Exclude any donor on MEASURED_PARENT_PROTEIN_EXCLUSION_LIST.tsv just in case
    excl_tsv = ws / "experiments/bulk/measured_parent_benchmark_20261125/MEASURED_PARENT_PROTEIN_EXCLUSION_LIST.tsv"
    with excl_tsv.open("r", encoding="utf-8") as fh_excl:
        excl_donors = {r["donor_key"] for r in csv.DictReader(fh_excl, delimiter="\t")}
    dev_studies = np.array([s.split(":", 1)[0] for s in ds.dev_sample_ids])
    dev_donors = ds.dev_donors.astype(str)
    keep_dev = np.array([d not in excl_donors and d.split(":")[-1] not in excl_donors for d in dev_donors], dtype=bool)

    dev_preds = {}
    for m_name, mb in models.items():
        dev_preds[m_name] = forward_v2_external(
            mb, ds, ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )

    def _colcorr(a: np.ndarray, b: np.ndarray, min_obs: int = 6) -> np.ndarray:
        m = np.isfinite(a) & np.isfinite(b)
        n = m.sum(0)
        with np.errstate(all="ignore"):
            a0, b0 = np.where(m, a, 0.0), np.where(m, b, 0.0)
            ma, mb = a0.sum(0) / np.maximum(n, 1), b0.sum(0) / np.maximum(n, 1)
            da, db = np.where(m, a0 - ma, 0.0), np.where(m, b0 - mb, 0.0)
            vx, vy = (da * da).sum(0), (db * db).sum(0)
            r = (da * db).sum(0) / np.sqrt(np.maximum(vx * vy, 1e-24))
        r[(n < min_obs) | ~np.isfinite(r) | (vx < 1e-12) | (vy < 1e-12)] = np.nan
        return r

    def _centre(x: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return x - np.nanmean(x, axis=0, keepdims=True)

    rng = np.random.default_rng(682)
    slice_rows = []

    # Score per-study on DEV
    for st in sorted(np.unique(dev_studies[keep_dev])):
        rr = np.flatnonzero((dev_studies == st) & keep_dev)
        if len(rr) < 8:
            continue
        P = y_dev_33k[rr]
        PR = p_meas_dev_33k[rr]
        F0 = f0_dev_33k[rr]
        V1 = v1_dev_33k[rr]
        m_ok = np.isfinite(P) & np.isfinite(PR) & np.isfinite(V1)
        keep_c = m_ok.sum(0) >= 6
        if keep_c.sum() < 50:
            continue
        Pm = np.where(m_ok[:, keep_c], P[:, keep_c], np.nan)
        PRm = np.where(m_ok[:, keep_c], PR[:, keep_c], np.nan)
        cP, cPR = _centre(Pm), _centre(PRm)
        R_true = cP - cPR
        perms = [rng.permutation(len(rr)) for _ in range(5)]
        Rs_shuf = [cP - cPR[p] for p in perms]

        arms_dyn = {"v1_state": np.where(m_ok[:, keep_c], (V1 - F0)[:, keep_c], np.nan)}
        arms_tot = {
            "measured_protein": PRm,
            "F0": np.where(m_ok[:, keep_c], F0[:, keep_c], np.nan),
            "v1_total": np.where(m_ok[:, keep_c], V1[:, keep_c], np.nan),
        }
        for m_name, vp in dev_preds.items():
            arms_dyn[f"{m_name}_D_prog"] = np.where(m_ok[:, keep_c], vp["D_prog"][rr][:, keep_c], np.nan)
            arms_dyn[f"{m_name}_D_shared"] = np.where(m_ok[:, keep_c], vp["D_shared"][rr][:, keep_c], np.nan)
            arms_dyn[f"{m_name}_D_total"] = np.where(m_ok[:, keep_c], vp["D_total"][rr][:, keep_c], np.nan)
            arms_tot[f"{m_name}_Fnew"] = np.where(m_ok[:, keep_c], vp["Fnew"][rr][:, keep_c], np.nan)
            arms_tot[f"{m_name}_Yhat_shared"] = np.where(m_ok[:, keep_c], vp["Yhat_shared_Fnew"][rr][:, keep_c], np.nan)
            arms_tot[f"{m_name}_Yhat_total"] = np.where(m_ok[:, keep_c], vp["Yhat_total"][rr][:, keep_c], np.nan)

        row_d: Dict[str, Any] = {"stratum": "DEV_CPTAC_NonSealed", "study": st, "n_samples": len(rr), "n_sites": int(keep_c.sum())}
        for k, mat in arms_tot.items():
            row_d[f"site_r_Y_{k}"] = float(np.nanmedian(_colcorr(mat, Pm)))
        for k, mat in arms_dyn.items():
            r_stoich = float(np.nanmedian(_colcorr(mat, R_true)))
            r_shuf = float(np.nanmean([np.nanmedian(_colcorr(mat, r_s)) for r_s in Rs_shuf]))
            row_d[f"stoich_r_{k}"] = r_stoich
            row_d[f"stoich_excess_over_shuf_{k}"] = r_stoich - r_shuf
            # Partial correlation r(D, Y | P_measured): correlation of D with residual of Y regressed on P_measured
            row_d[f"dyn_r_Y_{k}"] = float(np.nanmedian(_colcorr(mat, cP)))
        slice_rows.append(row_d)

    # 1B. Unseen External Studies (breast_apollo_2025, pediatric_brain_pilot) & Unseen_NAT_Normal_non204
    mpp_path = ws / "experiments/bulk/measured_parent_benchmark_20261125/code/mpp_bench.py"
    mpp = _load_mod("_mpp_bench_4d", mpp_path)
    agy = mpp.load_agy()
    maps = agy.build_site_and_kinase_maps()
    n_axis = len(maps["site_keys"])
    acc2gene = maps["acc2gene"]
    axis_gene = np.array([str(x) for x in maps["axes"]["parent_symbol"]], dtype=object)
    gene_of_col = {int(c): gname for c, gname in zip(maps["axes"]["cols"], axis_gene)}
    osi_map = defaultdict(list)
    with closing(sqlite3.connect(f"file:{mpp.DB}?mode=ro", uri=True)) as con:
        for mid, fi, acc, res, pos in con.execute(
            "select matrix_id, feature_index, canonical_accession, residue, canonical_position from omics_site_identity "
            "where canonical_accession is not null and residue is not null and canonical_position is not null"
        ):
            osi_map[mid].append((int(fi), f"{acc}:{res}{int(pos)}"))
        phos_mid = {pid: mid for mid, pid in con.execute("select matrix_id, product_id from omics_matrix where assay_type='ms_phosphoproteome'")}
    with Path(mpp.INDEX).open("r", encoding="utf-8") as fh_idx:
        idx_map = {r["cohort_id"]: r for r in csv.DictReader(fh_idx, delimiter="\t")}
    man_df = pd.read_csv(_atlas_asset_path(ws, "ATLAS_BULK_MANIFEST.tsv"), sep="\t")
    expr_by_cid = dict(zip(man_df["cohort_id"], man_df["expression_path"]))
    nat_deny_tsv = ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv"
    with nat_deny_tsv.open("r", encoding="utf-8") as fh_deny:
        deny = {r["path"] for r in csv.DictReader(fh_deny, delimiter="\t")}

    tmp_log: Dict[str, Any] = {}
    keys, nat, split_studies, bad_val_studies, rowkey = mpp.split_identities(tmp_log, out_dir)
    sealed = keys["val"] | nat
    sealed_loose = {mpp.loose(k) for k in sealed}
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}

    ext_cohorts = [
        ("Paired.breast_apollo_2025_rna_protein_phospho_raw_unimputed.tumor", "Unseen_External_Study"),
        ("Paired.pediatric_brain_pilot.tumor", "Unseen_External_Study"),
        ("Paired.uterus_dou2020.normal", "Unseen_NAT_Normal_non204"),
        ("Paired.throat_huang2021.normal", "Unseen_NAT_Normal_non204"),
        ("Paired.lung_satpathy2021.normal", "Unseen_NAT_Normal_non204"),
    ]
    packed_mod = _load_mod("_packed_runner_4d", _atlas_asset_path(ws, "run_atlas_batch_packed.py"))
    ext_boot_slices: List[Dict[str, Any]] = []

    for cid, target_stratum in ext_cohorts:
        study, phos, prot = mpp.COHORTS[cid]
        h5 = idx_map[cid]["h5_path"]
        sub = cid.split(".")[-1] if cid.count(".") >= 2 else ""
        protman = mpp.read_manifest(prot)
        phosman = mpp.read_manifest(phos)
        paths = [h5, str(mpp.PC / prot / "matrices" / f"{prot}.native.h5"), str(mpp.PC / phos / "matrices" / f"{phos}.native.h5"), expr_by_cid[cid]]
        assert not (set(paths) & deny), f"Denied path in {paths}"
        with h5py.File(h5, "r") as f:
            sids = [x.decode() for x in f["sample_ids"][:]]
        alias = {}
        for man in (protman, phosman):
            for s, r in man.items():
                alias.setdefault(s, r)
                if r["src"]:
                    alias.setdefault(r["src"], r)
        resolved, _ = mpp.resolve_pred(sids, alias, sub)
        in_split = bool({study, phos, prot} & split_studies)
        kept = []
        for i, d, t in resolved:
            if d in sealed or mpp.loose(d) in sealed_loose:
                continue
            if t == "normal":
                st = "Unseen_NAT_Normal_non204"
            elif d in keys["ext"] or not in_split:
                st = target_stratum
            else:
                continue
            if st == target_stratum:
                kept.append((i, d, "normal" if t == "normal" else "tumor", st))

        with h5py.File(mpp.PC / phos / "matrices" / f"{phos}.native.h5", "r") as f:
            ps = [x.decode() for x in f["sample_id"][:]]
        rowmap = defaultdict(list)
        for j, s in enumerate(ps):
            r = phosman.get(s)
            if r and r["donor"]:
                rowmap[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(j)
        with h5py.File(mpp.PC / prot / "matrices" / f"{prot}.native.h5", "r") as f:
            qs = [x.decode() for x in f["sample_id"][:]]
        protmap = defaultdict(list)
        for j, s in enumerate(qs):
            r = protman.get(s)
            if r and r["donor"]:
                protmap[(r["donor"], "normal" if r["tissue"] == "normal" else "tumor")].append(j)
        trip, seen = [], set()
        for i, d, t, st in kept:
            pr = protmap.get((d, t))
            ph = rowmap.get((d, t))
            if not pr or not ph or (d, st) in seen:
                continue
            seen.add((d, st))
            trip.append((i, d, st, ph, pr))
        if len(trip) < 8:
            continue

        PRv, ptid, _ = mpp.native_rows(prot, "protein", [x[4][0] for x in trip])
        prot_by_gene = defaultdict(list)
        for j, gname in enumerate(ptid):
            if gname:
                prot_by_gene[gname].append(j)
        flat = sorted({j for x in trip for j in x[3]})
        V, tid, fid = mpp.native_rows(phos, "phosphosite", flat)
        pos = {j: n for n, j in enumerate(flat)}
        with np.errstate(all="ignore"):
            V = np.vstack([np.nanmean(V[[pos[j] for j in x[3]]], 0) for x in trip])
        f2col = agy.map_native_phospho_features(phos_mid.get(phos, ""), fid, tid, osi_map, maps["key_to_col"], maps["gene_site_to_col"])
        Pv, cols = mpp.to_axis(V, f2col, n_axis)

        with h5py.File(h5, "r") as f:
            pk = {x.decode(): n for n, x in enumerate(f["site_keys"][:])}
            prow = np.asarray([x[0] for x in trip])
            u = np.unique(prow)
            back = np.searchsorted(u, prow)
            pred_v1 = {k: f[k][u, :][back] for k in ("v1_0", "F", "bypass")}
            f0_33k = np.zeros((len(trip), len(ds.scored_site_keys)), dtype=np.float32)
            for sk_i, sk_str in enumerate(ds.scored_site_keys):
                if sk_str in pk:
                    f0_33k[:, sk_i] = pred_v1["F"][:, pk[sk_str]]

        # Read expression_TPM and align to prow order
        rna_q_all, tpm_sids, _ = packed_mod.read_tpm_to_frozen_rna(
            Path(expr_by_cid[cid]), proj.vocab, proj.aliases, proj.src_knots, proj.dst_knots
        )
        tpm_pos = {s: idx_s for idx_s, s in enumerate(tpm_sids)}
        rna_rows = [tpm_pos[sids[x[0]]] for x in trip]
        rna_z = proj.quantile_to_fit_z(rna_q_all[rna_rows], within_cohort_center=False)
        gids = np.full(len(trip), 900, dtype=np.int64)
        priors_ext, dp_ext = proj.build_priors_and_dp(rna_z, gids)

        v2_ext_preds = {}
        for m_name, mb in models.items():
            # Empirical-Bayes unlabeled input baseline anchoring (group_id=900, tau=8.0)
            v2_ext_preds[m_name] = forward_v2_external(mb, ds, rna_z, priors_ext, dp_ext, f0_33k, gids)

        sel, genes, sc_indices = [], [], []
        for n, ccol in enumerate(cols):
            sk = maps["site_keys"][ccol]
            gname = gene_of_col.get(ccol) or acc2gene.get(sk.split(":")[0], "")
            if sk in pk and sk in scored_lookup and gname in prot_by_gene:
                sel.append((n, pk[sk], ccol))
                genes.append(gname)
                sc_indices.append(scored_lookup[sk])
        if len(sel) < 100:
            continue

        P = Pv[:, [s[0] for s in sel]]
        with np.errstate(all="ignore"):
            PRsite = np.column_stack([np.nanmean(PRv[:, prot_by_gene[gname]], 1) for gname in genes])
        V1_tot = pred_v1["v1_0"][:, [s[1] for s in sel]].astype(np.float64)
        F_v1 = pred_v1["F"][:, [s[1] for s in sel]].astype(np.float64)

        m_ok = np.isfinite(P) & np.isfinite(PRsite) & np.isfinite(V1_tot)
        keep_c = m_ok.sum(0) >= 6
        Pm = np.where(m_ok[:, keep_c], P[:, keep_c], np.nan)
        PRm = np.where(m_ok[:, keep_c], PRsite[:, keep_c], np.nan)
        cP, cPR = _centre(Pm), _centre(PRm)
        R_true = cP - cPR
        perms = [rng.permutation(len(trip)) for _ in range(5)]
        Rs_shuf = [cP - cPR[p] for p in perms]
        sc_keep = np.asarray(sc_indices, dtype=np.int64)[keep_c]

        arms_dyn = {"v1_state": np.where(m_ok[:, keep_c], (V1_tot - F_v1)[:, keep_c], np.nan)}
        arms_tot = {
            "measured_protein": PRm,
            "F0": np.where(m_ok[:, keep_c], F_v1[:, keep_c], np.nan),
            "v1_total": np.where(m_ok[:, keep_c], V1_tot[:, keep_c], np.nan),
        }
        for m_name, vp in v2_ext_preds.items():
            arms_dyn[f"{m_name}_D_prog"] = np.where(m_ok[:, keep_c], vp["D_prog"][:, sc_keep], np.nan)
            arms_dyn[f"{m_name}_D_shared"] = np.where(m_ok[:, keep_c], vp["D_shared"][:, sc_keep], np.nan)
            arms_dyn[f"{m_name}_D_total"] = np.where(m_ok[:, keep_c], vp["D_total"][:, sc_keep], np.nan)
            arms_tot[f"{m_name}_Fnew"] = np.where(m_ok[:, keep_c], vp["Fnew"][:, sc_keep], np.nan)
            arms_tot[f"{m_name}_Yhat_shared"] = np.where(m_ok[:, keep_c], vp["Yhat_shared_Fnew"][:, sc_keep], np.nan)
            arms_tot[f"{m_name}_Yhat_total"] = np.where(m_ok[:, keep_c], vp["Yhat_total"][:, sc_keep], np.nan)

        row_d = {"stratum": target_stratum, "study": study, "n_samples": len(trip), "n_sites": int(keep_c.sum())}
        for k, mat in arms_tot.items():
            row_d[f"site_r_Y_{k}"] = float(np.nanmedian(_colcorr(mat, Pm)))
        for k, mat in arms_dyn.items():
            r_stoich = float(np.nanmedian(_colcorr(mat, R_true)))
            r_shuf = float(np.nanmean([np.nanmedian(_colcorr(mat, r_s)) for r_s in Rs_shuf]))
            row_d[f"stoich_r_{k}"] = r_stoich
            row_d[f"stoich_excess_over_shuf_{k}"] = r_stoich - r_shuf
            row_d[f"dyn_r_Y_{k}"] = float(np.nanmedian(_colcorr(mat, cP)))
        slice_rows.append(row_d)
        ext_boot_slices.append({
            "stratum": target_stratum,
            "study": study,
            "Pm": Pm.astype(np.float32),
            "F0": arms_tot["F0"].astype(np.float32),
            "v1_total": arms_tot["v1_total"].astype(np.float32),
            "models": {m_name: arms_tot[f"{m_name}_Yhat_total"].astype(np.float32) for m_name in models},
        })

    df_slices = pd.DataFrame(slice_rows)
    df_slices.to_csv(out_dir / "DIM1_MEASURED_STOICHIOMETRY_PER_STUDY.tsv", sep="\t", index=False)

    # Stratified 2,000-draw SAMPLE-PAIRED bootstrap for External (v2 - F0) and NAT (v2 - v1_total & v2 - F0)
    boot_rows_d1: List[Dict[str, Any]] = []
    n_boot_d1 = 40 if os.environ.get("EXP_SMOKE") == "1" else 2000
    rng_b = np.random.default_rng(20261126)
    boot_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _boot_study_medians(pm_np: np.ndarray, arms_dict: Mapping[str, np.ndarray], idx_draws: np.ndarray) -> Dict[str, np.ndarray]:
        pm_t = torch.from_numpy(pm_np).to(boot_dev)
        fin_p = torch.isfinite(pm_t)
        p0_t = torch.where(fin_p, pm_t, torch.zeros_like(pm_t))
        arm_ts = {}
        for ak, av in arms_dict.items():
            at = torch.from_numpy(av).to(boot_dev)
            arm_ts[ak] = (torch.where(torch.isfinite(at), at, torch.zeros_like(at)), torch.isfinite(at) & fin_p)
        out_meds = {ak: np.empty(len(idx_draws), dtype=np.float64) for ak in arms_dict}
        bsz_b = 40 if boot_dev.type == "cuda" else 16
        for b0 in range(0, len(idx_draws), bsz_b):
            b1 = min(b0 + bsz_b, len(idx_draws))
            ib = torch.from_numpy(idx_draws[b0:b1]).to(boot_dev, dtype=torch.long)
            pb = p0_t[ib]
            for ak, (a0_t, m_t) in arm_ts.items():
                mb = m_t[ib]
                mf = mb.float()
                cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
                ab = a0_t[ib]
                mp_b = (pb * mf).sum(dim=1, keepdim=True) / cnt
                ma_b = (ab * mf).sum(dim=1, keepdim=True) / cnt
                dp_b = (pb - mp_b) * mf
                da_b = (ab - ma_b) * mf
                vp_b = (dp_b * dp_b).sum(dim=1)
                va_b = (da_b * da_b).sum(dim=1)
                r_b = (dp_b * da_b).sum(dim=1) / (vp_b * va_b).clamp_min(1e-24).sqrt()
                valid_b = (mb.sum(dim=1) >= 6) & (vp_b > 1e-12) & (va_b > 1e-12) & torch.isfinite(r_b)
                r_nan = torch.where(valid_b, r_b, torch.full_like(r_b, float("nan")))
                out_meds[ak][b0:b1] = torch.nanmedian(r_nan, dim=1).values.detach().cpu().numpy()
        return out_meds

    per_study_boot: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    for sl_d in ext_boot_slices:
        n_s = len(sl_d["Pm"])
        draws_i = rng_b.integers(0, n_s, size=(n_boot_d1, n_s))
        adict = {"F0": sl_d["F0"], "v1_total": sl_d["v1_total"], **{f"m:{mk}": mv for mk, mv in sl_d["models"].items()}}
        per_study_boot[(sl_d["stratum"], sl_d["study"])] = _boot_study_medians(sl_d["Pm"], adict, draws_i)

    boot_specs = (
        ("Unseen_External_Study", lambda x: x["stratum"] == "Unseen_External_Study", ("F0", "v1_total")),
        ("Unseen_External_Study_AdultOnly", lambda x: x["stratum"] == "Unseen_External_Study" and "pediatric_brain" not in str(x["study"]), ("F0", "v1_total")),
        ("Unseen_NAT_Normal_non204", lambda x: x["stratum"] == "Unseen_NAT_Normal_non204", ("v1_total", "F0")),
    )
    for st_label, pred_fn, ref_list in boot_specs:
        sub_sl = [x for x in ext_boot_slices if pred_fn(x)]
        if not sub_sl:
            continue
        n_samp_tot = int(sum(len(x["Pm"]) for x in sub_sl))
        match_studies = {x["study"] for x in sub_sl}
        grp_df = df_slices[(df_slices["stratum"].isin({x["stratum"] for x in sub_sl})) & (df_slices["study"].isin(match_studies))]
        for m_name in models:
            pt_v2 = float(grp_df[f"site_r_Y_{m_name}_Yhat_total"].median())
            v2_draws = np.median(np.stack([per_study_boot[(x["stratum"], x["study"])][f"m:{m_name}"] for x in sub_sl], axis=0), axis=0)
            for ref_k in ref_list:
                pt_ref = float(grp_df[f"site_r_Y_{ref_k}"].median())
                ref_draws = np.median(np.stack([per_study_boot[(x["stratum"], x["study"])][ref_k] for x in sub_sl], axis=0), axis=0)
                diff_d = v2_draws - ref_draws
                diff_d = diff_d[np.isfinite(diff_d)]
                boot_rows_d1.append({
                    "model": m_name,
                    "stratum": st_label,
                    "ref_arm": ref_k,
                    "n_studies": len(sub_sl),
                    "n_samples_total": n_samp_tot,
                    "point_v2": round(pt_v2, 5),
                    "point_ref": round(pt_ref, 5),
                    "point_diff": round(pt_v2 - pt_ref, 5),
                    "boot_median_diff": round(float(np.median(diff_d)), 5) if len(diff_d) else float("nan"),
                    "ci95_lo": round(float(np.percentile(diff_d, 2.5)), 5) if len(diff_d) else float("nan"),
                    "ci95_hi": round(float(np.percentile(diff_d, 97.5)), 5) if len(diff_d) else float("nan"),
                    "p_gt_0": round(float(np.mean(diff_d > 0.0)), 5) if len(diff_d) else float("nan"),
                })
    if boot_rows_d1:
        pd.DataFrame(boot_rows_d1).to_csv(out_dir / "DIM1_SAMPLE_PAIRED_BOOTSTRAP_2000.tsv", sep="\t", index=False)

    # Aggregate median across studies per stratum (emitting both primary adult external and secondary incl. pediatric brain)
    num_cols = [c for c in df_slices.columns if c not in ("stratum", "study", "n_samples", "n_sites")]
    agg_rows = []
    summary_groups = [
        ("DEV_CPTAC_NonSealed", df_slices["stratum"] == "DEV_CPTAC_NonSealed"),
        ("Unseen_External_Study", df_slices["stratum"] == "Unseen_External_Study"),
        ("Unseen_External_Study_AdultOnly", (df_slices["stratum"] == "Unseen_External_Study") & (~df_slices["study"].astype(str).str.contains("pediatric_brain"))),
        ("Unseen_NAT_Normal_non204", df_slices["stratum"] == "Unseen_NAT_Normal_non204"),
    ]
    for st_name, mask_sg in summary_groups:
        grp = df_slices[mask_sg]
        if len(grp) == 0:
            continue
        r_agg: Dict[str, Any] = {
            "stratum": st_name,
            "n_studies": len(grp),
            "n_samples_total": int(grp["n_samples"].sum()),
            "median_sites": float(grp["n_sites"].median()),
        }
        for nc in num_cols:
            r_agg[nc] = round(float(grp[nc].median()), 5)
        agg_rows.append(r_agg)
    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(out_dir / "DIM1_MEASURED_STOICHIOMETRY_SUMMARY.tsv", sep="\t", index=False)
    return {"per_stratum": agg_rows, "per_study": slice_rows, "sample_paired_bootstrap": boot_rows_d1}


# ==============================================================================
# DIMENSION 2: INTRA-PROTEIN SITE BIFURCATION ON F-DECOUPLED / ANTI-PHASE SITES
# ==============================================================================
@torch.no_grad()
def eval_dimension2_bifurcation(
    models: Mapping[str, Mapping[str, Any]],
    ds: C.PreparedDataset,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate V2 (D_prog, D_shared, D_total) vs V1 on multi-site mother proteins where sites bifurcate from F."""
    b2 = ds.b2_in_scored
    y_raw = np.where(ds.dev_mask[:, b2], ds.dev_ptm[:, b2], np.nan).astype(np.float64)
    f0 = ds.dev_F0[:, b2].astype(np.float64)
    y_dyn = y_raw - f0
    obs = np.isfinite(y_raw)
    v1_dyn = ds.v101_dev_base - f0

    def _site_pcc(a: np.ndarray, b: np.ndarray, min_obs: int = 20) -> np.ndarray:
        m = np.isfinite(a) & np.isfinite(b)
        n = m.sum(0)
        with np.errstate(all="ignore"):
            a0, b0 = np.where(m, a, 0.0), np.where(m, b, 0.0)
            ma, mb = a0.sum(0) / np.maximum(n, 1), b0.sum(0) / np.maximum(n, 1)
            da, db = np.where(m, a0 - ma, 0.0), np.where(m, b0 - mb, 0.0)
            vx, vy = (da * da).sum(0), (db * db).sum(0)
            r = (da * db).sum(0) / np.sqrt(np.maximum(vx * vy, 1e-24))
        r[(n < min_obs) | ~np.isfinite(r) | (vx < 1e-12) | (vy < 1e-12)] = np.nan
        return r

    r_Y_F0 = _site_pcc(y_raw, f0, min_obs=20)
    r_Y_V1 = _site_pcc(y_raw, ds.v101_dev_base, min_obs=20)
    r_Ydyn_V1dyn = _site_pcc(y_dyn, v1_dyn, min_obs=20)

    # Identify multi-site mother proteins (with >= 2 evaluable sites on B2)
    eval_ok = np.isfinite(r_Y_F0)
    p_cnt = pd.Series(ds.b2_parents[eval_ok]).value_counts()
    multi_parents = set(p_cnt[p_cnt >= 2].index.tolist())
    in_multi = np.array([p in multi_parents for p in ds.b2_parents], dtype=bool) & eval_ok

    # Also identify bifurcated proteins: proteins containing BOTH at least one anchor site (r(Y,F0) >= 0.25)
    # AND at least one F-decoupled/anti-phase regulatory switch site (r(Y,F0) <= 0.10)
    p_df = pd.DataFrame({"parent": ds.b2_parents, "r_F0": r_Y_F0, "tier": ds.b2_tiers, "col": np.arange(len(ds.b2_parents))})
    p_df = p_df[in_multi]
    p_grp = p_df.groupby("parent")["r_F0"].agg(["min", "max", "count"])
    bif_parents = set(p_grp[(p_grp["max"] >= 0.25) & (p_grp["min"] <= 0.10) & ((p_grp["max"] - p_grp["min"]) >= 0.25)].index.tolist())
    in_bif_parent = np.array([p in bif_parents for p in ds.b2_parents], dtype=bool) & eval_ok

    regimes = [
        ("1_AntiPhase_Switch_Sites (r(Y,F)<0, multi-site parent)", in_multi & (r_Y_F0 < 0.0)),
        ("2_Decoupled_Switch_Sites (|r(Y,F)|<0.15, multi-site parent)", in_multi & (np.abs(r_Y_F0) < 0.15)),
        ("3_Bifurcated_Protein_Switch_Sites (r(Y,F)<=0.10 inside bifurcated parent)", in_bif_parent & (r_Y_F0 <= 0.10)),
        ("4_Bifurcated_Protein_Unseen_S1_Switch_Sites (S1 & r(Y,F)<=0.15)", in_multi & (ds.b2_tiers == "S1") & (r_Y_F0 <= 0.15)),
        ("5_Abundance_Anchor_Sites (r(Y,F)>=0.30, multi-site parent)", in_multi & (r_Y_F0 >= 0.30)),
    ]

    # Within-study intra-parent ranking specifically restricted to bifurcated multi-site parents!
    studies = np.array([s.split(":", 1)[0] for s in ds.dev_sample_ids])
    yc = np.zeros_like(y_dyn)
    for st in np.unique(studies):
        sel = studies == st
        m_sub = obs[sel]
        cnt = np.maximum(m_sub.sum(0), 1)
        yc[sel] = np.where(m_sub, y_dyn[sel] - (np.where(m_sub, y_dyn[sel], 0.0).sum(0) / cnt)[None, :], 0.0)

    parent_to_cols_all: Dict[str, List[int]] = defaultdict(list)
    parent_to_cols_s1: Dict[str, List[int]] = defaultdict(list)
    for idx_c, (p_val, t_val) in enumerate(zip(ds.b2_parents, ds.b2_tiers)):
        if p_val in bif_parents:
            parent_to_cols_all[str(p_val)].append(idx_c)
            if t_val == "S1":
                parent_to_cols_s1[str(p_val)].append(idx_c)
    cols_map_all = {k: np.asarray(v, dtype=np.int64) for k, v in parent_to_cols_all.items() if len(v) >= 2}
    cols_map_s1 = {k: np.asarray(v, dtype=np.int64) for k, v in parent_to_cols_s1.items() if len(v) >= 2}

    def _intra_pcc_on_parents(pred_d_b2: np.ndarray, parent_set: set, tier_filter: Optional[str] = None) -> float:
        pc = np.zeros_like(pred_d_b2, dtype=np.float64)
        for st in np.unique(studies):
            sel = studies == st
            m_sub = obs[sel]
            cnt = np.maximum(m_sub, 0).sum(0)
            cnt = np.maximum(cnt, 1)
            pc[sel] = np.where(m_sub, pred_d_b2[sel] - (np.where(m_sub, pred_d_b2[sel], 0.0).sum(0) / cnt)[None, :], 0.0)
        cmap = cols_map_s1 if tier_filter == "S1" else cols_map_all
        pccs = []
        for p_id in sorted(cmap.keys()):
            cols = cmap[p_id]
            m_p = obs[:, cols]
            row_ok = m_p.sum(1) >= 2
            if int(row_ok.sum()) < 10:
                continue
            ys, ps, ms = yc[:, cols][row_ok], pc[:, cols][row_ok], m_p[row_ok]
            cnt_r = ms.sum(1, keepdims=True)
            yv = np.where(ms, ys - ys.sum(1, keepdims=True) / cnt_r, np.nan)[ms]
            pv = np.where(ms, ps - ps.sum(1, keepdims=True) / cnt_r, np.nan)[ms]
            if len(yv) >= 12:
                yv0, pv0 = yv - yv.mean(), pv - pv.mean()
                den = math.sqrt(float(np.sum(yv0 * yv0) * np.sum(pv0 * pv0)))
                if den > 1e-12:
                    pccs.append(float(np.sum(yv0 * pv0) / den))
        return float(np.mean(pccs)) if pccs else float("nan")

    v2_dev = {}
    for m_name, mb in models.items():
        v2_dev[m_name] = forward_v2_external(
            mb, ds, ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )

    v2_r_cache = {}
    for m_name, vp in v2_dev.items():
        v2_r_cache[m_name] = {
            "r_prog": _site_pcc(y_dyn, vp["D_prog"][:, b2], min_obs=20),
            "r_sh": _site_pcc(y_dyn, vp["D_shared"][:, b2], min_obs=20),
            "r_tot_d": _site_pcc(y_dyn, vp["D_total"][:, b2], min_obs=20),
            "r_tot_y": _site_pcc(y_raw, vp["Yhat_total"][:, b2], min_obs=20),
        }

    rows = []
    for reg_name, mask_c in regimes:
        row: Dict[str, Any] = {
            "regime": reg_name,
            "n_sites": int(mask_c.sum()),
            "mean_r_Y_F0": round(float(np.nanmean(r_Y_F0[mask_c])), 5),
            "v1_dyn_without_F_pcc": round(float(np.nanmean(r_Ydyn_V1dyn[mask_c])), 5),
            "v1_total_pcc": round(float(np.nanmean(r_Y_V1[mask_c])), 5),
        }
        for m_name, rc in v2_r_cache.items():
            row[f"{m_name}_D_prog_pcc"] = round(float(np.nanmean(rc["r_prog"][mask_c])), 5)
            row[f"{m_name}_D_shared_pcc"] = round(float(np.nanmean(rc["r_sh"][mask_c])), 5)
            row[f"{m_name}_D_total_pcc"] = round(float(np.nanmean(rc["r_tot_d"][mask_c])), 5)
            row[f"{m_name}_Yhat_total_pcc"] = round(float(np.nanmean(rc["r_tot_y"][mask_c])), 5)
        rows.append(row)

    # Add intra-parent ranking on bifurcated proteins (n = len(bif_parents))
    intra_row: Dict[str, Any] = {
        "regime": f"6_Intra_Parent_Ranking_on_Bifurcated_Proteins (n_parents={len(bif_parents)})",
        "n_sites": int(in_bif_parent.sum()),
        "mean_r_Y_F0": round(float(np.nanmean(r_Y_F0[in_bif_parent])), 5),
        "v1_dyn_without_F_pcc": round(_intra_pcc_on_parents(v1_dyn, bif_parents), 5),
        "v1_total_pcc": round(_intra_pcc_on_parents(v1_dyn, bif_parents, tier_filter="S1"), 5),
    }
    for m_name, vp in v2_dev.items():
        intra_row[f"{m_name}_D_prog_pcc"] = round(_intra_pcc_on_parents(vp["D_prog"][:, b2], bif_parents), 5)
        intra_row[f"{m_name}_D_shared_pcc"] = round(_intra_pcc_on_parents(vp["D_shared"][:, b2], bif_parents), 5)
        intra_row[f"{m_name}_D_total_pcc"] = round(_intra_pcc_on_parents(vp["D_total"][:, b2], bif_parents), 5)
        intra_row[f"{m_name}_Yhat_total_pcc"] = round(_intra_pcc_on_parents(vp["D_shared"][:, b2], bif_parents, tier_filter="S1"), 5)
    rows.append(intra_row)

    df_bif = pd.DataFrame(rows)
    df_bif.to_csv(out_dir / "DIM2_INTRA_PROTEIN_BIFURCATION_SUMMARY.tsv", sep="\t", index=False)
    return {"regimes": rows, "n_bifurcated_parents": len(bif_parents)}


# ==============================================================================
# DIMENSION 3: DEPMAP CELL-LINE FULL CHECKUP + 85 CURATED GEO DRUG PERTURBATIONS
# ==============================================================================
@torch.no_grad()
def eval_dimension3_cellline_depmap_and_perturbations(
    models: Mapping[str, Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: ExternalPriorProjector,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate V2 (D_prog, D_shared, D_total, Yhat) vs V1 on DepMap (collinearity, amplitude, 11 CRISPR, GDSC2 drugs) & 85 GEO perturbations."""
    ws = proj.ws
    s3_mod = _load_mod("_agy_step3_4d", _atlas_asset_path(ws, "discovery/step3_paired_multiomics_anchor.py"))
    s4b_mod = _load_mod("_agy_step4b_4d", _atlas_asset_path(ws, "discovery/step4b_geo_treatment_perturbations.py"))
    s4d_mod = _load_mod("_agy_step4d_4d", _atlas_asset_path(ws, "discovery/step4d_depmap_drug_sensitivity.py"))

    maps = s3_mod.build_site_and_kinase_maps()

    # Align maps["site_keys"][:33101] with ds.scored_site_keys (exact overlap ~32,756 sites)
    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)
    kin_to_col33 = {k: np.intersect1d(v[v < 33101], axis33_valid_cols) for k, v in maps["kin_edges"].items()}
    kin_to_col33 = {k: v for k, v in kin_to_col33.items() if len(v) >= 10}
    kins = sorted(kin_to_col33.keys())
    kin_idx_map = {k: i for i, k in enumerate(kins)}
    gene_site_to_col = {gs: c for gs, c in maps["gene_site_to_col"].items() if c < 33101 and axis33_valid[c]}

    # 1. Load 33 DepMap26Q1 cohorts -> 1,719 unique ModelIDs
    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    dm_idx = idx_df[idx_df["cohort_id"].str.startswith("DepMap26Q1.")].copy()
    mids_all, v10_list, F_list, byp_list = [], [], [], []
    for _, r in dm_idx.iterrows():
        with h5py.File(r["h5_path"], "r") as f:
            sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
            mids_all.extend([s.split("|")[0] for s in sids])
            v10_list.append(f["v1_0"][:, :33101].astype(np.float32))
            F_list.append(f["F"][:, :33101].astype(np.float32))
            byp_list.append(f["bypass"][:, :33101].astype(np.float32))
    V10_prof, F_prof, BYP_prof = np.vstack(v10_list), np.vstack(F_list), np.vstack(byp_list)
    prof_df = pd.DataFrame({"mid": mids_all, "idx": np.arange(len(mids_all))})
    grp_indices = prof_df.groupby("mid")["idx"].apply(list)
    unique_mids = sorted(grp_indices.index.tolist())
    V10_mat = np.vstack([V10_prof[grp_indices[m]].mean(axis=0) for m in unique_mids])
    F_mat = np.vstack([F_prof[grp_indices[m]].mean(axis=0) for m in unique_mids])
    BYP_mat = np.vstack([BYP_prof[grp_indices[m]].mean(axis=0) for m in unique_mids])

    with h5py.File(s4d_mod.VOCAB_H5, "r") as vf:
        rna_genes = list(vf["rna_vocabulary"].asstr()[:])
    with h5py.File(s4d_mod.RNA_H5, "r") as rf:
        R_df = pd.DataFrame(rf["rna_reference_quantile"][:].astype(np.float64), index=rf["sample_id"].asstr()[:], columns=rna_genes)

    common_ids = [m for m in unique_mids if m in R_df.index]
    mid_to_row = {m: i for i, m in enumerate(unique_mids)}
    c_rows = [mid_to_row[m] for m in common_ids]
    V10_mat = V10_mat[c_rows]
    F_mat = F_mat[c_rows]
    BYP_mat = BYP_mat[c_rows]
    R_df = R_df.loc[common_ids]

    # Project DepMap RNA into V2 fit_z & priors
    meta = pd.read_csv(s4d_mod.MODEL_CSV).drop_duplicates("ModelID").set_index("ModelID")
    lin_series = meta["OncotreeLineage"].reindex(common_ids).fillna("Unknown")
    # Group IDs: all DepMap cell lines anchored as a single cell-line domain (or per-lineage; we test single cell-line domain so lineage variation is preserved, plus within-lineage)
    dm_rna_z = proj.quantile_to_fit_z(R_df.values.astype(np.float32), within_cohort_center=False)
    dm_gids = np.full(len(common_ids), 950, dtype=np.int64)
    dm_priors, dm_dp = proj.build_priors_and_dp(dm_rna_z, dm_gids)
    # Map F_mat (on axis_keys_33) to ds.scored_site_keys order
    F0_dm_scored = np.zeros((len(common_ids), len(ds.scored_site_keys)), dtype=np.float32)
    F0_dm_scored[:, sc_idx_for_valid] = F_mat[:, axis33_valid_cols]

    def _to_axis33(mat_sc: np.ndarray, fill_val: float = np.nan) -> np.ndarray:
        out_m = np.full((len(mat_sc), 33101), fill_val, dtype=np.float32)
        out_m[:, axis33_valid_cols] = mat_sc[:, sc_idx_for_valid]
        return out_m

    def _ksea_df(X_axis33: np.ndarray) -> pd.DataFrame:
        Xv = X_axis33[:, axis33_valid_cols].astype(np.float64, copy=False)
        mu = np.nanmean(Xv, axis=1, keepdims=True)
        sd = np.maximum(np.nanstd(Xv, axis=1, keepdims=True), 1e-8)
        Xd = X_axis33.astype(np.float64, copy=False)
        Z = np.empty((Xd.shape[0], len(kins)), dtype=np.float64)
        for j, k in enumerate(kins):
            idx = kin_to_col33[k]
            Z[:, j] = (Xd[:, idx].mean(axis=1) - mu[:, 0]) * np.sqrt(len(idx)) / sd[:, 0]
        return pd.DataFrame(Z, index=common_ids, columns=kins)

    Z_v1_byp = _ksea_df(BYP_mat)
    Z_v1_tot = _ksea_df(V10_mat)
    Z_F = _ksea_df(F_mat)

    # Canonical 5 kinase signaling axis modules
    KINASE_AXIS_MODULES = {
        "Focal_Adhesion_SFK_Core": ["SRC", "FYN", "LYN", "YES1", "ABL1", "PTK2"],
        "Insulin_IGF1R_Axis": ["IGF1R", "INSR", "AKT1", "AKT2", "MTOR", "RPS6KB1"],
        "EGFR_HER_Axis": ["EGFR", "ERBB2", "MAP2K1", "MAP2K2", "SRC"],
        "MAPK_ERK_Axis": ["MAPK1", "MAPK3", "MAP2K1", "MAP2K2", "BRAF", "RAF1", "RPS6KA1"],
        "CDK46_Axis": ["CDK4", "CDK6", "CDK2", "CDK1"],
    }

    def _mod_scores(Z_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        out_m = {}
        for mn, ks in KINASE_AXIS_MODULES.items():
            sub_k = [k for k in ks if k in Z_df.columns]
            out_m[mn] = s4d_mod.zvec(s4d_mod.zdf(Z_df[sub_k]).mean(axis=1).values)
        return out_m

    ms_F = _mod_scores(Z_F)
    ms_v1_tot = _mod_scores(Z_v1_tot)
    ms_v1_byp = _mod_scores(Z_v1_byp)

    collin_rows = []
    for mn in KINASE_AXIS_MODULES:
        collin_rows.append({
            "model": "v1_0",
            "module": mn,
            "r_total_vs_F": round(float(np.corrcoef(ms_v1_tot[mn], ms_F[mn])[0, 1]), 5),
            "r_total_vs_dyn": round(float(np.corrcoef(ms_v1_tot[mn], ms_v1_byp[mn])[0, 1]), 5),
            "rms_dyn_over_rms_F": round(float(np.sqrt(np.mean(BYP_mat ** 2)) / max(np.sqrt(np.mean(F_mat ** 2)), 1e-12)), 5),
            "emb_eff_rank": float("nan"),
            "Usteady_eff_rank": float("nan"),
            "deltaU_eff_rank": float("nan"),
        })

    v2_dm_ksea: Dict[str, Dict[str, pd.DataFrame]] = {}
    v2_dm_ms: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    v2_dm_site: Dict[str, Dict[str, np.ndarray]] = {}
    for m_name, mb in models.items():
        vp = forward_v2_external(mb, ds, dm_rna_z, dm_priors, dm_dp, F0_dm_scored, dm_gids)
        # Reorder from ds.scored_site_keys to axis_keys_33
        d_prog_33 = _to_axis33(vp["D_prog"], 0.0)
        d_sh_33 = _to_axis33(vp["D_shared"], 0.0)
        d_tot_33 = _to_axis33(vp["D_total"], 0.0)
        yh_sh_33 = _to_axis33(vp["Yhat_shared_F0"], 0.0)
        yh_tot_33 = _to_axis33(vp["Yhat_total"], 0.0)

        v2_dm_site[m_name] = {
            "D_prog": d_prog_33, "D_shared": d_sh_33, "D_total": d_tot_33,
            "Yhat_shared": yh_sh_33, "Yhat_total": yh_tot_33,
        }
        zk = {
            "D_prog": _ksea_df(d_prog_33),
            "D_shared": _ksea_df(d_sh_33),
            "D_total": _ksea_df(d_tot_33),
            "Yhat_shared": _ksea_df(yh_sh_33),
            "Yhat_total": _ksea_df(yh_tot_33),
        }
        v2_dm_ksea[m_name] = zk
        v2_dm_ms[m_name] = {k: _mod_scores(df_z) for k, df_z in zk.items()}

        emb_er = C.compute_svd_spectrum_stats(vp["emb_256"])["effective_rank_entropy"]
        u_er = C.compute_svd_spectrum_stats(vp["Usteady"])["effective_rank_entropy"]
        du_er = C.compute_svd_spectrum_stats(vp["deltaU"])["effective_rank_entropy"]
        rms_sh_f = float(np.sqrt(np.mean(d_sh_33[:, axis33_valid_cols] ** 2)) / max(np.sqrt(np.mean(F_mat[:, axis33_valid_cols] ** 2)), 1e-12))
        rms_pr_f = float(np.sqrt(np.mean(d_prog_33[:, axis33_valid_cols] ** 2)) / max(np.sqrt(np.mean(F_mat[:, axis33_valid_cols] ** 2)), 1e-12))

        for mn in KINASE_AXIS_MODULES:
            collin_rows.append({
                "model": m_name,
                "module": mn,
                "r_total_vs_F": round(float(np.corrcoef(v2_dm_ms[m_name]["Yhat_shared"][mn], ms_F[mn])[0, 1]), 5),
                "r_YhatTotal3C_vs_F": round(float(np.corrcoef(v2_dm_ms[m_name]["Yhat_total"][mn], ms_F[mn])[0, 1]), 5),
                "r_total_vs_dyn": round(float(np.corrcoef(v2_dm_ms[m_name]["Yhat_shared"][mn], v2_dm_ms[m_name]["D_shared"][mn])[0, 1]), 5),
                "rms_dyn_over_rms_F": round(rms_sh_f, 5),
                "rms_prog_over_rms_F": round(rms_pr_f, 5),
                "emb_eff_rank": round(float(emb_er), 3),
                "Usteady_eff_rank": round(float(u_er), 3),
                "deltaU_eff_rank": round(float(du_er), 3),
            })

    pd.DataFrame(collin_rows).to_csv(out_dir / "DIM3A_DEPMAP_LAYER_COLLINEARITY_AND_RANK.tsv", sep="\t", index=False)

    # 2. 11 CRISPR Chronos Essential Genes (standard lineage + proliferation covariate protocol on solid/all lines)
    crispr_raw = pd.read_csv(ws / "01_data/functional_genomics/raw/depmap_26q1/CRISPRGeneEffect.csv", index_col=0)
    crispr_raw.columns = [c.split(" (")[0].strip() for c in crispr_raw.columns]
    CRISPR_PAIRS = [
        ("EGFR", "EGFR_HER_Axis"),
        ("ERBB2", "EGFR_HER_Axis"),
        ("PTK2", "Focal_Adhesion_SFK_Core"),
        ("SRC", "Focal_Adhesion_SFK_Core"),
        ("IGF1R", "Insulin_IGF1R_Axis"),
        ("BRAF", "MAPK_ERK_Axis"),
        ("KRAS", "MAPK_ERK_Axis"),
        ("MAP2K1", "MAPK_ERK_Axis"),
        ("MAPK1", "MAPK_ERK_Axis"),
        ("CDK4", "CDK46_Axis"),
        ("CDK6", "CDK46_Axis"),
    ]
    Rc = R_df - R_df.mean(axis=0)
    prolif_s = pd.Series(s4d_mod.zvec(s4d_mod.zdf(Rc[[g for g in s4d_mod.PROLIF if g in Rc]]).mean(axis=1).values), index=common_ids)
    top_lins = lin_series.value_counts()
    keep_lins = top_lins[top_lins >= 8].index
    lin_dummies_full = pd.get_dummies(lin_series.where(lin_series.isin(keep_lins), "other"), drop_first=True).astype(np.float64).values
    id_to_pos = {m: i for i, m in enumerate(common_ids)}

    exp_mid_tsv = ws / "experiments/bulk/v2_phase2_multidomain_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv"
    exposed_mids = set(pd.read_csv(exp_mid_tsv, sep="\t")["ModelID"].astype(str).tolist()) if exp_mid_tsv.is_file() else set()
    exp_v21_tsv = ws / "experiments/bulk/v2_phase21_full_human_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv"
    exposed_v21_mids = (set(pd.read_csv(exp_v21_tsv, sep="\t")["ModelID"].astype(str).tolist()) | exposed_mids) if exp_v21_tsv.is_file() else exposed_mids
    exp_dual810_tsv = ws / "experiments/bulk/v2_phase21_rppa772_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS_DUAL810.tsv"
    exposed_dual810_mids = (set(pd.read_csv(exp_dual810_tsv, sep="\t")["ModelID"].astype(str).tolist()) | exposed_v21_mids) if exp_dual810_tsv.is_file() else exposed_v21_mids
    p2_man_json = ws / "experiments/bulk/v2_phase2_multidomain_cache_20261125/PHASE2_DATA_MANIFEST.json"
    p2_man = json.loads(p2_man_json.read_text(encoding="utf-8")) if p2_man_json.is_file() else {}
    train_pert_drugs_set = set(p2_man.get("paired_rna_phospho_contrasts", {}).get("train_pert_drugs", []))

    crispr_rows = []
    for dm_stratum, mid_filter_fn in (
        ("DepMap_all", lambda m: True),
        ("DepMap_unseen_lines", lambda m: m not in exposed_mids),
        ("DepMap_unseen_strict_v21", lambda m: m not in exposed_v21_mids),
        ("DepMap_unseen_dual810", lambda m: m not in exposed_dual810_mids),
    ):
      for c_gene, mod_n in CRISPR_PAIRS:
        if c_gene not in crispr_raw.columns:
            continue
        s_cr = crispr_raw[c_gene].dropna()
        c_mids = [m for m in common_ids if m in s_cr.index and mid_filter_fn(m)]
        if len(c_mids) < 40:
            continue
        pos = np.array([id_to_pos[m] for m in c_mids], dtype=np.int32)
        y_cr = s_cr.loc[c_mids].values.astype(np.float64)
        ry = stats.rankdata(y_cr)
        Ld = lin_dummies_full[pos]
        Ld = Ld[:, Ld.sum(0) >= 3]
        C_cov = np.column_stack([Ld, stats.rankdata(prolif_s.values[pos])])
        r_f_rk = stats.rankdata(ms_F[mod_n][pos])
        C_cov_plus_F = np.column_stack([C_cov, r_f_rk])

        # Build candidate matrix: module score + direct kinase KSEA score (if c_gene in kins)
        cand_dict = {
            "F_baseline": ms_F[mod_n][pos],
            "v1_bypass": ms_v1_byp[mod_n][pos],
            "v1_total": ms_v1_tot[mod_n][pos],
        }
        if c_gene in Z_v1_byp.columns:
            cand_dict["v1_bypass_direct_kin"] = Z_v1_byp[c_gene].values[pos]
        for m_name in models:
            cand_dict[f"{m_name}_D_prog"] = v2_dm_ms[m_name]["D_prog"][mod_n][pos]
            cand_dict[f"{m_name}_D_shared"] = v2_dm_ms[m_name]["D_shared"][mod_n][pos]
            cand_dict[f"{m_name}_D_total"] = v2_dm_ms[m_name]["D_total"][mod_n][pos]
            cand_dict[f"{m_name}_Yhat_shared"] = v2_dm_ms[m_name]["Yhat_shared"][mod_n][pos]
            if c_gene in v2_dm_ksea[m_name]["D_shared"].columns:
                cand_dict[f"{m_name}_D_shared_direct_kin"] = v2_dm_ksea[m_name]["D_shared"][c_gene].values[pos]

        c_names = list(cand_dict.keys())
        Rx = np.column_stack([stats.rankdata(cand_dict[k]) for k in c_names])
        r_m1, p_m1 = s4d_mod.vectorized_partial_corr(ry, Rx, C_cov)
        r_ovF, p_ovF = s4d_mod.vectorized_partial_corr(ry, Rx, C_cov_plus_F)
        row_c: Dict[str, Any] = {"stratum": dm_stratum, "crispr_gene": c_gene, "module": mod_n, "n": len(pos)}
        for j, kn in enumerate(c_names):
            row_c[f"rho_{kn}"] = round(float(r_m1[j]), 4)
            row_c[f"p_{kn}"] = float(p_m1[j])
            row_c[f"rho_over_F_{kn}"] = round(float(r_ovF[j]), 4)
            row_c[f"p_over_F_{kn}"] = float(p_ovF[j])
        crispr_rows.append(row_c)
    df_crispr = pd.DataFrame(crispr_rows)
    df_crispr.to_csv(out_dir / "DIM3B_DEPMAP_11CRISPR_CHRONOS.tsv", sep="\t", index=False)

    # 3. GDSC2 Key Drugs (Dasatinib, Sapitinib, Afatinib, Linsitinib, Trametinib, PD0325901, SCH772984) + SRC/Abl 14 curves
    D_all = s4d_mod.load_drug_responses(meta)
    D_all = D_all[D_all["id"].isin(common_ids)].copy()
    D_all["rk"] = D_all.groupby(["source", "drug"])["response"].rank(pct=True)
    gen_sens = D_all.groupby(["source", "id"])["rk"].mean().rename("general")
    is_solid_full = (~lin_series.isin(s4d_mod.HEME)).values

    KEY_DRUGS = [
        ("GDSC2_AUC", "dasatinib", "Focal_Adhesion_SFK_Core", "LYN:Y397"),
        ("GDSC2_AUC", "sapitinib", "EGFR_HER_Axis", "EGFR:Y1068"),
        ("GDSC2_AUC", "azd8931", "EGFR_HER_Axis", "EGFR:Y1068"),
        ("GDSC2_AUC", "afatinib", "EGFR_HER_Axis", "EGFR:Y1068"),
        ("GDSC2_AUC", "linsitinib", "Insulin_IGF1R_Axis", "AKT1S1:T246"),
        ("GDSC2_AUC", "trametinib", "MAPK_ERK_Axis", "MAPK1:Y187"),
        ("GDSC2_AUC", "pd0325901", "MAPK_ERK_Axis", "MAPK1:Y187"),
        ("GDSC2_AUC", "sch772984", "MAPK_ERK_Axis", "MAPK1:Y187"),
        ("GDSC2_LN_IC50", "dasatinib", "Focal_Adhesion_SFK_Core", "LYN:Y397"),
        ("GDSC2_LN_IC50", "sapitinib", "EGFR_HER_Axis", "EGFR:Y1068"),
        ("GDSC2_LN_IC50", "afatinib", "EGFR_HER_Axis", "EGFR:Y1068"),
        ("GDSC2_LN_IC50", "linsitinib", "Insulin_IGF1R_Axis", "AKT1S1:T246"),
        ("GDSC2_LN_IC50", "trametinib", "MAPK_ERK_Axis", "MAPK1:Y187"),
        ("GDSC2_LN_IC50", "pd0325901", "MAPK_ERK_Axis", "MAPK1:Y187"),
        ("GDSC2_LN_IC50", "sch772984", "MAPK_ERK_Axis", "MAPK1:Y187"),
        ("CTRP_AUC", "dasatinib", "Focal_Adhesion_SFK_Core", "LYN:Y397"),
        ("PRISM_AUC", "dasatinib", "Focal_Adhesion_SFK_Core", "LYN:Y397"),
    ]
    drug_rows = []
    for dm_stratum, mid_filter_fn in (
        ("DepMap_all", lambda m: True),
        ("DepMap_unseen_lines", lambda m: m not in exposed_mids),
        ("DepMap_unseen_strict_v21", lambda m: m not in exposed_v21_mids),
        ("DepMap_unseen_dual810", lambda m: m not in exposed_dual810_mids),
    ):
      for src, d_name, mod_n, bio_site in KEY_DRUGS:
        sub_d = D_all[(D_all["source"] == src) & (D_all["drug"] == d_name)]
        if len(sub_d) < 35:
            continue
        gen_map = gen_sens.loc[src].to_dict()
        gen_full = np.array([gen_map.get(m, np.nan) for m in common_ids], dtype=np.float64)
        keep_d = np.array([i in id_to_pos and mid_filter_fn(i) for i in sub_d["id"].values], dtype=bool)
        sub_d_f = sub_d.iloc[keep_d]
        pos = np.array([id_to_pos[i] for i in sub_d_f["id"].values], dtype=np.int32)
        y_vals = sub_d_f["response"].values
        ok_g = np.isfinite(gen_full[pos]) & np.isfinite(prolif_s.values[pos]) & np.isfinite(y_vals) & is_solid_full[pos]
        p_use = pos[ok_g]
        y_use = y_vals[ok_g]
        if len(p_use) < 35:
            continue
        ry = stats.rankdata(y_use)
        Ld = lin_dummies_full[p_use]
        Ld = Ld[:, Ld.sum(0) >= 3]
        C_m3 = np.column_stack([Ld, stats.rankdata(gen_full[p_use]), stats.rankdata(prolif_s.values[p_use])])
        C_m3_F = np.column_stack([C_m3, stats.rankdata(ms_F[mod_n][p_use])])

        scol = gene_site_to_col.get(bio_site)
        cand_d = {
            "F_baseline": ms_F[mod_n][p_use],
            "v1_bypass": ms_v1_byp[mod_n][p_use],
            "v1_total": ms_v1_tot[mod_n][p_use],
        }
        if scol is not None:
            cand_d["v1_bypass_biomarker_site"] = BYP_mat[p_use, scol]
        for m_name in models:
            cand_d[f"{m_name}_D_prog"] = v2_dm_ms[m_name]["D_prog"][mod_n][p_use]
            cand_d[f"{m_name}_D_shared"] = v2_dm_ms[m_name]["D_shared"][mod_n][p_use]
            cand_d[f"{m_name}_D_total"] = v2_dm_ms[m_name]["D_total"][mod_n][p_use]
            cand_d[f"{m_name}_Yhat_shared"] = v2_dm_ms[m_name]["Yhat_shared"][mod_n][p_use]
            if scol is not None:
                cand_d[f"{m_name}_D_shared_biomarker_site"] = v2_dm_site[m_name]["D_shared"][p_use, scol]

        c_names = list(cand_d.keys())
        Rx = np.column_stack([stats.rankdata(cand_d[k]) for k in c_names])
        r_m3, p_m3 = s4d_mod.vectorized_partial_corr(ry, Rx, C_m3)
        r_ovF, p_ovF = s4d_mod.vectorized_partial_corr(ry, Rx, C_m3_F)
        row_dr: Dict[str, Any] = {"stratum": dm_stratum, "source": src, "drug": d_name, "module": mod_n, "biomarker_site": bio_site, "n_solid": len(p_use)}
        for j, kn in enumerate(c_names):
            row_dr[f"rho_{kn}"] = round(float(r_m3[j]), 4)
            row_dr[f"p_{kn}"] = float(p_m3[j])
            row_dr[f"rho_over_F_{kn}"] = round(float(r_ovF[j]), 4)
            row_dr[f"p_over_F_{kn}"] = float(p_ovF[j])
        drug_rows.append(row_dr)
    df_drugs = pd.DataFrame(drug_rows)
    df_drugs.to_csv(out_dir / "DIM3C_DEPMAP_KEY_DRUGS_M3.tsv", sep="\t", index=False)

    # 4. Curated 85 GEO Kinase-Inhibitor Perturbations & Canonical Pharmacodynamic Substrates (including RSK1/RPS6KA1:S380 under ERK/MEK inhibition!)
    cur = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))
    cohort_cache: Dict[str, Any] = {}

    def _get_pert_cohort(cohort_id: str):
        if cohort_id in cohort_cache:
            return cohort_cache[cohort_id]
        hp = h5_by_cohort.get(cohort_id)
        rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort_id}.h5"
        if not hp or not Path(hp).exists() or not rna_p.exists():
            return None
        with h5py.File(hp, "r") as f:
            sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
            v10 = f["v1_0"][:, :33101].astype(np.float32)
            F = f["F"][:, :33101].astype(np.float32)
            byp = f["bypass"][:, :33101].astype(np.float32)
        with h5py.File(rna_p, "r") as rf:
            rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
            R_mat = rf["rna_reference_quantile"][:].astype(np.float32)
        r_pos = {s: i for i, s in enumerate(rsids)}
        if not all(s in r_pos for s in sids):
            return None
        R_aligned = R_mat[[r_pos[s] for s in sids]]
        rna_z = proj.quantile_to_fit_z(R_aligned, within_cohort_center=False)
        gids = np.full(len(sids), 960, dtype=np.int64)
        priors_c, dp_c = proj.build_priors_and_dp(rna_z, gids)
        f0_scored = np.zeros((len(sids), len(ds.scored_site_keys)), dtype=np.float32)
        f0_scored[:, sc_idx_for_valid] = F[:, axis33_valid_cols]

        v2_c = {}
        for m_name, mb in models.items():
            vp = forward_v2_external(mb, ds, rna_z, priors_c, dp_c, f0_scored, gids)
            d_prog_33 = _to_axis33(vp["D_prog"], 0.0)
            d_sh_33 = _to_axis33(vp["D_shared"], 0.0)
            # Strip steady-state D_3C from acute drug contrasts when configured!
            sub_bundles = mb.get("seed_bundles") or [mb]
            strip_3c = bool(getattr(sub_bundles[0].get("cfg"), "strip_3c_on_acute_contrast", False))
            d_tot_33 = d_sh_33.copy() if strip_3c else _to_axis33(vp["D_total"], 0.0)
            v2_c[m_name] = {
                "D_prog": d_prog_33,
                "D_shared": d_sh_33,
                "D_total": d_tot_33,
                "Z_prog": s4b_mod.ksea_matrix(d_prog_33, kin_to_col33, kins),
                "Z_shared": s4b_mod.ksea_matrix(d_sh_33, kin_to_col33, kins),
                "Z_total": s4b_mod.ksea_matrix(d_tot_33, kin_to_col33, kins),
            }
        res_c = {
            "rna_z": rna_z,
            "pos": {s: i for i, s in enumerate(sids)},
            "v1_state": v10 - F,
            "v1_byp": byp,
            "v1_tot": v10,
            "Z_v1_state": s4b_mod.ksea_matrix(v10 - F, kin_to_col33, kins),
            "Z_v1_byp": s4b_mod.ksea_matrix(byp, kin_to_col33, kins),
            "v2": v2_c,
        }
        cohort_cache[cohort_id] = res_c
        return res_c

    pert_rows = []
    site_pert_rows = []
    for _, row in cur.iterrows():
        cid = str(row["contrast_id"])
        cohort = str(row["cohort"])
        cls = str(row["cls"])
        fam = s4b_mod.PATHWAY_FAMILY.get(cls, "Other")
        d = _get_pert_cohort(cohort)
        if d is None:
            continue
        t_ids = [s.strip() for s in str(row["treated_ids"]).split(";") if s.strip() in d["pos"]]
        c_ids = [s.strip() for s in str(row["control_ids"]).split(";") if s.strip() in d["pos"]]
        if not t_ids or not c_ids:
            continue
        ti = [d["pos"][s] for s in t_ids]
        ci = [d["pos"][s] for s in c_ids]
        t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_map]
        if not t_strict:
            t_strict = [k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_map]
        if not t_strict:
            continue

        def _pct_dz(Z_mat):
            dz = Z_mat[ti].mean(0) - Z_mat[ci].mean(0)
            rk = stats.rankdata(dz) / len(dz)
            t_idx = [kin_idx_map[k] for k in t_strict]
            return float(np.mean(rk[t_idx])), float(np.mean(dz[t_idx]))

        p_v1s, dz_v1s = _pct_dz(d["Z_v1_state"])
        p_v1b, dz_v1b = _pct_dz(d["Z_v1_byp"])
        p_row: Dict[str, Any] = {
            "contrast_id": cid, "cohort_id": cohort, "drug": row["drug"], "cls": cls, "pathway_family": fam,
            "pct_v1_state": p_v1s, "dz_v1_state": dz_v1s, "pct_v1_bypass": p_v1b, "dz_v1_bypass": dz_v1b,
        }
        # Compute paired-contrast acute feedback delta (`r_trt - r_ctl`) for `contrast_only` models!
        pair_ac_33_by_m: Dict[str, Optional[np.ndarray]] = {}
        r_trt_m = d["rna_z"][ti].mean(axis=0, keepdims=True)
        r_ctl_m = d["rna_z"][ci].mean(axis=0, keepdims=True)
        for m_name, mb in models.items():
            sub_bs = mb.get("seed_bundles") or [mb]
            if getattr(sub_bs[0].get("cfg"), "acute_mode", "all_samples") == "contrast_only":
                ac_parts = []
                for sb_i in sub_bs:
                    m_i = sb_i["model"]
                    if m_i.acute_feedback_head is not None:
                        dev_i = next(m_i.parameters()).device
                        rt_t = torch.from_numpy(r_trt_m).to(dev_i)
                        rc_t = torch.from_numpy(r_ctl_m).to(dev_i)
                        gid_1 = torch.full((1,), 960, dtype=torch.long, device=dev_i)
                        du_st, ds_st = m_i.acute_feedback_head.forward_du_and_site_delta(rt_t, gid_1, sb_i["sc_idx_t"])
                        du_sc, ds_sc = m_i.acute_feedback_head.forward_du_and_site_delta(rc_t, gid_1, sb_i["sc_idx_t"])
                        du_pr, ds_pr = m_i.acute_feedback_head.forward_paired_contrast(rt_t, rc_t, sb_i["sc_idx_t"])
                        corr_sc = (torch.matmul(du_pr - (du_st - du_sc), sb_i["static_sc"].T) + (ds_pr - (ds_st - ds_sc))).detach().cpu().numpy()
                        ac_parts.append(_to_axis33(corr_sc, 0.0)[0])
                pair_ac_33_by_m[m_name] = np.mean(ac_parts, axis=0) if ac_parts else None
            else:
                pair_ac_33_by_m[m_name] = None

        for m_name in models:
            ac_corr_33 = pair_ac_33_by_m[m_name]
            for comp in ("prog", "shared", "total"):
                if ac_corr_33 is not None:
                    base_d_diff = (d["v2"][m_name][f"D_{comp}"][ti].mean(0) - d["v2"][m_name][f"D_{comp}"][ci].mean(0)) + ac_corr_33
                    dz_vec = s4b_mod.ksea_matrix(base_d_diff[None, :], kin_to_col33, kins)[0]
                    rk = stats.rankdata(dz_vec) / len(dz_vec)
                    t_idx = [kin_idx_map[k] for k in t_strict]
                    pc, dzc = float(np.mean(rk[t_idx])), float(np.mean(dz_vec[t_idx]))
                else:
                    pc, dzc = _pct_dz(d["v2"][m_name][f"Z_{comp}"])
                p_row[f"pct_{m_name}_D_{comp}"] = pc
                p_row[f"dz_{m_name}_D_{comp}"] = dzc
        pert_rows.append(p_row)

        p_row["unseen_study"] = True
        p_row["strictly_unseen_drug"] = str(row["drug"]).strip().lower() not in train_pert_drugs_set
        extra_pi3k = ["AKT1S1:T246", "RPS6:S236", "RPS6:S240"] if "PI3K" in fam.upper() or "MTOR" in fam.upper() or "AKT" in fam.upper() else []
        for gs in list(dict.fromkeys(list(s4b_mod.CANONICAL_SITES.get(fam, [])) + extra_pi3k)):
            scol = gene_site_to_col.get(gs)
            if scol is None:
                continue
            s_row: Dict[str, Any] = {
                "contrast_id": cid, "cohort_id": cohort, "drug": row["drug"], "cls": cls,
                "pathway_family": fam, "biomarker_site": gs,
                "delta_v1_state": float(d["v1_state"][ti, scol].mean() - d["v1_state"][ci, scol].mean()),
                "delta_v1_bypass": float(d["v1_byp"][ti, scol].mean() - d["v1_byp"][ci, scol].mean()),
            }
            for m_name in models:
                ac_corr_33 = pair_ac_33_by_m[m_name]
                extra_s = float(ac_corr_33[scol]) if ac_corr_33 is not None else 0.0
                for comp in ("prog", "shared", "total"):
                    mat_c = d["v2"][m_name][f"D_{comp}"]
                    s_row[f"delta_{m_name}_D_{comp}"] = float(mat_c[ti, scol].mean() - mat_c[ci, scol].mean()) + extra_s
            site_pert_rows.append(s_row)

    df_pert = pd.DataFrame(pert_rows)
    df_pert.to_csv(out_dir / "DIM3D_GEO_85_PERTURBATIONS_DETAIL.tsv", sep="\t", index=False)
    df_spert = pd.DataFrame(site_pert_rows)
    df_spert.to_csv(out_dir / "DIM3E_GEO_CANONICAL_SUBSTRATES_DETAIL.tsv", sep="\t", index=False)

    # Summarize canonical biomarker sites (specifically highlighting RPS6KA1:S380, MAPK1:Y187, STMN1:S38, RB1:S807, LYN:Y397, PXN:Y118, GAB1:Y627)
    site_sum_rows = []
    for (fam, gs), grp in df_spert.groupby(["pathway_family", "biomarker_site"]):
        sr: Dict[str, Any] = {
            "pathway_family": fam, "biomarker_site": gs, "n_contrasts": len(grp),
            "v1_state_med_delta": round(float(grp["delta_v1_state"].median()), 5),
            "v1_state_frac_suppressed": round(float((grp["delta_v1_state"] < 0).mean()), 4),
            "v1_bypass_med_delta": round(float(grp["delta_v1_bypass"].median()), 5),
            "v1_bypass_frac_suppressed": round(float((grp["delta_v1_bypass"] < 0).mean()), 4),
        }
        for m_name in models:
            for comp in ("prog", "shared", "total"):
                col_c = f"delta_{m_name}_D_{comp}"
                sr[f"{m_name}_D_{comp}_med_delta"] = round(float(grp[col_c].median()), 5)
                sr[f"{m_name}_D_{comp}_frac_suppressed"] = round(float((grp[col_c] < 0).mean()), 4)
        site_sum_rows.append(sr)
    # Also specifically add ERK-direct contrasts (SCH772984 / BVD523, cls=='ERK') on RPS6KA1:S380!
    erk_rsk = df_spert[(df_spert["cls"] == "ERK") & (df_spert["biomarker_site"] == "RPS6KA1:S380")]
    if len(erk_rsk) > 0:
        sr_erk: Dict[str, Any] = {
            "pathway_family": "ERK_Inhibitor_Specific (SCH772984/BVD523)",
            "biomarker_site": "RPS6KA1:S380 (RSK1:S380)",
            "n_contrasts": len(erk_rsk),
            "v1_state_med_delta": round(float(erk_rsk["delta_v1_state"].median()), 5),
            "v1_state_frac_suppressed": round(float((erk_rsk["delta_v1_state"] < 0).mean()), 4),
            "v1_bypass_med_delta": round(float(erk_rsk["delta_v1_bypass"].median()), 5),
            "v1_bypass_frac_suppressed": round(float((erk_rsk["delta_v1_bypass"] < 0).mean()), 4),
        }
        for m_name in models:
            for comp in ("prog", "shared", "total"):
                col_c = f"delta_{m_name}_D_{comp}"
                sr_erk[f"{m_name}_D_{comp}_med_delta"] = round(float(erk_rsk[col_c].median()), 5)
                sr_erk[f"{m_name}_D_{comp}_frac_suppressed"] = round(float((erk_rsk[col_c] < 0).mean()), 4)
        site_sum_rows.append(sr_erk)

    df_ssum = pd.DataFrame(site_sum_rows)
    df_ssum.to_csv(out_dir / "DIM3E_GEO_CANONICAL_SUBSTRATES_SUMMARY.tsv", sep="\t", index=False)

    pert_sum = {
        "n_contrasts_all_unseen_studies": len(df_pert),
        "n_contrasts_strictly_unseen_drug": int(df_pert["strictly_unseen_drug"].sum()) if "strictly_unseen_drug" in df_pert.columns else len(df_pert),
        "med_pct_v1_state": round(float(df_pert["pct_v1_state"].median()), 4),
        "med_pct_v1_bypass": round(float(df_pert["pct_v1_bypass"].median()), 4),
    }
    df_pert_ud = df_pert[df_pert["strictly_unseen_drug"]] if ("strictly_unseen_drug" in df_pert.columns and df_pert["strictly_unseen_drug"].any()) else df_pert
    for m_name in models:
        for comp in ("prog", "shared", "total"):
            pert_sum[f"med_pct_{m_name}_D_{comp}"] = round(float(df_pert[f"pct_{m_name}_D_{comp}"].median()), 4)
            pert_sum[f"frac_top25pct_{m_name}_D_{comp}"] = round(float((df_pert[f"pct_{m_name}_D_{comp}"] <= 0.25).mean()), 4)
            pert_sum[f"unseen_drug_med_pct_{m_name}_D_{comp}"] = round(float(df_pert_ud[f"pct_{m_name}_D_{comp}"].median()), 4)

    return {
        "collinearity": collin_rows,
        "crispr_11": crispr_rows,
        "key_drugs_m3": drug_rows,
        "geo_85_summary": pert_sum,
        "canonical_substrates": site_sum_rows,
    }


# ==============================================================================
# DIMENSION 4: SINGLE-CELL & PSEUDOBULK CELLULAR CONTEXT GENERALIZATION
# ==============================================================================
def _map_sc_rna_to_fit_z(
    X_sc: np.ndarray,
    var_names: Sequence[str],
    proj: ExternalPriorProjector,
    is_counts: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map single-cell expression [N_cells, G_sc] to V2 rna_fit_z [N_cells, 19938] + detected gene counts."""
    det_genes = (X_sc > 0).sum(axis=1).astype(np.int64)
    if is_counts:
        tot = np.maximum(X_sc.sum(axis=1, keepdims=True), 1.0)
        X_log = np.log2(X_sc / tot * 1e4 + 1.0).astype(np.float32)
    else:
        X_log = (X_sc / np.log(2.0)).astype(np.float32)

    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(var_names):
        j = proj.gene_lookup.get(proj.aliases.get(str(sym).strip().upper(), ""))
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    mapped = np.full((len(X_sc), len(proj.vocab)), np.nan, dtype=np.float32)
    for j, ii in gene_cols.items():
        mapped[:, j] = X_log[:, ii[0]] if len(ii) == 1 else np.nanmean(X_log[:, ii], axis=1)

    ok = np.isfinite(mapped)
    rna_q = np.full_like(mapped, np.nan)
    rna_q[ok] = np.interp(mapped[ok], proj.src_knots, proj.dst_knots).astype(np.float32)
    rna_z = proj.quantile_to_fit_z(rna_q, within_cohort_center=False)
    return rna_z, det_genes


@torch.no_grad()
def eval_dimension4_singlecell(
    models: Mapping[str, Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: ExternalPriorProjector,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate V2 cellular context encoder & shared program on single-cell & pseudobulk cohorts with measured intracellular phospho."""
    import anndata as ad
    import scipy.sparse as sp

    ws = proj.ws
    s3_mod = _load_mod("_agy_step3_sc", _atlas_asset_path(ws, "discovery/step3_paired_multiomics_anchor.py"))
    maps = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)
    gene_site_to_col = {gs: c for gs, c in maps["gene_site_to_col"].items() if c < 33101 and axis33_valid[c]}

    meta = pd.read_csv(
        ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/cell_metadata.tsv",
        sep="\t",
        low_memory=False,
    )
    targets = np.load(
        ws / "shared_data/single_cell/model_input_hela_label_fix/results/model_input_hela_label_fix_20260924/targets.npy"
    )
    h5ad_dir = ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad"

    # Load 3 single-cell cohorts (SIGNAL-seq HeLa, QuRIE-seq BJAB, Phospho-seq Blair organoid)
    sc_cohorts = [
        ("signal_seq_gse256403_hela_2024", "signal_seq_gse256403_hela_2024.h5ad", False, 970),
        ("qurie_seq_bjab_2021", "qurie_seq_bjab_2021.h5ad", True, 971),
        ("phospho_seq_blair_2025_phospho_multi", "phospho_seq_blair_2025_phospho_multi.h5ad", True, 972),
    ]

    rna_z_all, priors_all, dp_all, gids_all, det_all, ds_names, state_labels, cond_labels, t_sub_all = [], [], [], [], [], [], [], [], []
    for ds_id, fn, is_cnt, gid_val in sc_cohorts:
        sub_m = meta[meta["dataset_id"] == ds_id].sort_values("row_index")
        ridx = sub_m["row_index"].astype(int).values
        a = ad.read_h5ad(h5ad_dir / fn)
        X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
        assert len(X) == len(sub_m), f"Length mismatch in {ds_id}: {len(X)} vs {len(sub_m)}"
        rz, det = _map_sc_rna_to_fit_z(X, list(a.var_names), proj, is_counts=is_cnt)
        gids = np.full(len(rz), gid_val, dtype=np.int64)
        pri, dp = proj.build_priors_and_dp(rz, gids)

        rna_z_all.append(rz)
        priors_all.append(pri)
        dp_all.append(dp)
        gids_all.append(gids)
        det_all.append(det)
        ds_names.extend([ds_id] * len(rz))
        state_labels.extend(sub_m["state_label"].fillna("").astype(str).tolist())
        cond_labels.extend(sub_m["condition_label"].fillna("").astype(str).tolist())
        t_sub_all.append(targets[ridx])

    RZ = np.vstack(rna_z_all)
    PRI = np.vstack(priors_all)
    DP = np.vstack(dp_all)
    GIDS = np.concatenate(gids_all)
    DET = np.concatenate(det_all)
    DS_ARR = np.asarray(ds_names, dtype=str)
    ST_ARR = np.asarray(state_labels, dtype=str)
    CD_ARR = np.asarray(cond_labels, dtype=str)
    T_MAT = np.vstack(t_sub_all)
    F0_zero = np.zeros((len(RZ), len(ds.scored_site_keys)), dtype=np.float32)

    # Sparsity tertiles across all 10,066 single cells
    q33, q66 = np.quantile(DET, [0.333, 0.667])
    sparsity_bins = [
        (f"1_High_Sparsity (<={int(q33)} genes)", DET <= q33),
        (f"2_Mid_Sparsity ({int(q33)+1}-{int(q66)} genes)", (DET > q33) & (DET <= q66)),
        (f"3_Low_Sparsity (>{int(q66)} genes)", DET > q66),
    ]

    # Single-cell target -> canonical site / kinase mapping
    # HeLa SIGNAL-seq: Control vs EGF+IGF1 vs GFs+MEKi+PI3Ki
    # QuRIE-seq BJAB: 6/180 min aIg vs 6/180 min aIg + Ibrutinib (BTK inhibitor)
    SC_SITE_TESTS = [
        # (dataset_id, group_treated, group_control, label_col, target_idx, target_name, canonical_sites)
        ("signal_seq_gse256403_hela_2024", "GFs MEKi PI3Ki", "EGF IGF1", "state", 0, "pS6_S240_S244", ["RPS6:S240", "RPS6:S235", "RPS6:S236"]),
        ("signal_seq_gse256403_hela_2024", "GFs MEKi PI3Ki", "EGF IGF1", "state", 49, "p4E_BP1_T37_46", ["EIF4EBP1:T37", "EIF4EBP1:S65"]),
        ("signal_seq_gse256403_hela_2024", "GFs MEKi PI3Ki", "EGF IGF1", "state", 37, "pRB_S807_811", ["RB1:S807", "RB1:S811", "RB1:S780"]),
        ("signal_seq_gse256403_hela_2024", "GFs MEKi PI3Ki", "EGF IGF1", "state", 46, "pHistone_H3_S28", ["LMNA:S22", "CDK1:T161"]),
        ("qurie_seq_bjab_2021", "BJABs 180 min aIg + Ibrutinib", "BJABs 180 min aIg", "cond", 0, "p-S6", ["RPS6:S240", "RPS6:S235", "RPS6:S236"]),
        ("qurie_seq_bjab_2021", "BJABs 180 min aIg + Ibrutinib", "BJABs 180 min aIg", "cond", 44, "p-c-Jun", ["JUN:S63", "STMN1:S38"]),
        ("qurie_seq_bjab_2021", "BJABs 180 min aIg + Ibrutinib", "BJABs 180 min aIg", "cond", 37, "p-Rb", ["RB1:S807", "RB1:S780"]),
    ]

    rank_rows = []
    sc_pert_rows = []

    for m_name, mb in models.items():
        vp = forward_v2_external(mb, ds, RZ, PRI, DP, F0_zero, GIDS)
        emb = vp["emb_256"]
        u_st = vp["Usteady"]
        du = vp["deltaU"]
        d_prog_33 = np.zeros((len(RZ), 33101), dtype=np.float32)
        d_sh_33 = np.zeros((len(RZ), 33101), dtype=np.float32)
        d_prog_33[:, axis33_valid_cols] = vp["D_prog"][:, sc_idx_for_valid]
        d_sh_33[:, axis33_valid_cols] = vp["D_shared"][:, sc_idx_for_valid]

        # Overall & per-cohort & per-sparsity-bin effective rank and between-dataset variance share
        btw_ds = C.compute_between_study_var_share(emb, DS_ARR)
        rank_rows.append({
            "model": m_name,
            "slice": f"ALL_SINGLE_CELLS (n={len(RZ)}, 3 cohorts)",
            "emb_256_eff_rank": round(float(C.compute_svd_spectrum_stats(emb)["effective_rank_entropy"]), 3),
            "Usteady_64_eff_rank": round(float(C.compute_svd_spectrum_stats(u_st)["effective_rank_entropy"]), 3),
            "deltaU_64_eff_rank": round(float(C.compute_svd_spectrum_stats(du)["effective_rank_entropy"]), 3),
            "between_cohort_var_share": round(float(btw_ds), 5),
        })
        for b_lbl, b_mask in sparsity_bins:
            rank_rows.append({
                "model": m_name,
                "slice": f"Sparsity_{b_lbl} (n={int(b_mask.sum())})",
                "emb_256_eff_rank": round(float(C.compute_svd_spectrum_stats(emb[b_mask])["effective_rank_entropy"]), 3),
                "Usteady_64_eff_rank": round(float(C.compute_svd_spectrum_stats(u_st[b_mask])["effective_rank_entropy"]), 3),
                "deltaU_64_eff_rank": round(float(C.compute_svd_spectrum_stats(du[b_mask])["effective_rank_entropy"]), 3),
                "between_cohort_var_share": round(float(C.compute_between_study_var_share(emb[b_mask], DS_ARR[b_mask])), 5),
            })
        for ds_id, _, _, _ in sc_cohorts:
            dm = DS_ARR == ds_id
            rank_rows.append({
                "model": m_name,
                "slice": f"Cohort_{ds_id} (n={int(dm.sum())})",
                "emb_256_eff_rank": round(float(C.compute_svd_spectrum_stats(emb[dm])["effective_rank_entropy"]), 3),
                "Usteady_64_eff_rank": round(float(C.compute_svd_spectrum_stats(u_st[dm])["effective_rank_entropy"]), 3),
                "deltaU_64_eff_rank": round(float(C.compute_svd_spectrum_stats(du[dm])["effective_rank_entropy"]), 3),
                "between_cohort_var_share": 0.0,
            })

        # Evaluate single-cell perturbation contrasts & cell-level correlation with measured intracellular phospho!
        for ds_id, g_trt, g_ctl, l_col, t_idx, t_name, c_sites in SC_SITE_TESTS:
            arr_l = ST_ARR if l_col == "state" else CD_ARR
            m_t = (DS_ARR == ds_id) & (arr_l == g_trt) & np.isfinite(T_MAT[:, t_idx])
            m_c = (DS_ARR == ds_id) & (arr_l == g_ctl) & np.isfinite(T_MAT[:, t_idx])
            m_all = m_t | m_c
            if m_t.sum() < 10 or m_c.sum() < 10:
                continue
            scols = [gene_site_to_col[s] for s in c_sites if s in gene_site_to_col]
            if not scols:
                continue
            y_meas = T_MAT[:, t_idx]
            d_meas = float(y_meas[m_t].mean() - y_meas[m_c].mean())
            p_prog = d_prog_33[:, scols].mean(axis=1)
            p_sh = d_sh_33[:, scols].mean(axis=1)
            extra_sc_pair = 0.0
            sub_bs_sc = mb.get("seed_bundles") or [mb]
            if getattr(sub_bs_sc[0].get("cfg"), "acute_mode", "all_samples") == "contrast_only":
                rt_sc = RZ[m_t].mean(axis=0, keepdims=True)
                rc_sc = RZ[m_c].mean(axis=0, keepdims=True)
                sc_ac_vals = []
                for sb_i in sub_bs_sc:
                    m_i = sb_i["model"]
                    if m_i.acute_feedback_head is not None:
                        dev_i = next(m_i.parameters()).device
                        rt_t = torch.from_numpy(rt_sc).to(dev_i)
                        rc_t = torch.from_numpy(rc_sc).to(dev_i)
                        gid_sc = torch.full((1,), int(GIDS[m_t][0]), dtype=torch.long, device=dev_i)
                        du_st, ds_st = m_i.acute_feedback_head.forward_du_and_site_delta(rt_t, gid_sc, sb_i["sc_idx_t"])
                        du_sc2, ds_sc2 = m_i.acute_feedback_head.forward_du_and_site_delta(rc_t, gid_sc, sb_i["sc_idx_t"])
                        du_pr, ds_pr = m_i.acute_feedback_head.forward_paired_contrast(rt_t, rc_t, sb_i["sc_idx_t"])
                        corr_sc = (torch.matmul(du_pr - (du_st - du_sc2), sb_i["static_sc"].T) + (ds_pr - (ds_st - ds_sc2))).detach().cpu().numpy()
                        c33 = np.zeros((33101,), dtype=np.float32)
                        c33[axis33_valid_cols] = corr_sc[0, sc_idx_for_valid]
                        sc_ac_vals.append(float(c33[scols].mean()))
                if sc_ac_vals:
                    extra_sc_pair = float(np.mean(sc_ac_vals))
            d_prog_val = float(p_prog[m_t].mean() - p_prog[m_c].mean()) + extra_sc_pair
            d_sh_val = float(p_sh[m_t].mean() - p_sh[m_c].mean()) + extra_sc_pair
            r_cell_prog = float(np.corrcoef(y_meas[m_all], p_prog[m_all])[0, 1])
            r_cell_sh = float(np.corrcoef(y_meas[m_all], p_sh[m_all])[0, 1])
            sc_pert_rows.append({
                "model": m_name,
                "dataset_id": ds_id,
                "contrast": f"{g_trt} vs {g_ctl}",
                "measured_target": t_name,
                "canonical_sites": ",".join(c_sites),
                "n_treated_cells": int(m_t.sum()),
                "n_control_cells": int(m_c.sum()),
                "measured_delta": round(d_meas, 5),
                "D_prog_delta": round(d_prog_val, 5),
                "D_shared_delta": round(d_sh_val, 5),
                "direction_match_D_prog": bool(d_meas * d_prog_val > 0),
                "direction_match_D_shared": bool(d_meas * d_sh_val > 0),
                "single_cell_r_D_prog": round(r_cell_prog, 4),
                "single_cell_r_D_shared": round(r_cell_sh, 4),
            })

    df_rank = pd.DataFrame(rank_rows)
    df_rank.to_csv(out_dir / "DIM4A_SINGLECELL_CONTEXT_RANK_AND_INVARIANCE.tsv", sep="\t", index=False)
    df_sc_pert = pd.DataFrame(sc_pert_rows)
    df_sc_pert.to_csv(out_dir / "DIM4B_SINGLECELL_PHOSPHO_PERTURBATION_FIDELITY.tsv", sep="\t", index=False)
    return {"context_rank": rank_rows, "sc_perturbation": sc_pert_rows}


def main(argv: Optional[List[str]] = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Run 4D non-bulk & stoichiometry evaluation gate on V2 checkpoints vs V1.")
    ap.add_argument("--ws", type=Path, default=_scp2000_raw_cohorts_root())
    ap.add_argument(
        "--ckpt",
        action="append",
        default=[],
        help="Model specification as name=/path/to/seed1_ckpt.pt (can be passed multiple times)",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--list-inputs", type=str, default="", help="Write all input paths (1 per line) and exit without running")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    ws = args.ws
    if args.list_inputs:
        from shared_program.input_manifest import collect_v2_input_files, write_input_manifest
        return write_input_manifest(args.list_inputs, collect_v2_input_files(ws, mode="4d", ckpts=args.ckpt))
    if not args.ckpt or args.out is None:
        ap.error("--ckpt and --out are required unless --list-inputs is specified")
    args.out.mkdir(parents=True, exist_ok=True)

    dev_device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[4D-Gate] Loading PreparedDataset on {dev_device}...", flush=True)
    ds = C.load_curriculum_dataset(ws, C.CurriculumConfig(use_emb_within=True, vicreg_cov_mode="ema"))
    proj = ExternalPriorProjector(ws, ds)

    models: Dict[str, Dict[str, Any]] = {}
    for spec in args.ckpt:
        m_name, m_path = spec.split("=", 1)
        models[m_name] = load_v2_model(resolve_cross_host_ckpt_path(m_path, ws), ds, dev_device, ws=ws)
        print(f"[4D-Gate] Loaded checkpoint {m_name} from {m_path}", flush=True)

    if (args.out / "DIM1_MEASURED_STOICHIOMETRY_SUMMARY.tsv").exists():
        print(f"[{time.time()-t0:.1f}s] Reusing cached Dimension 1 TSVs...", flush=True)
        d1 = {
            "per_stratum": pd.read_csv(args.out / "DIM1_MEASURED_STOICHIOMETRY_SUMMARY.tsv", sep="\t").to_dict(orient="records"),
            "per_study": pd.read_csv(args.out / "DIM1_MEASURED_STOICHIOMETRY_PER_STUDY.tsv", sep="\t").to_dict(orient="records"),
        }
    else:
        print(f"[{time.time()-t0:.1f}s] Running Dimension 1: True Measured Stoichiometry (Y - P_measured)...", flush=True)
        d1 = eval_dimension1_stoichiometry(models, ds, proj, args.out)

    if (args.out / "DIM2_INTRA_PROTEIN_BIFURCATION_SUMMARY.tsv").exists():
        print(f"[{time.time()-t0:.1f}s] Reusing cached Dimension 2 TSV...", flush=True)
        d2 = {"regimes": pd.read_csv(args.out / "DIM2_INTRA_PROTEIN_BIFURCATION_SUMMARY.tsv", sep="\t").to_dict(orient="records")}
    else:
        print(f"[{time.time()-t0:.1f}s] Running Dimension 2: Intra-Protein Site Bifurcation...", flush=True)
        d2 = eval_dimension2_bifurcation(models, ds, args.out)

    if (args.out / "DIM3E_GEO_CANONICAL_SUBSTRATES_SUMMARY.tsv").exists() and (args.out / "DIM3D_GEO_85_PERTURBATIONS_DETAIL.tsv").exists():
        print(f"[{time.time()-t0:.1f}s] Reusing cached Dimension 3 TSVs...", flush=True)
        df_p_c = pd.read_csv(args.out / "DIM3D_GEO_85_PERTURBATIONS_DETAIL.tsv", sep="\t")
        pert_sum_c = {
            "n_contrasts": len(df_p_c),
            "med_pct_v1_state": round(float(df_p_c["pct_v1_state"].median()), 4),
            "med_pct_v1_bypass": round(float(df_p_c["pct_v1_bypass"].median()), 4),
        }
        for m_name in models:
            for comp in ("prog", "shared", "total"):
                pert_sum_c[f"med_pct_{m_name}_D_{comp}"] = round(float(df_p_c[f"pct_{m_name}_D_{comp}"].median()), 4)
                pert_sum_c[f"frac_top25pct_{m_name}_D_{comp}"] = round(float((df_p_c[f"pct_{m_name}_D_{comp}"] <= 0.25).mean()), 4)
        d3 = {
            "collinearity": pd.read_csv(args.out / "DIM3A_DEPMAP_LAYER_COLLINEARITY_AND_RANK.tsv", sep="\t").to_dict(orient="records"),
            "crispr_11": pd.read_csv(args.out / "DIM3B_DEPMAP_11CRISPR_CHRONOS.tsv", sep="\t").to_dict(orient="records"),
            "key_drugs_m3": pd.read_csv(args.out / "DIM3C_DEPMAP_KEY_DRUGS_M3.tsv", sep="\t").to_dict(orient="records"),
            "geo_85_summary": pert_sum_c,
            "canonical_substrates": pd.read_csv(args.out / "DIM3E_GEO_CANONICAL_SUBSTRATES_SUMMARY.tsv", sep="\t").to_dict(orient="records"),
        }
    else:
        print(f"[{time.time()-t0:.1f}s] Running Dimension 3: DepMap Cell Lines & 85 GEO Perturbations...", flush=True)
        d3 = eval_dimension3_cellline_depmap_and_perturbations(models, ds, proj, args.out)

    print(f"[{time.time()-t0:.1f}s] Running Dimension 4: Single-Cell Context Generalization...", flush=True)
    d4 = eval_dimension4_singlecell(models, ds, proj, args.out)

    summary = {
        "models_evaluated": list(models.keys()),
        "wall_seconds": round(time.time() - t0, 2),
        "dimension1_measured_stoichiometry": d1["per_stratum"],
        "dimension2_intra_protein_bifurcation": d2["regimes"],
        "dimension3_depmap_and_perturbations": {
            "collinearity": d3["collinearity"],
            "crispr_11": d3["crispr_11"],
            "key_drugs_m3": d3["key_drugs_m3"],
            "geo_85_summary": d3["geo_85_summary"],
            "canonical_substrates": d3["canonical_substrates"],
        },
        "dimension4_single_cell": d4,
    }
    (args.out / "V2_4D_GATE_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"DONE_4D_GATE in {time.time()-t0:.1f}s -> {args.out / 'V2_4D_GATE_SUMMARY.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
