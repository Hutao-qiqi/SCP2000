#!/usr/bin/env python3
"""Executes one-shot evaluation of an immutable frozen multi-seed ensemble bundle with zero
refitting of parameters, scalers, or sentinel rankings. In subset-check mode it enforces
zero-byte reads on sealed holdouts while running paired bootstrap evaluations across tumor
cohorts, external studies, drug perturbations, and single-cell or spatial datasets. This
provides unbiased, leak-free verification of phosphoproteomic generalization.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sqlite3
import sys
import tempfile
import time
import zlib
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import h5py
import numpy as np
import pandas as pd
from scipy import stats
import torch

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

from shared_program import curriculum as C
from shared_program.final_release_guard import (
    SealedHoldoutZeroTouchAuditor,
    decode_catalogue_sites_seed,
    sha256_file,
)
from shared_program.paper_tables import fmt_ci, generate_all_paper_tables, make_main_row
from shared_program.phase22_post_backbone import (
    ForwardDrugPerturbationHead,
    assimilate_sentinel_sites,
    encode_drug_target_vector,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_phase22_23_unified_pipeline import predict_unified_seed


N_BOOT_DEFAULT = 2000
BOOT_SEED = 20261127


def paired_vec_boot(
    v_f0: np.ndarray,
    v_v1: np.ndarray,
    v_v2: np.ndarray,
    *,
    stat: str = "median",
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = BOOT_SEED,
) -> Dict[str, float]:
    """2,000-draw paired bootstrap over 1-D per-unit (site / patient / contrast / parent) vectors."""
    ok = np.isfinite(v_f0) & np.isfinite(v_v1) & np.isfinite(v_v2)
    f0 = v_f0[ok].astype(np.float64)
    v1 = v_v1[ok].astype(np.float64)
    v2 = v_v2[ok].astype(np.float64)
    n = len(v2)
    if n < 3:
        return {
            "n": n, "f0": float("nan"), "v1": float("nan"), "v2": float("nan"),
            "d_v1": float("nan"), "d_v1_lo": float("nan"), "d_v1_hi": float("nan"),
            "d_f0": float("nan"), "d_f0_lo": float("nan"), "d_f0_hi": float("nan"),
        }
    fn = np.median if stat == "median" else np.mean
    pt_f0, pt_v1, pt_v2 = float(fn(f0)), float(fn(v1)), float(fn(v2))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_f0 = fn(f0[idx], axis=1)
    b_v1 = fn(v1[idx], axis=1)
    b_v2 = fn(v2[idx], axis=1)
    dv1 = b_v2 - b_v1
    df0 = b_v2 - b_f0
    return {
        "n": n,
        "f0": pt_f0,
        "v1": pt_v1,
        "v2": pt_v2,
        "d_v1": pt_v2 - pt_v1,
        "d_v1_lo": float(np.percentile(dv1, 2.5)),
        "d_v1_hi": float(np.percentile(dv1, 97.5)),
        "d_f0": pt_v2 - pt_f0,
        "d_f0_lo": float(np.percentile(df0, 2.5)),
        "d_f0_hi": float(np.percentile(df0, 97.5)),
    }


@torch.no_grad()
def gpu_sample_paired_site_pcc_boot(
    y_true: np.ndarray,
    arms: Mapping[str, np.ndarray],
    *,
    min_obs: int = 6,
    agg: str = "median",
    strata: Optional[np.ndarray] = None,
    zero_baseline_keys: Tuple[str, ...] = ("f0",),
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = BOOT_SEED,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    """GPU-accelerated `n_boot` sample-paired bootstrap of site-wise PCC median/mean (`[n_boot + 1]`, index 0 = point)."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_rows = len(y_true)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot + 1, n_rows), dtype=np.int64)
    draws[0] = np.arange(n_rows, dtype=np.int64)
    if strata is not None and len(np.unique(strata)) > 1:
        st_arr = np.asarray(strata)
        u_st = np.unique(st_arr)
        locs = [np.flatnonzero(st_arr == s) for s in u_st]
        for b in range(1, n_boot + 1):
            draws[b] = np.concatenate([rng.choice(lc, size=len(lc), replace=True) for lc in locs])
    else:
        draws[1:] = rng.integers(0, n_rows, size=(n_boot, n_rows))

    yt = torch.from_numpy(np.where(np.isfinite(y_true), y_true, 0.0).astype(np.float32)).to(dev)
    my = torch.from_numpy(np.isfinite(y_true)).to(dev)
    arm_t = {}
    for k, mat in arms.items():
        mt = torch.from_numpy(np.isfinite(mat)).to(dev) & my
        at = torch.from_numpy(np.where(np.isfinite(mat), mat, 0.0).astype(np.float32)).to(dev)
        arm_t[k] = (at, mt)

    out_draws = {k: np.full((n_boot + 1,), np.nan, dtype=np.float64) for k in arms}
    chunk_b = 40 if dev.type == "cuda" else 12
    for b0 in range(0, n_boot + 1, chunk_b):
        b1 = min(b0 + chunk_b, n_boot + 1)
        ib = torch.from_numpy(draws[b0:b1]).to(dev, dtype=torch.long)
        yb = yt[ib]
        for k, (at, mt) in arm_t.items():
            mb = mt[ib]
            mf = mb.float()
            cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            ab = at[ib]
            dy = (yb - (yb * mf).sum(dim=1, keepdim=True) / cnt) * mf
            da = (ab - (ab * mf).sum(dim=1, keepdim=True) / cnt) * mf
            vy = (dy * dy).sum(dim=1)
            va = (da * da).sum(dim=1)
            rb = (dy * da).sum(dim=1) / (vy * va).clamp_min(1e-24).sqrt()
            if k in zero_baseline_keys:
                zero_pred = (mb.sum(dim=1) >= int(min_obs)) & (vy > 1e-12) & (va <= 1e-12)
                rb = torch.where(zero_pred, torch.zeros_like(rb), rb)
                ok_b = ((mb.sum(dim=1) >= int(min_obs)) & (vy > 1e-12) & (va > 1e-12) & torch.isfinite(rb)) | zero_pred
            else:
                ok_b = (mb.sum(dim=1) >= int(min_obs)) & (vy > 1e-12) & (va > 1e-12) & torch.isfinite(rb)
            r_nan = torch.where(ok_b, rb, torch.full_like(rb, float("nan")))
            val = torch.nanmean(r_nan, dim=1) if agg == "mean" else torch.nanmedian(r_nan.cpu(), dim=1).values.to(dev)
            out_draws[k][b0:b1] = val.detach().cpu().numpy()
    return out_draws


def summarize_boot_draws_triplet(
    draws_f0: np.ndarray,
    draws_v1: np.ndarray,
    draws_v2: np.ndarray,
) -> Dict[str, float]:
    """Summarize `[n_boot + 1]` draw arrays where index `0` is exact point estimate and `1..n_boot` are paired resamples."""
    pt_f0, pt_v1, pt_v2 = float(draws_f0[0]), float(draws_v1[0]), float(draws_v2[0])
    dv1 = draws_v2[1:] - draws_v1[1:]
    df0 = draws_v2[1:] - draws_f0[1:]
    dv1 = dv1[np.isfinite(dv1)]
    df0 = df0[np.isfinite(df0)]
    return {
        "f0": pt_f0,
        "v1": pt_v1,
        "v2": pt_v2,
        "d_v1": pt_v2 - pt_v1 if (math.isfinite(pt_v2) and math.isfinite(pt_v1)) else float("nan"),
        "d_v1_lo": float(np.percentile(dv1, 2.5)) if len(dv1) else float("nan"),
        "d_v1_hi": float(np.percentile(dv1, 97.5)) if len(dv1) else float("nan"),
        "d_f0": pt_v2 - pt_f0 if (math.isfinite(pt_v2) and math.isfinite(pt_f0)) else float("nan"),
        "d_f0_lo": float(np.percentile(df0, 2.5)) if len(df0) else float("nan"),
        "d_f0_hi": float(np.percentile(df0, 97.5)) if len(df0) else float("nan"),
    }


@torch.no_grad()
def load_frozen_v2_bundle(
    bundle_path: Path,
    ds: C.PreparedDataset,
    device: torch.device,
    *,
    ws: Path,
    require_production: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Frozen release bundle not found: {bundle_path}")
    manifest_p = bundle_path.parent / "FROZEN_V2_RELEASE_MANIFEST.json"
    if manifest_p.is_file():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if not man.get("smoke_preflight", False):
            obs_sha = sha256_file(bundle_path)
            exp_sha = man.get("frozen_bundle_sha256", "")
            if exp_sha and obs_sha != exp_sha:
                raise ValueError(f"scp2000_frozen_ensemble.pt SHA256 mismatch: expected {exp_sha}, got {obs_sha}")

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    is_unified_subset_check = (not require_production) and ("unified_release_bundle" in str(bundle.get("schema", "")))
    if not bool(bundle.get("immutable", False)) and not is_unified_subset_check:
        raise ValueError("Refusing to evaluate non-immutable release bundle!")
    if require_production and (not bool(bundle.get("production_ready", False)) or bool(bundle.get("is_smoke_bundle", False))):
        raise ValueError("full_evaluation strictly requires a production_ready=True non-smoke frozen bundle!")

    enzyme_names = list(bundle["enzyme_names_422"])
    if "omnipath_mask" in bundle and bundle["omnipath_mask"] is not None:
        omnipath_mask = bundle["omnipath_mask"].astype(np.float32)
    else:
        omnipath_mask = np.zeros((len(enzyme_names), len(ds.scored_site_keys)), dtype=np.float32)
    if "kin_inhib_mask" in bundle and bundle["kin_inhib_mask"] is not None:
        kin_inhib_mask = bundle["kin_inhib_mask"].astype(np.float32)
    else:
        kin_inhib_mask = omnipath_mask

    pack = C.ParentBucketPack(
        torch.from_numpy(ds.catalogue_parent_ids), ds.geometry_pairs, ds.geometry_distances
    ).to(device)
    cond_pack = C.ParentBucketPack(
        torch.from_numpy(ds.cond_parent_ids), ds.cond_geometry_pairs, ds.cond_geometry_distances
    ).to(device)
    sc_idx_t = torch.from_numpy(ds.scored_site_indices).to(device)
    cond_pos_t = torch.from_numpy(ds.cond_scored_positions).to(device)
    cond_full_t = torch.from_numpy(ds.cond_full_indices).to(device)
    r_fit_t = torch.from_numpy(ds.fit_rna).to(device)
    p_fit_t = torch.from_numpy(ds.fit_priors).to(device)
    g_fit_t = torch.from_numpy(ds.fit_group_ids).to(device)
    scored_pids = pack.parent_ids.index_select(0, sc_idx_t)

    esm2_cache_loaded: Dict[Tuple[str, str], torch.Tensor] = {}
    p22_seeds: List[Dict[str, Any]] = []
    cfg_fields = {f.name for f in dataclasses.fields(C.CurriculumConfig)}

    for s_idx_enum, sdict in enumerate(bundle["seeds"]):
        ck_orig_str = str(sdict.get("ckpt_original_path") or sdict.get("ckpt_path") or "")
        if "model_state_dict" in sdict and "config_dict" in sdict:
            m_state_d = sdict["model_state_dict"]
            cfg_dict_raw = sdict["config_dict"]
        else:
            ck_disk_p = G4.resolve_cross_host_ckpt_path(ck_orig_str, ws, bundle_path=bundle_path)
            ck_disk = torch.load(ck_disk_p, map_location="cpu", weights_only=False)
            m_state_d = ck_disk["model_state"]
            cfg_dict_raw = ck_disk["config"]
        cfg_kw = {k: v for k, v in cfg_dict_raw.items() if k in cfg_fields}
        cfg = C.CurriculumConfig(**cfg_kw)
        has_pw_gate = any(k.startswith("sample_encoder.split_prior_gate.") for k in m_state_d)
        if has_pw_gate and not cfg.split_prior_gated:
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
        model.load_state_dict(m_state_d, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
        if model.site_tower.esm2_adapter is not None and cfg.esm2_layer != "L33":
            if ds.esm2_mid_z is not None and cfg.esm2_layer == "L22" and ds.non_esm_local_feat is not None and ds.non_esm_intra_feat is not None:
                non_esm_loc_t = torch.from_numpy(ds.non_esm_local_feat).to(device)
                non_esm_int_t = torch.from_numpy(ds.non_esm_intra_feat).to(device)
                esm2_z_t = torch.from_numpy(ds.esm2_mid_z).to(device)
            else:
                from shared_program.switches import load_esm2_midlayer_features
                ckey = (str(cfg.esm2_cache_dir), str(cfg.esm2_layer))
                if ckey not in esm2_cache_loaded:
                    fit_obs_cols = np.flatnonzero(ds.fit_mask.any(axis=0))
                    fit_cat_idx = ds.scored_site_indices[fit_obs_cols]
                    ez_np, _, _ = load_esm2_midlayer_features(ws, cfg.esm2_cache_dir, cfg.esm2_layer, fit_cat_idx, ds.catalogue_parent_ids)
                    esm2_cache_loaded[ckey] = torch.from_numpy(ez_np).to(device)
                non_esm_loc_t = torch.from_numpy(ds.local_site_feat[:, :501].copy()).to(device)
                non_esm_int_t = torch.from_numpy(ds.intra_site_feat[:, :501].copy()).to(device)
                esm2_z_t = esm2_cache_loaded[ckey]
            loc_t, int_t, _ = model.site_tower.esm2_adapter(
                non_esm_loc_t, non_esm_int_t, esm2_z_t, pack.parent_ids, pack.parent_counts, pack.parent_multi
            )
        else:
            loc_t = torch.from_numpy(ds.local_site_feat).to(device)
            int_t = torch.from_numpy(ds.intra_site_feat).to(device)

        shallow_full = model.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack.parent_ids)
        zero_c1 = shallow_full.new_zeros((1, cfg.condition_dim))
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

        shallow_c = shallow_full.index_select(0, cond_full_t)
        hc1_0, _ = model.site_tower.film1(shallow_c.unsqueeze(0), zero_c1, enabled=True)
        hc2_0 = model.site_tower.attention.forward_all_sites(hc1_0, cond_pack)
        hc2_0, _ = model.site_tower.film2(hc2_0, zero_c1, enabled=True)
        lc_0, _ = model.site_tower.film3(model.site_tower.cond_head(hc2_0) / 2.5, zero_c1, enabled=True)
        base_cond_sc = lc_0[0].index_select(0, cond_pos_t)
        static_full_cpu = static_full.detach().cpu()
        shallow_full_cpu = shallow_full.detach().cpu()
        int_t_cpu = int_t.detach().cpu()
        del loc_t, pctx_t, static_full, shallow_full, int_t, h1_0, h2_0, common_full, intra_full, hc1_0, hc2_0, lc_0
        if device.type == "cuda":
            torch.cuda.empty_cache()

        alpha_sc = model.alpha_head(torch.cat((shallow_sc, intra_feat_sc), dim=-1)).squeeze(-1)
        beta_p_sc = (
            model.prot_post_head.stoich_beta_base
            + model.alpha_post_head(torch.cat((shallow_sc, intra_feat_sc), dim=-1)).squeeze(-1)
            if (model.prot_post_head is not None and model.alpha_post_head is not None)
            else None
        )
        res_site_sc = model.residual_site(shallow_sc)

        base_sb = {
            "ckpt_path": Path(ck_orig_str),
            "model": model,
            "cfg": cfg,
            "pack": pack,
            "static_full": static_full_cpu,
            "shallow_full": shallow_full_cpu,
            "int_t": int_t_cpu,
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
            "sc_idx_t": sc_idx_t,
            "r_fit_t": r_fit_t,
            "p_fit_t": p_fit_t,
            "g_fit_t": g_fit_t,
            "gamma_bulk_dsh": float(sdict.get("gamma_bulk_dsh", 1.0)),
            "gamma_bulk_dtot": float(sdict.get("gamma_bulk_dtot", 1.0)),
            "use_component_gate": bool(sdict.get("use_component_gate", False)),
        }

        zb_s = bool(sdict.get("drug_zero_baseline", True))
        dh_s = ForwardDrugPerturbationHead(
            n_kinases=len(enzyme_names), n_scored_sites=len(ds.scored_site_keys), zero_baseline=zb_s
        ).to(device)
        dh_s.set_kinase_substrate_mask(omnipath_mask if zb_s else kin_inhib_mask)
        if "drug_head_state_dict" in sdict:
            dh_s.load_state_dict(sdict["drug_head_state_dict"], strict=False)
        dh_s.eval()
        for p in dh_s.parameters():
            p.requires_grad_(False)

        p22_seeds.append({
            "seed_idx_0": int(sdict.get("seed_idx_0", s_idx_enum)),
            "ckpt_path": ck_orig_str,
            "base_sb": base_sb,
            "proj_state": sdict["proj_state"],
            "delta_w": sdict["delta_w"].astype(np.float32),
            "gate_vec": sdict["gate_vec"].astype(np.float32),
            "gamma_nn_dsh": float(sdict["gamma_nn_dsh"]),
            "gamma_nn_dw": float(sdict["gamma_nn_dw"]),
            "alpha_ext_fit_loso": float(bundle["alpha_ext_fit_loso"]),
            "alpha_dw_ext_for_d": float(bundle["alpha_dw_ext_for_d"]),
            "alpha_rtk_ext": 0.0,
            "site_ext_gate": bundle["site_ext_gate"].astype(np.float32),
            "ood_state": bundle["ood_state"],
            "rtk_state": None,
            "enzyme_bypass": sdict["enzyme_bypass"],
            "drug_head": dh_s,
            "assim_global": sdict.get("assim_global"),
            "assim_rppa": sdict.get("assim_rppa"),
        })
    esm2_cache_loaded.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bundle, p22_seeds


def build_cptac_split_priors_dp_gids(
    ws: Path,
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    rna_split: np.ndarray,
    studies_split: np.ndarray,
    *,
    center_unknown_cohorts: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(priors, delta_protein, group_ids)` for CPTAC tumor splits (`DEV 475` or `VAL 793`) identically to `load_curriculum_dataset`.

    Studies present in CPTAC FIT receive their exact FIT `group_id` (`0..30`) and FIT `(study, 'tissue')` protein teacher offset;
    any unseen tumor study receives a fresh unseen `group_id` (`920 + ...`) and empirical cohort-centered `delta_protein`.
    """
    from shared_program.biological_prior import _complex_rna_features

    st_to_fit_gid = {str(s): int(g) for s, g in zip(ds.fit_studies.astype(str), ds.fit_group_ids.tolist())}
    raw_dp_fit, _, _ = C._predict_rna_proteins(ws, ds.fit_rna, proj.rna_keys)
    dp_offsets: Dict[str, np.ndarray] = {}
    for st in np.unique(ds.fit_studies.astype(str)):
        sel = ds.fit_studies.astype(str) == st
        if sel.any():
            dp_offsets[str(st)] = raw_dp_fit[sel].mean(axis=0, dtype=np.float64).astype(np.float32)

    raw_dp_q, _, _ = C._predict_rna_proteins(ws, rna_split.astype(np.float32), proj.rna_keys)
    st_arr = np.asarray(studies_split, dtype=str)
    unseen_sts = sorted(set(st_arr.tolist()) - set(st_to_fit_gid.keys()))
    unseen_gid_map = {s: 920 + i for i, s in enumerate(unseen_sts)}

    gids = np.array([st_to_fit_gid.get(s, unseen_gid_map.get(s, 950)) for s in st_arr], dtype=np.int64)
    dp_q = np.empty_like(raw_dp_q)
    for s in np.unique(st_arr):
        sel = st_arr == s
        if s in dp_offsets:
            mu = dp_offsets[s][None, :]
        else:
            mu = (
                raw_dp_q[sel].mean(axis=0, keepdims=True)
                if (center_unknown_cohorts and int(sel.sum()) >= 2)
                else proj.dp_global[None, :]
            )
        dp_q[sel] = raw_dp_q[sel] - mu

    corum_q = _complex_rna_features(rna_split.astype(np.float32), proj.complexes, proj.corum_gene_mean, proj.corum_gene_scale)
    pw_q = np.hstack([
        np.asarray(proj.tfm.holoenzyme(rna_split)[1], dtype=np.float32),
        np.asarray(proj.tfm.ligand_rec(rna_split)[1], dtype=np.float32),
        np.asarray(proj.tfm.tf_footprint(rna_split)[1], dtype=np.float32),
    ]).astype(np.float32)
    dp_proj_q = (raw_dp_q @ proj.v_dp).astype(np.float32)

    def _std(arr, mu, sd, sc):
        c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return ((c - mu) / sd * sc).astype(np.float32)

    pri_q = np.hstack([
        _std(pw_q, proj.pw_mu, proj.pw_sd, 1.0),
        _std(corum_q, proj.co_mu, proj.co_sd, 0.8),
        _std(dp_proj_q, proj.dp_mu, proj.dp_sd, 1.2),
    ]).astype(np.float32)
    return pri_q, dp_q.astype(np.float32), gids


def assemble_v101_cptac_b2_predictions(
    ws: Path,
    split_upper: str,
    target_sample_ids: Sequence[str],
    target_b2_site_keys: Sequence[str],
    *,
    b2_all_rows_npz: Optional[Path] = None,
    v101_mapped_dir: Optional[Path] = None,
) -> np.ndarray:
    """Assemble official `v1.0.1` B2 predictions (`T2` on all rows + dynamic head on CPTAC PDC rows), matching `val_score.py`."""
    fv_root = ws / "experiments/bulk/v10_heldout793_forecast_20261122"
    a2_p = b2_all_rows_npz or (fv_root / "B2/V1_T2_ALL_ROWS.npz")
    m_dir = v101_mapped_dir or (fv_root / ("v101_dev" if split_upper == "DEV" else "v101_heldout"))

    with np.load(a2_p, allow_pickle=False) as a2:
        a2_ids = a2[f"{split_upper}_sample_ids"].astype(str)
        a2_keys = a2["site_keys"].astype(str)
        t2_mat = a2[f"{split_upper}_t2"].astype(np.float64)

    seed_preds = []
    pdc_ids = None
    for s in (1, 2, 3):
        with np.load(m_dir / f"SEED{s}_MAPPED.npz", allow_pickle=False) as zs:
            if pdc_ids is None:
                pdc_ids = zs["sample_ids"].astype(str)
                assert np.array_equal(zs["site_keys"].astype(str), a2_keys), "SEED_MAPPED site_keys mismatch"
            seed_preds.append(zs["prediction"].astype(np.float64))

    v101_full = t2_mat.copy()
    rp = pd.Index(a2_ids).get_indexer(pdc_ids)
    if (rp < 0).any():
        raise ValueError(f"PDC sample_ids missing from {split_upper}_sample_ids in V1_T2_ALL_ROWS.npz")
    v101_full[rp] = np.mean(seed_preds, axis=0)

    r_ord = pd.Index(a2_ids).get_indexer(np.asarray(target_sample_ids, dtype=str))
    c_ord = pd.Index(a2_keys).get_indexer(np.asarray(target_b2_site_keys, dtype=str))
    if (r_ord < 0).any() or (c_ord < 0).any():
        raise ValueError(f"Target sample/site alignment failed for {split_upper}")
    return v101_full[np.ix_(r_ord, c_ord)]


def _per_site_pcc_vec(a: np.ndarray, b: np.ndarray, min_obs: int = 20) -> np.ndarray:
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(0)
    with np.errstate(all="ignore"):
        a0, b0 = np.where(m, a, 0.0), np.where(m, b, 0.0)
        ma, mb = a0.sum(0) / np.maximum(n, 1), b0.sum(0) / np.maximum(n, 1)
        da, db = np.where(m, a0 - ma, 0.0), np.where(m, b0 - mb, 0.0)
        vx, vy = (da * da).sum(0), (db * db).sum(0)
        r = (da * db).sum(0) / np.sqrt(np.maximum(vx * vy, 1e-24))
    r[(n < min_obs) | ~np.isfinite(r) | (vx < 1e-12) | (vy < 1e-12)] = np.nan
    r[(n >= min_obs) & (vx > 1e-12) & (vy <= 1e-12)] = 0.0
    return r


def _uncentered_4vecs(yt_raw: np.ndarray, yp_raw: np.ndarray, obs_mask: np.ndarray) -> Dict[str, np.ndarray]:
    m = obs_mask & np.isfinite(yt_raw) & np.isfinite(yp_raw)
    yt = np.where(m, yt_raw.astype(np.float64), 0.0)
    yp = np.where(m, yp_raw.astype(np.float64), 0.0)

    ns = m.sum(axis=0)
    ok_s = ns >= 3
    dot_s = (yt * yp).sum(axis=0)
    den_cs = np.sqrt((yt ** 2).sum(axis=0) * (yp ** 2).sum(axis=0))
    site_cos = np.where(ok_s & (den_cs > 1e-12), dot_s / np.maximum(den_cs, 1e-12), np.nan)

    cnt_s = np.maximum(ns, 1).astype(np.float64)
    yt_cs = np.where(m, yt - (yt.sum(axis=0) / cnt_s)[None, :], 0.0)
    yp_cs = np.where(m, yp - (yp.sum(axis=0) / cnt_s)[None, :], 0.0)
    den_ps = np.sqrt((yt_cs ** 2).sum(axis=0) * (yp_cs ** 2).sum(axis=0))
    site_pcc = np.where(ok_s & (den_ps > 1e-12), (yt_cs * yp_cs).sum(axis=0) / np.maximum(den_ps, 1e-12), np.nan)

    np_c = m.sum(axis=1)
    ok_p = np_c >= 3
    dot_p = (yt * yp).sum(axis=1)
    den_cp = np.sqrt((yt ** 2).sum(axis=1) * (yp ** 2).sum(axis=1))
    pat_cos = np.where(ok_p & (den_cp > 1e-12), dot_p / np.maximum(den_cp, 1e-12), np.nan)

    cnt_p = np.maximum(np_c, 1).astype(np.float64)
    yt_cp = np.where(m, yt - (yt.sum(axis=1) / cnt_p)[:, None], 0.0)
    yp_cp = np.where(m, yp - (yp.sum(axis=1) / cnt_p)[:, None], 0.0)
    den_pp = np.sqrt((yt_cp ** 2).sum(axis=1) * (yp_cp ** 2).sum(axis=1))
    pat_pcc = np.where(ok_p & (den_pp > 1e-12), (yt_cp * yp_cp).sum(axis=1) / np.maximum(den_pp, 1e-12), np.nan)

    return {
        "site_pearson": site_pcc,
        "site_cosine": site_cos,
        "patient_pearson": pat_pcc,
        "patient_cosine": pat_cos,
    }


@torch.no_grad()
def evaluate_suite1_tumor_holdout(
    bundle: Mapping[str, Any],
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
    *,
    dataset_label: str,
    rna_eval: np.ndarray,
    priors_eval: np.ndarray,
    dp_eval: np.ndarray,
    f0_eval_33k: np.ndarray,
    gids_eval: np.ndarray,
    ptm_eval_33k: np.ndarray,
    mask_eval_33k: np.ndarray,
    studies_eval: np.ndarray,
    v1_eval_b2: np.ndarray,
    n_boot: int = N_BOOT_DEFAULT,
    is_dev_official: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    sec = "1_Holdout1_Tumor_Global_Unseen_Assimilation"
    b2 = ds.b2_in_scored
    n_pat = len(rna_eval)

    eval_outs = [
        predict_unified_seed(
            ps, ds, rna_eval, priors_eval, dp_eval, f0_eval_33k, gids_eval,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        for ps in p22_seeds
    ]
    f_v2_33k = np.mean([o["F"] for o in eval_outs], axis=0).astype(np.float64)
    d_v2_33k = np.mean([o["D"] for o in eval_outs], axis=0).astype(np.float64)
    y_v2_33k = np.mean([o["Y"] for o in eval_outs], axis=0).astype(np.float64)

    y_true_b2 = np.where(mask_eval_33k[:, b2], ptm_eval_33k[:, b2], np.nan).astype(np.float64)
    f0_b2 = f0_eval_33k[:, b2].astype(np.float64)
    v1_b2 = v1_eval_b2.astype(np.float64)
    v2_b2 = y_v2_33k[:, b2]
    d_v1_b2 = v1_b2 - f0_b2
    d_v2_wf_b2 = v2_b2 - f0_b2
    d_v2_b2 = d_v2_33k[:, b2]
    d_f0_b2 = np.zeros_like(f0_b2)
    y_dyn_true_b2 = y_true_b2 - f0_b2

    main_rows: List[Dict[str, Any]] = []
    div_rows: List[Dict[str, Any]] = []
    sent_rows: List[Dict[str, Any]] = []
    cohort_rows: List[Dict[str, Any]] = []

    tiers_b2 = np.asarray(ds.b2_tiers, dtype=str)
    for tier_n, min_o, note_s in (
        ("S0", 20, "Seen phosphosites (min_obs>=20)"),
        ("S1", 20, "Unseen sites on seen parent proteins (min_obs>=20)"),
        ("S2", 8, "Unseen sites on unseen parent proteins (min_obs>=8)"),
    ):
        t_sel = tiers_b2 == tier_n
        eff_min = min(min_o, max(4, n_pat // 2))
        rt_f0 = _per_site_pcc_vec(y_true_b2[:, t_sel], f0_b2[:, t_sel], min_obs=eff_min)
        rt_v1 = _per_site_pcc_vec(y_true_b2[:, t_sel], v1_b2[:, t_sel], min_obs=eff_min)
        rt_v2 = _per_site_pcc_vec(y_true_b2[:, t_sel], v2_b2[:, t_sel], min_obs=eff_min)
        bt_tot = paired_vec_boot(rt_f0, rt_v1, rt_v2, stat="mean", n_boot=n_boot)
        main_rows.append(make_main_row(
            section=sec, dataset_or_holdout=dataset_label,
            benchmark_item=f"{tier_n} Total (Site PCC Total)",
            metric_type="total_prediction", n_units=n_pat, n_features=bt_tot["n"],
            f0=bt_tot["f0"], v1=bt_tot["v1"], v2=bt_tot["v2"],
            v2_minus_v1_lo=bt_tot["d_v1_lo"], v2_minus_v1_hi=bt_tot["d_v1_hi"],
            v2_minus_f0_lo=bt_tot["d_f0_lo"], v2_minus_f0_hi=bt_tot["d_f0_hi"],
            notes=note_s,
        ))

        rd_f0 = _per_site_pcc_vec(y_dyn_true_b2[:, t_sel], d_f0_b2[:, t_sel], min_obs=eff_min)
        rd_v1 = _per_site_pcc_vec(y_dyn_true_b2[:, t_sel], d_v1_b2[:, t_sel], min_obs=eff_min)
        rd_v2 = _per_site_pcc_vec(y_dyn_true_b2[:, t_sel], d_v2_wf_b2[:, t_sel], min_obs=eff_min)
        bt_dyn = paired_vec_boot(rd_f0, rd_v1, rd_v2, stat="mean", n_boot=n_boot)
        bm_lbl = (
            f"{tier_n}_without_F Unseen-Site Dynamic (Site PCC without F)"
            if tier_n in ("S1", "S2")
            else f"{tier_n}_without_F Dynamic (Site PCC without F)"
        )
        main_rows.append(make_main_row(
            section=sec, dataset_or_holdout=dataset_label,
            benchmark_item=bm_lbl,
            metric_type="dynamic_without_F", n_units=n_pat, n_features=bt_dyn["n"],
            f0=bt_dyn["f0"], v1=bt_dyn["v1"], v2=bt_dyn["v2"],
            v2_minus_v1_lo=bt_dyn["d_v1_lo"], v2_minus_v1_hi=bt_dyn["d_v1_hi"],
            v2_minus_f0_lo=bt_dyn["d_f0_lo"], v2_minus_f0_hi=bt_dyn["d_f0_hi"],
            notes=f"Parent-subtracted Y - F0 ({note_s}); F0 dynamic=0 by definition",
        ))
        if tier_n in ("S1", "S2"):
            div_rows.append({
                "dataset": dataset_label,
                "stratum_id": f"Unseen_{tier_n}_without_F",
                "stratum_description": f"Unseen {tier_n} Dynamic Site PCC without Parent F ({note_s})",
                "metric_mode": "site_pcc_without_F_mean",
                "n_units": n_pat,
                "n_sites_or_parents": bt_dyn["n"],
                "F0": round(bt_dyn["f0"], 4) if math.isfinite(bt_dyn["f0"]) else "NA",
                "v1": round(bt_dyn["v1"], 4) if math.isfinite(bt_dyn["v1"]) else "NA",
                "v2": round(bt_dyn["v2"], 4) if math.isfinite(bt_dyn["v2"]) else "NA",
                "diff_v2_minus_v1": round(bt_dyn["d_v1"], 4) if math.isfinite(bt_dyn["d_v1"]) else "NA",
                "ci95_v2_minus_v1": fmt_ci(bt_dyn["d_v1_lo"], bt_dyn["d_v1_hi"]),
                "diff_v2_minus_F0": round(bt_dyn["d_f0"], 4) if math.isfinite(bt_dyn["d_f0"]) else "NA",
                "ci95_v2_minus_F0": fmt_ci(bt_dyn["d_f0_lo"], bt_dyn["d_f0_hi"]),
            })

    s0_b2 = tiers_b2 == "S0"
    obs_s0 = mask_eval_33k[:, b2][:, s0_b2]
    u_f0 = _uncentered_4vecs(ptm_eval_33k[:, b2][:, s0_b2], f0_b2[:, s0_b2], obs_s0)
    u_v1 = _uncentered_4vecs(ptm_eval_33k[:, b2][:, s0_b2], v1_b2[:, s0_b2], obs_s0)
    u_v2 = _uncentered_4vecs(ptm_eval_33k[:, b2][:, s0_b2], v2_b2[:, s0_b2], obs_s0)
    for uk, ulbl, uunit in (
        ("site_pearson", "S0_uncentered_site_pearson", "sites"),
        ("site_cosine", "S0_uncentered_site_cosine", "sites"),
        ("patient_pearson", "S0_uncentered_patient_pearson", "patients"),
        ("patient_cosine", "S0_uncentered_patient_cosine", "patients"),
    ):
        bt_u = paired_vec_boot(u_f0[uk], u_v1[uk], u_v2[uk], stat="median", n_boot=n_boot)
        main_rows.append(make_main_row(
            section=sec, dataset_or_holdout=dataset_label,
            benchmark_item=ulbl, metric_type="uncentered_metric",
            n_units=n_pat, n_features=bt_u["n"],
            f0=bt_u["f0"], v1=bt_u["v1"], v2=bt_u["v2"],
            v2_minus_v1_lo=bt_u["d_v1_lo"], v2_minus_v1_hi=bt_u["d_v1_hi"],
            v2_minus_f0_lo=bt_u["d_f0_lo"], v2_minus_f0_hi=bt_u["d_f0_hi"],
            notes=f"Raw uncentered S0 ({uunit} paired bootstrap)",
        ))

    ws_root = proj.ws
    rp_path = G4._resolve_workspace_asset(
        ws_root,
        "experiments/bulk/ruler_patch_20261121/ruler_patch.py",
        "03_code/pipeline/e1/experiments/bulk/ruler_patch_20261121/ruler_patch.py",
    )
    rp = G4._load_mod("_rp_final_eval", rp_path)
    ps_f0 = rp.pair_scores(y_true_b2, d_f0_b2, ds.b2_parents, tiers_b2, studies_eval)
    ps_v1 = rp.pair_scores(y_true_b2, d_v1_b2, ds.b2_parents, tiers_b2, studies_eval)
    ps_v2 = rp.pair_scores(y_true_b2, d_v2_b2, ds.b2_parents, tiers_b2, studies_eval)
    for t_div in ("S0", "S1", "S2"):
        g_f0 = rp.aggregate(ps_f0, t_div)
        g_v1 = rp.aggregate(ps_v1, t_div)
        g_v2 = rp.aggregate(ps_v2, t_div)
        common_p = g_v2.index.intersection(g_v1.index).intersection(g_f0.index)
        if len(common_p) >= 3:
            bt_fp = paired_vec_boot(g_f0.loc[common_p].to_numpy(), g_v1.loc[common_p].to_numpy(), g_v2.loc[common_p].to_numpy(), stat="mean", n_boot=n_boot)
            div_rows.append({
                "dataset": dataset_label,
                "stratum_id": f"Official_FixedPair_WithinStudy_{t_div}",
                "stratum_description": f"Official Within-Study Fixed-Pair Intra-Parent Divergence ({t_div})",
                "metric_mode": "parent_mean_pair_pcc",
                "n_units": n_pat,
                "n_sites_or_parents": bt_fp["n"],
                "F0": round(bt_fp["f0"], 4),
                "v1": round(bt_fp["v1"], 4),
                "v2": round(bt_fp["v2"], 4),
                "diff_v2_minus_v1": round(bt_fp["d_v1"], 4),
                "ci95_v2_minus_v1": fmt_ci(bt_fp["d_v1_lo"], bt_fp["d_v1_hi"]),
                "diff_v2_minus_F0": round(bt_fp["d_f0"], 4),
                "ci95_v2_minus_F0": fmt_ci(bt_fp["d_f0_lo"], bt_fp["d_f0_hi"]),
            })

    min_div_obs = min(20, max(6, n_pat // 2))
    r_y_f0 = _per_site_pcc_vec(y_true_b2, f0_b2, min_obs=min_div_obs)
    r_yd_f0 = _per_site_pcc_vec(y_dyn_true_b2, d_f0_b2, min_obs=min_div_obs)
    r_yd_v1 = _per_site_pcc_vec(y_dyn_true_b2, d_v1_b2, min_obs=min_div_obs)
    r_yd_v2 = _per_site_pcc_vec(y_dyn_true_b2, d_v2_b2, min_obs=min_div_obs)

    eval_ok = np.isfinite(r_y_f0)
    p_cnt = pd.Series(ds.b2_parents[eval_ok]).value_counts()
    multi_parents = set(p_cnt[p_cnt >= 2].index.tolist())
    in_multi = np.array([p in multi_parents for p in ds.b2_parents], dtype=bool) & eval_ok
    p_df = pd.DataFrame({"parent": ds.b2_parents, "r_F0": r_y_f0})[in_multi]
    p_grp = p_df.groupby("parent")["r_F0"].agg(["min", "max"])
    bif_parents = set(p_grp[(p_grp["max"] >= 0.25) & (p_grp["min"] <= 0.10) & ((p_grp["max"] - p_grp["min"]) >= 0.25)].index.tolist())
    in_bif_parent = np.array([p in bif_parents for p in ds.b2_parents], dtype=bool) & eval_ok

    strata_5 = [
        ("Stratum_1_AntiPhase_Switch", "Stratum 1: Anti-Phase Switch (r(Y,F0)<0, multi-site)", in_multi & (r_y_f0 < 0.0)),
        ("Stratum_2_Decoupled_Switch", "Stratum 2: Decoupled Switch (|r(Y,F0)|<0.15, multi-site)", in_multi & (np.abs(r_y_f0) < 0.15)),
        ("Stratum_3_Bifurcated_Switch", "Stratum 3: Bifurcated-Parent Switch (r(Y,F0)<=0.10)", in_bif_parent & (r_y_f0 <= 0.10)),
        ("Stratum_4_Bifurcated_Unseen_S1", "Stratum 4: Unseen S1 Switch (S1 & r(Y,F0)<=0.15)", in_multi & (tiers_b2 == "S1") & (r_y_f0 <= 0.15)),
        ("Stratum_5_Abundance_Anchor", "Stratum 5: Abundance Anchor (r(Y,F0)>=0.30, multi-site)", in_multi & (r_y_f0 >= 0.30)),
    ]
    for sid, sdesc, smask in strata_5:
        bt_s = paired_vec_boot(r_yd_f0[smask], r_yd_v1[smask], r_yd_v2[smask], stat="mean", n_boot=n_boot)
        main_rows.append(make_main_row(
            section=sec, dataset_or_holdout=dataset_label,
            benchmark_item=sdesc, metric_type="intra_parent_divergence",
            n_units=n_pat, n_features=bt_s["n"],
            f0=bt_s["f0"], v1=bt_s["v1"], v2=bt_s["v2"],
            v2_minus_v1_lo=bt_s["d_v1_lo"], v2_minus_v1_hi=bt_s["d_v1_hi"],
            v2_minus_f0_lo=bt_s["d_f0_lo"], v2_minus_f0_hi=bt_s["d_f0_hi"],
            notes="Dynamic PCC without F across sites in stratum",
        ))
        div_rows.append({
            "dataset": dataset_label, "stratum_id": sid, "stratum_description": sdesc,
            "metric_mode": "dynamic_site_pcc_without_F", "n_units": n_pat, "n_sites_or_parents": bt_s["n"],
            "F0": round(bt_s["f0"], 4) if math.isfinite(bt_s["f0"]) else "NA",
            "v1": round(bt_s["v1"], 4) if math.isfinite(bt_s["v1"]) else "NA",
            "v2": round(bt_s["v2"], 4) if math.isfinite(bt_s["v2"]) else "NA",
            "diff_v2_minus_v1": round(bt_s["d_v1"], 4) if math.isfinite(bt_s["d_v1"]) else "NA",
            "ci95_v2_minus_v1": fmt_ci(bt_s["d_v1_lo"], bt_s["d_v1_hi"]),
            "diff_v2_minus_F0": round(bt_s["d_f0"], 4) if math.isfinite(bt_s["d_f0"]) else "NA",
            "ci95_v2_minus_F0": fmt_ci(bt_s["d_f0_lo"], bt_s["d_f0_hi"]),
        })

    obs_b2 = np.isfinite(y_true_b2)
    yc_ws = np.zeros_like(y_dyn_true_b2)
    v1_ws = np.zeros_like(d_v1_b2)
    v2_ws = np.zeros_like(d_v2_b2)
    for st_u in np.unique(studies_eval):
        sel = studies_eval == st_u
        ms = obs_b2[sel]
        cnt = np.maximum(ms.sum(0), 1)[None, :]
        yc_ws[sel] = np.where(ms, y_dyn_true_b2[sel] - np.where(ms, y_dyn_true_b2[sel], 0.0).sum(0) / cnt, 0.0)
        v1_ws[sel] = np.where(ms, d_v1_b2[sel] - np.where(ms, d_v1_b2[sel], 0.0).sum(0) / cnt, 0.0)
        v2_ws[sel] = np.where(ms, d_v2_b2[sel] - np.where(ms, d_v2_b2[sel], 0.0).sum(0) / cnt, 0.0)

    p2cols: Dict[str, List[int]] = defaultdict(list)
    for ci, pv in enumerate(ds.b2_parents):
        if pv in bif_parents:
            p2cols[str(pv)].append(ci)
    par_f0_v, par_v1_v, par_v2_v = [], [], []
    for pid_k in sorted(p2cols.keys()):
        cols = np.asarray(p2cols[pid_k], dtype=np.int64)
        if len(cols) < 2:
            continue
        mp = obs_b2[:, cols]
        rok = mp.sum(1) >= 2
        if int(rok.sum()) < min(10, max(4, n_pat // 3)):
            continue
        ms = mp[rok]
        cr = ms.sum(1, keepdims=True)
        yt_p = np.where(ms, yc_ws[:, cols][rok] - yc_ws[:, cols][rok].sum(1, keepdims=True) / cr, np.nan)[ms]
        p1_p = np.where(ms, v1_ws[:, cols][rok] - v1_ws[:, cols][rok].sum(1, keepdims=True) / cr, np.nan)[ms]
        p2_p = np.where(ms, v2_ws[:, cols][rok] - v2_ws[:, cols][rok].sum(1, keepdims=True) / cr, np.nan)[ms]
        if len(yt_p) >= 8 and np.std(yt_p) > 1e-8:
            par_f0_v.append(0.0)
            par_v1_v.append(float(np.corrcoef(yt_p, p1_p)[0, 1]) if np.std(p1_p) > 1e-8 else 0.0)
            par_v2_v.append(float(np.corrcoef(yt_p, p2_p)[0, 1]) if np.std(p2_p) > 1e-8 else 0.0)
    bt_s6 = paired_vec_boot(np.asarray(par_f0_v), np.asarray(par_v1_v), np.asarray(par_v2_v), stat="mean", n_boot=n_boot)
    s6_desc = "Stratum 6: Within-Parent Ranking (Bifurcated Multi-Site Proteins)"
    main_rows.append(make_main_row(
        section=sec, dataset_or_holdout=dataset_label,
        benchmark_item=s6_desc, metric_type="intra_parent_divergence",
        n_units=n_pat, n_features=bt_s6["n"],
        f0=bt_s6["f0"], v1=bt_s6["v1"], v2=bt_s6["v2"],
        v2_minus_v1_lo=bt_s6["d_v1_lo"], v2_minus_v1_hi=bt_s6["d_v1_hi"],
        v2_minus_f0_lo=bt_s6["d_f0_lo"], v2_minus_f0_hi=bt_s6["d_f0_hi"],
        notes="Parent-paired bootstrap across bifurcated multi-site mother proteins",
    ))
    div_rows.append({
        "dataset": dataset_label, "stratum_id": "Stratum_6_IntraParent_Ranking", "stratum_description": s6_desc,
        "metric_mode": "within_parent_site_contrast_pcc", "n_units": n_pat, "n_sites_or_parents": bt_s6["n"],
        "F0": round(bt_s6["f0"], 4) if math.isfinite(bt_s6["f0"]) else "NA",
        "v1": round(bt_s6["v1"], 4) if math.isfinite(bt_s6["v1"]) else "NA",
        "v2": round(bt_s6["v2"], 4) if math.isfinite(bt_s6["v2"]) else "NA",
        "diff_v2_minus_v1": round(bt_s6["d_v1"], 4) if math.isfinite(bt_s6["d_v1"]) else "NA",
        "ci95_v2_minus_v1": fmt_ci(bt_s6["d_v1_lo"], bt_s6["d_v1_hi"]),
        "diff_v2_minus_F0": round(bt_s6["d_f0"], 4) if math.isfinite(bt_s6["d_f0"]) else "NA",
        "ci95_v2_minus_F0": fmt_ci(bt_s6["d_f0_lo"], bt_s6["d_f0_hi"]),
    })

    for st_u in sorted(np.unique(studies_eval)):
        rs = studies_eval == st_u
        if int(rs.sum()) < 8:
            continue
        rf = _per_site_pcc_vec(y_true_b2[rs][:, s0_b2], f0_b2[rs][:, s0_b2], min_obs=6)
        r1 = _per_site_pcc_vec(y_true_b2[rs][:, s0_b2], v1_b2[rs][:, s0_b2], min_obs=6)
        r2 = _per_site_pcc_vec(y_true_b2[rs][:, s0_b2], v2_b2[rs][:, s0_b2], min_obs=6)
        bts = paired_vec_boot(rf, r1, r2, stat="median", n_boot=min(n_boot, 500))
        cohort_rows.append({
            "suite": "Suite1_Tumor_Holdout", "stratum": dataset_label, "cohort_or_item": str(st_u),
            "sub_metric": "S0_Total_Site_PCC_Median", "n_units": int(rs.sum()), "n_features": bts["n"], "ood_gate": 1.0,
            "F0": round(bts["f0"], 4), "v1": round(bts["v1"], 4), "v2": round(bts["v2"], 4),
            "diff_v2_minus_v1": round(bts["d_v1"], 4), "ci95_v2_minus_v1": fmt_ci(bts["d_v1_lo"], bts["d_v1_hi"]),
            "diff_v2_minus_F0": round(bts["d_f0"], 4), "ci95_v2_minus_F0": fmt_ci(bts["d_f0_lo"], bts["d_f0_hi"]),
            "extra_info": "In-anchor CPTAC tumor study",
        })

    v1_33k = f0_eval_33k.astype(np.float32).copy()
    v1_33k[:, b2] = v1_b2.astype(np.float32)
    d_v1_prior_33k = (v1_33k - f0_eval_33k.astype(np.float32)).astype(np.float32)
    assim_v1 = bundle["assim_v1_fit_emp24"]

    b2_mask_33k = np.zeros((len(ds.scored_site_keys),), dtype=bool)
    b2_mask_33k[b2] = True
    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
    y_33k_true = np.where(mask_eval_33k, ptm_eval_33k, np.nan).astype(np.float64)

    for panel_type, sents_top20, seed_key in (
        ("Global_MS_S0_Sentinels", bundle["locked_global_sentinels_top20"], "assim_global"),
        ("Clinical_RPPA62_Sentinels", bundle["locked_rppa_sentinels_top20"], "assim_rppa"),
    ):
        for k in bundle["sentinel_k_grid"]:
            k_i = int(k)
            sk_idx = list(sents_top20[:k_i])
            sent_names = ",".join(str(ds.scored_site_keys[i]) for i in sk_idx[:6]) + ("..." if len(sk_idx) > 6 else "")

            d_v2_post_seeds = [
                assimilate_sentinel_sites(
                    eval_outs[si]["D"], ptm_eval_33k, eval_outs[si]["F"], mask_eval_33k, sk_idx, p22_seeds[si][seed_key]
                )
                for si in range(len(p22_seeds))
            ]
            d_v2_post = np.mean(d_v2_post_seeds, axis=0).astype(np.float64)
            y_v2_post = f_v2_33k + d_v2_post

            d_v1_post = assimilate_sentinel_sites(
                d_v1_prior_33k, ptm_eval_33k, f0_eval_33k, mask_eval_33k, sk_idx, assim_v1
            ).astype(np.float64)
            y_v1_post = f0_eval_33k.astype(np.float64) + d_v1_post

            eval_non_sent = b2_mask_33k.copy()
            eval_pdisj = b2_mask_33k.copy()
            if sk_idx:
                eval_non_sent[np.asarray(sk_idx, dtype=np.int64)] = False
                sent_pids = set(int(scored_pids[i]) for i in sk_idx)
                eval_pdisj[np.isin(scored_pids, list(sent_pids))] = False

            for scope_tag, col_mask, add_to_main in (
                ("All_NonSentinel_Sites", eval_non_sent, panel_type == "Global_MS_S0_Sentinels" and k_i in (0, 3, 6, 12, 20)),
                ("Strict_Parent_Disjoint", eval_pdisj, panel_type == "Global_MS_S0_Sentinels"),
            ):
                yt_sub = y_33k_true[:, col_mask]
                f0_sub = f0_eval_33k[:, col_mask].astype(np.float64)
                v1_sub = y_v1_post[:, col_mask]
                v2_sub = y_v2_post[:, col_mask]
                m_sub = mask_eval_33k[:, col_mask]

                yd_true_sub = yt_sub - f0_sub
                p_f0_r = np.zeros((n_pat,), dtype=np.float64)
                p_v1_r = np.full((n_pat,), np.nan, dtype=np.float64)
                p_v2_r = np.full((n_pat,), np.nan, dtype=np.float64)
                p_v2_cos = np.full((n_pat,), np.nan, dtype=np.float64)
                dv1_s = d_v1_post[:, col_mask]
                dv2_s = d_v2_post[:, col_mask]
                yd_v2_s = yt_sub - f_v2_33k[:, col_mask]

                for pi in range(n_pat):
                    mi = m_sub[pi] & np.isfinite(yt_sub[pi])
                    if int(mi.sum()) >= 20:
                        yv = yd_true_sub[pi, mi]
                        p1v = dv1_s[pi, mi]
                        yv2 = yd_v2_s[pi, mi]
                        p2v = dv2_s[pi, mi]
                        p_v1_r[pi] = float(np.corrcoef(yv, p1v)[0, 1]) if np.std(p1v) > 1e-8 else 0.0
                        p_v2_r[pi] = float(np.corrcoef(yv2, p2v)[0, 1]) if np.std(p2v) > 1e-8 else 0.0
                        den_c = math.sqrt(float(np.dot(yv2, yv2) * np.dot(p2v, p2v)))
                        p_v2_cos[pi] = float(np.dot(yv2, p2v) / den_c) if den_c > 1e-12 else 0.0

                min_o_sent = min(20, max(6, n_pat // 2))
                rf_s = _per_site_pcc_vec(yt_sub, f0_sub, min_obs=min_o_sent)
                r1_s = _per_site_pcc_vec(yt_sub, v1_sub, min_obs=min_o_sent)
                r2_s = _per_site_pcc_vec(yt_sub, v2_sub, min_obs=min_o_sent)
                bt_st = paired_vec_boot(rf_s, r1_s, r2_s, stat="mean", n_boot=n_boot)
                bt_pr = paired_vec_boot(p_f0_r, p_v1_r, p_v2_r, stat="mean", n_boot=n_boot)

                sent_rows.append({
                    "dataset": dataset_label,
                    "panel_type": panel_type,
                    "k_sentinels": k_i,
                    "eval_scope": scope_tag,
                    "n_patients": n_pat,
                    "n_eval_sites": bt_st["n"],
                    "F0": round(bt_st["f0"], 4) if math.isfinite(bt_st["f0"]) else "NA",
                    "v1": round(bt_st["v1"], 4) if math.isfinite(bt_st["v1"]) else "NA",
                    "v2": round(bt_st["v2"], 4) if math.isfinite(bt_st["v2"]) else "NA",
                    "diff_v2_minus_v1": round(bt_st["d_v1"], 4) if math.isfinite(bt_st["d_v1"]) else "NA",
                    "ci95_v2_minus_v1": fmt_ci(bt_st["d_v1_lo"], bt_st["d_v1_hi"]),
                    "diff_v2_minus_F0": round(bt_st["d_f0"], 4) if math.isfinite(bt_st["d_f0"]) else "NA",
                    "ci95_v2_minus_F0": fmt_ci(bt_st["d_f0_lo"], bt_st["d_f0_hi"]),
                    "r_relative_row_demeaned_v2": round(bt_pr["v2"], 4) if math.isfinite(bt_pr["v2"]) else "NA",
                    "r_uncentered_cosine_v2": round(float(np.nanmean(p_v2_cos)), 4) if np.isfinite(p_v2_cos).any() else "NA",
                    "locked_sentinel_sites": sent_names if k_i > 0 else "none (k=0 zero-shot)",
                })
                if add_to_main:
                    scope_lbl = "Strict Parent-Disjoint" if scope_tag == "Strict_Parent_Disjoint" else "All Non-Sentinel Sites"
                    main_rows.append(make_main_row(
                        section=sec, dataset_or_holdout=dataset_label,
                        benchmark_item=f"Sentinel Assimilation k={k_i} [{scope_lbl}] (Site PCC Total)",
                        metric_type="sentinel_assimilation",
                        n_units=n_pat, n_features=bt_st["n"],
                        f0=bt_st["f0"], v1=bt_st["v1"], v2=bt_st["v2"],
                        v2_minus_v1_lo=bt_st["d_v1_lo"], v2_minus_v1_hi=bt_st["d_v1_hi"],
                        v2_minus_f0_lo=bt_st["d_f0_lo"], v2_minus_f0_hi=bt_st["d_f0_hi"],
                        notes=f"FIT-locked sentinel panel (k={k_i}: {sent_names or 'zero-shot'})",
                    ))

    return {
        "main_rows": main_rows,
        "divergence_rows": div_rows,
        "sentinel_rows": sent_rows,
        "per_cohort_rows": cohort_rows,
    }


@torch.no_grad()
def evaluate_suite2_nat_and_external(
    bundle: Mapping[str, Any],
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
    *,
    eval_nat204: bool = False,
    n_boot: int = N_BOOT_DEFAULT,
    device: Optional[torch.device] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    sec_nat = "2_Holdout2_NAT_and_Paired_TumorMinusNAT"
    sec_ext = "5_External_Clinical_Cohorts"
    ws = proj.ws
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mpp_path = ws / "experiments/bulk/measured_parent_benchmark_20261125/code/mpp_bench.py"
    mpp = G4._load_mod("_mpp_final", mpp_path)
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
    with open(mpp.INDEX, "r", encoding="utf-8") as fh_idx:
        idx_map = {r["cohort_id"]: r for r in csv.DictReader(fh_idx, delimiter="\t")}
    man_df = pd.read_csv(G4._atlas_asset_path(ws, "ATLAS_BULK_MANIFEST.tsv"), sep="\t")
    expr_by_cid = dict(zip(man_df["cohort_id"], man_df["expression_path"]))
    nat_deny_path = ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv"
    with nat_deny_path.open("r", encoding="utf-8") as fh_deny:
        deny = {r["path"] for r in csv.DictReader(fh_deny, delimiter="\t")}
    packed_mod = G4._load_mod("_packed_final", G4._atlas_asset_path(ws, "run_atlas_batch_packed.py"))

    tmp_log: Dict[str, Any] = {}
    keys, nat_set, split_studies, bad_val_studies, rowkey = mpp.split_identities(tmp_log, out_dir)
    sealed_val = keys["val"]
    sealed_val_loose = {mpp.loose(k) for k in sealed_val}
    nat204_loose = {mpp.loose(k) for k in nat_set}
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}

    from shared_program.phase24_sc_drug_and_rtk import compute_pure_fit_lineage_ood_gate

    def _load_cohort_slice(cid: str, allowed_donor_fn, tissue_want: str) -> Optional[Dict[str, Any]]:
        if cid not in mpp.COHORTS or cid not in idx_map or cid not in expr_by_cid:
            return None
        study, phos, prot = mpp.COHORTS[cid]
        if phos.startswith("v4"):
            return None
        h5 = idx_map[cid]["h5_path"]
        paths = [h5, str(mpp.PC / prot / "matrices" / f"{prot}.native.h5"), str(mpp.PC / phos / "matrices" / f"{phos}.native.h5"), expr_by_cid[cid]]
        if (not eval_nat204) and (set(paths) & deny):
            return None
        if not all(Path(p).is_file() for p in paths):
            return None
        protman = mpp.read_manifest(prot)
        phosman = mpp.read_manifest(phos)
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
        kept = []
        for i, d, t in resolved:
            t_norm = "normal" if t == "normal" else "tumor"
            if t_norm != tissue_want:
                continue
            if not allowed_donor_fn(d):
                continue
            kept.append((i, d, t_norm))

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
        for i, d, t_norm in kept:
            pr = protmap.get((d, t_norm))
            ph = rowmap.get((d, t_norm))
            if not pr or not ph or d in seen:
                continue
            seen.add(d)
            trip.append((i, d, ph, pr))
        if len(trip) < 3:
            return None

        PRv, ptid, _ = mpp.native_rows(prot, "protein", [x[3][0] for x in trip])
        prot_by_gene = defaultdict(list)
        for j, gname in enumerate(ptid):
            if gname:
                prot_by_gene[gname].append(j)
        flat = sorted({j for x in trip for j in x[2]})
        V, tid, fid = mpp.native_rows(phos, "phosphosite", flat)
        pos = {j: n for n, j in enumerate(flat)}
        with np.errstate(all="ignore"):
            V = np.vstack([np.nanmean(V[[pos[j] for j in x[2]]], 0) for x in trip])
        f2col = agy.map_native_phospho_features(phos_mid.get(phos, ""), fid, tid, osi_map, maps["key_to_col"], maps["gene_site_to_col"])
        Pv, cols = mpp.to_axis(V, f2col, n_axis)

        rna_q_all, tpm_sids, _ = packed_mod.read_tpm_to_frozen_rna(
            Path(expr_by_cid[cid]), proj.vocab, proj.aliases, proj.src_knots, proj.dst_knots
        )
        tpm_pos = {s: idx_s for idx_s, s in enumerate(tpm_sids)}
        keep_t_mask = np.array([sids[x[0]] in tpm_pos for x in trip], dtype=bool)
        if int(keep_t_mask.sum()) < 3:
            return None
        if not keep_t_mask.all():
            trip = [x for x, km in zip(trip, keep_t_mask) if km]
            PRv = PRv[keep_t_mask]
            Pv = Pv[keep_t_mask]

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

        rna_rows = [tpm_pos[sids[x[0]]] for x in trip]
        rna_z = proj.quantile_to_fit_z(rna_q_all[rna_rows], within_cohort_center=False)
        gids = np.full(len(trip), 900, dtype=np.int64)
        pri_ext, dp_ext = proj.build_priors_and_dp(rna_z, gids)

        outs_v2 = [predict_unified_seed(ps, ds, rna_z, pri_ext, dp_ext, f0_33k, gids) for ps in p22_seeds]
        y_v2_33k = np.mean([o["Y"] for o in outs_v2], axis=0).astype(np.float64)
        d_v2_33k = np.mean([o["D"] for o in outs_v2], axis=0).astype(np.float64)
        g_ood = (
            float(compute_pure_fit_lineage_ood_gate(rna_z, gids, bundle["ood_state"], independent_samples=True).mean())
            if bundle.get("ood_state")
            else 1.0
        )

        sel, genes, sc_indices = [], [], []
        for n, ccol in enumerate(cols):
            sk = maps["site_keys"][ccol]
            gname = gene_of_col.get(ccol) or acc2gene.get(sk.split(":")[0], "")
            if sk in pk and sk in scored_lookup and gname in prot_by_gene:
                sel.append((n, pk[sk], ccol))
                genes.append(gname)
                sc_indices.append(scored_lookup[sk])
        if len(sel) < 80:
            return None

        P = Pv[:, [s[0] for s in sel]].astype(np.float64)
        with np.errstate(all="ignore"):
            PRsite = np.column_stack([np.nanmean(PRv[:, prot_by_gene[gname]], 1) for gname in genes]).astype(np.float64)
        V1_tot = pred_v1["v1_0"][:, [s[1] for s in sel]].astype(np.float64)
        F0_mat = pred_v1["F"][:, [s[1] for s in sel]].astype(np.float64)
        sc_arr = np.asarray(sc_indices, dtype=np.int64)
        V2_tot = y_v2_33k[:, sc_arr]
        D_v2 = d_v2_33k[:, sc_arr]
        D_v1 = V1_tot - F0_mat
        site_keys_sel = [maps["site_keys"][s[2]] for s in sel]

        return {
            "cid": cid, "study": study, "donors": [x[1] for x in trip], "site_keys": site_keys_sel,
            "P": P, "PR": PRsite, "F0": F0_mat, "V1": V1_tot, "V2": V2_tot, "D_v1": D_v1, "D_v2": D_v2, "ood_gate": g_ood,
        }

    main_rows: List[Dict[str, Any]] = []
    cohort_rows: List[Dict[str, Any]] = []

    def _is_non_heldout_donor(d: str) -> bool:
        return (d not in sealed_val) and (d not in nat_set) and (mpp.loose(d) not in sealed_val_loose) and (mpp.loose(d) not in nat204_loose)

    def _is_nat204_donor(d: str) -> bool:
        return (d in nat_set) or (mpp.loose(d) in nat204_loose)

    nat_label = "CPTAC_NAT_204 [HELDOUT_FINAL]" if eval_nat204 else "Unseen_NAT_non204 [NAT_204_StandIn]"
    nat_cids = (
        [c for c in mpp.COHORTS if c.endswith(".normal")]
        if eval_nat204
        else ["Paired.uterus_dou2020.normal", "Paired.throat_huang2021.normal", "Paired.lung_satpathy2021.normal"]
    )
    nat_donor_fn = _is_nat204_donor if eval_nat204 else _is_non_heldout_donor

    nat_slices = []
    for cid in nat_cids:
        sl = _load_cohort_slice(cid, nat_donor_fn, "normal")
        if sl is not None and len(sl["donors"]) >= 8:
            nat_slices.append(sl)

    def _score_slice_triplet(sl: Mapping[str, Any], suite_name: str, stratum_lbl: str) -> Dict[str, Any]:
        P, PR, F0, V1, V2, Dv1, Dv2 = sl["P"], sl["PR"], sl["F0"], sl["V1"], sl["V2"], sl["D_v1"], sl["D_v2"]
        mok = np.isfinite(P) & np.isfinite(PR) & np.isfinite(V1) & np.isfinite(V2)
        kc = mok.sum(0) >= 6
        Pm = np.where(mok[:, kc], P[:, kc], np.nan)
        PRm = np.where(mok[:, kc], PR[:, kc], np.nan)
        F0m = np.where(mok[:, kc], F0[:, kc], np.nan)
        V1m = np.where(mok[:, kc], V1[:, kc], np.nan)
        V2m = np.where(mok[:, kc], V2[:, kc], np.nan)
        Dv1m = np.where(mok[:, kc], Dv1[:, kc], np.nan)
        Dv2m = np.where(mok[:, kc], Dv2[:, kc], np.nan)
        Df0m = np.where(mok[:, kc], 0.0, np.nan)

        with np.errstate(all="ignore"):
            cP = Pm - np.nanmean(Pm, axis=0, keepdims=True)
            cPR = PRm - np.nanmean(PRm, axis=0, keepdims=True)
        Rm = cP - cPR

        tot_draws = gpu_sample_paired_site_pcc_boot(Pm, {"f0": F0m, "v1": V1m, "v2": V2m}, min_obs=6, agg="median", zero_baseline_keys=(), n_boot=n_boot, device=dev)
        sto_draws = gpu_sample_paired_site_pcc_boot(Rm, {"f0": Df0m, "v1": Dv1m, "v2": Dv2m}, min_obs=6, agg="median", n_boot=n_boot, device=dev)

        u_f0 = _uncentered_4vecs(Pm, F0m, mok[:, kc])["patient_pearson"]
        u_v1 = _uncentered_4vecs(Pm, V1m, mok[:, kc])["patient_pearson"]
        u_v2 = _uncentered_4vecs(Pm, V2m, mok[:, kc])["patient_pearson"]
        bt_samp = paired_vec_boot(u_f0, u_v1, u_v2, stat="median", n_boot=n_boot)

        st_tot = summarize_boot_draws_triplet(tot_draws["f0"], tot_draws["v1"], tot_draws["v2"])
        st_sto = summarize_boot_draws_triplet(sto_draws["f0"], sto_draws["v1"], sto_draws["v2"])
        cohort_rows.append({
            "suite": suite_name, "stratum": stratum_lbl, "cohort_or_item": sl["study"],
            "sub_metric": "Total_Site_PCC_Median", "n_units": len(Pm), "n_features": int(kc.sum()),
            "ood_gate": round(float(sl["ood_gate"]), 4),
            "F0": round(st_tot["f0"], 4), "v1": round(st_tot["v1"], 4), "v2": round(st_tot["v2"], 4),
            "diff_v2_minus_v1": round(st_tot["d_v1"], 4), "ci95_v2_minus_v1": fmt_ci(st_tot["d_v1_lo"], st_tot["d_v1_hi"]),
            "diff_v2_minus_F0": round(st_tot["d_f0"], 4), "ci95_v2_minus_F0": fmt_ci(st_tot["d_f0_lo"], st_tot["d_f0_hi"]),
            "extra_info": f"stoich_r: v2={st_sto['v2']:.4f} vs v1={st_sto['v1']:.4f}; sample_r: v2={bt_samp['v2']:.4f}",
        })
        return {"tot": tot_draws, "sto": sto_draws, "samp_vecs": (u_f0, u_v1, u_v2), "n_samples": len(Pm), "n_sites": int(kc.sum())}

    if nat_slices:
        nat_res = [_score_slice_triplet(s, "Suite2_NAT_Normal", nat_label) for s in nat_slices]
        tot_f0_d = np.median(np.stack([r["tot"]["f0"] for r in nat_res], axis=0), axis=0)
        tot_v1_d = np.median(np.stack([r["tot"]["v1"] for r in nat_res], axis=0), axis=0)
        tot_v2_d = np.median(np.stack([r["tot"]["v2"] for r in nat_res], axis=0), axis=0)
        st_nt = summarize_boot_draws_triplet(tot_f0_d, tot_v1_d, tot_v2_d)

        sto_f0_d = np.median(np.stack([r["sto"]["f0"] for r in nat_res], axis=0), axis=0)
        sto_v1_d = np.median(np.stack([r["sto"]["v1"] for r in nat_res], axis=0), axis=0)
        sto_v2_d = np.median(np.stack([r["sto"]["v2"] for r in nat_res], axis=0), axis=0)
        st_ns = summarize_boot_draws_triplet(sto_f0_d, sto_v1_d, sto_v2_d)

        sf0 = np.concatenate([r["samp_vecs"][0] for r in nat_res])
        sv1 = np.concatenate([r["samp_vecs"][1] for r in nat_res])
        sv2 = np.concatenate([r["samp_vecs"][2] for r in nat_res])
        bt_nsamp = paired_vec_boot(sf0, sv1, sv2, stat="median", n_boot=n_boot)

        n_nat_tot = sum(r["n_samples"] for r in nat_res)
        med_nat_sites = int(np.median([r["n_sites"] for r in nat_res]))
        main_rows.extend([
            make_main_row(
                section=sec_nat, dataset_or_holdout=nat_label,
                benchmark_item="NAT Site PCC Total",
                metric_type="total_prediction", n_units=n_nat_tot, n_features=med_nat_sites,
                f0=st_nt["f0"], v1=st_nt["v1"], v2=st_nt["v2"],
                v2_minus_v1_lo=st_nt["d_v1_lo"], v2_minus_v1_hi=st_nt["d_v1_hi"],
                v2_minus_f0_lo=st_nt["d_f0_lo"], v2_minus_f0_hi=st_nt["d_f0_hi"],
                notes=f"Median across {len(nat_res)} normal cohorts (2,000 sample-paired bootstrap)",
            ),
            make_main_row(
                section=sec_nat, dataset_or_holdout=nat_label,
                benchmark_item="NAT Sample PCC Median",
                metric_type="total_prediction", n_units=n_nat_tot, n_features=med_nat_sites,
                f0=bt_nsamp["f0"], v1=bt_nsamp["v1"], v2=bt_nsamp["v2"],
                v2_minus_v1_lo=bt_nsamp["d_v1_lo"], v2_minus_v1_hi=bt_nsamp["d_v1_hi"],
                v2_minus_f0_lo=bt_nsamp["d_f0_lo"], v2_minus_f0_hi=bt_nsamp["d_f0_hi"],
                notes="Pooled normal tissue sample-paired bootstrap",
            ),
            make_main_row(
                section=sec_nat, dataset_or_holdout=nat_label,
                benchmark_item="NAT Stoichiometry R = Y - P_meas",
                metric_type="dynamic_without_F", n_units=n_nat_tot, n_features=med_nat_sites,
                f0=st_ns["f0"], v1=st_ns["v1"], v2=st_ns["v2"],
                v2_minus_v1_lo=st_ns["d_v1_lo"], v2_minus_v1_hi=st_ns["d_v1_hi"],
                v2_minus_f0_lo=st_ns["d_f0_lo"], v2_minus_f0_hi=st_ns["d_f0_hi"],
                notes="Measured parent-protein-subtracted stoichiometry residual",
            ),
        ])

    tn_studies = (
        ["uterus_dou2020", "pancreas_cao2021", "throat_huang2021", "kidney_clark2019", "lung_satpathy2021", "lung_gilette2020"]
        if eval_nat204
        else ["throat_huang2021", "lung_satpathy2021", "wilms_2025", "multifocal_hcc_2025", "uterus_dou2020"]
    )

    def _eval_paired_tumor_minus_nat(pair_mode_lbl: str, tumor_donor_fn, normal_donor_fn, add_main: bool) -> None:
        pat_f0_r, pat_v1_r, pat_v2_r = [], [], []
        pat_f0_dir, pat_v1_dir, pat_v2_dir = [], [], []
        pat_f0_dir_reg, pat_v1_dir_reg, pat_v2_dir_reg = [], [], []
        site_draws_per_st = []
        n_pairs_tot = 0
        sites_counts = []

        for bst in tn_studies:
            if (not eval_nat204) and (bst in bad_val_studies):
                continue
            sl_t = _load_cohort_slice(f"Paired.{bst}.tumor", tumor_donor_fn, "tumor")
            sl_n = _load_cohort_slice(f"Paired.{bst}.normal", normal_donor_fn, "normal")
            if sl_t is None or sl_n is None:
                continue
            common_donors = sorted(set(sl_t["donors"]) & set(sl_n["donors"]))
            if len(common_donors) < 6:
                continue
            dt_pos = {d: i for i, d in enumerate(sl_t["donors"])}
            dn_pos = {d: i for i, d in enumerate(sl_n["donors"])}
            sk_t = {k: i for i, k in enumerate(sl_t["site_keys"])}
            sk_n = {k: i for i, k in enumerate(sl_n["site_keys"])}
            common_sk = [k for k in sl_t["site_keys"] if k in sk_n]
            if len(common_sk) < 80:
                continue

            rt = [dt_pos[d] for d in common_donors]
            rn = [dn_pos[d] for d in common_donors]
            ct = [sk_t[k] for k in common_sk]
            cn = [sk_n[k] for k in common_sk]

            dY_true = sl_t["P"][np.ix_(rt, ct)] - sl_n["P"][np.ix_(rn, cn)]
            dY_f0 = sl_t["F0"][np.ix_(rt, ct)] - sl_n["F0"][np.ix_(rn, cn)]
            dY_v1 = sl_t["V1"][np.ix_(rt, ct)] - sl_n["V1"][np.ix_(rn, cn)]
            dY_v2 = sl_t["V2"][np.ix_(rt, ct)] - sl_n["V2"][np.ix_(rn, cn)]
            mok = np.isfinite(dY_true) & np.isfinite(dY_f0) & np.isfinite(dY_v1) & np.isfinite(dY_v2)
            kc = mok.sum(0) >= 6
            if int(kc.sum()) < 50:
                continue

            yt_c = np.where(mok[:, kc], dY_true[:, kc], np.nan)
            f0_c = np.where(mok[:, kc], dY_f0[:, kc], np.nan)
            v1_c = np.where(mok[:, kc], dY_v1[:, kc], np.nan)
            v2_c = np.where(mok[:, kc], dY_v2[:, kc], np.nan)

            s_draws = gpu_sample_paired_site_pcc_boot(yt_c, {"f0": f0_c, "v1": v1_c, "v2": v2_c}, min_obs=6, agg="median", zero_baseline_keys=(), n_boot=n_boot, device=dev)
            site_draws_per_st.append(s_draws)
            st_sub = summarize_boot_draws_triplet(s_draws["f0"], s_draws["v1"], s_draws["v2"])
            n_pairs_tot += len(common_donors)
            sites_counts.append(int(kc.sum()))

            for pi in range(len(common_donors)):
                mi = mok[pi, kc] & (np.abs(yt_c[pi]) > 1e-6)
                if int(mi.sum()) >= 20:
                    yv, fv, v1v, v2v = yt_c[pi, mi], f0_c[pi, mi], v1_c[pi, mi], v2_c[pi, mi]
                    pat_f0_r.append(float(np.corrcoef(yv, fv)[0, 1]) if np.std(fv) > 1e-8 else 0.0)
                    pat_v1_r.append(float(np.corrcoef(yv, v1v)[0, 1]) if np.std(v1v) > 1e-8 else 0.0)
                    pat_v2_r.append(float(np.corrcoef(yv, v2v)[0, 1]) if np.std(v2v) > 1e-8 else 0.0)
                    pat_f0_dir.append(float(np.mean(np.sign(fv) == np.sign(yv))))
                    pat_v1_dir.append(float(np.mean(np.sign(v1v) == np.sign(yv))))
                    pat_v2_dir.append(float(np.mean(np.sign(v2v) == np.sign(yv))))
                    reg_m = np.abs(yv) >= 0.5
                    if int(reg_m.sum()) >= 10:
                        pat_f0_dir_reg.append(float(np.mean(np.sign(fv[reg_m]) == np.sign(yv[reg_m]))))
                        pat_v1_dir_reg.append(float(np.mean(np.sign(v1v[reg_m]) == np.sign(yv[reg_m]))))
                        pat_v2_dir_reg.append(float(np.mean(np.sign(v2v[reg_m]) == np.sign(yv[reg_m]))))

            cohort_rows.append({
                "suite": "Suite2_Paired_Tumor_minus_NAT", "stratum": pair_mode_lbl, "cohort_or_item": bst,
                "sub_metric": "Tumor_minus_NAT_Site_PCC_Median", "n_units": len(common_donors), "n_features": int(kc.sum()),
                "ood_gate": round(float(sl_n["ood_gate"]), 4),
                "F0": round(st_sub["f0"], 4), "v1": round(st_sub["v1"], 4), "v2": round(st_sub["v2"], 4),
                "diff_v2_minus_v1": round(st_sub["d_v1"], 4), "ci95_v2_minus_v1": fmt_ci(st_sub["d_v1_lo"], st_sub["d_v1_hi"]),
                "diff_v2_minus_F0": round(st_sub["d_f0"], 4), "ci95_v2_minus_F0": fmt_ci(st_sub["d_f0_lo"], st_sub["d_f0_hi"]),
                "extra_info": "Same-patient paired Tumor - NAT differential phosphorylation",
            })

        if site_draws_per_st and add_main:
            sf0_d = np.median(np.stack([d["f0"] for d in site_draws_per_st], axis=0), axis=0)
            sv1_d = np.median(np.stack([d["v1"] for d in site_draws_per_st], axis=0), axis=0)
            sv2_d = np.median(np.stack([d["v2"] for d in site_draws_per_st], axis=0), axis=0)
            st_site = summarize_boot_draws_triplet(sf0_d, sv1_d, sv2_d)
            bt_pat = paired_vec_boot(np.asarray(pat_f0_r), np.asarray(pat_v1_r), np.asarray(pat_v2_r), stat="median", n_boot=n_boot)
            bt_dir = paired_vec_boot(np.asarray(pat_f0_dir), np.asarray(pat_v1_dir), np.asarray(pat_v2_dir), stat="mean", n_boot=n_boot)
            bt_dreg = paired_vec_boot(np.asarray(pat_f0_dir_reg), np.asarray(pat_v1_dir_reg), np.asarray(pat_v2_dir_reg), stat="mean", n_boot=n_boot)
            med_s = int(np.median(sites_counts))
            main_rows.extend([
                make_main_row(
                    section=sec_nat, dataset_or_holdout=pair_mode_lbl,
                    benchmark_item="Tumor - NAT per-site (Site PCC)",
                    metric_type="paired_tumor_minus_nat", n_units=n_pairs_tot, n_features=med_s,
                    f0=st_site["f0"], v1=st_site["v1"], v2=st_site["v2"],
                    v2_minus_v1_lo=st_site["d_v1_lo"], v2_minus_v1_hi=st_site["d_v1_hi"],
                    v2_minus_f0_lo=st_site["d_f0_lo"], v2_minus_f0_hi=st_site["d_f0_hi"],
                    notes=f"Across {len(site_draws_per_st)} paired cohorts (2,000 patient-pair bootstrap)",
                ),
                make_main_row(
                    section=sec_nat, dataset_or_holdout=pair_mode_lbl,
                    benchmark_item="Tumor - NAT per-patient (Patient PCC)",
                    metric_type="paired_tumor_minus_nat", n_units=bt_pat["n"], n_features=med_s,
                    f0=bt_pat["f0"], v1=bt_pat["v1"], v2=bt_pat["v2"],
                    v2_minus_v1_lo=bt_pat["d_v1_lo"], v2_minus_v1_hi=bt_pat["d_v1_hi"],
                    v2_minus_f0_lo=bt_pat["d_f0_lo"], v2_minus_f0_hi=bt_pat["d_f0_hi"],
                    notes="Median per-patient correlation of (Y_Tumor - Y_NAT)",
                ),
                make_main_row(
                    section=sec_nat, dataset_or_holdout=pair_mode_lbl,
                    benchmark_item="Tumor - NAT Regulated-Site Direction Accuracy (|dY|>=0.5)",
                    metric_type="paired_tumor_minus_nat", n_units=bt_dreg["n"], n_features=med_s,
                    f0=bt_dreg["f0"], v1=bt_dreg["v1"], v2=bt_dreg["v2"],
                    v2_minus_v1_lo=bt_dreg["d_v1_lo"], v2_minus_v1_hi=bt_dreg["d_v1_hi"],
                    v2_minus_f0_lo=bt_dreg["d_f0_lo"], v2_minus_f0_hi=bt_dreg["d_f0_hi"],
                    notes=f"All-sites sign accuracy: F0={bt_dir['f0']:.4f}, v1={bt_dir['v1']:.4f}, v2={bt_dir['v2']:.4f}",
                ),
            ])

    if eval_nat204:
        _eval_paired_tumor_minus_nat("CPTAC_Paired_TumorMinusNAT_NAT204 [HELDOUT_FINAL]", lambda d: True, _is_nat204_donor, True)
    else:
        _eval_paired_tumor_minus_nat(
            "Unseen_Paired_TumorMinusNAT_OutOfFIT [StandIn]",
            lambda d: _is_non_heldout_donor(d) and (d not in keys["fit"]),
            _is_non_heldout_donor, True,
        )
        _eval_paired_tumor_minus_nat("Unseen_Paired_TumorMinusNAT_AllNon204", _is_non_heldout_donor, _is_non_heldout_donor, False)

    ext_cids = [
        "Paired.breast_apollo_2025_rna_protein_phospho_raw_unimputed.tumor",
        "Paired.pediatric_brain_pilot.tumor",
    ]
    ext_slices = []
    for cid in ext_cids:
        sl = _load_cohort_slice(cid, _is_non_heldout_donor, "tumor")
        if sl is not None:
            ext_slices.append((sl, _score_slice_triplet(sl, "Suite5_External_Clinical", "Unseen_External_Study")))

    for sub_lbl, filt_fn, note_e in (
        ("Unseen_External_AdultOnly", lambda s: "pediatric_brain" not in s["study"], "Primary adult solid-tumor external domain"),
        ("Unseen_External_All", lambda s: True, "Includes pediatric_brain_pilot cross-lineage OOD cohort"),
    ):
        chosen = [(s, r) for s, r in ext_slices if filt_fn(s)]
        if not chosen:
            continue
        tf0 = np.median(np.stack([r["tot"]["f0"] for _, r in chosen], axis=0), axis=0)
        tv1 = np.median(np.stack([r["tot"]["v1"] for _, r in chosen], axis=0), axis=0)
        tv2 = np.median(np.stack([r["tot"]["v2"] for _, r in chosen], axis=0), axis=0)
        st_e = summarize_boot_draws_triplet(tf0, tv1, tv2)

        sf0 = np.median(np.stack([r["sto"]["f0"] for _, r in chosen], axis=0), axis=0)
        sv1 = np.median(np.stack([r["sto"]["v1"] for _, r in chosen], axis=0), axis=0)
        sv2 = np.median(np.stack([r["sto"]["v2"] for _, r in chosen], axis=0), axis=0)
        st_es = summarize_boot_draws_triplet(sf0, sv1, sv2)

        n_u = sum(r["n_samples"] for _, r in chosen)
        n_f = int(np.median([r["n_sites"] for _, r in chosen]))
        main_rows.append(make_main_row(
            section=sec_ext, dataset_or_holdout=sub_lbl,
            benchmark_item="External Cohort per-site (External Site PCC Total)",
            metric_type="total_prediction", n_units=n_u, n_features=n_f,
            f0=st_e["f0"], v1=st_e["v1"], v2=st_e["v2"],
            v2_minus_v1_lo=st_e["d_v1_lo"], v2_minus_v1_hi=st_e["d_v1_hi"],
            v2_minus_f0_lo=st_e["d_f0_lo"], v2_minus_f0_hi=st_e["d_f0_hi"],
            notes=f"{note_e}; stoich_r: v2={st_es['v2']:.4f} vs v1={st_es['v1']:.4f}",
        ))

    ext_rna_p = ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_RNA.npz"
    ext_f0_p = ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_F0_ALIGNED.npz"
    v1_106_p = ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/v1_pred/V1_0_PREDICTIONS.npz"
    rna_prep_p = ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/rna_preprocessing.npz"
    split_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/splits/external_247_106.npz"
    targ_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_target.npy"
    samp_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_samples.tsv"
    sites_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/sites.tsv"
    st_p = ws / "reference_atlas-main/SCP2000_MAIN/releases/scp2000_main_m22_uniprot_20260928/site_table.tsv"
    if all(p.is_file() for p in (ext_rna_p, ext_f0_p, v1_106_p, rna_prep_p, split_p, targ_p, samp_p, sites_p, st_p)):
        with np.load(rna_prep_p, allow_pickle=False) as zp:
            mean_r, scale_r = zp["mean"].astype(np.float32), zp["scale"].astype(np.float32)
        with np.load(ext_rna_p, allow_pickle=False) as r_z_in:
            r_raw = r_z_in["rna"].astype(np.float32)
            studies_353 = r_z_in["study"].astype(str)
        X_raw = np.where(np.isfinite(r_raw), r_raw, mean_r[None, :])
        Z_353 = ((X_raw - mean_r[None, :]) / scale_r[None, :]).astype(np.float32)
        st_gid_map = {s: 910 + i for i, s in enumerate(sorted(np.unique(studies_353).tolist()))}
        gids_353 = np.array([st_gid_map[s] for s in studies_353], dtype=np.int64)
        with np.load(ext_f0_p, allow_pickle=False) as f0_npz:
            f0_353 = f0_npz["F0"].astype(np.float32)
            v2_keys = f0_npz["site_keys"].astype(str)

        pri_353, dp_353 = proj.build_priors_and_dp(Z_353, gids_353)
        outs_353 = [predict_unified_seed(ps, ds, Z_353, pri_353, dp_353, f0_353, gids_353) for ps in p22_seeds]
        y_v2_353 = np.mean([o["Y"] for o in outs_353], axis=0).astype(np.float32)

        with np.load(v1_106_p, allow_pickle=False) as v1_npz:
            v1_keys_106 = v1_npz["site_keys"].astype(str)
            v1_pk = "v1_0" if "v1_0" in v1_npz.files else ("prediction" if "prediction" in v1_npz.files else "t2")
            v1_353 = v1_npz[v1_pk].astype(np.float32)

        panel_sites = pd.read_csv(sites_p, sep="\t")["site"].astype(str).to_numpy()
        panel_studies = pd.read_csv(samp_p, sep="\t")["study"].astype(str).to_numpy()
        panel_target = np.array(np.load(targ_p, mmap_mode="r"), dtype=np.float32)
        with np.load(split_p, allow_pickle=False) as sp_npz:
            test_idx = sp_npz["test"]

        st_df = pd.read_csv(st_p, sep="\t", keep_default_na=False)
        aliases: Dict[str, set] = {}
        for row in st_df.itertuples():
            uk = str(row.uniprot_key)
            for a in set(str(row.served_labels).split(";") + [str(row.site)]):
                if a:
                    aliases.setdefault(a, set()).add(uk)

        def _map_106(pred_m: np.ndarray, m_keys: np.ndarray) -> np.ndarray:
            kpos = {str(k): i for i, k in enumerate(m_keys)}
            kset = set(kpos.keys())
            out_m = np.full((len(panel_studies), len(panel_sites)), np.nan, dtype=np.float32)
            for j, s in enumerate(panel_sites):
                m = {s} if s in kset else (aliases.get(s, set()) & kset)
                if len(m) == 1:
                    out_m[:, j] = pred_m[:, kpos[next(iter(m))]]
            return out_m

        f0_pan = _map_106(f0_353, v2_keys)[test_idx]
        v1_pan = _map_106(v1_353, v1_keys_106)[test_idx]
        v2_pan = _map_106(y_v2_353, v2_keys)[test_idx]
        yt_106 = panel_target[test_idx]
        st_106 = panel_studies[test_idx]
        eff_c = (np.isfinite(yt_106) & np.isfinite(f0_pan) & np.isfinite(v1_pan) & np.isfinite(v2_pan)).sum(0) >= 10
        d106 = gpu_sample_paired_site_pcc_boot(
            yt_106[:, eff_c],
            {"f0": f0_pan[:, eff_c], "v1": v1_pan[:, eff_c], "v2": v2_pan[:, eff_c]},
            min_obs=10, agg="median", strata=st_106, n_boot=n_boot, device=dev,
        )
        st_106_sum = summarize_boot_draws_triplet(d106["f0"], d106["v1"], d106["v2"])
        main_rows.append(make_main_row(
            section=sec_ext, dataset_or_holdout="External_106_reference_atlas (APOLLO/CHCC/SCLC)",
            benchmark_item="External-106 per-site (Frozen Site PCC Median)",
            metric_type="total_prediction", n_units=len(test_idx), n_features=int(eff_c.sum()),
            f0=st_106_sum["f0"], v1=st_106_sum["v1"], v2=st_106_sum["v2"],
            v2_minus_v1_lo=st_106_sum["d_v1_lo"], v2_minus_v1_hi=st_106_sum["d_v1_hi"],
            v2_minus_f0_lo=st_106_sum["d_f0_lo"], v2_minus_f0_hi=st_106_sum["d_f0_hi"],
            notes="Common mapped physical UniProt sites across F0, v1.0.1, and v2 (stratified 2,000 patient bootstrap)",
        ))

    return {"main_rows": main_rows, "per_cohort_rows": cohort_rows}


@torch.no_grad()
def evaluate_suite3_perturbations(
    bundle: Mapping[str, Any],
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
    *,
    benchmarkin_dir: Optional[Path] = None,
    n_boot: int = N_BOOT_DEFAULT,
) -> Dict[str, List[Dict[str, Any]]]:
    sec = "3_Holdout3_Perturbation_GoldStandard"
    supp_vd_rows: List[Dict[str, Any]] = []
    ws = proj.ws
    from shared_program.phase24_sc_drug_and_rtk import (
        build_official_hgnc_to_enzyme_index,
        encode_universal_signor_drug_vector,
    )
    enzyme_names = list(bundle["enzyme_names_422"])
    enz_idx_map = build_official_hgnc_to_enzyme_index(ws, enzyme_names)
    signor_graph = bundle.get("signor_graph")

    s3_mod = G4._load_mod("_s3_pert", G4._atlas_asset_path(ws, "discovery/step3_paired_multiomics_anchor.py"))
    s4b_mod = G4._load_mod("_s4b_pert", G4._atlas_asset_path(ws, "discovery/step4b_geo_treatment_perturbations.py"))
    s4d_mod = G4._load_mod("_s4d_pert", G4._atlas_asset_path(ws, "discovery/step4d_depmap_drug_sensitivity.py"))
    maps = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)

    kins = sorted([k for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_to_col33 = {k: np.asarray([c for c in maps["kin_edges"][k] if c < 33101], dtype=np.int32) for k in kins}
    kin_idx_map = {k: j for j, k in enumerate(kins)}

    def _to_axis33(mat_sc: np.ndarray) -> np.ndarray:
        out_m = np.zeros((len(mat_sc), 33101), dtype=np.float32)
        out_m[:, axis33_valid_cols] = mat_sc[:, sc_idx_for_valid]
        return out_m

    main_rows: List[Dict[str, Any]] = []
    cohort_rows: List[Dict[str, Any]] = []

    cur = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))

    geo_cache: Dict[str, Any] = {}
    tb_records: List[Dict[str, Any]] = []

    for _, row in cur.iterrows():
        cohort = str(row["cohort"])
        cls = str(row["cls"])
        fam = s4b_mod.PATHWAY_FAMILY.get(cls, "Other")
        if cohort not in geo_cache:
            hp = h5_by_cohort.get(cohort)
            rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort}.h5"
            if not hp or not Path(hp).exists() or not rna_p.exists():
                geo_cache[cohort] = None
            else:
                with h5py.File(hp, "r") as f:
                    sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
                    F_mat = f["F"][:, :33101].astype(np.float32)
                    byp = f["bypass"][:, :33101].astype(np.float32)
                with h5py.File(rna_p, "r") as rf:
                    rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
                    R_mat = rf["rna_reference_quantile"][:].astype(np.float32)
                r_pos = {s: i for i, s in enumerate(rsids)}
                if not all(s in r_pos for s in sids):
                    geo_cache[cohort] = None
                else:
                    rz = proj.quantile_to_fit_z(R_mat[[r_pos[s] for s in sids]], within_cohort_center=False)
                    gids = np.full(len(sids), 960, dtype=np.int64)
                    f0_sc = np.zeros((len(sids), len(ds.scored_site_keys)), dtype=np.float32)
                    f0_sc[:, sc_idx_for_valid] = F_mat[:, axis33_valid_cols]
                    pri_c, dp_c = proj.build_priors_and_dp(rz, gids)
                    outs_s = [predict_unified_seed(ps, ds, rz, pri_c, dp_c, f0_sc, gids) for ps in p22_seeds]
                    geo_cache[cohort] = {
                        "pos": {s: i for i, s in enumerate(sids)},
                        "rz": rz,
                        "gids": gids,
                        "outs_s": outs_s,
                        "d_rna_33": _to_axis33(np.mean([o["D_shared"] for o in outs_s], axis=0)),
                        "kdir_rna": np.mean([o["E"] for o in outs_s], axis=0),
                        "z_f0": s4b_mod.ksea_matrix(F_mat, kin_to_col33, kins),
                        "z_v1": s4b_mod.ksea_matrix(byp, kin_to_col33, kins),
                    }
        gc = geo_cache[cohort]
        if gc is None:
            continue
        ti = [gc["pos"][s.strip()] for s in str(row["treated_ids"]).split(";") if s.strip() in gc["pos"]]
        ci = [gc["pos"][s.strip()] for s in str(row["control_ids"]).split(";") if s.strip() in gc["pos"]]
        t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_map] or [
            k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_map
        ]
        if not ti or not ci or not t_strict:
            continue
        t_enz = [enz_idx_map[k.upper()] for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k.upper() in enz_idx_map]
        if not t_enz:
            t_enz = [enz_idx_map[k.upper()] for k in s4b_mod.TARGETS.get(cls, []) if k.upper() in enz_idx_map]

        t_idx = [kin_idx_map[k] for k in t_strict]
        dz_f0 = gc["z_f0"][ti].mean(0) - gc["z_f0"][ci].mean(0)
        dz_v1 = gc["z_v1"][ti].mean(0) - gc["z_v1"][ci].mean(0)
        pct_f0 = float(np.mean((stats.rankdata(dz_f0) / len(dz_f0))[t_idx])) if np.std(dz_f0) > 1e-8 else 0.50
        pct_v1 = float(np.mean((stats.rankdata(dz_v1) / len(dz_v1))[t_idx]))

        d_rna_diff = gc["d_rna_33"][ti].mean(0) - gc["d_rna_33"][ci].mean(0)
        dz_rna = s4b_mod.ksea_matrix(d_rna_diff[None, :], kin_to_col33, kins)[0]
        pct_v2_rna = float(np.mean((stats.rankdata(dz_rna) / len(dz_rna))[t_idx]))


        drug_nm = str(row["drug"])
        if signor_graph is not None:
            kvec_np = encode_universal_signor_drug_vector(drug_nm, enzyme_names, signor_graph)[0][None, :]
        else:
            kvec_np = encode_drug_target_vector(drug_nm, enzyme_names)[None, :]

        if not t_enz and float(kvec_np.max()) > 0.0:
            t_enz = np.flatnonzero(kvec_np[0] >= float(kvec_np.max()) - 1e-6).tolist()
        de_rna = gc["kdir_rna"][ti].mean(0) - gc["kdir_rna"][ci].mean(0)
        pct_kdir_rna = float(np.mean((stats.rankdata(de_rna) / len(de_rna))[t_enz])) if t_enz else float("nan")
        ldose_np = np.array([[(math.log10(300.0) - 2.0) / 1.5]], dtype=np.float32)
        ltime_np = np.array([[math.log2(3.0)]], dtype=np.float32)

        fwd_sites_l, pair_sites_l = [], []
        de_fwd_l, de_pair_l = [], []
        r_ctl_m = gc["rz"][ci].mean(0, keepdims=True)
        r_trt_m = gc["rz"][ti].mean(0, keepdims=True)

        for si, ps in enumerate(p22_seeds):
            dh: ForwardDrugPerturbationHead = ps["drug_head"]
            dev_i = next(dh.parameters()).device
            os_i = gc["outs_s"][si]
            u_c = torch.from_numpy(os_i["Usteady"][ci].mean(0, keepdims=True)).to(dev_i)
            cl_c = torch.from_numpy(os_i["c_lineage"][ci].mean(0, keepdims=True)).to(dev_i)
            kv_t = torch.from_numpy(kvec_np).to(dev_i)
            ld_t = torch.from_numpy(ldose_np).to(dev_i)
            lt_t = torch.from_numpy(ltime_np).to(dev_i)

            d_fw, du_fw = dh(u_c, cl_c, kv_t, ld_t, ps["base_sb"]["static_sc"], log_time=lt_t, has_post_rna=torch.zeros((1, 1), device=dev_i))
            fwd_sites_l.append(d_fw.cpu().numpy())

            m_i = ps["base_sb"]["model"]
            if m_i.acute_feedback_head is not None:
                dr_t = torch.from_numpy(r_trt_m - r_ctl_m).to(dev_i)
                dz_t = (torch.matmul(dr_t, m_i.acute_feedback_head.w_acute) / m_i.acute_feedback_head.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
            else:
                dz_t = torch.zeros((1, 28), device=dev_i)
            d_pr, du_pr = dh(u_c, cl_c, kv_t, ld_t, ps["base_sb"]["static_sc"], log_time=lt_t, delta_z_acute=dz_t, has_post_rna=torch.ones((1, 1), device=dev_i))
            base_d = os_i["D_shared"][ti].mean(0, keepdims=True) - os_i["D_shared"][ci].mean(0, keepdims=True)
            pair_sites_l.append(base_d + d_pr.cpu().numpy())

            w_eh = ps["enzyme_bypass"]["w_enz_hidden"]
            h_sd_u = np.maximum(ps["proj_state"]["h_sd"][:64], 1e-5)
            de_du_fw = (du_fw.cpu().numpy()[0] / h_sd_u) @ w_eh[:, :64].T
            de_du_pr = (du_pr.cpu().numpy()[0] / h_sd_u) @ w_eh[:, :64].T
            dir_w = dh.direct_kin_suppression_weights.detach().cpu().numpy()
            de_dir = kvec_np[0] * dir_w
            de_fwd_l.append(de_du_fw + de_dir)
            de_pair_l.append((os_i["E"][ti].mean(0) - os_i["E"][ci].mean(0)) + de_du_pr + de_dir)

        dz_fwd = s4b_mod.ksea_matrix(_to_axis33(np.mean(fwd_sites_l, axis=0)), kin_to_col33, kins)[0]
        dz_pair = s4b_mod.ksea_matrix(_to_axis33(np.mean(pair_sites_l, axis=0)), kin_to_col33, kins)[0]
        de_fwd = np.mean(de_fwd_l, axis=0)
        de_pair = np.mean(de_pair_l, axis=0)

        tb_records.append({
            "contrast_id": str(row["contrast_id"]), "cohort": cohort, "drug": drug_nm, "cls": cls, "pathway_family": fam,
            "pct_f0": pct_f0, "down_f0": float(np.mean(dz_f0[t_idx]) < 0.0),
            "pct_v1": pct_v1, "down_v1": float(np.mean(dz_v1[t_idx]) < 0.0),
            "pct_v2_site_rna": pct_v2_rna, "down_v2_site_rna": float(np.mean(dz_rna[t_idx]) < 0.0),
            "pct_v2_site_drug_only": float(np.mean((stats.rankdata(dz_fwd) / len(dz_fwd))[t_idx])),
            "down_v2_site_drug_only": float(np.mean(dz_fwd[t_idx]) < 0.0),
            "pct_v2_site_rna_plus_drug": float(np.mean((stats.rankdata(dz_pair) / len(dz_pair))[t_idx])),
            "down_v2_site_rna_plus_drug": float(np.mean(dz_pair[t_idx]) < 0.0),
            "pct_v2_kdir_rna": pct_kdir_rna,
            "down_v2_kdir_rna": float(np.mean(de_rna[t_enz]) < 0.0) if t_enz else float("nan"),
            "pct_v2_kdir_drug_only": float(np.mean((stats.rankdata(de_fwd) / len(de_fwd))[t_enz])) if t_enz else float("nan"),
            "down_v2_kdir_drug_only": float(np.mean(de_fwd[t_enz]) < 0.0) if t_enz else float("nan"),
            "pct_v2_kdir_rna_plus_drug": float(np.mean((stats.rankdata(de_pair) / len(de_pair))[t_enz])) if t_enz else float("nan"),
            "down_v2_kdir_rna_plus_drug": float(np.mean(de_pair[t_enz]) < 0.0) if t_enz else float("nan"),
        })

    df_tb = pd.DataFrame(tb_records)
    df_tb.to_csv(out_dir / "SUITE3_PERTURBATION_TABLE_B_FULL.tsv", sep="\t", index=False)

    if len(df_tb) >= 5:
        tb_ds_lbl = "Table_B_85_GEO_Inhibitors [PXD015943_StandIn]" if benchmarkin_dir is None else "Table_B_85_GEO_Inhibitors"
        v_f0_p = df_tb["pct_f0"].to_numpy()
        v_v1_p = df_tb["pct_v1"].to_numpy()
        v_f0_d = df_tb["down_f0"].to_numpy()
        v_v1_d = df_tb["down_v1"].to_numpy()

        blind_pert_specs = [
            ("pct_v2_site_rna", "down_v2_site_rna", "Substrate KSEA [RNA-only]"),
            ("pct_v2_kdir_rna", "down_v2_kdir_rna", "422 K_direct [RNA-only]"),
        ]
        virtual_dosing_pert_specs = [
            ("pct_v2_site_drug_only", "down_v2_site_drug_only", "Known-target virtual dosing: Substrate KSEA [drug-only]"),
            ("pct_v2_site_rna_plus_drug", "down_v2_site_rna_plus_drug", "Known-target virtual dosing: Substrate KSEA [RNA+drug]"),
            ("pct_v2_kdir_drug_only", "down_v2_kdir_drug_only", "Known-target virtual dosing: 422 K_direct [drug-only]"),
            ("pct_v2_kdir_rna_plus_drug", "down_v2_kdir_rna_plus_drug", "Known-target virtual dosing: 422 K_direct [RNA+drug]"),
        ]
        for is_supp, spec_list in ((False, blind_pert_specs), (True, virtual_dosing_pert_specs)):
            dest = supp_vd_rows if is_supp else main_rows
            sec_lbl = "Known-target virtual dosing: downstream phosphorylation shift" if is_supp else sec
            for pcol, dcol, plbl in spec_list:
                bt_rk = paired_vec_boot(v_f0_p, v_v1_p, df_tb[pcol].to_numpy(), stat="median", n_boot=n_boot)
                bt_dn = paired_vec_boot(v_f0_d, v_v1_d, df_tb[dcol].to_numpy(), stat="mean", n_boot=n_boot)
                dest.append(make_main_row(
                    section=sec_lbl, dataset_or_holdout=tb_ds_lbl,
                    benchmark_item=f"{plbl} - Target Rank Pct",
                    metric_type="kinase_target_rank", n_units=len(df_tb), n_features=len(kins),
                    f0=bt_rk["f0"], v1=bt_rk["v1"], v2=bt_rk["v2"],
                    v2_minus_v1_lo=bt_rk["d_v1_lo"], v2_minus_v1_hi=bt_rk["d_v1_hi"],
                    v2_minus_f0_lo=bt_rk["d_f0_lo"], v2_minus_f0_hi=bt_rk["d_f0_hi"],
                    notes="Lower pct_rank = better target enrichment (random=0.5000); negative diff = v2 beats baseline",
                ))
                dest.append(make_main_row(
                    section=sec_lbl, dataset_or_holdout=tb_ds_lbl,
                    benchmark_item=f"{plbl} - Downregulation Frac",
                    metric_type="kinase_downreg_frac", n_units=len(df_tb), n_features=len(kins),
                    f0=bt_dn["f0"], v1=bt_dn["v1"], v2=bt_dn["v2"],
                    v2_minus_v1_lo=bt_dn["d_v1_lo"], v2_minus_v1_hi=bt_dn["d_v1_hi"],
                    v2_minus_f0_lo=bt_dn["d_f0_lo"], v2_minus_f0_hi=bt_dn["d_f0_hi"],
                    notes="Fraction of inhibitor contrasts where true target activity shifts < 0",
                ))

        for fam_n, grp in df_tb.groupby("pathway_family"):
            if len(grp) >= 2:
                bt_f = paired_vec_boot(grp["pct_f0"].to_numpy(), grp["pct_v1"].to_numpy(), grp["pct_v2_site_rna"].to_numpy(), stat="median", n_boot=min(n_boot, 500))
                cohort_rows.append({
                    "suite": "Suite3_Perturbations_TableB", "stratum": tb_ds_lbl, "cohort_or_item": str(fam_n),
                    "sub_metric": "Target_Kinase_Rank_Pct_Median (RNA-only)", "n_units": len(grp), "n_features": len(kins), "ood_gate": 1.0,
                    "F0": round(bt_f["f0"], 4), "v1": round(bt_f["v1"], 4), "v2": round(bt_f["v2"], 4),
                    "diff_v2_minus_v1": round(bt_f["d_v1"], 4), "ci95_v2_minus_v1": fmt_ci(bt_f["d_v1_lo"], bt_f["d_v1_hi"]),
                    "diff_v2_minus_F0": round(bt_f["d_f0"], 4), "ci95_v2_minus_F0": fmt_ci(bt_f["d_f0_lo"], bt_f["d_f0_hi"]),
                    "extra_info": f"downreg_frac v2={grp['down_v2_site_rna'].mean():.4f} vs v1={grp['down_v1'].mean():.4f}",
                })

    if benchmarkin_dir is not None and benchmarkin_dir.is_dir():
        axes = json.loads((ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
        akeys, asym = np.asarray(axes["site_keys"], str), np.asarray(axes["parent_symbol"], str)
        gs = np.array([f"{s}_{k.split(':')[1]}" for s, k in zip(asym, akeys)])
        first_g: Dict[str, int] = {}
        for idx_i, g_i in enumerate(gs):
            first_g.setdefault(g_i, idx_i)

        mat = pd.read_csv(benchmarkin_dir / "perturbation_matrix.tsv", sep="\t", index_col=0)
        with (benchmarkin_dir / "perturbation_metadata.tsv").open("r", encoding="utf-8") as fh_meta:
            meta = list(csv.DictReader(fh_meta, delimiter="\t"))
        with (benchmarkin_dir / "curated_prior_edges.tsv").open("r", encoding="utf-8") as fh_prior:
            prior = list(csv.DictReader(fh_prior, delimiter="\t"))
        bid = np.array([i.split("|")[0] for i in mat.index])
        Y_bk = mat.to_numpy(dtype=np.float64)
        exps: Dict[str, Dict[str, Any]] = {}
        for r in meta:
            e = exps.setdefault(r["experiment_id"], {"targets": [], "sign": set(), "dataset": r.get("dataset", ""), "pert": r.get("perturbation", r.get("compound", r.get("drug", "")))})
            e["targets"].append(r["target_kinase"])
            e["sign"].add(int(r["direction"]))
        for e, v in exps.items():
            v["sign"] = next(iter(v["sign"]))
            v["targets"] = sorted(set(v["targets"]))
        ecols = [e for e in mat.columns if e in exps]
        bk_kins = sorted({r["kinase"] for r in prior})
        bk_kix = {k: i for i, k in enumerate(bk_kins)}
        sub_of: Dict[str, set] = {}
        for r in prior:
            sub_of.setdefault(r["site_id"], set()).add(bk_kix[r["kinase"]])
        amem_all = [np.array([j for j, g in enumerate(gs) if k_i in sub_of.get(g, ())], dtype=int) for k_i in range(len(bk_kins))]
        axis_of_b = np.array([first_g.get(g, -1) for g in bid])

        # Compute v1, F0, and v2 SVD bases strictly on FIT_1890 training data (zero VAL 793 reads!).
        sc_to_ax = pd.Index(ds.scored_site_keys).get_indexer(akeys)
        if (sc_to_ax < 0).any():
            n_miss = int((sc_to_ax < 0).sum())
            raise ValueError(f"benchmarKIN axes.json has {n_miss} site_keys missing from ds.scored_site_keys")
        bm_bases_fit = bundle["benchmarkin_fit_bases"]
        b_f0_24 = bm_bases_fit["F0_basis_r24"][sc_to_ax].astype(np.float64)
        if "F0_basis_r64" in bm_bases_fit:
            b_f0_64 = bm_bases_fit["F0_basis_r64"][sc_to_ax].astype(np.float64)
        else:
            f0_fit_ax = ds.fit_F0[:, sc_to_ax].astype(np.float64)
            f0_fit_ax = f0_fit_ax - f0_fit_ax.mean(axis=0, keepdims=True)
            _, _, vt_f0_fit = np.linalg.svd(f0_fit_ax, full_matrices=False)
            b_f0_64 = vt_f0_fit[:64].T.astype(np.float64)

        if "v1_D_basis_r64" in bm_bases_fit:
            b_v1_64 = bm_bases_fit["v1_D_basis_r64"][sc_to_ax].astype(np.float64)
            b_v1_24 = (
                bm_bases_fit["v1_D_basis_r24"][sc_to_ax].astype(np.float64)
                if "v1_D_basis_r24" in bm_bases_fit
                else b_v1_64[:, :24].copy()
            )
        else:
            formal_d = ws / "experiments/bulk/module_function_20261115/site_tower/recheck/v4_cleanold"
            fit_seed_candidates = [
                [formal_d / f"seed_{s}/eval/fit.npy" for s in (1, 2, 3)],
                [formal_d / f"seed_{s}/fit.npy" for s in (1, 2, 3)],
            ]
            v1_fit_paths = next((cand for cand in fit_seed_candidates if all(p_c.is_file() for p_c in cand)), None)
            if v1_fit_paths is not None:
                v1_fit = np.mean([np.load(p_c).astype(np.float64) for p_c in v1_fit_paths], axis=0)
                fit_f_p = ws / "experiments/paper_materials_20261116/baselines_v4split/eval/fit_F.npy"
                f0_fit_ref = (
                    np.load(fit_f_p).astype(np.float64)
                    if fit_f_p.is_file()
                    else ds.fit_F0[:, sc_to_ax].astype(np.float64)
                )
                d_v1_fit = v1_fit - f0_fit_ref
            else:
                # Fallback strictly to FIT_1890 observed dynamic residual (zero VAL 793 exposure)
                d_v1_fit = np.where(ds.fit_mask, ds.fit_ptm - ds.fit_F0, 0.0)[:, sc_to_ax].astype(np.float64)
            d_v1_fit = d_v1_fit - d_v1_fit.mean(axis=0, keepdims=True)
            _, _, vt_v1 = np.linalg.svd(d_v1_fit, full_matrices=False)
            b_v1_24 = vt_v1[:24].T.astype(np.float64)
            b_v1_64 = vt_v1[:64].T.astype(np.float64)

        b_v2_24 = (
            bm_bases_fit["v2_D_basis_r24"][sc_to_ax].astype(np.float64)
            if "v2_D_basis_r24" in bm_bases_fit
            else bm_bases_fit["v2_D_basis_r64"][sc_to_ax, :24].astype(np.float64)
        )
        b_v2_64 = bm_bases_fit["v2_D_basis_r64"][sc_to_ax].astype(np.float64)

        # per-seed latents and projections (same as Table B): fit and project each seed, then average in K_direct space
        l_stat_seeds = [ps["base_sb"]["static_sc"].detach().cpu().numpy()[sc_to_ax].astype(np.float64) for ps in p22_seeds]
        w_enz_seeds = [
            (ps["enzyme_bypass"]["w_enz_hidden"][:, :64] / np.maximum(ps["proj_state"]["h_sd"][:64], 1e-5)[None, :]).astype(np.float64)
            for ps in p22_seeds
        ]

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

        def _fit_tpl(L_m: np.ndarray, y_v: np.ndarray, par_v: np.ndarray) -> np.ndarray:
            _, inv, cnt = np.unique(par_v, return_inverse=True, return_counts=True)
            w = 1.0 / cnt[inv]
            w /= w.sum()
            sc = np.sqrt(w @ (L_m ** 2)).clip(1e-8)
            x = L_m / sc
            return np.linalg.solve(x.T @ (w[:, None] * x) + 0.05 * np.eye(L_m.shape[1]), x.T @ (w * y_v)) / sc

        bk_rows = []
        for e in ecols:
            y = Y_bk[:, mat.columns.get_loc(e)]
            on = np.isfinite(y) & (axis_of_b >= 0)
            pos = axis_of_b[on]
            yv = y[on]
            upos, fix = np.unique(pos, return_index=True)
            pos, yv = upos, yv[fix]
            par = asym[pos]
            if len(np.unique(par)) < 20:
                continue
            folds = np.array([zlib.crc32(p.encode()) % 5 for p in par])
            sgn = int(exps[e]["sign"])

            arm_z: Dict[str, np.ndarray] = {}
            for anm, B_m in (
                ("f0_r24", b_f0_24),
                ("v1_r24", b_v1_24),
                ("v2_r24", b_v2_24),
                ("f0_r64", b_f0_64),
                ("v1_r64", b_v1_64),
                ("v2_r64", b_v2_64),
            ):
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
            z_drug = _zscore_bk(np.mean(d_drug_l, axis=0)) * sgn

            t_bk = [
                bk_kix[t] for t in exps[e]["targets"]
                if t in bk_kix and np.isfinite(arm_z["v1_r24"][bk_kix[t]]) and np.isfinite(arm_z["v1_r64"][bk_kix[t]])
            ]
            t_e4 = [enz_idx_map[t.upper()] for t in exps[e]["targets"] if t.upper() in enz_idx_map]
            if not t_bk:
                continue

            def _scaled_rk_and_hit(vec_aligned: np.ndarray, t_indices: Sequence[int]) -> Tuple[float, float]:
                ok_v = np.isfinite(vec_aligned)
                if not ok_v.any() or not t_indices:
                    return float("nan"), float("nan")
                rk = stats.rankdata(-np.where(ok_v, vec_aligned, -1e9)) / max(int(ok_v.sum()), 1)
                return float(np.mean([rk[j] for j in t_indices if ok_v[j]])), float(np.mean([vec_aligned[j] > 0.0 for j in t_indices if ok_v[j]]))

            rk_f0_24, ht_f0_24 = _scaled_rk_and_hit(arm_z["f0_r24"], t_bk)
            rk_v1_24, ht_v1_24 = _scaled_rk_and_hit(arm_z["v1_r24"], t_bk)
            rk_v2_24, ht_v2_24 = _scaled_rk_and_hit(arm_z["v2_r24"], t_bk)
            rk_f0_64, ht_f0_64 = _scaled_rk_and_hit(arm_z["f0_r64"], t_bk)
            rk_v1_64, ht_v1_64 = _scaled_rk_and_hit(arm_z["v1_r64"], t_bk)
            rk_v2_64, ht_v2_64 = _scaled_rk_and_hit(arm_z["v2_r64"], t_bk)
            rk_e4, ht_e4 = _scaled_rk_and_hit(dk_direct, t_e4) if t_e4 else (float("nan"), float("nan"))
            rk_dr, ht_dr = _scaled_rk_and_hit(z_drug, t_bk)
            bk_rows.append({
                "experiment_id": e, "dataset": exps[e]["dataset"], "targets": ";".join(exps[e]["targets"]),
                "rk_f0_24": rk_f0_24, "hit_f0_24": ht_f0_24,
                "rk_v1_24": rk_v1_24, "hit_v1_24": ht_v1_24,
                "rk_v2_24": rk_v2_24, "hit_v2_24": ht_v2_24,
                "rk_f0_64": rk_f0_64, "hit_f0_64": ht_f0_64,
                "rk_v1_64": rk_v1_64, "hit_v1_64": ht_v1_64,
                "rk_v2_64": rk_v2_64, "hit_v2_64": ht_v2_64,
                "rk_f0": rk_f0_64, "hit_f0": ht_f0_64,
                "rk_v1": rk_v1_64, "hit_v1": ht_v1_64,
                "rk_v2_site": rk_v2_64, "hit_v2_site": ht_v2_64,
                "rk_v2_kdir": rk_e4, "hit_v2_kdir": ht_e4,
                "rk_v2_drug": rk_dr, "hit_v2_drug": ht_dr,
            })

        df_bk = pd.DataFrame(bk_rows)
        df_bk.to_csv(out_dir / "SUITE3_PXD015943_BENCHMARKIN_FULL.tsv", sep="\t", index=False)
        if len(df_bk) >= 5:
            for f0_r, v1_r, rcol, f0_h, v1_h, hcol, blbl, is_supp_bk in (
                ("rk_f0_24", "rk_v1_24", "rk_v2_24", "hit_f0_24", "hit_v1_24", "hit_v2_24", "benchmarKIN Substrate KSEA (24-D vs 24-D, FIT_1890) [RNA-only]", False),
                ("rk_f0_64", "rk_v1_64", "rk_v2_64", "hit_f0_64", "hit_v1_64", "hit_v2_64", "benchmarKIN Substrate KSEA (64-D vs 64-D, FIT_1890) [RNA-only]", False),
                ("rk_f0_64", "rk_v1_64", "rk_v2_kdir", "hit_f0_64", "hit_v1_64", "hit_v2_kdir", "benchmarKIN 422 K_direct [RNA-only]", False),
                ("rk_f0_64", "rk_v1_64", "rk_v2_drug", "hit_f0_64", "hit_v1_64", "hit_v2_drug", "Known-target virtual dosing: benchmarKIN [drug-only]", True),
            ):
                bt_r = paired_vec_boot(df_bk[f0_r].to_numpy(), df_bk[v1_r].to_numpy(), df_bk[rcol].to_numpy(), stat="median", n_boot=n_boot)
                bt_h = paired_vec_boot(df_bk[f0_h].to_numpy(), df_bk[v1_h].to_numpy(), df_bk[hcol].to_numpy(), stat="mean", n_boot=n_boot)
                dest_bk = supp_vd_rows if is_supp_bk else main_rows
                sec_bk = "Known-target virtual dosing: downstream phosphorylation shift" if is_supp_bk else sec
                note_bk = (
                    "Known-target virtual dosing forward prediction scored on curated kinase substrates"
                    if is_supp_bk else "5-fold parent-grouped ridge (0.05) on symmetric equal-dimension FIT_1890 dynamic site basis (0 VAL 793 bytes)"
                )
                dest_bk.append(make_main_row(
                    section=sec_bk, dataset_or_holdout="PRIDE.PXD015943_benchmarKIN [HELDOUT_FINAL]",
                    benchmark_item=f"{blbl} - Target Rank Pct",
                    metric_type="kinase_target_rank", n_units=bt_r["n"], n_features=len(bk_kins),
                    f0=bt_r["f0"], v1=bt_r["v1"], v2=bt_r["v2"],
                    v2_minus_v1_lo=bt_r["d_v1_lo"], v2_minus_v1_hi=bt_r["d_v1_hi"],
                    v2_minus_f0_lo=bt_r["d_f0_lo"], v2_minus_f0_hi=bt_r["d_f0_hi"],
                    notes=note_bk,
                ))
                dest_bk.append(make_main_row(
                    section=sec_bk, dataset_or_holdout="PRIDE.PXD015943_benchmarKIN [HELDOUT_FINAL]",
                    benchmark_item=f"{blbl} - Downregulation Frac",
                    metric_type="kinase_downreg_frac", n_units=bt_h["n"], n_features=len(bk_kins),
                    f0=bt_h["f0"], v1=bt_h["v1"], v2=bt_h["v2"],
                    v2_minus_v1_lo=bt_h["d_v1_lo"], v2_minus_v1_hi=bt_h["d_v1_hi"],
                    v2_minus_f0_lo=bt_h["d_f0_lo"], v2_minus_f0_hi=bt_h["d_f0_hi"],
                    notes="Sign-aligned perturbed target kinase hit fraction",
                ))
    if supp_vd_rows:
        pd.DataFrame(supp_vd_rows).to_csv(out_dir / "SUPP_KNOWN_TARGET_VIRTUAL_DOSING_DOWNSTREAM_PHOSPHO.tsv", sep="\t", index=False)

    return {"main_rows": main_rows, "per_cohort_rows": cohort_rows, "supp_vd_rows": supp_vd_rows}


@torch.no_grad()
def evaluate_suite4_spatial_and_singlecell(
    bundle: Mapping[str, Any],
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
    *,
    spatial_endo_dir: Optional[Path] = None,
    n_boot: int = N_BOOT_DEFAULT,
) -> Dict[str, List[Dict[str, Any]]]:
    sec = "4_Holdout4_Spatial_Microregion_CrossScale"
    ws = proj.ws
    main_rows: List[Dict[str, Any]] = []
    cohort_rows: List[Dict[str, Any]] = []

    sp_candidates: List[Path] = []
    sp_env_dir = os.environ.get("SCP2000_SPATIAL_EVAL_MODULES_DIR", "").strip()
    if sp_env_dir:
        sp_env_p = Path(sp_env_dir)
        sp_candidates.extend([sp_env_p, sp_env_p / "code", sp_env_p / "analysis"])
    sp_candidates.extend([
        ws / "spatial_phospho/code",
        ws / "spatial_phospho/analysis",
        ws / "03_code/pipeline/e4/spatial_phospho/code",
        ws / "03_code/pipeline/e4/spatial_phospho/analysis",
    ])
    for cand_dir in reversed(sp_candidates):
        if cand_dir.is_dir():
            cand_s = str(cand_dir)
            if cand_s not in sys.path:
                sys.path.insert(0, cand_s)

    try:
        import reproduce_release as release
        import calibrate_spatial_activity as cal
        from aoi_composition_pair_inputs_v9 import classify_segment_v9
        from epitope_observations import EpitopePanel
    except ImportError as exc:
        raise RuntimeError(
            "Tier-2 controlled raw spatial AOI evaluation modules require SCP2000_SPATIAL_EVAL_MODULES_DIR; "
            "for Tier-1 verification use the shipped summary tables in PANELS.tsv."
        ) from exc

    stat_npz_p = G4.resolve_intermediates_path(
        ws,
        "preparation/45128484768_1/prepare-static/static_inputs.npz",
        default_base="experiments/bulk/human_shared_program_20261123/intermediates",
    )
    with np.load(stat_npz_p, allow_pickle=False) as stat_npz:
        cat_keys = stat_npz["site_keys"].astype(str)
    cat_lookup = {str(k): i for i, k in enumerate(cat_keys)}
    scored_lookup_sp = {str(k): i for i, k in enumerate(ds.scored_site_keys)}
    fit_rna_q = (ds.fit_rna.astype(np.float32) * proj.c_scale[None, :] + proj.c_mean[None, :]).astype(np.float32)
    fit_cov_mask = ((fit_rna_q > 0.05).mean(axis=0) >= 0.10) & (proj.c_scale >= 0.25)
    q_probs_sp = np.linspace(0.0, 1.0, 1001, dtype=np.float64)

    def _build_balanced_compartment_weights(
        compartments: Sequence[str],
        sample_ids_arr: Sequence[str],
    ) -> np.ndarray:
        """Equal total weight across present compartments (`0.5 Tumor + 0.5 Immune`) for probe-offset centering."""
        n_r = len(sample_ids_arr)
        if n_r == 0:
            return np.ones((0,), dtype=np.float32)
        buckets: Dict[str, List[int]] = defaultdict(list)
        for i, (cp, sid) in enumerate(zip(compartments, sample_ids_arr)):
            cls = classify_segment_v9(cp, sid)
            b_k = "TUMOUR" if cls == "TUMOUR" else ("IMMUNE" if cls in ("IMMUNE", "TME") else "OTHER")
            buckets[b_k].append(i)
        w = np.zeros((n_r,), dtype=np.float32)
        n_b = max(len(buckets), 1)
        for idxs in buckets.values():
            w[np.asarray(idxs, dtype=np.int64)] = 1.0 / (float(n_b) * float(len(idxs)))
        return (w / max(float(w.sum()), 1e-8)).astype(np.float32)

    def _adapt_geomx_wta_to_fit_z(
        X_raw_or_log2: np.ndarray,
        gene_names: Sequence[str],
        is_counts: bool,
        w_bal: np.ndarray,
    ) -> np.ndarray:
        """Zero-label cross-platform GeoMx WTA probe-background, probe-GC% offset & scale adaptation onto frozen FIT."""
        X_arr = np.asarray(X_raw_or_log2, dtype=np.float64)
        obs_m = np.isfinite(X_arr)
        if is_counts:
            pos_cnt = np.where(obs_m, np.maximum(X_arr, 0.0), 0.0)
            lib_tot = np.maximum(pos_cnt.sum(axis=1, keepdims=True), 1.0)
            X_log2 = np.where(obs_m, np.log2(pos_cnt / lib_tot * 1e6 + 1.0), np.nan)
        else:
            X_log2 = np.where(obs_m, X_arr, np.nan)

        gene_cols: Dict[int, List[int]] = {}
        for i, sym in enumerate(gene_names):
            j = proj.gene_lookup.get(proj.aliases.get(str(sym).strip().upper(), ""))
            if j is not None:
                gene_cols.setdefault(j, []).append(i)

        mapped = np.full((len(X_arr), len(proj.vocab)), np.nan, dtype=np.float64)
        for j, ii in gene_cols.items():
            mapped[:, j] = X_log2[:, ii[0]] if len(ii) == 1 else np.nanmedian(X_log2[:, ii], axis=1)

        obs_cov = np.isfinite(mapped) & fit_cov_mask[None, :]
        rq = np.full((len(X_arr), len(proj.vocab)), np.nan, dtype=np.float32)
        shared_mask = len(obs_cov) > 0 and bool(np.all(obs_cov == obs_cov[0:1]))
        shared_dst_q = (
            np.quantile(fit_rna_q[:, obs_cov[0]].ravel(), q_probs_sp)
            if (shared_mask and int(obs_cov[0].sum()) >= 64)
            else None
        )

        for si in range(len(X_arr)):
            oi = obs_cov[si]
            if int(oi.sum()) < 64:
                continue
            dst_q = shared_dst_q if shared_dst_q is not None else np.quantile(fit_rna_q[:, oi].ravel(), q_probs_sp)
            x_s = mapped[si, oi]
            src_q = np.quantile(x_s, q_probs_sp)
            uniq_src, inv_s = np.unique(src_q, return_inverse=True)
            if len(uniq_src) >= 2:
                cnt_s = np.bincount(inv_s).astype(np.float64)
                uniq_dst = np.bincount(inv_s, weights=dst_q) / np.maximum(cnt_s, 1.0)
                rq[si, oi] = np.interp(x_s, uniq_src, uniq_dst).astype(np.float32)
            else:
                rq[si, oi] = np.full(x_s.shape, float(np.median(dst_q)), dtype=np.float32)

        rz = np.zeros((len(X_arr), len(proj.vocab)), dtype=np.float32)
        fin_rq = np.isfinite(rq)
        z_all = (rq - proj.c_mean[None, :]) / proj.c_scale[None, :]
        rz[fin_rq] = np.clip(z_all[fin_rq], -5.0, 5.0).astype(np.float32)
        return rz

    def _build_split_compartment_gids(
        compartments: Sequence[str],
        sample_ids_arr: Sequence[str],
        gid_base: int,
    ) -> np.ndarray:
        out_g = np.empty((len(sample_ids_arr),), dtype=np.int64)
        for i, (cp, sid) in enumerate(zip(compartments, sample_ids_arr)):
            cls = classify_segment_v9(cp, sid)
            out_g[i] = int(gid_base) if cls == "TUMOUR" else (int(gid_base) + 1 if cls in ("IMMUNE", "TME") else int(gid_base) + 2)
        return out_g

    def _predict_v2_delta_on_epitopes(
        X_raw_or_log2: np.ndarray,
        gene_names: Sequence[str],
        is_counts: bool,
        cand_site_keys: Sequence[str],
        ep_weights: np.ndarray,
        compartments: Sequence[str],
        sample_ids_arr: Sequence[str],
        gid_base: int,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        from shared_program.phase22_post_backbone import transform_neural_hidden

        w_bal = _build_balanced_compartment_weights(compartments, sample_ids_arr)
        rz = _adapt_geomx_wta_to_fit_z(X_raw_or_log2, gene_names, is_counts=is_counts, w_bal=w_bal)
        gids = _build_split_compartment_gids(compartments, sample_ids_arr, gid_base)

        pri, _ = proj.build_priors_and_dp(rz, gids, within_cohort_center=False)
        # Shared baseline `f0_ab` (`v1` `native_F`) already contains `mean(F_fit) + beta * (P_new - mean(P_fit))`
        # (`zero_shot_programme_source.py:368`), so `zero_dp` prevents double-counting `delta_protein` on top of `f0_ab`.
        zero_dp = np.zeros((len(rz), 9989), dtype=np.float32)

        cat_idx = np.array([cat_lookup[str(k)] for k in cand_site_keys], dtype=np.int64)
        zero_f0 = np.zeros((len(rz), len(cat_idx)), dtype=np.float32)

        sc_hit_pos: List[int] = []
        sc_hit_cols: List[int] = []
        for j_c, sk_c in enumerate(cand_site_keys):
            si_sc = scored_lookup_sp.get(str(sk_c))
            if si_sc is not None:
                sc_hit_pos.append(j_c)
                sc_hit_cols.append(int(si_sc))
        sc_pos_arr = np.asarray(sc_hit_pos, dtype=np.int64)
        sc_col_arr = np.asarray(sc_hit_cols, dtype=np.int64)

        alpha_ext = float(bundle.get("alpha_ext_fit_loso", 1.0))
        alpha_dw_for_d = float(bundle.get("alpha_dw_ext_for_d", 0.25))
        if bundle.get("ood_state") is not None:
            from shared_program.scripts.run_phase22_23_unified_pipeline import _single_sample_ood_gate
            g_ood = _single_sample_ood_gate(rz, gids, bundle["ood_state"]).astype(np.float32)[:, None]
        else:
            g_ood = np.ones((len(rz), 1), dtype=np.float32)

        # Unique per-sample unseen group IDs ensure strict B=1 == B=N single-sample invariance
        uniq_sp_gids = np.arange(max(int(gid_base) * 1000, 100000), max(int(gid_base) * 1000, 100000) + len(rz), dtype=np.int64)
        dy_seeds, d_seeds = [], []
        for ps in p22_seeds:
            dec = decode_catalogue_sites_seed(
                ps["base_sb"], ds, rz, pri, zero_dp, zero_f0, uniq_sp_gids, cat_idx,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
                gamma_dsh=float(ps["gamma_nn_dsh"]),
                within_cohort_center=False,
            )
            d_site_s = dec["D"].astype(np.float32).copy()
            if len(sc_pos_arr) > 0:
                h_anc = transform_neural_hidden(dec["u_prog"], dec["emb_within"], dec["samp_res"], uniq_sp_gids, ps["proj_state"])
                dw_sub = (h_anc @ ps["delta_w"][sc_col_arr].T) * ps["gate_vec"][sc_col_arr][None, :]
                d_site_s[:, sc_pos_arr] += (alpha_dw_for_d * float(ps["gamma_nn_dw"]) * dw_sub).astype(np.float32)

            dy_seeds.append(g_ood * (alpha_ext * d_site_s))
            d_seeds.append(d_site_s)
        dy_site = np.mean(dy_seeds, axis=0).astype(np.float64)
        d_site = np.mean(d_seeds, axis=0).astype(np.float64)

        valid = np.isfinite(dy_site) & np.isfinite(d_site)
        mass = valid.astype(float) @ ep_weights.T
        dy_ab = np.where(mass >= 1.0 - 1e-10, np.where(valid, dy_site, 0.0) @ ep_weights.T, np.nan)
        d_ab = np.where(mass >= 1.0 - 1e-10, np.where(valid, d_site, 0.0) @ ep_weights.T, np.nan)
        print(
            f"[SpatialSensor] gid_base={gid_base} rz_sd={float(np.std(rz)):.4f} "
            f"d_ab_sd={float(np.nanstd(d_ab)):.4f} dy_ab_sd={float(np.nanstd(dy_ab)):.4f}",
            flush=True,
        )
        return dy_ab, d_ab, float(g_ood.mean())

    res_inputs_dir = G4.resolve_intermediates_path(ws, "spatial_resume_inputs/44126696270/inputs", default_base="experiments/expert_runs")
    v90_gpu_dir = G4.resolve_intermediates_path(ws, "spatial_significance_v9/44244776932/gpu_stage/gpu_forward", default_base="experiments/expert_runs")

    for sp_cohort, pq_path, is_cnt, gid_sp in (
        ("GSE327983", release.BREAST / "paired_rna_counts.parquet", True, 9910),
        ("HNSCC", release.HNSCC / "hnscc_rna_normalized_log_expression.parquet", False, 9920),
    ):
        pkt_p = res_inputs_dir / f"{sp_cohort}_packet.npz"
        if not (pkt_p.is_file() and pq_path.is_file()):
            continue
        with np.load(pkt_p, allow_pickle=False) as z:
            pkt = {k: z[k].copy() for k in z.files}
        pkt["cohort"] = sp_cohort
        pkt = cal.checked_packet(pkt)
        sids = pkt["sample_ids"].astype(str)
        comps = pkt["compartment"].astype(str)
        antibodies = pkt["antibodies"].astype(str).tolist()
        panel = EpitopePanel(antibodies)

        raw_df = release.align_rows(release.read_indexed(pq_path), pd.Index(sids), sp_cohort)
        X_val = raw_df.to_numpy(np.float64)

        dy_v2_ab, d_v2_ab, g_ood_sp = _predict_v2_delta_on_epitopes(
            X_val, list(raw_df.columns), is_cnt, panel.site_keys, panel.weights, comps, sids, gid_sp
        )

        v90_s = [v90_gpu_dir / f"{sp_cohort}_comp_microenv_pair_on_seed{s}.npz" for s in (1, 2, 3)]
        if all(p.is_file() for p in v90_s):
            v1_y_list, v1_f_list, v1_d_list = [], [], []
            for p_s in v90_s:
                with np.load(p_s, allow_pickle=False) as zs:
                    rr = pd.Index(zs["sample_ids"].astype(str)).get_indexer(sids)
                    cc = pd.Index(zs["antibodies"].astype(str)).get_indexer(antibodies)
                    if (rr < 0).any() or (cc < 0).any():
                        raise ValueError(
                            f"Unmatched spatial indices in {p_s.name}: missing_samples={int((rr < 0).sum())}, missing_antibodies={int((cc < 0).sum())}"
                        )
                    v1_y_list.append(zs["native_Y"][np.ix_(rr, cc)].astype(np.float64))
                    v1_f_list.append(zs["native_F"][np.ix_(rr, cc)].astype(np.float64))
                    v1_d_list.append(zs["sigma_dynamic"][np.ix_(rr, cc)].astype(np.float64))
            y_v1_ab = np.mean(v1_y_list, axis=0)
            f0_ab = np.mean(v1_f_list, axis=0)
            d_v1_ab = np.mean(v1_d_list, axis=0)
        else:
            y_v1_ab = pkt["formal_zero_shot"].astype(np.float64)
            d_v1_ab = pkt["native_sigma_dynamic"].astype(np.float64)
            f0_ab = y_v1_ab - d_v1_ab

        y_v2_ab = f0_ab + dy_v2_ab

        for use_res, mode_lbl, mtype in (
            (False, "AOI Total (Total Prediction across AOIs)", "spatial_microregion_total"),
            (True, "AOI Dynamic (Dynamic Stoichiometric Residual)", "spatial_microregion_dynamic"),
        ):
            cols_use = np.flatnonzero(
                pkt["raw_panel"] if not use_res else (pkt["primary_panel"] & (pkt["total_source"] == "measured_same_AOI"))
            )
            if len(cols_use) == 0:
                continue
            eval_m = {
                "v1": d_v1_ab if use_res else y_v1_ab,
                "v2": d_v2_ab if use_res else y_v2_ab,
                "parent_mrna": f0_ab,
            }
            ev_out = cal.evaluate_panel(pkt, cols_use, eval_m, seed=1, n_bootstrap=n_boot, residual=use_res)
            metric_k = "concordance" if sp_cohort == "GSE327983" else "contrast_spearman"
            kind_k = "total_adjusted" if use_res else "raw"
            d_f0 = np.nanmean(ev_out["scores"][(kind_k, "parent_mrna", metric_k)], axis=1)
            d_v1 = np.nanmean(ev_out["scores"][(kind_k, "v1", metric_k)], axis=1)
            d_v2 = np.nanmean(ev_out["scores"][(kind_k, "v2", metric_k)], axis=1)
            st_sp = summarize_boot_draws_triplet(d_f0, d_v1, d_v2)

            ds_tag = f"Spatial_GeoMx_DEV_{sp_cohort}" + (" [Spatial_StandIn]" if spatial_endo_dir is None else "")
            main_rows.append(make_main_row(
                section=sec, dataset_or_holdout=ds_tag,
                benchmark_item=f"{sp_cohort} {mode_lbl}",
                metric_type=mtype, n_units=len(sids), n_features=len(cols_use),
                f0=st_sp["f0"], v1=st_sp["v1"], v2=st_sp["v2"],
                v2_minus_v1_lo=st_sp["d_v1_lo"], v2_minus_v1_hi=st_sp["d_v1_hi"],
                v2_minus_f0_lo=st_sp["d_f0_lo"], v2_minus_f0_hi=st_sp["d_f0_hi"],
                notes=f"Metric={metric_k} across {len(ev_out['group_names'])} spatial slides/patients (2,000 cluster bootstrap)",
            ))
            cohort_rows.append({
                "suite": "Suite4_Spatial_Microregions", "stratum": ds_tag, "cohort_or_item": sp_cohort,
                "sub_metric": f"{kind_k}_{metric_k}", "n_units": len(sids), "n_features": len(cols_use), "ood_gate": round(g_ood_sp, 4),
                "F0": round(st_sp["f0"], 4), "v1": round(st_sp["v1"], 4), "v2": round(st_sp["v2"], 4),
                "diff_v2_minus_v1": round(st_sp["d_v1"], 4), "ci95_v2_minus_v1": fmt_ci(st_sp["d_v1_lo"], st_sp["d_v1_hi"]),
                "diff_v2_minus_F0": round(st_sp["d_f0"], 4), "ci95_v2_minus_F0": fmt_ci(st_sp["d_f0_lo"], st_sp["d_f0_hi"]),
                "extra_info": "Zero spatial labels fitted (GeoMx WTA probe-background/GC adaptation, shared f0_ab without double-F, split tumor/immune anchors, full FIT-locked P22 decode)",
            })

    if spatial_endo_dir is not None and spatial_endo_dir.is_dir():
        try:
            import run_endometrial_zero_shot as endo_mod
            import replicate_control_v6 as rep6
        except ImportError as exc:
            raise RuntimeError(
                "Tier-2 endometrial raw spatial zero-shot modules require SCP2000_SPATIAL_EVAL_MODULES_DIR."
            ) from exc

        e_counts, e_phospho, e_protein = endo_mod.read_matrices(spatial_endo_dir)
        e_ids = e_counts.index.to_numpy(str)
        e_meta = endo_mod.read_metadata(e_ids, spatial_endo_dir / endo_mod.PAIRING_NAME, "sample_id", "tumor_id", "compartment", "roi")
        e_comps = e_meta["compartment"].to_numpy(str)
        e_targets, e_cands, e_weights, _ = endo_mod.load_targets(endo_mod.DEFAULT_TARGETS, e_phospho)
        ab_endo = e_targets["antibody"].to_numpy(str).tolist()

        dy_v2_endo, d_v2_endo, _ = _predict_v2_delta_on_epitopes(
            e_counts.to_numpy(np.float64), list(e_counts.columns), True, e_cands, e_weights, e_comps, e_ids, 9930
        )
        v90_e = [v90_gpu_dir / f"GSE302839_physmask_microenv_pair_on_seed{s}.npz" for s in (1, 2, 3)]
        if not all(p.is_file() for p in v90_e):
            v90_e = [v90_gpu_dir / f"GSE302839_comp_microenv_pair_on_seed{s}.npz" for s in (1, 2, 3)]
        v1_ye, v1_fe, v1_de = [], [], []
        for p_e in v90_e:
            with np.load(p_e, allow_pickle=False) as ze:
                rr = pd.Index(ze["sample_ids"].astype(str)).get_indexer(e_ids)
                cc = pd.Index(ze["antibodies"].astype(str)).get_indexer(ab_endo)
                if (rr < 0).any() or (cc < 0).any():
                    raise ValueError(
                        f"Unmatched endometrial spatial indices in {p_e.name}: missing_samples={int((rr < 0).sum())}, missing_antibodies={int((cc < 0).sum())}"
                    )
                v1_ye.append(ze["native_Y"][np.ix_(rr, cc)].astype(np.float64))
                v1_fe.append(ze["native_F"][np.ix_(rr, cc)].astype(np.float64))
                v1_de.append(ze["sigma_dynamic"][np.ix_(rr, cc)].astype(np.float64))
        y_v1_endo = np.mean(v1_ye, axis=0)
        f0_endo = np.mean(v1_fe, axis=0)
        d_v1_endo = np.mean(v1_de, axis=0)
        y_v2_endo = f0_endo + dy_v2_endo

        logcpm_e = np.log2(e_counts.div(e_counts.sum(axis=1), axis=0) * 1e6 + 1.0)
        logcpm_e.columns = logcpm_e.columns.astype(str).str.upper()
        f0_mrna_endo = np.column_stack([endo_mod.weighted_columns(logcpm_e, r["parent_genes"], r["parent_weights"])[0] for r in e_targets.to_dict("records")])

        raw_e = np.log2(e_phospho[e_targets["phospho_target"]].to_numpy(float) + 1.0)
        log_prot_e = np.log2(e_protein + 1.0)
        tot_e = np.full_like(raw_e, np.nan)
        for j, r in enumerate(e_targets.to_dict("records")):
            if r["total_targets"]:
                tot_e[:, j], _ = endo_mod.weighted_columns(log_prot_e, r["total_targets"], r["total_weights"])
            else:
                tot_e[:, j] = f0_mrna_endo[:, j]
        panel_ctrl, _ = rep6.named_panel(spatial_endo_dir / "PROTEIN_ALL_94AOI.tsv", e_ids)
        bg_e = np.median(np.log2(1.0 + panel_ctrl[list(rep6.CONTROLS)].to_numpy(float)), axis=1)
        _, dyn_res_e, _ = rep6.crossfit_targets(raw_e, tot_e, bg_e, e_meta["patient_id"].to_numpy(str))

        pats_e = e_meta["patient_id"].to_numpy(str)
        u_pats_e = np.unique(pats_e)
        rng_e = np.random.default_rng(BOOT_SEED)
        for tmat_e, pv1_e, pv2_e, elbl, emtype in (
            (raw_e, y_v1_endo, y_v2_endo, "GSE302839 AOI Total (Total AOI Prediction)", "spatial_microregion_total"),
            (dyn_res_e, d_v1_endo, d_v2_endo, "GSE302839 AOI Dynamic (Dynamic Residual)", "spatial_microregion_dynamic"),
        ):
            def _pat_spearman_mean(idx_a: np.ndarray, pred_m: np.ndarray) -> float:
                rhos = []
                for j in range(tmat_e.shape[1]):
                    yt_j, yp_j = tmat_e[idx_a, j], pred_m[idx_a, j]
                    ok_j = np.isfinite(yt_j) & np.isfinite(yp_j)
                    if int(ok_j.sum()) >= 8 and np.std(yp_j[ok_j]) > 1e-8:
                        rhos.append(float(stats.spearmanr(yt_j[ok_j], yp_j[ok_j]).correlation))
                return float(np.nanmean(rhos)) if rhos else float("nan")

            all_idx = np.arange(len(e_ids))
            df0_b, dv1_b, dv2_b = np.empty(n_boot + 1), np.empty(n_boot + 1), np.empty(n_boot + 1)
            df0_b[0] = _pat_spearman_mean(all_idx, f0_endo)
            dv1_b[0] = _pat_spearman_mean(all_idx, pv1_e)
            dv2_b[0] = _pat_spearman_mean(all_idx, pv2_e)
            p_locs = [np.flatnonzero(pats_e == p) for p in u_pats_e]
            for bi in range(1, n_boot + 1):
                pick_p = rng_e.integers(0, len(u_pats_e), size=len(u_pats_e))
                ia = np.concatenate([p_locs[k] for k in pick_p])
                df0_b[bi] = _pat_spearman_mean(ia, f0_endo)
                dv1_b[bi] = _pat_spearman_mean(ia, pv1_e)
                dv2_b[bi] = _pat_spearman_mean(ia, pv2_e)
            st_ee = summarize_boot_draws_triplet(df0_b, dv1_b, dv2_b)
            main_rows.append(make_main_row(
                section=sec, dataset_or_holdout="Endometrial_GSE302839_94AOI [HELDOUT_FINAL]",
                benchmark_item=elbl, metric_type=emtype, n_units=len(e_ids), n_features=len(ab_endo),
                f0=st_ee["f0"], v1=st_ee["v1"], v2=st_ee["v2"],
                v2_minus_v1_lo=st_ee["d_v1_lo"], v2_minus_v1_hi=st_ee["d_v1_hi"],
                v2_minus_f0_lo=st_ee["d_f0_lo"], v2_minus_f0_hi=st_ee["d_f0_hi"],
                notes="16 endometrial cancer patients, 94 PanCK/CD45 AOIs (2,000 patient-cluster bootstrap)",
            ))

    from shared_program.phase21_upgrades import resolve_frozen_release_metacell_holdout_npz
    mc_p = resolve_frozen_release_metacell_holdout_npz(ws)
    cd4_p = ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz"
    if mc_p.is_file() and cd4_p.is_file():
        with np.load(mc_p, allow_pickle=False) as mc_in:
            mc_z = mc_in["z"].astype(np.float32)
            mc_f0 = np.nan_to_num(mc_in["F"].astype(np.float32), nan=0.0)
            mc_ids = list(mc_in["sample_ids"].astype(str))
            mc_scored_site_keys = mc_in["scored_site_keys"].astype(str)
        with np.load(cd4_p, allow_pickle=False) as cd4_tr:
            cd4_site_keys = cd4_tr["site_keys"].astype(str)
            t_cd4 = cd4_tr["truth"][0].astype(np.float64)
            v1_cd4 = cd4_tr["value"][0].astype(np.float64)
        mc_gid = np.array([980 if str(s).startswith("cd4:") else 981 for s in mc_ids], dtype=np.int64)
        mc_pri, mc_dp = proj.build_priors_and_dp(mc_z, mc_gid)
        mc_outs = [predict_unified_seed(ps, ds, mc_z, mc_pri, mc_dp, mc_f0, mc_gid) for ps in p22_seeds]
        d_sh_mc = np.mean([o["D"] for o in mc_outs], axis=0).astype(np.float64)

        keys_idx = pd.Index(mc_scored_site_keys)
        cc = keys_idx.get_indexer(cd4_site_keys)
        cc_safe = np.maximum(cc, 0)
        pairs = [(mc_ids.index(f"cd4:{p}:control"), mc_ids.index(f"cd4:{p}:activated")) for p in ("DIG", "LLL")]
        f0_cd4 = np.mean([mc_f0[b, cc_safe] - mc_f0[a, cc_safe] for a, b in pairs], axis=0).astype(np.float64)
        v2_cd4 = np.mean([d_sh_mc[b, cc_safe] - d_sh_mc[a, cc_safe] for a, b in pairs], axis=0).astype(np.float64)

        mok_c = np.isfinite(t_cd4) & np.isfinite(v1_cd4) & np.isfinite(v2_cd4) & (cc >= 0)
        tv, f0v, v1v, v2v = t_cd4[mok_c], f0_cd4[mok_c], v1_cd4[mok_c], v2_cd4[mok_c]
        rng_c = np.random.default_rng(BOOT_SEED)
        n_c = len(tv)
        bf0, bv1, bv2 = np.empty(n_boot + 1), np.empty(n_boot + 1), np.empty(n_boot + 1)
        for bi in range(n_boot + 1):
            ii = np.arange(n_c) if bi == 0 else rng_c.integers(0, n_c, size=n_c)
            bf0[bi] = float(np.corrcoef(tv[ii], f0v[ii])[0, 1]) if np.std(f0v[ii]) > 1e-8 else 0.0
            bv1[bi] = float(np.corrcoef(tv[ii], v1v[ii])[0, 1]) if np.std(v1v[ii]) > 1e-8 else 0.0
            bv2[bi] = float(np.corrcoef(tv[ii], v2v[ii])[0, 1]) if np.std(v2v[ii]) > 1e-8 else 0.0
        st_cd4 = summarize_boot_draws_triplet(bf0, bv1, bv2)
        main_rows.append(make_main_row(
            section=sec, dataset_or_holdout="SingleCell_CD4_Metacell_Trajectory",
            benchmark_item="Single-Cell CD4 T-Cell Activation Trajectory (138 Sites PCC)",
            metric_type="dynamic_without_F", n_units=9, n_features=n_c,
            f0=st_cd4["f0"], v1=st_cd4["v1"], v2=st_cd4["v2"],
            v2_minus_v1_lo=st_cd4["d_v1_lo"], v2_minus_v1_hi=st_cd4["d_v1_hi"],
            v2_minus_f0_lo=st_cd4["d_f0_lo"], v2_minus_f0_hi=st_cd4["d_f0_hi"],
            notes=f"2,000 site-paired bootstrap across {n_c} scored intracellular phosphosites (Unified D)",
        ))

    return {"main_rows": main_rows, "per_cohort_rows": cohort_rows}


def main(argv: Optional[Sequence[str]] = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ws", type=Path, default=G4._scp2000_raw_cohorts_root())
    ap.add_argument("--bundle", type=Path, default=None, help="Path to scp2000_frozen_ensemble.pt")
    ap.add_argument("--mode", choices=("subset_check", "full_evaluation"), default="subset_check")
    ap.add_argument("--include-heldout-cohorts", action="store_true", help="Required ONLY when --mode full_evaluation")
    ap.add_argument("--val793-enable", action="store_true", help="[full_evaluation only] Evaluate CPTAC VAL 793")
    ap.add_argument("--val793-rna-npy", type=str, default="", help="[full_evaluation only] Override path to val_rna.npy")
    ap.add_argument("--val793-meta-npz", type=str, default="", help="[full_evaluation only] Override path to eval/meta.npz")
    ap.add_argument("--val793-truth-npy", type=str, default="", help="[full_evaluation only] Override path to val_truth.npy")
    ap.add_argument("--val793-f0-npy", type=str, default="", help="[full_evaluation only] Override path to val_F.npy")
    ap.add_argument("--val793-v101-dir", type=str, default="", help="[full_evaluation only] Override path to v101_heldout dir")
    ap.add_argument("--nat204-enable", action="store_true", help="[full_evaluation only] Evaluate CPTAC NAT 204")
    ap.add_argument("--benchmarkin-dir", type=str, default="", help="[full_evaluation only] PRIDE.PXD015943 exported dir")
    ap.add_argument("--spatial-endo-dir", type=str, default="", help="[full_evaluation only] Endometrial GSE302839 dir")
    ap.add_argument("--smoke-cache", type=str, default="", help="Optional mini-subset .npz cache for fast GPU code smoke ONLY")
    ap.add_argument("--only-suite4", action="store_true", help="Run only Suite 4 (non-sealed DEV spatial + CD4 in subset_check mode) for fast GPU verification")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--list-inputs", nargs="?", const=os.path.join(os.environ.get("SCP2000_TMPDIR", tempfile.gettempdir()), "v2_eval_inputs.txt"), default="", help="Write non-sealed input manifest and exit")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    if args.list_inputs:
        from shared_program.input_manifest import collect_v2_input_files, write_input_manifest
        extra_b = [str(args.bundle)] if args.bundle is not None else []
        rels = collect_v2_input_files(args.ws, mode="unified", extra_files=extra_b)
        missing = sum(1 for r in rels if not (args.ws / r).is_file())
        print(f"[list-inputs] verified={len(rels)} missing={missing} sealed=0", flush=True)
        return write_input_manifest(args.list_inputs, rels)
    if args.bundle is None or args.out is None:
        ap.error("--bundle and --out are required unless --list-inputs is specified")

    is_final = args.mode == "full_evaluation"
    if is_final:
        if not args.include_heldout_cohorts:
            raise PermissionError("--mode full_evaluation requires explicit --include-heldout-cohorts authorization!")
        if args.smoke_cache:
            raise ValueError("--smoke-cache is strictly forbidden in --mode full_evaluation!")
    else:
        if any([args.val793_enable, args.val793_rna_npy, args.val793_meta_npz, args.val793_truth_npy, args.val793_f0_npy, args.val793_v101_dir, args.nat204_enable, args.benchmarkin_dir, args.spatial_endo_dir]):
            raise PermissionError("Sealed holdout paths/flags MUST NOT be passed in --mode subset_check!")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = G4.resolve_cross_host_ckpt_path(str(args.bundle), args.ws)
    smoke_env = os.environ.get("EXP_SMOKE") == "1"

    with SealedHoldoutZeroTouchAuditor(args.ws, allow_sealed=is_final, out_dir=out_dir) as auditor:
        if smoke_env:
            from shared_program.scripts.build_v2_frozen_release_bundle import _pretouch_subset_check_assets
            extra_touch = [bundle_path] if bundle_path.is_file() else []
            if bundle_path.is_file():
                try:
                    b_hdr = torch.load(bundle_path, map_location="cpu", weights_only=False)
                    for sd_h in b_hdr.get("seeds", ()):
                        cp_h = sd_h.get("ckpt_original_path") or sd_h.get("ckpt_path")
                        if cp_h:
                            p_ch = G4.resolve_cross_host_ckpt_path(str(cp_h), args.ws, bundle_path=bundle_path)
                            if p_ch.is_file():
                                extra_touch.append(p_ch)
                except Exception:
                    pass
            _pretouch_subset_check_assets(args.ws, extra_touch)
            smoke_row = [make_main_row(
                section="SMOKE_PREFLIGHT", dataset_or_holdout="SMOKE_CPU_PREFLIGHT",
                benchmark_item="Smoke Preflight Table Schema Check", metric_type="smoke",
                n_units=8, n_features=64, f0=0.35, v1=0.42, v2=0.45,
                v2_minus_v1_lo=0.01, v2_minus_v1_hi=0.05, v2_minus_f0_lo=0.07, v2_minus_f0_hi=0.13,
                notes="EXP_SMOKE=1 CPU preflight only",
            )]
            generate_all_paper_tables(out_dir, mode_tag="smoke_preflight", main_rows=smoke_row, sentinel_rows=[], divergence_rows=[], per_cohort_rows=[])
            audit_rep = auditor.write_audit_report(out_dir, mode_tag="smoke_preflight")
            (out_dir / "metrics.json").write_text(json.dumps({"smoke_eval_ok": 1.0, "sealed_bytes_read": int(audit_rep["total_sealed_bytes_read"])}, indent=2) + "\n", encoding="utf-8")
            print("[FinalEval] EXP_SMOKE=1 CPU preflight completed in", round(time.time() - t0, 2), "s", flush=True)
            return 0

        dev_device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
        ds = C.load_curriculum_dataset(
            args.ws,
            C.CurriculumConfig(
                esm2_layer="L22",
                use_emb_within=True,
                vicreg_cov_mode="ema",
                enable_acute_priors=True,
                enable_lineage_film=True,
                enable_prot_stoich_split=True,
                prot_fnew_only=True,
                ptm_batch_size=0,
                multidomain_mode="stage2_merge",
                enable_phase21_full_data=True,
            ),
        )
        proj = G4.ExternalPriorProjector(args.ws, ds)
        bundle, p22_seeds = load_frozen_v2_bundle(bundle_path, ds, dev_device, ws=args.ws, require_production=is_final)

        if args.smoke_cache or smoke_env:
            n_sm = 24
            s1_sm = evaluate_suite1_tumor_holdout(
                bundle, p22_seeds, ds, proj, out_dir,
                dataset_label="SMOKE_SUBSET_DEV_24 [CODE_TEST_ONLY]",
                rna_eval=ds.dev_rna[:n_sm], priors_eval=ds.dev_priors[:n_sm],
                dp_eval=ds.dev_delta_protein[:n_sm], f0_eval_33k=ds.dev_F0[:n_sm],
                gids_eval=ds.dev_group_ids[:n_sm], ptm_eval_33k=ds.dev_ptm[:n_sm],
                mask_eval_33k=ds.dev_mask[:n_sm], studies_eval=ds.dev_studies[:n_sm],
                v1_eval_b2=ds.v101_dev_base[:n_sm], n_boot=50, is_dev_official=False,
            )
            generate_all_paper_tables(
                out_dir, mode_tag="gpu_smoke_only",
                main_rows=s1_sm["main_rows"], sentinel_rows=s1_sm["sentinel_rows"],
                divergence_rows=s1_sm["divergence_rows"], per_cohort_rows=s1_sm["per_cohort_rows"],
            )
            audit_rep = auditor.write_audit_report(out_dir, mode_tag="gpu_smoke_only")
            (out_dir / "metrics.json").write_text(json.dumps({
                "gpu_smoke_only": 1.0,
                "n_main_rows": len(s1_sm["main_rows"]),
                "sealed_bytes_read": int(audit_rep["total_sealed_bytes_read"]),
                "elapsed_s": round(time.time() - t0, 2),
            }, indent=2) + "\n", encoding="utf-8")
            print("[FinalEval] GPU smoke verification completed in", round(time.time() - t0, 2), "s", flush=True)
            return 0

        n_boot = int(args.n_boot)
        if args.only_suite4:
            if is_final:
                raise ValueError("--only-suite4 is strictly forbidden in --mode full_evaluation!")
            s4_res = evaluate_suite4_spatial_and_singlecell(
                bundle, p22_seeds, ds, proj, out_dir, spatial_endo_dir=None, n_boot=n_boot,
            )
            table_paths = generate_all_paper_tables(
                out_dir, mode_tag="subset_check_suite4_only",
                main_rows=s4_res["main_rows"], sentinel_rows=[], divergence_rows=[], per_cohort_rows=s4_res["per_cohort_rows"],
            )
            audit_rep = auditor.write_audit_report(out_dir, mode_tag="subset_check_suite4_only")
            (out_dir / "FINAL_RELEASE_EVAL_SUMMARY.json").write_text(
                json.dumps({
                    "mode": "subset_check_suite4_only",
                    "bundle_path": str(bundle_path),
                    "n_boot": n_boot,
                    "table_paths": table_paths,
                    "zero_sealed_audit": audit_rep,
                }, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            (out_dir / "metrics.json").write_text(json.dumps({
                "n_main_table_rows": len(s4_res["main_rows"]),
                "sealed_bytes_read": int(audit_rep["total_sealed_bytes_read"]),
                "zero_sealed_verified": 1 if audit_rep["all_four_holdouts_zero_bytes_verified"] else 0,
                "elapsed_s": round(time.time() - t0, 2),
            }, indent=2) + "\n", encoding="utf-8")
            print(f"[FinalEval] Suite4-only DEV GPU verification completed in {time.time()-t0:.1f}s (sealed_bytes={audit_rep['total_sealed_bytes_read']})", flush=True)
            return 0

        use_val793 = is_final and (args.val793_enable or bool(args.val793_truth_npy))
        if use_val793:
            bl_root = args.ws / "experiments/paper_materials_20261116/baselines_v4split"
            val_rna_p = Path(args.val793_rna_npy) if args.val793_rna_npy else (bl_root / "inputs/val_rna.npy")
            val_meta_p = Path(args.val793_meta_npz) if args.val793_meta_npz else (bl_root / "eval/meta.npz")
            val_truth_p = Path(args.val793_truth_npy) if args.val793_truth_npy else (bl_root / "eval/val_truth.npy")
            val_f0_p = Path(args.val793_f0_npy) if args.val793_f0_npy else (bl_root / "eval/val_F.npy")
            v101_hdir = Path(args.val793_v101_dir) if args.val793_v101_dir else (args.ws / "experiments/bulk/v10_heldout793_forecast_20261122/v101_heldout")

            val_rna = np.load(val_rna_p).astype(np.float32)
            with np.load(val_meta_p, allow_pickle=False) as zm:
                val_ids = zm["val_ids"].astype(str)
                val_st = zm["val_study"].astype(str)
            val_pri, val_dp, val_gids = build_cptac_split_priors_dp_gids(args.ws, ds, proj, val_rna, val_st)
            val_f0 = np.load(val_f0_p).astype(np.float32)
            val_y = np.load(val_truth_p).astype(np.float32)
            val_m = np.isfinite(val_y)
            v1_val_b2 = assemble_v101_cptac_b2_predictions(args.ws, "VAL", val_ids, ds.b2_site_keys, v101_mapped_dir=v101_hdir)
            s1_res = evaluate_suite1_tumor_holdout(
                bundle, p22_seeds, ds, proj, out_dir,
                dataset_label="CPTAC_VAL_793 [HELDOUT_FINAL]",
                rna_eval=val_rna, priors_eval=val_pri, dp_eval=val_dp, f0_eval_33k=val_f0,
                gids_eval=val_gids, ptm_eval_33k=np.where(val_m, val_y, 0.0), mask_eval_33k=val_m,
                studies_eval=val_st, v1_eval_b2=v1_val_b2, n_boot=n_boot, is_dev_official=False,
            )
        else:
            s1_res = evaluate_suite1_tumor_holdout(
                bundle, p22_seeds, ds, proj, out_dir,
                dataset_label="CPTAC_DEV_475 [VAL_793_StandIn]",
                rna_eval=ds.dev_rna, priors_eval=ds.dev_priors, dp_eval=ds.dev_delta_protein, f0_eval_33k=ds.dev_F0,
                gids_eval=ds.dev_group_ids, ptm_eval_33k=ds.dev_ptm, mask_eval_33k=ds.dev_mask,
                studies_eval=ds.dev_studies, v1_eval_b2=ds.v101_dev_base, n_boot=n_boot, is_dev_official=True,
            )

        s2_res = evaluate_suite2_nat_and_external(
            bundle, p22_seeds, ds, proj, out_dir,
            eval_nat204=bool(is_final and args.nat204_enable), n_boot=n_boot, device=dev_device,
        )

        bk_dir = Path(args.benchmarkin_dir) if (is_final and args.benchmarkin_dir) else None
        s3_res = evaluate_suite3_perturbations(
            bundle, p22_seeds, ds, proj, out_dir, benchmarkin_dir=bk_dir, n_boot=n_boot,
        )

        endo_dir = Path(args.spatial_endo_dir) if (is_final and args.spatial_endo_dir) else None
        s4_res = evaluate_suite4_spatial_and_singlecell(
            bundle, p22_seeds, ds, proj, out_dir, spatial_endo_dir=endo_dir, n_boot=n_boot,
        )

        all_main = [*s1_res["main_rows"], *s2_res["main_rows"], *s3_res["main_rows"], *s4_res["main_rows"]]
        all_cohorts = [*s1_res["per_cohort_rows"], *s2_res["per_cohort_rows"], *s3_res["per_cohort_rows"], *s4_res["per_cohort_rows"]]

        table_paths = generate_all_paper_tables(
            out_dir,
            mode_tag=args.mode,
            main_rows=all_main,
            sentinel_rows=s1_res["sentinel_rows"],
            divergence_rows=s1_res["divergence_rows"],
            per_cohort_rows=all_cohorts,
        )
        audit_rep = auditor.write_audit_report(out_dir, mode_tag=args.mode)

        metrics_flat: Dict[str, Any] = {
            "n_main_table_rows": len(all_main),
            "n_sentinel_curve_rows": len(s1_res["sentinel_rows"]),
            "n_divergence_6strata_rows": len(s1_res["divergence_rows"]),
            "n_per_cohort_rows": len(all_cohorts),
            "sealed_bytes_read": int(audit_rep["total_sealed_bytes_read"]),
            "zero_sealed_verified": 1 if audit_rep["all_four_holdouts_zero_bytes_verified"] else 0,
            "elapsed_s": round(time.time() - t0, 2),
        }
        for r in [*all_main, *s3_res.get("supp_vd_rows", [])]:
            bm = str(r["benchmark_item"])
            ds_row = str(r.get("dataset_or_holdout", ""))
            if not isinstance(r.get("v2"), float):
                continue
            if bm == "S0 Total (Site PCC Total)":
                metrics_flat["Main_S0_Total_v2"] = r["v2"]
                metrics_flat["Main_S0_Total_v1"] = r["v1"]
                metrics_flat["Main_S0_Total_F0"] = r["F0"]
            elif bm.startswith("S0_without_F"):
                metrics_flat["Main_S0_wf_v2"] = r["v2"]
                metrics_flat["Main_S0_wf_v1"] = r["v1"]
            elif bm.startswith("S1_without_F"):
                metrics_flat["Main_S1_wf_v2"] = r["v2"]
                metrics_flat["Main_S1_wf_v1"] = r["v1"]
            elif bm.startswith("S2_without_F"):
                metrics_flat["Main_S2_wf_v2"] = r["v2"]
                metrics_flat["Main_S2_wf_v1"] = r["v1"]
            elif "k=12 [All Non-Sentinel Sites]" in bm:
                metrics_flat["Sent_k12_AllNonSent_v2"] = r["v2"]
            elif "k=12 [Strict Parent-Disjoint]" in bm:
                metrics_flat["Sent_k12_ParentDisj_v2"] = r["v2"]
            elif bm == "NAT Site PCC Total":
                metrics_flat["Main_NAT_Site_v2"] = r["v2"]
                metrics_flat["Main_NAT_Site_v1"] = r["v1"]
            elif bm == "Tumor - NAT per-site (Site PCC)":
                metrics_flat["Main_TumorMinusNAT_Site_v2"] = r["v2"]
                metrics_flat["Main_TumorMinusNAT_Site_v1"] = r["v1"]
            elif bm == "External-106 per-site (Frozen Site PCC Median)":
                metrics_flat["Main_Ext106_Site_v2"] = r["v2"]
                metrics_flat["Main_Ext106_Site_v1"] = r["v1"]
            elif ds_row.startswith("Table_B") and "Substrate KSEA [RNA+drug]" in bm and "Target Rank Pct" in bm:
                metrics_flat["Main_Pert_Paired_PctRank_v2"] = r["v2"]
            elif ds_row.startswith("Table_B") and "422 K_direct [RNA+drug]" in bm and "Target Rank Pct" in bm:
                metrics_flat["Main_Pert_direct_kin_Paired_PctRank_v2"] = r["v2"]

        (out_dir / "FINAL_RELEASE_EVAL_SUMMARY.json").write_text(
            json.dumps({
                "mode": args.mode,
                "bundle_path": str(bundle_path),
                "n_boot": n_boot,
                "table_paths": table_paths,
                "zero_sealed_audit": audit_rep,
                "metrics": metrics_flat,
            }, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "metrics.json").write_text(json.dumps(metrics_flat, indent=2) + "\n", encoding="utf-8")
        print(
            f"[FinalEval] Completed mode={args.mode} ({len(all_main)} main rows, {len(all_cohorts)} cohort rows, "
            f"sealed_bytes={audit_rep['total_sealed_bytes_read']}, {time.time()-t0:.1f}s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
