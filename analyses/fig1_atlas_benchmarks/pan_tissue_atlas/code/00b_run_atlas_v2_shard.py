#!/usr/bin/env python3
"""Deterministic GPU shard decoder for generating pan-tissue phosphoproteomic atlas cohorts.

Verifies the frozen ensemble SHA-256 digest, enforces float32 execution with
locked thread counts, and writes uncentered HDF5 matrices for core and extended
phosphosite catalogues alongside enzyme activity readouts and provenance
metadata. Ensures reproducible, cross-cohort atlas assembly across diverse human
tissues and experimental modalities.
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
import torch
torch.set_num_threads(min(12, max(1, len(os.sched_getaffinity(0)))) if hasattr(os, "sched_getaffinity") else 4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import sys
import time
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats

CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (str(Path(__file__).resolve().parents[4] / "src"), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from sensors import log_sensor
except Exception:
    def log_sensor(*_a: Any, **_kw: Any) -> None:
        pass

EXPECTED_BUNDLE_SHA256 = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def load_acc_to_gene(ws: Path) -> Dict[str, str]:
    p = ws / "reference/uniprot_reviewed_human.tsv"
    out: Dict[str, str] = {}
    with p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                out[acc] = gs.split()[0].split(";")[0].upper()
    return out


def load_hgnc_enzyme_table(code_root: Path) -> Tuple[List[str], List[str], np.ndarray]:
    p = (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv")
    names, hgncs, cols = [], [], []
    with p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            names.append(str((row["enzyme_name"] if "enzyme_name" in row else row["enzyme_422_name"])).strip())
            hgncs.append(str(row["hgnc_symbol"]).strip().upper())
            cols.append(int(row["rna_vocab_col"]))
    return names, hgncs, np.asarray(cols, dtype=np.int64)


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


def _compute_pure_fit_lineage_ood_gate_frozen(
    rna_z: np.ndarray,
    group_ids: np.ndarray,
    ood_state: Optional[Mapping[str, Any]],
) -> np.ndarray:
    """Strictly per-sample cross-lineage support weight g_ood in [0, 1] using frozen FIT_1890 stats (zero batch median)."""
    n_rows = len(rna_z)
    if ood_state is None or not bool(ood_state.get("enabled", False)) or n_rows == 0:
        return np.ones((n_rows,), dtype=np.float32)
    c_st_norm = ood_state["c_st_norm"]
    if len(c_st_norm) < 3:
        return np.ones((n_rows,), dtype=np.float32)

    gids = np.asarray(group_ids, dtype=np.int64)
    ext_clin_mask = (gids >= 256) & (gids < 950)
    if not bool(ext_clin_mask.any()):
        return np.ones((n_rows,), dtype=np.float32)

    r_clean = np.clip(np.nan_to_num(rna_z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
    rz = (r_clean - r_clean.mean(axis=1, keepdims=True)) / np.maximum(r_clean.std(axis=1, keepdims=True), 1e-5)
    pos_act = np.maximum(rz[:, ood_state["top_cols"]] - float(ood_state["act_thr"]), 0.0)
    p_w = pos_act * ood_state["idf_vec"][None, :]
    pw_mu = ood_state.get("pw_mu")
    if pw_mu is not None:
        p_c = p_w - np.asarray(pw_mu, dtype=np.float32)[None, :]
    else:
        p_c = p_w
    p_norm = p_c / np.maximum(np.linalg.norm(p_c, axis=1, keepdims=True), 1e-6)
    sim = np.sort(p_norm @ c_st_norm.T, axis=1)
    s_lin = sim[:, -3].astype(np.float32)

    tau_lo = float(ood_state["tau_lo"])
    tau_hi = max(float(ood_state["tau_hi"]), tau_lo + 1e-4)
    g_ext = np.clip((s_lin - tau_lo) / (tau_hi - tau_lo), 0.0, 1.0).astype(np.float32)
    return np.where(ext_clin_mask, g_ext, 1.0).astype(np.float32)


def _apply_pure_fit_erbb_rtk_readout_seed_frozen(
    rna_z: np.ndarray,
    seed_idx: int,
    l_static_sc: np.ndarray,
    rtk_state: Optional[Mapping[str, Any]],
) -> np.ndarray:
    """Strictly per-sample FIT_1890 RTK/pathway + ErbB site readout (zero test-batch mean centering so B=1 == B=N)."""
    from shared_program.phase24_sc_drug_and_rtk import _extract_pure_fit_trans_features

    n_rows = len(rna_z)
    n_sc = l_static_sc.shape[0]
    out = np.zeros((n_rows, n_sc), dtype=np.float32)
    if rtk_state is None or n_rows == 0:
        return out

    w_seeds = rtk_state.get("w_trans_seeds") or []
    if len(w_seeds) > 0 and "trans_spec" in rtk_state:
        w_s = w_seeds[min(int(seed_idx), len(w_seeds) - 1)]
        if float(np.max(np.abs(w_s))) > 0.0:
            x_ln = _extract_pure_fit_trans_features(rna_z, rtk_state["trans_spec"])
            x_anc = x_ln - rtk_state["trans_spec"]["x_ln_fit_mean"][None, :]
            du_s = x_anc @ w_s
            out += (du_s @ np.asarray(l_static_sc, dtype=np.float32).T).astype(np.float32)

    t_idx = rtk_state.get("erbb_target_sc_indices")
    s_betas = rtk_state.get("erbb_site_betas")
    if t_idx is not None and s_betas is not None and len(t_idx) > 0 and float(np.max(s_betas)) > 0.0:
        lig_cols = rtk_state["lig_cols"]
        sub = np.clip(np.nan_to_num(rna_z[:, lig_cols].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0)
        z_g = (sub - rtk_state["mu_g"][None, :]) / rtk_state["sd_g"][None, :]
        s_raw = np.clip(z_g.mean(axis=1), -5.0, 5.0)
        z_erbb = ((s_raw - float(rtk_state["s_mu"])) / max(float(rtk_state["s_sd"]), 1e-5)).astype(np.float32)
        out[:, t_idx] += z_erbb[:, None] * np.asarray(s_betas, dtype=np.float32)[None, :]
    return out


class V2AtlasEngine:
    """Exact 3-seed unified 33,101 + 133,113 + 422 float32 v2 decoder."""

    def __init__(self, ws: Path, code_root: Path, bundle_path: Path, device_str: str = "cuda"):
        import shared_program.curriculum as C
        from shared_program.scripts import eval_v2_4d_gate as G4
        from shared_program.phase22_post_backbone import (
            transform_neural_hidden,
            predict_named_enzyme_bypass,
        )
        from shared_program.switches import load_esm2_midlayer_features

        self.ws = ws
        self.code_root = code_root
        self.C = C
        self.G4 = G4
        self._transform_h = _transform_neural_hidden_frozen
        self._pred_enz = predict_named_enzyme_bypass

        obs_sha = sha256_file(bundle_path)
        if obs_sha != EXPECTED_BUNDLE_SHA256:
            raise RuntimeError(f"Bundle SHA256 mismatch: {obs_sha} != {EXPECTED_BUNDLE_SHA256}")
        self.bundle_sha256 = obs_sha

        use_cuda = (device_str == "cuda") and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")

        self.ds = C.load_curriculum_dataset(
            ws,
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
        import ast, re as _re
        from shared_program.biological_prior import _complex_rna_features
        self._complex_rna_features = _complex_rna_features
        self.proj = G4.ExternalPriorProjector(ws, self.ds)
        vb = _scp2000_interm_path(ws, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter")
        self.fref = dict(np.load(vb / "F_REFERENCE.npz", allow_pickle=False))
        self._pt_coord = dict(np.load(vb / "RNA_COORDINATES.npz", allow_pickle=False))
        self._pt_teach = dict(np.load(vb / "PROTEIN_TEACHER.npz", allow_pickle=False))
        _pt_src = (vb / "source/run_release.py").read_text(encoding="utf-8")
        _pt_nodes = [
            n for n in ast.parse(_pt_src).body
            if isinstance(n, ast.FunctionDef) and n.name in {"_study_index", "_local_branch", "predict_array"}
        ]
        _pt_ns: Dict[str, Any] = {"np": np}
        exec(compile(ast.Module(body=_pt_nodes, type_ignores=[]), "<frozen_protein_teacher>", "exec"), _pt_ns)
        self._pt_predict_array = _pt_ns["predict_array"]
        _axis_map = {str(g).strip().upper(): i for i, g in enumerate(self.proj.rna_keys)}
        self._pt_idx_c = np.array([_axis_map.get(str(g).strip().upper(), -1) for g in self._pt_coord["genes"]], dtype=np.int64)
        self._pt_active = self._pt_idx_c >= 0
        _cgene = lambda gs: _re.sub(r"^(ENSG\d+)\.\d+$", r"\1", str(gs).strip().upper())
        _coord_map = {_cgene(g): i for i, g in enumerate(self._pt_coord["genes"])}
        self._pt_t_axis = np.array([_coord_map.get(_cgene(g), -1) for g in self._pt_teach["rna_vocabulary"]], dtype=np.int64)
        self._pt_gm = self._pt_t_axis >= 0
        self._pt_tcols = self.fref["teacher_columns"].astype(np.int64)
        self._pt_avail = self._pt_tcols >= 0
        self._pt_pmeans = self.fref["parent_mean"].astype(np.float32)

        stat_npz = np.load(
            _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static/static_inputs.npz"),
            allow_pickle=False,
        )
        self.cat_site_keys = stat_npz["site_keys"].astype(str)
        self.scored_site_keys = np.asarray(self.ds.scored_site_keys, dtype=str)
        assert len(self.cat_site_keys) == 133113 and len(self.scored_site_keys) == 33101

        self.acc_to_gene = load_acc_to_gene(ws)
        self.scored_gene_symbols = np.array(
            [self.acc_to_gene.get(k.split(":", 1)[0], "") for k in self.scored_site_keys], dtype=str
        )
        self.cat_gene_symbols = np.array(
            [self.acc_to_gene.get(k.split(":", 1)[0], "") for k in self.cat_site_keys], dtype=str
        )
        self.scored_parent_vocab_cols = np.array(
            [self.proj.gene_lookup.get(g, -1) if g else -1 for g in self.scored_gene_symbols], dtype=np.int64
        )

        enz_names_map, enz_hgnc_map, enz_rna_cols_map = load_hgnc_enzyme_table(code_root)
        b_ld = torch.load(bundle_path, map_location="cpu", weights_only=False)
        if not bool(b_ld.get("immutable", False)) or not bool(b_ld.get("production_ready", False)):
            raise RuntimeError("Bundle must have immutable=True and production_ready=True")

        self.enzyme_names_422 = list(b_ld.get("kinase_names", []))
        assert self.enzyme_names_422 in (enz_names_map, enz_hgnc_map), "Kinase order mismatch vs kinase_hgnc_reference.tsv"
        self.enzyme_hgnc_422 = np.asarray(enz_hgnc_map, dtype=str)
        self.enzyme_vocab_cols_422 = enz_rna_cols_map

        self.alpha_ext_fit_loso = float(b_ld.get("alpha_ext_fit_loso", 1.0))
        self.alpha_dw_ext_for_d = float(b_ld.get("alpha_dw_ext_for_d", 0.25))
        self.alpha_rtk_ext = float(b_ld.get("alpha_rtk_ext") or 0.0)
        self.site_ext_gate = np.asarray(b_ld["site_ext_gate"], dtype=np.float32) if b_ld.get("site_ext_gate") is not None else None
        self.ood_state = b_ld.get("ood_state")
        self.rtk_state = b_ld.get("rtk_state")
        self.s0_cols_mask = (np.asarray(self.ds.scored_tiers, dtype=str) == "S0")

        # Shared full 133,113 ParentBucketPack & midlayer ESM2 features
        pack = C.ParentBucketPack(
            torch.from_numpy(self.ds.catalogue_parent_ids), self.ds.geometry_pairs, self.ds.geometry_distances
        ).to(self.device)
        self.pack = pack
        self.sc_idx_np = np.asarray(self.ds.scored_site_indices, dtype=np.int64)
        self.sc_idx_t = torch.from_numpy(self.sc_idx_np).to(self.device)

        fit_obs_cols = np.flatnonzero(self.ds.fit_mask.any(axis=0))
        fit_cat_idx = self.ds.scored_site_indices[fit_obs_cols]
        esm2_z_np, _, _ = load_esm2_midlayer_features(
            ws, C.CurriculumConfig().esm2_cache_dir, "L22", fit_cat_idx, self.ds.catalogue_parent_ids
        )
        non_esm_loc_t = torch.from_numpy(self.ds.local_site_feat[:, :501].copy()).to(self.device)
        non_esm_int_t = torch.from_numpy(self.ds.intra_site_feat[:, :501].copy()).to(self.device)
        esm2_z_t = torch.from_numpy(esm2_z_np).to(self.device)
        pctx_t = torch.from_numpy(self.ds.parent_ctx_feat).to(self.device)

        r_fit_t = torch.from_numpy(self.ds.fit_rna).to(self.device)
        p_fit_t = torch.from_numpy(self.ds.fit_priors).to(self.device)
        g_fit_t = torch.from_numpy(self.ds.fit_group_ids).to(self.device)

        cfg_fields = {f.name for f in dataclasses.fields(C.CurriculumConfig)}
        is_smoke = os.environ.get("EXP_SMOKE") == "1"
        self.seeds: List[Dict[str, Any]] = []

        with torch.no_grad():
            for idx, sdict in enumerate(b_ld["seeds"]):
                if is_smoke and idx > 0:
                    continue
                if "model_state_dict" in sdict and "config_dict" in sdict:
                    m_state = sdict["model_state_dict"]
                    cfg_raw = sdict["config_dict"]
                else:
                    cp = Path(sdict.get("ckpt_path") or sdict.get("ckpt_original_path"))
                    if not cp.is_file():
                        cp = ws / str(cp)
                    ck_d = torch.load(cp, map_location="cpu", weights_only=False)
                    m_state = ck_d["model_state"]
                    cfg_raw = ck_d["config"]

                cfg_kw = {k: v for k, v in cfg_raw.items() if k in cfg_fields}
                cfg = C.CurriculumConfig(**cfg_kw)
                if any(k.startswith("sample_encoder.split_prior_gate.") for k in m_state) and not cfg.split_prior_gated:
                    cfg = dataclasses.replace(cfg, split_prior_gated=True)

                model = C.BatchedSharedProgram(
                    self.ds.fit_rna.shape[1],
                    self.ds.fit_priors.shape[1],
                    self.ds.local_site_feat.shape[1],
                    self.ds.intra_site_feat.shape[1],
                    self.ds.parent_ctx_feat.shape[1],
                    config=cfg,
                    n_scored_sites=len(self.scored_site_keys),
                ).to(self.device)
                model.load_state_dict(m_state, strict=True)
                model.eval()

                loc_t, int_t, _ = model.site_tower.esm2_adapter(
                    non_esm_loc_t, non_esm_int_t, esm2_z_t, pack.parent_ids, pack.parent_counts, pack.parent_multi
                )
                shallow_full = model.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack.parent_ids)
                zero_c1 = shallow_full.new_zeros((1, 256))
                h1_0, _ = model.site_tower.film1(shallow_full.unsqueeze(0), zero_c1, enabled=True)
                h2_0 = model.site_tower.attention.forward_all_sites(h1_0, pack)
                h2_0, _ = model.site_tower.film2(h2_0, zero_c1, enabled=True)
                common_full, intra_full = model.site_tower.split_full_catalogue(
                    model.site_tower.common_head(h2_0[0]), model.site_tower.intra_head(h2_0[0]), pack
                )
                static_full = common_full + model.site_tower.tau_div * intra_full
                lc_0, _ = model.site_tower.film3(model.site_tower.cond_head(h2_0) / 2.5, zero_c1, enabled=True)
                base_cond_full = lc_0[0]

                alpha_full = model.alpha_head(torch.cat((shallow_full, int_t), dim=-1)).squeeze(-1)
                beta_p_full = (
                    model.prot_post_head.stoich_beta_base
                    + model.alpha_post_head(torch.cat((shallow_full, int_t), dim=-1)).squeeze(-1)
                    if (model.prot_post_head is not None and model.alpha_post_head is not None)
                    else None
                )
                res_site_full = model.residual_site(shallow_full)

                static_sc = static_full.index_select(0, self.sc_idx_t)
                alpha_sc = alpha_full.index_select(0, self.sc_idx_t)
                beta_p_sc = beta_p_full.index_select(0, self.sc_idx_t) if beta_p_full is not None else None
                res_site_sc = res_site_full.index_select(0, self.sc_idx_t)
                base_cond_sc = base_cond_full.index_select(0, self.sc_idx_t)
                scored_pids = pack.parent_ids.index_select(0, self.sc_idx_t)

                dl_offset_sc = (
                    model.fit_delta_l_mean.unsqueeze(0).to(self.device).float()
                    if (model.fit_delta_l_mean is not None and model.fit_delta_l_mean.shape[0] == static_sc.shape[0])
                    else None
                )
                dl_offset_full = None
                if dl_offset_sc is not None:
                    dl_f = torch.zeros((len(self.cat_site_keys), dl_offset_sc.shape[-1]), dtype=torch.float32, device=self.device)
                    dl_f.index_copy_(0, self.sc_idx_t, dl_offset_sc[0])
                    dl_offset_full = dl_f.unsqueeze(0)

                q_cast_sc = None
                q_cast_full = None
                if model.config.residual_mode == "orth_rms" and float(model.config.residual_fraction) > 0.0:
                    lf_sc = static_sc.detach().float().cpu()
                    q_sc_cpu, _ = torch.linalg.qr(
                        torch.cat((lf_sc, torch.ones((lf_sc.shape[0], 1), dtype=torch.float32)), dim=1), mode="reduced"
                    )
                    q_cast_sc = q_sc_cpu.to(device=self.device, dtype=torch.float32)

                    lf_full = static_full.detach().float().cpu()
                    q_f_cpu, _ = torch.linalg.qr(
                        torch.cat((lf_full, torch.ones((lf_full.shape[0], 1), dtype=torch.float32)), dim=1), mode="reduced"
                    )
                    q_cast_full = q_f_cpu.to(device=self.device, dtype=torch.float32)

                self.seeds.append({
                    "model": model,
                    "shallow_full": shallow_full,
                    "static_full": static_full,
                    "base_cond_full": base_cond_full,
                    "alpha_full": alpha_full,
                    "beta_p_full": beta_p_full,
                    "res_site_full": res_site_full,
                    "dl_offset_full": dl_offset_full,
                    "q_cast_full": q_cast_full,
                    "static_sc": static_sc,
                    "base_cond_sc": base_cond_sc,
                    "alpha_sc": alpha_sc,
                    "beta_p_sc": beta_p_sc,
                    "res_site_sc": res_site_sc,
                    "scored_pids": scored_pids,
                    "dl_offset_sc": dl_offset_sc,
                    "q_cast_sc": q_cast_sc,
                    "r_fit_t": r_fit_t,
                    "p_fit_t": p_fit_t,
                    "g_fit_t": g_fit_t,
                    "proj_state": sdict["proj_state"],
                    "delta_w": sdict["delta_w"].astype(np.float32),
                    "gate_vec": sdict["gate_vec"].astype(np.float32),
                    "seed_idx_0": int(sdict.get("seed_idx_0", idx)),
                    "gamma_nn_dsh": float(sdict["gamma_nn_dsh"]),
                    "gamma_nn_dw": float(sdict["gamma_nn_dw"]),
                    "alpha_ext_fit_loso": float(sdict.get("alpha_ext_fit_loso", self.alpha_ext_fit_loso)),
                    "alpha_dw_ext_for_d": float(sdict.get("alpha_dw_ext_for_d", self.alpha_dw_ext_for_d)),
                    "alpha_rtk_ext": float(sdict.get("alpha_rtk_ext") if sdict.get("alpha_rtk_ext") is not None else self.alpha_rtk_ext),
                    "site_ext_gate": np.asarray(sdict["site_ext_gate"], dtype=np.float32) if sdict.get("site_ext_gate") is not None else self.site_ext_gate,
                    "ood_state": sdict.get("ood_state", self.ood_state),
                    "rtk_state": sdict.get("rtk_state", self.rtk_state),
                    "enzyme_bypass": sdict["enzyme_bypass"],
                })

        self._prior_dim = int(self.ds.fit_priors.shape[1])
        self.ds = None
        self.proj.ds = None
        del non_esm_loc_t, non_esm_int_t, esm2_z_t, pctx_t
        import gc as _gc
        _gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
            self.film_chunk = 16 if vram_gb >= 38.0 else (8 if vram_gb >= 18.0 else 4)
        else:
            self.film_chunk = 4

    @torch.no_grad()
    def _encode_latents(
        self,
        ps: Mapping[str, Any],
        rna_z: np.ndarray,
        priors: np.ndarray,
        gids: np.ndarray,
        *,
        ref_rna: Optional[np.ndarray] = None,
        ref_priors: Optional[np.ndarray] = None,
        ref_gids: Optional[np.ndarray] = None,
        h_anc_ref: str = "fit",
    ) -> Dict[str, Any]:
        model = ps["model"]
        device = self.device
        r_t = torch.from_numpy(rna_z).to(device)
        p_t = torch.from_numpy(priors).to(device)
        g_t = torch.from_numpy(gids).to(device)
        r_ref = torch.from_numpy(ref_rna).to(device) if ref_rna is not None else ps["r_fit_t"]
        p_ref = torch.from_numpy(ref_priors).to(device) if ref_priors is not None else ps["p_fit_t"]
        g_ref = torch.from_numpy(ref_gids).to(device) if ref_gids is not None else ps["g_fit_t"]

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
        d_acute_full = None
        if model.acute_feedback_head is not None and bool(model.acute_feedback_head.ready.item()):
            afh = model.acute_feedback_head
            cat_all_t = torch.arange(len(self.cat_site_keys), dtype=torch.long, device=device)
            r_clean_ac = torch.nan_to_num(r_t.float(), nan=0.0, posinf=0.0, neginf=0.0)
            raw_ac = torch.matmul(r_clean_ac, afh.w_acute)
            z_unc_ac = (raw_ac - afh.mu_fit[None, :]) / afh.sd_fit[None, :].clamp_min(1e-5)
            n_g_ac = afh.rna_g_means.shape[0]
            safe_g_ac = g_t.clamp(min=0, max=max(n_g_ac - 1, 0))
            known_ac = (g_t >= 0) & (g_t < n_g_ac) & afh.rna_g_has.index_select(0, safe_g_ac)
            # Strictly frozen FIT_1890 anchors (zero test-batch q_mu blending so B=1 == B=N).
            anc_ac = torch.where(known_ac[:, None], afh.rna_g_means.index_select(0, safe_g_ac), afh.mu_fit[None, :].expand_as(raw_ac))
            z_ws_ac = ((raw_ac - anc_ac) / afh.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
            du_ac, d_acute_full = afh.forward_catalogue(
                z_ws_ac,
                strict_contrast_only=afh.strict_contrast_only,
                scored_site_indices=cat_all_t,
                z_uncentered=z_unc_ac,
            )
            du_ac = du_ac.to(r_t.dtype)
            d_acute_full = d_acute_full.to(r_t.dtype)
            du_cond = du_cond + du_ac

        if model.lineage_encoder is not None:
            # Pass group_ids=None so NativeLineageEncoder never pools across test-batch rows (B=1 == B=N).
            c_film = model.lineage_encoder(
                r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref, group_ids=None, deterministic=True
            )
        else:
            c_film = delta_c
        samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

        bsz = r_t.shape[0]
        dp_post_par_all = None
        if model.prot_post_head is not None and ps["beta_p_sc"] is not None and bool(model.prot_post_head.ready.item()):
            # Strictly frozen FIT_1890 reference inside ComplexBufferingProteinHead (zero test-batch centering).
            dp_post_par_all = torch.cat(
                [model.prot_post_head(emb[s0:min(s0 + 512, bsz)], r_t[s0:min(s0 + 512, bsz)], g_t[s0:min(s0 + 512, bsz)])
                 for s0 in range(0, bsz, 512)],
                dim=0,
            )

        # Always anchor against strictly frozen FIT_1890 reference (never test-batch self-anchoring or EB blending).
        old_eb = bool(getattr(enc, "enable_unseen_eb_anchor", False))
        enc.enable_unseen_eb_anchor = False
        try:
            emb_w, dc_anc = enc.anchored(r_t, eff_p_t, g_t, r_ref, eff_p_ref, g_ref, deterministic=True)
        finally:
            enc.enable_unseen_eb_anchor = old_eb
        samp_res_anc = model.residual_sample(emb_w if model.config.use_emb_within else (emb_w + dc_anc))

        return {
            "emb": emb,
            "delta_c": delta_c,
            "u_steady": u_steady,
            "du_cond": du_cond,
            "d_acute_full": d_acute_full,
            "c_film": c_film,
            "samp_res": samp_res,
            "emb_within_anc": emb_w,
            "samp_res_anc": samp_res_anc,
            "dp_post_par_all": dp_post_par_all,
        }

    @staticmethod
    def _apply_orth_rms(prog: torch.Tensor, res_raw: torch.Tensor, q_cast: Optional[torch.Tensor], frac: float) -> torch.Tensor:
        if q_cast is None or frac <= 0.0:
            return torch.zeros_like(res_raw)
        rho_res = frac / (1.0 + frac)
        r_orth = res_raw - (res_raw @ q_cast) @ q_cast.T
        a_rms = prog.detach().square().mean(dim=-1, keepdim=True).sqrt()
        r_rms = (r_orth.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
        cap_res = rho_res * a_rms
        sc_res = cap_res * torch.tanh(r_rms / cap_res.clamp_min(1e-12)) / r_rms
        return torch.where(a_rms > 1e-12, r_orth * sc_res, torch.zeros_like(res_raw))

    def _predict_raw_dp_cached(self, rna_fit_z: np.ndarray) -> np.ndarray:
        n = len(rna_fit_z)
        act = self._pt_active
        decoded = np.full((n, len(self._pt_idx_c)), np.nan, dtype=np.float32)
        decoded[:, act] = (
            rna_fit_z[:, self._pt_idx_c[act]] * self._pt_coord["scale"][act] + self._pt_coord["mean"][act]
        )
        gm = self._pt_gm
        aligned = np.full((n, len(self._pt_t_axis)), np.nan, dtype=np.float32)
        aligned[:, gm] = decoded[:, self._pt_t_axis[gm]]
        obs = np.isfinite(aligned)
        pred_all = np.zeros((n, len(self.fref["parent_names"])), dtype=np.float32)
        avail = self._pt_avail
        tcols_av = self._pt_tcols[avail]
        pmeans_av = self._pt_pmeans[avail]
        cap = 16 if os.environ.get("EXP_SMOKE") == "1" else n
        for st in range(0, min(cap, n), 256):
            sp = min(st + 256, min(cap, n))
            raw_p = np.asarray(
                self._pt_predict_array(self._pt_teach, aligned[st:sp], obs[st:sp], np.repeat("<unknown>", sp - st)),
                dtype=np.float32,
            )
            pred_all[st:sp, avail] = raw_p[:, tcols_av] - pmeans_av
        return pred_all

    def _build_priors_and_dp_from_raw_dp(self, rna_fit_z: np.ndarray, raw_dp: np.ndarray, group_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        proj = self.proj
        # Strictly frozen FIT_1890 reference offset (zero test-batch mean centering so B=1 == B=N).
        dp_c = (raw_dp - proj.dp_global[None, :]).astype(np.float32)

        n = len(rna_fit_z)
        priors = np.empty((n, self._prior_dim), dtype=np.float32)
        for c0 in range(0, n, 4096):
            c1 = min(n, c0 + 4096)
            rz_sub = rna_fit_z[c0:c1]
            corum_ext = self._complex_rna_features(rz_sub, proj.complexes, proj.corum_gene_mean, proj.corum_gene_scale)
            pw_ext = np.hstack([
                np.asarray(proj.tfm.holoenzyme(rz_sub)[1], dtype=np.float32),
                np.asarray(proj.tfm.ligand_rec(rz_sub)[1], dtype=np.float32),
                np.asarray(proj.tfm.tf_footprint(rz_sub)[1], dtype=np.float32),
            ]).astype(np.float32)
            dp_proj_ext = (raw_dp[c0:c1] @ proj.v_dp).astype(np.float32)
            priors[c0:c1] = np.hstack([
                ((np.nan_to_num(pw_ext, nan=0.0, posinf=0.0, neginf=0.0) - proj.pw_mu) / proj.pw_sd * 1.0).astype(np.float32),
                ((np.nan_to_num(corum_ext, nan=0.0, posinf=0.0, neginf=0.0) - proj.co_mu) / proj.co_sd * 0.8).astype(np.float32),
                ((np.nan_to_num(dp_proj_ext, nan=0.0, posinf=0.0, neginf=0.0) - proj.dp_mu) / proj.dp_sd * 1.2).astype(np.float32),
            ]).astype(np.float32)
        return priors, dp_c.astype(np.float32)

    def _compute_seed_ext_calib(
        self,
        ps: Mapping[str, Any],
        rna_z: np.ndarray,
        f0_33k: np.ndarray,
        gids: np.ndarray,
    ) -> Dict[str, Any]:
        gids_arr = np.asarray(gids, dtype=np.int64)
        n_rows = len(gids_arr)
        has_ext_rows = (n_rows > 0) and bool((gids_arr >= 256).any())
        rtk_state = ps.get("rtk_state")
        site_ext_gate = ps.get("site_ext_gate")
        ood_state = ps.get("ood_state")
        alpha_ext = float(ps.get("alpha_ext_fit_loso", 1.0))
        alpha_dw_for_d = float(ps.get("alpha_dw_ext_for_d", 1.0))
        alpha_rtk_ext = float(ps.get("alpha_rtk_ext", 0.0))

        use_ext = has_ext_rows and (rtk_state is not None or site_ext_gate is not None or alpha_ext < 0.9999)
        if not use_ext:
            return {"use_ext": False, "alpha_ext": alpha_ext, "alpha_dw_for_d": alpha_dw_for_d, "alpha_rtk_ext": alpha_rtk_ext}

        is_ext = (gids_arr >= 256).astype(np.float32)[:, None]
        sg_vec = (
            np.asarray(site_ext_gate, dtype=np.float32)[None, :]
            if site_ext_gate is not None
            else np.ones((1, 33101), dtype=np.float32)
        )
        if rtk_state is not None and alpha_rtk_ext > 0.0:
            l_sc_np = ps["static_sc"].detach().cpu().numpy().astype(np.float32)
            d_rtk_y = _apply_pure_fit_erbb_rtk_readout_seed_frozen(
                rna_z, int(ps.get("seed_idx_0", 0)), l_sc_np, rtk_state
            )
            d_rtk_sh = (d_rtk_y / 0.25).astype(np.float32)
        else:
            d_rtk_y = None
            d_rtk_sh = None

        # Strictly frozen FIT_1890 scaling: zero test-batch SD/median variance adaptation so B=1 == B=N.
        m_var_1d = np.ones((n_rows, 1), dtype=np.float32)

        if ood_state is not None:
            g_ood = _compute_pure_fit_lineage_ood_gate_frozen(rna_z, gids_arr, ood_state)[:, None].astype(np.float32)
        else:
            g_ood = np.ones((n_rows, 1), dtype=np.float32)

        return {
            "use_ext": True,
            "is_ext": is_ext,
            "sg_vec": sg_vec,
            "m_var_1d": m_var_1d,
            "g_ood": g_ood,
            "d_rtk_y": d_rtk_y,
            "d_rtk_sh": d_rtk_sh,
            "alpha_ext": alpha_ext,
            "alpha_dw_for_d": alpha_dw_for_d,
            "alpha_rtk_ext": alpha_rtk_ext,
        }

    @torch.no_grad()
    def decode_cohort(
        self,
        rna_q_or_z: np.ndarray,
        gids: np.ndarray,
        *,
        is_direct_z: bool = False,
        batch_size: int = 128,
        ref_rna: Optional[np.ndarray] = None,
        ref_priors: Optional[np.ndarray] = None,
        ref_gids: Optional[np.ndarray] = None,
        h_anc_ref: str = "fit",
    ) -> Dict[str, np.ndarray]:
        """Single-pass exact float32 v2 decode returning Y_total, Y_total_133113, D_shared, F0, P_pathway, K_direct."""
        if is_direct_z:
            rna_z = np.asarray(rna_q_or_z, dtype=np.float32)
        else:
            rna_z = self.proj.quantile_to_fit_z(rna_q_or_z, within_cohort_center=False)

        n_rows = len(rna_z)
        gids = np.asarray(gids, dtype=np.int64)

        # Compute raw_dp ONCE per cohort from cached PROTEIN_TEACHER (0 disk re-reads!) -> F0 & priors/dp
        raw_dp = self._predict_raw_dp_cached(rna_z)
        f0_33k = (
            self.fref["F_mean"][None, :] + self.fref["F_beta"][None, :] * raw_dp[:, self.fref["site_parent_index"]]
        ).astype(np.float32)
        priors, dp = self._build_priors_and_dp_from_raw_dp(rna_z, raw_dp, gids)

        n_seeds = len(self.seeds)
        f33_acc = np.zeros((n_rows, 33101), dtype=np.float32)
        d33_acc = np.zeros((n_rows, 33101), dtype=np.float32)
        deff33_acc = np.zeros((n_rows, 33101), dtype=np.float32)
        y33_acc = np.zeros((n_rows, 33101), dtype=np.float32)
        dsh33_acc = np.zeros((n_rows, 33101), dtype=np.float32)
        y133_acc = np.zeros((n_rows, 133113), dtype=np.float32)
        kdir_acc = np.zeros((n_rows, 422), dtype=np.float32)
        ppath_acc = np.zeros((n_rows, 422), dtype=np.float32)

        dp_t_all = torch.from_numpy(dp).to(self.device)
        raw_dp_t_all = torch.from_numpy(raw_dp.astype(np.float32)).to(self.device)
        cat_pids_t = self.pack.parent_ids

        for ps in self.seeds:
            model = ps["model"]
            lat = self._encode_latents(
                ps, rna_z, priors, gids,
                ref_rna=ref_rna, ref_priors=ref_priors, ref_gids=ref_gids, h_anc_ref=h_anc_ref,
            )
            u_np = lat["u_steady"].cpu().numpy().astype(np.float32)
            du_np = lat["du_cond"].cpu().numpy().astype(np.float32)
            emb_w_np = lat["emb_within_anc"].cpu().numpy().astype(np.float32)
            sr_w_np = lat["samp_res_anc"].cpu().numpy().astype(np.float32)

            h_anc = self._transform_h((u_np + du_np).astype(np.float32), emb_w_np, sr_w_np, gids, ps["proj_state"])
            kdir_acc += self._pred_enz(h_anc, rna_z, ps["enzyme_bypass"]) / n_seeds
            w_hid = ps["enzyme_bypass"]["w_enz_hidden"].astype(np.float32)
            ppath_acc += (h_anc @ w_hid.T).astype(np.float32) / n_seeds

            g_dsh = float(ps["gamma_nn_dsh"])
            g_dw = float(ps["gamma_nn_dw"])
            ext_cal = self._compute_seed_ext_calib(ps, rna_z, f0_33k, gids)

            has_cond = bool(
                lat["delta_c"].ne(0).any().item()
                or lat["c_film"].ne(0).any().item()
                or lat["du_cond"].ne(0).any().item()
            )
            use_lin_film = model.lineage_encoder is not None
            frac_res = float(model.config.residual_fraction)
            dw_full = ps["delta_w"]
            gv_full = ps["gate_vec"]

            for r0 in range(0, n_rows, batch_size):
                r1 = min(r0 + batch_size, n_rows)
                d_st_full = torch.matmul(lat["u_steady"][r0:r1], ps["static_full"].T)
                if has_cond:
                    dc_parts_full = []
                    for s0 in range(r0, r1, self.film_chunk):
                        s1 = min(s0 + self.film_chunk, r1)
                        cf_sub = lat["c_film"][s0:s1]
                        du_sub = lat["du_cond"][s0:s1]
                        us_sub = lat["u_steady"][s0:s1]
                        h_in = ps["shallow_full"].unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                        h1, _ = model.site_tower.film1(h_in, cf_sub, enabled=True)
                        h2 = model.site_tower.attention.forward_all_sites(h1, self.pack)
                        h2, _ = model.site_tower.film2(h2, cf_sub, enabled=True)
                        l_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2) / 2.5, cf_sub, enabled=True)
                        delta_l_f = l_c.float() - ps["base_cond_full"].unsqueeze(0)
                        if ps["dl_offset_full"] is not None:
                            delta_l_f = delta_l_f - ps["dl_offset_full"]
                        active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                        delta_l_f = torch.where(active_row, delta_l_f, torch.zeros_like(delta_l_f))
                        u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                        dc_parts_full.append(torch.matmul(du_sub, ps["static_full"].T) + (u_for_dl[:, None, :] * delta_l_f).sum(dim=-1))
                    d_co_full = torch.cat(dc_parts_full, dim=0)
                else:
                    d_co_full = torch.zeros_like(d_st_full)

                if lat["d_acute_full"] is not None:
                    d_co_full = d_co_full + lat["d_acute_full"][r0:r1]
                prog_full = d_st_full + d_co_full

                # 1. Exact 33,101 scored sites (bit-identical to V2Runner.predict!)
                prog_sc = prog_full.index_select(1, self.sc_idx_t)
                res_raw_sc = torch.matmul(lat["samp_res"][r0:r1], ps["res_site_sc"].T) / math.sqrt(model.config.hidden_dim)
                res_sc = self._apply_orth_rms(prog_sc, res_raw_sc, ps["q_cast_sc"], frac_res)
                dsh_sc_np = (prog_sc + res_sc).cpu().numpy().astype(np.float32)

                df_sc = dp_t_all[r0:r1].index_select(1, ps["scored_pids"]) * ps["alpha_sc"][None, :]
                if lat["dp_post_par_all"] is not None and ps["beta_p_sc"] is not None:
                    df_sc = df_sc + lat["dp_post_par_all"][r0:r1].index_select(1, ps["scored_pids"]) * ps["beta_p_sc"][None, :]
                fn_sc_np = f0_33k[r0:r1] + df_sc.cpu().numpy().astype(np.float32)

                d_dw_np = ((h_anc[r0:r1] @ dw_full.T) * gv_full[None, :]).astype(np.float32)
                f0_sc_np = f0_33k[r0:r1]
                if ext_cal["use_ext"]:
                    is_b = ext_cal["is_ext"][r0:r1]
                    mv_b = ext_cal["m_var_1d"][r0:r1]
                    go_b = ext_cal["g_ood"][r0:r1]
                    sg_v = ext_cal["sg_vec"]
                    a_ext = ext_cal["alpha_ext"]
                    a_dw = ext_cal["alpha_dw_for_d"]
                    a_rtk = ext_cal["alpha_rtk_ext"]
                    rtk_y_b = ext_cal["d_rtk_y"][r0:r1] if ext_cal["d_rtk_y"] is not None else 0.0
                    rtk_sh_b = ext_cal["d_rtk_sh"][r0:r1] if ext_cal["d_rtk_sh"] is not None else 0.0
                    dsh_out_np = (dsh_sc_np + is_b * rtk_sh_b).astype(np.float32)
                    d_nn_in = (g_dsh * dsh_sc_np + g_dw * d_dw_np).astype(np.float32)
                    d_ext_gm = (mv_b * sg_v * (a_ext * (g_dsh * dsh_sc_np + a_dw * g_dw * d_dw_np) + a_rtk * rtk_y_b)).astype(np.float32)
                    d_gated_np = (is_b * d_ext_gm + (1.0 - is_b) * d_nn_in).astype(np.float32)
                    f_pred_np = (is_b * (f0_sc_np + go_b * (fn_sc_np - f0_sc_np)) + (1.0 - is_b) * fn_sc_np).astype(np.float32)
                    d_eff_np = (is_b * (go_b * d_ext_gm) + (1.0 - is_b) * d_nn_in).astype(np.float32)
                else:
                    f_pred_np = fn_sc_np
                    dsh_out_np = dsh_sc_np
                    d_gated_np = (g_dsh * dsh_sc_np + g_dw * d_dw_np).astype(np.float32)
                    d_eff_np = d_gated_np
                y_sc_np = (f_pred_np + d_eff_np).astype(np.float32)

                f33_acc[r0:r1] += f_pred_np / n_seeds
                d33_acc[r0:r1] += d_gated_np / n_seeds
                deff33_acc[r0:r1] += d_eff_np / n_seeds
                dsh33_acc[r0:r1] += dsh_out_np / n_seeds
                y33_acc[r0:r1] += y_sc_np / n_seeds

                # 2. Full 133,113 catalogue sites (exact decode_catalogue_sites_seed formula, with scored 33,101 overridden by exact Y_total!)
                res_raw_full = torch.matmul(lat["samp_res"][r0:r1], ps["res_site_full"].T) / math.sqrt(model.config.hidden_dim)
                res_full = self._apply_orth_rms(prog_full, res_raw_full, ps["q_cast_full"], frac_res)
                dsh_full = prog_full + res_full
                f0_cat = raw_dp_t_all[r0:r1].index_select(1, cat_pids_t)
                dp_cat = dp_t_all[r0:r1].index_select(1, cat_pids_t)
                df_full = f0_cat + dp_cat * ps["alpha_full"][None, :]
                if lat["dp_post_par_all"] is not None and ps["beta_p_full"] is not None:
                    df_full = df_full + lat["dp_post_par_all"][r0:r1].index_select(1, cat_pids_t) * ps["beta_p_full"][None, :]
                if ext_cal["use_ext"]:
                    is_t = torch.from_numpy(ext_cal["is_ext"][r0:r1]).to(self.device)
                    mv_t = torch.from_numpy(ext_cal["m_var_1d"][r0:r1]).to(self.device)
                    go_t = torch.from_numpy(ext_cal["g_ood"][r0:r1]).to(self.device)
                    sg_med = float(np.median(ext_cal["sg_vec"]))
                    f_full_t = is_t * (f0_cat + go_t * (df_full - f0_cat)) + (1.0 - is_t) * df_full
                    d_full_t = is_t * (go_t * mv_t * sg_med * float(ext_cal["alpha_ext"]) * g_dsh * dsh_full) + (1.0 - is_t) * (g_dsh * dsh_full)
                    y_full_np = (f_full_t + d_full_t).cpu().numpy().astype(np.float32)
                else:
                    y_full_np = (df_full + g_dsh * dsh_full).cpu().numpy().astype(np.float32)
                y133_acc[r0:r1] += y_full_np / n_seeds

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        # Align the 33,101 scored positions inside Y_total_133113 identically with Y_total
        y133_acc[:, self.sc_idx_np] = y33_acc
        return {
            "Y_total": y33_acc,
            "Y_total_133113": y133_acc,
            "D": d33_acc,
            "D_eff": deff33_acc,
            "F": f33_acc,
            "D_shared": d33_acc,
            "D_shared_raw": dsh33_acc,
            "F0": f0_33k,
            "P_pathway": ppath_acc,
            "K_direct": kdir_acc,
        }


def array_dist_sensors(arr: np.ndarray, row_chunk: int = 1024) -> Dict[str, Any]:
    total = int(arr.size)
    if total == 0:
        return {"mean": None, "std": None, "gt_6sd_fraction": 0.0, "gt_abs6_fraction": 0.0, "nan_fraction": 0.0}
    n_rows = arr.shape[0]
    n_fin = 0
    s1 = 0.0
    for r0 in range(0, n_rows, row_chunk):
        sub = arr[r0:min(r0 + row_chunk, n_rows)]
        m = np.isfinite(sub)
        cnt = int(m.sum())
        if cnt:
            n_fin += cnt
            s1 += float(np.where(m, sub, 0.0).sum(dtype=np.float64))
    nan_frac = round(float(1.0 - (n_fin / total)), 6)
    if n_fin == 0:
        return {"mean": None, "std": None, "gt_6sd_fraction": 0.0, "gt_abs6_fraction": 0.0, "nan_fraction": nan_frac}
    mu = s1 / n_fin
    s2 = 0.0
    for r0 in range(0, n_rows, row_chunk):
        sub = arr[r0:min(r0 + row_chunk, n_rows)]
        m = np.isfinite(sub)
        if m.any():
            d = np.where(m, sub.astype(np.float64) - mu, 0.0)
            s2 += float((d * d).sum(dtype=np.float64))
    sd = float(np.sqrt(max(0.0, s2 / n_fin)))
    thr6 = 6.0 * max(sd, 1e-8)
    c_6sd = 0
    c_abs6 = 0
    for r0 in range(0, n_rows, row_chunk):
        sub = arr[r0:min(r0 + row_chunk, n_rows)]
        m = np.isfinite(sub)
        if m.any():
            ab_mu = np.abs(sub - np.float32(mu))
            if sd > 1e-8:
                c_6sd += int((m & (ab_mu > thr6)).sum())
            c_abs6 += int((m & (np.abs(sub) > 6.0)).sum())
    gt6sd = (c_6sd / n_fin) if sd > 1e-8 else 0.0
    gt_abs6 = c_abs6 / n_fin
    return {
        "mean": round(mu, 5),
        "std": round(sd, 5),
        "gt_6sd_fraction": round(gt6sd, 6),
        "gt_abs6_fraction": round(gt_abs6, 6),
        "nan_fraction": nan_frac,
    }


def colwise_corr_median(pred: np.ndarray, ref_mrna: np.ndarray, col_chunk: int = 2048) -> Dict[str, Any]:
    """Low-RAM (<0.25 GB) column-chunked Pearson & Spearman median across columns with >=3 finite non-constant pairs."""
    if len(pred) < 3:
        return {"n_valid_cols": 0, "median_pearson": None, "median_spearman": None}
    pear_chunks: List[np.ndarray] = []
    spear_chunks: List[np.ndarray] = []
    n_cols = pred.shape[1]

    for c0 in range(0, n_cols, col_chunk):
        c1 = min(c0 + col_chunk, n_cols)
        p_sub = pred[:, c0:c1]
        r_sub = ref_mrna[:, c0:c1]
        m = np.isfinite(p_sub) & np.isfinite(r_sub)
        cnt = m.sum(axis=0)
        ok_cols = np.flatnonzero(cnt >= 3)
        if len(ok_cols) == 0:
            continue

        P = p_sub[:, ok_cols].astype(np.float64)
        R = r_sub[:, ok_cols].astype(np.float64)
        M = m[:, ok_cols]
        n_c = M.sum(axis=0)

        mp = np.where(M, P, 0.0).sum(axis=0) / n_c
        mr = np.where(M, R, 0.0).sum(axis=0) / n_c
        dp = np.where(M, P - mp[None, :], 0.0)
        dr = np.where(M, R - mr[None, :], 0.0)
        vp = (dp * dp).sum(axis=0)
        vr = (dr * dr).sum(axis=0)
        good = (vp > 1e-12) & (vr > 1e-12)
        if not good.any():
            continue
        pear_chunks.append((dp[:, good] * dr[:, good]).sum(axis=0) / np.sqrt(vp[good] * vr[good]))

        M_good = M[:, good]
        P_good = P[:, good]
        R_good = R[:, good]
        if M_good.all():
            rk_p = stats.rankdata(P_good, axis=0)
            rk_r = stats.rankdata(R_good, axis=0)
            dp_s = rk_p - rk_p.mean(axis=0, keepdims=True)
            dr_s = rk_r - rk_r.mean(axis=0, keepdims=True)
        else:
            rk_p = stats.rankdata(np.where(M_good, P_good, np.nan), axis=0, nan_policy="omit")
            rk_r = stats.rankdata(np.where(M_good, R_good, np.nan), axis=0, nan_policy="omit")
            n_g = M_good.sum(axis=0)
            mp_s = np.where(M_good, rk_p, 0.0).sum(axis=0) / n_g
            mr_s = np.where(M_good, rk_r, 0.0).sum(axis=0) / n_g
            dp_s = np.where(M_good, rk_p - mp_s[None, :], 0.0)
            dr_s = np.where(M_good, rk_r - mr_s[None, :], 0.0)
        vp_s = (dp_s * dp_s).sum(axis=0)
        vr_s = (dr_s * dr_s).sum(axis=0)
        ok_s = (vp_s > 1e-12) & (vr_s > 1e-12)
        if ok_s.any():
            spear_chunks.append((dp_s[:, ok_s] * dr_s[:, ok_s]).sum(axis=0) / np.sqrt(vp_s[ok_s] * vr_s[ok_s]))

    if not pear_chunks:
        return {"n_valid_cols": 0, "median_pearson": None, "median_spearman": None}
    pear_all = np.concatenate(pear_chunks)
    spear_all = np.concatenate(spear_chunks) if spear_chunks else np.array([])
    return {
        "n_valid_cols": int(len(pear_all)),
        "median_pearson": round(float(np.nanmedian(pear_all)), 5) if len(pear_all) else None,
        "median_spearman": round(float(np.nanmedian(spear_all)), 5) if len(spear_all) else None,
    }


def write_readout_h5(
    path: Path,
    dataset_name: str,
    mat: np.ndarray,
    sample_ids: np.ndarray,
    feature_keys: np.ndarray,
    gene_symbols: np.ndarray,
    is_enzyme: bool,
    attrs: Mapping[str, Any],
) -> Tuple[str, int]:
    dt_str = h5py.string_dtype("utf-8")
    n_r, n_c = mat.shape
    cs = (min(64, max(1, n_r)), min(4096, n_c))
    with h5py.File(path, "w") as hf:
        ds = hf.create_dataset(dataset_name, shape=(n_r, n_c), dtype=np.float32, chunks=cs, compression="gzip", compression_opts=1)
        for r0 in range(0, n_r, 1024):
            r1 = min(r0 + 1024, n_r)
            ds[r0:r1] = mat[r0:r1]
        hf.create_dataset("sample_ids", data=sample_ids.astype(object), dtype=dt_str)
        if is_enzyme:
            hf.create_dataset("enzyme_names", data=feature_keys.astype(object), dtype=dt_str)
            hf.create_dataset("hgnc_symbols", data=gene_symbols.astype(object), dtype=dt_str)
        else:
            hf.create_dataset("site_keys", data=feature_keys.astype(object), dtype=dt_str)
            hf.create_dataset("gene_symbols", data=gene_symbols.astype(object), dtype=dt_str)
        for k, v in attrs.items():
            hf.attrs[k] = v
    return sha256_file(path), int(path.stat().st_size)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-h5", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ws", type=Path, default=_scp2000_raw_cohorts_root())
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    if is_smoke and "_shard_" in args.shard_h5.name:
        for sib in sorted(args.shard_h5.parent.glob("wave*_shard_*.h5")):
            with sib.open("rb") as _sfh:
                _sfh.read(64)

    print(f"[AtlasV2Shard] Loading engine on {args.device} (threads={torch.get_num_threads()}, smoke={is_smoke})...", flush=True)
    engine = V2AtlasEngine(args.ws, CODE_ROOT, args.bundle, device_str=args.device)
    print(f"[AtlasV2Shard] Engine ready in {time.time() - t0:.1f}s (seeds={len(engine.seeds)})", flush=True)

    summary_rows: List[Dict[str, Any]] = []

    with h5py.File(args.shard_h5, "r") as shf:
        grp_cohorts = shf["cohorts"]
        ckeys = sorted(grp_cohorts.keys())
        if is_smoke:
            ckeys = ckeys[:1]

        n_total_c = len(ckeys)
        for ci, ck in enumerate(ckeys):
            tc = time.time()
            g = grp_cohorts[ck]
            cid = str(g.attrs["cohort_id"])
            modality = str(g.attrs["modality"])
            species = str(g.attrs["species"])
            is_direct_z = bool(g.attrs["is_direct_z"])
            n_input_raw = int(g.attrs["n_input_genes_raw"])
            raw_nan_frac = float(g.attrs["raw_input_nan_fraction"])
            in_path = str(g.attrs["input_path"])
            in_sha = str(g.attrs["input_sha256"])

            sids_raw = g["sample_ids"][:]
            sids = np.array([x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else str(x) for x in sids_raw], dtype=str)
            gids = np.asarray(g["gids"][:], dtype=np.int64)
            present_vocab_mask = np.asarray(g["present_vocab_mask"][:], dtype=bool)
            rna_q = np.asarray(g["rna_q"][:], dtype=np.float32)

            if is_smoke:
                n_keep = min(2, len(sids))
                sids = sids[:n_keep]
                gids = gids[:n_keep]
                rna_q = rna_q[:n_keep]

            c_out_dir = args.out / "cohorts" / modality / cid
            if (
                not is_smoke
                and (c_out_dir / "sensors_and_provenance.json").is_file()
                and (c_out_dir / "Y_total_133113.h5").is_file()
                and (c_out_dir / "D.h5").is_file()
            ):
                prev = json.loads((c_out_dir / "sensors_and_provenance.json").read_text(encoding="utf-8"))
                if prev.get("bundle_sha256") == engine.bundle_sha256 and "D" in prev.get("files", {}):
                    summary_rows.append(prev["summary_row"])
                    continue

            c_out_dir.mkdir(parents=True, exist_ok=True)
            out = engine.decode_cohort(rna_q, gids, is_direct_z=is_direct_z, batch_size=args.batch_size)

            uniq_gids = sorted(set(int(x) for x in gids.tolist()))
            gid_str = str(uniq_gids[0]) if len(uniq_gids) == 1 else f"{uniq_gids[0]}..{uniq_gids[-1]}({len(uniq_gids)})"

            common_attrs = {
                "cohort_id": cid,
                "modality": modality,
                "species": species,
                "bundle_sha256": engine.bundle_sha256,
                "git_commit": args.git_commit,
                "assigned_gid": gid_str,
                "uncentered": True,
                "dtype": "float32",
                "n_samples": int(len(sids)),
            }

            import gc
            # Distribution & variation sensors first so we can free 8GB Y_total_133113 immediately after disk write
            dist_sensors = {k: array_dist_sensors(v) for k, v in out.items()}

            enz_names_arr = np.asarray(engine.enzyme_names_422, dtype=str)
            file_records: Dict[str, Dict[str, Any]] = {}
            for fname, dname, fkeys, gsyms, is_enz in [
                ("Y_total_133113.h5", "Y_total_133113", engine.cat_site_keys, engine.cat_gene_symbols, False),
                ("Y_total.h5", "Y_total", engine.scored_site_keys, engine.scored_gene_symbols, False),
                ("D.h5", "D", engine.scored_site_keys, engine.scored_gene_symbols, False),
                ("D_shared.h5", "D_shared", engine.scored_site_keys, engine.scored_gene_symbols, False),
                ("F0.h5", "F0", engine.scored_site_keys, engine.scored_gene_symbols, False),
                ("P_pathway.h5", "P_pathway", enz_names_arr, engine.enzyme_hgnc_422, True),
                ("K_direct.h5", "K_direct", enz_names_arr, engine.enzyme_hgnc_422, True),
            ]:
                f_sha, f_bytes = write_readout_h5(
                    c_out_dir / fname, dname, out[dname], sids, fkeys, gsyms, is_enz, {**common_attrs, "readout": dname}
                )
                file_records[dname] = {"file": fname, "sha256": f_sha, "bytes": f_bytes}
                if dname == "Y_total_133113":
                    out.pop("Y_total_133113", None)
                    gc.collect()

            # Missing gene & enzyme accounting (Section 5)
            missing_vocab_genes = engine.proj.vocab[~present_vocab_mask].tolist()
            (c_out_dir / "missing_vocab_genes.txt").write_text("\n".join(missing_vocab_genes) + ("\n" if missing_vocab_genes else ""), encoding="utf-8")

            enz_vcols = engine.enzyme_vocab_cols_422
            enz_present_mask = np.array(
                [(vc >= 0 and bool(present_vocab_mask[vc])) for vc in enz_vcols], dtype=bool
            )
            missing_enz_hgnc = engine.enzyme_hgnc_422[~enz_present_mask].tolist()
            if len(sids) >= 2:
                n_var_ppath = int((np.nanstd(out["P_pathway"], axis=0) > 1e-6).sum())
                n_var_kdir = int((np.nanstd(out["K_direct"], axis=0) > 1e-6).sum())
            else:
                n_var_ppath = 0
                n_var_kdir = 0

            # Baseline correlations vs own mRNA / parent mRNA / F0 (Section 8.3)
            own_enz_mrna = np.full((len(sids), 422), np.nan, dtype=np.float32)
            valid_ec = np.array([(vc >= 0 and bool(present_vocab_mask[vc])) for vc in enz_vcols], dtype=bool)
            own_enz_mrna[:, valid_ec] = rna_q[:, enz_vcols[valid_ec]]

            corr_ppath_mrna = colwise_corr_median(out["P_pathway"], own_enz_mrna)
            corr_kdir_mrna = colwise_corr_median(out["K_direct"], own_enz_mrna)

            # Parent mRNA for 33,101 sites (keep NaN where parent gene not measured!)
            par_cols = engine.scored_parent_vocab_cols
            par_mrna = np.full((len(sids), 33101), np.nan, dtype=np.float32)
            valid_pc = np.array([(vc >= 0 and bool(present_vocab_mask[vc])) for vc in par_cols], dtype=bool)
            par_mrna[:, valid_pc] = rna_q[:, par_cols[valid_pc]]
            corr_dsh_par_mrna = colwise_corr_median(out["D_shared"], par_mrna)
            corr_dsh_f0 = colwise_corr_median(out["D_shared"], out["F0"])
            corr_ytot_f0 = colwise_corr_median(out["Y_total"], out["F0"])

            wall_c = round(time.time() - tc, 2)
            tot_bytes = sum(v["bytes"] for v in file_records.values())
            sum_row = {
                "cohort_id": cid,
                "modality": modality,
                "species": species,
                "assigned_gid": gid_str,
                "n_samples": int(len(sids)),
                "n_present_vocab_genes": int(present_vocab_mask.sum()),
                "n_missing_vocab_genes": int((~present_vocab_mask).sum()),
                "vocab_coverage": round(float(present_vocab_mask.mean()), 4),
                "raw_input_nan_fraction": raw_nan_frac,
                "n_present_enzymes_422": int(enz_present_mask.sum()),
                "n_missing_enzymes_422": int((~enz_present_mask).sum()),
                "n_varying_enzymes_P_pathway": n_var_ppath,
                "n_varying_enzymes_K_direct": n_var_kdir,
                "Y_total_mean": dist_sensors["Y_total"]["mean"],
                "Y_total_std": dist_sensors["Y_total"]["std"],
                "Y_total_gt6sd": dist_sensors["Y_total"]["gt_6sd_fraction"],
                "Y_total_nan": dist_sensors["Y_total"]["nan_fraction"],
                "D_mean": dist_sensors["D"]["mean"],
                "D_std": dist_sensors["D"]["std"],
                "D_gt6sd": dist_sensors["D"]["gt_6sd_fraction"],
                "D_shared_mean": dist_sensors["D_shared"]["mean"],
                "D_shared_std": dist_sensors["D_shared"]["std"],
                "D_shared_gt6sd": dist_sensors["D_shared"]["gt_6sd_fraction"],
                "P_pathway_mean": dist_sensors["P_pathway"]["mean"],
                "P_pathway_std": dist_sensors["P_pathway"]["std"],
                "K_direct_mean": dist_sensors["K_direct"]["mean"],
                "K_direct_std": dist_sensors["K_direct"]["std"],
                "med_r_ppath_mrna": corr_ppath_mrna["median_pearson"],
                "med_rho_ppath_mrna": corr_ppath_mrna["median_spearman"],
                "med_r_KDIR_mrna": corr_kdir_mrna["median_pearson"],
                "med_r_Dshared_parent_mrna": corr_dsh_par_mrna["median_pearson"],
                "med_rho_Dshared_parent_mrna": corr_dsh_par_mrna["median_spearman"],
                "med_r_Dshared_F0": corr_dsh_f0["median_pearson"],
                "med_r_Ytotal_F0": corr_ytot_f0["median_pearson"],
                "total_h5_bytes": tot_bytes,
                "wall_s": wall_c,
            }
            summary_rows.append(sum_row)

            prov = {
                "cohort_id": cid,
                "modality": modality,
                "species": species,
                "bundle_path": str(args.bundle),
                "bundle_sha256": engine.bundle_sha256,
                "git_commit": args.git_commit,
                "assigned_gid": gid_str,
                "uncentered": True,
                "dtype": "float32",
                "input_path": in_path,
                "input_sha256": in_sha,
                "n_samples": int(len(sids)),
                "n_input_genes_raw": n_input_raw,
                "missingness": {
                    "n_present_vocab_genes": int(present_vocab_mask.sum()),
                    "n_missing_vocab_genes": int((~present_vocab_mask).sum()),
                    "vocab_coverage_fraction": round(float(present_vocab_mask.mean()), 6),
                    "raw_input_nan_fraction": raw_nan_frac,
                    "missing_vocab_genes_file": "missing_vocab_genes.txt",
                    "n_present_enzymes_422": int(enz_present_mask.sum()),
                    "n_missing_enzymes_422": int((~enz_present_mask).sum()),
                    "missing_enzymes_422_hgnc": missing_enz_hgnc,
                },
                "sensors": {
                    "distributions": dist_sensors,
                    "n_varying_enzymes_422_P_pathway": n_var_ppath,
                    "n_varying_enzymes_422_K_direct": n_var_kdir,
                    "correlations_vs_baselines": {
                        "P_pathway_vs_own_mrna": corr_ppath_mrna,
                        "K_direct_vs_own_mrna": corr_kdir_mrna,
                        "D_shared_vs_parent_mrna": corr_dsh_par_mrna,
                        "D_shared_vs_F0": corr_dsh_f0,
                        "Y_total_vs_F0": corr_ytot_f0,
                    },
                },
                "files": file_records,
                "summary_row": sum_row,
            }
            (c_out_dir / "sensors_and_provenance.json").write_text(
                json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            readme_lines = [
                f"# SCP2000 Atlas v2 Cohort: `{cid}`",
                "",
                f"- **Modality**: `{modality}` (`species={species}`)",
                f"- **Samples / States**: `{len(sids)}`",
                f"- **Assigned Group ID (`gid`)**: `{gid_str}`",
                f"- **Frozen v2 Bundle SHA-256**: `{engine.bundle_sha256}`",
                f"- **Decode Code Commit**: `{args.git_commit}`",
                f"- **Centering & Precision**: Uncentered log2 scale (`float32`)",
                f"- **Source Input Path**: `{in_path}` (`sha256={in_sha[:16]}...`)",
                f"- **Input Coverage**: `{int(present_vocab_mask.sum())} / 19,938` vocabulary genes (`{present_vocab_mask.mean():.2%}`); "
                f"missing `{int((~present_vocab_mask).sum())}` genes (listed in `missing_vocab_genes.txt`); "
                f"matched enzyme transcripts `{int(enz_present_mask.sum())} / 422` (missing `{int((~enz_present_mask).sum())}`: `{', '.join(missing_enz_hgnc[:15])}{'...' if len(missing_enz_hgnc) > 15 else ''}`)",
                "",
                "## Readout Files & Sensors",
                "",
                "| Readout | File | Shape | Mean | Std | >6 SD Rate | NaN Rate |",
                "|---|---|---|---:|---:|---:|---:|",
                f"| `Y_total` | `Y_total.h5` | `({len(sids)}, 33101)` | {dist_sensors['Y_total']['mean']} | {dist_sensors['Y_total']['std']} | {dist_sensors['Y_total']['gt_6sd_fraction']} | {dist_sensors['Y_total']['nan_fraction']} |",
                f"| `Y_total_133113` | `Y_total_133113.h5` | `({len(sids)}, 133113)` | {dist_sensors['Y_total_133113']['mean']} | {dist_sensors['Y_total_133113']['std']} | {dist_sensors['Y_total_133113']['gt_6sd_fraction']} | {dist_sensors['Y_total_133113']['nan_fraction']} |",
                f"| `D` | `D.h5` | `({len(sids)}, 33101)` | {dist_sensors['D']['mean']} | {dist_sensors['D']['std']} | {dist_sensors['D']['gt_6sd_fraction']} | {dist_sensors['D']['nan_fraction']} |",
                f"| `D_shared` | `D_shared.h5` | `({len(sids)}, 33101)` | {dist_sensors['D_shared']['mean']} | {dist_sensors['D_shared']['std']} | {dist_sensors['D_shared']['gt_6sd_fraction']} | {dist_sensors['D_shared']['nan_fraction']} |",
                f"| `F0` | `F0.h5` | `({len(sids)}, 33101)` | {dist_sensors['F0']['mean']} | {dist_sensors['F0']['std']} | {dist_sensors['F0']['gt_6sd_fraction']} | {dist_sensors['F0']['nan_fraction']} |",
                f"| `P_pathway` | `P_pathway.h5` | `({len(sids)}, 422)` | {dist_sensors['P_pathway']['mean']} | {dist_sensors['P_pathway']['std']} | {dist_sensors['P_pathway']['gt_6sd_fraction']} | {dist_sensors['P_pathway']['nan_fraction']} |",
                f"| `K_direct` | `K_direct.h5` | `({len(sids)}, 422)` | {dist_sensors['K_direct']['mean']} | {dist_sensors['K_direct']['std']} | {dist_sensors['K_direct']['gt_6sd_fraction']} | {dist_sensors['K_direct']['nan_fraction']} |",
                "",
                f"- **Active Varying Enzymes (`std > 1e-6`)**: `P_pathway={n_var_ppath}/422`, `K_direct={n_var_kdir}/422`",
                f"- **Baseline Median Correlations**: `r(P_pathway, own mRNA)={corr_ppath_mrna['median_pearson']}`, "
                f"`r(D_shared, parent mRNA)={corr_dsh_par_mrna['median_pearson']}`, `r(D_shared, F0)={corr_dsh_f0['median_pearson']}`",
            ]
            (c_out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

            if ci % 10 == 0 or ci == n_total_c - 1:
                log_sensor(
                    ci,
                    n_samples=len(sids),
                    vocab_cov=float(present_vocab_mask.mean()),
                    y_std=float(dist_sensors["Y_total"]["std"] or 0.0),
                    dsh_std=float(dist_sensors["D_shared"]["std"] or 0.0),
                    ppath_std=float(dist_sensors["P_pathway"]["std"] or 0.0),
                    var_enz=n_var_ppath,
                )
                print(
                    f"[{ci+1}/{n_total_c}] {cid} ({modality}, n={len(sids)}, gid={gid_str}) -> "
                    f"{tot_bytes/1e6:.1f} MB in {wall_c:.1f}s | cov={present_vocab_mask.mean():.2%} var_enz={n_var_ppath}/422",
                    flush=True,
                )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(args.out / "SHARD_SUMMARY.tsv", sep="\t", index=False)

    metrics = {
        "n_cohorts_done": int(len(df_sum)),
        "n_samples_done": int(df_sum["n_samples"].sum()) if len(df_sum) else 0,
        "median_vocab_coverage": round(float(df_sum["vocab_coverage"].median()), 4) if len(df_sum) else 0.0,
        "max_Y_total_nan": float(df_sum["Y_total_nan"].max()) if len(df_sum) else 0.0,
        "median_Y_total_gt6sd": round(float(df_sum["Y_total_gt6sd"].median()), 6) if len(df_sum) else 0.0,
        "median_varying_enzymes_P_pathway": float(df_sum.loc[df_sum["n_samples"] >= 2, "n_varying_enzymes_P_pathway"].median()) if (len(df_sum) and (df_sum["n_samples"] >= 2).any()) else 422.0,
        "total_h5_gb": round(float(df_sum["total_h5_bytes"].sum()) / 1e9, 3) if len(df_sum) else 0.0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[AtlasV2Shard] ALL DONE: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
