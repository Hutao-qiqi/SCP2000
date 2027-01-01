#!/usr/bin/env python3
"""Provide a shared loader for frozen ensemble bundles and checkpoint overrides with deterministic float32 execution.

Supports both release-bundle and frozen-ensemble schemas, attaches OmniPath and SIGNOR prior graphs, and caches training-split neural states without reading sealed holdouts. This infrastructure ensures reproducible model initialization and strict train-evaluation separation across downstream kinase perturbation analyses.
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

import csv
import dataclasses
import hashlib
import json
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WS = _scp2000_raw_cohorts_root()
V2_BULK = (Path(__file__).resolve().parents[4] / "src")
if str(V2_BULK) not in sys.path:
    sys.path.insert(0, str(V2_BULK))

from shared_program import curriculum as C
from shared_program.phase22_post_backbone import (
    ForwardDrugPerturbationHead,
    build_named_enzyme_vocab_and_substrate_matrix,
    fit_sentinel_assimilation_model,
    transform_neural_hidden,
)
from shared_program.phase24_sc_drug_and_rtk import (
    build_universal_omnipath_substrate_mask,
    build_universal_signor_cascade_graph,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_phase22_from_frozen_p21 import extract_pure_neural_states_and_preds
from shared_program.scripts.build_v2_frozen_release_bundle import (
    _compute_fit_benchmarkin_bases,
    _fit_empirical_fit_s0_assimilation_prior,
    _select_consensus_fit_sentinels,
)

DEFAULT_BUNDLE = (
    _scp2000_interm_path(WS, "experiments/expert_runs", "exp_v2_20261126_200857_p24_eval_b2_lean_g4/p24_full_3s/UNIFIED_V2_RELEASE_BUNDLE.pt")
)


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def load_ds_and_proj(ws: Path = WS) -> Tuple[C.PreparedDataset, G4.ExternalPriorProjector]:
    ds = C.load_curriculum_dataset(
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
            multidomain_mode="stage2_merge",
            enable_phase21_full_data=True,
        ),
    )
    proj = G4.ExternalPriorProjector(ws, ds)
    return ds, proj


def _build_acc_to_gene(ws: Path) -> Dict[str, str]:
    uniprot_path = ws / "reference/uniprot_reviewed_human.tsv"
    acc_to_gene: Dict[str, str] = {}
    with uniprot_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()
    return acc_to_gene


@torch.no_grad()
def load_v2_bundle_and_seeds(
    bundle_path: Optional[Path],
    ckpts: Optional[Sequence[Path]],
    ds: C.PreparedDataset,
    device: torch.device,
    *,
    ws: Path = WS,
    cache_dir: Optional[Path] = None,
    k_max_sentinel: int = 50,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Load either scp2000_frozen_ensemble.pt or UNIFIED_V2_RELEASE_BUNDLE.pt (+ optional --ckpts override)."""
    if bundle_path is None:
        bundle_path = DEFAULT_BUNDLE
    bundle_path = Path(bundle_path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    b_ld = torch.load(bundle_path, map_location="cpu", weights_only=False)
    is_frozen_schema = "model_state_dict" in b_ld["seeds"][0]

    if is_frozen_schema and not ckpts:
        from shared_program.scripts.run_v2_final_release_eval import load_frozen_v2_bundle
        bundle, p22_seeds = load_frozen_v2_bundle(bundle_path, ds, device, ws=ws, require_production=False)
        # Ensure sentinel k_max >= k_max_sentinel if requested
        if len(bundle.get("locked_global_sentinels_top20", [])) < k_max_sentinel:
            _attach_fit_sentinel_and_bases(
                bundle, p22_seeds, ds, ws=ws, cache_dir=cache_dir,
                bundle_tag=sha256_short(bundle_path), k_max=k_max_sentinel,
            )
        return bundle, p22_seeds

    # UNIFIED_V2_RELEASE_BUNDLE.pt path (or explicit --ckpts override)
    enzyme_names = list(b_ld.get("kinase_names", []))
    acc_to_gene = _build_acc_to_gene(ws)
    kin404_df = pd.read_csv(ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv", sep="\t")
    kinases_404 = kin404_df["kinase_404_name"].astype(str).str.strip().tolist()
    s3_mod = G4._load_mod("_s3_v2_helper", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    _, signed_sub_mat = build_named_enzyme_vocab_and_substrate_matrix(
        kinases_404, ds.scored_site_keys, ds.scored_tiers, maps["kin_edges"], maps["site_keys"][:33101], acc_to_gene
    )
    kin_inhib_mask = np.maximum(signed_sub_mat, 0.0).astype(np.float32)
    signor_graph = b_ld.get("signor_graph") or build_universal_signor_cascade_graph(ws, enzyme_names)
    omnipath_mask = b_ld.get("omnipath_mask")
    if omnipath_mask is None:
        omnipath_mask, _ = build_universal_omnipath_substrate_mask(
            ws, enzyme_names, ds.scored_site_keys, kin_inhib_mask, acc_to_gene
        )
    else:
        omnipath_mask = np.asarray(omnipath_mask, dtype=np.float32)

    bundle_tag = sha256_short(bundle_path)
    st_cache_p = (cache_dir / f"fit_states_{bundle_tag}.pt") if (cache_dir is not None and not ckpts) else None
    st_cached = torch.load(st_cache_p, map_location="cpu", weights_only=False) if (st_cache_p is not None and st_cache_p.is_file()) else None
    st_to_save = [] if (st_cache_p is not None and st_cached is None) else None

    p22_seeds: List[Dict[str, Any]] = []
    ckpt_list = list(ckpts) if ckpts else []
    for idx_0, sdict in enumerate(b_ld["seeds"]):
        cp_s = Path(ckpt_list[idx_0]) if idx_0 < len(ckpt_list) else Path(sdict["ckpt_path"])
        if not cp_s.exists():
            cp_s = ws / str(sdict["ckpt_path"])
        sb_s = G4.load_v2_model(cp_s, ds, device)
        _zb_s = bool(sdict.get("drug_zero_baseline", False))
        dh_s = ForwardDrugPerturbationHead(
            n_kinases=len(enzyme_names), n_scored_sites=len(ds.scored_site_keys), zero_baseline=_zb_s
        ).to(device)
        dh_s.set_kinase_substrate_mask(omnipath_mask if _zb_s else kin_inhib_mask)
        dh_s.load_state_dict(sdict["drug_head_state_dict"], strict=False)
        dh_s.eval()

        dw_f32 = np.asarray(sdict["delta_w"], dtype=np.float32)
        gv_f32 = np.asarray(sdict["gate_vec"], dtype=np.float32)
        if st_cached is not None and idx_0 < len(st_cached):
            st_i = st_cached[idx_0]
            fit_d_p22 = st_i["fit_d_p22"]
            fit_fnew = st_i["fit_fnew"]
            fit_u_prog = st_i["fit_u_prog"]
        else:
            fit_nn_s = extract_pure_neural_states_and_preds(
                sb_s, ds, ds.fit_rna, ds.fit_priors, ds.fit_delta_protein, ds.fit_F0, ds.fit_group_ids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            h_fit_anc_s = transform_neural_hidden(
                fit_nn_s["u_prog"], fit_nn_s["emb_within"], fit_nn_s["samp_res"], ds.fit_group_ids, sdict["proj_state"]
            )
            fit_d_p22 = (fit_nn_s["D_shared"] + (h_fit_anc_s @ dw_f32.T) * gv_f32[None, :]).astype(np.float32)
            fit_fnew = fit_nn_s["Fnew"]
            fit_u_prog = fit_nn_s["u_prog"]
            if st_to_save is not None:
                st_to_save.append({"fit_d_p22": fit_d_p22, "fit_fnew": fit_fnew, "fit_u_prog": fit_u_prog})
        if device.type == "cuda":
            torch.cuda.empty_cache()

        p22_seeds.append({
            "seed_idx_0": idx_0,
            "ckpt_path": str(cp_s),
            "base_sb": sb_s,
            "proj_state": sdict["proj_state"],
            "delta_w": dw_f32,
            "gate_vec": gv_f32,
            "gamma_nn_dsh": float(sdict["gamma_nn_dsh"]),
            "gamma_nn_dw": float(sdict["gamma_nn_dw"]),
            "alpha_ext_fit_loso": float(sdict.get("alpha_ext_fit_loso", b_ld.get("alpha_ext_fit_loso", 1.0))),
            "alpha_dw_ext_for_d": float(sdict.get("alpha_dw_ext_for_d", 0.25)),
            "alpha_rtk_ext": float(sdict.get("alpha_rtk_ext", 0.0)),
            "site_ext_gate": sdict.get("site_ext_gate", b_ld.get("site_ext_gate")),
            "ood_state": sdict.get("ood_state", b_ld.get("ood_state")),
            "rtk_state": sdict.get("rtk_state", b_ld.get("rtk_state")),
            "enzyme_bypass": sdict["enzyme_bypass"],
            "drug_head": dh_s,
            "fit_d_p22": fit_d_p22,
            "fit_fnew": fit_fnew,
            "fit_u_prog": fit_u_prog,
        })
    if st_to_save is not None and st_cache_p is not None:
        st_cache_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(st_to_save, st_cache_p)

    bundle: Dict[str, Any] = {
        "schema": b_ld.get("schema", "unified"),
        "winner_name": b_ld.get("winner_name", "unknown"),
        "bundle_path": str(bundle_path),
        "bundle_sha16": sha256_short(bundle_path),
        "enzyme_names_422": enzyme_names,
        "alpha_ext_fit_loso": float(b_ld.get("alpha_ext_fit_loso", 1.0)),
        "signor_graph": signor_graph,
        "omnipath_mask": omnipath_mask,
        "kin_inhib_mask": kin_inhib_mask,
        "signed_sub_mat": signed_sub_mat,
    }
    _attach_fit_sentinel_and_bases(
        bundle, p22_seeds, ds, ws=ws, cache_dir=cache_dir,
        bundle_tag=bundle["bundle_sha16"], k_max=k_max_sentinel,
    )
    return bundle, p22_seeds


def _attach_fit_sentinel_and_bases(
    bundle: Dict[str, Any],
    p22_seeds: List[Dict[str, Any]],
    ds: C.PreparedDataset,
    *,
    ws: Path,
    cache_dir: Optional[Path],
    bundle_tag: str,
    k_max: int = 50,
) -> None:
    cache_file = (cache_dir / f"fit_aux_{bundle_tag}_k{k_max}.pt") if cache_dir is not None else None
    if cache_file is not None and cache_file.is_file():
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        for si, ps in enumerate(p22_seeds):
            ps["assim_global"] = cached["seed_assim_global"][si]
            ps["assim_rppa"] = cached["seed_assim_rppa"][si]
        bundle["assim_v1_fit_emp24"] = cached["assim_v1_fit_emp24"]
        bundle["locked_global_sentinels"] = cached["locked_global_sentinels"]
        bundle["locked_rppa_sentinels"] = cached["locked_rppa_sentinels"]
        bundle["benchmarkin_fit_bases"] = cached["benchmarkin_fit_bases"]
        return

    rppa_npz_p = ws / "experiments/bulk/v2_phase21_rppa772_cache_20261125/phase21_full_human_cache.npz"
    rppa_z = np.load(rppa_npz_p, allow_pickle=True) if rppa_npz_p.is_file() else None
    rppa_cand_mask = (rppa_z["rppa_ab_to_scored"].sum(axis=0) > 0) if rppa_z is not None else None

    seed_ag, seed_ar = [], []
    for ps in p22_seeds:
        l_s = ps["base_sb"]["static_sc"].detach().cpu().numpy().astype(np.float32)
        ag = fit_sentinel_assimilation_model(
            ps["fit_u_prog"], ps["fit_d_p22"], ds.fit_ptm, ps["fit_fnew"],
            ds.fit_mask, ds.fit_studies, l_s, ds.scored_tiers,
            candidate_site_mask=None, k_max=k_max,
        )
        ar = fit_sentinel_assimilation_model(
            ps["fit_u_prog"], ps["fit_d_p22"], ds.fit_ptm, ps["fit_fnew"],
            ds.fit_mask, ds.fit_studies, l_s, ds.scored_tiers,
            candidate_site_mask=rppa_cand_mask, k_max=k_max,
        )
        ps["assim_global"] = ag
        ps["assim_rppa"] = ar
        seed_ag.append(ag)
        seed_ar.append(ar)

    locked_global = _select_consensus_fit_sentinels(seed_ag, ds.scored_tiers, ds.fit_mask, candidate_site_mask=None, k_max=k_max)
    locked_rppa = _select_consensus_fit_sentinels(seed_ar, ds.scored_tiers, ds.fit_mask, candidate_site_mask=rppa_cand_mask, k_max=min(k_max, 20))
    assim_v1 = _fit_empirical_fit_s0_assimilation_prior(ds, rank_k=24)
    bm_bases = _compute_fit_benchmarkin_bases(p22_seeds, ds, smoke=False)

    bundle["assim_v1_fit_emp24"] = assim_v1
    bundle["locked_global_sentinels"] = locked_global
    bundle["locked_rppa_sentinels"] = locked_rppa
    bundle["benchmarkin_fit_bases"] = bm_bases

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "seed_assim_global": seed_ag,
            "seed_assim_rppa": seed_ar,
            "assim_v1_fit_emp24": assim_v1,
            "locked_global_sentinels": locked_global,
            "locked_rppa_sentinels": locked_rppa,
            "benchmarkin_fit_bases": bm_bases,
        }, cache_file)
