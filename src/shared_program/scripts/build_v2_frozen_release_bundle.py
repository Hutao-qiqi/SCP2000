#!/usr/bin/env python3
"""Assembles an immutable multi-seed ensemble bundle containing trained shared-program weights,
code SHA-256 digests, calibration scalars, noise-gene masks, consensus sentinel rankings,
and fitted assimilation priors. It consumes three seed checkpoints and optional post-
backbone release artifacts without touching sealed holdout datasets. Freezing all inference
state ensures zero-refit reproducibility and eliminates post-hoc leakage during downstream
evaluation.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import numpy as np
import pandas as pd
import torch

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

from shared_program import curriculum as C
from shared_program.final_release_guard import SealedHoldoutZeroTouchAuditor, sha256_file
from shared_program.phase22_post_backbone import (
    ENZYME_HGNC_MAP_PATH,
    ForwardDrugPerturbationHead,
    build_named_enzyme_vocab_and_substrate_matrix,
    fit_named_enzyme_bypass_head,
    fit_sentinel_assimilation_model,
    load_enzyme_hgnc_map,
    predict_named_enzyme_bypass,
    transform_neural_hidden,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_phase22_23_unified_pipeline import (
    build_and_train_phase22_23_seed,
    solve_pure_fit_loso_external_alpha,
)
from shared_program.scripts.run_phase22_from_frozen_p21 import extract_pure_neural_states_and_preds
from shared_program.switches import deterministic_svd_lowrank


SENTINEL_K_GRID = (0, 3, 6, 12, 20)


def _git_head_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _collect_code_sha256s(pkg_dir: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        out[p.relative_to(pkg_dir.parent).as_posix()] = sha256_file(p)
    return out


def _export_noise_gene_mask_table(out_path: Path, rna_keys: Sequence[str]) -> Dict[str, int]:
    from shared_program.phase24_surgical_fixes import build_noise_gene_keep_mask

    keep_mask, masked_list = build_noise_gene_keep_mask(rna_keys)
    rows = []
    for idx_g, (g, kp) in enumerate(zip(rna_keys, keep_mask.tolist())):
        rows.append({
            "gene_col_idx": idx_g,
            "gene_symbol": str(g),
            "kept_in_encoder": bool(kp),
            "masked_as_contamination": not bool(kp),
        })
    pd.DataFrame(rows).to_csv(out_path, sep="\t", index=False)
    return {
        "total_genes": len(rna_keys),
        "kept_genes": int(keep_mask.sum()),
        "masked_genes": int((~keep_mask).sum()),
        "masked_genes_list_count": len(masked_list),
    }


def _select_consensus_fit_sentinels(
    assim_seeds: Sequence[Mapping[str, Any]],
    scored_tiers: Sequence[str],
    fit_mask: np.ndarray,
    *,
    candidate_site_mask: Optional[np.ndarray] = None,
    k_max: int = 20,
) -> List[int]:
    """Select deterministic consensus top-20 sentinel sites strictly on FIT by summing D-optimal info gain across seeds."""
    n_s = np.asarray(fit_mask, dtype=bool).sum(axis=0).astype(np.float64)
    is_s0 = np.array([str(t) == "S0" for t in scored_tiers], dtype=bool)
    elig = is_s0 & (n_s >= 80)
    if candidate_site_mask is not None:
        elig = elig & np.asarray(candidate_site_mask, dtype=bool)
        if int(elig.sum()) < k_max:
            elig = is_s0 & np.asarray(candidate_site_mask, dtype=bool) & (n_s >= 10)
    cand_idxs = np.flatnonzero(elig).tolist()

    post_covs = [np.asarray(am["sigma_u"], dtype=np.float64).copy() for am in assim_seeds]
    l_mats = [np.asarray(am["l_static"], dtype=np.float64) for am in assim_seeds]
    sig2s = [np.asarray(am["sigma2_s"], dtype=np.float64) for am in assim_seeds]

    selected: List[int] = []
    used = set()
    for _ in range(min(int(k_max), len(cand_idxs))):
        rem = [c for c in cand_idxs if c not in used]
        if not rem:
            break
        gain_sum = np.zeros((len(rem),), dtype=np.float64)
        for lm, pc, s2 in zip(l_mats, post_covs, sig2s):
            lr = lm[rem]
            vp = np.einsum("mk,kl,ml->m", lr, pc, lr)
            gain_sum += np.log1p(np.maximum(vp, 0.0) / np.maximum(s2[rem], 1e-6))
        chosen = rem[int(np.argmax(gain_sum))]
        selected.append(int(chosen))
        used.add(int(chosen))
        for si in range(len(post_covs)):
            lc = l_mats[si][chosen]
            pcl = post_covs[si] @ lc
            den = float(sig2s[si][chosen] + np.dot(lc, pcl))
            post_covs[si] = post_covs[si] - np.outer(pcl, pcl) / max(den, 1e-12)
    return selected


def _fit_empirical_fit_s0_assimilation_prior(
    ds: C.PreparedDataset,
    *,
    rank_k: int = 24,
) -> Dict[str, np.ndarray]:
    """Fit a pure-FIT 24-D empirical S0 covariance basis `(sigma_u, sigma2_s, l_static)` for fair `v1` sentinel assimilation."""
    obs = np.asarray(ds.fit_mask, dtype=bool) & np.isfinite(ds.fit_ptm)
    is_s0 = np.array([str(t) == "S0" for t in ds.scored_tiers], dtype=bool)
    yd = np.where(obs, (ds.fit_ptm - ds.fit_F0).astype(np.float32), 0.0)
    for st in np.unique(ds.fit_studies):
        sel = ds.fit_studies == st
        ms = obs[sel]
        yd[sel] = np.where(ms, yd[sel] - yd[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
    yd[:, ~is_s0] = 0.0
    q_eff = min(int(rank_k), max(2, len(yd) - 2))
    u_q, s_q, v_q = deterministic_svd_lowrank(torch.from_numpy(yd), q=q_eff, niter=3, seed=20261127)
    n_f = max(float(len(yd)), 1.0)
    l_emp = (v_q.numpy() * (s_q.numpy() / np.sqrt(n_f))[None, :]).astype(np.float32)
    u_emp = (u_q.numpy() * np.sqrt(n_f)).astype(np.float32)
    d_rec = u_emp @ l_emp.T
    am = fit_sentinel_assimilation_model(
        u_emp, d_rec, ds.fit_ptm, ds.fit_F0, obs, ds.fit_studies, l_emp, ds.scored_tiers, k_max=20
    )
    return {
        "sigma_u": am["sigma_u"].astype(np.float32),
        "sigma2_s": am["sigma2_s"].astype(np.float32),
        "l_static": am["l_static"].astype(np.float32),
    }


def _compute_fit_benchmarkin_bases(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    *,
    smoke: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract FIT-locked dynamic site SVD bases (`24 / 48 / 64`) so `PRIDE.PXD015943` never needs `VAL` rows."""
    n_sc = len(ds.scored_site_keys)
    if smoke:
        rng = np.random.default_rng(20261127)
        q64 = np.linalg.qr(rng.standard_normal((n_sc, 64)).astype(np.float32))[0].astype(np.float32)
        return {
            "v2_D_basis_r24": q64[:, :24].copy(),
            "v2_D_basis_r48": q64[:, :48].copy(),
            "v2_D_basis_r64": q64.copy(),
            "F0_basis_r24": q64[:, :24].copy(),
            "F0_basis_r64": q64.copy(),
        }

    d_fit_ens = np.mean([ps["fit_d_p22"].astype(np.float32) for ps in p22_seeds], axis=0)
    d_c = d_fit_ens - d_fit_ens.mean(axis=0, keepdims=True)
    _, _, v_v2 = deterministic_svd_lowrank(torch.from_numpy(d_c), q=64, niter=4, seed=20262701)
    v2_b64 = v_v2.numpy().astype(np.float32)

    f0_c = ds.fit_F0.astype(np.float32) - ds.fit_F0.astype(np.float32).mean(axis=0, keepdims=True)
    _, _, v_f0 = deterministic_svd_lowrank(torch.from_numpy(f0_c), q=64, niter=4, seed=20262702)
    f0_b64 = v_f0.numpy().astype(np.float32)

    return {
        "v2_D_basis_r24": v2_b64[:, :24].copy(),
        "v2_D_basis_r48": v2_b64[:, :48].copy(),
        "v2_D_basis_r64": v2_b64.copy(),
        "F0_basis_r24": f0_b64[:, :24].copy(),
        "F0_basis_r64": f0_b64.copy(),
    }


def _pretouch_subset_check_assets(ws: Path, extra_paths: Sequence[Path]) -> None:
    from shared_program.scripts.run_phase22_23_unified_pipeline import _pretouch_wave3_assets
    _pretouch_wave3_assets(ws, list(extra_paths))
    pretouch_fps = [
        G4._resolve_workspace_asset(
            ws,
            "spatial_phospho/docs/endometrial_targets.tsv",
            "03_code/pipeline/e4/spatial_phospho/docs/endometrial_targets.tsv",
        ),
        G4._resolve_workspace_asset(
            ws,
            "spatial_phospho/docs/epitope_site_mapping.tsv",
            "03_code/pipeline/e4/spatial_phospho/docs/epitope_site_mapping.tsv",
        ),
        G4.resolve_intermediates_path(ws, "spatial_resume_inputs/44126696270/inputs/GSE327983_packet.npz", default_base="experiments/expert_runs"),
        G4.resolve_intermediates_path(ws, "spatial_resume_inputs/44126696270/inputs/HNSCC_packet.npz", default_base="experiments/expert_runs"),
        G4.resolve_intermediates_path(ws, "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/GSE327983_comp_microenv_pair_on_seed1.npz", default_base="experiments/expert_runs"),
        G4.resolve_intermediates_path(ws, "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/GSE327983_comp_microenv_pair_on_seed2.npz", default_base="experiments/expert_runs"),
        G4.resolve_intermediates_path(ws, "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/GSE327983_comp_microenv_pair_on_seed3.npz", default_base="experiments/expert_runs"),
        G4.resolve_intermediates_path(ws, "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/HNSCC_comp_microenv_pair_on_seed1.npz", default_base="experiments/expert_runs"),
        G4.resolve_intermediates_path(ws, "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/HNSCC_comp_microenv_pair_on_seed2.npz", default_base="experiments/expert_runs"),
        G4.resolve_intermediates_path(ws, "spatial_significance_v9/44244776932/gpu_stage/gpu_forward/HNSCC_comp_microenv_pair_on_seed3.npz", default_base="experiments/expert_runs"),
        ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/v1_pred/V1_0_PREDICTIONS.npz",
        ws / "01_data/02_processed/spatial/breast_gse327983_20261015/paired_rna_counts.parquet",
        ws / "01_data/02_processed/spatial/hnscc_geomx_20261015/hnscc_rna_normalized_log_expression.parquet",
    ]
    for fp in pretouch_fps:
        if fp.is_file():
            with fp.open("rb") as fh:
                fh.read(16)


def main(argv: Optional[Sequence[str]] = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ws", type=Path, default=G4._scp2000_raw_cohorts_root())
    ap.add_argument("--ckpt", action="append", default=[], help="3 frozen seed checkpoint paths (s1, s2, s3)")
    ap.add_argument("--unified-bundle", type=str, default="", help="Path to UNIFIED_V2_RELEASE_BUNDLE.pt from unified eval")
    ap.add_argument("--refit-enzyme-bypass", action="store_true", help="Refit 422-enzyme bypass head strictly on FIT using kinase_hgnc_reference.tsv")
    ap.add_argument("--preserve-non-bypass-from", type=str, default="", help="Optional existing scp2000_frozen_ensemble.pt whose non-enzyme_bypass state is preserved bit-for-bit")
    ap.add_argument("--winner-name", type=str, default="SCP2000_v2_Frozen_Release")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for scp2000_frozen_ensemble.pt & manifest")
    ap.add_argument("--smoke-cache", type=str, default="", help="Optional mini-subset cache (.npz) for fast GPU smoke testing only")
    ap.add_argument("--list-inputs", nargs="?", const=os.path.join(os.environ.get("SCP2000_TMPDIR", tempfile.gettempdir()), "v2_freeze_inputs.txt"), default="", help="Write non-sealed input manifest and exit")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    if args.list_inputs:
        from shared_program.input_manifest import collect_v2_input_files, write_input_manifest
        rels = collect_v2_input_files(args.ws, mode="unified", ckpts=args.ckpt, reuse_bundle=args.unified_bundle)
        missing = sum(1 for r in rels if not (args.ws / r).is_file())
        print(f"[list-inputs] verified={len(rels)} missing={missing} sealed=0", flush=True)
        return write_input_manifest(args.list_inputs, rels)
    if args.out is None:
        ap.error("--out is required unless --list-inputs is specified")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_env = os.environ.get("EXP_SMOKE") == "1"
    is_smoke = smoke_env or bool(args.smoke_cache)

    with SealedHoldoutZeroTouchAuditor(args.ws, allow_sealed=False, out_dir=out_dir) as auditor:
        ckpt_paths = [G4.resolve_cross_host_ckpt_path(p, args.ws) for p in args.ckpt]
        ub_path = G4.resolve_cross_host_ckpt_path(args.unified_bundle, args.ws) if args.unified_bundle else None
        preserve_fb_path = G4.resolve_cross_host_ckpt_path(args.preserve_non_bypass_from, args.ws) if args.preserve_non_bypass_from else None

        if preserve_fb_path is not None and preserve_fb_path.is_file() and not ckpt_paths:
            fb_hdr = torch.load(preserve_fb_path, map_location="cpu", weights_only=False)
            for sd in fb_hdr.get("seeds", []):
                raw_cp = sd.get("ckpt_original_path") or sd.get("ckpt_path")
                if raw_cp:
                    ckpt_paths.append(G4.resolve_cross_host_ckpt_path(str(raw_cp), args.ws, bundle_path=preserve_fb_path))
        elif ub_path is not None and ub_path.is_file() and not ckpt_paths:
            ub_hdr = torch.load(ub_path, map_location="cpu", weights_only=False)
            for sd in ub_hdr.get("seeds", []):
                if sd.get("ckpt_path"):
                    ckpt_paths.append(G4.resolve_cross_host_ckpt_path(str(sd["ckpt_path"]), args.ws, bundle_path=ub_path))

        if not ckpt_paths:
            raise ValueError("Must supply --ckpt (3 seeds) or an existing --unified-bundle containing seed paths")
        if not is_smoke and len(ckpt_paths) != 3:
            raise ValueError(f"Production frozen release bundle requires exactly 3 seeds, got {len(ckpt_paths)}")
        for cp in ckpt_paths:
            if not cp.is_file():
                raise FileNotFoundError(f"Missing seed checkpoint: {cp}")

        if smoke_env:
            _pretouch_subset_check_assets(args.ws, [ENZYME_HGNC_MAP_PATH, *ckpt_paths, *([ub_path] if ub_path is not None and ub_path.is_file() else []), *([preserve_fb_path] if preserve_fb_path is not None and preserve_fb_path.is_file() else [])])
            smoke_bundle = {
                "schema": "scp2000_v2_frozen_release_bundle_v1",
                "immutable": True,
                "production_ready": False,
                "is_smoke_bundle": True,
                "winner_name": args.winner_name,
                "ckpt_paths": [str(p) for p in ckpt_paths],
            }
            torch.save(smoke_bundle, out_dir / "scp2000_frozen_ensemble.pt")
            audit_rep = auditor.write_audit_report(out_dir, mode_tag="smoke_cpu_preflight")
            (out_dir / "FROZEN_V2_RELEASE_MANIFEST.json").write_text(
                json.dumps({"schema": "scp2000_v2_frozen_release_manifest_v1", "smoke_preflight": True, "audit": audit_rep}, indent=2) + "\n",
                encoding="utf-8",
            )
            (out_dir / "metrics.json").write_text(json.dumps({"smoke_bundle_ok": 1.0, "sealed_bytes_read": 0}, indent=2) + "\n", encoding="utf-8")
            print("[FreezeBundle] EXP_SMOKE=1 CPU preflight completed in", round(time.time() - t0, 2), "s", flush=True)
            return 0

        dev_device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
        need_md = not (preserve_fb_path is not None and preserve_fb_path.is_file() and not is_smoke)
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
                multidomain_mode=("stage2_merge" if need_md else "none"),
                enable_phase21_full_data=bool(need_md),
            ),
        )
        proj = G4.ExternalPriorProjector(args.ws, ds)
        md_arrays = ds.multidomain_pack["arrays"] if (need_md and ds.multidomain_pack is not None) else {}
        if need_md:
            with np.load(args.ws / "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz", allow_pickle=True) as p23_npz:
                p23_cache = dict(p23_npz)
        else:
            p23_cache = {}
        if "pair_is_drug_free" in p23_cache and "pair_studies" in p23_cache:
            pair_studies_str = p23_cache["pair_studies"].astype(str)
            p23_cache["pair_is_drug_free"] = p23_cache["pair_is_drug_free"].astype(bool) | (pair_studies_str == "GEO.GSE314073")

        kin404_df = pd.read_csv(args.ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv", sep="\t")
        kinases_404 = kin404_df["kinase_404_name"].astype(str).str.strip().tolist()
        s3_mod = G4._load_mod("_s3_frz", G4._atlas_asset_path(args.ws, "discovery/step3_paired_multiomics_anchor.py"))
        maps = s3_mod.build_site_and_kinase_maps()
        uniprot_path = args.ws / "reference/uniprot_reviewed_human.tsv"
        acc_to_gene: Dict[str, str] = {}
        with uniprot_path.open("r", encoding="utf-8") as fh_u:
            for row in csv.DictReader(fh_u, delimiter="\t"):
                acc = str(row.get("Entry", "")).strip()
                gs = str(row.get("Gene Names (primary)", "")).strip()
                if acc and gs and gs != "nan":
                    acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

        enzyme_names, signed_sub_mat = build_named_enzyme_vocab_and_substrate_matrix(
            kinases_404, ds.scored_site_keys, ds.scored_tiers, maps["kin_edges"], maps["site_keys"][:33101], acc_to_gene
        )
        kin_inhib_mask = np.maximum(signed_sub_mat, 0.0).astype(np.float32)
        from shared_program.phase24_sc_drug_and_rtk import (
            build_universal_omnipath_substrate_mask,
            build_universal_signor_cascade_graph,
        )
        signor_graph = build_universal_signor_cascade_graph(args.ws, enzyme_names) if need_md else None
        omnipath_mask = build_universal_omnipath_substrate_mask(
            args.ws, enzyme_names, ds.scored_site_keys, kin_inhib_mask, acc_to_gene
        )[0] if need_md else None

        if preserve_fb_path is not None and preserve_fb_path.is_file() and not is_smoke:
            import copy
            old_fb_sha = sha256_file(preserve_fb_path)
            base_fb = torch.load(preserve_fb_path, map_location="cpu", weights_only=False)
            if len(base_fb["seeds"]) != len(ckpt_paths):
                raise ValueError(f"Base frozen bundle seed count ({len(base_fb['seeds'])}) != ckpt count ({len(ckpt_paths)})")
            hgnc_map = load_enzyme_hgnc_map()
            e_dev_old_seeds: List[np.ndarray] = []
            e_dev_new_seeds: List[np.ndarray] = []
            p_pathway_dev_new_seeds: List[np.ndarray] = []
            new_eb_seeds: List[Dict[str, np.ndarray]] = []
            eb_seed_diags: List[Dict[str, Any]] = []

            for idx_0, (cp_s, sdict_old) in enumerate(zip(ckpt_paths, base_fb["seeds"])):
                cp_sha = sha256_file(cp_s)
                if sdict_old.get("ckpt_sha256") and sdict_old["ckpt_sha256"] != cp_sha:
                    raise ValueError(f"Seed {idx_0+1} ckpt SHA mismatch vs preserved bundle: {cp_sha} != {sdict_old['ckpt_sha256']}")
                sb_s = G4.load_v2_model(cp_s, ds, dev_device, ws=args.ws)
                fit_nn_s = extract_pure_neural_states_and_preds(
                    sb_s, ds, ds.fit_rna, ds.fit_priors, ds.fit_delta_protein, ds.fit_F0, ds.fit_group_ids,
                    ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
                )
                h_fit_anc_s = transform_neural_hidden(
                    fit_nn_s["u_prog"], fit_nn_s["emb_within"], fit_nn_s["samp_res"], ds.fit_group_ids, sdict_old["proj_state"]
                )
                eb_new, eb_diag = fit_named_enzyme_bypass_head(
                    h_fit_anc=h_fit_anc_s,
                    fit_rna=ds.fit_rna,
                    rna_gene_keys=ds.rna_keys,
                    fit_studies=ds.fit_studies,
                    y_fit=ds.fit_ptm,
                    fnew_fit=fit_nn_s["Fnew"],
                    fit_mask=ds.fit_mask,
                    enzyme_names=enzyme_names,
                    signed_sub_mat=signed_sub_mat,
                )
                new_eb_seeds.append(eb_new)
                eb_seed_diags.append(eb_diag)

                # Step 3 Self-Check on CPTAC DEV (n=475): evaluate old vs new K_direct variation!
                dev_nn_s = extract_pure_neural_states_and_preds(
                    sb_s, ds, ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids,
                    ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
                )
                h_dev_anc_s = transform_neural_hidden(
                    dev_nn_s["u_prog"], dev_nn_s["emb_within"], dev_nn_s["samp_res"], ds.dev_group_ids, sdict_old["proj_state"]
                )
                e_dev_old_seeds.append(predict_named_enzyme_bypass(h_dev_anc_s, ds.dev_rna, sdict_old["enzyme_bypass"]))
                e_dev_new_seeds.append(predict_named_enzyme_bypass(h_dev_anc_s, ds.dev_rna, eb_new))
                p_pathway_dev_new_seeds.append((h_dev_anc_s @ eb_new["w_enz_hidden"].T).astype(np.float32))
                del sb_s
                if dev_device.type == "cuda":
                    torch.cuda.empty_cache()

            e_dev_old_ens = np.mean(e_dev_old_seeds, axis=0)
            e_dev_new_ens = np.mean(e_dev_new_seeds, axis=0)
            p_pathway_dev_ens = np.mean(p_pathway_dev_new_seeds, axis=0)
            sd_old = e_dev_old_ens.std(axis=0, ddof=1)
            sd_new = e_dev_new_ens.std(axis=0, ddof=1)
            sd_etr = p_pathway_dev_ens.std(axis=0, ddof=1)
            old_rcols = base_fb["seeds"][0]["enzyme_bypass"]["enz_rna_cols"]
            new_rcols = new_eb_seeds[0]["enz_rna_cols"]
            s0_sub_cnts = (np.abs(signed_sub_mat) > 0).sum(axis=1)
            w_l2_mean = np.mean([np.linalg.norm(eb_s["w_enz_hidden"], axis=1) for eb_s in new_eb_seeds], axis=0)

            dev_audit_rows = []
            still_const_rows = []
            for ei, ename in enumerate(enzyme_names):
                hg = hgnc_map.get(ename, hgnc_map.get(ename.upper(), ename.upper()))
                act_o = bool(sd_old[ei] > 1e-8)
                act_n = bool(sd_new[ei] > 1e-8)
                st_lbl = "active_already" if (act_o and act_n and int(old_rcols[ei]) == int(new_rcols[ei])) else (
                    "fixed_homonym_collision" if (act_o and act_n and int(old_rcols[ei]) != int(new_rcols[ei])) else (
                        "rescued_from_dead_zero" if ((not act_o) and act_n) else "still_constant"
                    )
                )
                row_d = {
                    "index": ei,
                    "enzyme_name": ename,
                    "hgnc_symbol": hg,
                    "old_rna_col": int(old_rcols[ei]),
                    "new_rna_col": int(new_rcols[ei]),
                    "n_s0_substrates": int(s0_sub_cnts[ei]),
                    "dev_sd_old_3ae1d3ec": round(float(sd_old[ei]), 6),
                    "dev_sd_new": round(float(sd_new[ei]), 6),
                    "dev_sd_P_pathway_new": round(float(sd_etr[ei]), 6),
                    "w_hidden_l2_mean": round(float(w_l2_mean[ei]), 6),
                    "active_old": act_o,
                    "active_new": act_n,
                    "status": st_lbl,
                }
                dev_audit_rows.append(row_d)
                if not act_n:
                    reason_s = "unmatched_rna_and_zero_substrates" if int(new_rcols[ei]) < 0 else "zero_variance_on_DEV_rna_and_hidden"
                    still_const_rows.append({**row_d, "reason": reason_s})

            pd.DataFrame(dev_audit_rows).to_csv(out_dir / "DEV_direct_kin_ACTIVE_AUDIT.tsv", sep="\t", index=False)
            pd.DataFrame(still_const_rows, columns=[*dev_audit_rows[0].keys(), "reason"]).to_csv(
                out_dir / "DEV_direct_kin_STILL_CONSTANT.tsv", sep="\t", index=False
            )
            n_act_old = int(sum(r["active_old"] for r in dev_audit_rows))
            n_act_new = int(sum(r["active_new"] for r in dev_audit_rows))
            print(
                f"[EnzymeBypass-DEV-Audit] CPTAC DEV (n={len(ds.dev_rna)}) active enzymes: "
                f"old={n_act_old}/{len(enzyme_names)} -> new={n_act_new}/{len(enzyme_names)} "
                f"(still_constant={len(still_const_rows)})",
                flush=True,
            )

            repo_root = Path(__file__).resolve().parents[3]
            git_commit = _git_head_sha(repo_root)
            code_shas = _collect_code_sha256s(Path(__file__).resolve().parents[1])
            _export_noise_gene_mask_table(out_dir / "NOISE_GENE_MASK_TABLE.tsv", ds.rna_keys)

            # Copy locked sentinel table verbatim from base bundle
            scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
            axes_doc = json.loads((args.ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
            parent_syms = np.asarray(axes_doc["parent_symbol"], dtype=str)
            sent_table_rows = []
            for panel_name, s_list in (
                ("Global_MS_S0_Sentinels", base_fb["locked_global_sentinels_top20"]),
                ("Clinical_RPPA62_Sentinels", base_fb["locked_rppa_sentinels_top20"]),
            ):
                for rank_1, sc_i in enumerate(s_list, start=1):
                    sent_table_rows.append({
                        "panel_type": panel_name, "rank_1_to_20": rank_1,
                        "in_k3": rank_1 <= 3, "in_k6": rank_1 <= 6, "in_k12": rank_1 <= 12, "in_k20": rank_1 <= 20,
                        "scored_col_idx": int(sc_i), "site_key": str(ds.scored_site_keys[sc_i]),
                        "parent_id": int(scored_pids[sc_i]), "parent_symbol": str(parent_syms[sc_i]),
                        "tier": str(ds.scored_tiers[sc_i]), "fit_obs_count": int(ds.fit_mask[:, sc_i].sum()),
                        "selection_source": "100%_CPTAC_FIT_D_optimal_consensus_0_eval_bytes",
                    })
            pd.DataFrame(sent_table_rows).to_csv(out_dir / "SENTINEL_PANEL_FIT_LOCKED.tsv", sep="\t", index=False)

            frozen_bundle = copy.deepcopy(base_fb)
            frozen_bundle["winner_name"] = args.winner_name
            frozen_bundle["git_commit"] = git_commit
            frozen_bundle.setdefault("kin_inhib_mask", kin_inhib_mask.astype(np.float16))
            for si in range(len(frozen_bundle["seeds"])):
                frozen_bundle["seeds"][si]["enzyme_bypass"] = new_eb_seeds[si]

            bundle_out_path = out_dir / "scp2000_frozen_ensemble.pt"
            torch.save(frozen_bundle, bundle_out_path)
            bundle_sha = sha256_file(bundle_out_path)
            audit_rep = auditor.write_audit_report(out_dir, mode_tag="freeze_release_bundle_kdir_hgnc_refit")

            manifest = {
                "schema": "scp2000_v2_frozen_release_manifest_v1",
                "immutable": True,
                "production_ready": True,
                "is_smoke_bundle": False,
                "winner_name": args.winner_name,
                "created_epoch_s": round(time.time(), 3),
                "elapsed_seconds": round(time.time() - t0, 2),
                "git_commit": git_commit,
                "frozen_bundle_path": str(bundle_out_path),
                "frozen_bundle_sha256": bundle_sha,
                "frozen_bundle_bytes": int(bundle_out_path.stat().st_size),
                "preserved_non_bypass_from_bundle_path": str(preserve_fb_path),
                "preserved_non_bypass_from_bundle_sha256": old_fb_sha,
                "enzyme_hgnc_map_path": str(ENZYME_HGNC_MAP_PATH),
                "enzyme_hgnc_map_sha256": sha256_file(ENZYME_HGNC_MAP_PATH),
                "dev_kdir_self_check": {
                    "n_dev_samples": int(len(ds.dev_rna)),
                    "active_enzymes_old_3ae1d3ec": n_act_old,
                    "active_enzymes_new": n_act_new,
                    "still_constant_count": len(still_const_rows),
                    "seed_fit_diagnostics": eb_seed_diags,
                },
                "seed_checkpoint_sha256": {str(i + 1): s["ckpt_sha256"] for i, s in enumerate(frozen_bundle["seeds"])},
                "locked_fit_scalars_and_gates": {
                    "alpha_ext_fit_loso": float(frozen_bundle["alpha_ext_fit_loso"]),
                    "alpha_dw_ext_for_d": float(frozen_bundle["alpha_dw_ext_for_d"]),
                    "seed_gamma_nn_dsh": [float(s["gamma_nn_dsh"]) for s in frozen_bundle["seeds"]],
                    "seed_gamma_nn_dw": [float(s["gamma_nn_dw"]) for s in frozen_bundle["seeds"]],
                    "site_ext_gate_sha256": hashlib.sha256(frozen_bundle["site_ext_gate"].astype(np.float32).tobytes()).hexdigest(),
                },
                "code_files_sha256": code_shas,
                "zero_sealed_holdout_audit": audit_rep,
            }
            (out_dir / "FROZEN_V2_RELEASE_MANIFEST.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (out_dir / "metrics.json").write_text(
                json.dumps({
                    "n_seeds_frozen": len(frozen_bundle["seeds"]),
                    "dev_active_enzymes_old": n_act_old,
                    "dev_active_enzymes_new": n_act_new,
                    "dev_still_constant_enzymes": len(still_const_rows),
                    "s0_substrate_matched_enzymes": int(eb_seed_diags[0]["n_enzymes_with_measured_s0_substrates"]),
                    "sealed_bytes_read": int(audit_rep["total_sealed_bytes_read"]),
                    "elapsed_s": round(time.time() - t0, 2),
                }, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"[FreezeBundle] K_direct-refitted frozen bundle ready -> {bundle_out_path} "
                f"(SHA256={bundle_sha}, old_SHA256={old_fb_sha[:16]}..., active={n_act_old}->{n_act_new}/422, sealed_bytes=0, {time.time()-t0:.1f}s)",
                flush=True,
            )
            return 0

        p22_seeds: List[Dict[str, Any]] = []
        fit_cal_diag: Dict[str, Any] = {}
        if ub_path is not None and ub_path.is_file() and not is_smoke:
            b_ld = torch.load(ub_path, map_location="cpu", weights_only=False)
            if len(b_ld["seeds"]) != len(ckpt_paths):
                raise ValueError(f"Unified bundle seed count ({len(b_ld['seeds'])}) != ckpt count ({len(ckpt_paths)})")
            for idx_0, (cp_s, sdict) in enumerate(zip(ckpt_paths, b_ld["seeds"])):
                sb_s = G4.load_v2_model(cp_s, ds, dev_device, ws=args.ws)
                zb_s = bool(sdict.get("drug_zero_baseline", False))
                dh_s = ForwardDrugPerturbationHead(
                    n_kinases=len(enzyme_names), n_scored_sites=len(ds.scored_site_keys), zero_baseline=zb_s
                ).to(dev_device)
                dh_s.set_kinase_substrate_mask(omnipath_mask if zb_s else kin_inhib_mask)
                dh_s.load_state_dict(sdict["drug_head_state_dict"], strict=False)
                dh_s.eval()
                dw_f32 = sdict["delta_w"].astype(np.float32)
                gv_f32 = sdict["gate_vec"].astype(np.float32)
                fit_nn_s = extract_pure_neural_states_and_preds(
                    sb_s, ds, ds.fit_rna, ds.fit_priors, ds.fit_delta_protein, ds.fit_F0, ds.fit_group_ids,
                    ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
                )
                h_fit_anc_s = transform_neural_hidden(
                    fit_nn_s["u_prog"], fit_nn_s["emb_within"], fit_nn_s["samp_res"], ds.fit_group_ids, sdict["proj_state"]
                )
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
                    "alpha_rtk_ext": 0.0,
                    "site_ext_gate": sdict.get("site_ext_gate", b_ld.get("site_ext_gate")),
                    "ood_state": sdict.get("ood_state", b_ld.get("ood_state")),
                    "rtk_state": None,
                    "enzyme_bypass": (
                        fit_named_enzyme_bypass_head(
                            h_fit_anc=h_fit_anc_s, fit_rna=ds.fit_rna, rna_gene_keys=ds.rna_keys,
                            fit_studies=ds.fit_studies, y_fit=ds.fit_ptm, fnew_fit=fit_nn_s["Fnew"],
                            fit_mask=ds.fit_mask, enzyme_names=enzyme_names, signed_sub_mat=signed_sub_mat,
                        )[0]
                        if args.refit_enzyme_bypass else sdict["enzyme_bypass"]
                    ),
                    "drug_head": dh_s,
                    "drug_zero_baseline": zb_s,
                    "fit_d_p22": (fit_nn_s["D_shared"] + (h_fit_anc_s @ dw_f32.T) * gv_f32[None, :]).astype(np.float32),
                    "fit_fnew": fit_nn_s["Fnew"].astype(np.float32),
                    "fit_u_prog": fit_nn_s["u_prog"].astype(np.float32),
                })
            if p22_seeds[0].get("site_ext_gate") is None or p22_seeds[0].get("ood_state") is None or "fit_f0_within_sd" not in p22_seeds[0].get("ood_state", {}):
                alpha_ext_fit, fit_cal_diag = solve_pure_fit_loso_external_alpha(
                    p22_seeds, ds, proj,
                    omnipath_mask=omnipath_mask, enzyme_names=enzyme_names,
                    kin_edges_map=maps["kin_edges"], axis_keys_33k=maps["site_keys"][:33101],
                    acc_to_gene=acc_to_gene, device=dev_device,
                )
            else:
                alpha_ext_fit = float(p22_seeds[0]["alpha_ext_fit_loso"])
                fit_cal_diag = {
                    "locked_from_unified_bundle": True,
                    "alpha_ext_fit_loso": alpha_ext_fit,
                    "ood_mode": str(p22_seeds[0]["ood_state"].get("mode", "centered_nn3_v2")),
                    "ood_tau_lo": float(p22_seeds[0]["ood_state"]["tau_lo"]),
                    "ood_tau_hi": float(p22_seeds[0]["ood_state"]["tau_hi"]),
                }
        else:
            use_ckpts = ckpt_paths[:1] if is_smoke else ckpt_paths
            for idx_s, cp_s in enumerate(use_ckpts, start=1):
                ps_built = build_and_train_phase22_23_seed(
                    cp_s, ds, md_arrays, p23_cache, enzyme_names, signed_sub_mat, omnipath_mask,
                    proj.rna_keys, dev_device, min_obs=20, drug_epochs=28, seed_idx=idx_s, signor_graph=signor_graph,
                    ws=args.ws,
                )
                ps_built["seed_idx_0"] = idx_s - 1
                ps_built["drug_zero_baseline"] = bool(getattr(ps_built["drug_head"], "zero_baseline", True))
                p22_seeds.append(ps_built)
            alpha_ext_fit, fit_cal_diag = solve_pure_fit_loso_external_alpha(
                p22_seeds, ds, proj,
                omnipath_mask=omnipath_mask, enzyme_names=enzyme_names,
                kin_edges_map=maps["kin_edges"], axis_keys_33k=maps["site_keys"][:33101],
                acc_to_gene=acc_to_gene, device=dev_device,
            )

        rppa_npz_p = args.ws / "experiments/bulk/v2_phase21_rppa772_cache_20261125/phase21_full_human_cache.npz"
        if rppa_npz_p.is_file():
            with np.load(rppa_npz_p, allow_pickle=True) as rppa_z:
                rppa_cand_mask = rppa_z["rppa_ab_to_scored"].sum(axis=0) > 0
        else:
            rppa_cand_mask = None

        assim_global_seeds: List[Dict[str, Any]] = []
        assim_rppa_seeds: List[Dict[str, Any]] = []
        for ps in p22_seeds:
            nf_s = len(ps["fit_d_p22"])
            l_s = ps["base_sb"]["static_sc"].detach().cpu().numpy().astype(np.float32)
            assim_global_seeds.append(
                fit_sentinel_assimilation_model(
                    ps["fit_u_prog"], ps["fit_d_p22"], ds.fit_ptm[:nf_s], ps["fit_fnew"],
                    ds.fit_mask[:nf_s], ds.fit_studies[:nf_s], l_s, ds.scored_tiers,
                    candidate_site_mask=None, k_max=20,
                )
            )
            assim_rppa_seeds.append(
                fit_sentinel_assimilation_model(
                    ps["fit_u_prog"], ps["fit_d_p22"], ds.fit_ptm[:nf_s], ps["fit_fnew"],
                    ds.fit_mask[:nf_s], ds.fit_studies[:nf_s], l_s, ds.scored_tiers,
                    candidate_site_mask=rppa_cand_mask, k_max=20,
                )
            )

        locked_global_sentinels = _select_consensus_fit_sentinels(
            assim_global_seeds, ds.scored_tiers, ds.fit_mask, candidate_site_mask=None, k_max=20
        )
        locked_rppa_sentinels = _select_consensus_fit_sentinels(
            assim_rppa_seeds, ds.scored_tiers, ds.fit_mask, candidate_site_mask=rppa_cand_mask, k_max=20
        )
        assim_fit_emp24 = _fit_empirical_fit_s0_assimilation_prior(ds, rank_k=24)
        bm_bases = _compute_fit_benchmarkin_bases(p22_seeds, ds, smoke=is_smoke)

        scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
        axes_doc = json.loads((args.ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
        parent_syms = np.asarray(axes_doc["parent_symbol"], dtype=str)
        sent_table_rows = []
        for panel_name, s_list in (("Global_MS_S0_Sentinels", locked_global_sentinels), ("Clinical_RPPA62_Sentinels", locked_rppa_sentinels)):
            for rank_1, sc_i in enumerate(s_list, start=1):
                sent_table_rows.append({
                    "panel_type": panel_name,
                    "rank_1_to_20": rank_1,
                    "in_k3": rank_1 <= 3,
                    "in_k6": rank_1 <= 6,
                    "in_k12": rank_1 <= 12,
                    "in_k20": rank_1 <= 20,
                    "scored_col_idx": int(sc_i),
                    "site_key": str(ds.scored_site_keys[sc_i]),
                    "parent_id": int(scored_pids[sc_i]),
                    "parent_symbol": str(parent_syms[sc_i]),
                    "tier": str(ds.scored_tiers[sc_i]),
                    "fit_obs_count": int(ds.fit_mask[:, sc_i].sum()),
                    "selection_source": "100%_CPTAC_FIT_D_optimal_consensus_0_eval_bytes",
                })
        pd.DataFrame(sent_table_rows).to_csv(out_dir / "SENTINEL_PANEL_FIT_LOCKED.tsv", sep="\t", index=False)

        mask_summary = _export_noise_gene_mask_table(out_dir / "NOISE_GENE_MASK_TABLE.tsv", ds.rna_keys)

        seed_entries = []
        ckpt_sha_map: Dict[str, str] = {}
        seed_configs: List[Dict[str, Any]] = []
        for si, ps in enumerate(p22_seeds):
            cp_p = Path(ps["ckpt_path"])
            cp_sha = sha256_file(cp_p)
            ckpt_sha_map[str(si + 1)] = cp_sha
            raw_ckpt = torch.load(cp_p, map_location="cpu", weights_only=False)
            cfg_obj = ps["base_sb"]["cfg"]
            cfg_dict = dataclasses.asdict(cfg_obj) if dataclasses.is_dataclass(cfg_obj) else dict(raw_ckpt.get("config", {}))
            seed_configs.append(cfg_dict)

            seed_entries.append({
                "seed_number": si + 1,
                "seed_idx_0": si,
                "ckpt_original_path": str(cp_p),
                "ckpt_sha256": cp_sha,
                "config_dict": cfg_dict,
                "model_state_dict": {k: v.detach().cpu() for k, v in ps["base_sb"]["model"].state_dict().items()},
                "gamma_bulk_dsh": float(ps["base_sb"].get("gamma_bulk_dsh", 1.0)),
                "gamma_bulk_dtot": float(ps["base_sb"].get("gamma_bulk_dtot", 1.0)),
                "use_component_gate": bool(ps["base_sb"].get("use_component_gate", False)),
                "proj_state": {k: v for k, v in ps["proj_state"].items() if k != "h_fit_anc"},
                "delta_w": ps["delta_w"].astype(np.float16),
                "gate_vec": ps["gate_vec"].astype(np.float16),
                "gamma_nn_dsh": float(ps["gamma_nn_dsh"]),
                "gamma_nn_dw": float(ps["gamma_nn_dw"]),
                "alpha_ext_fit_loso": float(alpha_ext_fit),
                "alpha_dw_ext_for_d": float(ps.get("alpha_dw_ext_for_d", 0.25)),
                "alpha_rtk_ext": 0.0,
                "enzyme_bypass": ps["enzyme_bypass"],
                "drug_zero_baseline": bool(ps.get("drug_zero_baseline", True)),
                "drug_head_state_dict": {k: v.detach().cpu() for k, v in ps["drug_head"].state_dict().items()},
                "assim_global": {
                    "sigma_u": assim_global_seeds[si]["sigma_u"].astype(np.float32),
                    "sigma2_s": assim_global_seeds[si]["sigma2_s"].astype(np.float32),
                    "l_static": assim_global_seeds[si]["l_static"].astype(np.float32),
                },
                "assim_rppa": {
                    "sigma_u": assim_rppa_seeds[si]["sigma_u"].astype(np.float32),
                    "sigma2_s": assim_rppa_seeds[si]["sigma2_s"].astype(np.float32),
                    "l_static": assim_rppa_seeds[si]["l_static"].astype(np.float32),
                },
            })

        repo_root = Path(__file__).resolve().parents[3]
        git_commit = _git_head_sha(repo_root)
        code_shas = _collect_code_sha256s(Path(__file__).resolve().parents[1])

        frozen_bundle = {
            "schema": "scp2000_v2_frozen_release_bundle_v1",
            "immutable": True,
            "production_ready": not is_smoke,
            "is_smoke_bundle": bool(is_smoke),
            "winner_name": args.winner_name,
            "git_commit": git_commit,
            "enzyme_names_422": list(enzyme_names),
            "alpha_ext_fit_loso": float(alpha_ext_fit),
            "alpha_dw_ext_for_d": float(p22_seeds[0].get("alpha_dw_ext_for_d", 0.25)),
            "site_ext_gate": p22_seeds[0]["site_ext_gate"].astype(np.float32),
            "ood_state": p22_seeds[0]["ood_state"],
            "rtk_state": None,
            "signor_graph": signor_graph,
            "omnipath_mask": omnipath_mask.astype(np.float16),
            "kin_inhib_mask": kin_inhib_mask.astype(np.float16),
            "sentinel_k_grid": list(SENTINEL_K_GRID),
            "locked_global_sentinels_top20": list(locked_global_sentinels),
            "locked_global_sentinel_keys_top20": [str(ds.scored_site_keys[i]) for i in locked_global_sentinels],
            "locked_rppa_sentinels_top20": list(locked_rppa_sentinels),
            "locked_rppa_sentinel_keys_top20": [str(ds.scored_site_keys[i]) for i in locked_rppa_sentinels],
            "assim_v1_fit_emp24": assim_fit_emp24,
            "benchmarkin_fit_bases": bm_bases,
            "noise_gene_mask_summary": mask_summary,
            "fit_calibration_diagnostics": fit_cal_diag,
            "seeds": seed_entries,
        }

        bundle_out_path = out_dir / "scp2000_frozen_ensemble.pt"
        torch.save(frozen_bundle, bundle_out_path)
        bundle_sha = sha256_file(bundle_out_path)
        ub_sha = sha256_file(ub_path) if (ub_path is not None and ub_path.is_file()) else None

        audit_rep = auditor.write_audit_report(out_dir, mode_tag="freeze_release_bundle")
        manifest = {
            "schema": "scp2000_v2_frozen_release_manifest_v1",
            "immutable": True,
            "production_ready": not is_smoke,
            "is_smoke_bundle": bool(is_smoke),
            "winner_name": args.winner_name,
            "created_epoch_s": round(time.time(), 3),
            "elapsed_seconds": round(time.time() - t0, 2),
            "git_commit": git_commit,
            "frozen_bundle_path": str(bundle_out_path),
            "frozen_bundle_sha256": bundle_sha,
            "frozen_bundle_bytes": int(bundle_out_path.stat().st_size),
            "source_unified_bundle_path": str(ub_path) if ub_path is not None else None,
            "source_unified_bundle_sha256": ub_sha,
            "seed_checkpoint_sha256": ckpt_sha_map,
            "seed_hyperparameters": seed_configs,
            "locked_fit_scalars_and_gates": {
                "alpha_ext_fit_loso": float(alpha_ext_fit),
                "alpha_dw_ext_for_d": float(p22_seeds[0].get("alpha_dw_ext_for_d", 0.25)),
                "seed_gamma_nn_dsh": [float(s["gamma_nn_dsh"]) for s in seed_entries],
                "seed_gamma_nn_dw": [float(s["gamma_nn_dw"]) for s in seed_entries],
                "site_ext_gate_sha256": hashlib.sha256(p22_seeds[0]["site_ext_gate"].astype(np.float32).tobytes()).hexdigest(),
                "ood_mode": str(p22_seeds[0]["ood_state"].get("mode", "centered_nn3_v2")),
                "ood_tau_lo": float(p22_seeds[0]["ood_state"]["tau_lo"]),
                "ood_tau_hi": float(p22_seeds[0]["ood_state"]["tau_hi"]),
                "fit_f0_within_sd": float(p22_seeds[0]["ood_state"].get("fit_f0_within_sd", 0.0)),
                "f0_var_cap": float(p22_seeds[0]["ood_state"].get("f0_var_cap", 1.0)),
                "external_321d_compensation_enabled": False,
                "erbb_posthoc_readout_enabled": False,
            },
            "locked_sentinel_panels": {
                "k_grid": list(SENTINEL_K_GRID),
                "global_ms_s0_top20_keys": [str(ds.scored_site_keys[i]) for i in locked_global_sentinels],
                "clinical_rppa62_top20_keys": [str(ds.scored_site_keys[i]) for i in locked_rppa_sentinels],
                "sentinel_table_sha256": sha256_file(out_dir / "SENTINEL_PANEL_FIT_LOCKED.tsv"),
            },
            "noise_gene_mask": {
                **mask_summary,
                "table_sha256": sha256_file(out_dir / "NOISE_GENE_MASK_TABLE.tsv"),
            },
            "code_files_sha256": code_shas,
            "zero_sealed_holdout_audit": audit_rep,
        }
        (out_dir / "FROZEN_V2_RELEASE_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "metrics.json").write_text(
            json.dumps({
                "n_seeds_frozen": len(seed_entries),
                "alpha_ext_fit_loso": float(alpha_ext_fit),
                "n_locked_global_sentinels": len(locked_global_sentinels),
                "n_masked_noise_genes": int(mask_summary["masked_genes"]),
                "sealed_bytes_read": int(audit_rep["total_sealed_bytes_read"]),
                "elapsed_s": round(time.time() - t0, 2),
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[FreezeBundle] Frozen {len(seed_entries)}-seed bundle ready -> {bundle_out_path} "
            f"(SHA256={bundle_sha[:16]}..., alpha_ext={alpha_ext_fit:.5f}, sealed_bytes=0, {time.time()-t0:.1f}s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
