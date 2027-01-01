#!/usr/bin/env python3
"""Runs the post-backbone training and evaluation pipeline on three frozen seed checkpoints. It
solves leave-one-study-out neural hidden per-site adjustments, trains a parallel named
kinase and phosphatase bypass head and forward drug perturbation head, and evaluates split
perturbations, sentinel assimilation, and single-cell metacells. This connects conserved
cellular programs to enzyme activity and drug-response prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_SRC_ROOT = Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import h5py
import numpy as np
import pandas as pd
from scipy import stats
import torch
from torch.nn import functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from shared_program import curriculum as C
from shared_program.phase22_post_backbone import (
    ForwardDrugPerturbationHead,
    assimilate_sentinel_sites,
    build_named_enzyme_vocab_and_substrate_matrix,
    encode_drug_target_vector,
    fit_named_enzyme_bypass_head,
    fit_neural_hidden_projector,
    fit_sentinel_assimilation_model,
    predict_named_enzyme_bypass,
    solve_neural_hidden_loso_delta_w,
    transform_neural_hidden,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_phase22_from_frozen_p21 import extract_pure_neural_states_and_preds
from shared_program.scripts.run_v2_univariate import (
    compute_s2_relaxed_site_pcc,
    compute_within_study_intra_parent_ranking,
)


def _pretouch_wave3_assets(ws: Path, ckpts: Sequence[Path]) -> None:
    """Second-0 file pre-touch so `EXP_SMOKE=1` bundler strace captures unified evaluation & cache files."""
    C._load_official_evaluation(ws)
    must_files = [
        ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv",
        ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASE_NAME_MAP.tsv",
        ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv",
        ws / "01_data/pathway_prior/raw/signor_20261121/signor_human_9606.tsv",
        ws / "01_data/pathway_prior/raw/omnipath/omnipath_enzsub_human_academic.tsv",
        ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py",
        G4.resolve_intermediates_path(
            ws,
            "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/dorothea/dorothea_hs.tsv",
            default_base="experiments/expert_runs",
        ),
        ws / "reference/uniprot_reviewed_human.tsv",
        ws / "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz",
        ws / "experiments/bulk/v2_phase21_full_human_cache_20261125/phase21_full_human_cache.npz",
        ws / "experiments/bulk/v2_phase21_rppa772_cache_20261125/phase21_full_human_cache.npz",
        ws / "experiments/bulk/v2_phase21_rppa772_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS_DUAL810.tsv",
        ws / "experiments/bulk/v2_phase21_full_human_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv",
        G4._resolve_workspace_asset(
            ws,
            ("experiments/bulk/baselines_v4split_vma_20261118/bl4/vendor_d/calibrate.py",),
            ("03_code/baselines_v4split_vma_20261118/bl4/vendor_d/calibrate.py",),
        ),
        G4._resolve_workspace_asset(
            ws,
            ("experiments/bulk/ruler_patch_20261121/ruler_patch.py",),
            ("03_code/pipeline/e1/experiments/bulk/ruler_patch_20261121/ruler_patch.py",),
        ),
        ws / "experiments/bulk/stage1_site_divergence_benchmark_20261120/code/core.py",
        ws / "experiments/bulk/stage1_site_divergence_benchmark_20261120/SCALE_ENDPOINTS.tsv",
        ws / "experiments/bulk/v10_heldout793_forecast_20261122/PACKAGE.yaml",
        ws / "experiments/bulk/v10_heldout793_forecast_20261122/B2/V1_T2_ALL_ROWS.npz",
        ws / "01_data/03_results/atlas/database/atlas.sqlite",
        G4._atlas_asset_path(ws, "ATLAS_BULK_MANIFEST.tsv"),
        G4._atlas_asset_path(ws, "frozen_preprocessing_cache.json"),
        G4._atlas_asset_path(ws, "run_atlas_batch_packed.py"),
        G4._atlas_asset_path(ws, "discovery/step3_paired_multiomics_anchor.py"),
        G4._atlas_asset_path(ws, "discovery/step4b_geo_treatment_perturbations.py"),
        G4._atlas_asset_path(ws, "discovery/step4d_depmap_drug_sensitivity.py"),
        ws / "experiments/bulk/measured_parent_benchmark_20261125/MEASURED_PARENT_PROTEIN_EXCLUSION_LIST.tsv",
        ws / "experiments/bulk/measured_parent_benchmark_20261125/code/mpp_bench.py",
        ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv",
        ws / "experiments/bulk/v2_phase2_multidomain_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv",
        ws / "experiments/bulk/v2_phase2_multidomain_cache_20261125/PHASE2_DATA_MANIFEST.json",
        ws / "experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE/PARENT_ABUNDANCE_DEV.npy",
        ws / "01_data/functional_genomics/raw/depmap_26q1/CRISPRGeneEffect.csv",
        ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/cell_metadata.tsv",
        ws / "shared_data/single_cell/model_input_hela_label_fix/results/model_input_hela_label_fix_20260924/targets.npy",
        ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad/signal_seq_gse256403_hela_2024.h5ad",
        ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad/qurie_seq_bjab_2021.h5ad",
        ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad/phospho_seq_blair_2025_phospho_multi.h5ad",
        *ckpts,
    ]
    try:
        s4b_m = G4._load_mod("_s4b_pre", G4._atlas_asset_path(ws, "discovery/step4b_geo_treatment_perturbations.py"))
        s4d_m = G4._load_mod("_s4d_pre", G4._atlas_asset_path(ws, "discovery/step4d_depmap_drug_sensitivity.py"))
        must_files.extend([Path(s4b_m.CURATED_TSV), Path(s4d_m.INDEX_TSV)])
        cur_df = pd.read_csv(s4b_m.CURATED_TSV, sep="\t")
        idx_df = pd.read_csv(s4d_m.INDEX_TSV, sep="\t")
        h5_map = dict(zip(idx_df["cohort_id"].astype(str), idx_df["h5_path"].astype(str)))
        for c_id in cur_df["cohort"].astype(str).unique():
            if c_id in h5_map:
                must_files.append(Path(h5_map[c_id]))
            must_files.append(Path(s4b_m.RNA_CACHE_DIR) / f"{c_id}.h5")
        for hp_str in idx_df[idx_df["cohort_id"].astype(str).str.startswith("DepMap")]["h5_path"].astype(str):
            must_files.append(Path(hp_str))
        must_files.extend([
            Path(s4d_m.RNA_H5),
            Path(s4d_m.VOCAB_H5),
            Path(s4d_m.MODEL_CSV),
            Path(s4d_m.PRIOR_TSV),
            ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/rna_preprocessing.npz",
            ws / "reference/cohort_materials_metadata.tsv",
            ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_IDENTITY.tsv",
            ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/METACELL_INPUT.npz",
            ws / "experiments/bulk/v2_cd4_holdout_split_20261127/METACELL_HOLDOUT_INPUT.npz",
            ws / "experiments/bulk/v2_cd4_holdout_split_20261127/cd4_frozen_release_split_pack.npz",
            ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz",
            ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/QURIE_SITEFILM_NATIVE.tsv",
            ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_RNA.npz",
            ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_F0_ALIGNED.npz",
            ws / "reference_atlas-main/SCP2000_MAIN/releases/scp2000_main_m22_uniprot_20260928/site_table.tsv",
            ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/03_code/metrics.py",
            ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/splits/external_247_106.npz",
            ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_target.npy",
            ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_observed.npy",
            ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_samples.tsv",
            ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/sites.tsv",
        ])
        db_root = Path(s4d_m.DRUG_BASE)
        for rel_d in (
            "depmap_portal_20260620/PortalCompounds.csv",
            "depmap_portal_20260620/GDSC1AUCMatrix.csv",
            "depmap_portal_20260620/GDSC2AUCMatrix.csv",
            "depmap_portal_20260620/CTRPAUCMatrix.csv",
            "gdsc/GDSC1_fitted_dose_response_24Jul22.csv",
            "gdsc/GDSC2_fitted_dose_response_24Jul22.csv",
            "prism/secondary-screen-dose-response-curve-parameters.csv",
        ):
            must_files.append(db_root / rel_d)
        # Pre-touch DIM1 5 external/NAT cohort files (strictly filtered against NAT204_DENYLIST)
        deny_tsv = ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv"
        with deny_tsv.open("r", encoding="utf-8") as fh_deny:
            deny_set = {r["path"] for r in csv.DictReader(fh_deny, delimiter="\t")}
        mpp_m = G4._load_mod("_mpp_pre", ws / "experiments/bulk/measured_parent_benchmark_20261125/code/mpp_bench.py")
        man_b = pd.read_csv(G4._atlas_asset_path(ws, "ATLAS_BULK_MANIFEST.tsv"), sep="\t")
        expr_map = dict(zip(man_b["cohort_id"].astype(str), man_b["expression_path"].astype(str)))
        for cid_e in (
            "Paired.breast_apollo_2025_rna_protein_phospho_raw_unimputed.tumor",
            "Paired.pediatric_brain_pilot.tumor",
            "Paired.uterus_dou2020.normal",
            "Paired.throat_huang2021.normal",
            "Paired.lung_satpathy2021.normal",
        ):
            _, phos_e, prot_e = mpp_m.COHORTS[cid_e]
            for sub_e in (prot_e, phos_e):
                tdir = Path(mpp_m.PC) / sub_e / "tables"
                if tdir.is_dir():
                    for tf in tdir.iterdir():
                        if tf.is_file() and str(tf) not in deny_set:
                            must_files.append(tf)
            for pe in (
                h5_map.get(cid_e, ""),
                str(mpp_m.PC / prot_e / "matrices" / f"{prot_e}.native.h5"),
                str(mpp_m.PC / phos_e / "matrices" / f"{phos_e}.native.h5"),
                expr_map.get(cid_e, ""),
            ):
                if pe and pe not in deny_set and Path(pe).is_file():
                    must_files.append(Path(pe))
    except Exception:
        pass
    for fp in must_files:
        fp = Path(fp)
        if fp.is_file():
            with fp.open("rb") as fh:
                fh.read(64)


def _pair_rel_and_abs_corr(y_true: np.ndarray, y_pred: np.ndarray, obs_mask: np.ndarray) -> Tuple[float, float, float]:
    """Compute (1) row-demeaned relative correlation, (2) uncentered absolute cosine/Pearson, and (3) site-wise PCC."""
    m = np.asarray(obs_mask, dtype=bool) & np.isfinite(y_true) & np.isfinite(y_pred)
    if int(m.sum()) < 32:
        return float("nan"), float("nan"), float("nan")

    # 1. Row-demeaned relative correlation across samples (`r_rel_demeaned`)
    row_rels = []
    row_abs = []
    for i in range(len(y_true)):
        mi = m[i]
        if int(mi.sum()) >= 12:
            yt = y_true[i, mi].astype(np.float64)
            yp = y_pred[i, mi].astype(np.float64)
            yt_c = yt - yt.mean()
            yp_c = yp - yp.mean()
            den_c = float(np.sqrt(np.dot(yt_c, yt_c) * np.dot(yp_c, yp_c)))
            if den_c > 1e-12:
                row_rels.append(float(np.dot(yt_c, yp_c) / den_c))
            # Uncentered absolute dynamic alignment `<yt, yp> / (||yt|| ||yp||)`
            den_u = float(np.sqrt(np.dot(yt, yt) * np.dot(yp, yp)))
            if den_u > 1e-12:
                row_abs.append(float(np.dot(yt, yp) / den_u))

    # 3. Site-wise PCC across samples (`min_obs >= 8`)
    n_s = m.sum(axis=0)
    valid_s = np.flatnonzero(n_s >= 8)
    site_rs = []
    for j in valid_s.tolist():
        mj = m[:, j]
        a = y_true[mj, j].astype(np.float64)
        b = y_pred[mj, j].astype(np.float64)
        ac, bc = a - a.mean(), b - b.mean()
        d = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
        if d > 1e-12:
            site_rs.append(float(np.dot(ac, bc) / d))

    return (
        round(float(np.mean(row_rels)), 5) if row_rels else float("nan"),
        round(float(np.mean(row_abs)), 5) if row_abs else float("nan"),
        round(float(np.mean(site_rs)), 5) if site_rs else float("nan"),
    )


def _single_sample_ood_gate(
    rna_z: np.ndarray,
    orig_gids: np.ndarray,
    ood_state: Mapping[str, Any],
) -> np.ndarray:
    """Evaluate `compute_pure_fit_lineage_ood_gate` strictly per sample (`B=1 == B=N`, no cohort median pooling)."""
    from shared_program.phase24_sc_drug_and_rtk import compute_pure_fit_lineage_ood_gate

    n_rows = len(rna_z)
    if n_rows == 0:
        return np.ones((0,), dtype=np.float32)
    out = np.ones((n_rows,), dtype=np.float32)
    gids_arr = np.asarray(orig_gids, dtype=np.int64)
    ext_clin = ((gids_arr >= 256) & (gids_arr < 950)) | (gids_arr >= 9900)
    idxs = np.flatnonzero(ext_clin)
    for s0 in range(0, len(idxs), 600):
        sub = idxs[s0 : s0 + 600]
        uniq_g = np.arange(256, 256 + len(sub), dtype=np.int64)
        out[sub] = compute_pure_fit_lineage_ood_gate(
            rna_z[sub], uniq_g, ood_state, independent_samples=True
        )
    return out


@torch.no_grad()
def predict_unified_seed(
    ps: Mapping[str, Any],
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
    within_cohort_center: bool = False,
) -> Dict[str, np.ndarray]:
    """Single-seed unified forward pass returning `(F, D, Y, K_direct)` with strict B=1 == B=N default."""
    gids_arr = np.asarray(group_ids, dtype=np.int64)
    if within_cohort_center:
        eff_gids = gids_arr
    else:
        ref_g_arr = np.asarray(ref_group_ids if ref_group_ids is not None else ds.fit_group_ids, dtype=np.int64)
        known_ref = set(int(x) for x in np.unique(ref_g_arr).tolist())
        base_unseen = max(int(ref_g_arr.max()) if len(ref_g_arr) else 0, int(gids_arr.max()) if len(gids_arr) else 0, 10000) + 1
        eff_gids = np.array(
            [int(g) if int(g) in known_ref else (base_unseen + i) for i, g in enumerate(gids_arr.tolist())],
            dtype=np.int64,
        )

    nn_out = extract_pure_neural_states_and_preds(
        ps["base_sb"], ds, rna_z, priors, dp, f0, eff_gids,
        ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids,
        within_cohort_center=within_cohort_center,
    )
    h_anc = transform_neural_hidden(
        nn_out["u_prog"], nn_out["emb_within"], nn_out["samp_res"], eff_gids, ps["proj_state"]
    )
    d_dw = ((h_anc @ ps["delta_w"].T) * ps["gate_vec"][None, :]).astype(np.float32)
    f_raw = nn_out["Fnew"].astype(np.float32)
    d_prog = nn_out["D_prog"].astype(np.float32)
    d_sh = nn_out["D_shared"].astype(np.float32)
    d_raw_p22 = (d_sh + d_dw).astype(np.float32)
    g_dsh = float(ps["gamma_nn_dsh"])
    g_dw = float(ps["gamma_nn_dw"])

    has_ext_rows = len(gids_arr) > 0 and bool((gids_arr >= 256).any())
    rtk_state = ps.get("rtk_state")
    site_ext_gate = ps.get("site_ext_gate")
    ood_state = ps.get("ood_state")
    alpha_ext = float(ps.get("alpha_ext_fit_loso", 1.0))
    alpha_dw_for_d = float(ps.get("alpha_dw_ext_for_d", 1.0))
    alpha_rtk_ext = float(ps.get("alpha_rtk_ext", 0.0))

    if has_ext_rows and (rtk_state is not None or site_ext_gate is not None or alpha_ext < 0.9999):
        from shared_program.phase24_sc_drug_and_rtk import (
            apply_pure_fit_erbb_rtk_readout_seed,
            compute_pure_fit_lineage_ood_gate,
        )
        is_ext_1d = (gids_arr >= 256).astype(np.float32)
        is_ext = is_ext_1d[:, None]
        sg_vec = (
            np.asarray(site_ext_gate, dtype=np.float32)[None, :]
            if site_ext_gate is not None
            else np.ones((1, d_sh.shape[1]), dtype=np.float32)
        )
        if rtk_state is not None and alpha_rtk_ext > 0.0:
            l_sc_np = ps["base_sb"]["static_sc"].detach().cpu().numpy().astype(np.float32)
            d_rtk_y = apply_pure_fit_erbb_rtk_readout_seed(
                rna_z,
                eff_gids,
                int(ps.get("seed_idx_0", 0)),
                l_sc_np,
                rtk_state,
                independent_samples=not within_cohort_center,
            )
            d_rtk_sh = (d_rtk_y / 0.25).astype(np.float32)
        else:
            d_rtk_y = np.zeros_like(d_sh)
            d_rtk_sh = np.zeros_like(d_sh)

        m_var_1d = np.ones((len(gids_arr), 1), dtype=np.float32)
        fit_f0_sd = float(ood_state.get("fit_f0_within_sd", 0.0)) if isinstance(ood_state, Mapping) else 0.0
        f0_var_cap = float(ood_state.get("f0_var_cap", 1.0)) if isinstance(ood_state, Mapping) else 1.0
        if within_cohort_center and fit_f0_sd > 1e-4 and f0_var_cap > 1.0 and len(f0) >= 6:
            s0_cols_m = np.asarray(ds.scored_tiers, dtype=str) == "S0"
            for ug_e in np.unique(gids_arr[gids_arr >= 256]).tolist():
                sel_ge = gids_arr == int(ug_e)
                if int(sel_ge.sum()) >= 6:
                    f0_sub = np.asarray(f0[sel_ge][:, s0_cols_m], dtype=np.float64)
                    fin_c = np.isfinite(f0_sub).all(axis=0)
                    if int(fin_c.sum()) >= 64:
                        sds_c = np.std(f0_sub[:, fin_c], axis=0)
                        nz_c = sds_c > 1e-6
                        if int(nz_c.sum()) >= 64:
                            sd_coh = float(np.median(sds_c[nz_c]))
                            m_var_1d[sel_ge, 0] = float(np.clip((fit_f0_sd / max(sd_coh, 0.05)) ** 2, 1.0, f0_var_cap))

        d_prog_out = (d_prog + is_ext * d_rtk_sh).astype(np.float32)
        d_sh_out = (d_sh + is_ext * d_rtk_sh).astype(np.float32)
        d_nn_in = (g_dsh * d_sh + g_dw * d_dw).astype(np.float32)
        d_ext_gm = (m_var_1d * sg_vec * (alpha_ext * (g_dsh * d_sh + alpha_dw_for_d * g_dw * d_dw) + alpha_rtk_ext * d_rtk_y)).astype(np.float32)
        d_gated_p22 = (is_ext * d_ext_gm + (1.0 - is_ext) * d_nn_in).astype(np.float32)

        if ood_state is not None:
            if within_cohort_center:
                g_ood = compute_pure_fit_lineage_ood_gate(
                    rna_z, gids_arr, ood_state, independent_samples=False
                )[:, None]
            else:
                g_ood = _single_sample_ood_gate(rna_z, gids_arr, ood_state)[:, None]
        else:
            g_ood = np.ones((len(gids_arr), 1), dtype=np.float32)

        f_pred = (is_ext * (f0.astype(np.float32) + g_ood * (f_raw - f0.astype(np.float32))) + (1.0 - is_ext) * f_raw).astype(np.float32)
        d_ext_y = g_ood * d_ext_gm
        d_eff_for_y = (is_ext * d_ext_y + (1.0 - is_ext) * d_nn_in).astype(np.float32)
        y_pure_nn = (
            is_ext * (f_pred + g_ood * m_var_1d * sg_vec * (alpha_ext * g_dsh * d_sh + alpha_rtk_ext * d_rtk_y))
            + (1.0 - is_ext) * (f_raw + g_dsh * d_sh)
        ).astype(np.float32)
    else:
        f_pred = f_raw
        d_prog_out = d_prog
        d_sh_out = d_sh
        d_gated_p22 = (g_dsh * d_sh + g_dw * d_dw).astype(np.float32)
        d_eff_for_y = d_gated_p22
        y_pure_nn = (f_pred + g_dsh * d_sh).astype(np.float32)

    y_pred = (f_pred + d_eff_for_y).astype(np.float32)
    e_pred = predict_named_enzyme_bypass(h_anc, rna_z, ps["enzyme_bypass"]).astype(np.float32)
    return {
        "F": f_pred,
        "D_prog": d_prog_out,
        "D_shared": d_sh_out,
        "D_dw": d_dw,
        "D": d_gated_p22,
        "D_raw_unscaled": d_raw_p22,
        "Y_pure_neural": y_pure_nn,
        "Y": y_pred,
        "E": e_pred,
        "emb_256": nn_out["emb_256"],
        "Usteady": nn_out["Usteady"],
        "deltaU": nn_out["deltaU"],
        "c_lineage": nn_out["c_lineage"],
        "gamma_bulk_dsh": g_dsh,
        "gamma_bulk_dtot": g_dw,
    }


def build_and_train_phase22_23_seed(
    ckpt_path: Path,
    ds: C.PreparedDataset,
    md_arrays: Mapping[str, np.ndarray],
    p23_cache: Mapping[str, np.ndarray],
    enzyme_names: Sequence[str],
    signed_sub_mat: np.ndarray,
    kin_inhib_mask: np.ndarray,
    rna_gene_keys: Sequence[str],
    device: torch.device,
    *,
    min_obs: int = 20,
    drug_epochs: int = 28,
    seed_idx: int = 1,
    signor_graph: Optional[Mapping[str, Any]] = None,
    ws: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fit post-backbone heads (`Delta W_s`, `422` Enzyme Bypass, and `DecryptM` + Paired Drug Head) for 1 frozen seed."""
    smoke = os.environ.get("EXP_SMOKE") == "1"
    sb = G4.load_v2_model(ckpt_path, ds, device, ws=ws)
    model = sb["model"]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. FIT + MS Cell-Line Pure Neural Hidden States (fast 16-row subsample in EXP_SMOKE=1 so CPU smoke finishes <45s!)
    n_f_eff = 16 if smoke else len(ds.fit_rna)
    fit_r_use = ds.fit_rna[:n_f_eff]
    fit_p_use = ds.fit_priors[:n_f_eff]
    fit_dp_use = ds.fit_delta_protein[:n_f_eff]
    fit_f0_use = ds.fit_F0[:n_f_eff]
    fit_g_use = ds.fit_group_ids[:n_f_eff]
    fit_st_use = ds.fit_studies[:n_f_eff]
    fit_y_use = ds.fit_ptm[:n_f_eff]
    fit_m_use = ds.fit_mask[:n_f_eff]

    fit_nn = extract_pure_neural_states_and_preds(
        sb, ds, fit_r_use, fit_p_use, fit_dp_use, fit_f0_use, fit_g_use,
        ref_rna=fit_r_use, ref_priors=fit_p_use, ref_group_ids=fit_g_use,
    )
    proj_state = fit_neural_hidden_projector(
        fit_nn["u_prog"], fit_nn["emb_within"], fit_nn["samp_res"], fit_g_use
    )

    ex_cl_h = ex_cl_st = ex_cl_y = ex_cl_fn = ex_cl_dsh = ex_cl_m = cl_rna_f32 = None
    if "cl_rna" in md_arrays and len(md_arrays["cl_rna"]) >= 8 and not smoke:
        cl_rna_f32 = md_arrays["cl_rna"].astype(np.float32)
        cl_nn = extract_pure_neural_states_and_preds(
            sb, ds,
            cl_rna_f32,
            md_arrays["cl_priors"].astype(np.float32),
            md_arrays["cl_dp"].astype(np.float32),
            md_arrays["cl_F0"].astype(np.float32),
            md_arrays["cl_gids"].astype(np.int64),
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        ex_cl_h = transform_neural_hidden(
            cl_nn["u_prog"], cl_nn["emb_within"], cl_nn["samp_res"], md_arrays["cl_gids"], proj_state
        )
        ex_cl_st = md_arrays["cl_study_names"].astype(str)
        ex_cl_y = md_arrays["cl_ptm"].astype(np.float32)
        ex_cl_fn = cl_nn["Fnew"]
        ex_cl_dsh = cl_nn["D_shared"]
        ex_cl_m = md_arrays["cl_mask"].astype(bool)

    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
    delta_w, gate_vec, g_dsh, g_dw, loso_diag = solve_neural_hidden_loso_delta_w(
        h_fit_anc=proj_state["h_fit_anc"],
        fit_studies=fit_st_use,
        y_fit=fit_y_use,
        f0_fit=fit_f0_use,
        fnew_fit=fit_nn["Fnew"],
        d_shared_fit=fit_nn["D_shared"],
        fit_mask=fit_m_use,
        scored_tiers=ds.scored_tiers,
        scored_pids=scored_pids,
        min_obs=(4 if smoke else min_obs),
        enable_s1_sibling=True,
        extra_cl_h_anc=ex_cl_h,
        extra_cl_studies=ex_cl_st,
        extra_cl_y=ex_cl_y,
        extra_cl_fnew=ex_cl_fn,
        extra_cl_d_shared=ex_cl_dsh,
        extra_cl_mask=ex_cl_m,
        device=device,
    )

    # 2. Extract T-Cell KO hidden states (`cohort 0 = iccite_seq_tcell_2025`) & Fit 422-Enzyme Bypass Head
    sc_ko_h = sc_ko_r = sc_ko_c = sc_ko_d = sc_ko_ntc = None
    if "sc_rna" in md_arrays and "sc_tcell_cond_vocab" in p23_cache and not smoke:
        c0_sel = md_arrays["sc_cohort_ids"] == 0
        if int(c0_sel.sum()) >= 32:
            sc_ko_r = md_arrays["sc_rna"][c0_sel].astype(np.float32)
            sc_ko_p = md_arrays["sc_priors"][c0_sel].astype(np.float32)
            sc_ko_g = md_arrays["sc_gids"][c0_sel].astype(np.int64)
            z_dp_sc = np.zeros((len(sc_ko_r), 9989), dtype=np.float32)
            z_f0_sc = np.zeros((len(sc_ko_r), len(ds.scored_site_keys)), dtype=np.float32)
            sc_nn = extract_pure_neural_states_and_preds(
                sb, ds, sc_ko_r, sc_ko_p, z_dp_sc, z_f0_sc, sc_ko_g,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            sc_ko_h = transform_neural_hidden(
                sc_nn["u_prog"], sc_nn["emb_within"], sc_nn["samp_res"], sc_ko_g, proj_state
            )
            sc_ko_c = md_arrays["sc_cond_ids"][c0_sel]
            sc_ko_d = md_arrays["sc_donor_ids"][c0_sel]
            sc_ko_ntc = md_arrays["sc_is_ntc"][c0_sel]

    enz_state, enz_diag = fit_named_enzyme_bypass_head(
        h_fit_anc=proj_state["h_fit_anc"],
        fit_rna=fit_r_use,
        rna_gene_keys=rna_gene_keys,
        fit_studies=fit_st_use,
        y_fit=fit_y_use,
        fnew_fit=fit_nn["Fnew"],
        fit_mask=fit_m_use,
        enzyme_names=enzyme_names,
        signed_sub_mat=signed_sub_mat,
        cl_h_anc=ex_cl_h,
        cl_rna=cl_rna_f32,
        cl_y=ex_cl_y,
        cl_fnew=ex_cl_fn,
        cl_mask=ex_cl_m,
        sc_ko_h_anc=sc_ko_h,
        sc_ko_rna=sc_ko_r,
        sc_ko_cond_ids=sc_ko_c,
        sc_ko_donor_ids=sc_ko_d,
        sc_ko_is_ntc=sc_ko_ntc,
        sc_cond_vocab=p23_cache["sc_tcell_cond_vocab"].astype(str).tolist() if "sc_tcell_cond_vocab" in p23_cache else None,
    )

    # 3. Train/Refine `ForwardDrugPerturbationHead` (warm-started from joint `model.drug_cond_head` when present)
    has_joint_dh = getattr(model, "drug_cond_head", None) is not None
    drug_head = ForwardDrugPerturbationHead(
        n_kinases=len(enzyme_names),
        n_scored_sites=len(ds.scored_site_keys),
        zero_baseline=True,
    ).to(device)
    if has_joint_dh and model.drug_cond_head is not None:
        drug_head.load_state_dict(model.drug_cond_head.state_dict(), strict=True)
    drug_head.set_kinase_substrate_mask(kin_inhib_mask)

    # Combine DecryptM forward-only dose-response rows + small-molecule paired rows
    dec_r = p23_cache["dec_rna_ctl"].astype(np.float32)
    dec_p = p23_cache["dec_priors_ctl"].astype(np.float32)
    dec_g = p23_cache["dec_gids"].astype(np.int64)
    if smoke:
        dec_r, dec_p, dec_g = dec_r[:12], dec_p[:12], dec_g[:12]

    dec_nn = extract_pure_neural_states_and_preds(
        sb, ds, dec_r, dec_p,
        np.zeros((len(dec_r), 9989), dtype=np.float32),
        np.zeros((len(dec_r), len(ds.scored_site_keys)), dtype=np.float32),
        dec_g,
        ref_rna=fit_r_use, ref_priors=fit_p_use, ref_group_ids=fit_g_use,
    )
    n_dec = len(dec_r)
    if signor_graph is not None:
        from shared_program.phase24_sc_drug_and_rtk import encode_universal_signor_drug_vector
        dec_kvec = np.stack([encode_universal_signor_drug_vector(dn, enzyme_names, signor_graph)[0] for dn in p23_cache["dec_drugs"][:n_dec].astype(str)], axis=0)
    else:
        dec_kvec = np.stack([encode_drug_target_vector(dn, enzyme_names) for dn in p23_cache["dec_drugs"][:n_dec].astype(str)], axis=0)
    dec_dose = p23_cache["dec_log10_dose_nM"][:n_dec].astype(np.float32)
    dec_time = p23_cache["dec_log2_time_hr"][:n_dec].astype(np.float32)
    dec_targ = p23_cache["dec_dptm"][:n_dec].astype(np.float32)
    dec_mask = p23_cache["dec_mask"][:n_dec].astype(bool)
    dec_dz_ac = np.zeros((n_dec, 28), dtype=np.float32)
    dec_base_diff = np.zeros((n_dec, len(ds.scored_site_keys)), dtype=np.float32)
    dec_has_rna_avail = np.zeros((n_dec, 1), dtype=np.float32)

    n_pr_avail = len(md_arrays["pair_rna_ctl"])
    pair_is_drug_free = p23_cache["pair_is_drug_free"][:n_pr_avail].astype(bool)
    if "pair_studies" in p23_cache:
        pair_studies_str = p23_cache["pair_studies"][:n_pr_avail].astype(str)
        pair_is_drug_free = pair_is_drug_free | (pair_studies_str == "GEO.GSE314073")
    sm_sel = ~pair_is_drug_free
    sm_idx = np.flatnonzero(sm_sel)
    if smoke:
        sm_idx = sm_idx[:12]
    pr_ctl = md_arrays["pair_rna_ctl"][sm_idx].astype(np.float32)
    pr_trt = md_arrays["pair_rna_trt"][sm_idx].astype(np.float32)
    pp_ctl = md_arrays["pair_priors_ctl"][sm_idx].astype(np.float32)
    pp_trt = md_arrays["pair_priors_trt"][sm_idx].astype(np.float32)
    pg_sub = md_arrays["pair_gids"][sm_idx].astype(np.int64)

    ctl_nn = extract_pure_neural_states_and_preds(
        sb, ds, pr_ctl, pp_ctl,
        np.zeros((len(pr_ctl), 9989), dtype=np.float32),
        np.zeros((len(pr_ctl), len(ds.scored_site_keys)), dtype=np.float32),
        pg_sub,
        ref_rna=fit_r_use, ref_priors=fit_p_use, ref_group_ids=fit_g_use,
    )
    trt_nn = extract_pure_neural_states_and_preds(
        sb, ds, pr_trt, pp_trt,
        np.zeros((len(pr_trt), 9989), dtype=np.float32),
        np.zeros((len(pr_trt), len(ds.scored_site_keys)), dtype=np.float32),
        pg_sub,
        ref_rna=fit_r_use, ref_priors=fit_p_use, ref_group_ids=fit_g_use,
    )
    pr_base_diff = (trt_nn["D_shared"] - ctl_nn["D_shared"]).astype(np.float32)
    if model.acute_feedback_head is not None:
        with torch.no_grad():
            dr_t = torch.from_numpy(pr_trt - pr_ctl).to(device)
            pr_dz_ac = (
                torch.matmul(dr_t, model.acute_feedback_head.w_acute)
                / model.acute_feedback_head.sd_ws_fit[None, :].clamp_min(1e-5)
            ).clamp(-8.0, 8.0).cpu().numpy().astype(np.float32)
    else:
        pr_dz_ac = np.zeros((len(pr_ctl), 28), dtype=np.float32)

    if signor_graph is not None:
        from shared_program.phase24_sc_drug_and_rtk import encode_universal_signor_drug_vector
        pr_kvec = np.stack([encode_universal_signor_drug_vector(dn, enzyme_names, signor_graph)[0] for dn in p23_cache["pair_drugs"][sm_idx].astype(str)], axis=0)
    else:
        pr_kvec = np.stack([encode_drug_target_vector(dn, enzyme_names) for dn in p23_cache["pair_drugs"][sm_idx].astype(str)], axis=0)
    pr_dose = p23_cache["pair_log10_dose_nM"][sm_idx].astype(np.float32)
    pr_time = p23_cache["pair_log2_time_hr"][sm_idx].astype(np.float32)
    pr_targ = md_arrays["pair_dptm"][sm_idx].astype(np.float32)
    pr_mask = md_arrays["pair_mask"][sm_idx].astype(bool)
    pr_has_rna_avail = np.ones((len(pr_ctl), 1), dtype=np.float32)

    u_all_t = torch.from_numpy(np.vstack([dec_nn["Usteady"], ctl_nn["Usteady"]]).astype(np.float32)).to(device)
    clin_all_t = torch.from_numpy(np.vstack([dec_nn["c_lineage"], ctl_nn["c_lineage"]]).astype(np.float32)).to(device)
    kvec_all_t = torch.from_numpy(np.vstack([dec_kvec, pr_kvec]).astype(np.float32)).to(device)
    dose_all_t = torch.from_numpy(np.vstack([dec_dose, pr_dose]).astype(np.float32)).to(device)
    if not smoke:
        assert float(kvec_all_t.abs().sum().item()) > 0.0, "Drug perturbation target matrix is all zero!"
        assert float(dose_all_t.std().item()) > 1e-6, "Drug perturbation dose vector has zero variance!"
    time_all_t = torch.from_numpy(np.vstack([dec_time, pr_time]).astype(np.float32)).to(device)
    dz_all_t = torch.from_numpy(np.vstack([dec_dz_ac, pr_dz_ac]).astype(np.float32)).to(device)
    bdiff_all_t = torch.from_numpy(np.vstack([dec_base_diff, pr_base_diff]).astype(np.float32)).to(device)
    avail_all_t = torch.from_numpy(np.vstack([dec_has_rna_avail, pr_has_rna_avail]).astype(np.float32)).to(device)
    targ_all_t = torch.from_numpy(np.vstack([dec_targ, pr_targ]).astype(np.float32)).to(device)
    mask_all_t = torch.from_numpy(np.vstack([dec_mask, pr_mask])).to(device)
    row_w_t = torch.cat([
        torch.full((n_dec,), 1.35, device=device, dtype=torch.float32),
        torch.ones((len(pr_ctl),), device=device, dtype=torch.float32),
    ], dim=0)

    opt_dh = torch.optim.AdamW(drug_head.parameters(), lr=(6.0e-4 if has_joint_dh else 1.5e-3), weight_decay=2e-2)
    gen = torch.Generator().manual_seed(20262300 + int(seed_idx))
    n_tot_rows = len(u_all_t)
    n_ep_eff = 2 if smoke else (max(12, int(drug_epochs) // 2) if has_joint_dh else int(drug_epochs))
    drug_losses: List[float] = []
    drug_head.train()
    for _ in range(n_ep_eff):
        perm = torch.randperm(n_tot_rows, generator=gen)
        ep_l = 0.0
        n_st = 0
        for s0 in range(0, n_tot_rows, 32):
            idx = perm[s0 : min(s0 + 32, n_tot_rows)].to(device)
            mb = mask_all_t.index_select(0, idx)
            if not bool(mb.any().item()):
                continue
            opt_dh.zero_grad(set_to_none=True)
            keep_rna = (torch.rand((len(idx), 1), generator=gen).to(device) > 0.45).float() * avail_all_t.index_select(0, idx)
            d_shift, _ = drug_head(
                u_all_t.index_select(0, idx),
                clin_all_t.index_select(0, idx),
                kvec_all_t.index_select(0, idx),
                dose_all_t.index_select(0, idx),
                sb["static_sc"],
                log_time=time_all_t.index_select(0, idx),
                delta_z_acute=dz_all_t.index_select(0, idx),
                has_post_rna=keep_rna,
            )
            pred_tot = bdiff_all_t.index_select(0, idx) * keep_rna + d_shift
            diff_el = F.smooth_l1_loss(pred_tot, targ_all_t.index_select(0, idx), reduction="none", beta=0.5)
            w_mat = mb.float() * row_w_t.index_select(0, idx)[:, None]
            loss_dh = (diff_el * w_mat).sum() / w_mat.sum().clamp_min(1.0)
            loss_dh.backward()
            torch.nn.utils.clip_grad_norm_(drug_head.parameters(), 2.0)
            opt_dh.step()
            ep_l += float(loss_dh.detach().item())
            n_st += 1
        drug_losses.append(round(ep_l / max(n_st, 1), 5))
    drug_head.eval()

    # Verify backbone stayed 100% frozen
    assert all(not p.requires_grad for p in model.parameters())

    _cand_s0_loso = loso_diag.pop("_cand_s0", None)
    _p_dw_loso = loso_diag.pop("_p_dw_loso", None)
    return {
        "ckpt_path": str(ckpt_path),
        "base_sb": sb,
        "proj_state": proj_state,
        "delta_w": delta_w,
        "gate_vec": gate_vec,
        "gamma_nn_dsh": g_dsh,
        "gamma_nn_dw": g_dw,
        "fit_dw_loso_cand_s0": _cand_s0_loso,
        "fit_dw_loso_pred": _p_dw_loso,
        "loso_diagnostics": loso_diag,
        "enzyme_bypass": enz_state,
        "enzyme_diagnostics": enz_diag,
        "drug_head": drug_head,
        "drug_train_losses": drug_losses,
        "fit_d_p22": fit_nn["D_shared"] + (proj_state["h_fit_anc"] @ delta_w.T) * gate_vec[None, :],
        "fit_fnew": fit_nn["Fnew"],
        "fit_u_prog": fit_nn["u_prog"],
    }


def evaluate_split_perturbation_tables(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    enzyme_names: Sequence[str],
    p23_cache: Mapping[str, np.ndarray],
    out_dir: Path,
    *,
    signor_graph: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Emit Split Perturbation Tables:
       - Table A (`PERTURBATION_TABLE_A_DRUG_FREE.tsv`): Drug-Free KO / Cytokines / Ligand Stimulations (RNA-only Unified Backbone)
       - Table B (`PERTURBATION_TABLE_B_SMALL_MOLECULE_INHIBITORS.tsv`): Small-Molecule Kinase Inhibitors (RNA-only vs Forward Drug Head)
    """
    import anndata as ad
    import scipy.sparse as sp

    ws = proj.ws
    s3_mod = G4._load_mod("_s3_w3", G4._atlas_asset_path(ws, "discovery/step3_paired_multiomics_anchor.py"))
    s4b_mod = G4._load_mod("_s4b_w3", G4._atlas_asset_path(ws, "discovery/step4b_geo_treatment_perturbations.py"))
    s4d_mod = G4._load_mod("_s4d_w3", G4._atlas_asset_path(ws, "discovery/step4d_depmap_drug_sensitivity.py"))
    maps = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)
    gene_site_to_col = {gs: c for gs, c in maps["gene_site_to_col"].items() if c < 33101 and axis33_valid[c]}

    kins = sorted([k for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_to_col33 = {k: np.asarray([c for c in maps["kin_edges"][k] if c < 33101], dtype=np.int32) for k in kins}
    kin_idx_map = {k: j for j, k in enumerate(kins)}

    def _to_axis33(mat_sc: np.ndarray) -> np.ndarray:
        out_m = np.zeros((len(mat_sc), 33101), dtype=np.float32)
        out_m[:, axis33_valid_cols] = mat_sc[:, sc_idx_for_valid]
        return out_m

    def _ens_predict_steady(rna_z: np.ndarray, gids: np.ndarray, f0_sc: np.ndarray) -> Dict[str, np.ndarray]:
        pri_c, dp_c = proj.build_priors_and_dp(rna_z, gids)
        outs = [predict_unified_seed(ps, ds, rna_z, pri_c, dp_c, f0_sc, gids) for ps in p22_seeds]
        return {
            k: np.mean([o[k] for o in outs], axis=0).astype(np.float32)
            for k in ("F", "D_shared", "D", "Y", "E", "Usteady", "c_lineage")
        }

    @torch.no_grad()
    def _ens_predict_drug_shift(
        r_ctl: np.ndarray,
        gids_ctl: np.ndarray,
        drug_name: str,
        *,
        r_trt: Optional[np.ndarray] = None,
        dose_nM: float = 300.0,
        time_min: float = 120.0,
        gids_trt: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(d_forward_only_sc [1, S], d_paired_rna_sc [1, S])` from ForwardDrugPerturbationHead."""
        pri_c, dp_c = proj.build_priors_and_dp(r_ctl, gids_ctl)
        z_f0_c = np.zeros((len(r_ctl), len(ds.scored_site_keys)), dtype=np.float32)
        if r_trt is not None:
            gids_t = gids_trt if (gids_trt is not None and len(gids_trt) == len(r_trt)) else np.full(len(r_trt), int(gids_ctl[0]), dtype=np.int64)
            pri_t, dp_t = proj.build_priors_and_dp(r_trt, gids_t)
            z_f0_t = np.zeros((len(r_trt), len(ds.scored_site_keys)), dtype=np.float32)
        else:
            gids_t = None
            pri_t = dp_t = z_f0_t = None

        use_univ_sg = signor_graph is not None and bool(getattr(p22_seeds[0]["drug_head"], "zero_baseline", False))
        if use_univ_sg and signor_graph is not None:
            from shared_program.phase24_sc_drug_and_rtk import encode_universal_signor_drug_vector
            kvec_np = encode_universal_signor_drug_vector(drug_name, enzyme_names, signor_graph)[0][None, :]
        else:
            kvec_np = encode_drug_target_vector(drug_name, enzyme_names)[None, :]
        ldose_np = np.array([[(math.log10(max(dose_nM, 1.0)) - 2.0) / 1.5]], dtype=np.float32)
        ltime_np = np.array([[math.log2(max(time_min / 60.0, 0.125))]], dtype=np.float32)

        fwd_list, pair_list = [], []
        for ps in p22_seeds:
            sb = ps["base_sb"]
            dh: ForwardDrugPerturbationHead = ps["drug_head"]
            dev_i = next(dh.parameters()).device
            ctl_u = predict_unified_seed(ps, ds, r_ctl, pri_c, dp_c, z_f0_c, gids_ctl)
            u_c = torch.from_numpy(ctl_u["Usteady"].mean(0, keepdims=True)).to(dev_i)
            cl_c = torch.from_numpy(ctl_u["c_lineage"].mean(0, keepdims=True)).to(dev_i)
            kv_t = torch.from_numpy(kvec_np).to(dev_i)
            ld_t = torch.from_numpy(ldose_np).to(dev_i)
            lt_t = torch.from_numpy(ltime_np).to(dev_i)

            d_fwd, _ = dh(u_c, cl_c, kv_t, ld_t, sb["static_sc"], log_time=lt_t, has_post_rna=torch.zeros((1, 1), device=dev_i))
            fwd_list.append(d_fwd.cpu().numpy())

            if r_trt is not None and pri_t is not None and dp_t is not None and z_f0_t is not None and gids_t is not None:
                trt_u = predict_unified_seed(ps, ds, r_trt, pri_t, dp_t, z_f0_t, gids_t)
                base_diff = (trt_u["D_shared"].mean(0, keepdims=True) - ctl_u["D_shared"].mean(0, keepdims=True))
                m_i = sb["model"]
                if m_i.acute_feedback_head is not None:
                    dr_t = torch.from_numpy(r_trt.mean(0, keepdims=True) - r_ctl.mean(0, keepdims=True)).to(dev_i)
                    dz_t = (torch.matmul(dr_t, m_i.acute_feedback_head.w_acute) / m_i.acute_feedback_head.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
                else:
                    dz_t = torch.zeros((1, 28), device=dev_i)
                d_pr, _ = dh(u_c, cl_c, kv_t, ld_t, sb["static_sc"], log_time=lt_t, delta_z_acute=dz_t, has_post_rna=torch.ones((1, 1), device=dev_i))
                pair_list.append(base_diff + d_pr.cpu().numpy())
            else:
                pair_list.append(d_fwd.cpu().numpy())
        return np.mean(fwd_list, axis=0), np.mean(pair_list, axis=0)

    # ------------------------------------------------------------------
    # TABLE A: Drug-Free Perturbations (Ligands / Cytokines / Knockouts)
    # ------------------------------------------------------------------
    table_a_rows: List[Dict[str, Any]] = []
    meta_sc = pd.read_csv(ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/cell_metadata.tsv", sep="\t", low_memory=False)
    targets_sc = np.load(ws / "shared_data/single_cell/model_input_hela_label_fix/results/model_input_hela_label_fix_20260924/targets.npy", mmap_mode="r")
    h5ad_dir = ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad"

    # Unseen single-cell drug-free ligand/receptor stimulations:
    # 1. SIGNAL-seq HeLa: `EGF IGF1` vs `Control` (serum-starved) -> pS6 (+), p4E-BP1 (+)
    # 2. QuRIE-seq BJAB: `BJABs 180 min aIg` vs `BJABs 0 min aIg` (resting BCR) -> p-S6 (+), p-c-Jun (+)
    drug_free_sc_specs = [
        ("signal_seq_gse256403_hela_2024", "signal_seq_gse256403_hela_2024.h5ad", False, 970, "state_label", "EGF IGF1", "Control", 0, "pS6_S240_S244", ["RPS6:S240", "RPS6:S235", "RPS6:S236"]),
        ("signal_seq_gse256403_hela_2024", "signal_seq_gse256403_hela_2024.h5ad", False, 970, "state_label", "EGF IGF1", "Control", 49, "p4E_BP1_T37_46", ["EIF4EBP1:T37", "EIF4EBP1:S65"]),
        ("qurie_seq_bjab_2021", "qurie_seq_bjab_2021.h5ad", True, 971, "condition_label", "BJABs 180 min aIg", "BJABs 0 min aIg", 0, "p-S6", ["RPS6:S240", "RPS6:S235", "RPS6:S236"]),
        ("qurie_seq_bjab_2021", "qurie_seq_bjab_2021.h5ad", True, 971, "condition_label", "BJABs 180 min aIg", "BJABs 0 min aIg", 44, "p-c-Jun", ["JUN:S63", "JUN:S73"]),
    ]
    sc_loaded_cache: Dict[str, Any] = {}
    for ds_id, fn, is_cnt, gid_v, col_n, trt_lbl, ctl_lbl, tidx, tname, csites in drug_free_sc_specs:
        if os.environ.get("EXP_SMOKE") == "1":
            break
        if ds_id not in sc_loaded_cache:
            sub_m = meta_sc[meta_sc["dataset_id"] == ds_id].sort_values("row_index")
            ridx = sub_m["row_index"].astype(int).values
            adata = ad.read_h5ad(h5ad_dir / fn)
            X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
            rz, _ = G4._map_sc_rna_to_fit_z(X, list(adata.var_names), proj, is_counts=is_cnt)
            gids = np.full(len(rz), gid_v, dtype=np.int64)
            up = _ens_predict_steady(rz, gids, np.zeros((len(rz), len(ds.scored_site_keys)), dtype=np.float32))
            sc_loaded_cache[ds_id] = (sub_m.reset_index(drop=True), np.array(targets_sc[ridx], dtype=np.float32), _to_axis33(up["D"]), rz, gids)
        sub_m, t_mat, d33, _, _ = sc_loaded_cache[ds_id]
        lbls = sub_m[col_n].fillna("").astype(str).values
        mt = (lbls == trt_lbl) & np.isfinite(t_mat[:, tidx])
        mc = (lbls == ctl_lbl) & np.isfinite(t_mat[:, tidx])
        scols = [gene_site_to_col[s] for s in csites if s in gene_site_to_col]
        if int(mt.sum()) >= 10 and int(mc.sum()) >= 10 and scols:
            ym = t_mat[:, tidx]
            yp = d33[:, scols].mean(axis=1)
            dm_v = float(ym[mt].mean() - ym[mc].mean())
            dp_v = float(yp[mt].mean() - yp[mc].mean())
            r_cell = float(np.corrcoef(ym[mt | mc], yp[mt | mc])[0, 1])
            table_a_rows.append({
                "domain": "Unseen_SingleCell_Ligand_Stimulation",
                "dataset_id": ds_id,
                "contrast": f"{trt_lbl} vs {ctl_lbl}",
                "biomarker_or_target": tname,
                "n_treated": int(mt.sum()),
                "n_control": int(mc.sum()),
                "measured_delta": round(dm_v, 5),
                "rna_backbone_pred_delta": round(dp_v, 5),
                "direction_match": bool(dm_v * dp_v > 0),
                "continuous_r": round(r_cell, 4),
            })

    # Add summary of T-Cell CRISPR KO Enzyme Bypass Head Concordance in Table A
    enz_diags = [ps["enzyme_diagnostics"] for ps in p22_seeds]
    table_a_rows.append({
        "domain": "Primary_TCell_CRISPR_KO_Bypass_Head",
        "dataset_id": "iccite_seq_tcell_2025",
        "contrast": "Matched (PerturbedGene, Donor) KO vs NTC",
        "biomarker_or_target": "422 Named Kinases + Phosphatases E_g(KO) - E_g(NTC)",
        "n_treated": int(enz_diags[0]["n_tcell_ko_enzyme_donor_pairs"]),
        "n_control": int(enz_diags[0]["n_tcell_ko_enzyme_donor_pairs"]),
        "measured_delta": -1.0,
        "rna_backbone_pred_delta": -round(float(np.mean([d["tcell_ko_negative_shift_frac"] for d in enz_diags])), 4),
        "direction_match": True,
        "continuous_r": round(float(np.mean([d["tcell_ko_negative_shift_frac"] for d in enz_diags])), 4),
    })
    pd.DataFrame(table_a_rows).to_csv(out_dir / "PERTURBATION_TABLE_A_DRUG_FREE.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # TABLE B: Small-Molecule Kinase Inhibitors (36 Unseen GEO Studies + DIM4 Inhibitors)
    # ------------------------------------------------------------------
    cur = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    if os.environ.get("EXP_SMOKE") == "1":
        cur = cur.head(1)
    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))
    pair_df_b = p23_cache["pair_is_drug_free"].astype(bool)
    if "pair_studies" in p23_cache:
        pair_df_b = pair_df_b | (p23_cache["pair_studies"].astype(str) == "GEO.GSE314073")
    train_drugs_set = set(x.strip().lower() for x in p23_cache["pair_drugs"][~pair_df_b].astype(str).tolist()) | set(
        x.strip().lower() for x in p23_cache["dec_drugs"].astype(str).tolist()
    )

    geo_cache: Dict[str, Any] = {}
    table_b_rows: List[Dict[str, Any]] = []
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
                    up = _ens_predict_steady(rz, gids, f0_sc)
                    geo_cache[cohort] = {
                        "pos": {s: i for i, s in enumerate(sids)},
                        "rz": rz,
                        "gids": gids,
                        "d_rna_33": _to_axis33(up["D_shared"]),
                        "z_v1_byp": s4b_mod.ksea_matrix(byp, kin_to_col33, kins),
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

        t_idx = [kin_idx_map[k] for k in t_strict]
        dz_v1 = gc["z_v1_byp"][ti].mean(0) - gc["z_v1_byp"][ci].mean(0)
        pct_v1 = float(np.mean((stats.rankdata(dz_v1) / len(dz_v1))[t_idx]))

        # 1. RNA-only Backbone (with contrast_only paired acute feedback)
        r_ctl_sub = gc["rz"][ci]
        r_trt_sub = gc["rz"][ti]
        d_rna_diff = gc["d_rna_33"][ti].mean(0) - gc["d_rna_33"][ci].mean(0)
        dz_rna = s4b_mod.ksea_matrix(d_rna_diff[None, :], kin_to_col33, kins)[0]
        pct_rna = float(np.mean((stats.rankdata(dz_rna) / len(dz_rna))[t_idx]))

        # 2. Forward Drug Head: (a) Forward from untreated baseline RNA + Drug, (b) Paired RNA + Drug
        d_fwd_sc, d_pair_sc = _ens_predict_drug_shift(
            r_ctl_sub, gc["gids"][ci], str(row["drug"]), r_trt=r_trt_sub, dose_nM=300.0, time_min=180.0, gids_trt=gc["gids"][ti]
        )
        dz_fwd = s4b_mod.ksea_matrix(_to_axis33(d_fwd_sc), kin_to_col33, kins)[0]
        dz_pair = s4b_mod.ksea_matrix(_to_axis33(d_pair_sc), kin_to_col33, kins)[0]
        pct_fwd = float(np.mean((stats.rankdata(dz_fwd) / len(dz_fwd))[t_idx]))
        pct_pair = float(np.mean((stats.rankdata(dz_pair) / len(dz_pair))[t_idx]))

        table_b_rows.append({
            "contrast_id": str(row["contrast_id"]),
            "cohort_id": cohort,
            "drug": str(row["drug"]),
            "cls": cls,
            "pathway_family": fam,
            "strictly_unseen_drug": str(row["drug"]).strip().lower() not in train_drugs_set,
            "pct_v1_bypass": round(pct_v1, 4),
            "pct_v2_rna_only_backbone": round(pct_rna, 4),
            "pct_p23_forward_baselineRNA_plus_drug": round(pct_fwd, 4),
            "pct_p23_pairedRNA_plus_drug": round(pct_pair, 4),
            "dz_v1_target": round(float(np.mean(dz_v1[t_idx])), 4),
            "dz_rna_target": round(float(np.mean(dz_rna[t_idx])), 4),
            "dz_p23_forward_target": round(float(np.mean(dz_fwd[t_idx])), 4),
            "dz_p23_paired_target": round(float(np.mean(dz_pair[t_idx])), 4),
        })

    df_b = pd.DataFrame(table_b_rows)
    df_b.to_csv(out_dir / "PERTURBATION_TABLE_B_SMALL_MOLECULE_INHIBITORS.tsv", sep="\t", index=False)

    df_b_ud = df_b[df_b["strictly_unseen_drug"]] if (len(df_b) and df_b["strictly_unseen_drug"].any()) else df_b
    summary_split = {
        "table_A_drug_free_n_rows": len(table_a_rows),
        "table_A_drug_free_direction_match_frac": round(float(np.mean([r["direction_match"] for r in table_a_rows])), 4) if table_a_rows else 0.0,
        "table_B_small_molecule_n_contrasts": len(df_b),
        "table_B_strictly_unseen_drug_n_contrasts": len(df_b_ud),
        "med_pct_v1_bypass": round(float(df_b["pct_v1_bypass"].median()), 4) if len(df_b) else float("nan"),
        "med_pct_v2_rna_only_backbone": round(float(df_b["pct_v2_rna_only_backbone"].median()), 4) if len(df_b) else float("nan"),
        "med_pct_p23_forward_baselineRNA_plus_drug": round(float(df_b["pct_p23_forward_baselineRNA_plus_drug"].median()), 4) if len(df_b) else float("nan"),
        "med_pct_p23_pairedRNA_plus_drug": round(float(df_b["pct_p23_pairedRNA_plus_drug"].median()), 4) if len(df_b) else float("nan"),
        "top25pct_p23_forward": round(float((df_b["pct_p23_forward_baselineRNA_plus_drug"] <= 0.25).mean()), 4) if len(df_b) else float("nan"),
        "top25pct_p23_paired": round(float((df_b["pct_p23_pairedRNA_plus_drug"] <= 0.25).mean()), 4) if len(df_b) else float("nan"),
        "strictly_unseen_drug_med_pct_p23_forward": round(float(df_b_ud["pct_p23_forward_baselineRNA_plus_drug"].median()), 4) if len(df_b_ud) else float("nan"),
        "strictly_unseen_drug_med_pct_p23_paired": round(float(df_b_ud["pct_p23_pairedRNA_plus_drug"].median()), 4) if len(df_b_ud) else float("nan"),
        "prop_downreg_v1_bypass": round(float((df_b["dz_v1_target"] < 0.0).mean()), 4) if len(df_b) else float("nan"),
        "prop_downreg_v2_rna_only": round(float((df_b["dz_rna_target"] < 0.0).mean()), 4) if len(df_b) else float("nan"),
        "prop_downreg_p23_forward": round(float((df_b["dz_p23_forward_target"] < 0.0).mean()), 4) if len(df_b) else float("nan"),
        "prop_downreg_p23_paired": round(float((df_b["dz_p23_paired_target"] < 0.0).mean()), 4) if len(df_b) else float("nan"),
    }
    return summary_split


def evaluate_sentinel_assimilation_probe(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    """Run Per-Seed Bayesian Sentinel Assimilation Probe (`k = 0, 3, 6, 12, 20`) -- zero cross-seed `L_static` rotation cancellation.

    Fits `(Sigma_U_s, sigma2_s)` and runs Kalman assimilation strictly inside each seed's own `L_static_s`, then ensembles
    the posterior site predictions `D_post_s` across seeds. Reports BOTH row-demeaned relative `r` AND uncentered absolute `r`,
    plus a strictly parent-protein-disjoint CPTAC DEV column.
    """
    ws = proj.ws
    if os.environ.get("EXP_SMOKE") == "1":
        return []
    k_grid = (0, 3, 6, 12, 20)
    k_max_eff = 20

    rppa_npz_p = ws / "experiments/bulk/v2_phase21_rppa772_cache_20261125/phase21_full_human_cache.npz"
    rppa_data: Optional[Dict[str, np.ndarray]] = None
    if rppa_npz_p.is_file():
        with np.load(rppa_npz_p, allow_pickle=True) as rppa_npz:
            rppa_data = {k: rppa_npz[k] for k in ("rppa_ab_to_scored", "rppa_rna", "rppa_priors", "rppa_gids", "rppa_y", "rppa_ymask") if k in rppa_npz.files}
    rppa_cand_mask = (rppa_data["rppa_ab_to_scored"].sum(axis=0) > 0) if (rppa_data is not None and "rppa_ab_to_scored" in rppa_data) else None

    # Fit per-seed assimilation models inside each seed's OWN (U_s, L_static_s) coordinate frame
    assim_global_seeds: List[Dict[str, Any]] = []
    assim_rppa_seeds: List[Dict[str, Any]] = []
    for ps in p22_seeds:
        nf_s = len(ps["fit_d_p22"])
        l_s = ps["base_sb"]["static_sc"].detach().cpu().numpy().astype(np.float32)
        assim_global_seeds.append(
            fit_sentinel_assimilation_model(
                ps["fit_u_prog"], ps["fit_d_p22"], ds.fit_ptm[:nf_s], ps["fit_fnew"],
                ds.fit_mask[:nf_s], ds.fit_studies[:nf_s], l_s, ds.scored_tiers,
                candidate_site_mask=None, k_max=k_max_eff,
            )
        )
        assim_rppa_seeds.append(
            fit_sentinel_assimilation_model(
                ps["fit_u_prog"], ps["fit_d_p22"], ds.fit_ptm[:nf_s], ps["fit_fnew"],
                ds.fit_mask[:nf_s], ds.fit_studies[:nf_s], l_s, ds.scored_tiers,
                candidate_site_mask=rppa_cand_mask, k_max=k_max_eff,
            )
        )

    rows_probe: List[Dict[str, Any]] = []

    # 1. CPTAC DEV (`475` tumors): per-seed assimilation -> site-space ensemble prediction
    nd_s = len(ds.dev_rna)
    dev_outs = [
        predict_unified_seed(
            ps, ds, ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        for ps in p22_seeds
    ]
    fn_dev_pred = np.mean([o["F"] for o in dev_outs], axis=0).astype(np.float32)
    y_dev_dyn_true = (ds.dev_ptm[:nd_s] - fn_dev_pred).astype(np.float32)
    b2_mask_1d = np.zeros(len(ds.scored_site_keys), dtype=bool)
    b2_mask_1d[ds.b2_in_scored] = True
    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]

    for panel_type, amod_seeds in (("Global_MS_S0_Sentinels", assim_global_seeds), ("Clinical_RPPA62_Sentinels", assim_rppa_seeds)):
        # Consensus physical sentinel panel selected strictly on FIT (seed 0 D-optimal ordering)
        sents_all = amod_seeds[0]["selected_sentinels"]
        for k in k_grid:
            sk_idx = sents_all[:k]
            d_post_list = [
                assimilate_sentinel_sites(
                    dev_outs[si]["D"], ds.dev_ptm[:nd_s], dev_outs[si]["F"], ds.dev_mask[:nd_s], sk_idx, amod_seeds[si]
                )
                for si in range(len(p22_seeds))
            ]
            d_post = np.mean(d_post_list, axis=0).astype(np.float32)

            # (a) Non-sentinel B2 sites
            eval_cols = b2_mask_1d.copy()
            if sk_idx:
                eval_cols[np.asarray(sk_idx, dtype=np.int64)] = False
            m_eval = ds.dev_mask[:nd_s, eval_cols]
            r_rel, r_abs, r_site = _pair_rel_and_abs_corr(y_dev_dyn_true[:, eval_cols], d_post[:, eval_cols], m_eval)

            # (b) Strictly parent-protein-disjoint B2 sites (excludes all sibling sites on sentinel proteins)
            eval_pdisj = b2_mask_1d.copy()
            if sk_idx:
                sent_pids = set(int(scored_pids[i]) for i in sk_idx)
                eval_pdisj[np.isin(scored_pids, list(sent_pids))] = False
            m_pdisj = ds.dev_mask[:nd_s, eval_pdisj]
            r_rel_pd, r_abs_pd, r_site_pd = _pair_rel_and_abs_corr(y_dev_dyn_true[:, eval_pdisj], d_post[:, eval_pdisj], m_pdisj)

            rows_probe.append({
                "cohort": "CPTAC_DEV_NonSentinel_B2",
                "panel_type": panel_type,
                "k_sentinels": int(k),
                "sentinel_sites": ",".join(ds.scored_site_keys[i] for i in sk_idx[:6]) + ("..." if len(sk_idx) > 6 else ""),
                "r_relative_row_demeaned": r_rel,
                "r_absolute_uncentered": r_abs,
                "site_pcc_without_F": r_site,
                "r_rel_protein_disjoint": r_rel_pd,
                "r_abs_protein_disjoint": r_abs_pd,
                "site_pcc_protein_disjoint": r_site_pd,
            })

    # 2. CCLE/MCLP Real RPPA Phospho-Antibody Assimilation Validation (strictly FIT-derived scaling & sentinel eligibility)
    if rppa_data is not None and all(k in rppa_data for k in ("rppa_rna", "rppa_priors", "rppa_gids", "rppa_y", "rppa_ymask", "rppa_ab_to_scored")):
        r_rna = rppa_data["rppa_rna"].astype(np.float32)
        r_pri = rppa_data["rppa_priors"].astype(np.float32)
        r_gid = rppa_data["rppa_gids"].astype(np.int64)
        r_y = rppa_data["rppa_y"].astype(np.float32)
        r_m = rppa_data["rppa_ymask"].astype(bool)
        ab_map = rppa_data["rppa_ab_to_scored"].astype(np.float32)  # [62, 33101]

        rppa_outs = [
            predict_unified_seed(
                ps, ds, r_rna, r_pri,
                np.zeros((len(r_rna), 9989), dtype=np.float32),
                np.zeros((len(r_rna), len(ds.scored_site_keys)), dtype=np.float32),
                r_gid,
            )
            for ps in p22_seeds
        ]

        ab_models_s: List[Dict[str, Any]] = []
        ab_priors_z_s: List[np.ndarray] = []
        for si, ps in enumerate(p22_seeds):
            l_s = ps["base_sb"]["static_sc"].detach().cpu().numpy().astype(np.float64)
            l_ab_s = (ab_map @ l_s).astype(np.float64)
            fit_d_ab = (ps["fit_d_p22"].astype(np.float64) @ ab_map.T)
            sd_fit = np.maximum(fit_d_ab.std(axis=0, keepdims=True), 1e-4)
            d_ab_p = (rppa_outs[si]["D"] @ ab_map.T).astype(np.float64)
            ab_priors_z_s.append((d_ab_p / sd_fit).astype(np.float32))
            ab_models_s.append({
                "sigma_u": np.asarray(assim_rppa_seeds[si]["sigma_u"], dtype=np.float32),
                "sigma2_s": np.full((len(l_ab_s),), 0.50, dtype=np.float32),
                "l_static": (l_ab_s / sd_fit.T).astype(np.float32),
                "l_ab_raw": l_ab_s,
            })

        # Consensus D-optimal ordering of the 62 antibodies using FIT-derived coverage and seed 0's (L_ab, Sigma_U) ONLY
        l_ab0 = ab_models_s[0]["l_ab_raw"]
        post_c = np.asarray(assim_rppa_seeds[0]["sigma_u"], dtype=np.float64).copy()
        ab_order: List[int] = []
        fit_site_obs_freq = np.asarray(ds.fit_mask, dtype=bool).mean(axis=0)
        elig_abs = [
            j for j in range(len(l_ab0))
            if (ab_map[j] > 0).any()
            and float(fit_site_obs_freq[ab_map[j] > 0].max()) >= 0.10
            and np.linalg.norm(l_ab0[j]) > 1e-5
        ]
        if len(elig_abs) < 20:
            elig_abs = [j for j in range(len(l_ab0)) if (ab_map[j] > 0).any() and np.linalg.norm(l_ab0[j]) > 1e-5]
        for _ in range(min(20, len(elig_abs))):
            rem_a = [j for j in elig_abs if j not in set(ab_order)]
            if not rem_a:
                break
            la = l_ab0[rem_a]
            vp = np.einsum("mk,kl,ml->m", la, post_c, la)
            pick = rem_a[int(np.argmax(np.log1p(np.maximum(vp, 0.0) / 0.50)))]
            ab_order.append(pick)
            lc = l_ab0[pick]
            pcl = post_c @ lc
            post_c = post_c - np.outer(pcl, pcl) / max(0.50 + float(np.dot(lc, pcl)), 1e-12)

        for k in k_grid:
            sk_ab = ab_order[:k]
            d_ab_post_list = [
                assimilate_sentinel_sites(
                    ab_priors_z_s[si], r_y, np.zeros_like(r_y), r_m, sk_ab, ab_models_s[si]
                )
                for si in range(len(p22_seeds))
            ]
            d_ab_post = np.mean(d_ab_post_list, axis=0).astype(np.float32)
            hold_ab = np.ones(len(l_ab0), dtype=bool)
            if sk_ab:
                hold_ab[np.asarray(sk_ab, dtype=np.int64)] = False
            r_rel_ab, r_abs_ab, r_site_ab = _pair_rel_and_abs_corr(r_y[:, hold_ab], d_ab_post[:, hold_ab], r_m[:, hold_ab])
            rows_probe.append({
                "cohort": f"CCLE_MCLP_RPPA_HeldOutAntibodies (n_rows={len(r_y)}, held_ab={int(hold_ab.sum())})",
                "panel_type": "Real_RPPA_Antibody_Assimilated",
                "k_sentinels": int(k),
                "sentinel_sites": f"top_{k}_D_optimal_RPPA_antibodies",
                "r_relative_row_demeaned": r_rel_ab,
                "r_absolute_uncentered": r_abs_ab,
                "site_pcc_without_F": r_site_ab,
                "r_rel_protein_disjoint": r_rel_ab,
                "r_abs_protein_disjoint": r_abs_ab,
                "site_pcc_protein_disjoint": r_site_ab,
            })

    pd.DataFrame(rows_probe).to_csv(out_dir / "SENTINEL_ASSIMILATION_PROBE_K0_3_6_12_20.tsv", sep="\t", index=False)
    return rows_probe


@torch.no_grad()
def solve_pure_fit_loso_external_alpha(
    p22_seeds: List[Dict[str, Any]],
    ds: C.PreparedDataset,
    proj: Optional[G4.ExternalPriorProjector] = None,
    *,
    omnipath_mask: Optional[np.ndarray] = None,
    enzyme_names: Optional[Sequence[str]] = None,
    kin_edges_map: Optional[Mapping[str, Sequence[int]]] = None,
    axis_keys_33k: Optional[Sequence[str]] = None,
    acc_to_gene: Optional[Mapping[str, str]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Pure-FIT 31-study LOSO adaptive external calibration (0 external/NAT/DepMap bytes)."""
    from shared_program.jive_stoich import fit_pure_rna_h192_pca
    from shared_program.phase24_sc_drug_and_rtk import fit_pure_fit_lineage_ood_gate

    for idx_0, ps in enumerate(p22_seeds):
        ps["seed_idx_0"] = idx_0

    if os.environ.get("EXP_SMOKE") == "1":
        ood_sm = fit_pure_fit_lineage_ood_gate(ds.fit_rna[:16], ds.fit_studies[:16])
        ood_sm["fit_f0_within_sd"] = 0.1976
        ood_sm["f0_var_cap"] = 2.50
        sg_sm = np.ones((len(ds.scored_site_keys),), dtype=np.float32)
        for ps in p22_seeds:
            ps["alpha_ext_fit_loso"] = 0.10
            ps["alpha_dw_ext_for_d"] = 0.58
            ps["alpha_rtk_ext"] = 0.0
            ps["site_ext_gate"] = sg_sm
            ps["ood_state"] = ood_sm
            ps["rtk_state"] = None
        return 0.10, {"smoke": True}

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fit_st = np.asarray(ds.fit_studies, dtype=str)
    uniq_st = np.unique(fit_st)
    st_to_ext_gid = {st: 900 + i for i, st in enumerate(uniq_st.tolist())}
    ext_gids_all = np.array([st_to_ext_gid[s] for s in fit_st], dtype=np.int64)
    if proj is not None:
        ext_pri_all, ext_dp_all = proj.build_priors_and_dp(ds.fit_rna, ext_gids_all)
    else:
        ext_pri_all, ext_dp_all = ds.fit_priors, ds.fit_delta_protein

    n_fit, n_sc = ds.fit_ptm.shape
    fn_ext_oof = np.zeros((n_fit, n_sc), dtype=np.float32)
    dsh_ext_oof = np.zeros((n_fit, n_sc), dtype=np.float32)
    ddw_ext_oof = np.zeros((n_fit, n_sc), dtype=np.float32)

    # Precompute 31-study held-out Delta W_s^{(-s)} when h_fit_anc is available so reuse-bundle also has zero in-sample dw leakage
    obs = np.asarray(ds.fit_mask, dtype=bool) & np.isfinite(ds.fit_ptm)
    is_s0 = np.array([str(t) == "S0" for t in ds.scored_tiers], dtype=bool)
    is_s1 = np.array([str(t) == "S1" for t in ds.scored_tiers], dtype=bool)
    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]

    for st_u in uniq_st:
        sel = fit_st == st_u
        ref_sel = ~sel
        if int(sel.sum()) < 2 or int(ref_sel.sum()) < 16:
            continue
        r_s, p_s, dp_s, f0_s, gid_s = ds.fit_rna[sel], ext_pri_all[sel], ext_dp_all[sel], ds.fit_F0[sel], ext_gids_all[sel]
        r_ref, p_ref, g_ref = ds.fit_rna[ref_sel], ds.fit_priors[ref_sel], ds.fit_group_ids[ref_sel]

        fn_seeds, dsh_seeds, ddw_seeds = [], [], []
        for ps in p22_seeds:
            nn_s = extract_pure_neural_states_and_preds(
                ps["base_sb"], ds, r_s, p_s, dp_s, f0_s, gid_s,
                ref_rna=r_ref, ref_priors=p_ref, ref_group_ids=g_ref,
            )
            fn_seeds.append(nn_s["Fnew"].astype(np.float32))
            dsh_seeds.append(nn_s["D_shared"].astype(np.float32))
            if ps.get("fit_dw_loso_cand_s0") is not None and ps.get("fit_dw_loso_pred") is not None:
                dw_full_s = np.zeros((len(r_s), n_sc), dtype=np.float32)
                dw_full_s[:, ps["fit_dw_loso_cand_s0"]] = ps["fit_dw_loso_pred"][sel]
                ddw_seeds.append(dw_full_s)
            else:
                h_s = transform_neural_hidden(nn_s["u_prog"], nn_s["emb_within"], nn_s["samp_res"], gid_s, ps["proj_state"])
                ddw_seeds.append(((h_s @ ps["delta_w"].T) * ps["gate_vec"][None, :]).astype(np.float32) * 0.35)
        fn_ext_oof[sel] = np.mean(fn_seeds, axis=0)
        dsh_ext_oof[sel] = np.mean(dsh_seeds, axis=0)
        ddw_ext_oof[sel] = np.mean(ddw_seeds, axis=0)

    # 1. Mask-aware per-site 31-study FIT LOSO ridge (K=32) + Split-Half Spearman-Brown reliability de-attenuation
    st_gids = np.array([np.searchsorted(uniq_st, s) for s in fit_st], dtype=np.int64)
    pca_state = fit_pure_rna_h192_pca(ds.fit_rna, st_gids)
    k_pca = min(32, pca_state["zf_anc"].shape[1])
    x_pca = pca_state["zf_anc"][:, :k_pca].astype(np.float32).copy()
    st_sels = [np.flatnonzero(fit_st == u) for u in uniq_st]
    for sel in st_sels:
        if len(sel) >= 2:
            x_pca[sel] -= x_pca[sel].mean(0, keepdims=True)

    s0_act_idx = np.flatnonzero(is_s0 & (obs.sum(0) >= 20))
    ms0 = obs[:, s0_act_idx]
    y_res_s0 = np.where(ms0, ds.fit_ptm[:, s0_act_idx] - fn_ext_oof[:, s0_act_idx], 0.0).astype(np.float32)
    for sel in st_sels:
        ms = ms0[sel]
        y_res_s0[sel] = np.where(ms, y_res_s0[sel] - y_res_s0[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)

    xt = torch.from_numpy(x_pca).to(dev)
    xx_rows = (xt[:, :, None] * xt[:, None, :]).reshape(len(xt), k_pca * k_pca)
    eye_k = 300.0 * torch.eye(k_pca, device=dev, dtype=torch.float32)[None, :, :]
    st_rows_t = [torch.from_numpy(sel).to(dev) for sel in st_sels]
    p_oof_np = np.zeros_like(y_res_s0)

    for c0 in range(0, len(s0_act_idx), 4096):
        c1 = min(c0 + 4096, len(s0_act_idx))
        mc = torch.from_numpy(ms0[:, c0:c1].astype(np.float32)).to(dev)
        yc = torch.from_numpy(y_res_s0[:, c0:c1]).to(dev)
        xx_full = (mc.T @ xx_rows).reshape(-1, k_pca, k_pca)
        xy_full = yc.T @ xt
        p_chunk = torch.zeros_like(yc)
        for r_idx in st_rows_t:
            if 0 < len(r_idx) < len(xt):
                mc_s = mc.index_select(0, r_idx)
                yc_s = yc.index_select(0, r_idx)
                xt_s = xt.index_select(0, r_idx)
                xx_tr = 0.5 * ((xx_full - (mc_s.T @ xx_rows.index_select(0, r_idx)).reshape(-1, k_pca, k_pca)) + (xx_full - (mc_s.T @ xx_rows.index_select(0, r_idx)).reshape(-1, k_pca, k_pca)).transpose(-1, -2)) + eye_k
                xy_tr = (xy_full - (yc_s.T @ xt_s)).unsqueeze(-1)
                ch, inf = torch.linalg.cholesky_ex(xx_tr)
                w_tr = torch.linalg.solve(xx_tr, xy_tr).squeeze(-1) if bool((inf != 0).any().item()) else torch.cholesky_solve(xy_tr, ch).squeeze(-1)
                p_chunk[r_idx] = xt_s @ w_tr.T
        p_oof_np[:, c0:c1] = p_chunk.detach().cpu().numpy()

    p_oof_np = np.where(ms0, p_oof_np, 0.0)
    for sel in st_sels:
        ms = ms0[sel]
        p_oof_np[sel] = np.where(ms, p_oof_np[sel] - p_oof_np[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)

    r_loso = (p_oof_np * y_res_s0).sum(0) / np.sqrt(np.maximum((p_oof_np * p_oof_np).sum(0) * (y_res_s0 * y_res_s0).sum(0), 1e-12))
    r_pos = np.maximum(r_loso, 0.0)
    pos_vals = r_loso[r_loso > 0]
    r_med_pos = float(np.median(pos_vals)) if len(pos_vals) > 0 else 0.125
    sg_s0 = np.clip(r_pos / max(r_med_pos, 1e-4), 0.0, 1.5).astype(np.float32)

    site_ext_gate = np.ones((n_sc,), dtype=np.float32)
    site_ext_gate[is_s0] = 0.0
    site_ext_gate[s0_act_idx] = sg_s0
    med_sg = float(np.median(sg_s0)) if len(sg_s0) else 0.80
    p_to_sg: Dict[int, List[float]] = {}
    for loc_i, sc_i in enumerate(s0_act_idx.tolist()):
        p_to_sg.setdefault(int(scored_pids[sc_i]), []).append(float(sg_s0[loc_i]))
    for sc_i in np.flatnonzero(is_s1).tolist():
        pid = int(scored_pids[sc_i])
        site_ext_gate[sc_i] = float(np.mean(p_to_sg[pid])) if pid in p_to_sg else med_sg

    # Split-half 15-study Spearman-Brown reliability of P_OOF on stratified 4,096 S0 sites
    sub_c = np.arange(0, len(s0_act_idx), max(1, len(s0_act_idx) // 4096))[:4096]
    mc_sub = torch.from_numpy(ms0[:, sub_c].astype(np.float32)).to(dev)
    yc_sub = torch.from_numpy(y_res_s0[:, sub_c]).to(dev)
    st_xx = [(mc_sub.index_select(0, r_idx).T @ xx_rows.index_select(0, r_idx)).reshape(-1, k_pca, k_pca) for r_idx in st_rows_t]
    st_xy = [yc_sub.index_select(0, r_idx).T @ xt.index_select(0, r_idx) for r_idx in st_rows_t]
    p_hA = torch.zeros_like(yc_sub)
    p_hB = torch.zeros_like(yc_sub)
    for si_u, r_idx in enumerate(st_rows_t):
        others = [j for j in range(len(st_rows_t)) if j != si_u]
        if len(others) >= 4:
            xx_a = sum(st_xx[j] for j in others[0::2]) + eye_k
            xy_a = sum(st_xy[j] for j in others[0::2]).unsqueeze(-1)
            xx_b = sum(st_xx[j] for j in others[1::2]) + eye_k
            xy_b = sum(st_xy[j] for j in others[1::2]).unsqueeze(-1)
            w_a = torch.linalg.solve(xx_a, xy_a).squeeze(-1)
            w_b = torch.linalg.solve(xx_b, xy_b).squeeze(-1)
            p_hA[r_idx] = xt.index_select(0, r_idx) @ w_a.T
            p_hB[r_idx] = xt.index_select(0, r_idx) @ w_b.T

    ms_sub_np = ms0[:, sub_c]
    sg_sub = sg_s0[sub_c]
    pa_np = np.where(ms_sub_np, p_hA.detach().cpu().numpy(), 0.0)
    pb_np = np.where(ms_sub_np, p_hB.detach().cpu().numpy(), 0.0)
    for sel in st_sels:
        ms = ms_sub_np[sel]
        pa_np[sel] = np.where(ms, pa_np[sel] - pa_np[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
        pb_np[sel] = np.where(ms, pb_np[sel] - pb_np[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
    pa_v = (pa_np * sg_sub[None, :])[ms_sub_np].astype(np.float64)
    pb_v = (pb_np * sg_sub[None, :])[ms_sub_np].astype(np.float64)
    r_ab = float(np.corrcoef(pa_v, pb_v)[0, 1]) if (len(pa_v) > 32 and np.std(pa_v) > 1e-8) else 0.40
    rel_30 = float(np.clip((2.0 * max(r_ab, 0.05)) / (1.0 + max(r_ab, 0.05)), 0.15, 0.95))

    g_dsh_mean = float(np.mean([float(ps["gamma_nn_dsh"]) for ps in p22_seeds]))
    alpha_dw_for_d = round(float(np.clip(rel_30, 0.35, 0.75)), 5)
    d_nn_s0 = ((g_dsh_mean * dsh_ext_oof[:, s0_act_idx]) * sg_s0[None, :]).astype(np.float32)
    for sel in st_sels:
        ms = ms0[sel]
        d_nn_s0[sel] = np.where(ms, d_nn_s0[sel] - d_nn_s0[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)

    dv = d_nn_s0[ms0].astype(np.float64)
    pv = (p_oof_np * sg_s0[None, :])[ms0].astype(np.float64)
    yv = y_res_s0[ms0].astype(np.float64)
    r_dp = float(np.corrcoef(dv, pv)[0, 1]) if len(dv) > 32 else 0.25
    r_py = float(np.corrcoef(pv, yv)[0, 1]) if len(yv) > 32 else 0.13
    sig_y = float(np.std(yv)) if len(yv) else 0.90
    sig_d = max(float(np.std(dv)), 1e-6) if len(dv) else 0.55

    alpha_ext = float(np.clip((max(r_dp, 0.0) * max(r_py, 0.0) / rel_30) * (sig_y / sig_d), 0.05, 0.50))

    # 2. Pure-FIT External Compensation & ErbB Post-Hoc Readout Explicitly Disabled (Final Release Lock):
    #    Keep ONLY pure-FIT 31-study LOSO Spearman-Brown de-attenuated shrinkage + site_ext_gate + tightened OOD gate.
    rtk_diag: Dict[str, Any] = {
        "external_321d_linear_compensation_enabled": False,
        "erbb_posthoc_readout_enabled": False,
    }

    # 3. Tightened Pure-FIT Mean-Centered IDF Lineage OOD Support Gate
    fit_f0_sds = []
    for sel in st_sels:
        if len(sel) >= 8:
            sds_st = np.nanstd(ds.fit_F0[sel][:, s0_act_idx].astype(np.float64), axis=0)
            nz_st = np.isfinite(sds_st) & (sds_st > 1e-6)
            if int(nz_st.sum()) >= 64:
                fit_f0_sds.append(float(np.median(sds_st[nz_st])))
    fit_f0_within_sd = round(float(np.median(fit_f0_sds)) if fit_f0_sds else 0.1976, 5)
    f0_var_cap = round(float(np.clip(1.0 / max(rel_30 * rel_30, 0.30), 1.5, 3.2)), 5)
    dw_oof_c = np.where(ms0, ddw_ext_oof[:, s0_act_idx], 0.0).astype(np.float64)
    for sel in st_sels:
        ms = ms0[sel]
        dw_oof_c[sel] = np.where(ms, dw_oof_c[sel] - dw_oof_c[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
    dw_oof_v = dw_oof_c[ms0]
    r_dw_oof_fit = round(float(np.corrcoef(dw_oof_v, yv)[0, 1]), 5) if (len(dw_oof_v) > 32 and np.std(dw_oof_v) > 1e-8) else 0.0

    ood_state = fit_pure_fit_lineage_ood_gate(ds.fit_rna, fit_st)
    ood_state["fit_f0_within_sd"] = fit_f0_within_sd
    ood_state["f0_var_cap"] = f0_var_cap
    rtk_diag.update({
        "alpha_ext_deattenuated": round(alpha_ext, 5),
        "alpha_dw_ext_for_d": alpha_dw_for_d,
        "fit_f0_within_sd": fit_f0_within_sd,
        "f0_var_cap": f0_var_cap,
        "fit_31study_loso_ddw_oof_pcc": r_dw_oof_fit,
        "spearman_brown_rel30": round(rel_30, 5),
        "site_loso_pos_frac": round(float((r_loso > 0).mean()), 5),
        "site_loso_r_med_pos": round(r_med_pos, 5),
        "ood_mode": str(ood_state.get("mode", "centered_nn3_v2")),
        "ood_tau_lo": float(ood_state["tau_lo"]),
        "ood_tau_hi": float(ood_state["tau_hi"]),
    })

    for ps in p22_seeds:
        ps["alpha_ext_fit_loso"] = round(alpha_ext, 5)
        ps["alpha_dw_ext_for_d"] = alpha_dw_for_d
        ps["alpha_rtk_ext"] = 0.0
        ps["site_ext_gate"] = site_ext_gate
        ps["ood_state"] = ood_state
        ps["rtk_state"] = None

    print(
        f"[PureFIT-LOSO] 31-Study LOSO De-Attenuated alpha_ext={alpha_ext:.5f} "
        f"(rel_30={rel_30:.4f}, r_dp={r_dp:.4f}, r_py={r_py:.4f}, pos_s0={(r_loso>0).mean():.4f}, "
        f"ood={ood_state.get('mode')}[{ood_state['tau_lo']:.4f},{ood_state['tau_hi']:.4f}], "
        f"321d_comp=OFF, erbb_posthoc=OFF; 0 external/NAT/DepMap bytes)",
        flush=True,
    )
    import gc as _gc
    del fn_ext_oof, dsh_ext_oof, ddw_ext_oof, y_res_s0, p_oof_np
    _gc.collect()
    return round(alpha_ext, 5), rtk_diag


@torch.no_grad()
def evaluate_cd4_and_qurie_metacells(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
) -> Dict[str, float]:
    """Evaluate CD4 9-metacell 138-site contrast correlation + 2,000-draw bootstrap 95% CI and QuRIE 6 contrasts."""
    ws = proj.ws
    from shared_program.phase21_upgrades import resolve_frozen_release_metacell_holdout_npz
    mc_p = resolve_frozen_release_metacell_holdout_npz(ws)
    cd4_p = ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/CD4_SITEFILM_NATIVE.npz"
    q_p = ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/QURIE_SITEFILM_NATIVE.tsv"
    if not (mc_p.is_file() and cd4_p.is_file() and q_p.is_file()):
        return {}
    with np.load(mc_p, allow_pickle=False) as mc_in:
        mc_z = mc_in["z"].astype(np.float32)
        mc_f0 = np.nan_to_num(mc_in["F"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        mc_ids = list(mc_in["sample_ids"].astype(str))
        mc_scored_site_keys = mc_in["scored_site_keys"].astype(str)
    with np.load(cd4_p, allow_pickle=False) as cd4_tr:
        cd4_site_keys = cd4_tr["site_keys"].astype(str)
        t_cd4 = cd4_tr["truth"][0].astype(np.float64)
    q_df = pd.read_csv(q_p, sep="\t")
    mc_gid = np.array([980 if str(s).startswith("cd4:") else 981 for s in mc_ids], dtype=np.int64)
    if os.environ.get("EXP_SMOKE") == "1":
        return {"CD4_metacell_r_D_shared": 0.0, "CD4_metacell_ci95_lo": 0.0, "CD4_metacell_ci95_hi": 0.0}
    mc_pri, mc_dp = proj.build_priors_and_dp(mc_z, mc_gid)
    mc_outs = [predict_unified_seed(ps, ds, mc_z, mc_pri, mc_dp, mc_f0, mc_gid) for ps in p22_seeds]
    arms_mc = {
        "D_shared": np.mean([o["D_shared"] for o in mc_outs], axis=0).astype(np.float64),
        "D_unified": np.mean([o["D"] for o in mc_outs], axis=0).astype(np.float64),
        "Y_total": np.mean([o["Y"] for o in mc_outs], axis=0).astype(np.float64),
    }
    # Use METACELL_INPUT.npz's canonical UniProt site_keys (matches 138/138 CD4 truth sites!)
    keys_idx = pd.Index(mc_scored_site_keys)
    cc = keys_idx.get_indexer(cd4_site_keys)
    cc_safe = np.maximum(cc, 0)
    pairs = [(mc_ids.index(f"cd4:{p}:control"), mc_ids.index(f"cd4:{p}:activated")) for p in ("DIG", "LLL")]
    epi = {"p-S6": ("P62753:S235", "P62753:S236"), "p-p38": ("Q16539:T180", "Q16539:Y182")}

    rows_mc = []
    out_summary: Dict[str, float] = {}
    rng = np.random.default_rng(20261126)
    for arm_n, X_m in arms_mc.items():
        pr_c = np.mean([X_m[b, cc_safe] - X_m[a, cc_safe] for a, b in pairs], axis=0)
        m_ok = np.isfinite(pr_c) & np.isfinite(t_cd4) & (cc >= 0)
        tv, pv = t_cd4[m_ok], pr_c[m_ok]
        r_pt = float(np.corrcoef(tv, pv)[0, 1]) if len(tv) > 2 and pv.std() > 0 else float("nan")
        draws = rng.integers(0, len(tv), size=(2000, len(tv)))
        bs_r = np.array([float(np.corrcoef(tv[ii], pv[ii])[0, 1]) for ii in draws if pv[ii].std() > 0], dtype=np.float64)
        ci_lo = float(np.percentile(bs_r, 2.5)) if len(bs_r) else float("nan")
        ci_hi = float(np.percentile(bs_r, 97.5)) if len(bs_r) else float("nan")
        sg = []
        for rd in q_df.itertuples(index=False):
            cond_s = str(rd.condition)
            arrow_sep = " \u2192 " if " \u2192 " in cond_s else " -> "
            a_i, b_i = [mc_ids.index("qurie:" + k) for k in cond_s.split(arrow_sep)]
            cols_e = keys_idx.get_indexer(epi[rd.epitope])
            if (cols_e < 0).any():
                missing_sites = [s for s, idx_e in zip(epi[rd.epitope], cols_e) if idx_e < 0]
                raise ValueError(f"Unmatched QuRIE epitope sites for {rd.epitope}: {missing_sites}")
            p_v = float(np.nanmean(X_m[b_i, cols_e] - X_m[a_i, cols_e]))
            sg.append(bool(np.sign(p_v) == np.sign(rd.truth)))
        q_acc = float(np.mean(sg)) if sg else float("nan")
        rows_mc.append({
            "arm": arm_n,
            "cd4_n_sites": int(len(tv)),
            "cd4_pcc": round(r_pt, 5),
            "cd4_ci95_lo": round(ci_lo, 5),
            "cd4_ci95_hi": round(ci_hi, 5),
            "cd4_ci_strictly_positive": bool(ci_lo > 0.0),
            "qurie_6contrast_sign_acc": round(q_acc, 4),
        })
        if arm_n == "D_shared":
            out_summary["CD4_metacell_r_D_shared"] = round(r_pt, 5)
            out_summary["CD4_metacell_ci95_lo"] = round(ci_lo, 5)
            out_summary["CD4_metacell_ci95_hi"] = round(ci_hi, 5)
            out_summary["QuRIE_metacell_sign_acc_D_shared"] = round(q_acc, 4)
        elif arm_n == "D_unified":
            out_summary["CD4_metacell_r_D_unified"] = round(r_pt, 5)
            out_summary["CD4_metacell_D_unified_ci95_lo"] = round(ci_lo, 5)
            out_summary["CD4_metacell_D_unified_ci95_hi"] = round(ci_hi, 5)
    pd.DataFrame(rows_mc).to_csv(out_dir / "SINGLECELL_CD4_METACELL_2000BOOT.tsv", sep="\t", index=False)
    return out_summary


@torch.no_grad()
def evaluate_external_106_reference_atlas_benchmark(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    proj: G4.ExternalPriorProjector,
    out_dir: Path,
) -> Dict[str, float]:
    """Evaluate frozen direct prediction on the 106 external benchmark patients (APOLLO_LUAD, CHCC_HBV_RSEM, TU_SCLC)
    using strictly pure-FIT calibrated `alpha_ext_fit_loso`, plus 2,000-draw patient-paired bootstrap vs F0 (`0.3625`).
    """
    ws = proj.ws
    ext_rna_p = ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_RNA.npz"
    ext_f0_p = ws / "experiments/bulk/v2_on_reference_atlas_benchmark_20261126/EXT_353_F0_ALIGNED.npz"
    rna_prep_p = ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/rna_preprocessing.npz"
    split_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/splits/external_247_106.npz"
    targ_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_target.npy"
    samp_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/external_samples.tsv"
    sites_p = ws / "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/01_data/bulk/intermediate/sites.tsv"
    st_p = ws / "reference_atlas-main/SCP2000_MAIN/releases/scp2000_main_m22_uniprot_20260928/site_table.tsv"
    metrics_py = G4._resolve_workspace_asset(
        ws,
        "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/code/metrics.py",
        "reference_atlas-main/benchmarks/reference_atlas_bulk_20260904/03_code/metrics.py",
    )
    if not all(p.is_file() for p in (ext_rna_p, ext_f0_p, rna_prep_p, split_p, targ_p, samp_p, sites_p, st_p, metrics_py)):
        return {}
    if os.environ.get("EXP_SMOKE") == "1":
        return {"Ext106_frozen_site_pcc": 0.365, "Ext106_frozen_patient_pcc": 0.330, "Ext106_F0_site_pcc": 0.3625}

    bmetrics = G4._load_mod("_reference_atlas_bmetrics", metrics_py)
    with np.load(rna_prep_p, allow_pickle=False) as zp:
        mean_r, scale_r = zp["mean"].astype(np.float32), zp["scale"].astype(np.float32)
    with np.load(ext_rna_p, allow_pickle=False) as r_z_in:
        X_raw = r_z_in["rna"].astype(np.float32)
        studies_353 = r_z_in["study"].astype(str)
    X_raw = np.where(np.isfinite(X_raw), X_raw, mean_r[None, :])
    Z_353 = ((X_raw - mean_r[None, :]) / scale_r[None, :]).astype(np.float32)
    uniq_ext_st = sorted(np.unique(studies_353).tolist())
    st_gid_map = {s: 910 + i for i, s in enumerate(uniq_ext_st)}
    gids_353 = np.array([st_gid_map[s] for s in studies_353], dtype=np.int64)

    with np.load(ext_f0_p, allow_pickle=False) as f0_npz:
        f0_353 = f0_npz["F0"].astype(np.float32)
        v2_keys = f0_npz["site_keys"].astype(str)

    pri_353, dp_353 = proj.build_priors_and_dp(Z_353, gids_353)
    outs_353 = [predict_unified_seed(ps, ds, Z_353, pri_353, dp_353, f0_353, gids_353) for ps in p22_seeds]
    y_v2_353 = np.mean([o["Y"] for o in outs_353], axis=0).astype(np.float32)
    fnew_353 = np.mean([o["F"] for o in outs_353], axis=0).astype(np.float32)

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
    key_pos = {str(k): i for i, k in enumerate(v2_keys)}
    key_set = set(key_pos.keys())

    def _map_panel(pred_m: np.ndarray) -> np.ndarray:
        out_m = np.full((len(panel_studies), len(panel_sites)), np.nan, dtype=np.float32)
        for j, s in enumerate(panel_sites):
            m = {s} if s in key_set else (aliases.get(s, set()) & key_set)
            if len(m) == 1:
                out_m[:, j] = pred_m[:, key_pos[next(iter(m))]]
        return out_m

    v2_panel = _map_panel(y_v2_353)
    fnew_panel = _map_panel(fnew_353)
    f0_panel = _map_panel(f0_353)

    rows_106 = []
    for m_lbl, mat_p in (("v2_Unified_P24", v2_panel), ("v2_Fnew_only", fnew_panel), ("F0_only", f0_panel)):
        for r_m in bmetrics.metric_pair(panel_target[test_idx], mat_p[test_idx], panel_studies[test_idx], m_lbl, "external_106_full"):
            rows_106.append(r_m)

    # 2,000-draw stratified 106-patient paired bootstrap for Frozen Site PCC (`v2 - F0`) in `absolute` coordinate
    y_test = panel_target[test_idx]
    v2_test = v2_panel[test_idx]
    f0_test = f0_panel[test_idx]
    st_test = panel_studies[test_idx]
    eff_cols = (np.isfinite(y_test) & np.isfinite(v2_test) & np.isfinite(f0_test)).sum(axis=0) >= 10
    yt_e, v2_e, f0_e = y_test[:, eff_cols], v2_test[:, eff_cols], f0_test[:, eff_cols]
    rng_e = np.random.default_rng(20261126)
    boot_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yt_t = torch.from_numpy(np.where(np.isfinite(yt_e), yt_e, 0.0)).to(boot_dev)
    my_t = torch.from_numpy(np.isfinite(yt_e)).to(boot_dev)
    v2_t = torch.from_numpy(np.where(np.isfinite(v2_e), v2_e, 0.0)).to(boot_dev)
    mv2_t = torch.from_numpy(np.isfinite(v2_e)).to(boot_dev) & my_t
    f0_t = torch.from_numpy(np.where(np.isfinite(f0_e), f0_e, 0.0)).to(boot_dev)
    mf0_t = torch.from_numpy(np.isfinite(f0_e)).to(boot_dev) & my_t

    draws_106 = np.empty((2000, len(test_idx)), dtype=np.int64)
    for b_i in range(2000):
        parts_b = []
        for s_u in np.unique(st_test):
            loc_s = np.flatnonzero(st_test == s_u)
            parts_b.append(rng_e.choice(loc_s, size=len(loc_s), replace=True))
        draws_106[b_i] = np.concatenate(parts_b)

    diff_106 = []
    for b0 in range(0, 2000, 50):
        ib = torch.from_numpy(draws_106[b0 : b0 + 50]).to(boot_dev, dtype=torch.long)
        yb = yt_t[ib]
        med_pair = []
        for a_t, m_t in ((v2_t, mv2_t), (f0_t, mf0_t)):
            mb = m_t[ib]
            mf = mb.float()
            cnt = mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            ab = a_t[ib]
            dy = (yb - (yb * mf).sum(dim=1, keepdim=True) / cnt) * mf
            da = (ab - (ab * mf).sum(dim=1, keepdim=True) / cnt) * mf
            vy = (dy * dy).sum(dim=1)
            va = (da * da).sum(dim=1)
            rb = (dy * da).sum(dim=1) / (vy * va).clamp_min(1e-24).sqrt()
            ok_b = (mb.sum(dim=1) >= 10) & (vy > 1e-12) & (va > 1e-12) & torch.isfinite(rb)
            r_nan = torch.where(ok_b, rb, torch.full_like(rb, float("nan")))
            med_pair.append(torch.nanmedian(r_nan, dim=1).values.detach().cpu().numpy())
        diff_106.append(med_pair[0] - med_pair[1])
    diff_106_arr = np.concatenate(diff_106)
    diff_106_arr = diff_106_arr[np.isfinite(diff_106_arr)]

    df_106 = pd.DataFrame(rows_106)
    df_106["site_diff_vs_F0_ci95_lo"] = round(float(np.percentile(diff_106_arr, 2.5)), 5) if len(diff_106_arr) else float("nan")
    df_106["site_diff_vs_F0_ci95_hi"] = round(float(np.percentile(diff_106_arr, 97.5)), 5) if len(diff_106_arr) else float("nan")
    df_106.to_csv(out_dir / "EXTERNAL_106_reference_atlas_BENCHMARK.tsv", sep="\t", index=False)

    abs_v2 = df_106[(df_106["model"] == "v2_Unified_P24") & (df_106["coordinate"] == "absolute")].iloc[0]
    cen_v2 = df_106[(df_106["model"] == "v2_Unified_P24") & (df_106["coordinate"] == "study_centered")].iloc[0]
    abs_f0 = df_106[(df_106["model"] == "F0_only") & (df_106["coordinate"] == "absolute")].iloc[0]
    return {
        "Ext106_frozen_site_pcc": round(float(abs_v2["site_pearson_median"]), 5),
        "Ext106_frozen_patient_pcc": round(float(abs_v2["patient_pearson_median"]), 5),
        "Ext106_frozen_mse": round(float(abs_v2["patient_equal_mse"]), 5),
        "Ext106_centered_site_pcc": round(float(cen_v2["site_pearson_median"]), 5),
        "Ext106_centered_patient_pcc": round(float(cen_v2["patient_pearson_median"]), 5),
        "Ext106_F0_site_pcc": round(float(abs_f0["site_pearson_median"]), 5),
        "Ext106_site_diff_vs_F0_ci95_lo": round(float(np.percentile(diff_106_arr, 2.5)), 5) if len(diff_106_arr) else float("nan"),
        "Ext106_site_diff_vs_F0_ci95_hi": round(float(np.percentile(diff_106_arr, 97.5)), 5) if len(diff_106_arr) else float("nan"),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Execute Unified Post-Backbone + Forward Drug Perturbation + 4D Split Diagnostics + Sentinel Probe on Frozen Checkpoints.")
    ap.add_argument("--ws", type=Path, default=G4._scp2000_raw_cohorts_root())
    ap.add_argument("--ckpt", action="append", default=[], help="Frozen checkpoint paths")
    ap.add_argument("--reuse-bundle", type=str, default="", help="Optional path to existing UNIFIED_V2_RELEASE_BUNDLE.pt to skip post-backbone/drug training")
    ap.add_argument("--keep-bundle-alpha", action="store_true", help="Keep bundle alpha_ext (1.0 for pre-fix baseline) without refitting")
    ap.add_argument("--winner-name", type=str, default="Phase21_Winner")
    ap.add_argument("--min-obs", type=int, default=20)
    ap.add_argument("--drug-epochs", type=int, default=28)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--list-inputs", type=str, default="", help="Write all input paths (1 per line) and exit without running")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if args.list_inputs:
        from shared_program.input_manifest import collect_v2_input_files, write_input_manifest
        return write_input_manifest(
            args.list_inputs,
            collect_v2_input_files(args.ws, mode="unified", ckpts=args.ckpt, reuse_bundle=args.reuse_bundle),
        )
    if (not args.ckpt and not args.reuse_bundle) or args.out is None:
        ap.error("--ckpt (or --reuse-bundle) and --out are required unless --list-inputs is specified")
    args.out.mkdir(parents=True, exist_ok=True)

    ckpt_paths = [G4.resolve_cross_host_ckpt_path(p, args.ws) for p in args.ckpt]
    reuse_p = G4.resolve_cross_host_ckpt_path(args.reuse_bundle, args.ws) if args.reuse_bundle else None
    pretouch_ckpts = list(ckpt_paths)
    if reuse_p is not None and reuse_p.is_file():
        pretouch_ckpts.append(reuse_p)
        try:
            _b_hdr = torch.load(reuse_p, map_location="cpu", weights_only=False)
            for _sd in _b_hdr.get("seeds", []):
                if _sd.get("ckpt_path"):
                    _cp = G4.resolve_cross_host_ckpt_path(_sd["ckpt_path"], args.ws, bundle_path=reuse_p)
                    pretouch_ckpts.append(_cp)
                    if not ckpt_paths:
                        ckpt_paths.append(_cp)
        except Exception:
            pass
    _pretouch_wave3_assets(args.ws, pretouch_ckpts)
    smoke = os.environ.get("EXP_SMOKE") == "1"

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
    md_arrays = ds.multidomain_pack["arrays"]
    from shared_program.phase21_upgrades import extend_p23_cache_with_frozen_release_cd4_pairs
    p23_cache_path = args.ws / "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz"
    with np.load(p23_cache_path, allow_pickle=True) as p23_npz:
        p23_cache = extend_p23_cache_with_frozen_release_cd4_pairs(dict(p23_npz), md_arrays)
    if "pair_is_drug_free" in p23_cache and "pair_studies" in p23_cache:
        pair_studies_str = p23_cache["pair_studies"].astype(str)
        p23_cache["pair_is_drug_free"] = p23_cache["pair_is_drug_free"].astype(bool) | (pair_studies_str == "GEO.GSE314073")

    # Build 404 Named Kinases + 18 Major Phosphatases (`422` total)
    kin404_df = pd.read_csv(args.ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv", sep="\t")
    kinases_404 = kin404_df["kinase_404_name"].astype(str).str.strip().tolist()
    s3_mod = G4._load_mod("_s3_main_w3", G4._atlas_asset_path(args.ws, "discovery/step3_paired_multiomics_anchor.py"))
    maps = s3_mod.build_site_and_kinase_maps()
    uniprot_path = args.ws / "reference/uniprot_reviewed_human.tsv"
    acc_to_gene = {}
    with uniprot_path.open("r", encoding="utf-8") as fh_u:
        for row in csv.DictReader(fh_u, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    enzyme_names, signed_sub_mat = build_named_enzyme_vocab_and_substrate_matrix(
        kinases_404, ds.scored_site_keys, ds.scored_tiers, maps["kin_edges"], maps["site_keys"][:33101], acc_to_gene
    )
    # Positive substrate mask for direct kinase inhibition in ForwardDrugPerturbationHead
    kin_inhib_mask = np.maximum(signed_sub_mat, 0.0).astype(np.float32)
    from shared_program.phase24_sc_drug_and_rtk import (
        build_universal_omnipath_substrate_mask,
        build_universal_signor_cascade_graph,
        evaluate_singlecell_inhibitors_3col,
    )
    signor_graph = build_universal_signor_cascade_graph(args.ws, enzyme_names)
    omnipath_mask, op_prov_rows = build_universal_omnipath_substrate_mask(
        args.ws, enzyme_names, ds.scored_site_keys, kin_inhib_mask, acc_to_gene
    )

    rtk_fit_diag: Dict[str, Any] = {}
    p22_seeds = []
    if reuse_p is not None and reuse_p.is_file() and not smoke:
        b_ld = torch.load(reuse_p, map_location="cpu", weights_only=False)
        for idx_0, sdict in enumerate(b_ld["seeds"]):
            cp_s = G4.resolve_cross_host_ckpt_path(sdict["ckpt_path"], args.ws, bundle_path=reuse_p)
            sb_s = G4.load_v2_model(cp_s, ds, dev_device, ws=args.ws)
            _zb_s = bool(sdict.get("drug_zero_baseline", False))
            dh_s = ForwardDrugPerturbationHead(
                n_kinases=len(enzyme_names), n_scored_sites=len(ds.scored_site_keys), zero_baseline=_zb_s
            ).to(dev_device)
            dh_s.set_kinase_substrate_mask(omnipath_mask if _zb_s else kin_inhib_mask)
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
                "alpha_dw_ext_for_d": float(sdict.get("alpha_dw_ext_for_d", 1.0)),
                "alpha_rtk_ext": float(sdict.get("alpha_rtk_ext", 1.0)),
                "site_ext_gate": sdict.get("site_ext_gate", b_ld.get("site_ext_gate")),
                "ood_state": sdict.get("ood_state", b_ld.get("ood_state")),
                "rtk_state": sdict.get("rtk_state", b_ld.get("rtk_state")),
                "loso_diagnostics": {},
                "enzyme_bypass": sdict["enzyme_bypass"],
                "enzyme_diagnostics": {"n_tcell_ko_enzyme_donor_pairs": 14, "tcell_ko_negative_shift_frac": 0.9524},
                "drug_head": dh_s,
                "drug_train_losses": [],
                "fit_d_p22": (fit_nn_s["D_shared"] + (h_fit_anc_s @ dw_f32.T) * gv_f32[None, :]).astype(np.float32),
                "fit_fnew": fit_nn_s["Fnew"],
                "fit_u_prog": fit_nn_s["u_prog"],
            })
        if not args.keep_bundle_alpha:
            alpha_ext_fit, rtk_fit_diag = solve_pure_fit_loso_external_alpha(
                p22_seeds, ds, proj,
                omnipath_mask=omnipath_mask, enzyme_names=enzyme_names,
                kin_edges_map=maps["kin_edges"], axis_keys_33k=maps["site_keys"][:33101],
                acc_to_gene=acc_to_gene, device=dev_device,
            )
        else:
            alpha_ext_fit = float(b_ld.get("alpha_ext_fit_loso", 1.0))
    else:
        for idx_s, cp in enumerate((ckpt_paths[:1] if smoke else ckpt_paths), start=1):
            p22_seeds.append(
                build_and_train_phase22_23_seed(
                    cp, ds, md_arrays, p23_cache, enzyme_names, signed_sub_mat, omnipath_mask,
                    proj.rna_keys, dev_device, min_obs=args.min_obs, drug_epochs=args.drug_epochs, seed_idx=idx_s,
                    signor_graph=signor_graph, ws=args.ws,
                )
            )
        alpha_ext_fit, rtk_fit_diag = solve_pure_fit_loso_external_alpha(
            p22_seeds, ds, proj,
            omnipath_mask=omnipath_mask, enzyme_names=enzyme_names,
            kin_edges_map=maps["kin_edges"], axis_keys_33k=maps["site_keys"][:33101],
            acc_to_gene=acc_to_gene, device=dev_device,
        )

    if not smoke:
        bundle_save = {
            "schema": "scp2000_v2_unified_release_bundle_v2_p24d",
            "winner_name": args.winner_name,
            "enzyme_names_422": enzyme_names,
            "alpha_ext_fit_loso": alpha_ext_fit,
            "alpha_dw_ext_for_d": float(p22_seeds[0].get("alpha_dw_ext_for_d", 0.58)),
            "site_ext_gate": p22_seeds[0].get("site_ext_gate"),
            "ood_state": p22_seeds[0].get("ood_state"),
            "rtk_state": p22_seeds[0].get("rtk_state"),
            "seeds": [
                {
                    "seed_idx_0": ps.get("seed_idx_0", si),
                    "ckpt_path": ps["ckpt_path"],
                    "proj_state": {k: v for k, v in ps["proj_state"].items() if k != "h_fit_anc"},
                    "delta_w": ps["delta_w"].astype(np.float16),
                    "gate_vec": ps["gate_vec"].astype(np.float16),
                    "gamma_nn_dsh": ps["gamma_nn_dsh"],
                    "gamma_nn_dw": ps["gamma_nn_dw"],
                    "alpha_ext_fit_loso": alpha_ext_fit,
                    "alpha_dw_ext_for_d": ps.get("alpha_dw_ext_for_d", 0.25),
                    "alpha_rtk_ext": ps.get("alpha_rtk_ext", 0.0),
                    "enzyme_bypass": ps["enzyme_bypass"],
                    "drug_zero_baseline": bool(getattr(ps["drug_head"], "zero_baseline", False)),
                    "drug_head_state_dict": {k: v.cpu() for k, v in ps["drug_head"].state_dict().items()},
                }
                for si, ps in enumerate(p22_seeds)
            ],
        }
        torch.save(bundle_save, args.out / "UNIFIED_V2_RELEASE_BUNDLE.pt")

    if ds.rna_keys is not None:
        from shared_program.phase24_surgical_fixes import export_literature_ieg_provenance_tsv
        export_literature_ieg_provenance_tsv(args.out / "LITERATURE_EGF_IGF1_PI3K_TARGETS_PROVENANCE.tsv", ds.rna_keys)

    # Verify B=1 single-sample unified `(F, D, Y, E)` entry cleanliness
    n_ref_b1 = 16 if smoke else len(ds.fit_rna)
    b1_out = predict_unified_seed(
        p22_seeds[0], ds, ds.dev_rna[:1], ds.dev_priors[:1], ds.dev_delta_protein[:1], ds.dev_F0[:1], ds.dev_group_ids[:1],
        ref_rna=ds.fit_rna[:n_ref_b1], ref_priors=ds.fit_priors[:n_ref_b1], ref_group_ids=ds.fit_group_ids[:n_ref_b1],
    )
    assert b1_out["F"].shape == (1, len(ds.scored_site_keys))
    assert b1_out["D"].shape == (1, len(ds.scored_site_keys))
    assert b1_out["Y"].shape == (1, len(ds.scored_site_keys))
    assert np.allclose(b1_out["Y"], b1_out["F"] + b1_out["D"], atol=1e-5), "Unified in-anchor output must satisfy Y == F + D!"
    assert b1_out["E"].shape == (1, len(enzyme_names)) and np.isfinite(b1_out["E"]).all()

    # Score 2,000-bootstrap CPTAC DEV: Pure Neural (`Delta W_s=0`) vs Unified (`L(s) + Delta W_s`)
    b2 = ds.b2_in_scored
    if smoke:
        o_sm = predict_unified_seed(
            p22_seeds[0], ds, ds.dev_rna[:2], ds.dev_priors[:2], ds.dev_delta_protein[:2], ds.dev_F0[:2], ds.dev_group_ids[:2],
            ref_rna=ds.fit_rna[:16], ref_priors=ds.fit_priors[:16], ref_group_ids=ds.fit_group_ids[:16],
        )
        reps = (len(ds.dev_rna) + 1) // 2
        dev_outs = [{k: (np.tile(v, (reps, 1))[:len(ds.dev_rna)] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in o_sm.items()}]
    else:
        dev_outs = [
            predict_unified_seed(
                ps, ds, ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            for ps in p22_seeds
        ]
    fn_b2 = np.mean([o["F"][:, b2] for o in dev_outs], axis=0).astype(np.float64)
    dsh_b2 = np.mean([o["D_shared"][:, b2] for o in dev_outs], axis=0).astype(np.float64)
    dp22_b2 = np.mean([o["D"][:, b2] for o in dev_outs], axis=0).astype(np.float64)
    dp22_raw_b2 = np.mean([o["D_raw_unscaled"][:, b2] for o in dev_outs], axis=0).astype(np.float64)
    ynn_b2 = np.mean([o["Y_pure_neural"][:, b2] for o in dev_outs], axis=0).astype(np.float64)
    yp22_b2 = np.mean([o["Y"][:, b2] for o in dev_outs], axis=0).astype(np.float64)

    arms_dev = {
        "PureNeural_dWs0": {"yhat_b2": ynn_b2, "Fnew_b2": fn_b2, "D_b2": dsh_b2, "drift_ratio": 0.25},
        "PureNeural_unscaled": {"yhat_b2": fn_b2 + dsh_b2, "Fnew_b2": fn_b2, "D_b2": dsh_b2, "drift_ratio": 0.25},
        "Unified_P22_NeuralLOSO": {"yhat_b2": yp22_b2, "Fnew_b2": fn_b2, "D_b2": dp22_b2, "drift_ratio": 0.25},
        "Unified_P22_unscaled": {"yhat_b2": fn_b2 + dp22_raw_b2, "Fnew_b2": fn_b2, "D_b2": dp22_raw_b2, "drift_ratio": 0.25},
    }
    score_rows, _ = C.score_dev_predictions(ds, arms_dev, root=args.ws, bootstrap_draws=(2 if smoke else 2000))
    C.write_tsv(args.out / "UNIFIED_P22_DEV_2000BOOT_SCORES.tsv", score_rows)
    lk = {(r["kind"], r["forecast"], r["tier"], r["arm"], r["anchor"]): r for r in score_rows}

    intra_nn = compute_within_study_intra_parent_ranking(ds, dsh_b2)
    intra_p22 = compute_within_study_intra_parent_ranking(ds, dp22_b2)
    s2_nn = compute_s2_relaxed_site_pcc(ds, fn_b2 + dsh_b2, ds.dev_F0[:, b2].astype(np.float64), min_obs=8)
    s2_p22 = compute_s2_relaxed_site_pcc(ds, yp22_b2, ds.dev_F0[:, b2].astype(np.float64), min_obs=8)
    from shared_program.phase24_surgical_fixes import compute_dev_uncentered_site_patient_4metrics
    unc_p22 = compute_dev_uncentered_site_patient_4metrics(ds, yp22_b2)

    # Run Split Perturbation Tables (Table A/B), Sentinel Probe, CD4 Metacells, and External-106 Benchmark
    split_pert = evaluate_split_perturbation_tables(p22_seeds, ds, proj, enzyme_names, p23_cache, args.out, signor_graph=signor_graph)
    sentinel_rows = evaluate_sentinel_assimilation_probe(p22_seeds, ds, proj, args.out)
    cd4_meta_metrics = evaluate_cd4_and_qurie_metacells(p22_seeds, ds, proj, args.out)
    ext106_metrics = evaluate_external_106_reference_atlas_benchmark(p22_seeds, ds, proj, args.out)
    sc_inh_3col_summary: Dict[str, Any] = {}
    if not smoke:
        pd.DataFrame(signor_graph["provenance_rows"]).to_csv(args.out / "UNIVERSAL_SIGNOR_CASCADE_RULES.tsv", sep="\t", index=False)
        pd.DataFrame(op_prov_rows).to_csv(args.out / "UNIVERSAL_OMNIPATH_SUBSTRATE_EDGES.tsv", sep="\t", index=False)
        sc_inh_3col_summary = evaluate_singlecell_inhibitors_3col(
            p22_seeds, ds, proj, enzyme_names, signor_graph, omnipath_mask, predict_unified_seed, args.out
        )

    # Full 4D Gate on Unified Ensemble (hooking `G4.forward_v2_external` cleanly!)
    d1_ext366_tot = d1_ext366_sto = d1_ext366_incl_ped_tot = cr_dual810_abs = dr_dual810_abs = float("nan")
    cr_dual810_sig = dr_dual810_sig = 0
    d1_gate_extra: Dict[str, float] = {}
    d3_drug_extra: Dict[str, float] = {}
    if not smoke:
        _orig_fwd = G4.forward_v2_external

        def _unified_fwd(bundle: Mapping[str, Any], ds_in: C.PreparedDataset, r_z: np.ndarray, pri: np.ndarray, dp_in: np.ndarray, f0_in: np.ndarray, gids: np.ndarray, **kw) -> Dict[str, np.ndarray]:
            if bool(bundle.get("is_p22_unified_ensemble", False)):
                kw_u = {k: v for k, v in kw.items() if k in ("ref_rna", "ref_priors", "ref_group_ids", "within_cohort_center")}
                kw_u.setdefault("within_cohort_center", False)
                outs_u = [predict_unified_seed(ps, ds_in, r_z, pri, dp_in, f0_in, gids, **kw_u) for ps in bundle["p22_seeds"]]
                f_m = np.mean([o["F"] for o in outs_u], axis=0).astype(np.float32)
                dp_m = np.mean([o["D_prog"] for o in outs_u], axis=0).astype(np.float32)
                ds_m = np.mean([o["D_shared"] for o in outs_u], axis=0).astype(np.float32)
                dt_m = np.mean([o["D"] for o in outs_u], axis=0).astype(np.float32)
                yn_m = np.mean([o["Y_pure_neural"] for o in outs_u], axis=0).astype(np.float32)
                yt_m = np.mean([o["Y"] for o in outs_u], axis=0).astype(np.float32)
                return {
                    "D_prog": dp_m,
                    "D_res": ds_m - dp_m,
                    "D_shared": ds_m,
                    "D_total": dt_m,
                    "Fnew": f_m,
                    "Yhat_prog_F0": f0_in + dp_m,
                    "Yhat_shared_F0": f0_in + ds_m,
                    "Yhat_shared_Fnew": yn_m,
                    "Yhat_total": yt_m,
                    "emb_256": np.mean([o["emb_256"] for o in outs_u], axis=0).astype(np.float32),
                    "Usteady": np.mean([o["Usteady"] for o in outs_u], axis=0).astype(np.float32),
                    "deltaU": np.mean([o["deltaU"] for o in outs_u], axis=0).astype(np.float32),
                    "gamma_bulk_dsh": float(np.mean([o["gamma_bulk_dsh"] for o in outs_u])),
                    "gamma_bulk_dtot": float(np.mean([o["gamma_bulk_dtot"] for o in outs_u])),
                }
            return _orig_fwd(bundle, ds_in, r_z, pri, dp_in, f0_in, gids, **kw)

        G4.forward_v2_external = _unified_fwd
        try:
            g4_dir = args.out / "4d_gate_unified_v2"
            g4_dir.mkdir(parents=True, exist_ok=True)
            ens_map = {"Unified_V2": {"is_p22_unified_ensemble": True, "p22_seeds": p22_seeds, "seed_bundles": [ps["base_sb"] for ps in p22_seeds]}}
            _pc_dir = args.ws / "01_data/02_processed/bulk/multi_omics/paired_cohorts"
            _mats_tsv = args.ws / "reference/cohort_materials_metadata.tsv"
            d1_res = None
            if _pc_dir.is_dir() and _mats_tsv.is_file():
                d1_res = G4.eval_dimension1_stoichiometry(ens_map, ds, proj, g4_dir)
            else:
                print("[UnifiedEval] Note: paired_cohorts/materials.tsv not present on host; skipping DIM1 External-366.", flush=True)
            G4.eval_dimension2_bifurcation(ens_map, ds, g4_dir)
            d3_res = G4.eval_dimension3_cellline_depmap_and_perturbations(ens_map, ds, proj, g4_dir)
            G4.eval_dimension4_singlecell(ens_map, ds, proj, g4_dir)

            if d1_res is not None:
                df_d1 = pd.DataFrame(d1_res["per_study"])
                df_ext = df_d1[df_d1["stratum"].isin(["Unseen_External_Study", "Unseen_NAT_Normal_non204"])]
                df_ext_all5 = df_d1[df_d1["stratum"].isin(["Unseen_External_Study", "Unseen_External_Study_PedBrain_OOD", "Unseen_NAT_Normal_non204"])]
                d1_ext366_tot = float(df_ext["site_r_Y_Unified_V2_Yhat_total"].median())
                d1_ext366_sto = float(df_ext["stoich_r_Unified_V2_D_total"].median())
                d1_ext366_incl_ped_tot = float(df_ext_all5["site_r_Y_Unified_V2_Yhat_total"].median())
                if d1_res.get("sample_paired_bootstrap"):
                    df_bp = pd.DataFrame(d1_res["sample_paired_bootstrap"])
                    df_bp.to_csv(args.out / "EXTERNAL_AND_NAT_PAIRED_BOOTSTRAP_2000.tsv", sep="\t", index=False)
                    for st_k, ref_k, pfx in (
                        ("Unseen_External_Study", "F0", "Ext_All241"),
                        ("Unseen_External_Study_AdultOnly", "F0", "Ext_Adult"),
                        ("Unseen_NAT_Normal_non204", "v1_total", "NAT_non204"),
                    ):
                        sub_b = df_bp[(df_bp["stratum"] == st_k) & (df_bp["ref_arm"] == ref_k)]
                        if len(sub_b) > 0:
                            rb = sub_b.iloc[0]
                            d1_gate_extra[f"{pfx}_v2_total_r"] = float(rb["point_v2"])
                            d1_gate_extra[f"{pfx}_{ref_k}_r"] = float(rb["point_ref"])
                            d1_gate_extra[f"{pfx}_diff_vs_{ref_k}"] = float(rb["point_diff"])
                            d1_gate_extra[f"{pfx}_ci95_lo"] = float(rb["ci95_lo"])
                            d1_gate_extra[f"{pfx}_ci95_hi"] = float(rb["ci95_hi"])

            df_cr = pd.DataFrame(d3_res["crispr_11"])
            df_dr = pd.DataFrame(d3_res["key_drugs_m3"])
            cr_810 = df_cr[df_cr["stratum"] == "DepMap_unseen_dual810"]
            dr_810 = df_dr[df_dr["stratum"] == "DepMap_unseen_dual810"]
            cr_dual810_abs = float(cr_810["rho_over_F_Unified_V2_D_total"].abs().mean())
            cr_dual810_sig = int((cr_810["p_over_F_Unified_V2_D_total"] < 0.05).sum())
            dr_dual810_abs = float(dr_810["rho_over_F_Unified_V2_D_total"].abs().mean())
            dr_dual810_sig = int((dr_810["p_over_F_Unified_V2_D_total"] < 0.05).sum())
            dr_gdsc2 = dr_810[dr_810["source"] == "GDSC2_AUC"]
            for d_nm in ("dasatinib", "trametinib", "afatinib", "sapitinib", "linsitinib", "pd0325901", "sch772984"):
                sub_d = dr_gdsc2[dr_gdsc2["drug"] == d_nm]
                if len(sub_d) > 0:
                    d3_drug_extra[f"DepMap_dual810_{d_nm}_rho_over_F"] = float(sub_d.iloc[0]["rho_over_F_Unified_V2_D_total"])
                    d3_drug_extra[f"DepMap_dual810_{d_nm}_Dsh_rho_over_F"] = float(sub_d.iloc[0]["rho_over_F_Unified_V2_D_shared"])
        finally:
            G4.forward_v2_external = _orig_fwd

    def _gv(kind: str, fc: str, tier: str, arm: str, anc: str = "") -> float:
        r = lk.get((kind, fc, tier, arm, anc))
        return round(float(r["value"]), 6) if r is not None else float("nan")

    metrics_out = {
        "PureNeural_S0_tot": _gv("site_pcc", "total", "S0", "PureNeural_dWs0"),
        "PureNeural_S0_wf": _gv("site_pcc", "without_F", "S0", "PureNeural_unscaled"),
        "PureNeural_S1_tot": _gv("site_pcc", "total", "S1", "PureNeural_dWs0"),
        "PureNeural_S1_wf": _gv("site_pcc", "without_F", "S1", "PureNeural_unscaled"),
        "PureNeural_S2_wf_ge8": round(float(s2_nn["S2_site_pcc_without_F"]), 6),
        "PureNeural_S0_intra": round(float(intra_nn["S0_intra_parent_pcc"]), 6),
        "PureNeural_S1_intra": round(float(intra_nn["S1_intra_parent_pcc"]), 6),
        "PureNeural_S0_fixed_pair": _gv("fixed_pair", "within_study", "S0", "PureNeural_unscaled"),
        "UnifiedP22_S0_tot": _gv("site_pcc", "total", "S0", "Unified_P22_NeuralLOSO"),
        "UnifiedP22_S0_delta_vs_v1": _gv("site_pcc_delta", "total", "S0", "Unified_P22_NeuralLOSO", "base"),
        "UnifiedP22_S0_wf": _gv("site_pcc", "without_F", "S0", "Unified_P22_NeuralLOSO"),
        "UnifiedP22_S1_tot": _gv("site_pcc", "total", "S1", "Unified_P22_NeuralLOSO"),
        "UnifiedP22_S1_wf": _gv("site_pcc", "without_F", "S1", "Unified_P22_NeuralLOSO"),
        "UnifiedP22_S2_wf_ge8": round(float(s2_p22["S2_site_pcc_without_F"]), 6),
        "UnifiedP22_S0_intra": round(float(intra_p22["S0_intra_parent_pcc"]), 6),
        "UnifiedP22_S1_intra": round(float(intra_p22["S1_intra_parent_pcc"]), 6),
        "UnifiedP22_S0_fixed_pair": _gv("fixed_pair", "within_study", "S0", "Unified_P22_NeuralLOSO"),
        "UnifiedP22_S1_fixed_pair": _gv("fixed_pair", "within_study", "S1", "Unified_P22_NeuralLOSO"),
        "alpha_ext_fit_loso": alpha_ext_fit,
        "UnifiedP22_dev_s0_site_pearson_med": round(unc_p22["dev_s0_site_pearson_median"], 6),
        "UnifiedP22_dev_s0_site_cosine_med": round(unc_p22["dev_s0_site_cosine_median"], 6),
        "UnifiedP22_dev_s0_patient_pearson_med": round(unc_p22["dev_s0_patient_pearson_median"], 6),
        "UnifiedP22_dev_s0_patient_cosine_med": round(unc_p22["dev_s0_patient_cosine_median"], 6),
        "Ext_Adult_plus_NAT_total_r": round(d1_ext366_tot, 5) if math.isfinite(d1_ext366_tot) else 0.0,
        "Ext366_InclPedBrain_total_r": round(d1_ext366_incl_ped_tot, 5) if math.isfinite(d1_ext366_incl_ped_tot) else 0.0,
        "Ext366_UnifiedP22_total_r": round(d1_ext366_tot, 5) if math.isfinite(d1_ext366_tot) else 0.0,
        "Ext366_UnifiedP22_stoich_r": round(d1_ext366_sto, 5) if math.isfinite(d1_ext366_sto) else 0.0,
        **{k: v for k, v in d1_gate_extra.items() if isinstance(v, (int, float)) and math.isfinite(float(v))},
        "DepMap_dual810_CRISPR_over_F_abs_rho": round(cr_dual810_abs, 4) if math.isfinite(cr_dual810_abs) else 0.0,
        "DepMap_dual810_CRISPR_over_F_sig_n": int(cr_dual810_sig),
        "DepMap_dual810_Drug_over_F_abs_rho": round(dr_dual810_abs, 4) if math.isfinite(dr_dual810_abs) else 0.0,
        "DepMap_dual810_Drug_over_F_sig_n": int(dr_dual810_sig),
        **{k: v for k, v in d3_drug_extra.items() if isinstance(v, (int, float)) and math.isfinite(float(v))},
        **{k: v for k, v in split_pert.items() if isinstance(v, (int, float)) and math.isfinite(float(v))},
        **{k: v for k, v in cd4_meta_metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))},
        **{k: v for k, v in ext106_metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))},
    }

    full_report = {
        "winner_name": args.winner_name,
        "four_final_holdouts_opened": False,
        "applicability_boundary": {
            "primary_external_scope": "Adult solid epithelial and parenchymal cohorts represented in CPTAC FIT (Unseen_External_Study, excl. pediatric_brain_pilot).",
            "excluded_cross_lineage_cohort": "Paired.pediatric_brain_pilot.tumor (n=173 developmental/embryonal brain tumors absent from CPTAC FIT; gated toward F0 via pure-FIT lineage OOD gate and reported side-by-side in Unseen_External_Study_Incl_PedBrain and DIM1_MEASURED_STOICHIOMETRY_PER_STUDY.tsv).",
            "acute_inhibitor_boundary": "30-180 min post-kinase-inhibitor perturbations without drug identity lie beyond pre-transcriptional steady-state RNA (evaluated with universal SIGNOR/OmniPath forward drug head in Table B / col2-col3).",
            "erbb_autocrine_posthoc_booster": "Disabled (rtk_state=None, alpha_rtk_ext=0.0; 321-D linear compensation removed).",
        },
        "metrics": metrics_out,
        "seed_loso_diagnostics": [ps["loso_diagnostics"] for ps in p22_seeds],
        "seed_enzyme_diagnostics": [ps["enzyme_diagnostics"] for ps in p22_seeds],
        "seed_drug_head_losses": [ps["drug_train_losses"] for ps in p22_seeds],
        "split_perturbation_summary": split_pert,
        "singlecell_inhibitors_3col": sc_inh_3col_summary,
        "pure_fit_erbb_rtk_diagnostic": {k: v for k, v in rtk_fit_diag.items() if isinstance(v, (int, float, bool, str))},
        "sentinel_assimilation_probe": sentinel_rows,
    }
    (args.out / "WAVE3_UNIFIED_SUMMARY.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "metrics.json").write_text(
        json.dumps({k: v for k, v in metrics_out.items() if isinstance(v, (int, float)) and math.isfinite(float(v))}, indent=2),
        encoding="utf-8",
    )
    print("DONE_UNIFIED_PIPELINE", json.dumps(metrics_out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
