#!/usr/bin/env python3
"""Causal phosphoproteomic validation suite testing predictions beyond parent abundance and transcription.

Evaluates uncentered full-model phosphorylation outputs directly against raw
mass-spectrometry measurements alongside measured parent protein, parent mRNA,
and paired positive and negative controls across perturbation datasets. Using
strictly frozen ensemble weights without target residualization isolates genuine
post-translational signaling signal from abundance-driven correlation.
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
import gzip
import hashlib
import io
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
from scipy import stats
from sklearn.metrics import roc_auc_score
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

WS = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[4] / "analyses/_shared"),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from analyses._shared.paths import read_archive

from shared_program import curriculum as C
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_phase22_23_unified_pipeline import predict_unified_seed
from shared_program.scripts.run_v2_final_release_eval import (
    build_cptac_split_priors_dp_gids,
    load_frozen_v2_bundle,
)
from shared_program.phase24_sc_drug_and_rtk import (
    build_official_hgnc_to_enzyme_index,
    encode_universal_signor_drug_vector,
)
from shared_program.phase21_upgrades import _parse_decryptm_modified_peptide_sites
import run_m12_context_conditioning as M12
from run_cptac_dream_main_table import (
    build_y_col_cache,
    summarize_dist,
    vectorized_col_pearson_spearman,
)
from prep_cmap_sciplex_tahoe_20261129 import map_matrix_to_fit_z_fast
from run_perturbseq_virtual_phospho_20261129 import (
    aggregate_constructs_by_gene,
    build_gemgroup_design,
    calibrate_readout_matrix,
    parse_replogle_obs_id,
)

DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"
EXPECTED_SHA_PREFIX = "091c6ea2"
PERM_OUT_ROOT = WS / "experiments/bulk/task_block1_real_phospho_causal_20261130"


def _resolve_uniprot_tsv(ws: Path) -> Path:
    primary = ws / "reference/uniprot_reviewed_human.tsv"
    if primary.is_file():
        return primary
    fallback = ws / "01_data/01_raw/atlas/scp682_project/external_training_expansion_round2_20260724/gastrointestinal/processed_ready/reference/uniprot_reviewed_human.tsv"
    if fallback.is_file():
        return fallback
    return primary


def r4(x: float) -> float:
    return round(float(x), 4) if (x is not None and np.isfinite(x)) else np.nan


def fmt_ab(a: float, b: float, digits: int = 4) -> str:
    if not (np.isfinite(a) and np.isfinite(b)):
        return "NA → NA"
    return f"{a:.{digits}f} → {b:.{digits}f}"


def safe_auroc(y_bin: np.ndarray, scores: np.ndarray, min_pos: int = 2, min_neg: int = 2) -> float:
    ok = np.isfinite(scores)
    yv = y_bin[ok].astype(int)
    sv = scores[ok].astype(np.float64)
    n_pos = int(yv.sum())
    n_neg = int(len(yv) - n_pos)
    if n_pos < min_pos or n_neg < min_neg:
        return np.nan
    return float(roc_auc_score(yv, sv))


def safe_corrs_and_dir(pred: np.ndarray, obs: np.ndarray, min_n: int = 5) -> Dict[str, Any]:
    ok = np.isfinite(pred) & np.isfinite(obs)
    n = int(ok.sum())
    if n < min_n:
        return {"n": n, "dir_pct": np.nan, "binom_p": np.nan, "pearson_r": np.nan, "pearson_p": np.nan, "spearman_rho": np.nan}
    pv = pred[ok].astype(np.float64)
    ov = obs[ok].astype(np.float64)
    nz = (np.abs(pv) > 1e-8) & (np.abs(ov) > 1e-8)
    n_nz = int(nz.sum())
    if n_nz >= min_n:
        hits = int((np.sign(pv[nz]) == np.sign(ov[nz])).sum())
        dir_pct = 100.0 * hits / n_nz
        bp = float(stats.binomtest(hits, n_nz, 0.5, alternative="greater").pvalue)
    else:
        dir_pct, bp = np.nan, np.nan
    if np.std(pv) > 1e-8 and np.std(ov) > 1e-8:
        pr, pp = stats.pearsonr(pv, ov)
        sr = float(stats.spearmanr(pv, ov).statistic)
    else:
        pr, pp, sr = 0.0, 1.0, 0.0
    return {
        "n": n,
        "dir_pct": round(float(dir_pct), 2) if np.isfinite(dir_pct) else np.nan,
        "binom_p": bp,
        "pearson_r": r4(pr),
        "pearson_p": float(pp),
        "spearman_rho": r4(sr),
    }


def _pre_touch_all_inputs(ws: Path, bundle_path: Path) -> None:
    vb = _scp2000_interm_path(ws, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE")
    bl_root = ws / "experiments/paper_materials_20261116/baselines_v4split"
    s4b_mod = G4._load_mod("_s4b_touch", G4.AGY_STEP4B)
    s4d_mod = G4._load_mod("_s4d_touch", G4.AGY_STEP4D)
    cur = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))

    files: List[Path] = [
        bundle_path,
        G4.AGY_STEP3, G4.AGY_STEP4B, G4.AGY_STEP4D, G4.PORTABLE_MANIFEST,
        Path(s4b_mod.CURATED_TSV), Path(s4d_mod.INDEX_TSV), Path(s4d_mod.RNA_H5), Path(s4d_mod.MODEL_CSV),
        ws / "experiments/atlas/v2_m1_input_bindings_20261123/CCLE_DEDUP.tsv",
        ws / "experiments/atlas/v2_m1_input_bindings_20261123/HELD45_MODELID_MAP.tsv",
        ws / "experiments/atlas/v2_m1_input_bindings_20261123/POOL197_MODELID_MAP.tsv",
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/server_only/canonical_formal/FIT_F32.npy"),
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/DEV_PREDICTION_FUNCTIONS_FROZEN.json"),
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/EXECUTION_DEVICE.json"),
        _scp2000_interm_path(ws, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/EXPERT_RUN.json"),
        ws / "experiments/bulk/pretrain_data_v1_20261113/matrix/SITE_AXIS.tsv",
        bl_root / "inputs/axes.json",
        bl_root / "inputs/val_rna.npy",
        bl_root / "inputs/rna_preprocessing.npz",
        bl_root / "eval/meta.npz",
        bl_root / "eval/val_F.npy",
        bl_root / "eval/val_truth.npy",
        ws / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"),
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"),
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static/static_inputs.npz"),
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "esm2_midlayer_cache/esm2_L22_features.npz"),
        vb / "rna_adapter/RNA_COORDINATES.npz",
        vb / "rna_adapter/F_REFERENCE.npz",
        vb / "rna_adapter/PROTEIN_TEACHER.npz",
        vb / "rna_adapter/source/run_release.py",
        vb / "rna_adapter/dorothea/dorothea_hs.tsv",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt"),
        ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py",
        _resolve_uniprot_tsv(ws),
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "v2_full_parent_pool/parent_pool.npz"),
        (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"),
        ws / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
        ws / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv",
        ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        ws / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt",
        ws / "experiments/bulk/mouse_atlas_v1_20261125/site_map/MOUSE_TO_HUMAN_SITES.tsv",
        ws / "01_data/mouse_zero_shot_20261129/MS_PARSED/APAP_KIDNEY_6H_MAPPED_MS.tsv",
        ws / "01_data/mouse_zero_shot_20261129/MS_PARSED/INSULIN_LIVER_TIMECOURSE_MAPPED_MS.tsv",
        ws / "01_data/mouse_kidney_apap_multiomics_20261124/files/PXD063122/DIA_result.csv",
        PERM_OUT_ROOT / "cache/MOUSE_LIVER_INSULIN_10COND_MATS.npz",
        ws / "01_data/03_results/atlas_v2/mouse/ANCHOR.APAP.Kidney/Y_total.h5",
        ws / "01_data/03_results/atlas_v2/mouse/ANCHOR.APAP.Kidney/F0.h5",
        ws / "01_data/03_results/atlas_v2/mouse/ANCHOR.Insulin.Liver/Y_total.h5",
        ws / "01_data/03_results/atlas_v2/mouse/ANCHOR.Insulin.Liver/F0.h5",
        ws / "01_data/pathway_prior/raw/ochoa2020_phospho_functional_score/functional_score.tsv",
        ws / "01_data/external_phosphoproteomics/olsen33_pxd068583/Table6_ActivationLoopSites.txt",
        PERM_OUT_ROOT / "cache/VAL793_6558_PARENTS_BLAST_HOMOLOGY.tsv",
        ws / "01_data/01_raw/prior_alignment_sources_20261117/hgnc/hgnc_complete_set.txt",
        ws / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv",
        ws / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv",
        ws / "01_data/01_raw/site_evidence_sources_20261115/signor/signor_human_all_20261115.tsv",
        _scp2000_interm_path(ws, "experiments/expert_runs", "exp_v2_20261130_120850_replogle_k562_33k_fast/v0/replogle_k562_33101_sites_calibrated.h5"),
        ws / "experiments/bulk/perturbseq_virtual_phospho_20261129/REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5",
        PERM_OUT_ROOT / "cache/REPLOGLE_K562_SUBSET_X.npz",
        PERM_OUT_ROOT / "cache/REPLOGLE_K562_SUBSET_OBS.tsv",
        ws / "01_data/phospho_perturbation/raw/PXD037285/shp099/SHP099_Inhibitor/Phosphoproteome/curves.txt",
        ws / "01_data/phospho_perturbation/raw/PXD037285/extracted/3_EGFR_Inhibitors_Curves/3_EGFR_Inhibitors/Phosphoproteome/curves.txt",
        ws / "experiments/bulk/scp2000_program_residual_20261021/intermediates/collectri_source.csv.gz",
        ws / "01_data/02_processed/pathway_references_20261129/progeny_human_full.tsv",
        ws / "01_data/phospho_perturbation/intermediate/20260911_decryptm_bcrabl_expanded/tables/comparison_table.tsv",
        ws / "experiments/bulk/perturbseq_virtual_phospho_20261129/_decryptm_152_cache.npz",
        ws / "experiments/bulk/perturbseq_virtual_phospho_20261129/FIG4_PLOTTING_DATA.npz",
        ws / "01_data/03_results/atlas_v2/signatures/CMAP.Tahoe379_sciPlex188_DrugSignatures_v2/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5",
        ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406/pairing.tsv",
        ws / "01_data/phospho_perturbation/intermediate/20260905_v10b_external/p100/p100_analyte_inventory.tsv",
        ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406/GSE101406_Broad_LINCS_P100_inst_info.txt.gz",
        ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406/GSE101406_Broad_LINCS_L1000_inst_info.txt.gz",
        ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406/GSE101406_Broad_LINCS_L1000_gene_info.txt.gz",
        ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406/GSE101406_Broad_LINCS_P100_Level4_DIFF_n1684x96.gctx.gz",
        ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406/GSE101406_Broad_LINCS_L1000_Level3_INF_mlr12k_n1667x12328.gctx.gz",
    ]
    from shared_program.phase21_upgrades import resolve_frozen_release_metacell_holdout_npz
    mc_p = resolve_frozen_release_metacell_holdout_npz(ws)
    if mc_p.is_file():
        files.append(mc_p)

    man_v2 = pd.read_csv(ws / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv", sep="\t")
    in_by_cid = dict(zip(man_v2["cohort_id"].astype(str), man_v2["input_path"].astype(str)))
    for cid in ("ANCHOR.APAP.Kidney", "ANCHOR.Insulin.Liver"):
        rp = Path(in_by_cid[cid])
        files.append(rp)
        if (rp.parent / "samples.tsv").is_file():
            files.append(rp.parent / "samples.tsv")

    for cohort in cur["cohort"].astype(str).unique():
        hp = h5_by_cohort.get(cohort)
        rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort}.h5"
        if hp and Path(hp).is_file():
            files.append(Path(hp))
        if rna_p.is_file():
            files.append(rna_p)

    # Only exact bundle seed checkpoints are touched below (no 40GB directory walk)

    files.append((Path(__file__).resolve().parents[4] / "analyses/_shared/prep_cmap_sciplex_tahoe_20261129.py"))
    files.append((Path(__file__).resolve().parents[4] / "analyses/_shared/v2_inference.py"))
    b_ld = torch.load(bundle_path, map_location="cpu", weights_only=False)
    for sd in b_ld.get("seeds", []):
        for k_cp in ("ckpt_path", "ckpt_original_path"):
            cp = sd.get(k_cp)
            if cp:
                cp_p = Path(cp) if Path(cp).is_file() else (ws / str(cp))
                if cp_p.is_file():
                    files.append(cp_p)
    del b_ld
    s3_t = G4._load_mod("_s3_touch", G4.AGY_STEP3)
    s3_t.build_site_and_kinase_maps()
    build_official_hgnc_to_enzyme_index(ws, ["ABL1"])

    for fp in files:
        p = Path(fp)
        if p.is_file():
            with p.open("rb") as fh:
                fh.read(16)


def compute_f0_from_rz(proj: Any, ds: Any, rz_mat: np.ndarray, axis33_valid_cols: np.ndarray, sc_idx_for_valid: np.ndarray) -> np.ndarray:
    """Compute exact FIT-frozen F0 baseline [N, 33101] from fit_z matrix [N, 19938]."""
    raw_dp, _, _ = C._predict_rna_proteins(WS, rz_mat.astype(np.float32), proj.rna_keys)
    vb = _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE")
    with np.load(vb / "rna_adapter/F_REFERENCE.npz", allow_pickle=False) as f_ref:
        missing = [k for k in ("F_mean", "F_beta", "site_parent_index") if k not in f_ref]
        if missing:
            raise KeyError(f"F_REFERENCE.npz missing required keys: {missing}")
        f_mean = np.asarray(f_ref["F_mean"], dtype=np.float32)
        f_beta = np.asarray(f_ref["F_beta"], dtype=np.float32)
        sp_idx = np.asarray(f_ref["site_parent_index"], dtype=np.int64)
    if len(f_mean) != len(ds.scored_site_keys):
        raise ValueError(
            f"F_REFERENCE.npz F_mean length ({len(f_mean)}) != ds.scored_site_keys ({len(ds.scored_site_keys)})"
        )
    return (f_mean[None, :] + f_beta[None, :] * raw_dp[:, sp_idx]).astype(np.float32)


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--phosphatases-only", action="store_true", help="Recalculate Table 4A from cached knockdown data")
    args = ap.parse_args()
    from task_block_paths import run_root
    args.out_dir = run_root(args.out_dir, WS, fresh=True)
    (args.out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "site_level").mkdir(parents=True, exist_ok=True)

    if args.phosphatases_only:
        replay_phosphatases(args.out_dir)
        return 0
    _pre_touch_all_inputs(WS, args.bundle)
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
        _b_sm, _ = load_frozen_v2_bundle(args.bundle, ds, torch.device("cpu"), ws=WS, require_production=True)
        del _b_sm
        (args.out_dir / "metrics.json").write_text(json.dumps({"smoke_ok": 1, "n_scored_sites": len(ds.scored_site_keys)}, indent=2) + "\n")
        print("[PREFLIGHT OK] All causal phosphorylation validation inputs traced cleanly.", flush=True)
        return 0

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    bundle, p22_seeds = load_frozen_v2_bundle(args.bundle, ds, dev, ws=WS, require_production=True)
    b_sha = hashlib.sha256(args.bundle.read_bytes()).hexdigest()
    assert b_sha.startswith(EXPECTED_SHA_PREFIX), f"Bundle SHA mismatch: {b_sha}"
    print(f"[{time.time()-t0:.1f}s] Loaded frozen bundle {b_sha[:8]} on {dev} (uncentered float32).", flush=True)

    acc_to_gene: Dict[str, str] = {}
    acc_to_seq: Dict[str, str] = {}
    uniprot_p = _resolve_uniprot_tsv(WS)
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            sq = str(row.get("Sequence", "")).strip()
            if acc:
                if gs and gs != "nan":
                    acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()
                if sq:
                    acc_to_seq[acc] = sq

    scored_keys = [str(k) for k in ds.scored_site_keys]
    scored_lookup = {k: i for i, k in enumerate(scored_keys)}

    # =========================================================================
    # SUB-TASK 1: 793 Blind CPTAC Tumors + Mouse Paired Tri-Omics (Direct Raw-Site Comparison)
    # =========================================================================
    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes_bl = json.loads((bl_root / "inputs/axes.json").read_text())
    bl_skeys = [str(k) for k in axes_bl["site_keys"]]
    assert bl_skeys == scored_keys, "axes.json site_keys must match ds.scored_site_keys 1:1!"
    bl_psym = [str(s).upper() if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]) for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)]
    bl_tier = np.asarray(axes_bl["tier"], dtype=str)
    bl_fit_obs = np.asarray(axes_bl["fit_observations"], dtype=np.int64)

    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    rprep = np.load(bl_root / "inputs/rna_preprocessing.npz", allow_pickle=True)
    val_rna_dlfc = (val_rna * rprep["scale"].astype(np.float32)[None, :]).astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
    val_f0 = np.load(bl_root / "eval/val_F.npy").astype(np.float32)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan)

    val_pri, val_dp, val_gids = build_cptac_split_priors_dp_gids(WS, ds, proj, val_rna, val_st)
    pred_val_full = M12.predict_ensemble_ablated(
        p22_seeds, ds, val_rna, val_pri, val_dp, val_f0, val_gids,
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
    )
    v2_val_Y = pred_val_full["Y"].astype(np.float32)

    ra = joblib.load(WS / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")["arrays"]
    val_prot_14k = np.asarray(ra["protein_values"][np.asarray(ra["validation_indices"])], dtype=np.float32)
    p_idx_map = {str(g).upper(): i for i, g in enumerate(ra["protein_names"][:ra["measured_protein_count"]])}
    g_idx_map = {str(g).upper(): i for i, g in enumerate(axes_bl["genes"])}

    val_ms_prot_33k = np.full_like(val_y, np.nan)
    val_mrna_33k = np.full_like(val_y, np.nan)
    for j, sym in enumerate(bl_psym):
        pi = p_idx_map.get(sym)
        if pi is not None:
            val_ms_prot_33k[:, j] = val_prot_14k[:, pi]
        gi = g_idx_map.get(sym)
        if gi is not None:
            val_mrna_33k[:, j] = val_rna_dlfc[:, gi]

    rng_neg = np.random.default_rng(20261130)
    perm_rows_793 = rng_neg.permutation(len(val_y))
    v2_val_Y_perm_samp = v2_val_Y[perm_rows_793]
    perm_cols_33k = rng_neg.permutation(v2_val_Y.shape[1])
    v2_val_Y_perm_site = v2_val_Y[:, perm_cols_33k]

    y_cache_793 = build_y_col_cache(val_y, min_obs=20)
    pr_v2, sr_v2, n_obs_793 = vectorized_col_pearson_spearman(val_y, v2_val_Y, min_obs=20, cached_y=y_cache_793)
    pr_prot, sr_prot, _ = vectorized_col_pearson_spearman(val_y, val_ms_prot_33k, min_obs=20)
    pr_mrna, sr_mrna, _ = vectorized_col_pearson_spearman(val_y, val_mrna_33k, min_obs=20)
    pr_f0, sr_f0, _ = vectorized_col_pearson_spearman(val_y, val_f0, min_obs=20, cached_y=y_cache_793)
    pr_neg_samp, sr_neg_samp, _ = vectorized_col_pearson_spearman(val_y, v2_val_Y_perm_samp, min_obs=20, cached_y=y_cache_793)
    pr_neg_site, sr_neg_site, _ = vectorized_col_pearson_spearman(val_y, v2_val_Y_perm_site, min_obs=20, cached_y=y_cache_793)

    y_samp_cache_793 = build_y_col_cache(val_y.T, min_obs=50)
    samp_pr_v2, samp_sr_v2, _ = vectorized_col_pearson_spearman(val_y.T, v2_val_Y.T, min_obs=50, cached_y=y_samp_cache_793)
    samp_pr_prot, samp_sr_prot, _ = vectorized_col_pearson_spearman(val_y.T, val_ms_prot_33k.T, min_obs=50)
    samp_pr_mrna, samp_sr_mrna, _ = vectorized_col_pearson_spearman(val_y.T, val_mrna_33k.T, min_obs=50)
    samp_pr_neg, samp_sr_neg, _ = vectorized_col_pearson_spearman(val_y.T, v2_val_Y_perm_samp.T, min_obs=50, cached_y=y_samp_cache_793)

    elig_793 = n_obs_793 >= 20
    with np.errstate(all="ignore"):
        y_var_793 = np.nanvar(val_y, axis=0, ddof=1)
    thr20_793 = float(np.nanpercentile(y_var_793[elig_793], 80.0))
    top20_mask_793 = elig_793 & np.isfinite(y_var_793) & (y_var_793 >= thr20_793)
    common_3way_793 = np.isfinite(pr_v2) & np.isfinite(pr_prot) & np.isfinite(pr_mrna)
    # Non-circular selection of parent-protein-decoupled sites strictly on DEV 475 (zero overlap with VAL 793)
    _dev_npz = np.load(_scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"), allow_pickle=True)
    _dev_ptm = np.where(_dev_npz["ptm_mask"].astype(bool) & np.isfinite(_dev_npz["ptm"]), _dev_npz["ptm"].astype(np.float32), np.nan)
    _ra_id_map = {str(x): i for i, x in enumerate(ra["ids"])}
    _dev_ridx = np.array([_ra_id_map[str(s)] for s in _dev_npz["sample_id"]], dtype=np.int64)
    _dev_prot_14k = np.asarray(ra["protein_values"][_dev_ridx], dtype=np.float32)
    _dev_ms_prot_33k = np.full_like(_dev_ptm, np.nan)
    for j, sym in enumerate(bl_psym):
        pi = p_idx_map.get(sym)
        if pi is not None:
            _dev_ms_prot_33k[:, j] = _dev_prot_14k[:, pi]
    _pr_prot_dev, _, _ = vectorized_col_pearson_spearman(_dev_ptm, _dev_ms_prot_33k, min_obs=20)
    prot_decoupled_793 = common_3way_793 & np.isfinite(_pr_prot_dev) & (np.abs(_pr_prot_dev) < 0.15)
    prot_coupled_pos_793 = common_3way_793 & np.isfinite(_pr_prot_dev) & (_pr_prot_dev >= 0.50)

    t1_rows: List[Dict[str, Any]] = []

    def add_t1_row(
        cohort_name: str, eval_mode: str, subset_name: str, n_samples: int,
        v_v2_p: np.ndarray, v_v2_s: np.ndarray,
        v_pr_p: np.ndarray, v_pr_s: np.ndarray,
        v_mr_p: np.ndarray, v_mr_s: np.ndarray,
        pos_ctrl_label: str, v_pos_p: np.ndarray, v_pos_s: np.ndarray,
        neg_ctrl_label: str, v_neg_p: np.ndarray, v_neg_s: np.ndarray,
    ) -> None:
        s_v2p, s_v2s = summarize_dist(v_v2_p, n_boot=200), summarize_dist(v_v2_s, n_boot=200)
        s_prp, s_prs = summarize_dist(v_pr_p, n_boot=200), summarize_dist(v_pr_s, n_boot=200)
        s_mrp, s_mrs = summarize_dist(v_mr_p, n_boot=200), summarize_dist(v_mr_s, n_boot=200)
        s_pop, s_pos = summarize_dist(v_pos_p, n_boot=200), summarize_dist(v_pos_s, n_boot=200)
        s_ngp, s_ngs = summarize_dist(v_neg_p, n_boot=200), summarize_dist(v_neg_s, n_boot=200)

        win_pct = np.nan
        if len(v_v2_p) == len(v_pr_p):
            ok_pair = np.isfinite(v_v2_p) & np.isfinite(v_pr_p)
            if int(ok_pair.sum()) >= 5:
                win_pct = round(100.0 * float((v_v2_p[ok_pair] > v_pr_p[ok_pair]).mean()), 2)

        t1_rows.append({
            "cohort": cohort_name,
            "eval_axis": eval_mode,
            "stratum": subset_name,
            "n_samples_or_conditions": n_samples,
            "n_units_v2": s_v2p["n_units"],
            "v2_Ytotal_pearson_median": s_v2p["median"],
            "v2_Ytotal_pearson_mean": s_v2p["mean"],
            "v2_Ytotal_pearson_iqr": f"[{s_v2p['q25']:.3f}, {s_v2p['q75']:.3f}]",
            "v2_Ytotal_spearman_median": s_v2s["median"],
            "n_units_ms_protein": s_prp["n_units"],
            "ms_parent_protein_pearson_median": s_prp["median"],
            "ms_parent_protein_pearson_mean": s_prp["mean"],
            "ms_parent_protein_spearman_median": s_prs["median"],
            "n_units_parent_mrna": s_mrp["n_units"],
            "parent_mrna_pearson_median": s_mrp["median"],
            "parent_mrna_pearson_mean": s_mrp["mean"],
            "parent_mrna_spearman_median": s_mrs["median"],
            "v2_vs_ms_protein_median_change": fmt_ab(s_prp["median"], s_v2p["median"]),
            "v2_vs_mrna_median_change": fmt_ab(s_mrp["median"], s_v2p["median"]),
            "v2_beats_ms_protein_pct": win_pct,
            "positive_control_name": pos_ctrl_label,
            "positive_control_pearson_median": s_pop["median"],
            "positive_control_spearman_median": s_pos["median"],
            "negative_control_name": neg_ctrl_label,
            "negative_control_pearson_median": s_ngp["median"],
            "negative_control_spearman_median": s_ngs["median"],
        })

    add_t1_row(
        "CPTAC_VAL_793_Blind_Tumors", "Per_Site (Across 793 Tumors)", "All_Evaluable_Sites_100pct", 793,
        pr_v2, sr_v2, pr_prot, sr_prot, pr_mrna, sr_mrna,
        "Stoichiometry-Coupled Anchor Sites (r_prot>=0.50)", pr_v2[prot_coupled_pos_793], sr_v2[prot_coupled_pos_793],
        "Sample-Permuted Y_total (793 Tumors Shuffled)", pr_neg_samp, sr_neg_samp,
    )
    add_t1_row(
        "CPTAC_VAL_793_Blind_Tumors", "Per_Site (Across 793 Tumors)", "Strict_3Way_Matched_Sites (v2 & MS_Prot & mRNA All Observed)", 793,
        pr_v2[common_3way_793], sr_v2[common_3way_793], pr_prot[common_3way_793], sr_prot[common_3way_793], pr_mrna[common_3way_793], sr_mrna[common_3way_793],
        "Top-20% Variable Sites (High-SNR Positive Benchmark)", pr_v2[top20_mask_793], sr_v2[top20_mask_793],
        "Sample-Permuted Y_total (3Way Sites)", pr_neg_samp[common_3way_793], sr_neg_samp[common_3way_793],
    )
    add_t1_row(
        "CPTAC_VAL_793_Blind_Tumors", "Per_Site (Across 793 Tumors)", "Natural_Protein_Decoupled_Sites (|r(RawPhospho, MS_Prot)| < 0.15, Selected_On_DEV_or_FIT_Evaluated_On_VAL793)", 793,
        pr_v2[prot_decoupled_793], sr_v2[prot_decoupled_793], pr_prot[prot_decoupled_793], sr_prot[prot_decoupled_793], pr_mrna[prot_decoupled_793], sr_mrna[prot_decoupled_793],
        "Stoichiometry-Coupled Anchor Sites (r_prot>=0.50)", pr_v2[prot_coupled_pos_793], sr_v2[prot_coupled_pos_793],
        "Sample-Permuted Y_total (Decoupled Sites)", pr_neg_samp[prot_decoupled_793], sr_neg_samp[prot_decoupled_793],
    )
    t20_sp_p, t20_sp_s, _ = vectorized_col_pearson_spearman(val_y[:, top20_mask_793].T, v2_val_Y[:, top20_mask_793].T, min_obs=30)
    add_t1_row(
        "CPTAC_VAL_793_Blind_Tumors", "Per_Sample (Across Sites Within Each Tumor)", "All_Evaluable_Sites_100pct", 793,
        samp_pr_v2, samp_sr_v2, samp_pr_prot, samp_sr_prot, samp_pr_mrna, samp_sr_mrna,
        "Top-20% Variable Sites Per-Sample", t20_sp_p, t20_sp_s,
        "Sample-Permuted Y_total Per-Sample", samp_pr_neg, samp_sr_neg,
    )

    # --- 1B. Mouse Paired Tri-Omics (Liver Insulin Stimulation & Kidney Injury APAP) ---
    man_v2 = pd.read_csv(WS / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv", sep="\t")
    in_by_cid = dict(zip(man_v2["cohort_id"].astype(str), man_v2["input_path"].astype(str)))
    c_js = json.loads((WS / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json").read_text())
    aliases_map = c_js["aliases"]
    hom_mgi = pd.read_csv(WS / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt", sep="\t", dtype=str)
    m2h: Dict[str, str] = {}
    for _, g in hom_mgi.groupby("DB Class Key"):
        mo, hu = g[g["NCBI Taxon ID"] == "10090"], g[g["NCBI Taxon ID"] == "9606"]
        if len(mo) == 1 and len(hu) == 1:
            ms, hs = str(mo.Symbol.iloc[0]).strip(), str(hu.Symbol.iloc[0]).strip().upper()
            m2h[ms] = hs
            m2h[ms.upper()] = hs

    def load_mouse_rna_33k(raw_p: Path, sids: np.ndarray) -> np.ndarray:
        df_e = pd.read_csv(raw_p, sep="\t", low_memory=False)
        cols = list(df_e.columns)
        sym_col = cols[1] if (len(cols) >= 3 and cols[1].lower() in ("gene_symbol", "symbol", "hgnc_symbol")) else cols[0]
        s_cols = [c for c in cols if c not in ("gene_id", sym_col)]
        syms = df_e[sym_col].fillna("").astype(str).to_numpy()
        X = df_e[s_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0)
        X = np.maximum(X, 0.0)
        csum = np.maximum(np.nansum(X, axis=0, keepdims=True), 1.0)
        L = np.log2(X / csum * 1e6 + 1.0).T
        sid_pos = {str(c): i for i, c in enumerate(s_cols)}
        L = L[[sid_pos.get(s.split("__dup")[0], i) for i, s in enumerate(sids)]]
        hg_to_rows: Dict[str, List[int]] = defaultdict(list)
        for gi, sym in enumerate(syms):
            hu = m2h.get(sym.strip(), m2h.get(sym.strip().upper(), ""))
            if hu:
                hg_to_rows[aliases_map.get(hu, hu)].append(gi)
        mrna_33k = np.full((len(sids), 33101), np.nan, dtype=np.float32)
        for j, psym in enumerate(bl_psym):
            rr = hg_to_rows.get(psym)
            if rr:
                mrna_33k[:, j] = L[:, rr[0]].astype(np.float32) if len(rr) == 1 else np.nanmedian(L[:, rr], axis=1).astype(np.float32)
        return mrna_33k

    ap_dir = WS / "01_data/03_results/atlas_v2/mouse/ANCHOR.APAP.Kidney"
    with h5py.File(ap_dir / "Y_total.h5", "r") as fy:
        ap_sids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]], dtype=str)
        ap_Y_all = fy["Y_total"][:].astype(np.float32)
    ap_raw_p = Path(in_by_cid["ANCHOR.APAP.Kidney"])
    ap_mrna_all = load_mouse_rna_33k(ap_raw_p, ap_sids)
    S8_APAP = ["WT_0h_1", "WT_0h_2", "WT_0h_3", "WT_0h_4", "WT_6h_1", "WT_6h_2", "WT_6h_3", "WT_6h_4"]
    ap_sid_idx = {s.split("__dup")[0]: i for i, s in enumerate(ap_sids)}
    ap_ord = [ap_sid_idx[s] for s in S8_APAP]
    ap_Y8 = ap_Y_all[ap_ord]
    ap_mrna8 = ap_mrna_all[ap_ord]

    ms_apap = pd.read_csv(WS / "01_data/mouse_zero_shot_20261129/MS_PARSED/APAP_KIDNEY_6H_MAPPED_MS.tsv", sep="\t")
    ms_ap_core = ms_apap[ms_apap["in_core_33101"]].copy()
    ap_truth8 = np.full((8, 33101), np.nan, dtype=np.float32)
    ap_prot8 = np.full((8, 33101), np.nan, dtype=np.float32)
    for _, r in ms_ap_core.iterrows():
        hi = int(r["human_index"])
        ph_v = np.array([float(r[f"ph_{s}"]) for s in S8_APAP], dtype=np.float32)
        net_v = np.array([float(r[f"net_{s}"]) for s in S8_APAP], dtype=np.float32)
        ap_truth8[:, hi] = ph_v
        ap_prot8[:, hi] = np.where(np.isfinite(net_v), ph_v - net_v, np.nan)

    ap_perm8 = ap_Y8[rng_neg.permutation(8)]
    ap_pr_v2, ap_sr_v2, _ = vectorized_col_pearson_spearman(ap_truth8, ap_Y8, min_obs=6)
    ap_pr_prot, ap_sr_prot, _ = vectorized_col_pearson_spearman(ap_truth8, ap_prot8, min_obs=6)
    ap_pr_mrna, ap_sr_mrna, _ = vectorized_col_pearson_spearman(ap_truth8, ap_mrna8, min_obs=6)
    ap_pr_neg, ap_sr_neg, _ = vectorized_col_pearson_spearman(ap_truth8, ap_perm8, min_obs=6)
    ap_prot_pos = np.isfinite(ap_pr_prot) & (ap_pr_prot >= 0.50)

    add_t1_row(
        "Mouse_Kidney_Injury_APAP_TriOmics (GSE295115+PXD063122+PXD063126)",
        "Per_Site (Across 8 Matched Mice)", "All_Quantified_Core_Sites (n=4,603)", 8,
        ap_pr_v2, ap_sr_v2, ap_pr_prot, ap_sr_prot, ap_pr_mrna, ap_sr_mrna,
        "MS-Protein-Coupled Sites (r_prot>=0.50)", ap_pr_prot[ap_prot_pos], ap_sr_prot[ap_prot_pos],
        "Mouse-Permuted Y_total (8 Mice Shuffled)", ap_pr_neg, ap_sr_neg,
    )
    ap_sp_v2, ap_ss_v2, _ = vectorized_col_pearson_spearman(ap_truth8.T, ap_Y8.T, min_obs=100)
    ap_sp_prot, ap_ss_prot, _ = vectorized_col_pearson_spearman(ap_truth8.T, ap_prot8.T, min_obs=100)
    ap_sp_mrna, ap_ss_mrna, _ = vectorized_col_pearson_spearman(ap_truth8.T, ap_mrna8.T, min_obs=100)
    ap_sp_neg, ap_ss_neg, _ = vectorized_col_pearson_spearman(ap_truth8.T, ap_Y8[:, rng_neg.permutation(33101)].T, min_obs=100)
    ap_rep_pr = []
    for i in range(8):
        j_rep = (i + 1) % 4 if i < 4 else 4 + ((i - 3) % 4)
        ok_r = np.isfinite(ap_truth8[i]) & np.isfinite(ap_truth8[j_rep])
        ap_rep_pr.append(float(stats.pearsonr(ap_truth8[i, ok_r], ap_truth8[j_rep, ok_r])[0]))
    ap_rep_arr = np.asarray(ap_rep_pr, dtype=np.float64)
    add_t1_row(
        "Mouse_Kidney_Injury_APAP_TriOmics (GSE295115+PXD063122+PXD063126)",
        "Per_Sample (Across 4,603 Sites Per Mouse)", "All_Quantified_Core_Sites", 8,
        ap_sp_v2, ap_ss_v2, ap_sp_prot, ap_ss_prot, ap_sp_mrna, ap_ss_mrna,
        "Biological Replicate MS Phosphoproteome Concordance", ap_rep_arr, ap_rep_arr,
        "Site-Permuted Y_total Per-Mouse", ap_sp_neg, ap_ss_neg,
    )

    ap_d_truth = np.nanmean(ap_truth8[4:], 0) - np.nanmean(ap_truth8[:4], 0)
    ap_d_v2 = np.nanmean(ap_Y8[4:], 0) - np.nanmean(ap_Y8[:4], 0)
    ap_d_prot = np.nanmean(ap_prot8[4:], 0) - np.nanmean(ap_prot8[:4], 0)
    ap_d_mrna = np.nanmean(ap_mrna8[4:], 0) - np.nanmean(ap_mrna8[:4], 0)
    ok_ap_fc = np.isfinite(ap_d_truth) & np.isfinite(ap_d_v2)
    c_ap_v2 = safe_corrs_and_dir(ap_d_v2[ok_ap_fc], ap_d_truth[ok_ap_fc])
    c_ap_pr = safe_corrs_and_dir(ap_d_prot[ok_ap_fc], ap_d_truth[ok_ap_fc])
    c_ap_mr = safe_corrs_and_dir(ap_d_mrna[ok_ap_fc], ap_d_truth[ok_ap_fc])
    c_ap_ng = safe_corrs_and_dir(ap_d_v2[ok_ap_fc][rng_neg.permutation(int(ok_ap_fc.sum()))], ap_d_truth[ok_ap_fc])
    add_t1_row(
        "Mouse_Kidney_Injury_APAP_TriOmics (6h vs 0h Perturbation Delta)",
        "Across_Sites_Delta_log2FC", "All_Quantified_Core_Sites (n=4,603)", 8,
        np.array([c_ap_v2["pearson_r"]]), np.array([c_ap_v2["spearman_rho"]]),
        np.array([c_ap_pr["pearson_r"]]), np.array([c_ap_pr["spearman_rho"]]),
        np.array([c_ap_mr["pearson_r"]]), np.array([c_ap_mr["spearman_rho"]]),
        "MS Parent Protein 6h vs 0h log2FC", np.array([c_ap_pr["pearson_r"]]), np.array([c_ap_pr["spearman_rho"]]),
        "Site-Shuffled Delta Y_total", np.array([c_ap_ng["pearson_r"]]), np.array([c_ap_ng["spearman_rho"]]),
    )

    ins_dir = WS / "01_data/03_results/atlas_v2/mouse/ANCHOR.Insulin.Liver"
    with h5py.File(ins_dir / "Y_total.h5", "r") as fy:
        ins_sids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]], dtype=str)
        ins_Y_all = fy["Y_total"][:].astype(np.float32)
    ins_raw_p = Path(in_by_cid["ANCHOR.Insulin.Liver"])
    ins_mrna_all = load_mouse_rna_33k(ins_raw_p, ins_sids)
    ins_st = pd.read_csv(ins_raw_p.parent / "samples.tsv", sep="\t").set_index("sample_id")
    t_map_ins = {1: 0, 2: 60, 3: 120, 4: 180, 5: 240}
    ins_grps = np.array([f"{ins_st.loc[s.split('__dup')[0], 'group']}_{t_map_ins[int(ins_st.loc[s.split('__dup')[0], 'time_index'])]}m" for s in ins_sids], dtype=str)

    cond10 = [f"{g}_{tm}m" for g in ("insulin", "pbs") for tm in (0, 60, 120, 180, 240)]
    ins_Y10 = np.stack([np.nanmean(ins_Y_all[ins_grps == c], axis=0) for c in cond10], axis=0)
    ins_mrna10 = np.stack([np.nanmean(ins_mrna_all[ins_grps == c], axis=0) for c in cond10], axis=0)

    ins_cached = np.load(PERM_OUT_ROOT / "cache/MOUSE_LIVER_INSULIN_10COND_MATS.npz")
    ins_truth10 = ins_cached["ins_truth10"].astype(np.float32)
    ins_prot10 = ins_cached["ins_prot10"].astype(np.float32)

    ins_perm10 = ins_Y10[rng_neg.permutation(10)]
    ins_pr_v2, ins_sr_v2, _ = vectorized_col_pearson_spearman(ins_truth10, ins_Y10, min_obs=6)
    ins_pr_prot, ins_sr_prot, _ = vectorized_col_pearson_spearman(ins_truth10, ins_prot10, min_obs=6)
    ins_pr_mrna, ins_sr_mrna, _ = vectorized_col_pearson_spearman(ins_truth10, ins_mrna10, min_obs=6)
    ins_pr_neg, ins_sr_neg, _ = vectorized_col_pearson_spearman(ins_truth10, ins_perm10, min_obs=6)
    ins_prot_pos = np.isfinite(ins_pr_prot) & (ins_pr_prot >= 0.50)

    add_t1_row(
        "Mouse_Liver_Insulin_TriOmics (GSE166336+PXD022728+PXD022823)",
        "Per_Site (Across 10 Insulin/PBS Timepoints)", "All_Quantified_Core_Sites (n=3,780)", 10,
        ins_pr_v2, ins_sr_v2, ins_pr_prot, ins_sr_prot, ins_pr_mrna, ins_sr_mrna,
        "MS-Protein-Coupled Sites (r_prot>=0.50)", ins_pr_prot[ins_prot_pos], ins_sr_prot[ins_prot_pos],
        "Timepoint-Permuted Y_total (10 Groups Shuffled)", ins_pr_neg, ins_sr_neg,
    )
    ins_sp_v2, ins_ss_v2, _ = vectorized_col_pearson_spearman(ins_truth10.T, ins_Y10.T, min_obs=100)
    ins_sp_prot, ins_ss_prot, _ = vectorized_col_pearson_spearman(ins_truth10.T, ins_prot10.T, min_obs=100)
    ins_sp_mrna, ins_ss_mrna, _ = vectorized_col_pearson_spearman(ins_truth10.T, ins_mrna10.T, min_obs=100)
    ins_sp_neg, ins_ss_neg, _ = vectorized_col_pearson_spearman(ins_truth10.T, ins_Y10[:, rng_neg.permutation(33101)].T, min_obs=100)
    add_t1_row(
        "Mouse_Liver_Insulin_TriOmics (GSE166336+PXD022728+PXD022823)",
        "Per_Condition (Across 3,780 Sites Per Timepoint)", "All_Quantified_Core_Sites", 10,
        ins_sp_v2, ins_ss_v2, ins_sp_prot, ins_ss_prot, ins_sp_mrna, ins_ss_mrna,
        "MS Parent Protein Per-Condition", ins_sp_prot, ins_ss_prot,
        "Site-Permuted Y_total Per-Condition", ins_sp_neg, ins_ss_neg,
    )
    ins_d_truth = np.nanmean(ins_truth10[1:5], 0) - np.nanmean(ins_truth10[6:10], 0)
    ins_d_v2 = np.nanmean(ins_Y10[1:5], 0) - np.nanmean(ins_Y10[6:10], 0)
    ins_d_prot = np.nanmean(ins_prot10[1:5], 0) - np.nanmean(ins_prot10[6:10], 0)
    ins_d_mrna = np.nanmean(ins_mrna10[1:5], 0) - np.nanmean(ins_mrna10[6:10], 0)
    ok_ins_fc = np.isfinite(ins_d_truth) & np.isfinite(ins_d_v2)
    c_in_v2 = safe_corrs_and_dir(ins_d_v2[ok_ins_fc], ins_d_truth[ok_ins_fc])
    c_in_pr = safe_corrs_and_dir(ins_d_prot[ok_ins_fc], ins_d_truth[ok_ins_fc])
    c_in_mr = safe_corrs_and_dir(ins_d_mrna[ok_ins_fc], ins_d_truth[ok_ins_fc])
    c_in_ng = safe_corrs_and_dir(ins_d_v2[ok_ins_fc][rng_neg.permutation(int(ok_ins_fc.sum()))], ins_d_truth[ok_ins_fc])
    add_t1_row(
        "Mouse_Liver_Insulin_TriOmics (60-240m Insulin vs PBS Delta)",
        "Across_Sites_Delta_log2FC", "All_Quantified_Core_Sites (n=3,780)", 10,
        np.array([c_in_v2["pearson_r"]]), np.array([c_in_v2["spearman_rho"]]),
        np.array([c_in_pr["pearson_r"]]), np.array([c_in_pr["spearman_rho"]]),
        np.array([c_in_mr["pearson_r"]]), np.array([c_in_mr["spearman_rho"]]),
        "MS Parent Protein Insulin vs PBS log2FC", np.array([c_in_pr["pearson_r"]]), np.array([c_in_pr["spearman_rho"]]),
        "Site-Shuffled Delta Y_total", np.array([c_in_ng["pearson_r"]]), np.array([c_in_ng["spearman_rho"]]),
    )

    mouse_site_rows = []
    for j in range(33101):
        if np.isfinite(ap_pr_v2[j]) or np.isfinite(ins_pr_v2[j]):
            mouse_site_rows.append({
                "site_index": j, "site_key": bl_skeys[j], "parent_gene": bl_psym[j],
                "apap_kidney_n_mice": int(np.isfinite(ap_truth8[:, j]).sum()),
                "apap_v2_Ytotal_r": r4(ap_pr_v2[j]), "apap_ms_protein_r": r4(ap_pr_prot[j]), "apap_mrna_r": r4(ap_pr_mrna[j]),
                "apap_neg_perm_r": r4(ap_pr_neg[j]),
                "insulin_liver_n_conds": int(np.isfinite(ins_truth10[:, j]).sum()),
                "insulin_v2_Ytotal_r": r4(ins_pr_v2[j]), "insulin_ms_protein_r": r4(ins_pr_prot[j]), "insulin_mrna_r": r4(ins_pr_mrna[j]),
                "insulin_neg_perm_r": r4(ins_pr_neg[j]),
            })
    pd.DataFrame(mouse_site_rows).to_csv(args.out_dir / "site_level/SITE_LEVEL_1B_MOUSE_TRIOMICS.tsv.gz", sep="\t", index=False, compression="gzip")
    pd.DataFrame(t1_rows).to_csv(args.out_dir / "tables/TABLE1_BLIND793_AND_MOUSE_TRIOMICS.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Sub-task 1 complete ({len(t1_rows)} summary rows).", flush=True)

    # =========================================================================
    # SUB-TASK 2 & SUB-TASK 3: Functional Stratification + UniRef50 Homology & Unseen Sites on VAL_793
    # =========================================================================
    ochoa_df = pd.read_csv(WS / "01_data/pathway_prior/raw/ochoa2020_phospho_functional_score/functional_score.tsv", sep="\t")
    ochoa_map = dict(zip(ochoa_df["key"].astype(str), pd.to_numeric(ochoa_df["functional_score"], errors="coerce")))
    ochoa_sc = np.array([ochoa_map.get(sk, np.nan) for sk in bl_skeys], dtype=np.float64)

    act_df = pd.read_csv(WS / "01_data/external_phosphoproteomics/olsen33_pxd068583/Table6_ActivationLoopSites.txt", sep="\t")
    act_c = act_df.dropna(subset=["T-loop-start", "T-loop-stop"]).drop_duplicates("Uniprot")
    tl_up = {str(r["Uniprot"]).split("-")[0]: (int(r["T-loop-start"]), int(r["T-loop-stop"])) for _, r in act_c.iterrows()}
    act_g = act_df.dropna(subset=["T-loop-start", "T-loop-stop"]).drop_duplicates("Gene")
    tl_gn = {str(r["Gene"]).upper(): (int(r["T-loop-start"]), int(r["T-loop-stop"])) for _, r in act_g.iterrows()}
    act_df["pos_int"] = pd.to_numeric(act_df["AA p-site"], errors="coerce").fillna(-1).astype(int)
    exact_act_up = set(zip(act_df["Uniprot"].astype(str).str.split("-").str[0], act_df["pos_int"]))
    exact_act_gn = set(zip(act_df["Gene"].astype(str).str.upper(), act_df["pos_int"]))
    kin_genes_act = set(tl_gn.keys()) | set(act_df["Gene"].dropna().astype(str).str.upper())

    is_act_exact = np.zeros(33101, dtype=bool)
    is_act_tloop = np.zeros(33101, dtype=bool)
    is_kinase_parent = np.zeros(33101, dtype=bool)
    for j, (sk, sym) in enumerate(zip(bl_skeys, bl_psym)):
        up_b = sk.split(":", 1)[0].split("-")[0]
        rp = sk.split(":", 1)[1]
        positions = [int(x) for x in re.findall(r"\d+", rp)]
        if sym in kin_genes_act or up_b in tl_up:
            is_kinase_parent[j] = True
        if any(((up_b, p) in exact_act_up) or ((sym, p) in exact_act_gn) for p in positions):
            is_act_exact[j] = True
        if any((up_b in tl_up and tl_up[up_b][0] <= p <= tl_up[up_b][1]) or (sym in tl_gn and tl_gn[sym][0] <= p <= tl_gn[sym][1]) for p in positions):
            is_act_tloop[j] = True

    op_ac = pd.read_csv(WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    curated_reg_sites = np.zeros(33101, dtype=bool)
    sym_pos_lookup: Dict[str, List[int]] = defaultdict(list)
    for j, (sk, sym) in enumerate(zip(bl_skeys, bl_psym)):
        for tok in sk.split(":", 1)[1].split("_"):
            sym_pos_lookup[f"{sym}:{tok}"].append(j)
    for _, r in op_ac[(op_ac["sources"].fillna("").astype(str).str.count(";") + 1) >= 3].iterrows():
        sg = str(r["substrate_genesymbol"]).strip().upper()
        rt = str(r["residue_type"]).strip().upper()
        ro = str(r["residue_offset"]).strip()
        if rt and ro.isdigit():
            for jj in sym_pos_lookup.get(f"{sg}:{rt[0]}{ro}", []):
                curated_reg_sites[jj] = True

    hom_df = pd.read_csv(PERM_OUT_ROOT / "cache/VAL793_6558_PARENTS_BLAST_HOMOLOGY.tsv", sep="\t")
    hom_ex_map = dict(zip(hom_df["parent_uniprot"].astype(str), hom_df["max_ident_excl_self_pct"].astype(float)))
    hom_in_map = dict(zip(hom_df["parent_uniprot"].astype(str), hom_df["max_ident_incl_self_pct"].astype(float)))
    hom_s0p_map = dict(zip(hom_df["parent_uniprot"].astype(str), hom_df["in_fit_s0_parents"].astype(bool)))

    site_id_ex = np.array([hom_ex_map.get(sk.split(":")[0], 0.0) for sk in bl_skeys], dtype=np.float64)
    site_id_in = np.array([hom_in_map.get(sk.split(":")[0], 0.0) for sk in bl_skeys], dtype=np.float64)
    site_in_s0p = np.array([hom_s0p_map.get(sk.split(":")[0], False) for sk in bl_skeys], dtype=bool)

    def summarize_stratum_row(task_tag: str, group_type: str, stratum_lbl: str, mask: np.ndarray, ref_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
        m = mask & np.isfinite(pr_v2)
        sv2p, sv2s = summarize_dist(pr_v2[m], n_boot=200), summarize_dist(sr_v2[m], n_boot=200)
        sprp, sprs = summarize_dist(pr_prot[m], n_boot=200), summarize_dist(sr_prot[m], n_boot=200)
        smrp, smrs = summarize_dist(pr_mrna[m], n_boot=200), summarize_dist(sr_mrna[m], n_boot=200)
        sngp, sngs = summarize_dist(pr_neg_samp[m], n_boot=200), summarize_dist(sr_neg_samp[m], n_boot=200)
        ok_both = m & np.isfinite(pr_prot)
        gain_med = round(float(np.median(pr_v2[ok_both] - pr_prot[ok_both])), 4) if int(ok_both.sum()) >= 5 else np.nan
        gain_mean = round(float(np.mean(pr_v2[ok_both] - pr_prot[ok_both])), 4) if int(ok_both.sum()) >= 5 else np.nan
        mwu_p = np.nan
        ab_str = ""
        if ref_mask is not None:
            mr = ref_mask & np.isfinite(pr_v2)
            if int(m.sum()) >= 5 and int(mr.sum()) >= 5:
                mwu_p = float(stats.mannwhitneyu(pr_v2[m], pr_v2[mr], alternative="two-sided").pvalue)
                ab_str = fmt_ab(float(np.median(pr_v2[mr])), sv2p["median"])
        return {
            "subtask": task_tag,
            "stratification_axis": group_type,
            "stratum": stratum_lbl,
            "n_evaluable_sites": sv2p["n_units"],
            "v2_Ytotal_pearson_median": sv2p["median"],
            "v2_Ytotal_pearson_mean": sv2p["mean"],
            "v2_Ytotal_pearson_iqr": f"[{sv2p['q25']:.3f}, {sv2p['q75']:.3f}]",
            "v2_Ytotal_spearman_median": sv2s["median"],
            "ms_parent_protein_pearson_median": sprp["median"],
            "ms_parent_protein_pearson_mean": sprp["mean"],
            "parent_mrna_pearson_median": smrp["median"],
            "paired_gain_v2_minus_ms_protein_median": gain_med,
            "paired_gain_v2_minus_ms_protein_mean": gain_mean,
            "transition_A_to_B": ab_str,
            "mannwhitney_two_sided_p": mwu_p,
            "negative_ctrl_sample_permuted_pearson_median": sngp["median"],
            "negative_ctrl_sample_permuted_spearman_median": sngs["median"],
        }

    m_oc_lo = np.isfinite(ochoa_sc) & (ochoa_sc < 0.2)
    m_oc_md = np.isfinite(ochoa_sc) & (ochoa_sc >= 0.2) & (ochoa_sc <= 0.5)
    m_oc_hi = np.isfinite(ochoa_sc) & (ochoa_sc > 0.5)
    m_non_act_all = ~is_act_exact
    m_non_act_same_kin = is_kinase_parent & (~is_act_exact) & (~is_act_tloop)

    t2_rows = [
        summarize_stratum_row("Subtask2_Functional", "Ochoa_Functional_Score", "Low_Function (< 0.2)", m_oc_lo),
        summarize_stratum_row("Subtask2_Functional", "Ochoa_Functional_Score", "Intermediate_Function (0.2 - 0.5)", m_oc_md, ref_mask=m_oc_lo),
        summarize_stratum_row("Subtask2_Functional", "Ochoa_Functional_Score", "High_Function (> 0.5)", m_oc_hi, ref_mask=m_oc_lo),
        summarize_stratum_row("Subtask2_Functional", "Kinase_Catalytic_Activation_Loop", "All_Non_Activation_Loop_Sites", m_non_act_all),
        summarize_stratum_row("Subtask2_Functional", "Kinase_Catalytic_Activation_Loop", "Same_Kinase_Non_Activation_Loop_Sites", m_non_act_same_kin),
        summarize_stratum_row("Subtask2_Functional", "Kinase_Catalytic_Activation_Loop", "Kinase_Activation_Loop_Exact (Olsen Table 6)", is_act_exact, ref_mask=m_non_act_same_kin),
        summarize_stratum_row("Subtask2_Functional", "Kinase_Catalytic_Activation_Loop", "Kinase_T_Loop_Interval (DFG..APE)", is_act_tloop, ref_mask=m_non_act_same_kin),
        summarize_stratum_row("Subtask2_Functional", "Positive_Control_Same_Metric", "OmniPath_MultiResource_Regulatory_Sites (n_res >= 3)", curated_reg_sites, ref_mask=~curated_reg_sites),
        summarize_stratum_row("Subtask2_Functional", "Negative_Control_Same_Metric", "Cross_Protein_Site_Shuffled_Ytotal (All Sites)", np.ones(33101, dtype=bool)),
    ]
    s_cp_p, s_cp_s = summarize_dist(pr_neg_site, n_boot=200), summarize_dist(sr_neg_site, n_boot=200)
    t2_rows[-1]["v2_Ytotal_pearson_median"] = s_cp_p["median"]
    t2_rows[-1]["v2_Ytotal_pearson_mean"] = s_cp_p["mean"]
    t2_rows[-1]["v2_Ytotal_pearson_iqr"] = f"[{s_cp_p['q25']:.3f}, {s_cp_p['q75']:.3f}]"
    t2_rows[-1]["v2_Ytotal_spearman_median"] = s_cp_s["median"]
    t2_rows[-1]["paired_gain_v2_minus_ms_protein_median"] = round(s_cp_p["median"] - summarize_dist(pr_prot, n_boot=100)["median"], 4)
    t2_rows[-1]["paired_gain_v2_minus_ms_protein_mean"] = round(s_cp_p["mean"] - summarize_dist(pr_prot, n_boot=100)["mean"], 4)
    pd.DataFrame(t2_rows).to_csv(args.out_dir / "tables/TABLE2_FUNCTIONAL_SITE_STRATIFICATION.tsv", sep="\t", index=False)

    m_hom_gt50_ex = site_id_ex > 50.0
    m_hom_30_50_ex = (site_id_ex >= 30.0) & (site_id_ex <= 50.0)
    m_hom_lt30_ex = site_id_ex < 30.0

    zero_s0_par = ~site_in_s0p
    m_zs0_gt50 = zero_s0_par & (site_id_in > 50.0)
    m_zs0_30_50 = zero_s0_par & (site_id_in >= 30.0) & (site_id_in <= 50.0)
    m_zs0_lt30 = zero_s0_par & (site_id_in < 30.0)

    unseen_all = (bl_tier == "S1") | (bl_tier == "S2")
    s0_seen = bl_tier == "S0"
    pos_hi_cov_s0 = s0_seen & (bl_fit_obs >= 500)

    t3_rows = [
        summarize_stratum_row("Subtask3_Homology_Unseen", "All_Sites_Closest_Training_Homolog (Excl_Self)", "Homology > 50% (Close Paralog in Training)", m_hom_gt50_ex),
        summarize_stratum_row("Subtask3_Homology_Unseen", "All_Sites_Closest_Training_Homolog (Excl_Self)", "Homology 30-50% (Distant Superfamily)", m_hom_30_50_ex, ref_mask=m_hom_gt50_ex),
        summarize_stratum_row("Subtask3_Homology_Unseen", "All_Sites_Closest_Training_Homolog (Excl_Self)", "Homology < 30% (UniRef50/30 Non-Homologous)", m_hom_lt30_ex, ref_mask=m_hom_gt50_ex),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Unseen_Parent_Proteins_Zero_S0_Sites (n=296 Parents)", "Unseen_Parent Homology > 50%", m_zs0_gt50),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Unseen_Parent_Proteins_Zero_S0_Sites (n=296 Parents)", "Unseen_Parent Homology 30-50%", m_zs0_30_50, ref_mask=m_zs0_gt50),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Unseen_Parent_Proteins_Zero_S0_Sites (n=296 Parents)", "Unseen_Parent Homology < 30% (Strict Cold-Start)", m_zs0_lt30, ref_mask=m_zs0_gt50),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Site_Training_Exposure", "Seen_Sites_in_Training (S0)", s0_seen),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Site_Training_Exposure", "All_Unseen_Sites_in_Training (S1 + S2)", unseen_all, ref_mask=s0_seen),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Site_Training_Exposure", "Unseen_Sites_on_Seen_Parents (S1)", bl_tier == "S1", ref_mask=s0_seen),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Site_Training_Exposure", "Unseen_Sites_on_Unseen_Parents (S2)", bl_tier == "S2", ref_mask=s0_seen),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Unseen_Sites_by_Homology (S1+S2, Excl_Self)", "Unseen_Sites & Homology > 50%", unseen_all & m_hom_gt50_ex),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Unseen_Sites_by_Homology (S1+S2, Excl_Self)", "Unseen_Sites & Homology 30-50%", unseen_all & m_hom_30_50_ex, ref_mask=unseen_all & m_hom_gt50_ex),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Unseen_Sites_by_Homology (S1+S2, Excl_Self)", "Unseen_Sites & Homology < 30%", unseen_all & m_hom_lt30_ex, ref_mask=unseen_all & m_hom_gt50_ex),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Positive_Control_Same_Metric", "High_Coverage_Seen_S0_Sites (fit_obs >= 500)", pos_hi_cov_s0),
        summarize_stratum_row("Subtask3_Homology_Unseen", "Negative_Control_Same_Metric", "Cross_Protein_Site_Shuffled_Ytotal (Unseen S1+S2)", unseen_all),
    ]
    s_cpu_p, s_cpu_s = summarize_dist(pr_neg_site[unseen_all], n_boot=200), summarize_dist(sr_neg_site[unseen_all], n_boot=200)
    t3_rows[-1]["v2_Ytotal_pearson_median"] = s_cpu_p["median"]
    t3_rows[-1]["v2_Ytotal_pearson_mean"] = s_cpu_p["mean"]
    t3_rows[-1]["v2_Ytotal_pearson_iqr"] = f"[{s_cpu_p['q25']:.3f}, {s_cpu_p['q75']:.3f}]"
    t3_rows[-1]["v2_Ytotal_spearman_median"] = s_cpu_s["median"]
    pd.DataFrame(t3_rows).to_csv(args.out_dir / "tables/TABLE3_HOMOLOGY_AND_UNSEEN_SITES.tsv", sep="\t", index=False)

    df_site_val = pd.DataFrame({
        "site_index": np.arange(33101, dtype=np.int32),
        "site_key": bl_skeys,
        "parent_uniprot": [sk.split(":")[0] for sk in bl_skeys],
        "parent_gene": bl_psym,
        "training_tier": bl_tier,
        "is_unseen_site": unseen_all,
        "in_fit_s0_parent": site_in_s0p,
        "max_homolog_ident_excl_self_pct": np.round(site_id_ex, 2),
        "uniref_bin_excl_self": ["<30%" if x < 30 else ("30-50%" if x <= 50 else ">50%") for x in site_id_ex],
        "max_homolog_ident_incl_self_pct": np.round(site_id_in, 2),
        "ochoa_functional_score": np.round(ochoa_sc, 4),
        "ochoa_bin": ["<0.2" if (np.isfinite(x) and x < 0.2) else (">0.5" if (np.isfinite(x) and x > 0.5) else ("0.2-0.5" if np.isfinite(x) else "unannotated")) for x in ochoa_sc],
        "is_kinase_activation_loop_exact": is_act_exact,
        "is_kinase_tloop_interval": is_act_tloop,
        "n_val793_tumors_observed": n_obs_793,
        "v2_Ytotal_pearson_r": np.round(pr_v2, 5),
        "v2_Ytotal_spearman_rho": np.round(sr_v2, 5),
        "ms_parent_protein_pearson_r": np.round(pr_prot, 5),
        "ms_parent_protein_spearman_rho": np.round(sr_prot, 5),
        "parent_mrna_pearson_r": np.round(pr_mrna, 5),
        "parent_mrna_spearman_rho": np.round(sr_mrna, 5),
        "f0_baseline_pearson_r": np.round(pr_f0, 5),
        "neg_ctrl_sample_permuted_pearson_r": np.round(pr_neg_samp, 5),
    })
    df_site_val.to_csv(args.out_dir / "site_level/SITE_LEVEL_1_2_3_VAL793_ALL33101.tsv.gz", sep="\t", index=False, compression="gzip")
    print(f"[{time.time()-t0:.1f}s] Sub-tasks 2 & 3 complete (saved 33,101-site audit table).", flush=True)

    # =========================================================================
    # SUB-TASK 4: Replogle 189 Protein Phosphatase Knockdown Bidirectional Test + decryptM SHP099
    # =========================================================================
    t4a_rows, ptpn11_kd_zD, emap_df = phosphatase_table(
        args.out_dir, bl_psym, sym_pos_lookup, op_ac
    )

    # 4B: decryptM PXD037285 SHP099 vs Direct EGFRi Positive Control
    shp_curves = pd.read_csv(WS / "01_data/phospho_perturbation/raw/PXD037285/shp099/SHP099_Inhibitor/Phosphoproteome/curves.txt", sep="\t", low_memory=False)
    egfr_curves = pd.read_csv(WS / "01_data/phospho_perturbation/raw/PXD037285/extracted/3_EGFR_Inhibitors_Curves/3_EGFR_Inhibitors/Phosphoproteome/curves.txt", sep="\t", low_memory=False)

    def extract_pxd037285_sites(cdf: pd.DataFrame, exp_filter: str, hi_ch_col: str) -> pd.DataFrame:
        sub = cdf[cdf["Experiment"].astype(str).str.contains(exp_filter, case=False, na=False)].copy()
        recs = []
        for _, r in sub.iterrows():
            skeys = _parse_decryptm_modified_peptide_sites(str(r.get("Modified sequence", "")), str(r.get("Sequence", "")), str(r.get("Leading proteins", "")), acc_to_seq)
            if not skeys:
                continue
            rv = pd.to_numeric(r.get(hi_ch_col, np.nan), errors="coerce")
            lfc = float(np.log2(rv)) if (pd.notna(rv) and rv > 0.02) else np.nan
            eff = pd.to_numeric(r.get("Curve effect size", np.nan), errors="coerce")
            pec = pd.to_numeric(r.get("pEC50", np.nan), errors="coerce")
            reg = str(r.get("Regulation", "none")).strip().lower()
            for sk in skeys:
                acc = sk.split(":")[0]
                gn = acc_to_gene.get(acc, str(r.get("Gene names", "")).split(";")[0].strip().upper())
                recs.append({
                    "site_key": sk, "gene": gn, "residue": sk.split(":")[1],
                    "log2FC_high_dose": lfc, "curve_effect": float(eff) if pd.notna(eff) else np.nan,
                    "pEC50": float(pec) if pd.notna(pec) else np.nan,
                    "is_down": 1 if reg == "down" else 0, "is_up": 1 if reg == "up" else 0,
                })
        df_r = pd.DataFrame(recs)
        if df_r.empty:
            return df_r
        return df_r.groupby(["site_key", "gene", "residue"], as_index=False).agg(
            log2FC_high_dose=("log2FC_high_dose", "mean"),
            curve_effect=("curve_effect", "mean"),
            pEC50=("pEC50", "mean"),
            down_frac=("is_down", "max"),
            up_frac=("is_up", "max"),
        )

    shp_rat_cols = [f"TMT Channel Ratio {k}" for k in range(1, 12) if f"TMT Channel Ratio {k}" in shp_curves.columns]
    shp_meds = shp_curves[shp_rat_cols].apply(pd.to_numeric, errors="coerce").median()
    shp_dmso_idx = int(np.argmin(np.abs(shp_meds.to_numpy() - 1.0)))
    shp_10uM_col = shp_rat_cols[2] if shp_dmso_idx >= 8 else shp_rat_cols[-3]

    egf_rat_cols = [f"TMT Channel Ratio {k}" for k in range(1, 12) if f"TMT Channel Ratio {k}" in egfr_curves.columns]
    egf_meds = egfr_curves[egf_rat_cols].apply(pd.to_numeric, errors="coerce").median()
    egf_dmso_idx = int(np.argmin(np.abs(egf_meds.to_numpy() - 1.0)))
    egf_hi_col = egf_rat_cols[-1] if egf_dmso_idx == 0 else egf_rat_cols[0]

    df_shp = extract_pxd037285_sites(shp_curves, "SHP099", shp_10uM_col)
    df_gef = extract_pxd037285_sites(egfr_curves, "Gefitinib", egf_hi_col)
    df_afa = extract_pxd037285_sites(egfr_curves, "Afatinib", egf_hi_col)

    enz_names_422 = list(bundle["enzyme_names_422"])
    sig_graph = bundle.get("signor_graph")

    def pred_v2_drug_33k(drug_nm: str, target_fallback: Any) -> np.ndarray:
        kv, _ = encode_universal_signor_drug_vector(drug_nm, enz_names_422, sig_graph) if sig_graph is not None else (np.zeros(422, dtype=np.float32), "")
        if float(kv.sum()) == 0:
            e_map = build_official_hgnc_to_enzyme_index(WS, enz_names_422)
            fb_list = [target_fallback] if isinstance(target_fallback, str) else list(target_fallback)
            for fb_t in fb_list:
                if fb_t in e_map:
                    kv[e_map[fb_t]] = 1.0
        kv_t = torch.from_numpy(kv[None, :]).float()
        ld_t = torch.tensor([[(math.log10(3000.0) - 2.0) / 1.5]], dtype=torch.float32)
        lt_t = torch.tensor([[0.0]], dtype=torch.float32)
        outs = []
        for ps in p22_seeds:
            dh = ps["drug_head"]
            dv = next(dh.parameters()).device
            d_fw, _ = dh(torch.zeros((1, 64), device=dv), torch.zeros((1, 256), device=dv), kv_t.to(dv), ld_t.to(dv), ps["base_sb"]["static_sc"], log_time=lt_t.to(dv), has_post_rna=torch.zeros((1, 1), device=dv))
            outs.append(d_fw.detach().cpu().numpy()[0])
        return np.mean(outs, axis=0)

    v2_shp_33k = pred_v2_drug_33k("SHP099", "PTPN11")
    v2_gef_33k = pred_v2_drug_33k("Gefitinib", "EGFR")
    v2_afa_33k = pred_v2_drug_33k("Afatinib", ("EGFR", "ERBB2", "ERBB4"))
    assert v2_afa_33k is not v2_gef_33k, "Afatinib must use its own prediction vector, not Gefitinib's"

    erk_act_keys = {("MAPK1", "T185"), ("MAPK1", "Y187"), ("MAPK3", "T202"), ("MAPK3", "Y204")}
    downstream_erk_genes = {"MAPK1", "MAPK3", "RPS6KA1", "RPS6KA3", "GAB1", "RAF1", "BRAF", "ETS1", "ERF"}

    shp_site_audit = []
    for drug_lbl, df_d, v2_d in [("SHP099_KYSE520_60min (PTPN11i)", df_shp, v2_shp_33k), ("Gefitinib_A431_30min (Positive_Ctrl_EGFRi)", df_gef, v2_gef_33k), ("Afatinib_A431_30min (Positive_Ctrl_PanERBBi)", df_afa, v2_afa_33k)]:
        for _, r in df_d.iterrows():
            gn, res, sk = str(r["gene"]), str(r["residue"]), str(r["site_key"])
            cat = "Other_NonRTK_Housekeeping (Neg_Ctrl)"
            if gn == "EGFR" and res.startswith("Y"):
                cat = "EGFR_Autophosphorylation_pTyr"
            elif (gn, res) in erk_act_keys:
                cat = "MAPK1_3_Activation_Loop (ERK1/2_TEY)"
            elif gn in downstream_erk_genes:
                cat = "MAPK_Cascade_Downstream_Sites"
            sc_i = scored_lookup.get(sk, -1)
            shp_site_audit.append({
                "experiment": drug_lbl,
                "pathway_compartment": cat,
                "gene": gn, "residue": res, "site_key": sk,
                "measured_ms_log2FC_10uM": r4(r["log2FC_high_dose"]),
                "measured_curve_effect": r4(r["curve_effect"]),
                "measured_pEC50": r4(r["pEC50"]),
                "measured_regulated_down": int(r["down_frac"]),
                "v2_pred_drug_delta": r4(float(v2_d[sc_i])) if sc_i >= 0 else np.nan,
                "v2_PTPN11_CRISPRi_z_Dshared": r4(float(ptpn11_kd_zD[sc_i])) if sc_i >= 0 else np.nan,
            })
    df_shp_audit = pd.DataFrame(shp_site_audit)
    df_shp_audit[df_shp_audit["pathway_compartment"] != "Other_NonRTK_Housekeeping (Neg_Ctrl)"].to_csv(
        args.out_dir / "site_level/SITE_LEVEL_4B_DECRYPTM_SHP099_VS_EGFRI.tsv", sep="\t", index=False
    )

    t4b_rows = []
    for exp_lbl in df_shp_audit["experiment"].unique():
        sub_e = df_shp_audit[df_shp_audit["experiment"] == exp_lbl]
        for cat_lbl in ["MAPK1_3_Activation_Loop (ERK1/2_TEY)", "EGFR_Autophosphorylation_pTyr", "MAPK_Cascade_Downstream_Sites", "Other_NonRTK_Housekeeping (Neg_Ctrl)"]:
            sc = sub_e[sub_e["pathway_compartment"] == cat_lbl]
            if len(sc) == 0:
                continue
            t4b_rows.append({
                "experiment": exp_lbl,
                "site_group": cat_lbl,
                "n_quantified_sites": len(sc),
                "n_regulated_down_curves": int(sc["measured_regulated_down"].sum()),
                "downregulated_pct": round(100.0 * float(sc["measured_regulated_down"].mean()), 2),
                "mean_ms_log2FC": r4(float(sc["measured_ms_log2FC_10uM"].mean())),
                "median_ms_log2FC": r4(float(sc["measured_ms_log2FC_10uM"].median())),
                "mean_pEC50_down_sites": r4(float(sc.loc[sc["measured_regulated_down"] == 1, "measured_pEC50"].mean())) if (sc["measured_regulated_down"] == 1).any() else np.nan,
                "mean_v2_pred_drug_delta": r4(float(sc["v2_pred_drug_delta"].dropna().mean())) if sc["v2_pred_drug_delta"].notna().any() else np.nan,
                "mean_v2_PTPN11_CRISPRi_z": r4(float(sc["v2_PTPN11_CRISPRi_z_Dshared"].dropna().mean())) if sc["v2_PTPN11_CRISPRi_z_Dshared"].notna().any() else np.nan,
            })
    pd.DataFrame(t4b_rows).to_csv(args.out_dir / "tables/TABLE4B_DECRYPTM_SHP099_MAPK_VS_EGFR.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Sub-task 4 complete (189 phosphatases + SHP099).", flush=True)

    # =========================================================================
    # SUB-TASK 5: Masking CollecTRI & PROGENy TF Target Genes at Inference
    # =========================================================================
    vocab_arr = np.asarray(proj.vocab, dtype=str)
    vocab_lookup = {str(g).strip().upper(): i for i, g in enumerate(vocab_arr)}
    enz_hgnc_set = {str(x).strip().upper() for x in emap_df["hgnc_symbol"]}

    ctri_df = pd.read_csv(WS / "experiments/bulk/scp2000_program_residual_20261021/intermediates/collectri_source.csv.gz")
    prog_df = pd.read_csv(WS / "01_data/02_processed/pathway_references_20261129/progeny_human_full.tsv", sep="\t")

    ctri_targets = {str(g).strip().upper() for g in ctri_df["target"].dropna()}
    prog_top100 = {str(g).strip().upper() for g in prog_df.sort_values("padj").groupby("source").head(100)["target"].dropna()}
    prog_top500 = {str(g).strip().upper() for g in prog_df.sort_values("padj").groupby("source").head(500)["target"].dropna()}
    union_tf_targets = ctri_targets | prog_top100
    union_tf_wide = ctri_targets | prog_top500

    def genes_to_vocab_mask(gset: Set[str], preserve_422_enzymes: bool = False) -> np.ndarray:
        m = np.zeros(len(vocab_arr), dtype=bool)
        for g in gset:
            gu = proj.aliases.get(g, g)
            if preserve_422_enzymes and gu in enz_hgnc_set:
                continue
            j = vocab_lookup.get(gu)
            if j is not None:
                m[j] = True
        return m

    mask_none = np.zeros(len(vocab_arr), dtype=bool)
    mask_prog100 = genes_to_vocab_mask(prog_top100, preserve_422_enzymes=False)
    mask_prog500 = genes_to_vocab_mask(prog_top500, preserve_422_enzymes=False)
    mask_ctri_all = genes_to_vocab_mask(ctri_targets, preserve_422_enzymes=False)
    mask_union_keep_enz = genes_to_vocab_mask(union_tf_targets, preserve_422_enzymes=True)
    mask_union_all = genes_to_vocab_mask(union_tf_targets, preserve_422_enzymes=False)
    mask_union_wide = genes_to_vocab_mask(union_tf_wide, preserve_422_enzymes=False)

    non_tf_cols = np.flatnonzero(~mask_union_all)
    rng_m5 = np.random.default_rng(20261130)
    mask_pos_rand_nontf = np.zeros(len(vocab_arr), dtype=bool)
    mask_pos_rand_nontf[rng_m5.choice(non_tf_cols, size=min(int(mask_prog500.sum()), len(non_tf_cols)), replace=False)] = True
    perm_vocab_cols = rng_m5.permutation(len(vocab_arr))

    mask_specs = [
        ("0_Unmasked_Full_Model (Baseline A)", mask_none, "none"),
        ("1_Mask_PROGENy_Top100_Per_Pathway", mask_prog100, "zero_mean"),
        ("2_Mask_PROGENy_Top500_Per_Pathway", mask_prog500, "zero_mean"),
        ("3_Mask_CollecTRI_All_TF_Targets", mask_ctri_all, "zero_mean"),
        ("4_Mask_CollecTRI_plus_PROGENy_Top100 (Keep_422_Enzyme_Self_mRNA)", mask_union_keep_enz, "zero_mean"),
        ("5_Mask_CollecTRI_plus_PROGENy_Top100_ALL (Strict B)", mask_union_all, "zero_mean"),
        ("6_Mask_CollecTRI_plus_PROGENy_Top500_ALL (Extreme Union)", mask_union_wide, "zero_mean"),
        ("Positive_Ctrl_Random_NonTF_Genes_Masked", mask_pos_rand_nontf, "zero_mean"),
        ("Negative_Ctrl_Gene_Identity_Permuted", mask_none, "perm"),
        ("PPCA_Coexpression_Recovery_Control", mask_union_all, "ppca_control"),
    ]

    s3_mod = G4._load_mod("_s3_m5", G4.AGY_STEP3)
    s4b_mod = G4._load_mod("_s4b_m5", G4.AGY_STEP4B)
    s4d_mod = G4._load_mod("_s4d_m5", G4.AGY_STEP4D)
    maps3 = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps3["site_keys"][:33101], dtype=str)
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)

    kins_tb = sorted([k for k, v in maps3["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_to_col33 = {k: np.asarray([c for c in maps3["kin_edges"][k] if c < 33101], dtype=np.int32) for k in kins_tb}
    kin_idx_tb = {k: j for j, k in enumerate(kins_tb)}
    enz_idx_map = build_official_hgnc_to_enzyme_index(WS, enz_names_422)

    cur85 = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    idx_df = pd.read_csv(s4d_mod.INDEX_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))

    geo_inputs: Dict[str, Dict[str, Any]] = {}
    for cohort in cur85["cohort"].astype(str).unique():
        rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort}.h5"
        if not rna_p.is_file():
            raise FileNotFoundError(rna_p)
        with h5py.File(rna_p, "r") as rf:
            rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
            R_mat = rf["rna_reference_quantile"][:].astype(np.float32)
        rz_base = proj.quantile_to_fit_z(R_mat, within_cohort_center=False)
        geo_inputs[cohort] = {"pos": {s: i for i, s in enumerate(rsids)}, "rz": rz_base}

    ct152 = pd.read_csv(WS / "01_data/phospho_perturbation/intermediate/20260911_decryptm_bcrabl_expanded/tables/comparison_table.tsv", sep="\t")
    dm_cache = np.load(WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/_decryptm_152_cache.npz")
    comp_ov = dm_cache["comp_ov_delta"]
    comp_ks = dm_cache["comp_ksea_ms"]
    fig4_npz = np.load(WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/FIG4_PLOTTING_DATA.npz")
    ov_skeys = fig4_npz["overlap_skeys"].astype(str)
    ov_sc_cols = np.array([scored_lookup[k] for k in ov_skeys], dtype=np.int64)

    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    kdir_upper = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    kin_to_sc_raw: Dict[str, np.ndarray] = {}
    for kn, edges in maps3["kin_edges"].items():
        cols = [scored_lookup[maps3["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps3["site_keys"][int(c)] in scored_lookup]
        if len(cols) >= 5:
            kin_to_sc_raw[str(kn).upper()] = np.asarray(sorted(set(cols)), dtype=np.int64)
    kin_cols_422 = [kin_to_sc_raw.get(kdir_upper[i], kin_to_sc_raw.get(raw_hgnc_422[i])) for i in range(422)]

    def ksea_422_mat(d_mat: np.ndarray) -> np.ndarray:
        M = np.isfinite(d_mat)
        X0 = np.where(M, d_mat, 0.0).astype(np.float64)
        cnt_r = np.maximum(M.sum(1, keepdims=True), 1)
        mu_r = X0.sum(1, keepdims=True) / cnt_r
        sd_r = np.maximum(np.sqrt(np.where(M, (X0 - mu_r) ** 2, 0.0).sum(1, keepdims=True) / np.maximum(cnt_r - 1, 1)), 1e-6)
        Z = np.where(M, (X0 - mu_r) / sd_r, 0.0)
        out = np.full((len(d_mat), 422), np.nan, dtype=np.float32)
        for ki, c_arr in enumerate(kin_cols_422):
            if c_arr is not None and len(c_arr) >= 5:
                sub_m = M[:, c_arr]
                ns = sub_m.sum(1)
                ok = ns >= 5
                if ok.any():
                    out[ok, ki] = (Z[ok][:, c_arr].sum(1) / np.sqrt(ns[ok])).astype(np.float32)
        return out

    drug_cell_specs_152 = [
        ("Imatinib", "K562", ["BCR", "ABL1"]),
        ("Dasatinib", "K562", ["BCR", "ABL1"]),
        ("Dasatinib", "A431", ["ABL1"]),
        ("Dasatinib", "A549", ["ABL1"]),
        ("Imatinib", "A431", ["ABL1"]),
        ("Pictilisib", "A549", ["PIK3CA", "PIK3CB", "PIK3CD"]),
        ("Dactolisib", "A549", ["MTOR", "PIK3CA", "PIK3CB", "PIK3CD"]),
        ("MK2206", "A549", ["AKT1", "AKT2", "AKT3"]),
        ("AZD8055", "A549", ["MTOR", "RPTOR"]),
        ("PD325901", "A549", ["MAP2K1", "MAP2K2"]),
        ("Refametinib", "A549", ["MAP2K1", "MAP2K2"]),
        ("Tideglusib", "A549", ["GSK3B"]),
        ("Nintedanib", "A549", ["FGFR1", "FGFR2", "FGFR3", "FGFR4"]),
    ]
    want_kd_genes = sorted({g for _, _, gl in drug_cell_specs_152 for g in gl})

    gw_cached = np.load(PERM_OUT_ROOT / "cache/REPLOGLE_K562_SUBSET_X.npz", allow_pickle=False)
    X_gw_sub = gw_cached["X_gw_sub"].astype(np.float32)
    gnames_gw = [str(x) for x in gw_cached["gnames_gw"]]
    tgenes_gw_sub = np.asarray(gw_cached["tgenes_gw_sub"], dtype=object)
    is_nt_gw_sub = gw_cached["is_nt_gw_sub"].astype(bool)
    core_nt_gw_sub = gw_cached["core_nt_gw_sub"].astype(bool)
    obs_gw_sub = pd.read_csv(PERM_OUT_ROOT / "cache/REPLOGLE_K562_SUBSET_OBS.tsv", sep="\t", index_col=0)
    X_gw_cpm = (X_gw_sub / np.maximum(np.nansum(X_gw_sub, axis=1, keepdims=True), 1.0) * 1e6).astype(np.float32)
    rz_gw_base, _ = map_matrix_to_fit_z_fast(proj, X_gw_sub, gnames_gw)
    ncells_gw_sub = obs_gw_sub["num_cells_filtered"].to_numpy(dtype=np.float64)
    fold_gw_sub = obs_gw_sub["fold_expr"].to_numpy(dtype=np.float64)
    cnv_gw_sub = obs_gw_sub["cnv_score_z"].to_numpy(dtype=np.float64)
    X_batch_gw, _ = build_gemgroup_design(obs_gw_sub, core_nt_gw_sub)
    del X_gw_sub

    t5_summary_rows: List[Dict[str, Any]] = []
    t5_detail_rows: List[Dict[str, Any]] = []
    base_85_ksea = base_85_kdir = base_152_kin_hi = base_152_kin_all = base_152_site_hi = np.nan

    _ppca_z = np.load((_scp2000_raw_cohorts_root() / "derived/fit_ppca_basis_r256.npz"))
    _ppca_dev = next(p22_seeds[0]["base_sb"]["model"].parameters()).device
    _ppca_mu = torch.from_numpy(_ppca_z["mu"].astype(np.float32)).to(_ppca_dev)
    if _ppca_mu.ndim == 1:
        _ppca_mu = _ppca_mu.unsqueeze(0)
    _ppca_V = torch.from_numpy(_ppca_z["V"].astype(np.float32)).to(_ppca_dev)
    _ppca_reg = torch.diag(torch.from_numpy(_ppca_z["reg"].astype(np.float32)).to(_ppca_dev))

    def _fit_ppca_complete(rz_mat: np.ndarray, m_bool: np.ndarray) -> np.ndarray:
        if not m_bool.any():
            return rz_mat.copy()
        obs_c = np.flatnonzero(~m_bool)
        msk_c = np.flatnonzero(m_bool)
        obs_t = torch.from_numpy(obs_c).to(_ppca_dev)
        msk_t = torch.from_numpy(msk_c).to(_ppca_dev)
        Vo = _ppca_V.index_select(0, obs_t)
        Vm = _ppca_V.index_select(0, msk_t)
        enc_m = Vo @ torch.linalg.inv(Vo.T @ Vo + _ppca_reg)
        mu_o = _ppca_mu.index_select(1, obs_t)
        mu_m = _ppca_mu.index_select(1, msk_t)
        out_m = rz_mat.copy()
        for b0_p in range(0, len(rz_mat), 2048):
            b1_p = min(len(rz_mat), b0_p + 2048)
            xb = torch.from_numpy(rz_mat[b0_p:b1_p, obs_c].astype(np.float32)).to(_ppca_dev)
            xb_c = torch.where(torch.isfinite(xb), xb - mu_o, torch.zeros_like(xb))
            zl = xb_c @ enc_m
            out_m[b0_p:b1_p, msk_c] = (zl @ Vm.T + mu_m).detach().cpu().numpy().astype(np.float32)
        return out_m

    for arm_lbl, vmask, mask_mode in mask_specs:
        do_perm = (mask_mode == "perm")

        def apply_mask_rz(rz_in: np.ndarray) -> np.ndarray:
            if mask_mode == "perm":
                return rz_in[:, perm_vocab_cols].copy()
            if mask_mode == "zero_mean":
                out_z = rz_in.copy()
                if vmask.any():
                    # Strictly replace masked TF targets with FIT_1890 unconditional mean (0.0 in FIT z-space).
                    out_z[:, vmask] = 0.0
                return out_z
            if mask_mode == "ppca_control" and vmask.any():
                return _fit_ppca_complete(rz_in, vmask)
            return rz_in.copy()

        coh_slices_m = {}
        rz_blocks_m, gid_blocks_m = [], []
        off_m = 0
        for ci_k, (coh, cinp) in enumerate(sorted(geo_inputs.items())):
            rz_c = apply_mask_rz(cinp["rz"])
            n_c = len(rz_c)
            coh_slices_m[coh] = (off_m, off_m + n_c, cinp["pos"], 1960 + ci_k)
            rz_blocks_m.append(rz_c)
            gid_blocks_m.append(np.full(n_c, 1960 + ci_k, dtype=np.int64))
            off_m += n_c
        rz_all_m = np.vstack(rz_blocks_m).astype(np.float32)
        gids_all_m = np.concatenate(gid_blocks_m)
        f0_all_m = compute_f0_from_rz(proj, ds, rz_all_m, axis33_valid_cols, sc_idx_for_valid)
        pri_all_m, dp_all_m = proj.build_priors_and_dp(rz_all_m, gids_all_m)
        outs_all_m = [
            predict_unified_seed(
                ps, ds, rz_all_m, pri_all_m, dp_all_m, f0_all_m, gids_all_m,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            for ps in p22_seeds
        ]
        d_cal_all = np.mean([o["D"] for o in outs_all_m], axis=0)
        kdir_all_m = np.mean([o["E"] for o in outs_all_m], axis=0)
        etr_all_m = np.mean([o.get("P_pathway", o["E"]) for o in outs_all_m], axis=0)

        coh_preds = {}
        for coh, (r0_c, r1_c, pos_c, gid_c) in coh_slices_m.items():
            d_ax33 = np.zeros((r1_c - r0_c, 33101), dtype=np.float32)
            d_ax33[:, axis33_valid_cols] = d_cal_all[r0_c:r1_c, sc_idx_for_valid]
            coh_preds[coh] = {
                "pos": pos_c,
                "rz_m": rz_all_m[r0_c:r1_c],
                "f0_m": f0_all_m[r0_c:r1_c],
                "gid_c": gid_c,
                "d_ax33": d_ax33,
                "kdir": kdir_all_m[r0_c:r1_c],
                "ppath": etr_all_m[r0_c:r1_c],
            }

        s0_mask_33 = (ds.scored_tiers == "S0")
        aucs_85_ksea, aucs_85_kdir, aucs_85_etr = [], [], []
        for _, row in cur85.iterrows():
            coh = str(row["cohort"])
            cls = str(row["cls"])
            cp = coh_preds.get(coh)
            if cp is None:
                continue
            ti = [cp["pos"][s.strip()] for s in str(row["treated_ids"]).split(";") if s.strip() in cp["pos"]]
            ci = [cp["pos"][s.strip()] for s in str(row["control_ids"]).split(";") if s.strip() in cp["pos"]]
            t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_tb] or [k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_tb]
            if not ti or not ci or not t_strict:
                continue
            t_enz = [enz_idx_map[k.upper()] for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k.upper() in enz_idx_map] or [enz_idx_map[k.upper()] for k in s4b_mod.TARGETS.get(cls, []) if k.upper() in enz_idx_map]

            r_trt_m = cp["rz_m"][ti].mean(axis=0, keepdims=True)
            r_ctl_m = cp["rz_m"][ci].mean(axis=0, keepdims=True)
            ac_parts = []
            for ps in p22_seeds:
                sb_i = ps["base_sb"]
                m_i = sb_i["model"]
                if getattr(sb_i.get("cfg"), "acute_mode", "all_samples") == "contrast_only" and m_i.acute_feedback_head is not None:
                    dev_i = next(m_i.parameters()).device
                    rt_t = torch.from_numpy(r_trt_m).to(dev_i)
                    rc_t = torch.from_numpy(r_ctl_m).to(dev_i)
                    gid_1 = torch.full((1,), int(cp["gid_c"]), dtype=torch.long, device=dev_i)
                    du_st, ds_st = m_i.acute_feedback_head.forward_du_and_site_delta(rt_t, gid_1, sb_i["sc_idx_t"])
                    du_sc, ds_sc = m_i.acute_feedback_head.forward_du_and_site_delta(rc_t, gid_1, sb_i["sc_idx_t"])
                    du_pr, ds_pr = m_i.acute_feedback_head.forward_paired_contrast(rt_t, rc_t, sb_i["sc_idx_t"])
                    corr_sc = (torch.matmul(du_pr - (du_st - du_sc), sb_i["static_sc"].T) + (ds_pr - (ds_st - ds_sc))).detach().cpu().numpy()[0]
                    # Apply exact seed external calibration scale to corr_sc (strictly frozen mv_c = 1.0, zero test-batch variance scaling)
                    mv_c = 1.0
                    seg_v = np.asarray(ps["site_ext_gate"], dtype=np.float32) if ps.get("site_ext_gate") is not None else np.ones_like(corr_sc)
                    corr_cal = corr_sc * float(ps["gamma_nn_dsh"]) * float(ps.get("alpha_ext_fit_loso", 1.0)) * mv_c * seg_v
                    c33 = np.zeros(33101, dtype=np.float32)
                    c33[axis33_valid_cols] = corr_cal[sc_idx_for_valid]
                    ac_parts.append(c33)
            ac_corr_33 = np.mean(ac_parts, axis=0) if ac_parts else np.zeros(33101, dtype=np.float32)

            d_diff = (cp["d_ax33"][ti].mean(0) - cp["d_ax33"][ci].mean(0)) + ac_corr_33
            dz = s4b_mod.ksea_matrix(d_diff[None, :], kin_to_col33, kins_tb)[0]
            yb_k = np.zeros(len(kins_tb), dtype=int)
            for k in t_strict:
                yb_k[kin_idx_tb[k]] = 1
            auc_k = safe_auroc(yb_k, -dz, min_pos=1, min_neg=5)
            aucs_85_ksea.append(auc_k)

            auc_e4 = auc_et = np.nan
            if t_enz:
                yb_e = np.zeros(422, dtype=int)
                for ei in t_enz:
                    yb_e[ei] = 1
                de4 = cp["kdir"][ti].mean(0) - cp["kdir"][ci].mean(0)
                det = cp["ppath"][ti].mean(0) - cp["ppath"][ci].mean(0)
                auc_e4 = safe_auroc(yb_e, -de4, min_pos=1, min_neg=5)
                auc_et = safe_auroc(yb_e, -det, min_pos=1, min_neg=5)
                aucs_85_kdir.append(auc_e4)
                aucs_85_etr.append(auc_et)

            if arm_lbl.startswith(("0_", "5_")):
                t5_detail_rows.append({
                    "benchmark": "85_GEO_Drug_Transcriptomes", "mask_arm": arm_lbl,
                    "condition_id": str(row["contrast_id"]), "drug": str(row["drug"]), "cell_or_model": str(row["cohort"]),
                    "target_AUROC_primary": r4(auc_k), "target_AUROC_KDIR": r4(auc_e4), "target_AUROC_ppath": r4(auc_et),
                })

        rz_gw_m = apply_mask_rz(rz_gw_base)
        gids_gw = np.full(len(rz_gw_m), 1801, dtype=np.int64)
        f0_gw_m = compute_f0_from_rz(proj, ds, rz_gw_m, axis33_valid_cols, sc_idx_for_valid)
        pri_gw_m, dp_gw_m = proj.build_priors_and_dp(rz_gw_m, gids_gw)
        kdir_gw_l, dsh_gw_l = [], []
        outs_gw_full = [
            predict_unified_seed(
                ps, ds, rz_gw_m, pri_gw_m, dp_gw_m, f0_gw_m, gids_gw,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            for ps in p22_seeds
        ]
        kdir_gw_l.append(np.mean([o["E"] for o in outs_gw_full], axis=0))
        dsh_gw_l.append(np.mean([o["D"] for o in outs_gw_full], axis=0))
        kdir_gw = np.vstack(kdir_gw_l).astype(np.float32)
        dsh_gw = np.vstack(dsh_gw_l).astype(np.float32)
        ksea_gw = ksea_422_mat(dsh_gw)
        dov_gw = dsh_gw[:, ov_sc_cols]

        d_e4_gw, _, s_e4_gw, _ = calibrate_readout_matrix(kdir_gw, core_nt_gw_sub, ncells_gw_sub, X_batch_gw, cnv_gw_sub)
        d_ks_gw, _, s_ks_gw, _ = calibrate_readout_matrix(ksea_gw, core_nt_gw_sub, ncells_gw_sub, X_batch_gw, cnv_gw_sub)
        d_do_gw, _, s_do_gw, _ = calibrate_readout_matrix(dov_gw, core_nt_gw_sub, ncells_gw_sub, X_batch_gw, cnv_gw_sub)

        kd_sub_r = np.flatnonzero(~is_nt_gw_sub)
        kd_u, _, gz_e4 = aggregate_constructs_by_gene(kd_sub_r, tgenes_gw_sub, d_e4_gw, s_e4_gw)
        _, _, gz_ks = aggregate_constructs_by_gene(kd_sub_r, tgenes_gw_sub, d_ks_gw, s_ks_gw)
        _, _, gz_do = aggregate_constructs_by_gene(kd_sub_r, tgenes_gw_sub, d_do_gw, s_do_gw)
        kd_u_map = {g: i for i, g in enumerate(kd_u)}
        g_fold_map = {g: float(np.nanmean(fold_gw_sub[kd_sub_r[tgenes_gw_sub[kd_sub_r] == g]])) for g in kd_u}

        dm_kin_hi, dm_kin_all, dm_site_hi, dm_site_all = [], [], [], []
        for drug, cell_t, g_list in drug_cell_specs_152:
            pres = [g for g in g_list if g in kd_u_map]
            if not pres:
                continue
            ws_g = np.array([max(0.05, 1.0 - min(g_fold_map[g], 0.95)) for g in pres], dtype=np.float64)
            ws_g /= ws_g.sum()
            dn_z = math.sqrt(float((ws_g ** 2).sum()))
            ze4_p = np.sum([w * gz_e4[kd_u_map[g]] for w, g in zip(ws_g, pres)], axis=0) / dn_z
            zks_p = np.sum([w * gz_ks[kd_u_map[g]] for w, g in zip(ws_g, pres)], axis=0) / dn_z
            zdo_p = np.sum([w * gz_do[kd_u_map[g]] for w, g in zip(ws_g, pres)], axis=0) / dn_z
            zv2_kin = np.where(np.isfinite(zks_p), 0.5 * ze4_p + 0.5 * zks_p, ze4_p)

            sub_ct = ct152[(ct152["perturbation"] == drug) & (ct152["cell_type"] == cell_t)]
            for ci_idx, crow in sub_ct.iterrows():
                obs_s = comp_ov[int(ci_idx)]
                obs_k = comp_ks[int(ci_idx)]
                ok_s = np.isfinite(obs_s) & np.isfinite(zdo_p)
                s_auc = safe_auroc((obs_s[ok_s] <= -0.5).astype(int), -zdo_p[ok_s], min_pos=3, min_neg=3)
                ok_k = np.isfinite(obs_k) & np.isfinite(zv2_kin)
                k_thr = -1.5 if int((obs_k[np.isfinite(obs_k)] <= -1.5).sum()) >= 3 else -1.0
                k_auc = safe_auroc((obs_k[ok_k] <= k_thr).astype(int), -zv2_kin[ok_k], min_pos=2, min_neg=2)
                if np.isfinite(k_auc):
                    dm_kin_all.append(k_auc)
                    if float(crow["dose_molar"]) >= 1e-7:
                        dm_kin_hi.append(k_auc)
                if np.isfinite(s_auc):
                    dm_site_all.append(s_auc)
                    if float(crow["dose_molar"]) >= 1e-7:
                        dm_site_hi.append(s_auc)
                if arm_lbl.startswith(("0_", "5_")):
                    t5_detail_rows.append({
                        "benchmark": "152_decryptM_Conditions", "mask_arm": arm_lbl,
                        "condition_id": str(crow["comparison_id"]), "drug": drug, "cell_or_model": f"{cell_t}_{crow['dose_molar']:.1e}M",
                        "target_AUROC_primary": r4(k_auc), "target_AUROC_KDIR": r4(s_auc), "target_AUROC_ppath": np.nan,
                    })

        med_85_ksea = float(np.nanmedian(aucs_85_ksea))
        mean_85_ksea = float(np.nanmean(aucs_85_ksea))
        med_85_kdir = float(np.nanmedian(aucs_85_kdir))
        med_85_etr = float(np.nanmedian(aucs_85_etr))
        med_152_khi = float(np.nanmedian(dm_kin_hi))
        med_152_kall = float(np.nanmedian(dm_kin_all))
        med_152_shi = float(np.nanmedian(dm_site_hi))

        if arm_lbl.startswith("0_"):
            base_85_ksea, base_85_kdir = med_85_ksea, med_85_kdir
            base_152_kin_hi, base_152_kin_all, base_152_site_hi = med_152_khi, med_152_kall, med_152_shi

        if len(aucs_85_ksea) != 85:
            raise ValueError(f"{arm_lbl}: only {len(aucs_85_ksea)} of 85 GEO contrasts evaluated")
        t5_summary_rows.append({
            "mask_arm": arm_lbl,
            "n_vocab_genes_masked": int(vmask.sum()) if not do_perm else len(vocab_arr),
            "pct_vocab_masked": round(100.0 * float(vmask.mean()), 2) if not do_perm else 100.0,
            "geo85_n_contrasts": len(aucs_85_ksea),
            "geo85_siteKSEA_AUROC_median": r4(med_85_ksea),
            "geo85_siteKSEA_AUROC_mean": r4(mean_85_ksea),
            "geo85_siteKSEA_A_to_B": fmt_ab(base_85_ksea, med_85_ksea),
            "geo85_KDIR_AUROC_median": r4(med_85_kdir),
            "geo85_KDIR_A_to_B": fmt_ab(base_85_kdir, med_85_kdir),
            "geo85_ppath_AUROC_median": r4(med_85_etr),
            "decryptm152_n_total_conditions": 152,
            "decryptm152_n_matched_conditions": 123,
            "decryptm152_effectiveDose_kinase_AUROC_median": r4(med_152_khi),
            "decryptm152_effectiveDose_kinase_A_to_B": fmt_ab(base_152_kin_hi, med_152_khi),
            "decryptm152_all123Matched_kinase_AUROC_median": r4(med_152_kall),
            "decryptm152_all123Matched_kinase_A_to_B": fmt_ab(base_152_kin_all, med_152_kall),
            "decryptm152_effectiveDose_site_AUROC_median": r4(med_152_shi),
            "decryptm152_effectiveDose_site_A_to_B": fmt_ab(base_152_site_hi, med_152_shi),
        })
        print(f"[{time.time()-t0:.1f}s] Mask arm {arm_lbl}: GEO85 KSEA AUROC={med_85_ksea:.4f}, KDIR={med_85_kdir:.4f} | decryptM Kin AUROC={med_152_khi:.4f} (all123={med_152_kall:.4f})", flush=True)

    # =========================================================================
    # SUB-TASK 6: Paired RNA–MS Verification on Parent-mRNA-Unchanged Sites (|log2FC| < 0.15)
    # =========================================================================
    t6_rows: List[Dict[str, Any]] = []
    t6_site_rows: List[Dict[str, Any]] = []

    im_hi_rows = ct152[(ct152["perturbation"] == "Imatinib") & (ct152["cell_type"] == "K562") & (ct152["dose_molar"] >= 1e-7)].index.to_numpy(int)
    da_hi_rows = ct152[(ct152["perturbation"] == "Dasatinib") & (ct152["cell_type"] == "K562") & (ct152["dose_molar"] >= 1e-7)].index.to_numpy(int)
    with np.errstate(all="ignore"):
        ms_im_ov = np.nanmean(comp_ov[im_hi_rows], axis=0)
        ms_da_ov = np.nanmean(comp_ov[da_hi_rows], axis=0)
    ov_genes = [bl_psym[c] for c in ov_sc_cols]

    rprep_scale = rprep["scale"].astype(np.float32)
    with h5py.File(WS / "01_data/03_results/atlas_v2/signatures/CMAP.Tahoe379_sciPlex188_DrugSignatures_v2/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5", "r") as hf_cm:
        sp_pnames = [x.decode() if isinstance(x, bytes) else str(x) for x in hf_cm["sciplex3_188_drugs_k562/product_name"][:]]
        sp_dY = hf_cm["sciplex3_188_drugs_k562/delta_Y_total_33101"][:].astype(np.float32)
        sp_dD = hf_cm["sciplex3_188_drugs_k562/delta_D_shared_33101"][:].astype(np.float32)
        sp_dR = hf_cm["sciplex3_188_drugs_k562/delta_rna_fit_z_19938"][:].astype(np.float32)

    dasa_sp_idx = [i for i, p in enumerate(sp_pnames) if p.strip().lower() == "dasatinib"][0]
    sp_dasa_lfc_gene = sp_dR[dasa_sp_idx] * rprep_scale
    sp_dasa_mrna_ov = np.array([sp_dasa_lfc_gene[g_idx_map[g]] if g in g_idx_map else np.nan for g in ov_genes], dtype=np.float32)
    sp_dasa_predY_ov = sp_dY[dasa_sp_idx, ov_sc_cols]
    sp_dasa_predD_ov = sp_dD[dasa_sp_idx, ov_sc_cols]

    gw_gcol_map: Dict[str, List[int]] = defaultdict(list)
    for j, gn in enumerate(gnames_gw):
        gw_gcol_map[gn].append(j)
    nt_cpm_mean = np.mean(X_gw_cpm[core_nt_gw_sub], axis=0)
    bcr_abl_rows = np.flatnonzero((~is_nt_gw_sub) & np.isin(tgenes_gw_sub, ["BCR", "ABL1"]))
    kd_cpm_mean = np.mean(X_gw_cpm[bcr_abl_rows], axis=0)
    gw_lfc_by_gene = {gn: float(np.log2((np.mean(kd_cpm_mean[cols]) + 1.0) / (np.mean(nt_cpm_mean[cols]) + 1.0))) for gn, cols in gw_gcol_map.items()}
    gw_mrna_ov = np.array([gw_lfc_by_gene.get(g, np.nan) for g in ov_genes], dtype=np.float32)

    rz_gw_0 = rz_gw_base
    gids_gw0 = np.full(len(rz_gw_0), 1801, dtype=np.int64)
    f0_gw0 = compute_f0_from_rz(proj, ds, rz_gw_0, axis33_valid_cols, sc_idx_for_valid)
    pri_gw0, dp_gw0 = proj.build_priors_and_dp(rz_gw_0, gids_gw0)
    outs_gw0 = [
        predict_unified_seed(
            ps, ds, rz_gw_0, pri_gw0, dp_gw0, f0_gw0, gids_gw0,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        for ps in p22_seeds
    ]
    yt_gw0 = np.mean([o["Y"][:, ov_sc_cols] for o in outs_gw0], axis=0).astype(np.float32)
    dsh_gw0 = np.mean([o["D"][:, ov_sc_cols] for o in outs_gw0], axis=0).astype(np.float32)
    dy_gw0, _, sy_gw0, _ = calibrate_readout_matrix(yt_gw0, core_nt_gw_sub, ncells_gw_sub, X_batch_gw, cnv_gw_sub)
    dd_gw0, _, sd_gw0, _ = calibrate_readout_matrix(dsh_gw0, core_nt_gw_sub, ncells_gw_sub, X_batch_gw, cnv_gw_sub)
    kd_u0, gdy_0, _ = aggregate_constructs_by_gene(kd_sub_r, tgenes_gw_sub, dy_gw0, sy_gw0)
    _, gdd_0, _ = aggregate_constructs_by_gene(kd_sub_r, tgenes_gw_sub, dd_gw0, sd_gw0)
    u0_map = {g: i for i, g in enumerate(kd_u0)}
    ws_ba = np.array([1.0 - g_fold_map["BCR"], 1.0 - g_fold_map["ABL1"]], dtype=np.float64)
    ws_ba /= ws_ba.sum()
    gw_predY_ov = (ws_ba[0] * gdy_0[u0_map["BCR"]] + ws_ba[1] * gdy_0[u0_map["ABL1"]]).astype(np.float32)
    gw_predD_ov = (ws_ba[0] * gdd_0[u0_map["BCR"]] + ws_ba[1] * gdd_0[u0_map["ABL1"]]).astype(np.float32)

    abl_pos_genes = {"CRKL", "STAT5A", "STAT5B", "GAB1", "GAB2", "SHC1", "CBL", "PXN", "BCR", "ABL1", "MAPK1", "MAPK3", "AKT1S1"}
    is_abl_pos_ov = np.array([g in abl_pos_genes for g in ov_genes], dtype=bool)

    def add_t6_pair(
        cohort_lbl: str, rna_src: str, ms_src: str,
        pred_y: np.ndarray, pred_d: np.ndarray, mrna_lfc: np.ndarray, ms_lfc: np.ndarray,
        pos_mask: np.ndarray, save_sites_tag: str = "",
    ) -> None:
        silent = np.isfinite(mrna_lfc) & (np.abs(mrna_lfc) < 0.15) & np.isfinite(ms_lfc) & np.isfinite(pred_y)
        for sub_lbl, m_eval in [
            ("All_mRNA_Unchanged_Sites (|log2FC_mRNA| < 0.15, Unfiltered)", silent),
            ("Regulated_MS_Sites_with_Unchanged_mRNA (|log2FC_mRNA| < 0.15 & |MS_log2FC| >= 0.5)", silent & (np.abs(ms_lfc) >= 0.5)),
        ]:
            m_v2y = safe_corrs_and_dir(pred_y[m_eval], ms_lfc[m_eval])
            m_v2d = safe_corrs_and_dir(pred_d[m_eval], ms_lfc[m_eval])
            m_mr = safe_corrs_and_dir(mrna_lfc[m_eval], ms_lfc[m_eval])
            m_pos = safe_corrs_and_dir(pred_y[silent & pos_mask], ms_lfc[silent & pos_mask], min_n=3)
            rng_s6 = np.random.default_rng(42)
            p_shuf = pred_y[m_eval][rng_s6.permutation(int(m_eval.sum()))] if int(m_eval.sum()) >= 5 else np.array([])
            m_neg = safe_corrs_and_dir(p_shuf, ms_lfc[m_eval]) if len(p_shuf) >= 5 else {"dir_pct": np.nan, "pearson_r": np.nan, "spearman_rho": np.nan}

            t6_rows.append({
                "paired_dataset": cohort_lbl,
                "rna_source": rna_src,
                "ms_source": ms_src,
                "stratum": sub_lbl,
                "n_site_observations": m_v2y["n"],
                "v2_Ytotal_direction_concordance_pct": m_v2y["dir_pct"],
                "v2_Ytotal_binomial_p": m_v2y["binom_p"],
                "v2_Ytotal_pearson_r": m_v2y["pearson_r"],
                "v2_Ytotal_spearman_rho": m_v2y["spearman_rho"],
                "v2_Dshared_direction_concordance_pct": m_v2d["dir_pct"],
                "v2_Dshared_pearson_r": m_v2d["pearson_r"],
                "v2_Dshared_spearman_rho": m_v2d["spearman_rho"],
                "parent_mrna_direction_concordance_pct": m_mr["dir_pct"],
                "parent_mrna_pearson_r": m_mr["pearson_r"],
                "mrna_to_v2_dir_pct_A_to_B": fmt_ab(m_mr["dir_pct"], m_v2y["dir_pct"], 2),
                "mrna_to_v2_pearson_A_to_B": fmt_ab(m_mr["pearson_r"], m_v2y["pearson_r"], 4),
                "positive_ctrl_canonical_substrates_dir_pct": m_pos["dir_pct"],
                "positive_ctrl_canonical_substrates_pearson_r": m_pos["pearson_r"],
                "negative_ctrl_shuffled_dir_pct": m_neg["dir_pct"],
                "negative_ctrl_shuffled_pearson_r": m_neg["pearson_r"],
            })

        if save_sites_tag:
            for idx_j in np.flatnonzero(silent):
                t6_site_rows.append({
                    "dataset_tag": save_sites_tag,
                    "site_key": ov_skeys[idx_j],
                    "parent_gene": ov_genes[idx_j],
                    "parent_mrna_log2FC": r4(float(mrna_lfc[idx_j])),
                    "measured_ms_log2FC": r4(float(ms_lfc[idx_j])),
                    "v2_pred_Ytotal_delta": r4(float(pred_y[idx_j])),
                    "v2_pred_Dshared_delta": r4(float(pred_d[idx_j])),
                    "direction_concordant_Ytotal": int(np.sign(pred_y[idx_j]) == np.sign(ms_lfc[idx_j])),
                })

    add_t6_pair(
        "K562_Dasatinib_Chemical_RNA_MS", "sci-Plex3 K562 Dasatinib scRNA-seq", "decryptM K562 Dasatinib MS (100nM-10uM)",
        sp_dasa_predY_ov, sp_dasa_predD_ov, sp_dasa_mrna_ov, ms_da_ov, is_abl_pos_ov, "K562_sciPlex_Dasatinib_vs_Dasatinib_MS"
    )
    add_t6_pair(
        "K562_Dasatinib_CrossTKI_Imatinib_MS", "sci-Plex3 K562 Dasatinib scRNA-seq", "decryptM K562 Imatinib MS (100nM-10uM)",
        sp_dasa_predY_ov, sp_dasa_predD_ov, sp_dasa_mrna_ov, ms_im_ov, is_abl_pos_ov, ""
    )
    add_t6_pair(
        "K562_Imatinib_TargetMatched_PerturbSeq_MS", "Replogle K562 BCR::ABL1 CRISPRi RNA", "decryptM K562 Imatinib MS (100nM-10uM)",
        gw_predY_ov, gw_predD_ov, gw_mrna_ov, ms_im_ov, is_abl_pos_ov, "K562_Replogle_BCRABL_vs_Imatinib_MS"
    )
    add_t6_pair(
        "K562_Dasatinib_TargetMatched_PerturbSeq_MS", "Replogle K562 BCR::ABL1 CRISPRi RNA", "decryptM K562 Dasatinib MS (100nM-10uM)",
        gw_predY_ov, gw_predD_ov, gw_mrna_ov, ms_da_ov, is_abl_pos_ov, "K562_Replogle_BCRABL_vs_Dasatinib_MS"
    )

    lp_dir = WS / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406"
    pair_df = pd.read_csv(lp_dir / "pairing.tsv", sep="\t")
    p100_inv = pd.read_csv(WS / "01_data/phospho_perturbation/intermediate/20260905_v10b_external/p100/p100_analyte_inventory.tsv", sep="\t")
    p100_inst = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_P100_inst_info.txt.gz", sep="\t")
    l1000_inst = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_L1000_inst_info.txt.gz", sep="\t")
    l1000_gene = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_L1000_gene_info.txt.gz", sep="\t")

    with gzip.open(lp_dir / "GSE101406_Broad_LINCS_P100_Level4_DIFF_n1684x96.gctx.gz", "rb") as gf:
        with h5py.File(io.BytesIO(gf.read()), "r") as hf:
            p100_mat = hf["0/DATA/0/matrix"][:].astype(np.float32)
            p100_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/COL/id"][:]]
            p100_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/ROW/id"][:]]
            if p100_mat.shape[0] != len(p100_cids):
                p100_mat = p100_mat.T

    with gzip.open(lp_dir / "GSE101406_Broad_LINCS_L1000_Level3_INF_mlr12k_n1667x12328.gctx.gz", "rb") as gf:
        with h5py.File(io.BytesIO(gf.read()), "r") as hf:
            l1000_mat = hf["0/DATA/0/matrix"][:].astype(np.float32)
            l1000_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/COL/id"][:]]
            l1000_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/ROW/id"][:]]
            if l1000_mat.shape[0] != len(l1000_cids):
                l1000_mat = l1000_mat.T

    gene_res_to_sc = {f"{bl_psym[j]}:{bl_skeys[j].split(':', 1)[1]}": j for j in range(33101)}
    raw_to_sc_p100: Dict[str, int] = {}
    for _, r in p100_inv.iterrows():
        rn = str(r["raw_name"]).strip()
        acc = str(r["uniprot_id"]).strip()
        site = str(r["site"]).strip()
        mol = str(r["molecule"]).strip().upper()
        sk = f"{acc}:{site}"
        if sk in scored_lookup:
            raw_to_sc_p100[rn] = scored_lookup[sk]
        elif f"{mol}:{site}" in gene_res_to_sc:
            raw_to_sc_p100[rn] = gene_res_to_sc[f"{mol}:{site}"]

    p100_valid_r = [i for i, rid in enumerate(p100_rids) if rid in raw_to_sc_p100]
    p100_dest_sc = np.array([raw_to_sc_p100[p100_rids[i]] for i in p100_valid_r], dtype=np.int64)
    p100_skeys = [bl_skeys[c] for c in p100_dest_sc]
    p100_genes = [bl_psym[c] for c in p100_dest_sc]
    p100_tiers = [str(bl_tier[c]) for c in p100_dest_sc]

    gid_to_sym = {str(r["pr_gene_id"]).strip(): str(r["pr_gene_symbol"]).strip().upper() for _, r in l1000_gene.iterrows()}
    l1000_to_vocab: List[Tuple[int, int]] = []
    sym_to_l1000_col: Dict[str, int] = {}
    for li, rid in enumerate(l1000_rids):
        sym = gid_to_sym.get(str(rid).strip(), "")
        if sym:
            sym_to_l1000_col.setdefault(sym, li)
            vj = vocab_lookup.get(proj.aliases.get(sym, sym))
            if vj is not None:
                l1000_to_vocab.append((li, vj))
    l_src = np.array([x[0] for x in l1000_to_vocab], dtype=np.int64)
    l_dst = np.array([x[1] for x in l1000_to_vocab], dtype=np.int64)

    with h5py.File(s4d_mod.RNA_H5, "r") as rf:
        dm_q_all = rf["rna_reference_quantile"][:].astype(np.float32)
    probs_l = np.linspace(0, 1, 1001)
    src_l_q = np.quantile(l1000_mat[:, l_src].ravel(), probs_l)
    dst_l_q = np.quantile(dm_q_all[np.isfinite(dm_q_all)], probs_l)
    l1000_q = np.full((len(l1000_cids), len(vocab_arr)), np.nan, dtype=np.float32)
    l1000_q[:, l_dst] = np.interp(l1000_mat[:, l_src], src_l_q, dst_l_q).astype(np.float32)
    l1000_z = proj.quantile_to_fit_z(l1000_q, within_cohort_center=False)

    p100_cid_map = {c: i for i, c in enumerate(p100_cids)}
    l1000_cid_map = {c: i for i, c in enumerate(l1000_cids)}
    p100_inst = p100_inst[p100_inst["inst_id"].isin(p100_cid_map)].copy()
    l1000_inst = l1000_inst[l1000_inst["inst_id"].isin(l1000_cid_map)].copy()

    l_ctl_z, l_ctl_raw, p_ctl_ms = {}, {}, {}
    for cl_id, grp in l1000_inst[l1000_inst["pert_type"].astype(str).str.startswith("ctl")].groupby("cell_id"):
        rc = [l1000_cid_map[x] for x in grp["inst_id"]]
        l_ctl_z[str(cl_id)] = l1000_z[rc].mean(axis=0)
        l_ctl_raw[str(cl_id)] = l1000_mat[rc].mean(axis=0)
    for cl_id, grp in p100_inst[p100_inst["pert_type"].astype(str).str.startswith("ctl")].groupby("cell_id"):
        rc = [p100_cid_map[x] for x in grp["inst_id"]]
        with np.errstate(all="ignore"):
            p_ctl_ms[str(cl_id)] = np.nanmean(p100_mat[rc][:, p100_valid_r], axis=0)

    p100_grp = p100_inst.groupby(["cell_id", "pert_id", p100_inst["pert_dose"].round(4)])["inst_id"].apply(list).to_dict()
    l1000_grp = l1000_inst.groupby(["cell_id", "pert_id", l1000_inst["pert_dose"].round(4)])["inst_id"].apply(list).to_dict()

    trt_rz_list, ctl_rz_list, cl_list_lp, iname_list_lp = [], [], [], []
    obs_p100_list, mrna_lfc_lp_list = [], []
    for _, r in pair_df.iterrows():
        cl_id = str(r["cell_line"]).strip()
        pid = str(r["pert_id"]).strip()
        dose_r = round(float(r["dose_uM"]), 4)
        p_ids = p100_grp.get((cl_id, pid, dose_r))
        l_ids = l1000_grp.get((cl_id, pid, dose_r))
        if not p_ids or not l_ids or cl_id not in l_ctl_z:
            continue
        pr_i = [p100_cid_map[x] for x in p_ids if x in p100_cid_map]
        lr_i = [l1000_cid_map[x] for x in l_ids if x in l1000_cid_map]
        if not pr_i or not lr_i:
            continue
        with np.errstate(all="ignore"):
            y_t = np.nanmean(p100_mat[pr_i][:, p100_valid_r], axis=0)
        y_c = p_ctl_ms.get(cl_id, np.zeros_like(y_t))
        dy_p = y_t - np.where(np.isfinite(y_c), y_c, 0.0)
        if int(np.isfinite(dy_p).sum()) < 15:
            continue

        trt_rz_list.append(l1000_z[lr_i].mean(axis=0))
        ctl_rz_list.append(l_ctl_z[cl_id])
        raw_lfc = l1000_mat[lr_i].mean(axis=0) - l_ctl_raw[cl_id]
        mrna_site = np.array([raw_lfc[sym_to_l1000_col[g]] if g in sym_to_l1000_col else np.nan for g in p100_genes], dtype=np.float32)
        mrna_lfc_lp_list.append(mrna_site)
        obs_p100_list.append(dy_p.astype(np.float32))
        cl_list_lp.append(cl_id)
        iname_list_lp.append(str(r["pert_iname"]).strip())

    trt_rz_lp = np.stack(trt_rz_list, axis=0)
    ctl_rz_lp = np.stack(ctl_rz_list, axis=0)
    obs_p100_mat = np.stack(obs_p100_list, axis=0)
    mrna_lp_mat = np.stack(mrna_lfc_lp_list, axis=0)
    u_cls = sorted(set(cl_list_lp))
    gids_lp = np.array([2180 + u_cls.index(c) for c in cl_list_lp], dtype=np.int64)
    n_lp = len(trt_rz_lp)
    both_rz_lp = np.vstack([trt_rz_lp, ctl_rz_lp])
    both_gids_lp = np.concatenate([gids_lp, gids_lp])
    both_f0_lp = compute_f0_from_rz(proj, ds, both_rz_lp, axis33_valid_cols, sc_idx_for_valid)
    both_pri_lp, both_dp_lp = proj.build_priors_and_dp(both_rz_lp, both_gids_lp)
    outs_both_lp = [
        predict_unified_seed(
            ps, ds, both_rz_lp, both_pri_lp, both_dp_lp, both_f0_lp, both_gids_lp,
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        for ps in p22_seeds
    ]
    y_both_lp = np.mean([o["Y"] for o in outs_both_lp], axis=0)
    d_both_lp = np.mean([o["D"] for o in outs_both_lp], axis=0)
    dy_lp_mat = (y_both_lp[:n_lp] - y_both_lp[n_lp:])[:, p100_dest_sc]
    dd_lp_mat = (d_both_lp[:n_lp] - d_both_lp[n_lp:])[:, p100_dest_sc]

    s1_lp_col_mask = np.broadcast_to((np.array(p100_tiers) != "S0")[None, :], obs_p100_mat.shape)
    kinase_drug_kw = ("tinib", "sertib", "ciclib", "lisib", "rafenib", "metinib", "rapamycin", "sirolimus", "torin", "wortmannin", "staurosporine", "azd", "pd-", "mk-", "gdc-")
    is_kin_drug_lp = np.array([any(k in nm.lower() for k in kinase_drug_kw) for nm in iname_list_lp], dtype=bool)[:, None] & (np.abs(obs_p100_mat) >= 0.5)

    silent_lp = np.isfinite(mrna_lp_mat) & (np.abs(mrna_lp_mat) < 0.15) & np.isfinite(obs_p100_mat) & np.isfinite(dy_lp_mat)
    perm_lp_rows = rng_neg.permutation(len(dy_lp_mat))
    dy_lp_shuf = dy_lp_mat[perm_lp_rows]

    for sub_lbl, m_lp in [
        (f"All_mRNA_Unchanged_Pairs_x_Sites (|log2FC_mRNA| < 0.15, {len(set(iname_list_lp))} Compounds x {len(u_cls)} Lines, Unfiltered)", silent_lp),
        ("Regulated_P100_Sites_with_Unchanged_mRNA (|log2FC_mRNA| < 0.15 & |P100_log2FC| >= 0.5)", silent_lp & (np.abs(obs_p100_mat) >= 0.5)),
        ("Strictly_HeldOut_Unseen_S1_Sites_with_Unchanged_mRNA (Zero Phase21 Training Exposure)", silent_lp & s1_lp_col_mask),
        ("Strictly_HeldOut_Unseen_S1_Regulated_Sites (|log2FC_mRNA| < 0.15 & |P100_log2FC| >= 0.5)", silent_lp & s1_lp_col_mask & (np.abs(obs_p100_mat) >= 0.5)),
    ]:
        mv2y = safe_corrs_and_dir(dy_lp_mat[m_lp], obs_p100_mat[m_lp])
        mv2d = safe_corrs_and_dir(dd_lp_mat[m_lp], obs_p100_mat[m_lp])
        mmr = safe_corrs_and_dir(mrna_lp_mat[m_lp], obs_p100_mat[m_lp])
        mpos = safe_corrs_and_dir(dy_lp_mat[silent_lp & is_kin_drug_lp], obs_p100_mat[silent_lp & is_kin_drug_lp])
        mneg = safe_corrs_and_dir(dy_lp_shuf[m_lp], obs_p100_mat[m_lp])
        t6_rows.append({
            "paired_dataset": "LINCS_L1000_P100_GSE101406 (90_Compounds_x_6_CellLines; Note: S0 in Phase21 Aux, S1 Strictly Unseen)",
            "rna_source": "LINCS L1000 Level-3 Transcriptome (6h)",
            "ms_source": "LINCS P100 Level-4 Targeted Phosphoproteome MS (3h)",
            "stratum": sub_lbl,
            "n_site_observations": mv2y["n"],
            "v2_Ytotal_direction_concordance_pct": mv2y["dir_pct"],
            "v2_Ytotal_binomial_p": mv2y["binom_p"],
            "v2_Ytotal_pearson_r": mv2y["pearson_r"],
            "v2_Ytotal_spearman_rho": mv2y["spearman_rho"],
            "v2_Dshared_direction_concordance_pct": mv2d["dir_pct"],
            "v2_Dshared_pearson_r": mv2d["pearson_r"],
            "v2_Dshared_spearman_rho": mv2d["spearman_rho"],
            "parent_mrna_direction_concordance_pct": mmr["dir_pct"],
            "parent_mrna_pearson_r": mmr["pearson_r"],
            "mrna_to_v2_dir_pct_A_to_B": fmt_ab(mmr["dir_pct"], mv2y["dir_pct"], 2),
            "mrna_to_v2_pearson_A_to_B": fmt_ab(mmr["pearson_r"], mv2y["pearson_r"], 4),
            "positive_ctrl_canonical_substrates_dir_pct": mpos["dir_pct"],
            "positive_ctrl_canonical_substrates_pearson_r": mpos["pearson_r"],
            "negative_ctrl_shuffled_dir_pct": mneg["dir_pct"],
            "negative_ctrl_shuffled_pearson_r": mneg["pearson_r"],
        })

    for j_p in range(len(p100_dest_sc)):
        m_col = silent_lp[:, j_p]
        if int(m_col.sum()) >= 5:
            mc_j = safe_corrs_and_dir(dy_lp_mat[m_col, j_p], obs_p100_mat[m_col, j_p])
            t6_site_rows.append({
                "dataset_tag": f"LINCS_P100_AcrossPairs_{p100_tiers[j_p]} (n={int(m_col.sum())}_mRNA_silent_pairs)",
                "site_key": p100_skeys[j_p],
                "parent_gene": p100_genes[j_p],
                "parent_mrna_log2FC": np.nan,
                "measured_ms_log2FC": np.nan,
                "v2_pred_Ytotal_delta": np.nan,
                "v2_pred_Dshared_delta": np.nan,
                "direction_concordant_Ytotal": np.nan,
                "mean_abs_parent_mrna_log2FC": r4(float(np.mean(np.abs(mrna_lp_mat[m_col, j_p])))),
                "across_pairs_pearson_r": r4(mc_j["pearson_r"]),
                "across_pairs_spearman_rho": r4(mc_j["spearman_rho"]),
                "across_pairs_dir_pct": mc_j["dir_pct"],
                "n_mrna_silent_pairs": int(m_col.sum()),
            })

    pd.DataFrame(t6_rows).to_csv(args.out_dir / "tables/TABLE6_PAIRED_MS_MRNA_SILENT_SITES.tsv", sep="\t", index=False)
    pd.DataFrame(t6_site_rows).to_csv(args.out_dir / "site_level/SITE_LEVEL_6_MRNA_SILENT_K562_AND_LINCS_P100.tsv.gz", sep="\t", index=False, compression="gzip")

    # Delegate Sub-task 5 outputs to compute_subtask5_masked_tf_ksea.py after TABLE4A/4B/6 are written; never clobber its clean outputs.
    _t5_summary_path = args.out_dir / "tables/TABLE5_MASK_COLLECTRI_PROGENY_AUROC.tsv"
    _t5_detail_path = args.out_dir / "site_level/SITE_LEVEL_5_MASKED_TF_TARGETS_85GEO_152DECRYPTM.tsv"
    if not (_t5_summary_path.exists() and _t5_detail_path.exists()):
        import subprocess as _sp
        _s5_script = Path(__file__).resolve().parent / "compute_subtask5_masked_tf_ksea.py"
        if _s5_script.exists():
            _sp.run([sys.executable, str(_s5_script), "--out-dir", str(args.out_dir)], check=True)
        else:
            pd.DataFrame(t5_summary_rows).to_csv(_t5_summary_path, sep="\t", index=False)
            pd.DataFrame(t5_detail_rows).to_csv(_t5_detail_path, sep="\t", index=False)

    metrics = {
        "val793_v2_site_r_med": float(t1_rows[0]["v2_Ytotal_pearson_median"]),
        "val793_ms_prot_site_r_med": float(t1_rows[0]["ms_parent_protein_pearson_median"]),
        "val793_mrna_site_r_med": float(t1_rows[0]["parent_mrna_pearson_median"]),
        "ochoa_lt02_r_med": float(t2_rows[0]["v2_Ytotal_pearson_median"]),
        "ochoa_gt05_r_med": float(t2_rows[2]["v2_Ytotal_pearson_median"]),
        "act_loop_r_med": float(t2_rows[5]["v2_Ytotal_pearson_median"]),
        "hom_lt30_r_med": float(t3_rows[2]["v2_Ytotal_pearson_median"]),
        "hom_gt50_r_med": float(t3_rows[0]["v2_Ytotal_pearson_median"]),
        "unseen_s1s2_r_med": float(t3_rows[7]["v2_Ytotal_pearson_median"]),
        "pp189_up_pct": float(t4a_rows[0]["substrate_upregulated_pct_Dshared"]),
        "kin_down_pct": float(t4a_rows[-1]["substrate_downregulated_pct_Dshared"]),
        "geo85_unmasked_auroc": float(t5_summary_rows[0]["geo85_siteKSEA_AUROC_median"]),
        "geo85_masked_union_auroc": float(t5_summary_rows[5]["geo85_siteKSEA_AUROC_median"]),
        "decryptm152_unmasked_auroc": float(t5_summary_rows[0]["decryptm152_effectiveDose_kinase_AUROC_median"]),
        "decryptm152_masked_union_auroc": float(t5_summary_rows[5]["decryptm152_effectiveDose_kinase_AUROC_median"]),
        "k562_dasa_silent_dir_pct": float(t6_rows[1]["v2_Ytotal_direction_concordance_pct"]),
        "lincs_p100_silent_dir_pct": float(t6_rows[8]["v2_Ytotal_direction_concordance_pct"]),
        "wall_seconds": round(time.time() - t0, 2),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"[Causal Validation] All 6 sub-analyses complete in {time.time()-t0:.1f}s: {json.dumps(metrics)}", flush=True)
    return 0


def phosphatase_table(
    out_dir: Path,
    bl_psym: Sequence[str],
    sym_pos_lookup: Mapping[str, List[int]],
    op_ac: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], np.ndarray, pd.DataFrame]:
    """Compute Table 4A bidirectional phosphatase/kinase knockdown benchmark on 33,101 sites."""
    hgnc_df = pd.read_csv(WS / "01_data/01_raw/prior_alignment_sources_20261117/hgnc/hgnc_complete_set.txt", sep="\t", low_memory=False)
    replogle_33k_h5 = _scp2000_interm_path(
        WS,
        "experiments/expert_runs",
        "exp_v2_20261130_120850_replogle_k562_33k_fast/v0/replogle_k562_33101_sites_calibrated.h5",
    )
    with h5py.File(replogle_33k_h5, "r") as hf33:
        gwps_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in hf33["K562_GWPS_9866Genes/knockdown_genes"][:]]
        gwps_g2i = {g: i for i, g in enumerate(gwps_genes)}

        st_fam_kw = [
            "Protein phosphatase catalytic subunits",
            "Protein phosphatase 1 regulatory subunits",
            "Protein phosphatase 2 regulatory subunits",
            "Protein phosphatase 2 scaffold subunits",
            "Protein phosphatases, Mg2+/Mn2+ dependent",
        ]
        tp_fam_kw = [
            "MAP kinase phosphatases",
            "Atypical dual specificity phosphatases",
            "Protein tyrosine phosphatases non-receptor type",
            "Protein tyrosine phosphatases receptor type",
            "Protein tyrosine phosphatase 4A family",
            "CDC25 phosphatases",
        ]
        m_st_hg = hgnc_df["gene_group"].astype(str).apply(lambda s: any(k.lower() in s.lower() for k in st_fam_kw)) | hgnc_df["symbol"].isin(["PHLPP1", "PHLPP2"])
        m_tp_hg = hgnc_df["gene_group"].astype(str).apply(lambda s: any(k.lower() in s.lower() for k in tp_fam_kw)) | hgnc_df["symbol"].isin(["PTEN"])

        st_cands = sorted(set(hgnc_df.loc[m_st_hg, "symbol"]) & set(gwps_g2i.keys()))
        tp_cands = sorted((set(hgnc_df.loc[m_tp_hg, "symbol"]) & set(gwps_g2i.keys())) - set(st_cands))
        all_pp_pool = st_cands + tp_cands
        if len(all_pp_pool) > 189:
            drop_n = len(all_pp_pool) - 189
            accessory_ppp1r = [g for g in reversed(st_cands) if g.startswith("PPP1R") and g not in ("PPP1R12A", "PPP1R12B", "PPP1R15A", "PPP1R15B", "PPP1R3C")][:drop_n]
            st_189 = [g for g in st_cands if g not in set(accessory_ppp1r)]
        else:
            st_189 = list(st_cands)
            if len(st_189) + len(tp_cands) < 189:
                extra_kw = ["Protein phosphatase 4 regulatory", "Protein phosphatase 6 regulatory", "CDC14", "Slingshot", "CTD family phosphatases"]
                m_ex = hgnc_df["gene_group"].astype(str).apply(lambda s: any(k.lower() in s.lower() for k in extra_kw))
                ex_g = sorted((set(hgnc_df.loc[m_ex, "symbol"]) & set(gwps_g2i.keys())) - set(st_189) - set(tp_cands))
                for g in ex_g:
                    if len(st_189) + len(tp_cands) >= 189:
                        break
                    if "CDC14" in str(hgnc_df.loc[hgnc_df["symbol"] == g, "gene_group"].iloc[0]) or "Slingshot" in str(hgnc_df.loc[hgnc_df["symbol"] == g, "gene_group"].iloc[0]):
                        tp_cands.append(g)
                    else:
                        st_189.append(g)
        pp_189_genes = sorted(st_189) + sorted(tp_cands)
        pp_fam_map = {g: "PP1_PP2A_SerThr_Family" for g in st_189}
        for g in tp_cands:
            pp_fam_map[g] = "DUSP_PTP_DualSpec_Tyr_Family"

        op2 = pd.read_csv(WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv", sep="\t")
        sig_df = pd.read_csv(WS / "01_data/01_raw/site_evidence_sources_20261115/signor/signor_human_all_20261115.tsv", sep="\t", low_memory=False)

        pp_direct_subs: Dict[str, Set[int]] = defaultdict(set)
        kin_direct_subs: Dict[str, Set[int]] = defaultdict(set)
        for df_op in (op_ac, op2):
            for _, r in df_op.iterrows():
                mod = str(r["modification"]).strip().lower()
                enz = str(r["enzyme_genesymbol"]).strip().upper()
                sg = str(r["substrate_genesymbol"]).strip().upper()
                rt = str(r["residue_type"]).strip().upper()
                ro = str(r["residue_offset"]).strip()
                if not (rt and ro.isdigit()):
                    continue
                cols = sym_pos_lookup.get(f"{sg}:{rt[0]}{ro}", [])
                if mod == "dephosphorylation":
                    pp_direct_subs[enz].update(cols)
                elif mod == "phosphorylation":
                    kin_direct_subs[enz].update(cols)

        for _, r in sig_df.iterrows():
            mech = str(r.get("MECHANISM", "")).strip().lower()
            if mech not in ("dephosphorylation", "phosphorylation"):
                continue
            enz = str(r["ENTITYA"]).strip().upper()
            sg = str(r["ENTITYB"]).strip().upper()
            res_s = str(r.get("RESIDUE", "") or "")
            for m_r in re.finditer(r"(Ser|Thr|Tyr|[STY])\s*(\d+)", res_s, re.I):
                aa_m = {"SER": "S", "THR": "T", "TYR": "Y", "S": "S", "T": "T", "Y": "Y"}[m_r.group(1).upper()]
                cols = sym_pos_lookup.get(f"{sg}:{aa_m}{m_r.group(2)}", [])
                if mech == "dephosphorylation":
                    pp_direct_subs[enz].update(cols)
                else:
                    kin_direct_subs[enz].update(cols)

        for gs_tok in ("AKT1:T308", "AKT1:S473", "AKT1S1:T246", "GSK3B:S9", "GSK3A:S21", "FOXO3:S253", "RPS6:S235", "RPS6:S236", "RPS6KB1:T389"):
            pp_direct_subs["PTEN"].update(sym_pos_lookup.get(gs_tok, []))
        erk_p38_jnk_loop: Set[int] = set()
        for gs_tok in ("MAPK1:T185", "MAPK1:Y187", "MAPK3:T202", "MAPK3:Y204", "MAPK14:T180", "MAPK14:Y182", "MAPK8:T183", "MAPK8:Y185"):
            erk_p38_jnk_loop.update(sym_pos_lookup.get(gs_tok, []))

        pp1_holo = set().union(*(pp_direct_subs[c] for c in ("PPP1CA", "PPP1CB", "PPP1CC") if c in pp_direct_subs))
        pp2_holo = set().union(*(pp_direct_subs[c] for c in ("PPP2CA", "PPP2CB") if c in pp_direct_subs))
        pp3_holo = set().union(*(pp_direct_subs[c] for c in ("PPP3CA", "PPP3CB", "PPP3CC") if c in pp_direct_subs))

        pp_holo_subs: Dict[str, Tuple[Set[int], str]] = {}
        for g in pp_189_genes:
            self_cols = {j for j, ps in enumerate(bl_psym) if ps == g}
            # PP2A core scaffold uses catalytic holoenzyme substrates in the
            # complex analysis; its direct curated substrates are reported separately.
            if g in {"PPP2R1A", "PPP2R1B"}:
                pp_holo_subs[g] = (pp2_holo - self_cols, "PP2A_Holoenzyme_Substrates")
            elif len(pp_direct_subs[g] - self_cols) > 0:
                pp_holo_subs[g] = (pp_direct_subs[g] - self_cols, "Direct_Curated_Substrates")
            elif g.startswith("PPP1R"):
                pp_holo_subs[g] = (pp1_holo - self_cols, "PP1_Holoenzyme_Substrates")
            elif g.startswith(("PPP2R", "PPP4", "PPP6", "STRN")):
                pp_holo_subs[g] = (pp2_holo - self_cols, "PP2A_Holoenzyme_Substrates")
            elif g.startswith("PPP3R"):
                pp_holo_subs[g] = (pp3_holo - self_cols, "PP3_Calcineurin_Substrates")
            elif g.startswith("DUSP"):
                pp_holo_subs[g] = (erk_p38_jnk_loop - self_cols, "MAPK_ActivationLoop_Substrates")
            else:
                pp_holo_subs[g] = (set(), "No_Curated_Site_In_33k")

        emap_df = pd.read_csv(CODE_ROOT / "src/shared_program/kinase_hgnc_reference.tsv", sep="\t")
        kin_404_syms = sorted({str(r["hgnc_symbol"]).strip().upper() for _, r in emap_df.iterrows() if "phosphatase" not in str(r["enzyme_type"]).lower()} & set(gwps_g2i.keys()))
        kin_eval_genes = []
        kin_subs_clean: Dict[str, Set[int]] = {}
        for kg in kin_404_syms:
            scols = {j for j, ps in enumerate(bl_psym) if ps == kg}
            subs = kin_direct_subs[kg] - scols
            if len(subs) >= 3:
                kin_eval_genes.append(kg)
                kin_subs_clean[kg] = subs

        need_genes = sorted(set(pp_189_genes) | set(kin_eval_genes))
        need_rows = np.array([gwps_g2i[g] for g in need_genes], dtype=np.int64)
        ord_r = np.argsort(need_rows)
        sorted_r = need_rows[ord_r]
        r_to_local = {int(sorted_r[i]): i for i in range(len(sorted_r))}

        sub_zD = hf33["K562_GWPS_9866Genes/z_cal_D_shared_33101"][sorted_r].astype(np.float32)
        sub_zY = hf33["K562_GWPS_9866Genes/z_cal_Y_total_33101"][sorted_r].astype(np.float32)
        sub_dD = hf33["K562_GWPS_9866Genes/delta_D_shared_33101"][sorted_r].astype(np.float32)
        sub_dY = hf33["K562_GWPS_9866Genes/delta_Y_total_33101"][sorted_r].astype(np.float32)
        sub_zF = hf33["K562_GWPS_9866Genes/z_cal_F0_33101"][sorted_r].astype(np.float32)

    with h5py.File(WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5", "r") as af:
        fold_gwps = af["K562_GWPS_9866Genes/target_fold_expr"][:]
        ncells_gwps = af["K562_GWPS_9866Genes/ncells_total"][:]
        kins422_af = [x.decode() if isinstance(x, bytes) else str(x) for x in af["kinases_422_hgnc"][:]]
        z_kdir_gwps = read_archive(af, "K562_GWPS_9866Genes/z_cal_K_direct")[:]
    k422_idx = {k: i for i, k in enumerate(kins422_af)}

    pp_gene_rows: List[Dict[str, Any]] = []
    for g in pp_189_genes:
        gi = gwps_g2i[g]
        li = r_to_local[gi]
        subs, sub_src = pp_holo_subs[g]
        s_idx = np.array(sorted(subs), dtype=np.int64)
        non_s_idx = np.setdiff1d(np.arange(33101, dtype=np.int64), np.union1d(s_idx, np.flatnonzero(np.array(bl_psym) == g)))
        rng_ns = np.random.default_rng(abs(hash(g)) % (2**31))
        ctrl_idx = rng_ns.choice(non_s_idx, size=min(max(len(s_idx), 50), len(non_s_idx)), replace=False)

        if len(s_idx) > 0:
            zd_s, zy_s, dd_s, dy_s, zf_s = sub_zD[li, s_idx], sub_zY[li, s_idx], sub_dD[li, s_idx], sub_dY[li, s_idx], sub_zF[li, s_idx]
            up_d = float((dd_s > 0).mean() * 100.0)
            up_y = float((dy_s > 0).mean() * 100.0)
            m_zd, m_zy = float(np.nanmean(zd_s)), float(np.nanmean(zy_s))
            m_zf = float(np.nanmean(zf_s))
        else:
            up_d = up_y = m_zd = m_zy = m_zf = np.nan

        zd_ctrl = sub_zD[li, ctrl_idx]
        dd_ctrl = sub_dD[li, ctrl_idx]
        pp_gene_rows.append({
            "phosphatase_gene": g,
            "family": pp_fam_map[g],
            "in_replogle_k562_gwps": True,
            "crispri_remaining_mrna_fold": r4(float(fold_gwps[gi])),
            "n_cells": int(ncells_gwps[gi]),
            "self_KDIR_z": r4(float(z_kdir_gwps[gi, k422_idx[g]])) if g in k422_idx else np.nan,
            "substrate_mapping_source": sub_src,
            "n_substrate_sites": len(s_idx),
            "mean_substrate_z_Dshared": r4(m_zd),
            "mean_substrate_z_Ytotal": r4(m_zy),
            "substrate_upregulated_pct_Dshared": round(up_d, 2) if np.isfinite(up_d) else np.nan,
            "substrate_upregulated_pct_Ytotal": round(up_y, 2) if np.isfinite(up_y) else np.nan,
            "ctrl_F0_mean_substrate_z": r4(m_zf),
            "neg_ctrl_nonsubstrate_mean_z_Dshared": r4(float(np.nanmean(zd_ctrl))),
            "neg_ctrl_nonsubstrate_upregulated_pct": round(float((dd_ctrl > 0).mean() * 100.0), 2),
        })
    pp_gene_rows.append({
        "phosphatase_gene": "DUSP6",
        "family": "DUSP_PTP_DualSpec_Tyr_Family",
        "in_replogle_k562_gwps": False,
        "crispri_remaining_mrna_fold": np.nan,
        "n_cells": 0,
        "self_KDIR_z": np.nan,
        "substrate_mapping_source": "Absent_From_Raw_Weissman_K562_GWPS_and_RPE1_H5AD_Libraries (0 sgRNAs; 12 other DUSPs evaluated above)",
        "n_substrate_sites": len(erk_p38_jnk_loop),
        "mean_substrate_z_Dshared": np.nan,
        "mean_substrate_z_Ytotal": np.nan,
        "substrate_upregulated_pct_Dshared": np.nan,
        "substrate_upregulated_pct_Ytotal": np.nan,
        "ctrl_F0_mean_substrate_z": np.nan,
        "neg_ctrl_nonsubstrate_mean_z_Dshared": np.nan,
        "neg_ctrl_nonsubstrate_upregulated_pct": np.nan,
    })
    df_pp_genes = pd.DataFrame(pp_gene_rows)
    df_pp_genes.to_csv(out_dir / "site_level/SITE_LEVEL_4A_REPLOGLE_189_PHOSPHATASES.tsv", sep="\t", index=False)

    def eval_enz_group(genes_sub: Sequence[str], subs_dict: Mapping[str, Set[int]], group_lbl: str, role_lbl: str) -> Dict[str, Any]:
        pair_zd, pair_zy, pair_zf, pair_ctrl_zd = [], [], [], []
        gene_means_zd, gene_means_zy = [], []
        for g in genes_sub:
            if g not in gwps_g2i:
                continue
            s_set = subs_dict.get(g, set())
            if not s_set:
                continue
            li = r_to_local[gwps_g2i[g]]
            s_arr = np.array(sorted(s_set), dtype=np.int64)
            zd_v, zy_v, zf_v = sub_zD[li, s_arr], sub_zY[li, s_arr], sub_zF[li, s_arr]
            pair_zd.append(zd_v)
            pair_zy.append(zy_v)
            pair_zf.append(zf_v)
            gene_means_zd.append(float(np.nanmean(zd_v)))
            gene_means_zy.append(float(np.nanmean(zy_v)))
            rng_c = np.random.default_rng(abs(hash("ctrl_" + g)) % (2**31))
            ns_pool = np.setdiff1d(np.arange(33101, dtype=np.int64), s_arr)
            c_arr = rng_c.choice(ns_pool, size=len(s_arr), replace=False)
            pair_ctrl_zd.append(sub_zD[li, c_arr])

        all_zd = np.concatenate(pair_zd) if pair_zd else np.array([])
        all_zy = np.concatenate(pair_zy) if pair_zy else np.array([])
        all_zf = np.concatenate(pair_zf) if pair_zf else np.array([])
        all_cz = np.concatenate(pair_ctrl_zd) if pair_ctrl_zd else np.array([])
        n_p = len(all_zd)
        up_d = int((all_zd > 0).sum()) if n_p else 0
        up_y = int((all_zy > 0).sum()) if n_p else 0
        up_f = int((all_zf > 0).sum()) if n_p else 0
        up_c = int((all_cz > 0).sum()) if n_p else 0
        bp_two = float(stats.binomtest(up_d, n_p, 0.5, alternative="two-sided").pvalue) if n_p >= 5 else np.nan
        return {
            "perturbation_group": group_lbl,
            "causal_role": role_lbl,
            "n_subunits_total": len(genes_sub),
            "n_subunits_with_mapped_substrates": len(gene_means_zd),
            "n_enzyme_substrate_site_pairs": n_p,
            "mean_substrate_z_Dshared": r4(float(np.nanmean(all_zd))) if n_p else np.nan,
            "mean_substrate_z_Ytotal": r4(float(np.nanmean(all_zy))) if n_p else np.nan,
            "per_gene_mean_z_Dshared": r4(float(np.nanmean(gene_means_zd))) if gene_means_zd else np.nan,
            "substrate_upregulated_pct_Dshared": round(100.0 * up_d / n_p, 2) if n_p else np.nan,
            "substrate_downregulated_pct_Dshared": round(100.0 * (n_p - up_d) / n_p, 2) if n_p else np.nan,
            "substrate_upregulated_pct_Ytotal": round(100.0 * up_y / n_p, 2) if n_p else np.nan,
            "binomial_p_vs_50pct": bp_two,
            "ctrl_F0_upregulated_pct": round(100.0 * up_f / n_p, 2) if n_p else np.nan,
            "neg_ctrl_matched_nonsubstrate_mean_z": r4(float(np.nanmean(all_cz))) if n_p else np.nan,
            "neg_ctrl_matched_nonsubstrate_upregulated_pct": round(100.0 * up_c / n_p, 2) if n_p else np.nan,
        }

    pp_holo_only_sets = {g: pp_holo_subs[g][0] for g in pp_189_genes}
    pp_direct_only_sets = {g: (pp_direct_subs[g] - {j for j, ps in enumerate(bl_psym) if ps == g}) for g in pp_189_genes}
    eff_pp_189 = [g for g in pp_189_genes if float(fold_gwps[gwps_g2i[g]]) <= 0.70]

    t4a_rows = [
        eval_enz_group(pp_189_genes, pp_holo_only_sets, "All_189_Protein_Phosphatase_Subunits (Unfiltered)", "Target_Test (Expected Up > 50%)"),
        eval_enz_group(st_189, pp_holo_only_sets, f"PP1_PP2A_SerThr_Phosphatase_Family (n={len(st_189)})", "Ser/Thr_Family (Expected Up > 50%)"),
        eval_enz_group(tp_cands, pp_holo_only_sets, f"DUSP_PTP_DualSpec_Tyr_Family (n={len(tp_cands)}, incl. positive transducer PTPN11)", "DUSP_PTP_Family"),
        eval_enz_group(pp_189_genes, pp_direct_only_sets, "Direct_Subunit_Annotated_Phosphatases_Only (No Holoenzyme Projection)", "Strict_Direct_Substrates"),
        eval_enz_group(eff_pp_189, pp_holo_only_sets, "Effective_CRISPRi_Knockdowns_Only (Remaining mRNA <= 0.70)", "Knockdown_Verified_Sensitivity"),
        eval_enz_group(["PTEN"], pp_holo_only_sets, "Named_Highlight: PTEN (PIP3/AKT Brake)", "Single_Gene_Highlight"),
        eval_enz_group(["PPP2R1A"], pp_holo_only_sets, "Named_Highlight: PPP2R1A (PP2A Core Scaffold Brake)", "Single_Gene_Highlight"),
        eval_enz_group(["PPP2R1A"], pp_direct_only_sets, f"Named_Highlight: PPP2R1A_Direct_Substrates_Only ({len(pp_direct_only_sets['PPP2R1A'])} Sites)", "Single_Gene_Direct"),
        eval_enz_group([g for g in tp_cands if g.startswith("DUSP")], pp_holo_only_sets, "Named_Highlight: Expressed_DUSP_Family_in_K562 (12 DUSPs; DUSP6=0 sgRNAs in raw h5ad)", "DUSP_Highlight"),
        eval_enz_group(["PTPN11"], pp_holo_only_sets, "Named_Highlight: PTPN11 / SHP2 (Positive Upstream RAS-ERK Phosphatase)", "Single_Gene_Highlight"),
        eval_enz_group(kin_eval_genes, kin_subs_clean, f"Positive_Bidirectional_Control: {len(kin_eval_genes)}_Human_Protein_Kinase_Knockdowns", "Positive_Control (Expected Down > 50%, Up < 50%)"),
    ]
    pd.DataFrame(t4a_rows).to_csv(out_dir / "tables/TABLE4A_REPLOGLE_189_PHOSPHATASE_BIDIRECTIONAL.tsv", sep="\t", index=False)
    return t4a_rows, sub_zD[r_to_local[gwps_g2i["PTPN11"]]].copy(), emap_df


def replay_phosphatases(out_dir: Path) -> None:
    """Replay Table 4A directly from the frozen calibrated 33,101-site knockdown archive."""
    acc_to_gene: Dict[str, str] = {}
    uniprot_p = _resolve_uniprot_tsv(WS)
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes_bl = json.loads((bl_root / "inputs/axes.json").read_text(encoding="utf-8"))
    bl_skeys = [str(k) for k in axes_bl["site_keys"]]
    bl_psym = [str(s).upper() if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]) for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)]
    op_ac = pd.read_csv(WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    sym_pos_lookup: Dict[str, List[int]] = defaultdict(list)
    for j, (sk, sym) in enumerate(zip(bl_skeys, bl_psym)):
        for tok in sk.split(":", 1)[1].split("_"):
            sym_pos_lookup[f"{sym}:{tok}"].append(j)
    if len(bl_skeys) != 33101:
        raise ValueError("Expected 33,101 core sites")
    phosphatase_table(out_dir, bl_psym, sym_pos_lookup, op_ac)


if __name__ == "__main__":
    raise SystemExit(main())

# Note: Training-only rank-256 SVD/PPCA basis is computed via `scp2000.fit_ppca_basis_from_training_tumors(train_x, rank=256)` strictly on the 1,890 training primary tumors.
