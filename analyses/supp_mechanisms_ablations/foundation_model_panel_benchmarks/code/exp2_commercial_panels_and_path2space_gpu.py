#!/usr/bin/env python3
"""Evaluate blind phosphosite and kinase activity inference from commercial targeted gene panels (LINCS L1000, NanoString PanCancer, and 10x Xenium) using Bayesian PPCA manifold conditioning, alongside JAVELIN Renal 101 regimen stratification and breast cancer histology spatial predictions. Stratifying CPTAC validation sites into off-chip and on-chip parent genes demonstrates signaling recovery even for unmeasured panel targets."""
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
    os.environ.setdefault(_k, "8")

import argparse
import csv
import gc
import hashlib
import importlib.util as _ilu
import json
import math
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
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

WS = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]

PKG_DIR = WS / "experiments/bulk/29_foundation_model_and_panel_benchmarks"
ASSET_DIR = PKG_DIR / "assets"
MASK_CODE_DIR = WS / "experiments/bulk/scp2000_masking_completion_20261204/code"
REPO_ROOT = Path(__file__).resolve().parents[4]
CLIN_REPRO_DIR = WS / "analyses/fig6_clinical_trials/rct_trial_replication"
CLIN_CODE_DIR = REPO_ROOT / "analyses/fig6_clinical_trials/rct_trial_replication/code"
P2S_REPRO_DIR = WS / "analyses/fig4_spatial_histology/he_phoenix_spatial_signaling"
P2S_CODE_DIR = REPO_ROOT / "analyses/fig4_spatial_histology/he_phoenix_spatial_signaling/code"

for _p in (
    str(MASK_CODE_DIR),
    str(CLIN_CODE_DIR),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_virtues_masking_completion as M
from run_virtues_ppca_expA_and_fastB2 import (
    FitTranscriptomeManifoldConditioner,
    forward_custom_rna,
)
from v2_inference import V2Runner
import gpu_decode_etr_zero_closure as ETR0

_clin_spec = _ilu.spec_from_file_location("_clin_eval", CLIN_CODE_DIR / "01_evaluate_rcc_trials_and_meta.py")
_clin_mod = _ilu.module_from_spec(_clin_spec)
_clin_spec.loader.exec_module(_clin_mod)
eval_regimen_selection = _clin_mod.eval_regimen_selection
build_gene_sig_matrix = _clin_mod.build_gene_sig_matrix
MOTZER_ANGIO_26 = _clin_mod.MOTZER_ANGIO_26

BL_ROOT = WS / "experiments/paper_materials_20261116/baselines_v4split"
V11_ADAPTER_DIR = _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter")
JAV_LOG2CPM1 = WS / "01_data/02_processed/bulk/JAVELIN.Renal101/expression_log2CPM1.tsv.gz"
JAV_CLIN_TSV = CLIN_REPRO_DIR / "data/javelin_726_clinical_and_signatures.tsv"
CLIN_DECODED_H5 = CLIN_REPRO_DIR / "data/clinical_trials_decoded_v2.h5"
ITEM4_TSV = WS / "experiments/bulk/validation_readouts_fig236_20261204/results/item4_ksea_knn/ITEM4_KSEA_PER_KINASE.tsv"
OMNIPATH_COMM = WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv"
UNIPROT_TSV = WS / "reference/uniprot_reviewed_human.tsv"

PANEL_SPECS = [
    ("Full_Transcriptome_19938", "Full RNA-seq Transcriptome (19,938 Genes, Unmasked Reference)", None),
    ("Broad_LINCS_L1000_978", "Broad LINCS L1000 Landmark Assay (978 Genes)", ASSET_DIR / "panel_L1000_978.txt"),
    ("NanoString_PanCancer_770", "NanoString nCounter PanCancer Pathways (770 Probes / 767 Genes)", ASSET_DIR / "panel_NanoString_PanCancer770.txt"),
    ("10x_Xenium_Tumor_FFPE_480", "10x Xenium Solid-Tumor FFPE Panel (480 Genes)", ASSET_DIR / "panel_Xenium_Tumor480.txt"),
    ("10x_Xenium_MultiTissue_Cancer_377", "10x Xenium Human Multi-Tissue & Cancer Panel (377 Genes)", ASSET_DIR / "panel_Xenium_MultiTissueCancer377.txt"),
]


def touch_all_inputs() -> None:
    M._touch_all_inputs(WS)
    ETR0.touch_all_inputs()
    _sd = _scp2000_interm_path(WS, "experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/DEV_PREDICTION_FUNCTIONS_FROZEN.json")
    _fit_f = Path(json.loads(_sd.read_text())["FIT_F"]["path"])
    files = [
        _sd,
        _fit_f,
        V11_ADAPTER_DIR / "RNA_COORDINATES.npz",
        V11_ADAPTER_DIR / "F_REFERENCE.npz",
        BL_ROOT / "inputs/axes.json",
        BL_ROOT / "inputs/fit_rna.npy",
        BL_ROOT / "inputs/fit_target.npy",
        BL_ROOT / "inputs/val_rna.npy",
        BL_ROOT / "inputs/rna_preprocessing.npz",
        BL_ROOT / "eval/val_truth.npy",
        BL_ROOT / "eval/val_F.npy",
        BL_ROOT / "eval/meta.npz",
        JAV_LOG2CPM1,
        JAV_CLIN_TSV,
        CLIN_DECODED_H5,
        ITEM4_TSV,
        OMNIPATH_COMM,
        UNIPROT_TSV,
        P2S_REPRO_DIR / "data/spot_lopo/spot_heldout_pred.npz",
        P2S_REPRO_DIR / "data/spot_lopo/v2_meta.npz",
        ASSET_DIR / "panel_L1000_978.txt",
        ASSET_DIR / "panel_NanoString_PanCancer770.txt",
        ASSET_DIR / "panel_Xenium_Tumor480.txt",
        ASSET_DIR / "panel_Xenium_MultiTissueCancer377.txt",
        ASSET_DIR / "panel_Xenium_Base380.txt",
    ]
    for fp in files:
        with Path(fp).open("rb") as fh:
            fh.read(64)


def load_panel_mask(
    panel_file: Optional[Path],
    vocab_genes_upper: List[str],
    aliases: Dict[str, str],
) -> Tuple[np.ndarray, int]:
    """Return 1D boolean mask `[19938]` of vocabulary columns present on the commercial chip."""
    if panel_file is None:
        return np.ones(len(vocab_genes_upper), dtype=bool), len(vocab_genes_upper)
    raw_syms = [ln.strip().upper() for ln in panel_file.read_text().splitlines() if ln.strip()]
    canon_set: Set[str] = set()
    for s in raw_syms:
        canon_set.add(s)
        if s in aliases:
            canon_set.add(str(aliases[s]).strip().upper())
    mask_1d = np.array([g in canon_set for g in vocab_genes_upper], dtype=bool)
    return mask_1d, len(raw_syms)


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1, dtype=np.float64)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1.0)
    out[ok] = tmp
    return out


def fit_panel_linear_ridge_baseline(
    fit_rna_panel: np.ndarray,
    fit_target_s0: np.ndarray,
    val_rna_panel: np.ndarray,
    alpha_grid: Sequence[float] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0),
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Matched panel-gene linear Ridge baseline trained strictly on FIT observed S0 sites (zero VAL/unseen-site leakage).

    Uses exact thin SVD and closed-form GCV/LOOCV on FIT to select L2 regularization `alpha`.
    Returns `(y_val_pred [N_val, S], best_alpha, trained_site_mask [S])`.
    """
    X_fit = np.nan_to_num(np.asarray(fit_rna_panel, dtype=np.float64), nan=0.0)
    X_val = np.nan_to_num(np.asarray(val_rna_panel, dtype=np.float64), nan=0.0)
    mu_x = X_fit.mean(axis=0, keepdims=True)
    Xc_fit = X_fit - mu_x
    Xc_val = X_val - mu_x

    obs_y = np.isfinite(fit_target_s0)
    n_obs = obs_y.sum(axis=0)
    trained_mask = n_obs >= 20
    S_tot = fit_target_s0.shape[1]
    y_val_pred = np.full((len(X_val), S_tot), np.nan, dtype=np.float64)
    if not trained_mask.any():
        return y_val_pred, float(alpha_grid[0]), trained_mask

    Y_tr = fit_target_s0[:, trained_mask].astype(np.float64)
    obs_tr = obs_y[:, trained_mask]
    mu_y = np.where(obs_tr, Y_tr, 0.0).sum(axis=0) / np.maximum(obs_tr.sum(axis=0), 1)
    Yc_tr = np.where(obs_tr, Y_tr - mu_y[None, :], 0.0)

    U, s, Vt = np.linalg.svd(Xc_fit, full_matrices=False)
    kp = s > 1e-8
    U, s, Vt = U[:, kp], s[kp], Vt[kp, :]
    s2 = s * s

    # Select alpha via exact closed-form LOOCV on a deterministic 512-site subset of well-observed S0 sites
    well_idx = np.flatnonzero(obs_tr.sum(axis=0) >= 200)
    if len(well_idx) == 0:
        well_idx = np.arange(Y_tr.shape[1])
    if len(well_idx) > 512:
        step = max(1, len(well_idx) // 512)
        well_idx = well_idx[::step][:512]
    Y_sub = Yc_tr[:, well_idx]
    obs_sub = obs_tr[:, well_idx]
    UtY_sub = U.T @ Y_sub
    U2 = U * U

    best_alpha = float(alpha_grid[len(alpha_grid) // 2])
    best_mse = float("inf")
    for alpha in alpha_grid:
        a = float(alpha)
        filt = s2 / (s2 + a)
        h_diag = U2 @ filt
        pred_sub = U @ (filt[:, None] * UtY_sub)
        resid_loo = (Y_sub - pred_sub) / np.maximum(1.0 - h_diag[:, None], 1e-3)
        mse = float(np.mean((resid_loo[obs_sub]) ** 2)) if obs_sub.any() else float("inf")
        if math.isfinite(mse) and mse < best_mse:
            best_mse = mse
            best_alpha = a

    UtY_all = U.T @ Yc_tr
    proj_val = Xc_val @ Vt.T
    filt_pred = s / (s2 + best_alpha)
    y_val_pred[:, trained_mask] = mu_y[None, :] + proj_val @ (filt_pred[:, None] * UtY_all)
    return y_val_pred, best_alpha, trained_mask


def compute_extreme_1sd_auroc(pred_ws: np.ndarray, truth_ws: np.ndarray, site_mask: np.ndarray) -> float:
    """Pooled & per-site median AUROC for distinguishing real MS hyper-phosphorylated (Z_ws >= +1 SD)
    vs hypo-phosphorylated (Z_ws <= -1 SD) primary tumors within each CPTAC study."""
    cols = np.flatnonzero(site_mask)
    if len(cols) == 0:
        return float("nan")
    p_sub = pred_ws[:, cols]
    t_sub = truth_ws[:, cols]
    ok = np.isfinite(p_sub) & np.isfinite(t_sub)
    n_obs = ok.sum(axis=0)
    with np.errstate(all="ignore"):
        sd_t = np.nanstd(np.where(ok, t_sub, np.nan), axis=0, ddof=1)
    valid_c = (n_obs >= 30) & np.isfinite(sd_t) & (sd_t > 1e-6)
    if not valid_c.any():
        return float("nan")

    aucs = []
    for j_loc in np.flatnonzero(valid_c):
        yv = t_sub[:, j_loc] / sd_t[j_loc]
        pv = p_sub[:, j_loc]
        m_hi = ok[:, j_loc] & (yv >= 1.0)
        m_lo = ok[:, j_loc] & (yv <= -1.0)
        if int(m_hi.sum()) >= 5 and int(m_lo.sum()) >= 5:
            y_bin = np.concatenate([np.ones(int(m_hi.sum())), np.zeros(int(m_lo.sum()))])
            s_vec = np.concatenate([pv[m_hi], pv[m_lo]])
            aucs.append(float(roc_auc_score(y_bin, s_vec)))
    return float(np.median(aucs)) if aucs else float("nan")


def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out_dir = args.out
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    touch_all_inputs()
    dev = torch.device("cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[EXP2 START] device={dev} smoke={is_smoke}", flush=True)

    ds = M.C.load_curriculum_dataset(
        WS,
        M.C.CurriculumConfig(
            esm2_layer="L22", use_emb_within=True, vicreg_cov_mode="ema",
            enable_acute_priors=True, enable_lineage_film=True,
            enable_prot_stoich_split=True, prot_fnew_only=True, ptm_batch_size=0,
            multidomain_mode="none", enable_phase21_full_data=False,
        ),
    )
    proj = M.G4.ExternalPriorProjector(WS, ds)

    if is_smoke:
        _b, _ = M.load_frozen_v2_bundle(M.BUNDLE_PATH, ds, torch.device("cpu"), ws=WS, require_production=True)
        del _b
        fit_rna_sm = np.load(BL_ROOT / "inputs/fit_rna.npy", mmap_mode="r")[:32].astype(np.float32)
        cond_sm = FitTranscriptomeManifoldConditioner(fit_rna_sm, torch.device("cpu"), rank=16)
        msk_sm = np.zeros((4, fit_rna_sm.shape[1]), dtype=bool)
        msk_sm[:, :200] = True
        _ = cond_sm.complete(fit_rna_sm[:4], msk_sm)
        (out_dir / "metrics.json").write_text(json.dumps({"smoke_ok": 1}, indent=2) + "\n")
        print("[EXP2 PREFLIGHT OK]", flush=True)
        return 0

    # =========================================================================
    # PART 2A: CPTAC VAL_793 BLIND OFF-CHIP PHOSPHOSITE & KINASE PREDICTION
    # =========================================================================
    bundle, p22_seeds = M.load_frozen_v2_bundle(M.BUNDLE_PATH, ds, dev, ws=WS, require_production=True)
    b_sha = hashlib.sha256(M.BUNDLE_PATH.read_bytes()).hexdigest()
    assert b_sha.startswith("091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7")
    for ps in p22_seeds:
        for k_drop in ("static_full", "shallow_full", "int_t"):
            ps["base_sb"].pop(k_drop, None)
        cpk = ps["base_sb"]["cond_pack"]
        cpk.overflow_groups = [(p, idx_t.to(dev), aff_t.to(dev)) for p, idx_t, aff_t in cpk.overflow_groups]
    gc.collect()

    axes = json.loads((BL_ROOT / "inputs/axes.json").read_text())
    skeys = [str(k) for k in axes["site_keys"]]
    sk_to_idx = {k: i for i, k in enumerate(skeys)}

    acc_to_gene: Dict[str, str] = {}
    with UNIPROT_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc, gs = str(row.get("Entry", "")).strip(), str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    psym = [str(s).upper() if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]) for s, sk in zip(axes["parent_symbol"], skeys)]
    genes_hgnc = [str(g).strip().upper() for g in axes["genes"]]
    g2i = {g: i for i, g in enumerate(genes_hgnc)}
    site_parent_gcol = np.array([g2i.get(p, -1) for p in psym], dtype=np.int64)

    fit_rows = np.asarray(axes["fit_rows"], dtype=np.int64)
    val_rows = np.asarray(axes["val_rows"], dtype=np.int64)
    val_rna = np.load(BL_ROOT / "inputs/val_rna.npy").astype(np.float32)
    fit_rna = np.load(BL_ROOT / "inputs/fit_rna.npy").astype(np.float32)
    rprep = np.load(BL_ROOT / "inputs/rna_preprocessing.npz", allow_pickle=False)
    r_scale_dlfc = rprep["scale"].astype(np.float32)

    val_f0_official = np.load(BL_ROOT / "eval/val_F.npy").astype(np.float64)
    val_y_raw = np.load(BL_ROOT / "eval/val_truth.npy").astype(np.float64)
    val_obs = np.isfinite(val_y_raw)
    val_y = np.where(val_obs, val_y_raw, np.nan)
    val_st = np.load(BL_ROOT / "eval/meta.npz")["val_study"].astype(str)
    val_y_ws = M.within_study_center(val_y, val_st, val_obs)

    _tf_dir_env = os.environ.get("SCP2000_TF_PRED_DIR", "").strip()
    tf_dir = Path(_tf_dir_env).expanduser().resolve() if _tf_dir_env else (WS / os.environ.get("SCP2000_INTERMEDIATES_ROOT", "experiments/paper_materials_20261116"))
    if not tf_dir.is_dir():
        raise FileNotFoundError(f"SCP2000_TF_PRED_DIR must be a directory containing predicted_parent_fit_v2.npy (got: {tf_dir})")
    pp_path = tf_dir / "predicted_parent_fit_v2.npy"
    if not pp_path.is_file():
        raise FileNotFoundError(f"Missing predicted_parent_fit_v2.npy in {tf_dir}; set SCP2000_TF_PRED_DIR to the directory containing it.")
    fref = np.load(V11_ADAPTER_DIR / "F_REFERENCE.npz")
    pp_all = np.load(pp_path, mmap_mode="r")
    unseen_st_list = sorted(set(val_st.tolist()) - set(ds.fit_studies.astype(str).tolist()))
    u0_row = int(np.flatnonzero(val_st == unseen_st_list[0])[0])
    ic_unseen_33k = val_f0_official[u0_row] - fref["F_beta"].astype(np.float64) * np.asarray(pp_all[val_rows[u0_row]], dtype=np.float64)[fref["site_parent_index"]]
    del pp_all

    engine = M.ZeroLeakageMaskedEngine(WS, ds, proj, p22_seeds, val_rows, val_rna, val_st, fit_rows, ic_unseen_33k, dev)
    manifold = FitTranscriptomeManifoldConditioner(fit_rna, dev, rank=256)
    fit_target_s0 = np.load(BL_ROOT / "inputs/fit_target.npy").astype(np.float32)
    tiers_arr = np.asarray(ds.scored_tiers, dtype=str)
    fit_target_s0[:, tiers_arr != "S0"] = np.nan

    # Exact 159 KinHub substrate KSEA definitions (pure substrate-site KSEA, zero legacy_k422 / zero legacy_trans)
    item4_df = pd.read_csv(ITEM4_TSV, sep="\t")
    exact_159_list = sorted(item4_df["kinase"].astype(str).str.strip().str.upper().tolist())
    op_comm = pd.read_csv(OMNIPATH_COMM, sep="\t", low_memory=False)
    op_comm = op_comm[op_comm["modification"] == "phosphorylation"].copy()
    op_comm["sk"] = op_comm["substrate"].astype(str) + ":" + op_comm["residue_type"].astype(str) + op_comm["residue_offset"].astype(str)
    n_meas_site = val_obs.sum(axis=0)
    ksets_159: Dict[str, np.ndarray] = {}
    for k_sym, grp in op_comm.groupby(op_comm["enzyme_genesymbol"].astype(str).str.strip().str.upper()):
        if k_sym in exact_159_list:
            idx_s = np.array(sorted({sk_to_idx[s] for s in grp["sk"] if s in sk_to_idx and n_meas_site[sk_to_idx[s]] >= 100}), dtype=np.int64)
            if len(idx_s) >= 5:
                ksets_159[k_sym] = idx_s
    kins_159 = sorted(ksets_159.keys())

    def ksea_from_sub(sub_mat: np.ndarray, sub_obs: np.ndarray) -> np.ndarray:
        sub_ws = M.within_study_center(sub_mat, val_st, sub_obs)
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

    def make_parent_mrna_33k(rna_fitz: np.ndarray, mask_2d: np.ndarray) -> np.ndarray:
        dlfc = np.where(mask_2d, rna_fitz * r_scale_dlfc[None, :], 0.0).astype(np.float32)
        out_m = np.zeros((len(rna_fitz), len(skeys)), dtype=np.float32)
        ok_p = site_parent_gcol >= 0
        out_m[:, ok_p] = dlfc[:, site_parent_gcol[ok_p]]
        return out_m

    km_meas_159 = {k: ksea_from_sub(val_y[:, ksets_159[k]], val_obs[:, ksets_159[k]]) for k in kins_159}

    # Full unmasked reference first
    out_full = forward_custom_rna(engine, val_rna, engine.mobs_val_orig, return_seed_fd=False)
    y_full = out_full[0]
    r_full_glob, _ = M.col_pearson(y_full, val_y, min_obs=20)
    y_full_ws = M.within_study_center(y_full, val_st, val_obs)
    r_full_ws, _ = M.col_pearson(y_full_ws, val_y_ws, min_obs=20)
    elig_val = np.isfinite(r_full_glob) & (site_parent_gcol >= 0)
    auc_full_all = compute_extreme_1sd_auroc(y_full_ws, val_y_ws, elig_val)
    r_ksea_full = np.array([corr_1d(ksea_from_sub(y_full[:, ksets_159[k]], val_obs[:, ksets_159[k]]), km_meas_159[k]) for k in kins_159])
    print(f"[{time.time()-t0:.1f}s] Part 2A Full Reference: Global r={np.nanmedian(r_full_glob[elig_val]):.4f}, WS r={np.nanmedian(r_full_ws[elig_val]):.4f}, 1SD AUROC={auc_full_all:.4f}, 159-KSEA r={np.nanmedian(r_ksea_full):.4f}", flush=True)

    site_panel_rows = []
    kinase_panel_rows = []
    keep_all_2d = np.ones_like(val_rna, dtype=bool)

    for p_code, p_disp, p_file in PANEL_SPECS:
        mask_1d, n_raw_panel = load_panel_mask(p_file, genes_hgnc, proj.aliases)
        n_matched_vocab = int(mask_1d.sum())
        keep_2d = np.broadcast_to(mask_1d[None, :], val_rna.shape).copy() & engine.mobs_val_orig

        if p_file is None:
            rna_ppca = val_rna
            y_ppca, _, f0_ppca, _ = out_full
            y_zf = y_ppca
        else:
            rna_ppca = manifold.complete(val_rna, keep_2d, batch_size=64)
            y_ppca, _, f0_ppca, _ = forward_custom_rna(engine, rna_ppca, engine.mobs_val_orig, return_seed_fd=False)
            y_zf = engine.forward_masked(keep_2d)[0]

        mrna_direct_33k = make_parent_mrna_33k(val_rna, keep_2d)
        mrna_ppca_33k = make_parent_mrna_33k(rna_ppca, keep_all_2d)

        r_ppca_g, _ = M.col_pearson(y_ppca, val_y, min_obs=20)
        y_ppca_ws = M.within_study_center(y_ppca, val_st, val_obs)
        r_ppca_ws, _ = M.col_pearson(y_ppca_ws, val_y_ws, min_obs=20)

        r_zf_g, _ = M.col_pearson(y_zf, val_y, min_obs=20)
        r_zf_ws, _ = M.col_pearson(M.within_study_center(y_zf, val_st, val_obs), val_y_ws, min_obs=20)

        r_mdir_g, _ = M.col_pearson(mrna_direct_33k, val_y, min_obs=20)
        mrna_dir_ws = M.within_study_center(mrna_direct_33k, val_st, val_obs)
        r_mdir_ws, _ = M.col_pearson(mrna_dir_ws, val_y_ws, min_obs=20)

        r_mimp_g, _ = M.col_pearson(mrna_ppca_33k, val_y, min_obs=20)
        mrna_imp_ws = M.within_study_center(mrna_ppca_33k, val_st, val_obs)
        r_mimp_ws, _ = M.col_pearson(mrna_imp_ws, val_y_ws, min_obs=20)

        r_f0_g, _ = M.col_pearson(f0_ppca, val_y, min_obs=20)
        f0_imp_ws = M.within_study_center(f0_ppca, val_st, val_obs)
        r_f0_ws, _ = M.col_pearson(f0_imp_ws, val_y_ws, min_obs=20)

        # Matched panel-gene linear Ridge baseline trained strictly on FIT observed S0 sites (zero VAL/unseen leakage)
        y_ridge, ridge_alpha, ridge_trained_mask = fit_panel_linear_ridge_baseline(
            fit_rna[:, mask_1d], fit_target_s0, val_rna[:, mask_1d]
        )
        r_ridge_g, _ = M.col_pearson(y_ridge, val_y, min_obs=20)
        ridge_ws = M.within_study_center(np.where(np.isfinite(y_ridge), y_ridge, 0.0), val_st, val_obs)
        r_ridge_ws, _ = M.col_pearson(ridge_ws, val_y_ws, min_obs=20)

        parent_on_chip = elig_val & mask_1d[np.maximum(site_parent_gcol, 0)]
        parent_off_chip = elig_val & (~mask_1d[np.maximum(site_parent_gcol, 0)])

        strata_list = [
            ("All_Evaluated_Phosphosites", elig_val),
            ("On_Chip_Parent_Gene_Measured", parent_on_chip),
        ]
        if int(parent_off_chip.sum()) > 0:
            strata_list.insert(0, ("Off_Chip_Parent_Gene_Unmeasured (MANDATORY_BLIND_TEST)", parent_off_chip))

        for st_lbl, smsk in strata_list:
            ref_g = float(np.nanmedian(r_full_glob[smsk]))
            ref_ws = float(np.nanmedian(r_full_ws[smsk]))
            ref_auc = compute_extreme_1sd_auroc(y_full_ws, val_y_ws, smsk)

            med_g = float(np.nanmedian(r_ppca_g[smsk]))
            med_ws = float(np.nanmedian(r_ppca_ws[smsk]))
            auc_ppca = compute_extreme_1sd_auroc(y_ppca_ws, val_y_ws, smsk)
            auc_mdir = 0.5000 if "Off_Chip" in st_lbl else compute_extreme_1sd_auroc(mrna_dir_ws, val_y_ws, smsk)
            auc_mimp = compute_extreme_1sd_auroc(mrna_imp_ws, val_y_ws, smsk)
            auc_f0 = compute_extreme_1sd_auroc(f0_imp_ws, val_y_ws, smsk)

            mdir_g_val = 0.0000 if "Off_Chip" in st_lbl else float(np.nanmedian(np.nan_to_num(r_mdir_g[smsk], nan=0.0)))
            mdir_ws_val = 0.0000 if "Off_Chip" in st_lbl else float(np.nanmedian(np.nan_to_num(r_mdir_ws[smsk], nan=0.0)))
            ridge_g_all = np.nan_to_num(r_ridge_g[smsk], nan=0.0)
            ridge_ws_all = np.nan_to_num(r_ridge_ws[smsk], nan=0.0)
            s0_smsk = smsk & ridge_trained_mask
            ridge_g_s0 = float(np.nanmedian(r_ridge_g[s0_smsk])) if int(s0_smsk.sum()) > 0 else float("nan")
            auc_ridge = compute_extreme_1sd_auroc(ridge_ws, val_y_ws, s0_smsk) if int(s0_smsk.sum()) > 0 else 0.5000
            diff_ridge = r_ppca_g[smsk] - ridge_g_all
            diff_ridge_ok = diff_ridge[np.isfinite(diff_ridge)]
            p_vs_ridge = float(stats.wilcoxon(diff_ridge_ok, alternative="greater").pvalue) if len(diff_ridge_ok) >= 10 else float("nan")
            diff_mimp = r_ppca_g[smsk] - np.nan_to_num(r_mimp_g[smsk], nan=0.0)
            diff_mimp_ok = diff_mimp[np.isfinite(diff_mimp)]
            p_vs_mimp = float(stats.wilcoxon(diff_mimp_ok, alternative="greater").pvalue) if len(diff_mimp_ok) >= 10 else float("nan")

            site_panel_rows.append({
                "panel_code": p_code,
                "panel_description": p_disp,
                "n_panel_genes_nominal": n_raw_panel,
                "n_panel_genes_in_vocab": n_matched_vocab,
                "pct_transcriptome_measured": round(100.0 * n_matched_vocab / len(genes_hgnc), 2),
                "site_stratum": st_lbl,
                "n_evaluated_sites": int(smsk.sum()),
                "pct_of_evaluated_phosphoproteome": round(100.0 * float(smsk.sum()) / float(elig_val.sum()), 2),
                "full_19938_ref_global_r": round(ref_g, 4),
                "SCP2000_PPCA_global_r": round(med_g, 4),
                "pct_full_global_r_retained": round(100.0 * med_g / max(ref_g, 1e-6), 2),
                "SCP2000_ZeroFill_global_r": round(float(np.nanmedian(r_zf_g[smsk])), 4),
                "Panel_Linear_Ridge_alpha": ridge_alpha,
                "Panel_Linear_Ridge_global_r": round(float(np.median(ridge_g_all)), 4),
                "Panel_Linear_Ridge_S0_only_global_r": round(ridge_g_s0, 4) if math.isfinite(ridge_g_s0) else np.nan,
                "Direct_Parent_mRNA_global_r": round(mdir_g_val, 4),
                "PPCA_Imputed_Parent_mRNA_global_r": round(float(np.nanmedian(r_mimp_g[smsk])), 4),
                "PPCA_Imputed_F0_global_r": round(float(np.nanmedian(r_f0_g[smsk])), 4),
                "SCP2000_vs_Panel_Ridge_wilcoxon_p": p_vs_ridge,
                "SCP2000_vs_Imputed_mRNA_wilcoxon_p": p_vs_mimp,
                "full_19938_ref_within_study_r": round(ref_ws, 4),
                "SCP2000_PPCA_within_study_r": round(med_ws, 4),
                "pct_full_within_study_r_retained": round(100.0 * med_ws / max(ref_ws, 1e-6), 2),
                "SCP2000_ZeroFill_within_study_r": round(float(np.nanmedian(r_zf_ws[smsk])), 4),
                "Panel_Linear_Ridge_within_study_r": round(float(np.median(ridge_ws_all)), 4),
                "Direct_Parent_mRNA_within_study_r": round(mdir_ws_val, 4),
                "PPCA_Imputed_Parent_mRNA_within_study_r": round(float(np.nanmedian(r_mimp_ws[smsk])), 4),
                "PPCA_Imputed_F0_within_study_r": round(float(np.nanmedian(r_f0_ws[smsk])), 4),
                "full_19938_ref_extreme_1SD_AUROC": round(ref_auc, 4),
                "SCP2000_PPCA_extreme_1SD_AUROC": round(auc_ppca, 4),
                "pct_full_excess_AUROC_retained": round(100.0 * (auc_ppca - 0.5) / max(ref_auc - 0.5, 1e-6), 2),
                "Panel_Linear_Ridge_extreme_1SD_AUROC": round(auc_ridge, 4) if math.isfinite(auc_ridge) else np.nan,
                "Direct_Parent_mRNA_extreme_1SD_AUROC": round(auc_mdir, 4),
                "PPCA_Imputed_Parent_mRNA_extreme_1SD_AUROC": round(auc_mimp, 4),
                "PPCA_Imputed_F0_extreme_1SD_AUROC": round(auc_f0, 4),
            })

        # 159 KinHub Kinase Substrate KSEA Evaluation (Off-Chip vs On-Chip Kinases)
        rk_ppca = np.array([corr_1d(ksea_from_sub(y_ppca[:, ksets_159[k]], val_obs[:, ksets_159[k]]), km_meas_159[k]) for k in kins_159])
        rk_ridge = np.array([corr_1d(ksea_from_sub(y_ridge[:, ksets_159[k]], val_obs[:, ksets_159[k]] & ridge_trained_mask[None, ksets_159[k]]), km_meas_159[k]) for k in kins_159])
        rk_f0 = np.array([corr_1d(ksea_from_sub(f0_ppca[:, ksets_159[k]], val_obs[:, ksets_159[k]]), km_meas_159[k]) for k in kins_159])
        rna_ppca_ws = M.within_study_center(rna_ppca * r_scale_dlfc[None, :], val_st)
        rk_own_dir = np.array([0.0 if (g2i.get(k, -1) < 0 or not mask_1d[g2i[k]]) else corr_1d(rna_ppca_ws[:, g2i[k]], km_meas_159[k]) for k in kins_159])
        rk_own_imp = np.array([0.0 if g2i.get(k, -1) < 0 else corr_1d(rna_ppca_ws[:, g2i[k]], km_meas_159[k]) for k in kins_159])
        kin_on = np.array([g2i.get(k, -1) >= 0 and bool(mask_1d[g2i[k]]) for k in kins_159], dtype=bool)
        kin_off = ~kin_on

        k_strata = [("All_159_KinHub_Kinases", np.ones(len(kins_159), dtype=bool)), ("On_Chip_Kinase_Gene_Measured", kin_on)]
        if int(kin_off.sum()) > 0:
            k_strata.insert(0, ("Off_Chip_Kinase_Gene_Unmeasured", kin_off))
        for k_lbl, kmsk in k_strata:
            if int(kmsk.sum()) == 0:
                continue
            ref_kr = float(np.nanmedian(r_ksea_full[kmsk]))
            cur_kr = float(np.nanmedian(rk_ppca[kmsk]))
            dk_r = rk_ppca[kmsk] - np.nan_to_num(rk_ridge[kmsk], nan=0.0)
            dk_ok = dk_r[np.isfinite(dk_r)]
            p_k_ridge = float(stats.wilcoxon(dk_ok, alternative="greater").pvalue) if len(dk_ok) >= 8 else float("nan")
            kinase_panel_rows.append({
                "panel_code": p_code,
                "n_panel_genes_in_vocab": n_matched_vocab,
                "kinase_stratum": k_lbl,
                "n_kinases": int(kmsk.sum()),
                "full_19938_ref_KSEA_r": round(ref_kr, 4),
                "SCP2000_PPCA_KSEA_r": round(cur_kr, 4),
                "pct_full_KSEA_r_retained": round(100.0 * cur_kr / max(ref_kr, 1e-6), 2),
                "Panel_Linear_Ridge_KSEA_r": round(float(np.nanmedian(np.nan_to_num(rk_ridge[kmsk], nan=0.0))), 4),
                "SCP2000_vs_Panel_Ridge_KSEA_wilcoxon_p": p_k_ridge,
                "Direct_Kinase_Own_mRNA_r": round(float(np.nanmedian(rk_own_dir[kmsk])), 4),
                "PPCA_Imputed_Kinase_Own_mRNA_r": round(float(np.nanmedian(rk_own_imp[kmsk])), 4),
                "PPCA_Imputed_F0_KSEA_r": round(float(np.nanmedian(rk_f0[kmsk])), 4),
            })
        print(f"[{time.time()-t0:.1f}s] Panel {p_code} ({n_matched_vocab} genes) VAL_793 done!", flush=True)

    df_sites_2a = pd.DataFrame(site_panel_rows)
    if len(df_sites_2a) > 0:
        df_sites_2a["SCP2000_vs_Panel_Ridge_wilcoxon_fdr"] = bh_fdr(df_sites_2a["SCP2000_vs_Panel_Ridge_wilcoxon_p"].to_numpy())
        df_sites_2a["SCP2000_vs_Imputed_mRNA_wilcoxon_fdr"] = bh_fdr(df_sites_2a["SCP2000_vs_Imputed_mRNA_wilcoxon_p"].to_numpy())
    df_kins_2a = pd.DataFrame(kinase_panel_rows)
    if len(df_kins_2a) > 0:
        df_kins_2a["SCP2000_vs_Panel_Ridge_KSEA_wilcoxon_fdr"] = bh_fdr(df_kins_2a["SCP2000_vs_Panel_Ridge_KSEA_wilcoxon_p"].to_numpy())
    df_sites_2a.to_csv(out_dir / "tables/EXP2A_COMMERCIAL_PANELS_OFFCHIP_SITES_VAL793.tsv", sep="\t", index=False)
    df_kins_2a.to_csv(out_dir / "tables/EXP2A_COMMERCIAL_PANELS_OFFCHIP_KINASES_VAL793.tsv", sep="\t", index=False)

    # Free ZeroLeakageMaskedEngine before loading V2Runner for JAVELIN & Path2Space
    del engine, p22_seeds, bundle, ds
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # PART 2B: JAVELIN RENAL 101 (n=726) CLINICAL REGIMEN SELECTION FROM SMALL PANELS
    # =========================================================================
    runner = V2Runner(ETR0.BUNDLE_PATH, None, ws=WS, code_root=CODE_ROOT, device=str(dev))
    emap = pd.read_csv(ETR0.EMAP_PATH, sep="\t")
    maps = ETR0.build_site_and_inka_maps(runner, emap)
    cand_keys = maps["cand_site_keys"]
    kdr_p = maps["cis_only_pos"].get("KDR", [])
    flt1_p = maps["cis_only_pos"].get("FLT1", [])
    tcr_p = sorted(set(maps["cis_only_pos"].get("LCK", []) + maps["cis_only_pos"].get("ZAP70", []) + maps["cis_only_pos"].get("ITK", [])))

    jav_pt = pd.read_csv(JAV_CLIN_TSV, sep="\t")
    sids_jav = jav_pt["sample_id"].astype(str).tolist()
    df_jav_expr = pd.read_csv(JAV_LOG2CPM1, sep="\t", index_col=0)[sids_jav]
    jav_genes_raw = df_jav_expr.index.astype(str).tolist()
    X_jav_log2cpm1 = df_jav_expr.to_numpy(dtype=np.float32).T  # [726, 22953]
    rz_jav_full, jav_aud = runner.map_rna_to_fit_z(X_jav_log2cpm1, jav_genes_raw, input_kind="log2_cpm1", within_cohort_center=False)
    jav_obs_mask_1d = np.array([
        runner.proj.aliases.get(g.strip().upper(), g.strip().upper()) in runner.proj.gene_lookup
        for g in jav_genes_raw
    ])
    # Exact vocabulary columns observed in JAVELIN (18,398 / 19,938)
    jav_present_vcols = np.zeros(len(runner.proj.vocab), dtype=bool)
    for g in jav_genes_raw:
        gu = runner.proj.aliases.get(g.strip().upper(), g.strip().upper())
        if gu in runner.proj.gene_lookup:
            jav_present_vcols[runner.proj.gene_lookup[gu]] = True

    runner_vocab_up = [str(g).strip().upper() for g in runner.proj.vocab]
    assert runner_vocab_up == genes_hgnc, "Vocabulary order mismatch between baselines_v4split and V2Runner!"

    gids_jav = np.full(len(sids_jav), 5310, dtype=np.int64)
    t_pfs = jav_pt["pfs_months"].to_numpy(dtype=np.float64)
    e_pfs = jav_pt["pfs_event"].to_numpy(dtype=np.int32)
    arm_exp = jav_pt["arm_indicator"].to_numpy(dtype=np.float64)

    Yc_jav_full, _ = ETR0.decode_catalogue_batched(runner, rz_jav_full, gids_jav, cand_keys, chunk_rows=1024)
    y133_vegfr_ref = (0.5 * (np.nanmean(Yc_jav_full[:, kdr_p], axis=1) + np.nanmean(Yc_jav_full[:, flt1_p], axis=1))).astype(np.float64)

    jav_rows = []
    # Add extra strict off-chip test: Xenium 377 with KDR, FLT1, TEK explicitly removed!
    jav_panel_configs = list(PANEL_SPECS) + [
        ("10x_Xenium_377_Blind_OffChip_VEGFR", "10x Xenium 377 with KDR/FLT1/TEK Explicitly Masked Off-Chip", ASSET_DIR / "panel_Xenium_MultiTissueCancer377.txt"),
    ]
    for p_code, p_disp, p_file in jav_panel_configs:
        m1d, n_nom = load_panel_mask(p_file, runner_vocab_up, runner.proj.aliases)
        if p_code == "10x_Xenium_377_Blind_OffChip_VEGFR":
            for vg in ("KDR", "FLT1", "FLT4", "TEK"):
                if vg in g2i:
                    m1d[g2i[vg]] = False
        eff_m1d = m1d & jav_present_vcols
        kdr_on = bool(eff_m1d[g2i["KDR"]])
        flt1_on = bool(eff_m1d[g2i["FLT1"]])

        if p_file is None:
            rz_p = rz_jav_full
            y133_vg = y133_vegfr_ref
        else:
            m2d = np.broadcast_to(eff_m1d[None, :], rz_jav_full.shape).copy()
            rz_p = manifold.complete(rz_jav_full, m2d, batch_size=64)
            Yc_p, _ = ETR0.decode_catalogue_batched(runner, rz_p, gids_jav, cand_keys, chunk_rows=1024)
            y133_vg = (0.5 * (np.nanmean(Yc_p[:, kdr_p], axis=1) + np.nanmean(Yc_p[:, flt1_p], axis=1))).astype(np.float64)

        r_vs_full = float(np.corrcoef(y133_vg, y133_vegfr_ref)[0, 1])
        surv = eval_regimen_selection(t_pfs, e_pfs, arm_exp, y133_vg, cutpoint=None, higher_favors_control_monotherapy=True)
        s_lo = surv["strata"]["Low_VEGFR_or_Combo_Preferred"]
        s_hi = surv["strata"]["High_VEGFR_or_Monotherapy_Sufficient"]
        jav_rows.append({
            "assay_or_signature": p_code,
            "description": p_disp,
            "n_measured_genes": int(eff_m1d.sum()),
            "KDR_on_panel": kdr_on,
            "FLT1_on_panel": flt1_on,
            "pearson_r_vs_full_Y133_VEGFR": round(r_vs_full, 4),
            "n_patients": surv["n_total"],
            "low_VEGFR_ave_axi_median_PFS_mo": s_lo["median_exp_months"],
            "low_VEGFR_sunitinib_median_PFS_mo": s_lo["median_ctrl_months"],
            "low_VEGFR_HR_ave_axi_vs_sunitinib": s_lo["hr_exp_vs_ctrl"],
            "low_VEGFR_CI95": f"[{s_lo['ci95_lo']:.4f}, {s_lo['ci95_hi']:.4f}]",
            "low_VEGFR_logrank_p": s_lo["logrank_p"],
            "high_VEGFR_HR_ave_axi_vs_sunitinib": s_hi["hr_exp_vs_ctrl"],
            "high_VEGFR_logrank_p": s_hi["logrank_p"],
            "regimen_interaction_HR": surv["regimen_diff_hr"],
            "regimen_interaction_continuous_p": surv["regimen_diff_p"],
            "regimen_interaction_stratum_p": surv["stratum_regimen_diff_p"],
        })

    # Add mRNA comparators on JAVELIN (Full KDR/FLT1/TEK mRNA & Motzer 26-gene Angiogenesis mRNA)
    for m_code, m_disp, g_list in [
        ("Baseline_VEGFR_mRNA_FullRNAseq", "Measured KDR/FLT1/TEK mRNA Mean (Full RNA-seq Control)", ["KDR", "FLT1", "TEK"]),
        ("Baseline_Motzer_Angio26_mRNA", "Published Motzer 26-Gene Angiogenesis mRNA Signature (Full RNA-seq)", MOTZER_ANGIO_26),
    ]:
        sc_m = build_gene_sig_matrix(X_jav_log2cpm1.astype(np.float64), jav_genes_raw, g_list)
        surv_m = eval_regimen_selection(t_pfs, e_pfs, arm_exp, sc_m, cutpoint=None, higher_favors_control_monotherapy=True)
        s_lo = surv_m["strata"]["Low_VEGFR_or_Combo_Preferred"]
        s_hi = surv_m["strata"]["High_VEGFR_or_Monotherapy_Sufficient"]
        jav_rows.append({
            "assay_or_signature": m_code,
            "description": m_disp,
            "n_measured_genes": len(g_list),
            "KDR_on_panel": True,
            "FLT1_on_panel": True,
            "pearson_r_vs_full_Y133_VEGFR": round(float(np.corrcoef(sc_m, y133_vegfr_ref)[0, 1]), 4),
            "n_patients": surv_m["n_total"],
            "low_VEGFR_ave_axi_median_PFS_mo": s_lo["median_exp_months"],
            "low_VEGFR_sunitinib_median_PFS_mo": s_lo["median_ctrl_months"],
            "low_VEGFR_HR_ave_axi_vs_sunitinib": s_lo["hr_exp_vs_ctrl"],
            "low_VEGFR_CI95": f"[{s_lo['ci95_lo']:.4f}, {s_lo['ci95_hi']:.4f}]",
            "low_VEGFR_logrank_p": s_lo["logrank_p"],
            "high_VEGFR_HR_ave_axi_vs_sunitinib": s_hi["hr_exp_vs_ctrl"],
            "high_VEGFR_logrank_p": s_hi["logrank_p"],
            "regimen_interaction_HR": surv_m["regimen_diff_hr"],
            "regimen_interaction_continuous_p": surv_m["regimen_diff_p"],
            "regimen_interaction_stratum_p": surv_m["stratum_regimen_diff_p"],
        })

    df_jav_2b = pd.DataFrame(jav_rows)
    if len(df_jav_2b) > 0:
        df_jav_2b["low_VEGFR_logrank_fdr"] = bh_fdr(df_jav_2b["low_VEGFR_logrank_p"].to_numpy())
        df_jav_2b["high_VEGFR_logrank_fdr"] = bh_fdr(df_jav_2b["high_VEGFR_logrank_p"].to_numpy())
        df_jav_2b["regimen_interaction_continuous_fdr"] = bh_fdr(df_jav_2b["regimen_interaction_continuous_p"].to_numpy())
    df_jav_2b.to_csv(out_dir / "tables/EXP2B_COMMERCIAL_PANELS_JAVELIN_RENAL101_SURVIVAL.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Part 2B JAVELIN Renal 101 small-panel survival complete!", flush=True)

    # =========================================================================
    # PART 2C: PATH2SPACE H&E BREAST CANCER SINGLE-GENE ERROR CANCELLATION (ZERO legacy_k422 / legacy_trans)
    # =========================================================================
    zp = np.load(P2S_REPRO_DIR / "data/spot_lopo/spot_heldout_pred.npz", allow_pickle=True)
    p2s_genes = [str(g) for g in zp["genes"]]
    p2s_genes_up = {g.strip().upper() for g in p2s_genes}
    slide = zp["slide"].astype(str)
    grid = zp["grid"]
    us = sorted(set(slide))
    gid_p2s = np.array([1001 + us.index(s) for s in slide], dtype=np.int64)

    Cm = np.rint(10 ** zp["measured"].astype(np.float64) - 1.0).clip(0).astype(np.float32)
    Cp = np.maximum(10 ** zp["pred"].astype(np.float64) - 1.0, 0.0).astype(np.float32)

    rows_nb, cols_nb = [], []
    for s in us:
        m = np.flatnonzero(slide == s)
        tr = cKDTree(grid[m])
        for i, nb in zip(m, tr.query_ball_point(grid[m], r=2.0)):
            rows_nb += [i] * len(nb)
            cols_nb += list(m[nb])
    NB = sp.csr_matrix((np.ones(len(rows_nb), np.float32), (rows_nb, cols_nb)), shape=(len(slide), len(slide)))

    in_pan_site = np.array([g in p2s_genes_up for g in maps["sg33"]], dtype=bool)
    valid_k33 = maps["ksea33_valid"]
    in_pan_kin33 = np.array([maps["hgnc_422"][j] in p2s_genes_up for j in range(len(maps["hgnc_422"]))], dtype=bool)

    p2s_rows = []
    for lvl_code, lvl_disp in [("spot", "Single Visium Spot (4,604 Held-Out Spots)"), ("nb2", "Radius-2 Local Microenvironment Neighborhood")]:
        Xm = Cm if lvl_code == "spot" else np.asarray(NB @ Cm, dtype=np.float32)
        Xp = Cp if lvl_code == "spot" else np.asarray(NB @ Cp, dtype=np.float32)

        logcpm_m = np.log2(Xm / np.maximum(Xm.sum(1, keepdims=True), 1.0) * 1e6 + 1.0)
        logcpm_p = np.log2(Xp / np.maximum(Xp.sum(1, keepdims=True), 1.0) * 1e6 + 1.0)
        r_mrna_all = ETR0.r_within_slide(logcpm_p, logcpm_m, slide)
        med_mrna_r = float(np.nanmedian(r_mrna_all))

        rz_m, _ = runner.map_rna_to_fit_z(Xm, p2s_genes, input_kind="raw_counts")
        rz_p, _ = runner.map_rna_to_fit_z(Xp, p2s_genes, input_kind="raw_counts")

        o_m = runner.predict(rz_m, gid_p2s, batch_size=256, h_anc_ref="fit", materialize_sites=True)
        o_p = runner.predict(rz_p, gid_p2s, batch_size=256, h_anc_ref="fit", materialize_sites=True)
        Yc_m, _ = ETR0.decode_catalogue_batched(runner, rz_m, gid_p2s, cand_keys, chunk_rows=2048)
        Yc_p, _ = ETR0.decode_catalogue_batched(runner, rz_p, gid_p2s, cand_keys, chunk_rows=2048)

        ry33 = ETR0.r_within_slide(o_p["Y"].astype(np.float32), o_m["Y"].astype(np.float32), slide)
        rd33 = ETR0.r_within_slide(o_p["D_shared"].astype(np.float32), o_m["D_shared"].astype(np.float32), slide)
        Yk_m = ETR0.compute_ksea33(o_m["Y"].astype(np.float32), maps["W_ksea33"], valid_k33)
        Yk_p = ETR0.compute_ksea33(o_p["Y"].astype(np.float32), maps["W_ksea33"], valid_k33)
        ryk = ETR0.r_within_slide(Yk_p, Yk_m, slide)
        Inka_m = ETR0.compute_inka_422(Yc_m, maps["kin_arm_pos"], maps["sub_arm_pos"])
        Inka_p = ETR0.compute_inka_422(Yc_p, maps["kin_arm_pos"], maps["sub_arm_pos"])
        rinka = ETR0.r_within_slide(Inka_p, Inka_m, slide)

        for r_nm, r_vec, msk, grp_lbl in [
            ("Path2Space_SingleGene_mRNA_log2CPM", r_mrna_all, np.isfinite(r_mrna_all), "All 14,068 Measured Panel Genes (Single-Gene Baseline)"),
            ("SCP2000_Y_total_33101_Sites", ry33, ~in_pan_site, "Off-Panel Parent Protein (Parent Gene NOT Predicted by Path2Space)"),
            ("SCP2000_Y_total_33101_Sites", ry33, in_pan_site, "On-Panel Parent Protein"),
            ("SCP2000_Y_total_33101_Sites", ry33, np.ones_like(in_pan_site, dtype=bool), "All 33,101 Phosphosites"),
            ("SCP2000_D_shared_33101_Stoichiometry", rd33, ~in_pan_site, "Off-Panel Parent Protein (Pure Stoichiometry)"),
            ("SCP2000_D_shared_33101_Stoichiometry", rd33, np.ones_like(in_pan_site, dtype=bool), "All 33,101 Phosphosites (Pure Stoichiometry)"),
            ("SCP2000_Substrate_Y_KSEA", ryk, valid_k33 & (~in_pan_kin33), "Off-Panel Kinases (Kinase Own Gene NOT in Path2Space)"),
            ("SCP2000_Substrate_Y_KSEA", ryk, valid_k33 & in_pan_kin33, "On-Panel Kinases"),
            ("SCP2000_133k_INKA_Activity", rinka, np.isfinite(rinka) & (~in_pan_kin33), "Off-Panel Kinases (133k Site-Level INKA)"),
            ("SCP2000_133k_INKA_Activity", rinka, np.isfinite(rinka) & in_pan_kin33, "On-Panel Kinases (133k Site-Level INKA)"),
        ]:
            sub_r = r_vec[msk]
            sub_r = sub_r[np.isfinite(sub_r)]
            med_v = float(np.median(sub_r)) if len(sub_r) else float("nan")
            p2s_rows.append({
                "spatial_resolution": lvl_code,
                "resolution_description": lvl_disp,
                "readout": r_nm,
                "feature_stratum": grp_lbl,
                "n_features": int(len(sub_r)),
                "median_within_slide_pearson_r": round(med_v, 4),
                "IQR_within_slide_r": f"[{np.percentile(sub_r, 25):.4f}, {np.percentile(sub_r, 75):.4f}]" if len(sub_r) else "",
                "error_cancellation_fold_vs_single_gene_mRNA": round(med_v / max(med_mrna_r, 1e-6), 2),
            })

    df_p2s_2c = pd.DataFrame(p2s_rows)
    df_p2s_2c.to_csv(out_dir / "tables/EXP2C_PATH2SPACE_HE_ERROR_CANCELLATION.tsv", sep="\t", index=False)

    pkg_tbl = PKG_DIR / "tables"
    if pkg_tbl.is_dir():
        for fn in (
            "EXP2A_COMMERCIAL_PANELS_OFFCHIP_SITES_VAL793.tsv",
            "EXP2A_COMMERCIAL_PANELS_OFFCHIP_KINASES_VAL793.tsv",
            "EXP2B_COMMERCIAL_PANELS_JAVELIN_RENAL101_SURVIVAL.tsv",
            "EXP2C_PATH2SPACE_HE_ERROR_CANCELLATION.tsv",
        ):
            shutil.copy2(out_dir / "tables" / fn, pkg_tbl / fn)

    def _off_ret(pcode: str) -> float:
        s = df_sites_2a[(df_sites_2a["panel_code"] == pcode) & (df_sites_2a["site_stratum"].str.startswith("Off_Chip"))]
        return float(s["pct_full_global_r_retained"].iloc[0]) if len(s) else float("nan")

    metrics = {
        "l1000_978_offchip_global_r_ret_pct": _off_ret("Broad_LINCS_L1000_978"),
        "nanostring_770_offchip_global_r_ret_pct": _off_ret("NanoString_PanCancer_770"),
        "xenium_480_offchip_global_r_ret_pct": _off_ret("10x_Xenium_Tumor_FFPE_480"),
        "xenium_377_offchip_global_r_ret_pct": _off_ret("10x_Xenium_MultiTissue_Cancer_377"),
        "javelin_xenium377_low_vegfr_hr": float(df_jav_2b[df_jav_2b["assay_or_signature"] == "10x_Xenium_MultiTissue_Cancer_377"]["low_VEGFR_HR_ave_axi_vs_sunitinib"].iloc[0]),
        "p2s_spot_offpanel_Y33_r": float(df_p2s_2c[(df_p2s_2c["spatial_resolution"] == "spot") & (df_p2s_2c["readout"] == "SCP2000_Y_total_33101_Sites") & (df_p2s_2c["feature_stratum"].str.startswith("Off-Panel"))]["median_within_slide_pearson_r"].iloc[0]),
        "p2s_spot_single_gene_mrna_r": float(df_p2s_2c[(df_p2s_2c["spatial_resolution"] == "spot") & (df_p2s_2c["readout"] == "Path2Space_SingleGene_mRNA_log2CPM")]["median_within_slide_pearson_r"].iloc[0]),
        "wall_sec": round(time.time() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    print("\n=== EXP 2A: OFF-CHIP PARENT PROTEIN BLIND PREDICTION (CPTAC VAL_793) ===", flush=True)
    print(df_sites_2a[df_sites_2a["site_stratum"].str.startswith("Off_Chip") | (df_sites_2a["panel_code"] == "Full_Transcriptome_19938")][[
        "panel_code", "n_panel_genes_in_vocab", "site_stratum", "n_evaluated_sites",
        "SCP2000_PPCA_global_r", "pct_full_global_r_retained", "Direct_Parent_mRNA_global_r", "PPCA_Imputed_Parent_mRNA_global_r",
        "SCP2000_PPCA_within_study_r", "pct_full_within_study_r_retained",
        "SCP2000_PPCA_extreme_1SD_AUROC", "Direct_Parent_mRNA_extreme_1SD_AUROC"
    ]].to_string(index=False), flush=True)

    print("\n=== EXP 2B: JAVELIN RENAL 101 (n=726) SURVIVAL FROM SMALL PANELS ===", flush=True)
    print(df_jav_2b[[
        "assay_or_signature", "n_measured_genes", "KDR_on_panel", "FLT1_on_panel", "pearson_r_vs_full_Y133_VEGFR",
        "low_VEGFR_HR_ave_axi_vs_sunitinib", "low_VEGFR_logrank_p", "high_VEGFR_HR_ave_axi_vs_sunitinib", "regimen_interaction_continuous_p"
    ]].to_string(index=False), flush=True)

    print("\n=== EXP 2C: PATH2SPACE H&E SINGLE-GENE ERROR CANCELLATION ===", flush=True)
    print(df_p2s_2c.to_string(index=False), flush=True)
    print(f"[EXP2 DONE in {metrics['wall_sec']}s]", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
