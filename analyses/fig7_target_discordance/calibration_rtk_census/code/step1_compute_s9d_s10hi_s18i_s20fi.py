#!/usr/bin/env python3
"""Runs four supplementary validation modules using uncentered single-precision predictions from the frozen ensemble: training k-nearest-neighbor baselines on held-out CPTAC tumors (n=793), three-seed uncertainty and isotonic calibration with reliability bins and expected calibration error, a pan-cancer screen of 58 human receptor tyrosine kinases for mRNA-phosphoprotein decoupling, and 18-cohort leave-one-cohort-out anti-VEGF bypass robustness analyses."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file, resolve_server_intermediate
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
    os.environ[_k] = "12"

from collections import defaultdict
import csv
import gc
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq_mod
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold
import torch

warnings.filterwarnings("ignore")
torch.set_num_threads(12)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/fig1_fig7_supp_s9d_s10hi_s18i_s20fi_20261201")))
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables"

for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_atlas_v2_shard import V2AtlasEngine, sha256_file, EXPECTED_BUNDLE_SHA256
from step8_run_fgfr1_meta_and_forest import (
    dersimonian_laird_meta,
    cox_continuous_and_median,
    binary_nonresponse_or,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.phase22_post_backbone import (
    ForwardDrugPerturbationHead,
    encode_drug_target_vector,
    build_named_enzyme_vocab_and_substrate_matrix,
)
from shared_program.phase24_sc_drug_and_rtk import encode_universal_signor_drug_vector

BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"


def colwise_pearson(pred: np.ndarray, truth: np.ndarray, min_obs: int = 10) -> np.ndarray:
    """Exact per-column Pearson r across columns with >= min_obs finite pairs."""
    n_c = pred.shape[1]
    out = np.full(n_c, np.nan, dtype=np.float64)
    for c0 in range(0, n_c, 4096):
        c1 = min(c0 + 4096, n_c)
        P = pred[:, c0:c1].astype(np.float64)
        T = truth[:, c0:c1].astype(np.float64)
        M = np.isfinite(P) & np.isfinite(T)
        cnt = M.sum(axis=0)
        ok = cnt >= min_obs
        if not ok.any():
            continue
        Pm = P[:, ok]
        Tm = T[:, ok]
        Mm = M[:, ok]
        nc = cnt[ok]
        mp = np.where(Mm, Pm, 0.0).sum(axis=0) / nc
        mt = np.where(Mm, Tm, 0.0).sum(axis=0) / nc
        dp = np.where(Mm, Pm - mp[None, :], 0.0)
        dt = np.where(Mm, Tm - mt[None, :], 0.0)
        vp = (dp * dp).sum(axis=0)
        vt = (dt * dt).sum(axis=0)
        gd = (vp > 1e-12) & (vt > 1e-12)
        sub_r = np.full(Pm.shape[1], np.nan, dtype=np.float64)
        sub_r[gd] = (dp[:, gd] * dt[:, gd]).sum(axis=0) / np.sqrt(vp[gd] * vt[gd])
        out_slice = out[c0:c1]
        out_slice[ok] = sub_r
        out[c0:c1] = out_slice
    return out


def rowwise_pearson(pred: np.ndarray, truth: np.ndarray, min_obs: int = 50) -> np.ndarray:
    """Exact per-row (per-sample) Pearson r across observed sites."""
    n_r = pred.shape[0]
    out = np.full(n_r, np.nan, dtype=np.float64)
    for r0 in range(0, n_r, 128):
        r1 = min(r0 + 128, n_r)
        P = pred[r0:r1].astype(np.float64)
        T = truth[r0:r1].astype(np.float64)
        M = np.isfinite(P) & np.isfinite(T)
        cnt = M.sum(axis=1)
        ok = cnt >= min_obs
        if not ok.any():
            continue
        Pm = P[ok]
        Tm = T[ok]
        Mm = M[ok]
        nr = cnt[ok]
        mp = np.where(Mm, Pm, 0.0).sum(axis=1) / nr
        mt = np.where(Mm, Tm, 0.0).sum(axis=1) / nr
        dp = np.where(Mm, Pm - mp[:, None], 0.0)
        dt = np.where(Mm, Tm - mt[:, None], 0.0)
        vp = (dp * dp).sum(axis=1)
        vt = (dt * dt).sum(axis=1)
        gd = (vp > 1e-12) & (vt > 1e-12)
        sub_r = np.full(Pm.shape[0], np.nan, dtype=np.float64)
        sub_r[gd] = (dp[gd] * dt[gd]).sum(axis=1) / np.sqrt(vp[gd] * vt[gd])
        out_slice = out[r0:r1]
        out_slice[ok] = sub_r
        out[r0:r1] = out_slice
    return out


# =============================================================================
# MODULE 1: FIG. S9d — Training Nearest-Neighbor Reference Baseline (k=1,5,20)
# =============================================================================
def run_module_s9d() -> Dict[str, Any]:
    t0 = time.time()
    print("[Fig. S9d] Computing training kNN (k=1, 5, 20) reference baselines on VAL_793...", flush=True)
    fit_in = dict(np.load(
        resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"),
        allow_pickle=True,
    ))
    fit_rna = fit_in["rna"].astype(np.float32)  # (1890, 19938)
    fit_mask = fit_in["ptm_mask"].astype(bool)  # (1890, 33101)
    fit_site_cnt = fit_mask.sum(axis=0)
    fit_site_mean = np.where(
        fit_site_cnt > 0,
        np.where(fit_mask, fit_in["ptm"].astype(np.float64), 0.0).sum(axis=0) / np.maximum(fit_site_cnt, 1),
        0.0,
    ).astype(np.float32)

    val_rna = np.load(ROOT / "experiments/paper_materials_20261116/baselines_v4split/inputs/val_rna.npy").astype(np.float32)
    with h5py.File(next((c for c in [ROOT / "analyses/fig1_atlas_benchmarks/cptac_dream_benchmark/data/cptac_dream_aligned_matrices.h5", ROOT / "release/repro_20261130/01_main_table_cptac_dream/data/cptac_dream_aligned_matrices.h5"] if c.is_file()), ROOT / "analyses/fig1_atlas_benchmarks/cptac_dream_benchmark/data/cptac_dream_aligned_matrices.h5"), "r") as hf:
        v2_val = hf["val793/SCP2000_v2"][:].astype(np.float32)
        y_val = hf["val793/Y_raw"][:].astype(np.float32)
        ms_prot_val = hf["val793/MS_Protein_Measured"][:].astype(np.float32)
        pred_prot_val = hf["val793/RNA_Predicted_Parent_Protein"][:].astype(np.float32)
        mrna_val = hf["val793/Parent_Gene_mRNA"][:].astype(np.float32)
        val_studies = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["val793/val_study"][:]])
        skeys = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["site_keys"][:]])

    vr_c = val_rna - val_rna.mean(axis=1, keepdims=True)
    fr_c = fit_rna - fit_rna.mean(axis=1, keepdims=True)
    vr_n = vr_c / np.maximum(np.linalg.norm(vr_c, axis=1, keepdims=True), 1e-8)
    fr_n = fr_c / np.maximum(np.linalg.norm(fr_c, axis=1, keepdims=True), 1e-8)
    sim_mat = vr_n @ fr_n.T
    nn_order = np.argsort(-sim_mat, axis=1)

    def build_knn_pred(idx_mat: np.ndarray, fill_unobs_with_fit_mean: bool = True) -> np.ndarray:
        out = np.empty_like(v2_val)
        ptm_zero = np.where(fit_mask, fit_in["ptm"].astype(np.float32), 0.0)
        msk_f = fit_mask.astype(np.float32)
        for r0 in range(0, len(idx_mat), 64):
            r1 = min(r0 + 64, len(idx_mat))
            nb = idx_mat[r0:r1]
            num = ptm_zero[nb].sum(axis=1)
            den = msk_f[nb].sum(axis=1)
            if fill_unobs_with_fit_mean:
                pred_b = np.where(den > 0, num / np.maximum(den, 1.0), fit_site_mean[None, :])
                pred_b[:, fit_site_cnt == 0] = 0.0
            else:
                pred_b = np.where(den > 0, num / np.maximum(den, 1.0), np.nan)
            out[r0:r1] = pred_b.astype(np.float32)
        return out

    knn_1 = build_knn_pred(nn_order[:, :1], fill_unobs_with_fit_mean=True)
    knn_5 = build_knn_pred(nn_order[:, :5], fill_unobs_with_fit_mean=True)
    knn_20 = build_knn_pred(nn_order[:, :20], fill_unobs_with_fit_mean=True)
    knn_20_raw = build_knn_pred(nn_order[:, :20], fill_unobs_with_fit_mean=False)

    rng = np.random.default_rng(42)
    rand_idx_5 = rng.integers(0, len(fit_rna), size=(len(val_rna), 5))
    rand_knn_5 = build_knn_pred(rand_idx_5, fill_unobs_with_fit_mean=True)

    obs_cnt_val = np.isfinite(y_val).sum(axis=0)
    y_var_val = np.nanvar(y_val, axis=0)
    eval_all = obs_cnt_val >= 10
    hvs_thr = np.nanpercentile(y_var_val[eval_all], 75.0)
    eval_hvs = eval_all & (y_var_val >= hvs_thr)
    eval_seen = eval_all & (fit_site_cnt > 0)
    eval_unseen = eval_all & (fit_site_cnt == 0)

    r_site_v2 = colwise_pearson(v2_val, y_val, min_obs=10)
    r_samp_v2 = rowwise_pearson(v2_val, y_val, min_obs=50)

    arms = [
        ("SCP2000_Predicted_Phospho", "Primary_Model", v2_val),
        ("Train_kNN_k1", "kNN_Reference_Baseline", knn_1),
        ("Train_kNN_k5", "kNN_Reference_Baseline", knn_5),
        ("Train_kNN_k20", "kNN_Reference_Baseline", knn_20),
        ("Train_kNN_k20_Unimputed", "kNN_Reference_Sensitivity", knn_20_raw),
        ("RNA_Predicted_Parent_Protein", "Pathway_Protein_Baseline", pred_prot_val),
        ("Measured_MS_Parent_Protein", "Positive_Biological_Benchmark", ms_prot_val),
        ("Random_Train_Mean_k5", "Negative_Control", rand_knn_5),
    ]

    summary_rows = []
    samp_dict: Dict[str, np.ndarray] = {"sample_idx": np.arange(len(val_rna)), "study": val_studies, "r_sample_model": np.round(r_samp_v2, 5)}
    site_r_store: Dict[str, np.ndarray] = {"v2": r_site_v2}

    for arm_name, role, mat in arms:
        rs = colwise_pearson(mat, y_val, min_obs=10)
        is_knn_like = arm_name.startswith("Train_kNN") or arm_name.startswith("Random_")
        rs_zeroed = np.where(np.isfinite(rs), rs, np.where(eval_all & is_knn_like, 0.0, np.nan))
        ri = rowwise_pearson(mat, y_val, min_obs=50)
        site_r_store[arm_name] = rs_zeroed
        samp_dict[f"r_sample_{arm_name}"] = np.round(ri, 5)
        if arm_name != "SCP2000_Predicted_Phospho":
            samp_dict[f"delta_r_sample_vs_{arm_name}"] = np.round(r_samp_v2 - ri, 5)

        for scope_name, smask in [
            ("All_Evaluable_Sites (n>=10)", eval_all),
            ("High_Variance_Sites_Top25pct", eval_hvs),
            ("FIT_Seen_Sites", eval_seen),
            ("FIT_Unseen_ZeroShot_Sites", eval_unseen),
        ]:
            ok_pair = smask & np.isfinite(r_site_v2) & np.isfinite(rs_zeroed)
            v_m = r_site_v2[ok_pair]
            v_b = rs_zeroed[ok_pair]
            diff_s = v_m - v_b
            if arm_name == "SCP2000_Predicted_Phospho":
                p_wil_s, pct_win_s = np.nan, np.nan
            else:
                nz = np.abs(diff_s) > 1e-12
                p_wil_s = float(stats.wilcoxon(diff_s[nz]).pvalue) if nz.sum() >= 10 else 1.0
                pct_win_s = 100.0 * float((diff_s > 0).mean())

            ri_sub_m = rowwise_pearson(v2_val[:, smask], y_val[:, smask], min_obs=20)
            ri_sub_b = rowwise_pearson(mat[:, smask], y_val[:, smask], min_obs=20)
            if scope_name == "FIT_Unseen_ZeroShot_Sites" and is_knn_like:
                ri_sub_b = np.where(np.isfinite(ri_sub_m), 0.0, np.nan)
            ok_sp = np.isfinite(ri_sub_m) & np.isfinite(ri_sub_b)
            diff_i = ri_sub_m[ok_sp] - ri_sub_b[ok_sp]
            if arm_name == "SCP2000_Predicted_Phospho" or len(diff_i) < 10:
                p_wil_i, pct_win_i = np.nan, np.nan
            else:
                nz_i = np.abs(diff_i) > 1e-12
                p_wil_i = float(stats.wilcoxon(diff_i[nz_i]).pvalue) if nz_i.sum() >= 10 else 1.0
                pct_win_i = 100.0 * float((diff_i > 0).mean())

            summary_rows.append({
                "site_scope": scope_name,
                "method": arm_name,
                "role": role,
                "n_sites_evaluated": int(ok_pair.sum()),
                "site_r_median": round(float(np.median(v_b)), 4),
                "site_r_mean": round(float(np.mean(v_b)), 4),
                "site_r_iqr25": round(float(np.percentile(v_b, 25)), 4),
                "site_r_iqr75": round(float(np.percentile(v_b, 75)), 4),
                "paired_delta_site_r_median": round(float(np.median(diff_s)), 4),
                "paired_delta_site_r_mean": round(float(np.mean(diff_s)), 4),
                "paired_delta_site_r_iqr25": round(float(np.percentile(diff_s, 25)), 4),
                "paired_delta_site_r_iqr75": round(float(np.percentile(diff_s, 75)), 4),
                "pct_sites_model_gt_baseline": round(pct_win_s, 2) if np.isfinite(pct_win_s) else np.nan,
                "wilcoxon_p_site_delta": p_wil_s,
                "n_tumors_evaluated": int(ok_sp.sum()),
                "sample_r_median": round(float(np.median(ri_sub_b[ok_sp])), 4) if ok_sp.any() else np.nan,
                "sample_r_mean": round(float(np.mean(ri_sub_b[ok_sp])), 4) if ok_sp.any() else np.nan,
                "paired_delta_sample_r_median": round(float(np.median(diff_i)), 4) if ok_sp.any() else np.nan,
                "paired_delta_sample_r_mean": round(float(np.mean(diff_i)), 4) if ok_sp.any() else np.nan,
                "pct_tumors_model_gt_baseline": round(pct_win_i, 2) if np.isfinite(pct_win_i) else np.nan,
                "wilcoxon_p_sample_delta": p_wil_i,
            })

    rs_mrna = colwise_pearson(mrna_val, y_val, min_obs=10)
    ri_mrna = rowwise_pearson(mrna_val, y_val, min_obs=50)
    ok_m = eval_all & np.isfinite(r_site_v2) & np.isfinite(rs_mrna)
    ok_mi = np.isfinite(r_samp_v2) & np.isfinite(ri_mrna)
    pd.DataFrame([{
        "site_scope": "All_Evaluable_Sites (n>=10)",
        "method": "Single_Gene_Parent_mRNA",
        "n_sites_evaluated": int(ok_m.sum()),
        "site_r_median": round(float(np.median(rs_mrna[ok_m])), 4),
        "paired_delta_site_r_median": round(float(np.median(r_site_v2[ok_m] - rs_mrna[ok_m])), 4),
        "wilcoxon_p_site_delta": float(stats.wilcoxon(r_site_v2[ok_m] - rs_mrna[ok_m]).pvalue),
        "n_tumors_evaluated": int(ok_mi.sum()),
        "sample_r_median": round(float(np.median(ri_mrna[ok_mi])), 4),
        "paired_delta_sample_r_median": round(float(np.median(r_samp_v2[ok_mi] - ri_mrna[ok_mi])), 4),
        "wilcoxon_p_sample_delta": float(stats.wilcoxon(r_samp_v2[ok_mi] - ri_mrna[ok_mi]).pvalue),
    }]).to_csv(TBL_DIR / "SUPP_TABLE_S9D_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)

    df_s9d = pd.DataFrame(summary_rows)
    df_s9d.to_csv(TBL_DIR / "TABLE_S9D_KNN_REFERENCE_BASELINE_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(samp_dict).to_csv(TBL_DIR / "TABLE_S9D_SAMPLE_PAIRED_DELTAS_793.tsv", sep="\t", index=False)

    np.savez_compressed(
        CACHE_DIR / "s9d_plot_arrays.npz",
        eval_all=eval_all,
        eval_unseen=eval_unseen,
        r_site_v2=r_site_v2.astype(np.float32),
        r_site_knn1=site_r_store["Train_kNN_k1"].astype(np.float32),
        r_site_knn5=site_r_store["Train_kNN_k5"].astype(np.float32),
        r_site_knn20=site_r_store["Train_kNN_k20"].astype(np.float32),
        r_site_rand5=site_r_store["Random_Train_Mean_k5"].astype(np.float32),
        r_site_msprot=site_r_store["Measured_MS_Parent_Protein"].astype(np.float32),
        r_samp_v2=r_samp_v2.astype(np.float32),
        r_samp_knn1=samp_dict["r_sample_Train_kNN_k1"].astype(np.float32),
        r_samp_knn5=samp_dict["r_sample_Train_kNN_k5"].astype(np.float32),
        r_samp_knn20=samp_dict["r_sample_Train_kNN_k20"].astype(np.float32),
        r_samp_rand5=samp_dict["r_sample_Random_Train_Mean_k5"].astype(np.float32),
        top1_sim=sim_mat[np.arange(len(val_rna)), nn_order[:, 0]].astype(np.float32),
    )
    print(f"[Fig. S9d] Done in {time.time()-t0:.1f}s\n" +
          df_s9d[df_s9d["site_scope"] == "All_Evaluable_Sites (n>=10)"][
              ["method", "site_r_median", "paired_delta_site_r_median", "pct_sites_model_gt_baseline", "sample_r_median", "paired_delta_sample_r_median"]
          ].to_string(index=False), flush=True)
    return {"fit_site_cnt": fit_site_cnt, "skeys": skeys}


# =============================================================================
# MODULE 2: FIG. S10h & S10i — 3-Seed Isotonic Confidence Calibration & A/B/C ECE
# =============================================================================
def compute_ece_and_bins(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10, lo: float = 0.5, hi: float = 1.0) -> Tuple[float, pd.DataFrame]:
    edges = np.linspace(lo, hi, n_bins + 1)
    n_tot = len(y_true)
    ece = 0.0
    rows = []
    for b in range(n_bins):
        if b < n_bins - 1:
            m = (p_pred >= edges[b]) & (p_pred < edges[b + 1])
        else:
            m = (p_pred >= edges[b]) & (p_pred <= edges[b + 1] + 1e-9)
        cnt = int(m.sum())
        if cnt > 0:
            acc = float(y_true[m].mean())
            conf = float(p_pred[m].mean())
            ece += (cnt / n_tot) * abs(acc - conf)
        else:
            acc, conf = np.nan, np.nan
        rows.append({
            "bin_idx": b + 1,
            "bin_lo": round(float(edges[b]), 3),
            "bin_hi": round(float(edges[b + 1]), 3),
            "n_obs": cnt,
            "frac_obs": round(cnt / max(n_tot, 1), 5),
            "mean_pred_confidence": round(conf, 4) if np.isfinite(conf) else np.nan,
            "empirical_directional_acc": round(acc, 4) if np.isfinite(acc) else np.nan,
            "abs_cal_gap": round(abs(acc - conf), 4) if np.isfinite(acc) else np.nan,
        })
    return float(ece), pd.DataFrame(rows)


@torch.no_grad()
def run_module_s10hi(fit_site_cnt: np.ndarray) -> None:
    from shared_program import curriculum as C
    from shared_program.phase21_upgrades import _parse_decryptm_modified_peptide_sites
    from shared_program.scripts.run_v2_final_release_eval import build_cptac_split_priors_dp_gids, load_frozen_v2_bundle
    from shared_program.scripts.run_phase22_23_unified_pipeline import predict_unified_seed

    t0 = time.time()
    print("[Fig. S10h,i] Computing exact 3-seed uncertainty & isotonic calibration on DEV_475, VAL_793 & decryptM Held-Out...", flush=True)

    fit_freq = (fit_site_cnt.astype(np.float32) / 1890.0).clip(0.0, 1.0)
    axes_bl = json.loads((ROOT / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
    gene_to_vcol = {str(g).strip().upper(): i for i, g in enumerate(axes_bl["genes"])}
    uniprot_p = resolve_reference_file("uniprot_reviewed_human.tsv", ROOT)
    acc_to_gene: Dict[str, str] = {}
    acc_to_seq: Dict[str, str] = {}
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="	"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            seq = str(row.get("Sequence", "")).strip()
            if acc and seq:
                acc_to_seq[acc] = seq
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    bl_psym = [str(s).strip().upper() if str(s).strip() else acc_to_gene.get(str(sk).split(":")[0], "") for s, sk in zip(axes_bl["parent_symbol"], axes_bl["site_keys"])]
    parent_vcols = np.array([gene_to_vcol.get(sym, -1) for sym in bl_psym], dtype=np.int64)

    sval_df = pd.read_csv(
        ROOT / "experiments/bulk/task_block1_real_phospho_causal_20261130/site_level/SITE_LEVEL_1_2_3_VAL793_ALL33101.tsv.gz",
        sep="\t", usecols=["site_index", "is_kinase_activation_loop_exact", "is_kinase_tloop_interval"],
    ).sort_values("site_index")
    is_tloop = (sval_df["is_kinase_activation_loop_exact"].astype(bool) | sval_df["is_kinase_tloop_interval"].astype(bool)).to_numpy(dtype=bool)

    seed_cache = CACHE_DIR / "s10hi_3seed_dev_val_decryptm_v2.npz"
    if seed_cache.is_file():
        zc = dict(np.load(seed_cache, allow_pickle=True))
        dev_y, dev_sd, dev_truth, dev_rna = zc["dev_y"], zc["dev_sd"], zc["dev_truth"], zc["dev_rna"]
        val_y, val_sd, val_truth, val_rna = zc["val_y"], zc["val_sd"], zc["val_truth"], zc["val_rna"]
        dech_y, dech_sd, dech_truth, dech_rna = zc["dech_y"], zc["dech_sd"], zc["dech_truth"], zc["dech_rna"]
        decp_y, decp_sd, decp_truth, decp_rna = zc["decp_y"], zc["decp_sd"], zc["decp_truth"], zc["decp_rna"]
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ds = C.load_curriculum_dataset(
            ROOT,
            C.CurriculumConfig(
                esm2_layer="L22", use_emb_within=True, vicreg_cov_mode="ema",
                enable_acute_priors=True, enable_lineage_film=True,
                enable_prot_stoich_split=True, prot_fnew_only=True, ptm_batch_size=0,
                multidomain_mode="none", enable_phase21_full_data=False,
            ),
        )
        proj = G4.ExternalPriorProjector(ROOT, ds)
        bundle, p22_seeds = load_frozen_v2_bundle(BUNDLE_PATH, ds, dev, ws=ROOT, require_production=True)

        # 1. Exact 3-seed decode on DEV_475
        dev_rna = ds.dev_rna.astype(np.float32)
        dev_truth = np.where(ds.dev_mask.astype(bool), ds.dev_ptm.astype(np.float32), np.nan)
        dev_seeds = [
            predict_unified_seed(
                ps, ds, ds.dev_rna, ds.dev_priors, ds.dev_delta_protein, ds.dev_F0, ds.dev_group_ids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )["Y"].astype(np.float32)
            for ps in p22_seeds
        ]
        dev_st_arr = np.stack(dev_seeds, axis=0)
        dev_y = dev_st_arr.mean(axis=0)
        dev_sd = dev_st_arr.std(axis=0, ddof=1)

        # 2. Exact 3-seed decode on blind CPTAC VAL_793
        bl_root = ROOT / "experiments/paper_materials_20261116/baselines_v4split"
        val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
        val_f0 = np.load(bl_root / "eval/val_F.npy").astype(np.float32)
        with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
            val_st = zm["val_study"].astype(str)
        with h5py.File(next((c for c in [ROOT / "analyses/fig1_atlas_benchmarks/cptac_dream_benchmark/data/cptac_dream_aligned_matrices.h5", ROOT / "release/repro_20261130/01_main_table_cptac_dream/data/cptac_dream_aligned_matrices.h5"] if c.is_file()), ROOT / "analyses/fig1_atlas_benchmarks/cptac_dream_benchmark/data/cptac_dream_aligned_matrices.h5"), "r") as hf:
            val_truth = hf["val793/Y_raw"][:].astype(np.float32)
            v2_ref = hf["val793/SCP2000_v2"][:].astype(np.float32)
        val_pri, val_dp, val_gids = build_cptac_split_priors_dp_gids(ROOT, ds, proj, val_rna, val_st)
        val_seeds = [
            predict_unified_seed(
                ps, ds, val_rna, val_pri, val_dp, val_f0, val_gids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )["Y"].astype(np.float32)
            for ps in p22_seeds
        ]
        val_st_arr = np.stack(val_seeds, axis=0)
        val_y = val_st_arr.mean(axis=0)
        val_sd = val_st_arr.std(axis=0, ddof=1)
        max_diff_ref = float(np.nanmax(np.abs(val_y - v2_ref)))
        print(f"  [Check] Exact 3-seed ensemble vs VAL_793 aligned H5 max_abs_diff = {max_diff_ref:.3e}", flush=True)

        # 3A. Exact 3-seed drug perturbation on 34 STRICTLY HELD-OUT decryptM experiments (PXD037285: A431, A549, BT-474 & DecryptM_R4)
        s4d_mod = G4._load_mod("_s4d_cal", G4.AGY_STEP4D)
        with h5py.File(s4d_mod.RNA_H5, "r") as rf:
            dm_mids = [str(x) for x in rf["sample_id"].asstr()[:]]
            dm_q = rf["rna_reference_quantile"][:].astype(np.float32)
        mid_to_row = {m: i for i, m in enumerate(dm_mids)}
        name_to_mid: Dict[str, str] = {}
        for fn_m in ("CCLE_DEDUP.tsv", "POOL197_MODELID_MAP.tsv", "HELD45_MODELID_MAP.tsv"):
            fp_m = ROOT / "experiments/atlas/v2_m1_input_bindings_20261123" / fn_m
            if fp_m.is_file():
                dfm = pd.read_csv(fp_m, sep="\t")
                cn_col = "StrippedCellLineName" if "StrippedCellLineName" in dfm.columns else ("canonical_name" if "canonical_name" in dfm.columns else dfm.columns[1])
                for _, r in dfm.iterrows():
                    mid = str(r["ModelID"]).strip()
                    sn = re.sub(r"[^A-Z0-9]", "", str(r[cn_col]).upper())
                    if mid.startswith("ACH-") and sn and mid in mid_to_row:
                        name_to_mid.setdefault(sn, mid)

        pool_df = pd.read_csv(ROOT / "experiments/bulk/stage2c_data_pack_20261120/pool/DECRYPTM_POOL.tsv", sep="\t")
        held_df = pool_df[pool_df["pool_status"] != "pool"].copy()
        aliases_cl = {"HELA013": "HELA", "BT474": "BT474", "MDAMB175VII": "MDAMB175VII"}
        cl_needed = sorted({aliases_cl.get(re.sub(r"[^A-Z0-9]", "", str(c).upper()), re.sub(r"[^A-Z0-9]", "", str(c).upper())) for c in held_df["cell_line"]})
        cl_rows_q, cl_ok = [], []
        for cl in cl_needed:
            if cl in name_to_mid:
                cl_rows_q.append(dm_q[mid_to_row[name_to_mid[cl]]])
                cl_ok.append(cl)
        q_mat = np.stack(cl_rows_q, axis=0)
        rz_mat = proj.quantile_to_fit_z(q_mat, within_cohort_center=False)
        cl_gids = np.full(len(cl_ok), 1955, dtype=np.int64)
        pri_mat, dp_mat = proj.build_priors_and_dp(rz_mat, cl_gids)
        fref_24 = dict(np.load(resolve_server_intermediate(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/F_REFERENCE.npz"), allow_pickle=False))
        raw_dp_24, _, _ = C._predict_rna_proteins(ROOT, rz_mat, proj.rna_keys)
        f0_mat_24 = (fref_24["F_mean"][None, :] + fref_24["F_beta"][None, :] * raw_dp_24[:, fref_24["site_parent_index"]]).astype(np.float32)
        st_seeds_all = [
            predict_unified_seed(
                ps, ds, rz_mat, pri_mat, dp_mat, f0_mat_24, cl_gids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            for ps in p22_seeds
        ]
        cl_steady: Dict[str, Tuple[np.ndarray, List[Dict[str, Any]]]] = {}
        for i_c, cl in enumerate(cl_ok):
            st_seeds = [
                {k: (v[i_c:i_c+1] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(cl_ok) else v) for k, v in so.items()}
                for so in st_seeds_all
            ]
            cl_steady[cl] = (rz_mat[i_c].astype(np.float32), st_seeds)

        enzyme_names = list(bundle["enzyme_names_422"])
        signor_graph = bundle.get("signor_graph")
        scored_lookup = {str(k): i for i, k in enumerate(ds.scored_site_keys)}

        hy_list, hsd_list, htr_list, hrna_list = [], [], [], []
        for curves_rel, grp_c in held_df.groupby("curves_file"):
            c_path = ROOT / "01_data/phospho_perturbation/raw/PXD037285" / str(curves_rel)
            if not c_path.is_file():
                continue
            exp_to_meta = {str(r["experiment"]).strip(): r for _, r in grp_c.iterrows()}
            want_cols = {"Experiment", "Sequence", "Modified sequence", "Leading proteins"} | {f"TMT Channel Ratio {k}" for k in range(1, 12)}
            cdf = pd.read_csv(c_path, sep="\t", usecols=lambda c: c in want_cols, low_memory=False)
            cdf = cdf[cdf["Experiment"].astype(str).isin(exp_to_meta.keys())]
            rat_cols = [f"TMT Channel Ratio {k}" for k in range(1, 12) if f"TMT Channel Ratio {k}" in cdf.columns]

            for exp_id, edf in cdf.groupby("Experiment"):
                meta_r = exp_to_meta[str(exp_id)]
                drug = str(meta_r["drug"]).strip()
                cl_norm = aliases_cl.get(re.sub(r"[^A-Z0-9]", "", str(meta_r["cell_line"]).upper()), re.sub(r"[^A-Z0-9]", "", str(meta_r["cell_line"]).upper()))
                drug_tag_map = {"BORTEZOMIB": "BTZ", "CARFILZOMIB": "CFZ"}
                want_tag = drug_tag_map.get(drug.upper(), "")
                parsed_doses = []
                for tok in str(meta_r["doses_nM"]).split(";"):
                    m_d = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\(([^)]+)\))?", tok.strip())
                    if m_d:
                        dv = float(m_d.group(1))
                        tg = (m_d.group(2) or "").strip().upper()
                        if dv > 0 and (not want_tag or not tg or tg == want_tag):
                            parsed_doses.append(dv)
                doses_nz = sorted(parsed_doses)
                if not doses_nz:
                    continue
                rat_mat = edf[rat_cols].to_numpy(dtype=np.float64)
                with np.errstate(all="ignore"):
                    med_rat = np.nanmedian(rat_mat, axis=0)
                valid_ch = np.flatnonzero(np.isfinite(med_rat) & (med_rat > 0))
                dmso_ch = np.flatnonzero(np.isfinite(med_rat) & (np.abs(med_rat - 1.0) < 1e-4))
                dose_ch = [int(c) for c in valid_ch.tolist() if c not in set(dmso_ch.tolist())]
                if not dose_ch:
                    continue
                is_asc = len(dmso_ch) > 0 and int(dmso_ch[0]) == int(valid_ch[0])
                ord_doses = doses_nz if is_asc else list(reversed(doses_nz))
                if len(ord_doses) < len(dose_ch):
                    ord_doses = ord_doses + [ord_doses[-1]] * (len(dose_ch) - len(ord_doses))
                # Evaluate effective high-potency doses (>= 100 nM, or max dose)
                eff_positions = [pi for pi, dv in enumerate(ord_doses[:len(dose_ch)]) if dv >= 100.0]
                if not eff_positions:
                    eff_positions = [int(np.argmax(ord_doses[:len(dose_ch)]))]

                # Map peptides to scored_lookup once per experiment
                row_hits: List[List[int]] = []
                for mseq, pseq, lprot in zip(edf["Modified sequence"], edf["Sequence"], edf["Leading proteins"]):
                    sks = _parse_decryptm_modified_peptide_sites(str(mseq), str(pseq), str(lprot), acc_to_seq)
                    row_hits.append([scored_lookup[k] for k in sks if k in scored_lookup])

                t_min = 60.0
                t_str = str(meta_r.get("time", "60min"))
                m_tm = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*min", t_str, re.I)
                m_th = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*h", t_str, re.I)
                if m_tm:
                    t_min = float(m_tm.group(1))
                elif m_th:
                    t_min = float(m_th.group(1)) * 60.0
                log2_t = torch.tensor([[math.log2(max(t_min / 60.0, 0.125))]], dtype=torch.float32, device=dev)
                kv_np, _ = encode_universal_signor_drug_vector(drug, enzyme_names, signor_graph) if signor_graph is not None else (encode_drug_target_vector(drug, enzyme_names), "direct")
                kv_t = torch.from_numpy(kv_np[None, :]).float().to(dev)

                for pi in eff_positions:
                    ch_idx = dose_ch[pi]
                    d_nm = float(ord_doses[pi])
                    s_sum = np.zeros(33101, dtype=np.float64)
                    s_cnt = np.zeros(33101, dtype=np.int32)
                    rats_c = rat_mat[:, ch_idx]
                    for r_i, hits in enumerate(row_hits):
                        if hits:
                            rv = rats_c[r_i]
                            if np.isfinite(rv) and rv > 0.03:
                                lfc = float(np.clip(math.log2(rv), -5.0, 5.0))
                                for si in hits:
                                    s_sum[si] += lfc
                                    s_cnt[si] += 1
                    if (s_cnt > 0).sum() < 100:
                        continue
                    tr_vec = np.where(s_cnt > 0, s_sum / np.maximum(s_cnt, 1), np.nan).astype(np.float32)

                    ld_t = torch.tensor([[(math.log10(max(d_nm, 1e-3)) - 2.0) / 1.5]], dtype=torch.float32, device=dev)
                    s_preds = []
                    for si_m, ps in enumerate(p22_seeds):
                        dh = ps["drug_head"]
                        if cl_norm in cl_steady:
                            st_o = cl_steady[cl_norm][1][si_m]
                            u_st = torch.from_numpy(st_o["Usteady"]).to(dev)
                            emb = torch.from_numpy(st_o["emb_256"]).to(dev)
                        else:
                            u_st = torch.zeros((1, 64), device=dev)
                            emb = torch.zeros((1, 256), device=dev)
                        dp_s, _ = dh(u_st, emb, kv_t, ld_t, ps["base_sb"]["static_sc"], log_time=log2_t, has_post_rna=torch.zeros((1, 1), device=dev))
                        s_preds.append(dp_s.detach().cpu().numpy()[0].astype(np.float32))
                    sp_st = np.stack(s_preds, axis=0)
                    hy_list.append(sp_st.mean(axis=0))
                    hsd_list.append(sp_st.std(axis=0, ddof=1))
                    htr_list.append(tr_vec)
                    hrna_list.append(cl_steady[cl_norm][0] if cl_norm in cl_steady else np.zeros(19938, dtype=np.float32))

        dech_y = np.stack(hy_list, axis=0)
        dech_sd = np.stack(hsd_list, axis=0)
        dech_truth = np.stack(htr_list, axis=0)
        dech_rna = np.stack(hrna_list, axis=0)
        print(f"  [Check] Assembled {len(dech_y)} strictly held-out decryptM high-potency dose conditions across 34 held experiments.", flush=True)

        # 3B. Also evaluate 268 multi-dose conditions in phase23_decryptm_drug_cache.npz
        p23 = dict(np.load(ROOT / "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz", allow_pickle=True))
        decp_rna = p23["dec_rna_ctl"].astype(np.float32)
        decp_pri = p23["dec_priors_ctl"].astype(np.float32)
        decp_gids = p23["dec_gids"].astype(np.int64)
        decp_truth = np.where(p23["dec_mask"].astype(bool), p23["dec_dptm"].astype(np.float32), np.nan)
        decp_ldose = torch.from_numpy(p23["dec_log10_dose_nM"].astype(np.float32)).to(dev)
        decp_ltime = torch.from_numpy(p23["dec_log2_time_hr"].astype(np.float32)).to(dev)
        kv_p23 = torch.from_numpy(np.stack([
            (encode_universal_signor_drug_vector(str(dn), enzyme_names, signor_graph)[0] if signor_graph is not None else encode_drug_target_vector(str(dn), enzyme_names))
            for dn in p23["dec_drugs"]
        ], axis=0)).float().to(dev)
        f0_z_p = np.zeros((len(decp_rna), 33101), dtype=np.float32)
        dp_z_p = np.zeros((len(decp_rna), ds.fit_delta_protein.shape[1]), dtype=np.float32)
        p23_seeds = []
        for ps in p22_seeds:
            st_p = predict_unified_seed(ps, ds, decp_rna, decp_pri, dp_z_p, f0_z_p, decp_gids)
            dp_p, _ = ps["drug_head"](
                torch.from_numpy(st_p["Usteady"]).to(dev), torch.from_numpy(st_p["emb_256"]).to(dev),
                kv_p23, decp_ldose, ps["base_sb"]["static_sc"],
                log_time=decp_ltime, has_post_rna=torch.zeros((len(decp_rna), 1), device=dev),
            )
            p23_seeds.append(dp_p.detach().cpu().numpy().astype(np.float32))
        p23_st = np.stack(p23_seeds, axis=0)
        decp_y = p23_st.mean(axis=0)
        decp_sd = p23_st.std(axis=0, ddof=1)

        np.savez_compressed(
            seed_cache,
            dev_y=dev_y, dev_sd=dev_sd, dev_truth=dev_truth, dev_rna=dev_rna,
            val_y=val_y, val_sd=val_sd, val_truth=val_truth, val_rna=val_rna,
            dech_y=dech_y, dech_sd=dech_sd, dech_truth=dech_truth, dech_rna=dech_rna,
            decp_y=decp_y, decp_sd=decp_sd, decp_truth=decp_truth, decp_rna=decp_rna,
        )
        del ds, proj, bundle, p22_seeds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def extract_cal_features(
        y_pred: np.ndarray,
        y_sd: np.ndarray,
        y_true: np.ndarray,
        rna_mat: np.ndarray,
        thr_true: float = 0.25,
        scale_yp_ref: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        true_mask = (np.abs(y_true) >= thr_true) if thr_true > 0.0 else (np.abs(y_true) > 0.0)
        ok = np.isfinite(y_pred) & np.isfinite(y_true) & true_mask & (np.abs(y_pred) > 1e-6)
        rr, cc = np.nonzero(ok)
        yp = y_pred[rr, cc].astype(np.float64)
        ys = y_sd[rr, cc].astype(np.float64)
        yt = y_true[rr, cc].astype(np.float64)
        vc = parent_vcols[cc]
        prna = np.where(vc >= 0, rna_mat[rr, np.maximum(vc, 0)], 0.0).astype(np.float64)
        ff = fit_freq[cc].astype(np.float64)
        tl = is_tloop[cc]

        abs_yp = np.abs(yp)
        scale_yp = max(float(scale_yp_ref), 1e-4) if scale_yp_ref is not None else max(float(np.median(abs_yp)), 1e-4)
        rel_amp = abs_yp / scale_yp
        rel_sd = ys / scale_yp
        log_snr = np.log1p(rel_amp / np.maximum(rel_sd + 0.05, 1e-4))
        X = np.column_stack([
            rel_amp,
            -rel_sd,
            log_snr,
            ff,
            np.log1p(ff * 1890.0),
            prna,
            np.abs(prna),
        ])
        y_bin = (np.sign(yp) == np.sign(yt)).astype(np.float64)
        return {"X": X, "y": y_bin, "abs_yp": abs_yp, "rel_amp": rel_amp, "seed_sd": rel_sd, "fit_freq": ff, "prna": prna, "tloop": tl, "site_col": cc, "sample_row": rr, "yp": yp, "yt": yt, "scale_yp": scale_yp}

    # Fit-only scale lock on DEV_475; extract BOTH matched threshold (|y_true| >= 0.25) AND unfiltered (|y_true| > 0.0)
    # on DEV_475, VAL_793, and decryptM so both evaluations are reported transparently in separate columns.
    d_dev = extract_cal_features(dev_y, dev_sd, dev_truth, dev_rna, thr_true=0.25, scale_yp_ref=None)
    d_dev_0 = extract_cal_features(dev_y, dev_sd, dev_truth, dev_rna, thr_true=0.0, scale_yp_ref=d_dev["scale_yp"])
    d_val_25 = extract_cal_features(val_y, val_sd, val_truth, val_rna, thr_true=0.25, scale_yp_ref=d_dev["scale_yp"])
    d_val_0 = extract_cal_features(val_y, val_sd, val_truth, val_rna, thr_true=0.0, scale_yp_ref=d_dev["scale_yp"])
    d_dec_held_25 = extract_cal_features(dech_y, dech_sd, dech_truth, dech_rna, thr_true=0.25, scale_yp_ref=d_dev["scale_yp"])
    d_dec_held_0 = extract_cal_features(dech_y, dech_sd, dech_truth, dech_rna, thr_true=0.0, scale_yp_ref=d_dev["scale_yp"])
    d_dec_pool_25 = extract_cal_features(decp_y, decp_sd, decp_truth, decp_rna, thr_true=0.25, scale_yp_ref=d_dev["scale_yp"])
    d_dec_pool_0 = extract_cal_features(decp_y, decp_sd, decp_truth, decp_rna, thr_true=0.0, scale_yp_ref=d_dev["scale_yp"])

    # Out-of-fold 5-fold sample-grouped CV on DEV_475 (never double-fit classifier + isotonic on in-sample predictions)
    uniq_dev_samples = np.unique(d_dev["sample_row"])
    kf_dev = KFold(n_splits=5, shuffle=True, random_state=20261201)
    sample_to_fold: Dict[int, int] = {}
    for fold_id, (_, va_s_idx) in enumerate(kf_dev.split(uniq_dev_samples)):
        for s_r in uniq_dev_samples[va_s_idx]:
            sample_to_fold[int(s_r)] = int(fold_id)
    fold_ids_25 = np.array([sample_to_fold[int(r)] for r in d_dev["sample_row"]], dtype=np.int32)
    fold_ids_0 = np.array([sample_to_fold.get(int(r), int(r) % 5) for r in d_dev_0["sample_row"]], dtype=np.int32)

    oof_logit_dev = np.empty(len(d_dev["y"]), dtype=np.float64)
    oof_logit_dev_0 = np.empty(len(d_dev_0["y"]), dtype=np.float64)
    oof_p_sd_dev = np.empty(len(d_dev["y"]), dtype=np.float64)
    oof_p_fq_dev = np.empty(len(d_dev["y"]), dtype=np.float64)
    oof_p_pr_dev = np.empty(len(d_dev["y"]), dtype=np.float64)
    oof_p_sd_dev_0 = np.empty(len(d_dev_0["y"]), dtype=np.float64)
    oof_p_fq_dev_0 = np.empty(len(d_dev_0["y"]), dtype=np.float64)
    oof_p_pr_dev_0 = np.empty(len(d_dev_0["y"]), dtype=np.float64)

    for fold_id in range(5):
        tr_m = fold_ids_25 != fold_id
        va_m = fold_ids_25 == fold_id
        va_m0 = fold_ids_0 == fold_id
        mu_k = d_dev["X"][tr_m].mean(axis=0, keepdims=True)
        sd_k = np.maximum(d_dev["X"][tr_m].std(axis=0, keepdims=True), 1e-6)
        clf_k = LogisticRegression(C=1.0, max_iter=500).fit((d_dev["X"][tr_m] - mu_k) / sd_k, d_dev["y"][tr_m])
        oof_logit_dev[va_m] = clf_k.predict_proba((d_dev["X"][va_m] - mu_k) / sd_k)[:, 1]
        if va_m0.any():
            oof_logit_dev_0[va_m0] = clf_k.predict_proba((d_dev_0["X"][va_m0] - mu_k) / sd_k)[:, 1]
        iso_sd_k = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(-d_dev["seed_sd"][tr_m], d_dev["y"][tr_m])
        iso_fq_k = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(d_dev["fit_freq"][tr_m], d_dev["y"][tr_m])
        iso_pr_k = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(np.abs(d_dev["prna"][tr_m]), d_dev["y"][tr_m])
        oof_p_sd_dev[va_m] = iso_sd_k.predict(-d_dev["seed_sd"][va_m])
        oof_p_fq_dev[va_m] = iso_fq_k.predict(d_dev["fit_freq"][va_m])
        oof_p_pr_dev[va_m] = iso_pr_k.predict(np.abs(d_dev["prna"][va_m]))
        if va_m0.any():
            oof_p_sd_dev_0[va_m0] = iso_sd_k.predict(-d_dev_0["seed_sd"][va_m0])
            oof_p_fq_dev_0[va_m0] = iso_fq_k.predict(d_dev_0["fit_freq"][va_m0])
            oof_p_pr_dev_0[va_m0] = iso_pr_k.predict(np.abs(d_dev_0["prna"][va_m0]))

    oof_p_cal_dev = np.empty(len(d_dev["y"]), dtype=np.float64)
    oof_p_cal_dev_0 = np.empty(len(d_dev_0["y"]), dtype=np.float64)
    for fold_id in range(5):
        tr_m = fold_ids_25 != fold_id
        va_m = fold_ids_25 == fold_id
        va_m0 = fold_ids_0 == fold_id
        iso_k = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(oof_logit_dev[tr_m], d_dev["y"][tr_m])
        oof_p_cal_dev[va_m] = iso_k.predict(oof_logit_dev[va_m])
        if va_m0.any():
            oof_p_cal_dev_0[va_m0] = iso_k.predict(oof_logit_dev_0[va_m0])

    # Deployed blind-test calibrator: iso_full is fit strictly on 5-fold OOF logits oof_logit_dev
    x_mu = d_dev["X"].mean(axis=0, keepdims=True)
    x_sd = np.maximum(d_dev["X"].std(axis=0, keepdims=True), 1e-6)
    X_dev_z = (d_dev["X"] - x_mu) / x_sd
    clf_full = LogisticRegression(C=1.0, max_iter=500).fit(X_dev_z, d_dev["y"])
    iso_full = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(oof_logit_dev, d_dev["y"])

    iso_sd_only = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(-d_dev["seed_sd"], d_dev["y"])
    iso_freq_only = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(d_dev["fit_freq"], d_dev["y"])
    iso_prna_only = IsotonicRegression(y_min=0.5, y_max=0.999, out_of_bounds="clip").fit(np.abs(d_dev["prna"]), d_dev["y"])

    thr_A = round(float(np.quantile(oof_p_cal_dev, 0.75)), 4)
    thr_B = round(float(np.quantile(oof_p_cal_dev, 0.30)), 4)
    print(f"  [DEV_475 5-Fold OOF Locked Thresholds] Tier A >= {thr_A:.4f} | Tier B [{thr_B:.4f}, {thr_A:.4f}) | Tier C < {thr_B:.4f}", flush=True)

    def _eval_cal_vec(y_v: np.ndarray, p_v: np.ndarray) -> Dict[str, Any]:
        brier = float(brier_score_loss(y_v, p_v))
        ece, df_b = compute_ece_and_bins(y_v, p_v, n_bins=10, lo=0.5, hi=1.0)
        auroc_c = float(roc_auc_score(y_v, p_v)) if len(np.unique(y_v)) > 1 else np.nan
        ord_idx = np.argsort(-p_v)
        y_ord = y_v[ord_idx]
        return {
            "n": int(len(y_v)), "brier": round(brier, 5), "ece": round(ece, 5),
            "auroc": round(auroc_c, 4) if np.isfinite(auroc_c) else np.nan,
            "acc10": round(float(y_ord[:max(1, int(0.10 * len(y_ord)))].mean()), 4),
            "acc25": round(float(y_ord[:max(1, int(0.25 * len(y_ord)))].mean()), 4),
            "acc100": round(float(y_v.mean()), 4),
            "df_b": df_b, "ord_idx": ord_idx, "y_ord": y_ord,
        }

    cal_summary_rows, curve_rows, bin_rows, tier_rows = [], [], [], []
    rng_perm = np.random.default_rng(20261201)

    for ds_name, dd, dd0, is_dev_oof in [
        ("DEV_475_Calibration", d_dev, d_dev_0, True),
        ("CPTAC_VAL_793_Blind_Test", d_val_25, d_val_0, False),
        ("decryptM_HeldOut_Drug_Perturbation", d_dec_held_25, d_dec_held_0, False),
        ("decryptM_MultiDose_268_Perturbation", d_dec_pool_25, d_dec_pool_0, False),
    ]:
        p_raw_uncal = 1.0 / (1.0 + np.exp(-1.35 * dd["rel_amp"]))
        p_raw_uncal_0 = 1.0 / (1.0 + np.exp(-1.35 * dd0["rel_amp"]))
        if is_dev_oof:
            p_cal, p_sd, p_fq, p_pr = oof_p_cal_dev, oof_p_sd_dev, oof_p_fq_dev, oof_p_pr_dev
            p_cal_0, p_sd_0, p_fq_0, p_pr_0 = oof_p_cal_dev_0, oof_p_sd_dev_0, oof_p_fq_dev_0, oof_p_pr_dev_0
        else:
            Xz = (dd["X"] - x_mu) / x_sd
            Xz0 = (dd0["X"] - x_mu) / x_sd
            p_cal = iso_full.predict(clf_full.predict_proba(Xz)[:, 1])
            p_sd = iso_sd_only.predict(-dd["seed_sd"])
            p_fq = iso_freq_only.predict(dd["fit_freq"])
            p_pr = iso_prna_only.predict(np.abs(dd["prna"]))
            p_cal_0 = iso_full.predict(clf_full.predict_proba(Xz0)[:, 1])
            p_sd_0 = iso_sd_only.predict(-dd0["seed_sd"])
            p_fq_0 = iso_freq_only.predict(dd0["fit_freq"])
            p_pr_0 = iso_prna_only.predict(np.abs(dd0["prna"]))
        p_perm = rng_perm.permutation(p_cal)
        p_perm_0 = rng_perm.permutation(p_cal_0)

        models_eval = [
            ("Isotonic_3SeedSD_Freq_ParentExpr (Full)", "Primary_Calibrated", p_cal, p_cal_0),
            ("Uncalibrated_Raw_Magnitude_Sigmoid", "Uncalibrated_Baseline", p_raw_uncal, p_raw_uncal_0),
            ("Ablation_3Seed_SD_Only", "Feature_Ablation", p_sd, p_sd_0),
            ("Ablation_Train_MS_Freq_Only", "Feature_Ablation", p_fq, p_fq_0),
            ("Ablation_Parent_Gene_Expr_Only", "Feature_Ablation", p_pr, p_pr_0),
            ("Permuted_Confidence_Negative_Control", "Negative_Control", p_perm, p_perm_0),
        ]
        for m_lbl, m_role, pv, pv0 in models_eval:
            st25 = _eval_cal_vec(dd["y"], pv)
            st0 = _eval_cal_vec(dd0["y"], pv0)
            cal_summary_rows.append({
                "dataset": ds_name, "calibration_model": m_lbl, "role": m_role,
                "calibration_fit_scheme": "DEV_475_5Fold_OOF_CV", "primary_thr_true": 0.25,
                "n_evaluable_pairs": st25["n"], "brier_score": st25["brier"], "ece_10bin": st25["ece"],
                "confidence_ranking_auroc": st25["auroc"], "directional_acc_top10pct_recall": st25["acc10"],
                "directional_acc_top25pct_recall": st25["acc25"], "directional_acc_100pct_recall": st25["acc100"],
                "n_evaluable_pairs_thr025": st25["n"], "brier_score_thr025": st25["brier"], "ece_10bin_thr025": st25["ece"],
                "confidence_ranking_auroc_thr025": st25["auroc"], "directional_acc_top10pct_thr025": st25["acc10"],
                "directional_acc_top25pct_thr025": st25["acc25"], "directional_acc_100pct_thr025": st25["acc100"],
                "n_evaluable_pairs_thr000": st0["n"], "brier_score_thr000": st0["brier"], "ece_10bin_thr000": st0["ece"],
                "confidence_ranking_auroc_thr000": st0["auroc"], "directional_acc_top10pct_thr000": st0["acc10"],
                "directional_acc_top25pct_thr000": st0["acc25"], "directional_acc_100pct_thr000": st0["acc100"],
            })
            if m_lbl in ("Isotonic_3SeedSD_Freq_ParentExpr (Full)", "Uncalibrated_Raw_Magnitude_Sigmoid", "Permuted_Confidence_Negative_Control"):
                df_b_cp = st25["df_b"].copy()
                df_b_cp.insert(0, "thr_true", 0.25)
                df_b_cp.insert(0, "calibration_model", m_lbl)
                df_b_cp.insert(0, "dataset", ds_name)
                bin_rows.append(df_b_cp)
                y_ord, ord_idx = st25["y_ord"], st25["ord_idx"]
                cum_acc = np.cumsum(y_ord) / np.arange(1, len(y_ord) + 1, dtype=np.float64)
                for rec_pct in [2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]:
                    k_cut = max(1, min(len(y_ord), int(round(rec_pct / 100.0 * len(y_ord)))))
                    curve_rows.append({
                        "dataset": ds_name, "calibration_model": m_lbl, "thr_true": 0.25,
                        "recall_pct": rec_pct, "n_retained_pairs": k_cut,
                        "cumulative_directional_acc": round(float(cum_acc[k_cut - 1]), 5),
                        "min_confidence_threshold": round(float(pv[ord_idx[k_cut - 1]]), 4),
                    })

        if dd["tloop"].sum() >= 50:
            tl_m, tl_m0 = dd["tloop"], dd0["tloop"]
            st_tl25 = _eval_cal_vec(dd["y"][tl_m], p_cal[tl_m])
            st_tl0 = _eval_cal_vec(dd0["y"][tl_m0], p_cal_0[tl_m0]) if tl_m0.sum() >= 10 else {
                "n": int(tl_m0.sum()), "brier": np.nan, "ece": np.nan, "auroc": np.nan, "acc10": np.nan, "acc25": np.nan, "acc100": np.nan
            }
            cal_summary_rows.append({
                "dataset": ds_name, "calibration_model": "Kinase_Activation_Loop_Sites (Positive_Control)",
                "role": "Positive_Control", "calibration_fit_scheme": "DEV_475_5Fold_OOF_CV", "primary_thr_true": 0.25,
                "n_evaluable_pairs": st_tl25["n"], "brier_score": st_tl25["brier"], "ece_10bin": st_tl25["ece"],
                "confidence_ranking_auroc": st_tl25["auroc"], "directional_acc_top10pct_recall": st_tl25["acc10"],
                "directional_acc_top25pct_recall": st_tl25["acc25"], "directional_acc_100pct_recall": st_tl25["acc100"],
                "n_evaluable_pairs_thr025": st_tl25["n"], "brier_score_thr025": st_tl25["brier"], "ece_10bin_thr025": st_tl25["ece"],
                "confidence_ranking_auroc_thr025": st_tl25["auroc"], "directional_acc_top10pct_thr025": st_tl25["acc10"],
                "directional_acc_top25pct_thr025": st_tl25["acc25"], "directional_acc_100pct_thr025": st_tl25["acc100"],
                "n_evaluable_pairs_thr000": st_tl0["n"], "brier_score_thr000": st_tl0["brier"], "ece_10bin_thr000": st_tl0["ece"],
                "confidence_ranking_auroc_thr000": st_tl0["auroc"], "directional_acc_top10pct_thr000": st_tl0["acc10"],
                "directional_acc_top25pct_thr000": st_tl0["acc25"], "directional_acc_100pct_thr000": st_tl0["acc100"],
            })

        n_total_obs, n_total_obs_0 = len(dd["y"]), len(dd0["y"])
        n_total_uniq_sites = len(np.unique(dd["site_col"]))
        t_masks = [
            ("Tier_A_High_Confidence", p_cal >= thr_A, p_cal_0 >= thr_A),
            ("Tier_B_Moderate_Confidence", (p_cal >= thr_B) & (p_cal < thr_A), (p_cal_0 >= thr_B) & (p_cal_0 < thr_A)),
            ("Tier_C_Exploratory_Low_Confidence", p_cal < thr_B, p_cal_0 < thr_B),
            ("All_Tiers_Combined", np.ones(n_total_obs, dtype=bool), np.ones(n_total_obs_0, dtype=bool)),
        ]
        for t_lbl, tm, tm0 in t_masks:
            cnt_t = int(tm.sum())
            if cnt_t < 10:
                continue
            ece_t, _ = compute_ece_and_bins(dd["y"][tm], p_cal[tm], n_bins=10, lo=0.5, hi=1.0)
            ece_uncal_t, _ = compute_ece_and_bins(dd["y"][tm], p_raw_uncal[tm], n_bins=10, lo=0.5, hi=1.0)
            uniq_s = len(np.unique(dd["site_col"][tm]))
            pr_r = float(stats.pearsonr(dd["yp"][tm], dd["yt"][tm])[0])
            cnt_t0 = int(tm0.sum())
            if cnt_t0 >= 10:
                ece_t0, _ = compute_ece_and_bins(dd0["y"][tm0], p_cal_0[tm0], n_bins=10, lo=0.5, hi=1.0)
                ece_uncal_t0, _ = compute_ece_and_bins(dd0["y"][tm0], p_raw_uncal_0[tm0], n_bins=10, lo=0.5, hi=1.0)
                brier_c0 = round(float(brier_score_loss(dd0["y"][tm0], p_cal_0[tm0])), 5)
                brier_u0 = round(float(brier_score_loss(dd0["y"][tm0], p_raw_uncal_0[tm0])), 5)
                mp_c0, emp_a0 = round(float(p_cal_0[tm0].mean()), 4), round(float(dd0["y"][tm0].mean()), 4)
                pr_r0 = round(float(stats.pearsonr(dd0["yp"][tm0], dd0["yt"][tm0])[0]), 4)
            else:
                ece_t0 = ece_uncal_t0 = brier_c0 = brier_u0 = mp_c0 = emp_a0 = pr_r0 = np.nan
            tier_rows.append({
                "dataset": ds_name, "confidence_tier": t_lbl, "primary_thr_true": 0.25,
                "dev_locked_prob_range": f">={thr_A:.3f}" if "Tier_A" in t_lbl else (f"[{thr_B:.3f}, {thr_A:.3f})" if "Tier_B" in t_lbl else (f"<{thr_B:.3f}" if "Tier_C" in t_lbl else "[0.500, 1.000]")),
                "n_obs_pairs": cnt_t, "obs_coverage_pct": round(100.0 * cnt_t / n_total_obs, 2),
                "n_unique_sites": uniq_s, "unique_site_coverage_pct_of_observed": round(100.0 * uniq_s / max(n_total_uniq_sites, 1), 2),
                "unique_site_coverage_pct_of_33101": round(100.0 * uniq_s / 33101.0, 2),
                "mean_predicted_confidence": round(float(p_cal[tm].mean()), 4), "empirical_directional_accuracy": round(float(dd["y"][tm].mean()), 4),
                "calibrated_ece": round(ece_t, 5), "uncalibrated_ece": round(ece_uncal_t, 5),
                "brier_score_calibrated": round(float(brier_score_loss(dd["y"][tm], p_cal[tm])), 5),
                "brier_score_uncalibrated": round(float(brier_score_loss(dd["y"][tm], p_raw_uncal[tm])), 5),
                "overall_pearson_r_pred_vs_ms": round(pr_r, 4),
                "n_obs_pairs_thr000": cnt_t0, "obs_coverage_pct_thr000": round(100.0 * cnt_t0 / max(n_total_obs_0, 1), 2),
                "mean_predicted_confidence_thr000": mp_c0, "empirical_directional_accuracy_thr000": emp_a0,
                "calibrated_ece_thr000": round(ece_t0, 5) if np.isfinite(ece_t0) else np.nan,
                "uncalibrated_ece_thr000": round(ece_uncal_t0, 5) if np.isfinite(ece_uncal_t0) else np.nan,
                "brier_score_calibrated_thr000": brier_c0, "brier_score_uncalibrated_thr000": brier_u0,
                "overall_pearson_r_pred_vs_ms_thr000": pr_r0,
            })
    df_s10h = pd.DataFrame(cal_summary_rows)
    df_s10h.to_csv(TBL_DIR / "TABLE_S10H_ISOTONIC_CALIBRATION_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(curve_rows).to_csv(TBL_DIR / "TABLE_S10H_CUMULATIVE_ACC_RECALL_CURVE.tsv", sep="\t", index=False)
    pd.concat(bin_rows, ignore_index=True).to_csv(TBL_DIR / "TABLE_S10H_RELIABILITY_10BINS.tsv", sep="\t", index=False)
    df_s10i = pd.DataFrame(tier_rows)
    df_s10i.to_csv(TBL_DIR / "TABLE_S10I_ABC_TIER_ECE_AND_COVERAGE.tsv", sep="\t", index=False)

    print(f"[Fig. S10h,i] Done in {time.time()-t0:.1f}s\n" +
          df_s10h[df_s10h["dataset"].isin(["CPTAC_VAL_793_Blind_Test", "decryptM_HeldOut_Drug_Perturbation"])][
              ["dataset", "calibration_model", "brier_score", "ece_10bin", "confidence_ranking_auroc", "directional_acc_top10pct_recall", "directional_acc_100pct_recall"]
          ].to_string(index=False), flush=True)
    print("  [S10i Tiers]\n" + df_s10i[df_s10i["dataset"].isin(["CPTAC_VAL_793_Blind_Test", "decryptM_HeldOut_Drug_Perturbation"])][
        ["dataset", "confidence_tier", "obs_coverage_pct", "unique_site_coverage_pct_of_33101", "mean_predicted_confidence", "empirical_directional_accuracy", "calibrated_ece", "uncalibrated_ece"]
    ].to_string(index=False), flush=True)


# =============================================================================
# MODULE 3: FIG. S18i — Pan-Cancer 58 Human RTKs Decoupling Atlas in CPTAC MS
# =============================================================================
def run_module_s18i() -> None:
    t0 = time.time()
    print("[Fig. S18i] Screening all 58 human RTKs across CPTAC pan-cancer paired RNA + MS phosphoproteome...", flush=True)

    kh = pd.read_csv(ROOT / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv", sep="\t")
    rtk_fams = {"EGFR", "InsR", "PDGFR", "VEGFR", "FGFR", "CCK4", "Trk", "Ror", "Musk", "Met", "Axl", "Tie", "Eph", "Ret", "Ryk", "DDR", "Sev", "Lmr", "ALK", "TK-Unique"}
    rtk_df = kh[(kh["Group"] == "TK") & (kh["Family"].isin(rtk_fams))].sort_values(["Family", "HGNC"]).reset_index(drop=True)
    assert len(rtk_df) == 58, f"Expected 58 RTKs, got {len(rtk_df)}"
    rtk_genes = rtk_df["HGNC"].astype(str).str.upper().tolist()
    rtk_fam_map = dict(zip(rtk_df["HGNC"].str.upper(), rtk_df["Family"].astype(str)))
    rtk_acc_map = dict(zip(rtk_df["HGNC"].str.upper(), rtk_df["UniprotID"].astype(str)))

    with h5py.File(ROOT / "01_data/03_results/atlas_v2/bulk/Paired.kidney_clark2019.tumor/Y_total_133113.h5", "r") as f133:
        sk133 = [x.decode() if isinstance(x, bytes) else str(x) for x in f133["site_keys"][:]]
    acc_to_rtk = {v: k for k, v in rtk_acc_map.items()}
    with (resolve_reference_file("uniprot_reviewed_human.tsv", ROOT)).open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip().split()[0].split(";")[0].upper() if row.get("Gene Names (primary)") else ""
            if acc and gs in rtk_fam_map:
                acc_to_rtk.setdefault(acc, gs)

    rtk_133_cols: Dict[str, List[int]] = defaultdict(list)
    for idx_c, sk in enumerate(sk133):
        ac = sk.split(":", 1)[0]
        if ac in acc_to_rtk:
            rtk_133_cols[acc_to_rtk[ac]].append(idx_c)
    needed_133 = sorted({c for cols in rtk_133_cols.values() for c in cols})
    n133_pos = {c: i for i, c in enumerate(needed_133)}

    with h5py.File(ROOT / "01_data/03_results/atlas_v2/bulk/Paired.kidney_clark2019.tumor/Y_total.h5", "r") as f33:
        sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in f33["site_keys"][:]]
    sk33_map = {k: i for i, k in enumerate(sk33)}
    rtk_sub33: Dict[str, Set[int]] = defaultdict(set)
    op_ac = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    op_ac = op_ac[op_ac["modification"] == "phosphorylation"]
    for _, r in op_ac.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        if kg in rtk_fam_map:
            sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
            if sk in sk33_map:
                rtk_sub33[kg].add(sk33_map[sk])
    tk_df = pd.read_csv(ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv", sep="\t")
    for _, r in tk_df[tk_df["source"] == "tk_union"].iterrows():
        kg = str(r["kinase"]).strip().upper()
        sk = str(r["site_key"]).strip()
        if kg in rtk_fam_map and sk in sk33_map:
            rtk_sub33[kg].add(sk33_map[sk])

    mpp = G4._load_mod("_mpp_s18i", G4.MPP_BENCH)
    cptac_tumor_cohorts = [
        ("BRCA (Krug 2020)", "BRCA", "Paired.breast_krug2020.tumor"),
        ("BRCA (APOLLO 2025)", "BRCA", "Paired.breast_apollo_2025_rna_protein_phospho_raw_unimputed.tumor"),
        ("ccRCC (Clark 2019)", "ccRCC", "Paired.kidney_clark2019.tumor"),
        ("LUAD (Gillette 2020)", "LUAD", "Paired.lung_gilette2020.tumor"),
        ("LSCC (Satpathy 2021)", "LSCC", "Paired.lung_satpathy2021.tumor"),
        ("COAD (Vasaikar 2019)", "COAD", "Paired.colon_vasaikar2019.tumor"),
        ("OV (McDermott 2020)", "OV", "Paired.ovary_mcdermott2020.tumor"),
        ("UCEC (Dou 2020)", "UCEC", "Paired.uterus_dou2020.tumor"),
        ("HNSC (Huang 2021)", "HNSC", "Paired.throat_huang2021.tumor"),
        ("GBM (Wang 2021)", "GBM", "Paired.brain_wang2021.tumor"),
        ("PAAD (Cao 2021)", "PAAD", "Paired.pancreas_cao2021.tumor"),
        ("HCC (Multifocal 2025)", "LIHC", "Paired.multifocal_hcc_2025.tumor"),
        ("AML (Adult 2025)", "AML", "Paired.adult_aml_china_2025.tumor"),
    ]

    con = sqlite3.connect(f"file:{mpp.DB}?mode=ro", uri=True)
    ph_mid_map = dict(con.execute("SELECT product_id, matrix_id FROM omics_matrix WHERE assay_type='ms_phosphoproteome'").fetchall())

    mrna_blocks, ms_phos_blocks, ms_prot_blocks, pred_phos_blocks, pred_ksea_blocks = [], [], [], [], []
    pred_phos_raw_blocks, pred_ksea_raw_blocks = [], []
    tumor_cancers: List[str] = []

    def _center_within_cohort(mat: np.ndarray) -> np.ndarray:
        out = mat.copy()
        for j in range(out.shape[1]):
            v = out[:, j]
            ok = np.isfinite(v)
            if ok.sum() >= 2:
                out[ok, j] = v[ok] - float(np.mean(v[ok]))
        return out
    rtk_ms_site_union: Dict[str, Set[str]] = defaultdict(set)

    for study_lbl, cancer_code, cid in cptac_tumor_cohorts:
        v2_dir = ROOT / f"01_data/03_results/atlas_v2/bulk/{cid}"
        if cid not in mpp.COHORTS or not (v2_dir / "Y_total_133113.h5").is_file():
            continue
        rna_p, phos_p, prot_p = mpp.COHORTS[cid]
        if str(phos_p).startswith("v4"):
            continue
        prov = json.loads((v2_dir / "sensors_and_provenance.json").read_text())
        in_p = Path(prov["input_path"])
        if not in_p.is_file():
            continue
        if not (mpp.PC / rna_p / "tables/patient_sample_manifest.tsv").is_file() or not (mpp.PC / phos_p / "tables/patient_sample_manifest.tsv").is_file():
            continue

        rnaman = mpp.read_manifest(rna_p)
        phosman = mpp.read_manifest(phos_p)
        protman = mpp.read_manifest(prot_p) if (mpp.PC / prot_p / "tables/patient_sample_manifest.tsv").is_file() else {}
        with h5py.File(v2_dir / "Y_total.h5", "r") as fy:
            sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
            Y33 = fy["Y_total"][:].astype(np.float32)

        alias = {}
        for man in (rnaman, protman, phosman):
            for s, r in man.items():
                alias.setdefault(s, r)
                if r["src"]:
                    alias.setdefault(r["src"], r)
        resolved, _ = mpp.resolve_pred(sids, alias, "tumor")

        def _dmap(prod_id: str, man_d: dict) -> Dict[str, List[int]]:
            nh5 = mpp.PC / prod_id / "matrices" / f"{prod_id}.native.h5"
            if not nh5.is_file():
                return {}
            with h5py.File(nh5, "r") as hf:
                ss = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_id"][:]]
            mp = defaultdict(list)
            for j_s, s_nm in enumerate(ss):
                r = man_d.get(s_nm)
                if r and r["donor"] and r["tissue"] != "normal":
                    mp[r["donor"]].append(j_s)
            return mp

        ph_mp, pr_mp = _dmap(phos_p, phosman), _dmap(prot_p, protman)
        if not ph_mp:
            continue
        trip, seen = [], set()
        for i_s, d_id, _ in resolved:
            if d_id in ph_mp and d_id not in seen:
                seen.add(d_id)
                pr_r = pr_mp[d_id][0] if d_id in pr_mp else -1
                trip.append((i_s, d_id, ph_mp[d_id][0], pr_r))
        if len(trip) < 15:
            continue

        n_t = len(trip)
        v2_rows = [x[0] for x in trip]
        ph_rows = [x[2] for x in trip]
        pr_rows = [x[3] for x in trip]

        df_in = pd.read_csv(in_p, sep="\t")
        gc_col = "gene_symbol" if "gene_symbol" in df_in.columns else df_in.columns[0]
        sids_trip = [sids[i] for i in v2_rows]
        sids_clean = [s if s in df_in.columns else s.split("::")[-1] for s in sids_trip]
        if not all(c in df_in.columns for c in sids_clean):
            continue
        sub_rtk_in = df_in[df_in[gc_col].astype(str).str.upper().isin(rtk_fam_map)].copy()
        sub_rtk_in["gu"] = sub_rtk_in[gc_col].astype(str).str.upper()
        grp_in = sub_rtk_in.groupby("gu")[sids_clean].sum()
        X_mrna = np.full((n_t, 58), np.nan, dtype=np.float64)
        is_tpm = "TPM" in in_p.name or float(np.nanmax(grp_in.to_numpy())) > 35.0
        for j_r, rg in enumerate(rtk_genes):
            if rg in grp_in.index:
                vv = grp_in.loc[rg].to_numpy(dtype=np.float64)
                X_mrna[:, j_r] = np.log2(np.maximum(vv, 0.0) + 1.0) if is_tpm else vv

        PHv, _, _ = mpp.native_rows(phos_p, "phosphosite", ph_rows)
        mid_ph = ph_mid_map.get(phos_p)
        X_ms_ph = np.full((n_t, 58), np.nan, dtype=np.float64)
        if mid_ph is not None:
            osi = con.execute(
                "SELECT feature_index, canonical_accession, residue, canonical_position, UPPER(gene_symbol) "
                "FROM omics_site_identity WHERE matrix_id=? AND UPPER(gene_symbol) IN (" + ",".join(f"'{g}'" for g in rtk_genes) + ")",
                (mid_ph,),
            ).fetchall()
            g_to_fidx: Dict[str, List[int]] = defaultdict(list)
            for fi, acc, res, pos, gsym in osi:
                if fi is not None and int(fi) < PHv.shape[1]:
                    g_to_fidx[gsym].append(int(fi))
                    rtk_ms_site_union[gsym].add(f"{acc or gsym}:{res or 'S'}{pos or fi}")
            for j_r, rg in enumerate(rtk_genes):
                fcols = g_to_fidx.get(rg, [])
                if fcols:
                    sub_ph = PHv[:, fcols].astype(np.float64)
                    with np.errstate(all="ignore"):
                        X_ms_ph[:, j_r] = np.nanmean(sub_ph, axis=1)

        X_ms_pr = np.full((n_t, 58), np.nan, dtype=np.float64)
        valid_pr_pos = [idx_p for idx_p, r_p in enumerate(pr_rows) if r_p >= 0]
        if valid_pr_pos and (mpp.PC / prot_p / "matrices" / f"{prot_p}.native.h5").is_file():
            PRv, ptid, _ = mpp.native_rows(prot_p, "protein", [pr_rows[idx_p] for idx_p in valid_pr_pos])
            p_cols: Dict[str, List[int]] = defaultdict(list)
            for j_p, x_id in enumerate(ptid):
                if x_id:
                    gs_p = (x_id.decode() if isinstance(x_id, bytes) else str(x_id)).split("|")[0].upper()
                    if gs_p in rtk_fam_map:
                        p_cols[gs_p].append(j_p)
            for j_r, rg in enumerate(rtk_genes):
                if rg in p_cols:
                    with np.errstate(all="ignore"):
                        X_ms_pr[valid_pr_pos, j_r] = np.nanmean(PRv[:, p_cols[rg]].astype(np.float64), axis=1)

        with h5py.File(v2_dir / "Y_total_133113.h5", "r") as f133:
            Y133_sub = np.vstack([np.asarray(f133["Y_total_133113"][r_i], dtype=np.float32)[needed_133] for r_i in v2_rows])
        X_pred_ph = np.full((n_t, 58), np.nan, dtype=np.float64)
        for j_r, rg in enumerate(rtk_genes):
            c133 = [n133_pos[c] for c in rtk_133_cols.get(rg, [])]
            if c133:
                X_pred_ph[:, j_r] = np.nanmean(Y133_sub[:, c133], axis=1)

        Y33_t = Y33[v2_rows].astype(np.float64)
        rmu = np.nanmean(Y33_t, axis=1)
        rsd = np.maximum(np.nanstd(Y33_t, axis=1, ddof=1), 1e-8)
        X_pred_ksea = np.full((n_t, 58), np.nan, dtype=np.float64)
        for j_r, rg in enumerate(rtk_genes):
            scols = sorted(rtk_sub33.get(rg, ()))
            if len(scols) >= 5:
                mv = np.nanmean(Y33_t[:, scols], axis=1)
                X_pred_ksea[:, j_r] = (mv - rmu) * math.sqrt(len(scols)) / rsd

        # Within-cohort-center log2(TPM+1) mRNA identically to within-cohort-centered TMT MS
        # so cross-cancer TMT bridge offsets cannot create artificial mRNA-vs-MS uncoupling.
        mrna_blocks.append(_center_within_cohort(X_mrna))
        ms_phos_blocks.append(_center_within_cohort(X_ms_ph))
        ms_prot_blocks.append(_center_within_cohort(X_ms_pr))
        pred_phos_blocks.append(_center_within_cohort(X_pred_ph))
        pred_ksea_blocks.append(_center_within_cohort(X_pred_ksea))
        pred_phos_raw_blocks.append(X_pred_ph)
        pred_ksea_raw_blocks.append(X_pred_ksea)
        tumor_cancers.extend([cancer_code] * n_t)
        print(f"  Loaded {study_lbl}: n={n_t} paired tumors", flush=True)

    con.close()

    M_mrna = np.vstack(mrna_blocks)
    M_ms_ph = np.vstack(ms_phos_blocks)
    M_ms_pr = np.vstack(ms_prot_blocks)
    M_pred_ph = np.vstack(pred_phos_blocks)
    M_pred_ks = np.vstack(pred_ksea_blocks)
    M_pred_ph_raw = np.vstack(pred_phos_raw_blocks)
    M_pred_ks_raw = np.vstack(pred_ksea_raw_blocks)
    ca_arr = np.asarray(tumor_cancers, dtype=str)
    print(f"  Total CPTAC paired tumors assembled for 58-RTK screen: N = {len(ca_arr)} across {len(np.unique(ca_arr))} cancer types", flush=True)

    def col_z(mat: np.ndarray) -> np.ndarray:
        out = np.full_like(mat, np.nan)
        for j in range(mat.shape[1]):
            v = mat[:, j]
            ok = np.isfinite(v)
            if ok.sum() >= 20 and np.std(v[ok]) > 1e-8:
                out[ok, j] = (v[ok] - np.mean(v[ok])) / np.std(v[ok])
        return out

    Z_mrna = col_z(M_mrna)
    Z_ms_ph = col_z(M_ms_ph)
    Z_pred_ph = col_z(M_pred_ph)
    Z_pred_ks = col_z(M_pred_ks)

    rtk_rows = []
    cancer_hit_rows = []
    rng_p = np.random.default_rng(18)

    for j_r, rg in enumerate(rtk_genes):
        n_cis_133 = len(rtk_133_cols.get(rg, []))
        n_cis_ms = len(rtk_ms_site_union.get(rg, ()))
        n_sub_33 = len(rtk_sub33.get(rg, ()))

        zm = Z_mrna[:, j_r]
        zy_ms = Z_ms_ph[:, j_r]
        zy_pr = Z_pred_ph[:, j_r] if n_cis_133 > 0 else Z_pred_ks[:, j_r]
        pred_source = f"Cis_Receptor_Phospho ({n_cis_133} sites)" if n_cis_133 > 0 else (f"Substrate_KSEA ({n_sub_33} edges)" if n_sub_33 >= 5 else "uncovered (<5 substrates)")

        ok_ms = np.isfinite(zm) & np.isfinite(zy_ms)
        ok_all = ok_ms & np.isfinite(zy_pr)
        ok_prot = ok_ms & np.isfinite(M_ms_pr[:, j_r])

        n_obs_tumors = int(ok_ms.sum())
        if n_obs_tumors >= 25 and n_cis_ms > 0:
            r_mrna_ms, _ = stats.pearsonr(M_mrna[ok_ms, j_r], M_ms_ph[ok_ms, j_r])
            r_prot_ms = float(stats.pearsonr(M_ms_pr[ok_prot, j_r], M_ms_ph[ok_prot, j_r])[0]) if ok_prot.sum() >= 25 else np.nan
            if ok_all.sum() >= 25:
                p_vec_wc = M_pred_ph[ok_all, j_r] if n_cis_133 > 0 else M_pred_ks[ok_all, j_r]
                p_vec_unc = M_pred_ph_raw[ok_all, j_r] if n_cis_133 > 0 else M_pred_ks_raw[ok_all, j_r]
                r_pred_ms, p_pred_ms = stats.pearsonr(p_vec_wc, M_ms_ph[ok_all, j_r])
                r_pred_unc_ms = float(stats.pearsonr(p_vec_unc, M_ms_ph[ok_all, j_r])[0])
                perm_idx = rng_p.permutation(int(ok_all.sum()))
                r_perm_ms = float(stats.pearsonr(p_vec_wc[perm_idx], M_ms_ph[ok_all, j_r])[0])
            else:
                r_pred_ms, p_pred_ms, r_pred_unc_ms, r_perm_ms = np.nan, np.nan, np.nan, np.nan

            hi_mrna = ok_all & (zm >= 0.5)
            n_hi = int(hi_mrna.sum())
            if n_hi >= 10:
                unact_ms = zy_ms[hi_mrna] < 0.0
                unact_pred = zy_pr[hi_mrna] < 0.0
                pct_unact_ms = 100.0 * float(unact_ms.mean())
                pct_unact_pred = 100.0 * float(unact_pred.mean())
                concord_hi = 100.0 * float((unact_ms == unact_pred).mean())
                auroc_unact = float(roc_auc_score(unact_ms.astype(int), -zy_pr[hi_mrna])) if (unact_ms.sum() >= 3 and (~unact_ms).sum() >= 3) else np.nan
                gap_ms_hi = float(np.mean(zm[hi_mrna] - zy_ms[hi_mrna]))
                gap_pred_hi = float(np.mean(zm[hi_mrna] - zy_pr[hi_mrna]))
            else:
                pct_unact_ms = pct_unact_pred = concord_hi = auroc_unact = gap_ms_hi = gap_pred_hi = np.nan

            best_ca, best_gap_ms, best_gap_pr = "", -99.0, np.nan
            for ca in sorted(np.unique(ca_arr[ok_all])):
                mca = ok_all & (ca_arr == ca)
                if mca.sum() < 15:
                    continue
                mca_hi = mca & (zm >= 0.5)
                n_ca_hi = int(mca_hi.sum())
                r_ca_mrna_ms = float(stats.pearsonr(M_mrna[mca, j_r], M_ms_ph[mca, j_r])[0]) if (np.std(M_mrna[mca, j_r]) > 1e-8 and np.std(M_ms_ph[mca, j_r]) > 1e-8) else np.nan
                if n_ca_hi >= 5:
                    mu_m = float(np.mean(zm[mca_hi]))
                    mu_y_ms = float(np.mean(zy_ms[mca_hi]))
                    mu_y_pr = float(np.mean(zy_pr[mca_hi]))
                    gap_c_ms = mu_m - mu_y_ms
                    gap_c_pr = mu_m - mu_y_pr
                    pct_hi_low = 100.0 * float((zy_ms[mca_hi] < 0.0).mean())
                else:
                    mu_m, mu_y_ms, mu_y_pr = float(np.mean(zm[mca])), float(np.mean(zy_ms[mca])), float(np.mean(zy_pr[mca]))
                    gap_c_ms = gap_c_pr = pct_hi_low = np.nan
                cancer_hit_rows.append({
                    "rtk_symbol": rg,
                    "rtk_family": rtk_fam_map[rg],
                    "cancer_type": ca,
                    "n_tumors": int(mca.sum()),
                    "n_high_mrna_tumors_in_cancer": n_ca_hi,
                    "within_cancer_r_mrna_vs_ms_phospho": round(r_ca_mrna_ms, 4) if np.isfinite(r_ca_mrna_ms) else np.nan,
                    "mean_receptor_mrna_z": round(mu_m, 4),
                    "mean_ms_receptor_phospho_z": round(mu_y_ms, 4),
                    "mean_pred_receptor_phospho_z": round(mu_y_pr, 4),
                    "decoupling_gap_mrna_minus_ms_phospho": round(gap_c_ms, 4) if np.isfinite(gap_c_ms) else np.nan,
                    "decoupling_gap_mrna_minus_pred_phospho": round(gap_c_pr, 4) if np.isfinite(gap_c_pr) else np.nan,
                    "pct_high_mrna_low_ms_phospho_in_cancer": round(pct_hi_low, 2) if np.isfinite(pct_hi_low) else np.nan,
                })
                if n_ca_hi >= 5 and np.isfinite(gap_c_ms) and gap_c_ms > best_gap_ms:
                    best_ca, best_gap_ms, best_gap_pr = ca, gap_c_ms, gap_c_pr
        else:
            r_mrna_ms = r_prot_ms = r_pred_ms = p_pred_ms = r_pred_unc_ms = r_perm_ms = np.nan
            n_hi = 0
            pct_unact_ms = pct_unact_pred = concord_hi = auroc_unact = gap_ms_hi = gap_pred_hi = np.nan
            best_ca, best_gap_ms, best_gap_pr = "Not detected by MS or insufficient sample size", np.nan, np.nan

        if rg in {"ERBB2", "EGFR"}:
            ctrl_tag = "Coupled_Amplification_Positive_Control"
        elif rg == "IGF1R":
            ctrl_tag = "Archetypal_Decoupled_Positive_Control"
        elif n_cis_ms == 0 or n_obs_tumors < 25:
            ctrl_tag = "MS_Undetected_Low_Abundance_RTK"
        else:
            ctrl_tag = "Pan_RTK_Screen"

        rtk_rows.append({
            "rtk_symbol": rg,
            "rtk_family": rtk_fam_map[rg],
            "role": ctrl_tag,
            "pred_readout_source": pred_source,
            "ksea_status_33k": f"Covered ({n_sub_33} edges)" if n_sub_33 >= 5 else "uncovered (<5 substrates)",
            "n_cis_sites_catalogue_133k": n_cis_133,
            "n_cis_sites_measured_ms": n_cis_ms,
            "n_tumors_ms_observed": n_obs_tumors,
            "n_high_mrna_tumors_z_ge_05": n_hi,
            "mrna_centering_mode": "within_cohort_centered_matched_to_tmt_ms",
            "pearson_r_pred_vs_ms_phospho": round(float(r_pred_ms), 4) if np.isfinite(r_pred_ms) else np.nan,
            "p_pred_vs_ms_phospho": float(p_pred_ms) if np.isfinite(p_pred_ms) else np.nan,
            "pearson_r_pred_uncentered_vs_ms_phospho": round(float(r_pred_unc_ms), 4) if np.isfinite(r_pred_unc_ms) else np.nan,
            "pearson_r_receptor_mrna_vs_ms_phospho": round(float(r_mrna_ms), 4) if np.isfinite(r_mrna_ms) else np.nan,
            "pearson_r_ms_parent_prot_vs_ms_phospho": round(float(r_prot_ms), 4) if np.isfinite(r_prot_ms) else np.nan,
            "permuted_negctrl_r_vs_ms_phospho": round(float(r_perm_ms), 4) if np.isfinite(r_perm_ms) else np.nan,
            "pct_unactivated_ms_among_high_mrna": round(pct_unact_ms, 2) if np.isfinite(pct_unact_ms) else np.nan,
            "pct_unactivated_pred_among_high_mrna": round(pct_unact_pred, 2) if np.isfinite(pct_unact_pred) else np.nan,
            "concordance_pred_vs_ms_in_high_mrna_pct": round(concord_hi, 2) if np.isfinite(concord_hi) else np.nan,
            "auroc_detect_unactivated_high_mrna": round(auroc_unact, 4) if np.isfinite(auroc_unact) else np.nan,
            "high_mrna_decoupling_gap_ms": round(gap_ms_hi, 4) if np.isfinite(gap_ms_hi) else np.nan,
            "high_mrna_decoupling_gap_pred": round(gap_pred_hi, 4) if np.isfinite(gap_pred_hi) else np.nan,
            "top_decoupled_cancer_type": best_ca,
            "top_cancer_decoupling_gap_ms": round(best_gap_ms, 4) if np.isfinite(best_gap_ms) and best_gap_ms > -90 else np.nan,
            "top_cancer_decoupling_gap_pred": round(best_gap_pr, 4) if np.isfinite(best_gap_pr) else np.nan,
        })

    df_rtk58 = pd.DataFrame(rtk_rows)
    df_rtk58.to_csv(TBL_DIR / "TABLE_S18I_58_HUMAN_RTKS_PANCANCER_DECOUPLING.tsv", sep="\t", index=False)
    df_ca_hits = pd.DataFrame(cancer_hit_rows).sort_values("decoupling_gap_mrna_minus_ms_phospho", ascending=False)
    df_ca_hits.to_csv(TBL_DIR / "TABLE_S18I_RTK_CANCER_TYPE_DECOUPLING_TOP_HITS.tsv", sep="\t", index=False)

    obs_rtks = df_rtk58[df_rtk58["n_tumors_ms_observed"] >= 25].sort_values("pct_unactivated_ms_among_high_mrna", ascending=False)
    print(f"[Fig. S18i] Done in {time.time()-t0:.1f}s | MS-evaluable RTKs (>=25 tumors): {len(obs_rtks)} / 58", flush=True)
    print(obs_rtks[["rtk_symbol", "rtk_family", "n_tumors_ms_observed", "pearson_r_pred_vs_ms_phospho", "pearson_r_receptor_mrna_vs_ms_phospho", "pct_unactivated_ms_among_high_mrna", "auroc_detect_unactivated_high_mrna", "top_decoupled_cancer_type", "top_cancer_decoupling_gap_ms"]].head(20).to_string(index=False), flush=True)


# =============================================================================
# MODULE 4: FIG. S20f & S20i — 18-Cohort Bypass Robustness/LOCO & Multi-TKI IC50 Ratio
# =============================================================================
def run_module_s20fi() -> None:
    t0 = time.time()
    print("[Fig. S20f,i] Running 18-cohort substrate library/aggregation/LOCO & 7-TKI IC50_FGFR1/IC50_KDR dose-response...", flush=True)

    av2 = ROOT / "01_data/03_results/atlas_v2/bulk"
    fgfr_exp = ROOT / "experiments/bulk/fgfr1_bypass_20261130"
    fgfr_cache = fgfr_exp / "cache"

    with h5py.File(av2 / "Paired.kidney_clark2019.tumor/D_shared.h5", "r") as fd, \
         h5py.File(av2 / "Paired.kidney_clark2019.tumor/Y_total_133113.h5", "r") as f133:
        sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in fd["site_keys"][:]]
        sk133 = [x.decode() if isinstance(x, bytes) else str(x) for x in f133["site_keys"][:]]
    s33_map = {k: i for i, k in enumerate(sk33)}
    s133_map = {k: i for i, k in enumerate(sk133)}

    acc2gene: Dict[str, str] = {}
    with (resolve_reference_file("uniprot_reviewed_human.tsv", ROOT)).open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            ac = str(r.get("Entry", "")).strip()
            gs = str(r.get("Gene Names (primary)", "")).strip()
            if ac and gs and gs != "nan":
                acc2gene[ac] = gs.split()[0].split(";")[0].upper()

    lib_sks: Dict[str, Dict[str, Set[str]]] = {
        "TK_Curated_Union": {"FGFR1": set(), "VEGFR": set()},
        "PhosphoSitePlus": {"FGFR1": set(), "VEGFR": set()},
        "SIGNOR": {"FGFR1": set(), "VEGFR": set()},
        "OmniPath": {"FGFR1": set(), "VEGFR": set()},
        "SIGNOR_OmniPath_Combined": {"FGFR1": set(), "VEGFR": set()},
    }

    tk_df = pd.read_csv(ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv", sep="\t")
    for _, r in tk_df[tk_df["source"] == "tk_union"].iterrows():
        kg = str(r["kinase"]).strip().upper()
        sk = str(r["site_key"]).strip()
        if kg == "FGFR1":
            lib_sks["TK_Curated_Union"]["FGFR1"].add(sk)
        elif kg in ("KDR", "FLT1"):
            lib_sks["TK_Curated_Union"]["VEGFR"].add(sk)

    op_comm = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv", sep="\t")
    op_comm = op_comm[op_comm["modification"] == "phosphorylation"]
    for _, r in op_comm.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        srcs = str(r["sources"])
        if "PhosphoSite" in srcs:
            if kg == "FGFR1":
                lib_sks["PhosphoSitePlus"]["FGFR1"].add(sk)
            elif kg in ("KDR", "FLT1", "FLT4"):
                lib_sks["PhosphoSitePlus"]["VEGFR"].add(sk)

    op_acad = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    op_acad = op_acad[op_acad["modification"] == "phosphorylation"]
    for _, r in op_acad.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        if kg == "FGFR1":
            lib_sks["OmniPath"]["FGFR1"].add(sk)
            lib_sks["SIGNOR_OmniPath_Combined"]["FGFR1"].add(sk)
        elif kg in ("KDR", "FLT1", "FLT4"):
            lib_sks["OmniPath"]["VEGFR"].add(sk)
            lib_sks["SIGNOR_OmniPath_Combined"]["VEGFR"].add(sk)

    sig = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/signor/signor_human_all_20261115.tsv", sep="\t", low_memory=False)
    sig = sig[(sig["MECHANISM"].astype(str).str.lower() == "phosphorylation") & (sig["DATABASEB"].astype(str).str.upper() == "UNIPROT")].dropna(subset=["RESIDUE", "ENTITYA", "IDB"])
    aa3 = {"SER": "S", "THR": "T", "TYR": "Y"}
    for _, r in sig.iterrows():
        kg = str(r["ENTITYA"]).strip().upper()
        acc = str(r["IDB"]).strip().split("-")[0]
        m = re.match(r"^(Ser|Thr|Tyr)(\d+)$", str(r["RESIDUE"]).strip(), flags=re.I)
        if m:
            sk = f"{acc}:{aa3[m.group(1).upper()]}{m.group(2)}"
            if kg == "FGFR1":
                lib_sks["SIGNOR"]["FGFR1"].add(sk)
                lib_sks["SIGNOR_OmniPath_Combined"]["FGFR1"].add(sk)
            elif kg in ("KDR", "FLT1", "FLT4"):
                lib_sks["SIGNOR"]["VEGFR"].add(sk)
                lib_sks["SIGNOR_OmniPath_Combined"]["VEGFR"].add(sk)

    lib_idx33: Dict[str, Tuple[List[int], List[int], Set[str], Set[str]]] = {}
    needed_133_v = set()
    lib_idx133: Dict[str, Tuple[List[int], List[int]]] = {}
    for lnm, d_pair in lib_sks.items():
        f_33 = sorted([s33_map[k] for k in d_pair["FGFR1"] if k in s33_map])
        v_33 = sorted([s33_map[k] for k in d_pair["VEGFR"] if k in s33_map])
        f_133 = sorted([s133_map[k] for k in d_pair["FGFR1"] if k in s133_map])
        v_133 = sorted([s133_map[k] for k in d_pair["VEGFR"] if k in s133_map])
        needed_133_v.update(f_133)
        needed_133_v.update(v_133)
        fg_genes = {acc2gene[k.split(":")[0]] for k in d_pair["FGFR1"] if k.split(":")[0] in acc2gene}
        vg_genes = {acc2gene[k.split(":")[0]] for k in d_pair["VEGFR"] if k.split(":")[0] in acc2gene}
        lib_idx33[lnm] = (f_33, v_33, fg_genes, vg_genes)
        lib_idx133[lnm] = (f_133, v_133)
        print(f"  [S20f Library {lnm}] 33k=(FGFR1:{len(f_33)}, VEGFR:{len(v_33)}) | 133k=(FGFR1:{len(f_133)}, VEGFR:{len(v_133)})", flush=True)

    n133_sorted = sorted(needed_133_v)
    n133_local = {c: i for i, c in enumerate(n133_sorted)}

    def z_vec(a: np.ndarray) -> np.ndarray:
        v = np.asarray(a, dtype=np.float64)
        sd = np.nanstd(v)
        return (v - np.nanmean(v)) / (sd if sd > 1e-8 else 1.0)

    def extract_cohort_all_variants(cid: str, expr_p: Path) -> pd.DataFrame:
        cdir = av2 / cid
        with h5py.File(cdir / "D_shared.h5", "r") as fd:
            sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fd["sample_ids"][:]]
            D = fd["D_shared"][:].astype(np.float32)
        with h5py.File(cdir / "Y_total_133113.h5", "r") as f133:
            Y133_s = f133["Y_total_133113"][:, n133_sorted].astype(np.float32)

        if expr_p.suffix == ".npz":
            npz = np.load(expr_p, allow_pickle=True)
            s2i = {str(s): i for i, s in enumerate(npz["sample_ids"])}
            oi = [s2i[s] for s in sids]
            mk = "mapped_log2" if "mapped_log2" in npz else "raw_log2_mapped"
            Xm = npz[mk][oi].astype(np.float64)
            vmap = {str(g).upper(): j for j, g in enumerate(npz["vocab"])}
            get_g = lambda g: Xm[:, vmap[g]] if g in vmap else None
        else:
            dfe = pd.read_csv(expr_p, sep="\t", low_memory=False)
            gc_c = dfe.columns[1] if (dfe.shape[1] > 2 and dfe.columns[1].lower() in ("gene_symbol", "symbol")) else dfe.columns[0]
            sids_c = [s if s in dfe.columns else s.split("::")[-1] for s in sids]
            Xr = dfe[sids_c].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if np.nanmax(Xr) >= 35.0:
                Xr = np.log2(np.maximum(Xr, 0.0) + 1.0)
            g2r: Dict[str, int] = {}
            for i_g, g_nm in enumerate(dfe[gc_c].astype(str)):
                g2r.setdefault(g_nm.strip().upper(), i_g)
            get_g = lambda g: Xr[g2r[g]] if g in g2r else None

        cols_out: Dict[str, Any] = {"sample_id": sids}
        for lnm in lib_sks:
            f33, v33, fg_set, vg_set = lib_idx33[lnm]
            f133_l = [n133_local[c] for c in lib_idx133[lnm][0]]
            v133_l = [n133_local[c] for c in lib_idx133[lnm][1]]

            if len(f33) >= 2 and len(v33) >= 2:
                cols_out[f"pred_dsh_{lnm}__mean"] = D[:, f33].mean(axis=1).astype(np.float64) - D[:, v33].mean(axis=1).astype(np.float64)
                cols_out[f"pred_dsh_{lnm}__median"] = np.median(D[:, f33], axis=1).astype(np.float64) - np.median(D[:, v33], axis=1).astype(np.float64)
            else:
                cols_out[f"pred_dsh_{lnm}__mean"] = Y133_s[:, f133_l].mean(axis=1).astype(np.float64) - Y133_s[:, v133_l].mean(axis=1).astype(np.float64)
                cols_out[f"pred_dsh_{lnm}__median"] = np.median(Y133_s[:, f133_l], axis=1).astype(np.float64) - np.median(Y133_s[:, v133_l], axis=1).astype(np.float64)

            fg_arrs = [get_g(g) for g in sorted(fg_set) if get_g(g) is not None]
            vg_arrs = [get_g(g) for g in sorted(vg_set) if get_g(g) is not None]
            if fg_arrs and vg_arrs:
                fm = np.column_stack(fg_arrs)
                vm = np.column_stack(vg_arrs)
                cols_out[f"sub_mrna_{lnm}__mean"] = np.nanmean(fm, axis=1) - np.nanmean(vm, axis=1)
                cols_out[f"sub_mrna_{lnm}__median"] = np.nanmedian(fm, axis=1) - np.nanmedian(vm, axis=1)

        m_f1 = get_g("FGFR1")
        vg_list = [get_g(g) for g in ("KDR", "FLT1") if get_g(g) is not None]
        if m_f1 is not None and vg_list:
            m_vg = np.nanmean(np.column_stack(vg_list), axis=1)
            cols_out["single_gene_mrna_fgfr1_minus_vegfr"] = z_vec(m_f1) - z_vec(m_vg)
        return pd.DataFrame(cols_out)

    c_sources = {
        "JAVELIN.Renal101": fgfr_cache / "JAVELIN.Renal101_mrna_controls.npz",
        "cBioPortal.rcc_iatlas_immotion150_2018": ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.rcc_iatlas_immotion150_2018/expression_TPM.tsv.gz",
        "ArrayExpress.E_MTAB_3267_EuroTARGET": ROOT / "01_data/02_processed/bulk/ArrayExpress.E_MTAB_3267_EuroTARGET/expression_log2RMA.tsv.gz",
        "Braun2020.CheckMate_RCC_025_009_010": ROOT / "01_data/02_processed/bulk/Braun2020.CheckMate_RCC_025_009_010/expression_CPM.tsv.gz",
        "GEO.GSE140082_ICON7": ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_mrna_controls.npz",
        "GEO.GSE104645_mCRC": fgfr_cache / "GEO.GSE104645_mCRC_mrna_controls.npz",
        "GEO.GSE72970_mCRC": fgfr_cache / "GEO.GSE72970_mCRC_mrna_controls.npz",
        "GEO.GSE79671_GBM_Bevacizumab": fgfr_cache / "GEO.GSE79671_GBM_Bevacizumab_mrna_controls.npz",
        "Figshare.Yamauchi2023_HCC_Lenvatinib": fgfr_cache / "Figshare.Yamauchi2023_HCC_Lenvatinib_mrna_controls.npz",
        "GEO.GSE109211_STORM_HCC": fgfr_cache / "GEO.GSE109211_STORM_HCC_mrna_controls.npz",
        "GEO.GSE281304": ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/3_geo_treatment/GEO.GSE281304/expression_TPM.tsv.gz",
        "Novartis.PDXE": fgfr_cache / "Novartis.PDXE_mrna_controls.npz",
    }
    for cc in ["KIRC", "LIHC", "OV", "GBM", "LGG", "COAD", "READ", "KIRP", "LUAD", "SARC", "THCA", "STAD", "SKCM", "HNSC", "BRCA"]:
        cid = f"Toil.TCGA.{cc}.tumor"
        p_t = ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/1_atlas_core/{cid}/expression_TPM.tsv.gz"
        if (av2 / cid / "D_shared.h5").is_file() and p_t.is_file():
            c_sources[cid] = p_t

    dm = {k: extract_cohort_all_variants(k, v) for k, v in c_sources.items()}
    dm["Toil.TCGA.COADREAD.tumor"] = pd.concat([dm["Toil.TCGA.COAD.tumor"], dm["Toil.TCGA.READ.tumor"]], ignore_index=True)

    jav = pd.read_csv(fgfr_cache / "JAVELIN.Renal101_samples.tsv", sep="\t").merge(dm["JAVELIN.Renal101"], on="sample_id")
    im = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/immotion150_263_replication_scores.tsv", sep="\t").merge(dm["cBioPortal.rcc_iatlas_immotion150_2018"], on="sample_id")
    eu = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/emtab3267_53_replication_scores.tsv", sep="\t").merge(dm["ArrayExpress.E_MTAB_3267_EuroTARGET"], on="sample_id")
    chk_raw = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/checkmate_311_replication_scores.tsv", sep="\t")
    _pfs_cnsr = pd.to_numeric(chk_raw["PFS_CNSR"], errors="coerce")
    _pfs_vals = set(_pfs_cnsr.dropna().unique().tolist())
    assert _pfs_vals.issubset({0, 1}), f"CheckMate PFS_CNSR schema violation: expected binary {{0, 1}}, got {_pfs_vals}"
    assert float(_pfs_cnsr.mean()) >= 0.35, f"CheckMate PFS_CNSR event fraction {_pfs_cnsr.mean():.3f} < 0.35; verify 1=event vs 1=censored schema explicitly (no auto-flip)"
    chk = chk_raw.assign(ev=_pfs_cnsr).merge(dm["Braun2020.CheckMate_RCC_025_009_010"], left_on="RNA_ID", right_on="sample_id")
    ic = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_clinical.tsv", sep="\t").merge(dm["GEO.GSE140082_ICON7"], on="sample_id")
    g104 = pd.read_csv(fgfr_cache / "GEO.GSE104645_mCRC_samples.tsv", sep="\t").merge(dm["GEO.GSE104645_mCRC"], on="sample_id")
    g72 = pd.read_csv(fgfr_cache / "GEO.GSE72970_mCRC_samples.tsv", sep="\t").merge(dm["GEO.GSE72970_mCRC"], on="sample_id")
    g79 = pd.read_csv(fgfr_cache / "GEO.GSE79671_GBM_Bevacizumab_samples.tsv", sep="\t").merge(dm["GEO.GSE79671_GBM_Bevacizumab"], on="sample_id")
    yam = pd.read_csv(fgfr_cache / "Figshare.Yamauchi2023_HCC_Lenvatinib_samples.tsv", sep="\t").merge(dm["Figshare.Yamauchi2023_HCC_Lenvatinib"], on="sample_id")

    tcga_surv = pd.read_csv(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/tcga_primary_clinical_survival.tsv", sep="\t")
    tcga_surv["pid12"] = tcga_surv["patient_id"].astype(str).str.slice(0, 12)
    con = sqlite3.connect(str(ROOT / "01_data/03_results/atlas/database/atlas.sqlite"))
    df_tr = pd.read_sql_query("SELECT source_patient_id, therapeutic_agents FROM clinical_treatment_events WHERE study_id LIKE '%TCGA%' AND therapeutic_agents != ''", con)
    con.close()
    TCGA_NON_FGFR_ANTIVEGF_RE = (
        "bevacizumab|avastin|sunitinib|sutent|sorafenib|nexavar|"
        "axitinib|inlyta|cabozantinib|regorafenib|stivarga|vandetanib"
    )
    TCGA_FGFR_ACTIVE_RE = (
        "lenvatinib|lenvima|nintedanib|pazopanib|votrient|"
        "erdafitinib|pemigatinib|infigratinib|ponatinib"
    )
    _tr_pid12 = df_tr["source_patient_id"].astype(str).str.slice(0, 12)
    vegf_pids = (
        set(_tr_pid12[df_tr["therapeutic_agents"].str.contains(TCGA_NON_FGFR_ANTIVEGF_RE, case=False, na=False)])
        - set(_tr_pid12[df_tr["therapeutic_agents"].str.contains(TCGA_FGFR_ACTIVE_RE, case=False, na=False)])
    )

    cohorts_18 = [
        ("JAVELIN Renal 101 — Avelumab+Axitinib (ccRCC)", jav[jav["arm_label"] == "Avelumab+Axitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("JAVELIN Renal 101 — Sunitinib (ccRCC)", jav[jav["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("IMmotion150 — Atezolizumab+Bevacizumab (ccRCC)", im[im["arm_label"] == "Atezolizumab+Bevacizumab"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("IMmotion150 — Sunitinib (ccRCC)", im[im["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("EuroTARGET E-MTAB-3267 — Sunitinib (ccRCC)", eu, "pfs_months", "pfs_event", "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3267"),
        ("ICON7 GSE140082 — Bevacizumab+Chemo (OV)", ic[ic["bevacizumab_arm"] == 1], "pfs_months", "pfs_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140082"),
        ("GSE104645 Okita — 1L Bevacizumab+Chemo (mCRC)", g104[g104["is_1l_bevacizumab"] == 1], "pfs_1l_months", "pfs_1l_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104645"),
        ("GSE72970 Del Rio — 1L Bevacizumab+Chemo (mCRC)", g72[g72["is_bevacizumab"] == 1], "pfs_months", "pfs_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72970"),
        ("GSE79671 Urup — Bevacizumab Combo (GBM)", g79, "os_months", "os_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79671"),
    ]
    for nm, ccs, cid in [
        ("TCGA-KIRC — Anti-VEGF Treated", ["KIRC"], "Toil.TCGA.KIRC.tumor"),
        ("TCGA-LIHC — Sorafenib Treated", ["LIHC"], "Toil.TCGA.LIHC.tumor"),
        ("TCGA-OV — Bevacizumab Treated", ["OV"], "Toil.TCGA.OV.tumor"),
        ("TCGA-GBM — Bevacizumab Treated", ["GBM"], "Toil.TCGA.GBM.tumor"),
        ("TCGA-LGG — Bevacizumab Treated", ["LGG"], "Toil.TCGA.LGG.tumor"),
        ("TCGA-COAD/READ — Bevacizumab Treated", ["COAD", "READ"], "Toil.TCGA.COADREAD.tumor"),
        ("TCGA-KIRP — Sunitinib/Sorafenib Treated", ["KIRP"], "Toil.TCGA.KIRP.tumor"),
        ("TCGA-LUAD — Bevacizumab Treated", ["LUAD"], "Toil.TCGA.LUAD.tumor"),
        ("TCGA-SARC — Non-FGFR Anti-VEGF Treated", ["SARC"], "Toil.TCGA.SARC.tumor"),
    ]:
        sub_t = tcga_surv[tcga_surv["cancer_code"].isin(ccs) & tcga_surv["pid12"].isin(vegf_pids)].merge(dm[cid], on="sample_id")
        cohorts_18.append((nm, sub_t, "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"))

    _g104_id_col = "patient_id" if "patient_id" in g104.columns else "sample_id"
    _g104_a1_ids = set(g104.loc[g104["is_1l_bevacizumab"] == 1, _g104_id_col].astype(str))
    _g104_c_1l = g104[(g104["is_1l_chemo_alone"] == 1) & (~g104[_g104_id_col].astype(str).isin(_g104_a1_ids))].copy()
    _g104_c_1l_ids = set(_g104_c_1l[_g104_id_col].astype(str))
    _g104_2l_dedup = g104[
        (g104["has_2l_anti_egfr"] == 1)
        & (~g104[_g104_id_col].astype(str).isin(_g104_a1_ids | _g104_c_1l_ids))
    ].copy()
    assert len((_g104_a1_ids | _g104_c_1l_ids) & set(_g104_2l_dedup[_g104_id_col].astype(str))) == 0, (
        "GSE104645 1L-Bev/1L-Chemo/2L-EGFR patient overlap not eliminated!"
    )
    neg_7 = [
        ("IMmotion150 — Atezolizumab Alone", im[im["arm_label"] == "Atezolizumab"], "pfs_months", "pfs_event"),
        ("CheckMate — Nivolumab Alone", chk[chk["Arm"] == "NIVOLUMAB"], "PFS", "ev"),
        ("CheckMate 025 — Everolimus Alone", chk[chk["Arm"] == "EVEROLIMUS"], "PFS", "ev"),
        ("ICON7 — Chemo Alone", ic[ic["bevacizumab_arm"] == 0], "pfs_months", "pfs_event"),
        ("GSE104645 — 1L Chemo Alone", _g104_c_1l, "pfs_1l_months", "pfs_1l_event"),
        ("GSE104645 — 2L Anti-EGFR (Excl. 1L Anti-VEGF & 1L Chemo)", _g104_2l_dedup, "pfs_egfr_months", "pfs_egfr_event"),
        ("GSE72970 — 1L Chemo Alone", g72[g72["is_chemo_alone"] == 1], "pfs_months", "pfs_event"),
    ]

    s20f_lib_rows = []
    score_specs = []
    for lnm in ["TK_Curated_Union", "PhosphoSitePlus", "SIGNOR", "OmniPath", "SIGNOR_OmniPath_Combined"]:
        for agg in ("mean", "median"):
            score_specs.append((lnm, agg, "Predicted_Substrate_Phospho", f"pred_dsh_{lnm}__{agg}"))
            score_specs.append((lnm, agg, "Substrate_mRNA_Pathway_Baseline", f"sub_mrna_{lnm}__{agg}"))

    primary_per_cohort = None
    for lnm, agg, rtype, col_nm in score_specs:
        lhrs_18, ns_18, evs_18 = [], 0, 0
        for c_lbl, dfa, tc, ec, url in cohorts_18:
            if col_nm not in dfa.columns:
                continue
            sp = cox_continuous_and_median(pd.to_numeric(dfa[tc], errors="coerce").to_numpy(float), pd.to_numeric(dfa[ec], errors="coerce").to_numpy(float), dfa[col_nm].values)
            if np.isfinite(sp["log_hr"]) and np.isfinite(sp["se_log_hr"]):
                lhrs_18.append((c_lbl, sp["n"], sp["events"], sp["log_hr"], sp["se_log_hr"], sp["hr"], sp["ci_lo"], sp["ci_hi"], sp["p"], url))
                ns_18 += sp["n"]
                evs_18 += sp["events"]
        mp18 = dersimonian_laird_meta(np.array([x[3] for x in lhrs_18]), np.array([x[4] for x in lhrs_18]))

        lhrs_neg, ses_neg = [], []
        for _, dfa, tc, ec in neg_7:
            if col_nm not in dfa.columns:
                continue
            sn = cox_continuous_and_median(pd.to_numeric(dfa[tc], errors="coerce").to_numpy(float), pd.to_numeric(dfa[ec], errors="coerce").to_numpy(float), dfa[col_nm].values)
            if np.isfinite(sn["log_hr"]) and np.isfinite(sn["se_log_hr"]):
                lhrs_neg.append(sn["log_hr"])
                ses_neg.append(sn["se_log_hr"])
        mp_neg = dersimonian_laird_meta(np.array(lhrs_neg), np.array(ses_neg))

        sp_yam = cox_continuous_and_median(yam["pfs_months"].to_numpy(float), yam["pfs_event"].to_numpy(float), yam[col_nm].values) if col_nm in yam.columns else {"hr": np.nan, "p": np.nan}

        if lnm == "TK_Curated_Union" and agg == "mean" and rtype == "Predicted_Substrate_Phospho":
            primary_per_cohort = lhrs_18

        f33, v33, _, _ = lib_idx33[lnm]
        f133, v133 = lib_idx133[lnm]
        s20f_lib_rows.append({
            "substrate_library": lnm,
            "summary_operator": agg,
            "readout_type": rtype,
            "n_fgfr1_sites_33k_or_133k": f"{len(f33)} (133k:{len(f133)})",
            "n_vegfr_sites_33k_or_133k": f"{len(v33)} (133k:{len(v133)})",
            "k_antivegf_cohorts": mp18["k"],
            "n_antivegf_patients": ns_18,
            "n_antivegf_events": evs_18,
            "pooled_antivegf_hr": round(mp18["est_re"], 4),
            "pooled_ci95_lo": round(mp18["ci_lo_re"], 4),
            "pooled_ci95_hi": round(mp18["ci_hi_re"], 4),
            "pooled_antivegf_p": mp18["p_re"],
            "heterogeneity_I2_pct": round(mp18["I2_pct"], 1),
            "negctrl_7cohorts_pooled_hr": round(mp_neg["est_re"], 4),
            "negctrl_7cohorts_ci95_lo": round(mp_neg["ci_lo_re"], 4),
            "negctrl_7cohorts_ci95_hi": round(mp_neg["ci_hi_re"], 4),
            "negctrl_7cohorts_p": mp_neg["p_re"],
            "lenvatinib_reverse_test_hr": round(sp_yam["hr"], 4) if np.isfinite(sp_yam["hr"]) else np.nan,
            "lenvatinib_reverse_test_p": sp_yam["p"],
        })

    lhrs_sg, ses_sg = [], []
    for _, dfa, tc, ec, _ in cohorts_18:
        sm = cox_continuous_and_median(pd.to_numeric(dfa[tc], errors="coerce").to_numpy(float), pd.to_numeric(dfa[ec], errors="coerce").to_numpy(float), dfa["single_gene_mrna_fgfr1_minus_vegfr"].values)
        lhrs_sg.append(sm["log_hr"])
        ses_sg.append(sm["se_log_hr"])
    mp_sg = dersimonian_laird_meta(np.array(lhrs_sg), np.array(ses_sg))
    pd.DataFrame([{
        "baseline": "Single_Gene_FGFR1_minus_VEGFR_mRNA",
        "k_antivegf_cohorts": mp_sg["k"],
        "pooled_antivegf_hr": round(mp_sg["est_re"], 4),
        "pooled_ci95_lo": round(mp_sg["ci_lo_re"], 4),
        "pooled_ci95_hi": round(mp_sg["ci_hi_re"], 4),
        "pooled_antivegf_p": mp_sg["p_re"],
        "heterogeneity_I2_pct": round(mp_sg["I2_pct"], 1),
    }]).to_csv(TBL_DIR / "SUPP_TABLE_S20_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)

    df_s20f_lib = pd.DataFrame(s20f_lib_rows)
    df_s20f_lib.to_csv(TBL_DIR / "TABLE_S20F_BYPASS_LIBRARY_AGGREGATION_ROBUSTNESS.tsv", sep="\t", index=False)

    k_eff = len(primary_per_cohort) if primary_per_cohort is not None else 0
    assert primary_per_cohort is not None and k_eff >= 15, f"Expected >=15 evaluable Anti-VEGF cohorts for LOCO, got {k_eff}"
    loco_rows = []
    all_lhr = np.array([x[3] for x in primary_per_cohort])
    all_se = np.array([x[4] for x in primary_per_cohort])
    mp_full = dersimonian_laird_meta(all_lhr, all_se)
    loco_rows.append({
        "omitted_cohort": f"NONE (All {k_eff} Anti-VEGF Cohorts Included)",
        "omitted_n_patients": 0,
        "remaining_k": k_eff,
        "remaining_n_patients": sum(x[1] for x in primary_per_cohort),
        "remaining_n_events": sum(x[2] for x in primary_per_cohort),
        "pooled_hr": round(mp_full["est_re"], 4),
        "ci95_lo": round(mp_full["ci_lo_re"], 4),
        "ci95_hi": round(mp_full["ci_hi_re"], 4),
        "p_value": mp_full["p_re"],
        "I2_pct": round(mp_full["I2_pct"], 1),
        "omitted_cohort_individual_hr": np.nan,
        "source_url": "https://portal.gdc.cancer.gov/",
    })
    for idx_om in range(k_eff):
        keep = [j for j in range(k_eff) if j != idx_om]
        mp_loo = dersimonian_laird_meta(all_lhr[keep], all_se[keep])
        om = primary_per_cohort[idx_om]
        loco_rows.append({
            "omitted_cohort": om[0],
            "omitted_n_patients": int(om[1]),
            "remaining_k": k_eff - 1,
            "remaining_n_patients": sum(primary_per_cohort[j][1] for j in keep),
            "remaining_n_events": sum(primary_per_cohort[j][2] for j in keep),
            "pooled_hr": round(mp_loo["est_re"], 4),
            "ci95_lo": round(mp_loo["ci_lo_re"], 4),
            "ci95_hi": round(mp_loo["ci_hi_re"], 4),
            "p_value": mp_loo["p_re"],
            "I2_pct": round(mp_loo["I2_pct"], 1),
            "omitted_cohort_individual_hr": round(float(om[5]), 4),
            "source_url": om[9],
        })
    df_s20f_loco = pd.DataFrame(loco_rows)
    df_s20f_loco.to_csv(TBL_DIR / "TABLE_S20F_LEAVE_ONE_COHORT_OUT_18.tsv", sep="\t", index=False)

    tki_biochem = [
        ("Infigratinib (BGJ398)", "Selective_FGFR1_3i_Positive_Control", 0.9, 180.0, "https://www.nature.com/articles/nm.3954"),
        ("Pazopanib", "Multi_Target_TKI", 140.0, 30.0, "https://pmc.ncbi.nlm.nih.gov/articles/PMC5563343/"),
        ("Lenvatinib", "Multi_Target_TKI_FGFR_Covering", 46.0, 4.0, "https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2020.01642/full"),
        ("Regorafenib", "Multi_Target_TKI", 202.0, 4.2, "https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2020.01642/full"),
        ("Sunitinib", "Multi_Target_TKI", 800.0, 10.0, "https://aacrjournals.org/clincancerres/article/9/1/327/289325/In-Vivo-Antitumor-Activity-of-SU11248-a-Novel"),
        ("Sorafenib", "Multi_Target_TKI", 580.0, 4.0, "https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2020.01642/full"),
        ("Axitinib", "Selective_VEGFR_TKI", 231.0, 0.2, "https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2020.01642/full"),
        ("Cabozantinib", "VEGFR2_MET_AXL_TKI", 5294.0, 0.035, "https://www.frontiersin.org/journals/oncology/articles/10.3389/fonc.2020.01642/full"),
    ]
    bio_map = {nm: (cls, ic_f, ic_k, ic_f / ic_k, math.log10(ic_f / ic_k), url) for nm, cls, ic_f, ic_k, url in tki_biochem}

    tcga_all_dm = pd.concat([dm[k] for k in dm if k.startswith("Toil.TCGA.") and k != "Toil.TCGA.COADREAD.tumor"], ignore_index=True).drop_duplicates("sample_id")
    tcga_m_all = tcga_surv.merge(tcga_all_dm, on="sample_id")

    def tcga_drug_df(drug_kw: str) -> pd.DataFrame:
        m = df_tr["therapeutic_agents"].str.contains(drug_kw, case=False, na=False)
        pids = set(df_tr.loc[m, "source_patient_id"].str.slice(0, 12))
        return tcga_m_all[tcga_m_all["pid12"].isin(pids)].copy()

    pcol_main = "pred_dsh_TK_Curated_Union__mean"
    scol_main = "sub_mrna_TK_Curated_Union__mean"

    depmap_dirs = sorted(av2.glob("DepMap26Q1.*"))
    dm_parts = []
    for d in depmap_dirs:
        tpm_p = ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/1_atlas_core/{d.name}/expression_TPM.tsv.gz"
        if (d / "D_shared.h5").is_file() and tpm_p.is_file():
            sc_d = extract_cohort_all_variants(d.name, tpm_p)[["sample_id", pcol_main, scol_main]]
            sc_d["depmap_id"] = sc_d["sample_id"].map(lambda s: str(s).split("::")[-1].split("|")[0])
            dm_parts.append(sc_d)
    df_depmap = pd.concat(dm_parts, ignore_index=True).drop_duplicates("depmap_id")

    ctrp = pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/CTRPAUCMatrix.csv", index_col=0)
    du = pd.read_csv(ROOT / "01_data/drug_response/intermediate/20260904_pan_drug/drug_universe.tsv", sep="\t")
    pc = pd.read_parquet(ROOT / "01_data/drug_response/intermediate/20260904_pan_drug/prism_curves_all.parquet")
    pc_w = pc.merge(du[["parent_drug_id", "drug"]], on="parent_drug_id").pivot_table(index="depmap_id", columns="drug", values="sensitivity", aggfunc="mean")

    ctrp_codes = {
        "Lenvatinib": "DPC-003771",
        "Pazopanib": "DPC-004936",
        "Sunitinib": "DPC-006130",
        "Sorafenib": "DPC-000083",
        "Axitinib": "DPC-000366",
        "Cabozantinib": "DPC-001428",
    }
    prism_names = {
        "Lenvatinib": "lenvatinib",
        "Pazopanib": "pazopanib",
        "Regorafenib": "regorafenib",
        "Sunitinib": "sunitinib",
        "Sorafenib": "sorafenib",
        "Axitinib": "axitinib",
        "Cabozantinib": "cabozantinib",
    }

    clin_tki_arms = [
        ("Lenvatinib", "Yamauchi 2023 — 1L Lenvatinib (HCC)", yam, "pfs_months", "pfs_event", "https://doi.org/10.6084/m9.figshare.22215760.v3"),
        ("Pazopanib", "TCGA — Pazopanib Treated (KIRC/SARC)", tcga_drug_df("pazopanib"), "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"),
        ("Regorafenib", "TCGA — Regorafenib Treated (Public Clinical Survival Audit)", tcga_drug_df("regorafenib"), "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"),
        ("Sunitinib", "JAVELIN Renal 101 — Sunitinib (ccRCC)", jav[jav["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("Sunitinib", "IMmotion150 — Sunitinib (ccRCC)", im[im["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("Sunitinib", "EuroTARGET E-MTAB-3267 — Sunitinib (ccRCC)", eu, "pfs_months", "pfs_event", "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3267"),
        ("Sunitinib", "TCGA — Sunitinib Treated (KIRC/KIRP)", tcga_drug_df("sunitinib"), "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"),
        ("Sorafenib", "TCGA-LIHC — Sorafenib Treated (HCC)", tcga_surv[(tcga_surv["cancer_code"] == "LIHC") & tcga_surv["pid12"].isin(vegf_pids)].merge(dm["Toil.TCGA.LIHC.tumor"], on="sample_id"), "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"),
        ("Sorafenib", "TCGA Pan-Cancer — All Sorafenib Treated", tcga_drug_df("sorafenib"), "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"),
        ("Axitinib", "JAVELIN Renal 101 — Avelumab+Axitinib (ccRCC)", jav[jav["arm_label"] == "Avelumab+Axitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("Cabozantinib", "TCGA — Cabozantinib Treated (Public Clinical Survival Audit)", tcga_drug_df("cabozantinib"), "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"),
    ]

    c109 = pd.read_csv(fgfr_cache / "GEO.GSE109211_STORM_HCC_samples.tsv", sep="\t").merge(dm["GEO.GSE109211_STORM_HCC"], on="sample_id")
    f281 = dm["GEO.GSE281304"].copy()
    f281["non_responder"] = f281["sample_id"].map(lambda s: int(str(s).split("-")[1]) in {1, 2, 3, 5, 7, 8, 12}).astype(float)
    yam["nr_mrecist"] = np.where(yam["Response_mRECIST"].isin(["CR", "PR"]), 0.0, np.where(yam["Response_mRECIST"].isin(["SD", "PD"]), 1.0, np.nan))
    pdxe = pd.read_csv(fgfr_cache / "Novartis.PDXE_samples.tsv", sep="\t").merge(dm["Novartis.PDXE"], on="sample_id")
    pdxe_bgj = pdxe[pdxe["BGJ398_mRECIST"].notna()].copy()
    pdxe_bgj["nr_bgj"] = (~pdxe_bgj["BGJ398_mRECIST"].isin(["CR", "PR"])).astype(float)

    bin_by_drug = {
        "Infigratinib (BGJ398)": ("Novartis PDXE — Infigratinib (BGJ398)", binary_nonresponse_or(pdxe_bgj["nr_bgj"].values, pdxe_bgj[pcol_main].values)),
        "Lenvatinib": ("Yamauchi 2023 — 1L Lenvatinib mRECIST", binary_nonresponse_or(yam["nr_mrecist"].values, yam[pcol_main].values)),
        "Sorafenib": ("STORM Phase III GSE109211 — Sorafenib", binary_nonresponse_or(c109.loc[c109["arm_label"] == "Sorafenib", "non_responder"].values.astype(float), c109.loc[c109["arm_label"] == "Sorafenib", pcol_main].values)),
        "Axitinib": ("NAXIVA Phase II GSE281304 — Neoadjuvant Axitinib", binary_nonresponse_or(f281["non_responder"].values, f281[pcol_main].values)),
    }

    s20i_rows = []
    for tki_nm, cohort_lbl, dfa, tc, ec, c_url in clin_tki_arms:
        cls, ic_f, ic_k, ratio, l10_rat, b_url = bio_map[tki_nm]
        tv = pd.to_numeric(dfa[tc], errors="coerce").to_numpy(float) if len(dfa) else np.array([])
        ev = pd.to_numeric(dfa[ec], errors="coerce").to_numpy(float) if len(dfa) else np.array([])
        if len(dfa) >= 12 and np.nansum(ev) >= 5:
            sp = cox_continuous_and_median(tv, ev, dfa[pcol_main].values)
            ss = cox_continuous_and_median(tv, ev, dfa[scol_main].values)
            note = "Evaluable_Clinical_Survival"
        else:
            sp = {"n": int(len(dfa)), "events": int(np.nansum(ev)) if len(dfa) else 0, "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "log_hr": np.nan, "se_log_hr": np.nan}
            ss = {"hr": np.nan, "p": np.nan, "log_hr": np.nan, "se_log_hr": np.nan}
            note = "Public_Clinical_Sample_Count_Below_Cox_Minimum (Evaluated_in_PRISM_CTRP_and_PDMR)"

        ctrp_rho, ctrp_n = np.nan, 0
        if tki_nm in ctrp_codes and ctrp_codes[tki_nm] in ctrp.columns:
            mc = df_depmap.merge(ctrp[[ctrp_codes[tki_nm]]], left_on="depmap_id", right_index=True).dropna()
            ctrp_n = len(mc)
            ctrp_rho = float(stats.spearmanr(mc[pcol_main].values, mc[ctrp_codes[tki_nm]].values)[0])

        prism_rho, prism_n = np.nan, 0
        if tki_nm in prism_names and prism_names[tki_nm] in pc_w.columns:
            mp_c = df_depmap.merge(pc_w[[prism_names[tki_nm]]], left_on="depmap_id", right_index=True).dropna()
            prism_n = len(mp_c)
            prism_rho = float(stats.spearmanr(mp_c[pcol_main].values, -mp_c[prism_names[tki_nm]].values)[0])

        bin_info = bin_by_drug.get(tki_nm)
        s20i_rows.append({
            "drug_name": tki_nm,
            "drug_class": cls,
            "ic50_fgfr1_nM": ic_f,
            "ic50_kdr_nM": ic_k,
            "ic50_fgfr1_over_kdr_ratio": round(ratio, 3),
            "log10_ic50_fgfr1_over_kdr": round(l10_rat, 4),
            "clinical_cohort": cohort_lbl,
            "clinical_status": note,
            "n_patients": sp["n"],
            "n_events": sp["events"],
            "pred_bypass_survival_hr": round(sp["hr"], 4) if np.isfinite(sp["hr"]) else np.nan,
            "pred_ci95_lo": round(sp["ci_lo"], 4) if np.isfinite(sp["ci_lo"]) else np.nan,
            "pred_ci95_hi": round(sp["ci_hi"], 4) if np.isfinite(sp["ci_hi"]) else np.nan,
            "pred_survival_p": sp["p"],
            "pred_log_hr": sp["log_hr"],
            "pred_se_log_hr": sp["se_log_hr"],
            "sub_mrna_survival_hr": round(ss["hr"], 4) if np.isfinite(ss["hr"]) else np.nan,
            "sub_mrna_survival_p": ss["p"],
            "binary_nonresponse_cohort": bin_info[0] if bin_info else "",
            "binary_nonresponse_or": round(bin_info[1]["or"], 4) if bin_info else np.nan,
            "binary_nonresponse_auroc": round(bin_info[1]["auroc"], 4) if bin_info else np.nan,
            "ctrp_n_lines": ctrp_n,
            "ctrp_bypass_resistance_spearman_rho": round(ctrp_rho, 4) if np.isfinite(ctrp_rho) else np.nan,
            "prism_n_lines": prism_n,
            "prism_bypass_resistance_spearman_rho": round(prism_rho, 4) if np.isfinite(prism_rho) else np.nan,
            "biochem_source_url": b_url,
            "clinical_source_url": c_url,
        })

    cls_i, icf_i, ick_i, rat_i, l10_i, burl_i = bio_map["Infigratinib (BGJ398)"]
    bi_inf = bin_by_drug["Infigratinib (BGJ398)"]
    s20i_rows.append({
        "drug_name": "Infigratinib (BGJ398)",
        "drug_class": cls_i,
        "ic50_fgfr1_nM": icf_i, "ic50_kdr_nM": ick_i,
        "ic50_fgfr1_over_kdr_ratio": round(rat_i, 5), "log10_ic50_fgfr1_over_kdr": round(l10_i, 4),
        "clinical_cohort": "Novartis PDXE — Infigratinib (Pan-FGFRi Positive Control)",
        "clinical_status": "Positive_Control_FGFR_Selective",
        "n_patients": bi_inf[1]["n"], "n_events": bi_inf[1]["n_nonresp"],
        "pred_bypass_survival_hr": np.nan, "pred_ci95_lo": np.nan, "pred_ci95_hi": np.nan, "pred_survival_p": np.nan,
        "pred_log_hr": np.nan, "pred_se_log_hr": np.nan, "sub_mrna_survival_hr": np.nan, "sub_mrna_survival_p": np.nan,
        "binary_nonresponse_cohort": bi_inf[0], "binary_nonresponse_or": round(bi_inf[1]["or"], 4), "binary_nonresponse_auroc": round(bi_inf[1]["auroc"], 4),
        "ctrp_n_lines": 0, "ctrp_bypass_resistance_spearman_rho": np.nan,
        "prism_n_lines": 0, "prism_bypass_resistance_spearman_rho": np.nan,
        "biochem_source_url": burl_i, "clinical_source_url": burl_i,
    })

    df_s20i = pd.DataFrame(s20i_rows)
    df_s20i.to_csv(TBL_DIR / "TABLE_S20I_MULTITKI_IC50_RATIO_DOSE_RESPONSE.tsv", sep="\t", index=False)

    ev_clin = df_s20i[df_s20i["pred_log_hr"].notna() & (df_s20i["clinical_cohort"] != "TCGA Pan-Cancer — All Sorafenib Treated")].copy()
    ev_clin_all = df_s20i[df_s20i["pred_log_hr"].notna() & (df_s20i["clinical_cohort"] != "TCGA-LIHC — Sorafenib Treated (HCC)")].copy()

    def wls_meta_reg(df_sub: pd.DataFrame) -> Dict[str, float]:
        x = df_sub["log10_ic50_fgfr1_over_kdr"].to_numpy(float)
        y = df_sub["pred_log_hr"].to_numpy(float)
        se = df_sub["pred_se_log_hr"].to_numpy(float)
        w = 1.0 / np.maximum(se ** 2, 1e-8)
        X = np.column_stack([np.ones_like(x), x])
        cov_b = np.linalg.inv(X.T @ (w[:, None] * X))
        beta = cov_b @ (X.T @ (w * y))
        se_b1 = math.sqrt(max(cov_b[1, 1], 1e-12))
        z_b1 = beta[1] / se_b1
        p_b1 = float(2.0 * stats.norm.sf(abs(z_b1)))
        r_p, p_p = stats.pearsonr(x, y)
        rho_s, p_s = stats.spearmanr(x, y)
        return {
            "k_arms": int(len(df_sub)),
            "n_patients": int(df_sub["n_patients"].sum()),
            "wls_slope_log_hr_per_log10_ratio": round(float(beta[1]), 4),
            "wls_slope_se": round(se_b1, 4),
            "wls_p": p_b1,
            "hr_fold_per_10x_ic50_ratio": round(math.exp(float(beta[1])), 4),
            "pearson_r": round(float(r_p), 4),
            "pearson_p": float(p_p),
            "spearman_rho": round(float(rho_s), 4),
            "spearman_p": float(p_s),
        }

    reg1 = wls_meta_reg(ev_clin)
    reg2 = wls_meta_reg(ev_clin_all)

    d_uniq = df_s20i.drop_duplicates("drug_name")
    d_ctrp = d_uniq[d_uniq["ctrp_bypass_resistance_spearman_rho"].notna()]
    d_prism = d_uniq[d_uniq["prism_bypass_resistance_spearman_rho"].notna()]
    r_ctrp, p_ctrp = stats.pearsonr(d_ctrp["log10_ic50_fgfr1_over_kdr"], d_ctrp["ctrp_bypass_resistance_spearman_rho"])
    rho_ctrp, p_s_ctrp = stats.spearmanr(d_ctrp["log10_ic50_fgfr1_over_kdr"], d_ctrp["ctrp_bypass_resistance_spearman_rho"])
    r_prism, p_prism = stats.pearsonr(d_prism["log10_ic50_fgfr1_over_kdr"], d_prism["prism_bypass_resistance_spearman_rho"])
    rho_prism, p_s_prism = stats.spearmanr(d_prism["log10_ic50_fgfr1_over_kdr"], d_prism["prism_bypass_resistance_spearman_rho"])

    d_bin = d_uniq[d_uniq["binary_nonresponse_or"].notna()]
    r_bin, p_bin = stats.pearsonr(d_bin["log10_ic50_fgfr1_over_kdr"], np.log(d_bin["binary_nonresponse_or"]))

    df_s20i_reg = pd.DataFrame([
        {"analysis_tier": "Clinical_TKI_Survival_Arms_Primary (Lenvatinib, Pazopanib, Sunitinib x4, Sorafenib LIHC, Axitinib)", **reg1},
        {"analysis_tier": "Clinical_TKI_Survival_Arms_PanTCGA_Sorafenib (Lenvatinib, Pazopanib, Sunitinib x4, Sorafenib All, Axitinib)", **reg2},
        {
            "analysis_tier": "Clinical_Binary_Objective_NonResponse_logOR (Infigratinib, Lenvatinib, Sorafenib STORM, Axitinib NAXIVA)",
            "k_arms": int(len(d_bin)), "n_patients": 179,
            "wls_slope_log_hr_per_log10_ratio": np.nan, "wls_slope_se": np.nan, "wls_p": np.nan, "hr_fold_per_10x_ic50_ratio": np.nan,
            "pearson_r": round(float(r_bin), 4), "pearson_p": float(p_bin),
            "spearman_rho": round(float(stats.spearmanr(d_bin["log10_ic50_fgfr1_over_kdr"], np.log(d_bin["binary_nonresponse_or"]))[0]), 4),
            "spearman_p": float(stats.spearmanr(d_bin["log10_ic50_fgfr1_over_kdr"], np.log(d_bin["binary_nonresponse_or"]))[1]),
        },
        {
            "analysis_tier": "CTRPv2_CellLine_Resistance_6_TKIs (Lenvatinib, Pazopanib, Sunitinib, Sorafenib, Axitinib, Cabozantinib)",
            "k_arms": int(len(d_ctrp)), "n_patients": int(d_ctrp["ctrp_n_lines"].max()),
            "wls_slope_log_hr_per_log10_ratio": np.nan, "wls_slope_se": np.nan, "wls_p": np.nan, "hr_fold_per_10x_ic50_ratio": np.nan,
            "pearson_r": round(float(r_ctrp), 4), "pearson_p": float(p_ctrp),
            "spearman_rho": round(float(rho_ctrp), 4), "spearman_p": float(p_s_ctrp),
        },
        {
            "analysis_tier": "PRISM_Secondary_Resistance_All_7_TKIs (incl. Regorafenib & Cabozantinib)",
            "k_arms": int(len(d_prism)), "n_patients": int(d_prism["prism_n_lines"].max()),
            "wls_slope_log_hr_per_log10_ratio": np.nan, "wls_slope_se": np.nan, "wls_p": np.nan, "hr_fold_per_10x_ic50_ratio": np.nan,
            "pearson_r": round(float(r_prism), 4), "pearson_p": float(p_prism),
            "spearman_rho": round(float(rho_prism), 4), "spearman_p": float(p_s_prism),
        },
    ])
    df_s20i_reg.to_csv(TBL_DIR / "TABLE_S20I_DOSE_META_REGRESSION_SUMMARY.tsv", sep="\t", index=False)

    print(f"[Fig. S20f,i] Done in {time.time()-t0:.1f}s\n=== S20f Library x Operator ===\n" +
          df_s20f_lib.to_string(index=False) +
          "\n=== S20f LOCO Range ===\n" +
          f"  LOCO HR range across {k_eff} omissions: [{df_s20f_loco.iloc[1:]['pooled_hr'].min():.4f}, {df_s20f_loco.iloc[1:]['pooled_hr'].max():.4f}], max P = {df_s20f_loco.iloc[1:]['p_value'].max():.3e}" +
          "\n=== S20i Dose-Selectivity Summary ===\n" +
          df_s20i_reg.to_string(index=False), flush=True)


def main() -> int:
    t_all = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    assert sha256_file(BUNDLE_PATH) == EXPECTED_BUNDLE_SHA256, "Frozen bundle SHA256 mismatch!"

    if os.environ.get("REUSE_S9D") == "1" and (TBL_DIR / "TABLE_S9D_KNN_REFERENCE_BASELINE_SUMMARY.tsv").is_file() and (CACHE_DIR / "s9d_plot_arrays.npz").is_file():
        print("[Fig. S9d] Reusing verified S9d tables & plot arrays on disk.", flush=True)
        fit_mask = np.load(
            resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"),
            allow_pickle=True,
        )["ptm_mask"].astype(bool)
        fit_site_cnt = fit_mask.sum(axis=0)
    else:
        s9_info = run_module_s9d()
        fit_site_cnt = s9_info["fit_site_cnt"]

    run_module_s10hi(fit_site_cnt)
    run_module_s18i()
    run_module_s20fi()

    bad_hits = []
    for tf in sorted(TBL_DIR.glob("*.tsv")):
        txt = tf.read_text(encoding="utf-8")
        if re.search(r"K_direct|KDIR|P_pathway|ppath", txt, flags=re.I):
            bad_hits.append(tf.name)
    if bad_hits:
        raise RuntimeError(f"STRICT READOUT AUDIT FAILED: banned tokens found in {bad_hits}")
    print(f"\n[ALL 6 SUBPANELS (S9d, S10h, S10i, S18i, S20f, S20i) COMPLETE & STRICT AUDIT PASSED (0 K_direct/P_pathway) in {time.time()-t_all:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
