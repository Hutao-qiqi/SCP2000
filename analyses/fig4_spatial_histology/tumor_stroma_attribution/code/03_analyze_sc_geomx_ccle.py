#!/usr/bin/env python3
"""Quantify malignant-versus-stromal kinase attribution for 62 approved kinase drug targets across
22 primary human solid-tumor single-cell cohorts, four antibody-masked GeoMx spatial profiling
cohorts, and pure tumor cell-line pharmacology panels. Benchmarks predicted kinase activity
against matched transcripts, substrate mRNA, and cross-validated linear models using
within-cohort label permutations and random kinase-group nulls.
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

from collections import defaultdict
import glob
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
ATLAS_V2 = ROOT / "01_data/03_results/atlas_v2"
EXP_ROOT = ROOT / "experiments/bulk/target_compartment_20261130"
TBL_DIR = EXP_ROOT / "tables"
CACHE_DIR = EXP_ROOT / "cache"
KIN_JSON = EXP_ROOT / "meta/LOCKED_62_FDA_KINASE_TARGETS.json"


def _resolve_preprocessing_cache(root: Path, code_root: Path) -> Path:
    cands: List[Path] = []
    for env_k in ("SCP2000_PREPROCESSING_CACHE_JSON", "SCP2000_ASSETS_PATH"):
        v = os.environ.get(env_k, "").strip()
        if v:
            cands.append(Path(v).expanduser().resolve())
    cands.extend([
        root / "frozen_preprocessing_cache.json",
        root / "reference/frozen_preprocessing_cache.json",
        root / "01_data/reference/frozen_preprocessing_cache.json",
        root / "01_data/02_processed/frozen_preprocessing_cache.json",
        root / "weights/scp2000_inference_assets.npz",
    ])
    for env_k in ("SCP2000_INTERMEDIATES_ROOT", "SCP2000_DATA_ROOT"):
        v = os.environ.get(env_k, "").strip()
        if v:
            p = Path(v).expanduser()
            p = p if p.is_absolute() else (root / p)
            cands.extend([
                p / "frozen_preprocessing_cache.json",
                p / "atlas_v1_0/frozen_preprocessing_cache.json",
                p / "reference/frozen_preprocessing_cache.json",
                p / "weights/scp2000_inference_assets.npz",
            ])
    cands.extend([
        code_root / "data/frozen_preprocessing_cache.json",
        code_root / "weights/frozen_preprocessing_cache.json",
        code_root / "weights/scp2000_inference_assets.npz",
    ])
    for c in cands:
        if c.is_file():
            return c
    return root / "reference/frozen_preprocessing_cache.json"


def _load_preprocessing_cache(cache_path: Path) -> Dict[str, Any]:
    if cache_path.suffix.lower() == ".npz":
        with np.load(cache_path, allow_pickle=False) as z:
            return {"vocab": [str(x) for x in z["vocab"]]}
    return json.loads(cache_path.read_text(encoding="utf-8"))


CACHE_JSON = _resolve_preprocessing_cache(ROOT, CODE_ROOT)

# 22 Clean Primary Human Solid-Tumor Single-Cell RNA-seq Cohorts (0 reference_normal / nonmalignant / hematologic)
SOLID_TUMOR_SC_COHORTS: List[Tuple[str, str, str]] = [
    ("66a75da53a056a1440a4d7fc", "Breast Carcinoma", "Breast Mucinous & Invasive Atlas"),
    ("5554c054aa0730b4d3f8b981", "Breast Carcinoma", "Primary Breast Tumor Atlas"),
    ("4418c188e925671eaa8db9de", "Breast Carcinoma", "Breast Tumor-Stroma-Endothelium Atlas"),
    ("c47999b5411f83362424c88f", "Breast Carcinoma", "Triple-Negative Breast Carcinoma Atlas"),
    ("652d08323551d7328b7e3f19", "Renal Cell Carcinoma", "Bi et al. 2021 ccRCC (167k cells)"),
    ("9afb17b33b2c1b417ceb886d", "Renal Cell Carcinoma", "Young et al. 2018 RCC (271k cells)"),
    ("9f592b39eaa9cf3650a37c68", "Renal Cell Carcinoma", "Human ccRCC Single-Cell Atlas"),
    ("4fac5b28a37968e13b6f9c8d", "Renal Cell Carcinoma", "Multi-Region Primary RCC Atlas"),
    ("03e01014db8d5923da418752", "Colorectal Carcinoma", "Colorectal Cancer KUL Atlas"),
    ("dea2970ad77135028440e9ed", "Colorectal Carcinoma", "Colon Adenocarcinoma Primary Atlas"),
    ("cad3063436fd12e6ed8ca2c9", "Colorectal Carcinoma", "COAD Primary Tumor Atlas"),
    ("a0ebe2b3e8e5b895825ba3d9", "Colorectal Carcinoma", "Colorectal Tumor-Microenvironment Atlas"),
    ("2281a02b85215e85bff7ca71", "Lung NSCLC", "Primary Lung Carcinoma Atlas (2,831 states)"),
    ("2777cdc15b946b0de6ea0f78", "Lung NSCLC", "Lung Adenocarcinoma Multi-Donor Atlas"),
    ("1080bc370a3fb0290daa0076", "Lung NSCLC", "LUAD Single-Cell Atlas (117k cells)"),
    ("14534f611583c06e92c95ee3", "Lung NSCLC", "LUAD Tumor-Microenvironment Atlas"),
    ("3354e13baf4dcd30af79ca72", "Glioblastoma", "Primary Human Glioblastoma Atlas (795 states)"),
    ("8df51be83f9d96000025d4df", "Glioblastoma", "Glioblastoma Multi-Compartment Atlas"),
    ("5beba5e1b3d6d5869d291184", "Neuroblastoma", "Primary Neuroblastoma Solid Tumor Atlas"),
    ("63348756f3967554fff4a510", "Cholangiocarcinoma", "Intrahepatic Cholangiocarcinoma Atlas"),
    ("5617bad08b12414079204d4e", "Gastric Carcinoma", "Stomach Adenocarcinoma (STAD) Atlas"),
    ("962b0bd8f4834fd63dd19b63", "Prostate Carcinoma", "Primary Prostate Adenocarcinoma Atlas"),
]

LINEAGE_MARKERS = {
    "Tumor_Neoplastic": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "MUC1", "CA9", "PAX8", "KRT5", "KRT14",
        "SOX2", "OLIG2", "PTPRZ1", "NES", "PHOX2B", "ISL1",
    ],
    "Stromal_CAF_Pericyte": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "THY1", "ACTA2", "TAGLN", "RGS5"],
    "Vascular_Endothelial": ["PECAM1", "VWF", "CLDN5", "CDH5", "ENG", "PLVAP", "ACKR1", "ECSCR"],
    "Myeloid_Macrophage": ["CD68", "CD14", "AIF1", "TYROBP", "FCER1G", "C1QA", "C1QB", "LYZ"],
    "Lymphoid_TNK_B": ["CD3D", "CD3E", "CD2", "TRAC", "NKG7", "CD79A", "MS4A1", "MZB1"],
}



def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate adjustment ignoring NaNs."""
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(arr[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum(1.0, ranked * float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = np.clip(adj[inv], 0.0, 1.0)
    return out


def safe_wilcoxon_twosided(x: Sequence[float], y: Optional[Sequence[float]] = None) -> float:
    diff = np.asarray(x, dtype=np.float64) if y is None else (np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    diff = diff[np.isfinite(diff)]
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 3:
        return np.nan
    try:
        return float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def fast_perm_auroc_and_p(y: np.ndarray, s: np.ndarray, n_perm: int, rng: np.random.Generator) -> Tuple[float, float]:
    ok = np.isfinite(y) & np.isfinite(s)
    yy = y[ok].astype(int)
    ss = s[ok].astype(np.float64)
    n = len(yy)
    n1 = int(yy.sum())
    n0 = n - n1
    if n < 8 or n1 < 3 or n0 < 3 or np.std(ss) <= 1e-12:
        return 0.5000, np.nan
    obs = float(roc_auc_score(yy, ss))
    rk = stats.rankdata(ss, method="average")
    csub = n1 * (n1 + 1.0) / 2.0
    denom = float(n1 * n0)
    vals = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        p_idx = rng.choice(n, size=n1, replace=False)
        vals[b] = (float(rk[p_idx].sum()) - csub) / denom
    p_emp = float((1 + np.sum(np.abs(vals - 0.5) >= abs(obs - 0.5))) / (n_perm + 1))
    return float(np.mean(vals)), p_emp


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    yy = y[ok].astype(int)
    ss = s[ok].astype(np.float64)
    if len(yy) < 8 or yy.sum() < 3 or (len(yy) - yy.sum()) < 3:
        return np.nan
    if np.std(ss) <= 1e-12:
        return 0.5000
    return float(roc_auc_score(yy, ss))


def fast_perm_auroc(y: np.ndarray, s: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    ok = np.isfinite(y) & np.isfinite(s)
    yy = y[ok].astype(int)
    ss = s[ok].astype(np.float64)
    n = len(yy)
    n1 = int(yy.sum())
    n0 = n - n1
    if n < 8 or n1 < 3 or n0 < 3 or np.std(ss) <= 1e-12:
        return 0.5000
    rk = stats.rankdata(ss, method="average")
    csub = n1 * (n1 + 1.0) / 2.0
    denom = float(n1 * n0)
    vals = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        p_idx = rng.choice(n, size=n1, replace=False)
        vals[b] = (float(rk[p_idx].sum()) - csub) / denom
    return float(np.mean(vals))


def classify_pure_compartments(rq: np.ndarray, vmap: Dict[str, int], cancer_type: str) -> np.ndarray:
    sc = {}
    for cname, glist in LINEAGE_MARKERS.items():
        if cname == "Tumor_Neoplastic":
            if cancer_type in ("Glioblastoma", "Neuroblastoma"):
                use_g = ["SOX2", "OLIG2", "PTPRZ1", "NES", "BCAN", "PHOX2B", "ISL1", "HAND2", "STMN2"]
            else:
                use_g = ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "MUC1", "CA9", "PAX8", "KRT5", "KRT14"]
        else:
            use_g = glist
        cols = [vmap[g] for g in use_g if g in vmap]
        mat = rq[:, cols]
        valid = np.isfinite(mat).any(axis=0)
        mat = mat[:, valid]
        mu = np.nanmean(mat, axis=0, keepdims=True)
        sd = np.maximum(np.nanstd(mat, axis=0, keepdims=True), 0.5)
        sc[cname] = np.nanmean((mat - mu) / sd, axis=1)
    df_s = pd.DataFrame(sc)
    best = df_s.idxmax(axis=1).values
    margin = df_s.max(axis=1).values - np.partition(df_s.values, -2, axis=1)[:, -2]
    best[margin < 0.20] = "Mixed_Unresolved"
    return best


def run_single_cell_62targets_atlas(kin_map: Dict[str, Any], vocab: np.ndarray, vmap: Dict[str, int]) -> pd.DataFrame:
    t0 = time.time()
    rng = np.random.default_rng(20261130)
    kin_names = list(kin_map.keys())
    n_kin = len(kin_names)
    kin_idx_133 = [np.asarray(kin_map[k]["site_indices_133k"], dtype=np.int64) for k in kin_names]
    kin_sub_vcols = [np.asarray([vmap[g] for g in kin_map[k]["substrate_genes"] if g in vmap], dtype=np.int64) for k in kin_names]
    kin_own_vcol = np.asarray([vmap.get(k, -1) for k in kin_names], dtype=np.int64)

    target_cids = {c for c, _, _ in SOLID_TUMOR_SC_COHORTS}
    shard_rq: Dict[str, np.ndarray] = {}
    for sfn in sorted((ROOT / "experiments/atlas/atlas_v2_input_shards_20261128").glob("wave*_shard_*.h5")):
        with h5py.File(sfn, "r") as hf:
            for gk in hf["cohorts"].keys():
                c = str(hf["cohorts"][gk].attrs.get("cohort_id"))
                if c in target_cids:
                    shard_rq[c] = hf["cohorts"][gk]["rna_q"][:]

    all_own_mrna, all_sub_mrna, all_pred_act, all_kdir_rel = [], [], [], []
    all_comp, all_ctype, all_cid = [], [], []
    cohort_meta_rows = []
    whole_rna_cv_aurocs = []

    hg422: List[str] = []
    for cid, ctype, study_lbl in SOLID_TUMOR_SC_COHORTS:
        if cid not in shard_rq:
            continue
        yh5 = ATLAS_V2 / f"single_cell/{cid}/Y_total_133113.h5"
        # Zero K_direct: use pure Y_total_133113 non-FDA sites for random-group null
        if not yh5.is_file():
            continue
        rq = shard_rq[cid]
        comp = classify_pure_compartments(rq, vmap, ctype)
        keep = comp != "Mixed_Unresolved"
        if int((comp == "Tumor_Neoplastic").sum()) < 3 or int(np.isin(comp, ["Stromal_CAF_Pericyte", "Vascular_Endothelial"]).sum()) < 3:
            continue

        with h5py.File(yh5, "r") as hf:
            Y = hf["Y_total_133113"][:][keep]
        # Pure Y_total_133113 only (zero K_direct)
        fda_s = {idx for v in kin_map.values() for idx in v["site_indices_133k"]}
        non_fda_s = np.asarray([i for i in range(min(4096, Y.shape[1])) if i not in fda_s], dtype=np.int64)
        E = ((Y[:, non_fda_s] - Y.mean(axis=1, keepdims=True)) / np.maximum(Y.std(axis=1, keepdims=True), 1e-6))

        rq_k = rq[keep]
        comp_k = comp[keep]

        rmu_y = Y.mean(axis=1, keepdims=True)
        rsd_y = np.maximum(Y.std(axis=1, keepdims=True), 1e-6)
        rmu_m = np.nanmean(rq_k, axis=1, keepdims=True)
        rsd_m = np.maximum(np.nanstd(rq_k, axis=1, keepdims=True), 1e-6)

        own_m = np.zeros((len(rq_k), n_kin), dtype=np.float32)
        sub_m = np.zeros((len(rq_k), n_kin), dtype=np.float32)
        pred_a = np.zeros((len(rq_k), n_kin), dtype=np.float32)
        for j in range(n_kin):
            vc = kin_own_vcol[j]
            if vc >= 0:
                v = rq_k[:, vc]
                med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
                own_m[:, j] = np.nan_to_num(v, nan=med)
            sv = kin_sub_vcols[j]
            if len(sv) > 0:
                smat = (rq_k[:, sv] - rmu_m) / rsd_m
                sub_m[:, j] = np.nanmean(smat, axis=1)
            ii = kin_idx_133[j]
            pred_a[:, j] = ((Y[:, ii] - rmu_y) / rsd_y).mean(axis=1)

        # Whole-transcriptome 5-fold CV logistic model for Tumor vs Stroma/Endo reference ceiling (excluding lineage marker genes)
        ms_loc = np.isin(comp_k, ["Tumor_Neoplastic", "Stromal_CAF_Pericyte", "Vascular_Endothelial"])
        if int(ms_loc.sum()) >= 20 and int((comp_k[ms_loc] == "Tumor_Neoplastic").sum()) >= 6 and int((comp_k[ms_loc] != "Tumor_Neoplastic").sum()) >= 6:
            excl_m = {g for gl in LINEAGE_MARKERS.values() for g in gl}
            non_m_cols = [i for i, g in enumerate(vocab) if g.upper() not in excl_m]
            Xw = np.nan_to_num(rq_k[ms_loc][:, non_m_cols], nan=0.0)
            yw = (comp_k[ms_loc] == "Tumor_Neoplastic").astype(int)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            oof = np.zeros(len(yw), dtype=np.float64)
            for tr, te in skf.split(Xw, yw):
                svd = TruncatedSVD(n_components=min(24, len(tr) - 2), random_state=42)
                Ztr = svd.fit_transform(Xw[tr])
                Zte = svd.transform(Xw[te])
                clf = LogisticRegression(C=0.1, max_iter=500, random_state=42).fit(Ztr, yw[tr])
                oof[te] = clf.predict_proba(Zte)[:, 1]
            whole_rna_cv_aurocs.append(float(roc_auc_score(yw, oof)))

        e_rel = E - np.nanmean(E, axis=1, keepdims=True)
        all_own_mrna.append(own_m)
        all_sub_mrna.append(sub_m)
        all_pred_act.append(pred_a)
        all_kdir_rel.append(e_rel.astype(np.float32))
        all_comp.extend(comp_k.tolist())
        all_ctype.extend([ctype] * len(comp_k))
        all_cid.extend([cid] * len(comp_k))

        cnts = pd.Series(comp_k).value_counts().to_dict()
        cohort_meta_rows.append({
            "cohort_id": cid, "cancer_type": ctype, "study_description": study_lbl,
            "n_verified_states": len(comp_k),
            "n_tumor_neoplastic": cnts.get("Tumor_Neoplastic", 0),
            "n_stromal_caf_pericyte": cnts.get("Stromal_CAF_Pericyte", 0),
            "n_vascular_endothelial": cnts.get("Vascular_Endothelial", 0),
            "n_myeloid_macrophage": cnts.get("Myeloid_Macrophage", 0),
            "n_lymphoid_tnk_b": cnts.get("Lymphoid_TNK_B", 0),
        })
        print(f"[SC {len(cohort_meta_rows)}] {cid[:10]} ({ctype}): {len(comp_k)} pure states", flush=True)

    pd.DataFrame(cohort_meta_rows).to_csv(TBL_DIR / "TABLE_S1_SINGLE_CELL_COHORTS_MANIFEST.tsv", sep="\t", index=False)

    M_own = np.vstack(all_own_mrna)
    M_sub = np.vstack(all_sub_mrna)
    P_act = np.vstack(all_pred_act)
    E_rel = np.vstack(all_kdir_rel)
    comp_arr = np.asarray(all_comp)
    ctype_arr = np.asarray(all_ctype)
    cid_arr = np.asarray(all_cid)

    ms_mask = np.isin(comp_arr, ["Tumor_Neoplastic", "Stromal_CAF_Pericyte", "Vascular_Endothelial"])
    y_tum_ms = (comp_arr[ms_mask] == "Tumor_Neoplastic").astype(int)
    y_tum_all = (comp_arr == "Tumor_Neoplastic").astype(int)
    y_str = (comp_arr == "Stromal_CAF_Pericyte").astype(int)
    y_end = (comp_arr == "Vascular_Endothelial").astype(int)
    y_mye = (comp_arr == "Myeloid_Macrophage").astype(int)
    y_lym = (comp_arr == "Lymphoid_TNK_B").astype(int)

    # Precompute 2,000 random 4-kinase non-FDA-target or non-cognate draws on E_rel
    fda_set = set(kin_names)
    non_fda_eidx = np.asarray([i for i, h in enumerate(hg422) if h not in fda_set], dtype=np.int64) if len(hg422) > 0 else np.arange(E_rel.shape[1], dtype=np.int64)
    rand_pk4 = np.vstack([rng.choice(non_fda_eidx, size=4, replace=False) for _ in range(2000)])
    rand_scores_ms = E_rel[ms_mask][:, rand_pk4].mean(axis=2)  # [N_ms, 2000]
    pos_ms = np.flatnonzero(y_tum_ms == 1)
    n1_ms = len(pos_ms); n0_ms = len(y_tum_ms) - n1_ms; csub_ms = n1_ms * (n1_ms + 1.0) / 2.0
    rand_kin_aurocs = np.empty(2000, dtype=np.float64)
    for b in range(2000):
        rk_b = stats.rankdata(rand_scores_ms[:, b], method="average")
        rand_kin_aurocs[b] = (float(rk_b[pos_ms].sum()) - csub_ms) / float(n1_ms * n0_ms)
    mean_rand_kin_auroc = float(np.mean(rand_kin_aurocs))
    whole_rna_cv_mean = float(np.mean(whole_rna_cv_aurocs)) if whole_rna_cv_aurocs else np.nan

    rows_62 = []
    by_cancer_rows = []
    uniq_cids = sorted(set(cid_arr))

    for j, k in enumerate(kin_names):
        # Within-cohort median AUROC (eliminates cross-cohort baseline offsets!) + pooled AUROC
        c_auc_m_ms, c_auc_a_ms, c_auc_s_ms = [], [], []
        c_auc_m_all, c_auc_a_all = [], []
        for ucid in uniq_cids:
            cm = (cid_arr == ucid) & ms_mask
            yc = (comp_arr[cm] == "Tumor_Neoplastic").astype(int)
            if yc.sum() >= 3 and (len(yc) - yc.sum()) >= 3:
                c_auc_m_ms.append(safe_auroc(yc, M_own[cm, j]))
                c_auc_a_ms.append(safe_auroc(yc, P_act[cm, j]))
                c_auc_s_ms.append(safe_auroc(yc, M_sub[cm, j]))
            ca = cid_arr == ucid
            ya = (comp_arr[ca] == "Tumor_Neoplastic").astype(int)
            if ya.sum() >= 3 and (len(ya) - ya.sum()) >= 5:
                c_auc_m_all.append(safe_auroc(ya, M_own[ca, j]))
                c_auc_a_all.append(safe_auroc(ya, P_act[ca, j]))

        for ct_u in sorted(set(ctype_arr)):
            ct_m = (ctype_arr == ct_u) & ms_mask
            y_ct = (comp_arr[ct_m] == "Tumor_Neoplastic").astype(int)
            if y_ct.sum() >= 5 and (len(y_ct) - y_ct.sum()) >= 5:
                am = safe_auroc(y_ct, M_own[ct_m, j])
                aa = safe_auroc(y_ct, P_act[ct_m, j])
                pa_ct = P_act[ct_m, j]
                try:
                    p_mwu_ct = float(stats.mannwhitneyu(pa_ct[y_ct == 1], pa_ct[y_ct == 0], alternative="two-sided").pvalue)
                except Exception:
                    p_mwu_ct = np.nan
                by_cancer_rows.append({
                    "target_kinase": k, "cancer_type": ct_u,
                    "n_tumor_states": int(y_ct.sum()), "n_stromal_vascular_states": int((1 - y_ct).sum()),
                    "auroc_target_mrna_tumor_vs_stroma": round(am, 4),
                    "auroc_predicted_activity_tumor_vs_stroma": round(aa, 4),
                    "delta_auroc_activity_minus_mrna": round(aa - am, 4),
                    "p_activity_tumor_vs_stroma": p_mwu_ct,
                })

        med_m_ms = float(np.nanmean(c_auc_m_ms))
        med_a_ms = float(np.nanmean(c_auc_a_ms))
        med_s_ms = float(np.nanmean(c_auc_s_ms))
        pool_m_ms = safe_auroc(y_tum_ms, M_own[ms_mask, j])
        pool_a_ms = safe_auroc(y_tum_ms, P_act[ms_mask, j])
        pool_s_ms = safe_auroc(y_tum_ms, M_sub[ms_mask, j])
        shuf_ms, shuf_p_ms = fast_perm_auroc_and_p(y_tum_ms, P_act[ms_mask, j], 1000, rng)
        p_coh_act_vs_chance = safe_wilcoxon_twosided(np.asarray(c_auc_a_ms, dtype=np.float64) - 0.5)
        p_coh_act_vs_mrna = safe_wilcoxon_twosided(c_auc_a_ms, c_auc_m_ms)

        auc_str = safe_auroc(y_str, P_act[:, j])
        auc_end = safe_auroc(y_end, P_act[:, j])
        auc_mye = safe_auroc(y_mye, P_act[:, j])
        auc_lym = safe_auroc(y_lym, P_act[:, j])
        auc_tum_all = safe_auroc(y_tum_all, P_act[:, j])
        mrna_tum_all = safe_auroc(y_tum_all, M_own[:, j])

        delta_ms = med_a_ms - med_m_ms
        # Classify biological attribution pattern transparently:
        if med_m_ms < 0.50 and med_a_ms >= 0.56 and delta_ms >= 0.12:
            pattern = "Discordant: Stroma-Masked mRNA -> Tumor-Enriched Signal"
        elif delta_ms >= 0.12 and med_a_ms >= 0.60:
            pattern = "Discordant: Strongly Amplified Tumor Signal Over mRNA"
        elif med_m_ms >= 0.55 and med_a_ms < 0.45 and delta_ms <= -0.12:
            pattern = "Discordant: Tumor mRNA -> Microenvironment-Dominant Signal"
        elif med_a_ms >= 0.60 and med_m_ms >= 0.55:
            pattern = "Concordant: Tumor-Intrinsic mRNA & Signal"
        elif max(auc_mye, auc_lym) >= 0.68 and med_a_ms < 0.55:
            pattern = "Concordant: Immune-Enriched Signal (Myeloid / Lymphoid)"
        elif max(auc_str, auc_end) >= 0.65 and med_a_ms < 0.48:
            pattern = "Concordant: Stromal / Vascular Endothelial Signal"
        else:
            pattern = "Shared / Balanced Multi-Compartment Signal"

        rows_62.append({
            "target_kinase": k,
            "approved_drugs": kin_map[k]["drugs"],
            "target_family": kin_map[k]["category"],
            "n_curated_phosphosites": len(kin_idx_133[j]),
            "n_cohorts": len(c_auc_a_ms),
            "n_tumor_states": int(y_tum_ms.sum()),
            "n_stromal_vascular_states": int((1 - y_tum_ms).sum()),
            "mean_cohort_auroc_mrna_tumor_vs_stroma": round(med_m_ms, 4),
            "mean_cohort_auroc_predicted_activity_tumor_vs_stroma": round(med_a_ms, 4),
            "mean_cohort_auroc_substrate_mrna_tumor_vs_stroma": round(med_s_ms, 4),
            "delta_auroc_activity_minus_mrna": round(delta_ms, 4),
            "pooled_auroc_mrna_tumor_vs_stroma": round(pool_m_ms, 4),
            "pooled_auroc_predicted_activity_tumor_vs_stroma": round(pool_a_ms, 4),
            "pooled_auroc_substrate_mrna_tumor_vs_stroma": round(pool_s_ms, 4),
            "auroc_mrna_tumor_vs_all_tme": round(mrna_tum_all, 4),
            "auroc_predicted_activity_tumor_vs_all_tme": round(auc_tum_all, 4),
            "auroc_predicted_activity_stromal_caf": round(auc_str, 4),
            "auroc_predicted_activity_endothelial": round(auc_end, 4),
            "auroc_predicted_activity_myeloid": round(auc_mye, 4),
            "auroc_predicted_activity_lymphoid": round(auc_lym, 4),
            "whole_transcriptome_5fold_cv_ceiling": round(whole_rna_cv_mean, 4),
            "p_cohort_activity_vs_chance": p_coh_act_vs_chance,
            "p_cohort_activity_vs_mrna": p_coh_act_vs_mrna,
            "perm_p_1000_label_shuffles": shuf_p_ms,
            "neg_ctrl_1000_label_shuffles_auroc": round(shuf_ms, 4),
            "neg_ctrl_2000_random_kinase_groups_auroc": round(mean_rand_kin_auroc, 4),
            "attribution_category": pattern,
        })

    df_62 = pd.DataFrame(rows_62).sort_values("delta_auroc_activity_minus_mrna", ascending=False).reset_index(drop=True)
    df_62["bh_fdr_q_cohort_activity_vs_chance"] = np.round(bh_fdr(df_62["p_cohort_activity_vs_chance"].to_numpy()), 6)
    df_62["bh_fdr_q_cohort_activity_vs_mrna"] = np.round(bh_fdr(df_62["p_cohort_activity_vs_mrna"].to_numpy()), 6)
    df_62["bh_fdr_q_perm_label_shuffles"] = np.round(bh_fdr(df_62["perm_p_1000_label_shuffles"].to_numpy()), 6)
    df_62.to_csv(TBL_DIR / "TABLE1_62_FDA_KINASE_SINGLE_CELL_ATTRIBUTION.tsv", sep="\t", index=False)
    df_by_cancer = pd.DataFrame(by_cancer_rows)
    if len(df_by_cancer):
        df_by_cancer["bh_fdr_q_activity_tumor_vs_stroma"] = np.round(bh_fdr(df_by_cancer["p_activity_tumor_vs_stroma"].to_numpy()), 6)
    df_by_cancer.to_csv(TBL_DIR / "TABLE1B_SINGLE_CELL_ATTRIBUTION_BY_CANCER_TYPE.tsv", sep="\t", index=False)
    print(f"[Step 3A Single-Cell 62 Targets] Completed in {time.time()-t0:.1f}s | Category counts:\n{df_62['attribution_category'].value_counts().to_string()}", flush=True)
    return df_62


def run_geomx_spatial_aoi_validation(kin_map: Dict[str, Any], vmap: Dict[str, int]) -> pd.DataFrame:
    """Validate 62 FDA kinase targets on 4 NanoString GeoMx cohorts with physically antibody-segmented Tumor vs Stroma AOIs."""
    t0 = time.time()
    kin_names = list(kin_map.keys())
    kin_idx_133 = [np.asarray(kin_map[k]["site_indices_133k"], dtype=np.int64) for k in kin_names]
    kin_own_vcol = np.asarray([vmap.get(k, -1) for k in kin_names], dtype=np.int64)

    geomx_specs = [
        ("eb8667dce13d1855adc1b82d", "Breast Carcinoma GeoMx (Tumor vs Stroma AOIs)"),
        ("8c41a4a1f44ea34f76c61aa4", "Serous Ovarian/Fallopian GeoMx (PanCK+ vs PanCK- Stroma AOIs)"),
        ("03cd085d46a1d59912ce44a2", "Ovarian Carcinoma GeoMx (Cancer Cells vs CAF Stroma AOIs)"),
        ("16f73cdd8ddc76e69d014c62", "Head & Neck SCC GeoMx (Matched Tumour vs TME AOIs)"),
    ]
    g_cids = {c for c, _ in geomx_specs}
    raw_rq_map: Dict[str, np.ndarray] = {}
    for sfn in sorted((ROOT / "experiments/atlas/atlas_v2_input_shards_20261128").glob("wave*_shard_*.h5")):
        with h5py.File(sfn, "r") as hf:
            for gk in hf["cohorts"].keys():
                c = str(hf["cohorts"][gk].attrs.get("cohort_id"))
                if c in g_cids:
                    ds_k = "raw_rna_q" if "raw_rna_q" in hf["cohorts"][gk] else "rna_q"
                    raw_rq_map[c] = hf["cohorts"][gk][ds_k][:]

    c_m_aucs: Dict[str, List[float]] = defaultdict(list)
    c_a_aucs: Dict[str, List[float]] = defaultdict(list)
    c_a_pvals: Dict[str, List[float]] = defaultdict(list)
    tot_tum, tot_str = 0, 0

    for cid, lbl in geomx_specs:
        yh5 = ATLAS_V2 / f"spatial/{cid}/Y_total_133113.h5"
        if not yh5.is_file() or cid not in raw_rq_map:
            continue
        with h5py.File(yh5, "r") as hf:
            sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_ids"][:]]
            Y = hf["Y_total_133113"][:]
        rq = raw_rq_map[cid]

        is_tum = np.zeros(len(sids), dtype=bool)
        is_str = np.zeros(len(sids), dtype=bool)
        for i, s in enumerate(sids):
            sl = s.lower()
            if sl.endswith("_panck-"):
                is_str[i] = True
            elif any(tok in sl for tok in ("_tumor", "_tumour", "_cancer_cells", "_panck")):
                is_tum[i] = True
            elif any(tok in sl for tok in ("_stroma", "_tme")):
                is_str[i] = True

        mask = is_tum | is_str
        y_bin = is_tum[mask].astype(int)
        tot_tum += int(y_bin.sum())
        tot_str += int((1 - y_bin).sum())
        Ym = Y[mask]
        rmu = Ym.mean(axis=1, keepdims=True)
        rsd = np.maximum(Ym.std(axis=1, keepdims=True), 1e-6)
        rqm = rq[mask]

        for j, k in enumerate(kin_names):
            vc = kin_own_vcol[j]
            if vc >= 0 and np.isfinite(rqm[:, vc]).sum() >= 10:
                mv = np.nan_to_num(rqm[:, vc], nan=float(np.nanmedian(rqm[:, vc])))
                c_m_aucs[k].append(safe_auroc(y_bin, mv))
            av = ((Ym[:, kin_idx_133[j]] - rmu) / rsd).mean(axis=1)
            c_a_aucs[k].append(safe_auroc(y_bin, av))
            try:
                c_a_pvals[k].append(float(stats.mannwhitneyu(av[y_bin == 1], av[y_bin == 0], alternative="two-sided").pvalue))
            except Exception:
                c_a_pvals[k].append(np.nan)
        print(f"[GeoMx {cid[:10]}] {lbl}: Tumor AOIs={int(y_bin.sum())}, Stroma AOIs={int((1-y_bin).sum())}", flush=True)

    rows = []
    for k in kin_names:
        am = float(np.nanmean(c_m_aucs[k])) if c_m_aucs[k] else np.nan
        aa = float(np.nanmean(c_a_aucs[k])) if c_a_aucs[k] else np.nan
        p_gx_vs_m = safe_wilcoxon_twosided(c_a_aucs[k], c_m_aucs[k]) if len(c_a_aucs[k]) == len(c_m_aucs[k]) else np.nan
        valid_ps = [max(pv, 1e-300) for pv in c_a_pvals[k] if np.isfinite(pv)]
        p_fisher = float(stats.combine_pvalues(valid_ps, method="fisher").pvalue) if valid_ps else np.nan
        rows.append({
            "target_kinase": k,
            "n_geomx_cohorts": len(c_a_aucs[k]),
            "total_tumor_aois": tot_tum,
            "total_stroma_aois": tot_str,
            "geomx_mean_auroc_mrna_tumor_vs_stroma": round(am, 4),
            "geomx_mean_auroc_predicted_activity_tumor_vs_stroma": round(aa, 4),
            "geomx_delta_auroc_activity_minus_mrna": round(aa - am, 4) if np.isfinite(am) and np.isfinite(aa) else np.nan,
            "p_geomx_activity_vs_mrna": p_gx_vs_m,
            "p_geomx_fisher_combined": p_fisher,
        })
    df_gx = pd.DataFrame(rows)
    df_gx["bh_fdr_q_geomx_activity_vs_mrna"] = np.round(bh_fdr(df_gx["p_geomx_activity_vs_mrna"].to_numpy()), 6)
    df_gx["bh_fdr_q_geomx_fisher_combined"] = np.round(bh_fdr(df_gx["p_geomx_fisher_combined"].to_numpy()), 6)
    df_gx.to_csv(TBL_DIR / "TABLE2B_GEOMX_ANTIBODY_AOI_VALIDATION.tsv", sep="\t", index=False)
    print(f"[Step 3B GeoMx AOI Validation] Completed across {tot_tum + tot_str} AOIs in {time.time()-t0:.1f}s", flush=True)
    return df_gx


def run_ccle_pure_tumor_pharmacology(kin_map: Dict[str, Any], vmap: Dict[str, int]) -> pd.DataFrame:
    """Evaluate Predicted Kinase Activity vs Target Kinase mRNA vs Substrate-Gene mRNA across
    pure malignant cell lines (CCLE DepMap26Q1 x CTRPv2 / GDSC2 / PRISM) as stroma-free positive reference."""
    t0 = time.time()
    rng = np.random.default_rng(20261130)
    kin_names = list(kin_map.keys())
    k2j = {k: j for j, k in enumerate(kin_names)}
    kin_idx_133 = [np.asarray(kin_map[k]["site_indices_133k"], dtype=np.int64) for k in kin_names]
    kin_sub_genes = [kin_map[k]["substrate_genes"] for k in kin_names]

    depmap_dirs = sorted((ATLAS_V2 / "bulk").glob("DepMap26Q1.*"))
    dm_parts = []
    hg422: List[str] = []
    for d in depmap_dirs:
        tpm_p = ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/1_atlas_core/{d.name}/expression_TPM.tsv.gz"
        if not (d / "Y_total_133113.h5").is_file() or not tpm_p.is_file():
            continue
        with h5py.File(d / "Y_total_133113.h5", "r") as hf:
            sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_ids"][:]]
            Y = hf["Y_total_133113"][:]
        # Pure Y_total_133113 only (zero K_direct)
        fda_s = {idx for v in kin_map.values() for idx in v["site_indices_133k"]}
        non_fda_s = np.asarray([i for i in range(min(512, Y.shape[1])) if i not in fda_s], dtype=np.int64)
        if not hg422:
            hg422 = [f"SITE_{i}" for i in non_fda_s]
        E = ((Y[:, non_fda_s] - Y.mean(axis=1, keepdims=True)) / np.maximum(Y.std(axis=1, keepdims=True), 1e-6))

        df_e = pd.read_csv(tpm_p, sep="\t", low_memory=False)
        gcol = df_e.columns[1] if df_e.columns[1].lower() in ("gene_symbol", "symbol") else df_e.columns[0]
        scols = [c for c in df_e.columns if c not in ("gene_id", gcol)]
        Xr = df_e[scols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        Xl = np.log2(np.maximum(Xr, 0.0) + 1.0) if np.nanmax(Xr) >= 35.0 else Xr
        g2r = {}
        for i_r, g in enumerate(df_e[gcol].astype(str)):
            g2r.setdefault(g.strip().upper(), i_r)
        sc2j = {str(c): j_c for j_c, c in enumerate(scols)}
        Xo = Xl[:, [sc2j[s] for s in sids]].T  # [N, G_raw]

        rmu_y = Y.mean(axis=1, keepdims=True)
        rsd_y = np.maximum(Y.std(axis=1, keepdims=True), 1e-6)
        rmu_m = np.nanmean(Xo, axis=1, keepdims=True)
        rsd_m = np.maximum(np.nanstd(Xo, axis=1, keepdims=True), 1e-6)

        rec_d: Dict[str, Any] = {
            "depmap_id": [str(s).split("::")[-1].split("|")[0] for s in sids],
            "lineage": [d.name.split(".", 1)[1]] * len(sids),
        }
        for j, k in enumerate(kin_names):
            rec_d[f"act_{k}"] = ((Y[:, kin_idx_133[j]] - rmu_y) / rsd_y).mean(axis=1)
            rec_d[f"mrna_{k}"] = Xo[:, g2r[k]] if k in g2r else np.nan
            sgs = [g2r[g] for g in kin_sub_genes[j] if g in g2r]
            rec_d[f"subm_{k}"] = np.nanmean((Xo[:, sgs] - rmu_m) / rsd_m, axis=1) if sgs else np.nan
        e_rel = E - np.nanmean(E, axis=1, keepdims=True)
        for ei, hk in enumerate(hg422):
            rec_d[f"erel_{hk}"] = e_rel[:, ei]
        dm_parts.append(pd.DataFrame(rec_d))

    df_dm = pd.concat(dm_parts, ignore_index=True).drop_duplicates("depmap_id").set_index("depmap_id")
    du = pd.read_csv(ROOT / "01_data/drug_response/intermediate/20260904_pan_drug/drug_universe.tsv", sep="\t")
    pc = pd.read_parquet(ROOT / "01_data/drug_response/intermediate/20260904_pan_drug/prism_curves_all.parquet")
    pc_w = pc.merge(du[["parent_drug_id", "drug"]], on="parent_drug_id").pivot_table(index="depmap_id", columns="drug", values="sensitivity", aggfunc="mean")
    gdsc2 = -pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/GDSC2AUCMatrix.csv", index_col=0)
    ctrp = -pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/CTRPAUCMatrix.csv", index_col=0)

    # Map DPC IDs to drug names in drug_universe
    pcomp = pd.read_csv(ROOT / "01_data/drug_response/raw/depmap_portal_20260620/PortalCompounds.csv")
    name_to_dpc = {}
    for _, rc in pcomp.iterrows():
        cid_c = str(rc["CompoundID"]).strip()
        name_to_dpc[str(rc["CompoundName"]).strip().lower()] = cid_c
        if pd.notna(rc["Synonyms"]):
            for syn in str(rc["Synonyms"]).split(";"):
                name_to_dpc.setdefault(syn.strip().lower(), cid_c)

    drug_bench_specs = [
        ("ERBB2", "lapatinib", "Concordant Tumor-Intrinsic"),
        ("ERBB2", "neratinib", "Concordant Tumor-Intrinsic"),
        ("ERBB2", "afatinib", "Concordant Tumor-Intrinsic"),
        ("EGFR", "erlotinib", "Stroma-Amplified Epithelial"),
        ("EGFR", "gefitinib", "Stroma-Amplified Epithelial"),
        ("EGFR", "osimertinib", "Stroma-Amplified Epithelial"),
        ("IGF1R", "linsitinib", "Stroma-Masked Tumor Signal"),
        ("IGF1R", "BMS-754807", "Stroma-Masked Tumor Signal"),
        ("FGFR1", "AZD4547", "Stroma-Masked Tumor Signal"),
        ("FGFR1", "PD173074", "Stroma-Masked Tumor Signal"),
        ("FGFR1", "erdafitinib", "Stroma-Masked Tumor Signal"),
        ("FGFR1", "infigratinib", "Stroma-Masked Tumor Signal"),
        ("AKT1", "MK-2206", "Stroma-Masked Tumor Signal"),
        ("AKT1", "ipatasertib", "Stroma-Masked Tumor Signal"),
        ("AKT1", "capivasertib", "Stroma-Masked Tumor Signal"),
        ("CDK4", "palbociclib", "Stroma-Masked Tumor Signal"),
        ("CDK4", "ribociclib", "Stroma-Masked Tumor Signal"),
        ("CDK6", "abemaciclib", "Stroma-Masked Tumor Signal"),
        ("MAP2K1", "trametinib", "Intracellular MAPK"),
        ("MAP2K1", "cobimetinib", "Intracellular MAPK"),
        ("MAP2K1", "selumetinib", "Intracellular MAPK"),
        ("BRAF", "dabrafenib", "Intracellular MAPK"),
        ("BRAF", "vemurafenib", "Intracellular MAPK"),
        ("MTOR", "everolimus", "Intracellular PI3K-mTOR"),
        ("MTOR", "temsirolimus", "Intracellular PI3K-mTOR"),
        ("MET", "crizotinib", "RTK"),
        ("MET", "savolitinib", "RTK"),
        ("SRC", "dasatinib", "Non-Receptor TK"),
    ]

    fda_set = set(kin_names)
    non_fda_cols = [f"erel_{h}" for h in hg422 if h not in fda_set and f"erel_{h}" in df_dm.columns]

    rows = []
    for k, dname, grp_lbl in drug_bench_specs:
        # Check PRISM first, plus GDSC2 / CTRPv2 if present
        screens = []
        if dname in pc_w.columns:
            screens.append(("PRISM", pc_w[dname]))
        for d_cand in [c for c in pc_w.columns if c.lower() == dname.lower() and c != dname]:
            screens.append(("PRISM", pc_w[d_cand]))
        dpc = name_to_dpc.get(dname.lower(), "")
        if dpc and dpc in gdsc2.columns:
            screens.append(("GDSC2", gdsc2[dpc]))
        if dpc and dpc in ctrp.columns:
            screens.append(("CTRPv2", ctrp[dpc]))

        for scr_nm, s_ser in screens:
            common = df_dm.index.intersection(s_ser.dropna().index)
            if len(common) < 60:
                continue
            sub = df_dm.loc[common]
            yv = s_ser.loc[common].to_numpy(dtype=np.float64)
            av = sub[f"act_{k}"].to_numpy(dtype=np.float64)
            mv = sub[f"mrna_{k}"].to_numpy(dtype=np.float64)
            sv = sub[f"subm_{k}"].to_numpy(dtype=np.float64)
            ok = np.isfinite(yv) & np.isfinite(av) & np.isfinite(mv) & np.isfinite(sv)
            if ok.sum() < 60:
                continue
            yv, av, mv, sv = yv[ok], av[ok], mv[ok], sv[ok]
            y_top = (yv >= np.percentile(yv, 75.0)).astype(int)

            rho_a, p_a = stats.spearmanr(av, yv)
            rho_m, p_m = stats.spearmanr(mv, yv)
            rho_s, p_s = stats.spearmanr(sv, yv)
            auc_a = safe_auroc(y_top, av)
            auc_m = safe_auroc(y_top, mv)
            auc_s = safe_auroc(y_top, sv)
            shuf_a = fast_perm_auroc(y_top, av, 1000, rng)

            # 2,000 random non-target kinase groups
            emat = sub.loc[common[ok], non_fda_cols].to_numpy(dtype=np.float64)
            pk4 = np.vstack([rng.choice(emat.shape[1], size=4, replace=False) for _ in range(2000)])
            rg = emat[:, pk4].mean(axis=2)
            pos_i = np.flatnonzero(y_top == 1)
            n1 = len(pos_i); n0 = len(y_top) - n1; cs = n1 * (n1 + 1.0) / 2.0
            rk_aus = [(float(stats.rankdata(rg[:, b])[pos_i].sum()) - cs) / float(n1 * n0) for b in range(2000)]

            rows.append({
                "screen": scr_nm,
                "drug_name": dname,
                "target_kinase": k,
                "single_cell_group": grp_lbl,
                "n_cell_lines": int(len(yv)),
                "n_sensitive_top25pct": int(y_top.sum()),
                "spearman_rho_predicted_activity": round(float(rho_a), 4),
                "p_predicted_activity": float(p_a),
                "spearman_rho_target_mrna": round(float(rho_m), 4),
                "p_target_mrna": float(p_m),
                "spearman_rho_substrate_mrna": round(float(rho_s), 4),
                "p_substrate_mrna": float(p_s),
                "auroc_predicted_activity": round(auc_a, 4),
                "auroc_target_mrna": round(auc_m, 4),
                "auroc_substrate_mrna": round(auc_s, 4),
                "delta_auroc_activity_minus_mrna": round(auc_a - auc_m, 4),
                "neg_ctrl_1000_shuffles_auroc": round(shuf_a, 4),
                "neg_ctrl_2000_random_kinase_auroc": round(float(np.mean(rk_aus)), 4),
            })

    df_ccle = pd.DataFrame(rows)
    if len(df_ccle):
        df_ccle["bh_fdr_q_predicted_activity"] = np.round(bh_fdr(df_ccle["p_predicted_activity"].to_numpy()), 6)
        df_ccle["bh_fdr_q_target_mrna"] = np.round(bh_fdr(df_ccle["p_target_mrna"].to_numpy()), 6)
        df_ccle["bh_fdr_q_substrate_mrna"] = np.round(bh_fdr(df_ccle["p_substrate_mrna"].to_numpy()), 6)
    df_ccle.to_csv(TBL_DIR / "TABLE4_CCLE_PURE_MALIGNANT_PHARMACOLOGY.tsv", sep="\t", index=False)
    print(f"[Step 3C CCLE Pharmacology] {len(df_ccle)} drug-screen pairs in {time.time()-t0:.1f}s | Mean AUROC Act={df_ccle['auroc_predicted_activity'].mean():.4f} vs mRNA={df_ccle['auroc_target_mrna'].mean():.4f}", flush=True)
    return df_ccle


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    c_obj = _load_preprocessing_cache(_resolve_preprocessing_cache(ROOT, CODE_ROOT))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    vmap = {str(g).strip().upper(): i for i, g in enumerate(vocab)}
    kin_map = json.loads(KIN_JSON.read_text(encoding="utf-8"))

    run_single_cell_62targets_atlas(kin_map, vocab, vmap)
    run_geomx_spatial_aoi_validation(kin_map, vmap)
    run_ccle_pure_tumor_pharmacology(kin_map, vmap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
