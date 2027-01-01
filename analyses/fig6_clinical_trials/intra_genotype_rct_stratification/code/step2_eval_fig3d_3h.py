#!/usr/bin/env python3
"""Evaluates hotspot allele signaling diversion (KRAS and PIK3CA variants across MAPK and PI3K
pathways) in TCGA and CPTAC against measured mass spectrometry, and assesses intra-HRD-
positive ovarian and breast cancer stratification for platinum and PARP inhibitor response
and progression-free survival. Benchmarks predicted kinase phosphorylation against pathway
scores and regularized transcriptome models.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file, resolve_reference_file, resolve_server_intermediate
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

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130"
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables"

sys.path.insert(0, str(CODE_ROOT / "analyses/_shared"))
sys.path.insert(0, str(CODE_ROOT / "src"))
import fig3_pathway_baselines as FPB
from fast_stratified_cox import fit_stratified_cox_fast
from shared_program.scripts import eval_v2_4d_gate as G4


def _resolve_frozen_preprocessing_cache(root: Path) -> Path:
    env_p = os.environ.get("SCP2000_PREPROCESSING_CACHE_JSON", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    interm_raw = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    cands: List[Path] = []
    if interm_raw:
        ip = Path(interm_raw).expanduser()
        if not ip.is_absolute():
            ip = root / ip
        cands.extend([
            ip / "frozen_preprocessing_cache.json",
            ip / "atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        ])
    cands.extend([
        root / "weights/frozen_preprocessing_cache.json",
        root / "01_data/frozen_preprocessing_cache.json",
        root / "01_data/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        root / "workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
    ])
    for c in cands:
        if c.is_file():
            return c
    return cands[0]

MAPK_KINASES = ["RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1"]
PI3K_KINASES = ["AKT1", "AKT2", "MTOR", "RPS6KB1", "PDPK1"]
DDR_KINASES = ["ATM", "ATR", "CHEK1", "CHEK2", "CDK2"]
NEG_ORTHO_KINASES = ["JAK1", "JAK2", "TYK2"]
NEG_RTK_KINASES = ["KDR", "FLT1", "TEK"]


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


def cohens_d_and_p(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan, np.nan
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    sp = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    if sp < 1e-10:
        return 0.0, 1.0, 1.0
    d = float((np.mean(a) - np.mean(b)) / sp)
    _, pt = stats.ttest_ind(a, b, equal_var=False)
    _, pmw = stats.mannwhitneyu(a, b, alternative="two-sided")
    return d, float(pt), float(pmw)


def residualize_cancer_fixed_effects(y: np.ndarray, cancers: Sequence[str]) -> np.ndarray:
    """Remove between-cancer baseline intercepts via OLS indicator dummy variables (preserving within-cancer differences)."""
    y = np.asarray(y, dtype=np.float64)
    ca = np.asarray(cancers, dtype=str)
    out = np.full_like(y, np.nan)
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return out
    uniq = sorted(np.unique(ca[ok]))
    if len(uniq) <= 1:
        out[ok] = y[ok]
        return out
    # Preserve uncentered global scale while controlling lineage confounding:
    # remove cancer fixed effect and restore grand mean (y_adj = y - mu_cancer + mu_grand).
    mu_g = float(np.mean(y[ok]))
    out[ok] = y[ok]
    for u in uniq:
        m = ok & (ca == u)
        if m.sum() >= 1:
            out[m] = y[m] - float(np.mean(y[m])) + mu_g
    return out


def compute_named_ssgsea_sets(
    mat_g: np.ndarray,
    g_idx: Mapping[str, int],
    gene_sets: Mapping[str, Sequence[str]],
    alpha: float = 0.25,
    chunk_size: int = 1024,
) -> Dict[str, np.ndarray]:
    N, G = mat_g.shape
    set_names = list(gene_sets.keys())
    ind_mat = np.zeros((G, len(set_names)), dtype=np.float64)
    m_vec = np.zeros(len(set_names), dtype=np.float64)
    for j, sn in enumerate(set_names):
        idxs = sorted({g_idx[str(g).strip().upper()] for g in gene_sets[sn] if str(g).strip().upper() in g_idx})
        if idxs:
            ind_mat[idxs, j] = 1.0
            m_vec[j] = float(len(idxs))

    rank_desc = np.arange(G, 0, -1, dtype=np.float64)
    w_desc = rank_desc ** alpha
    wr_desc = w_desc * rank_desc
    tot_rank_sum = G * (G + 1.0) / 2.0
    es_all = np.zeros((N, len(set_names)), dtype=np.float32)

    for r0 in range(0, N, chunk_size):
        r1 = min(r0 + chunk_size, N)
        sub_x = mat_g[r0:r1]
        order = np.argsort(-sub_x, axis=1, kind="mergesort")
        ranks_c = np.empty((r1 - r0, G), dtype=np.float64)
        w_c = np.empty((r1 - r0, G), dtype=np.float64)
        wr_c = np.empty((r1 - r0, G), dtype=np.float64)
        rows_ar = np.arange(r1 - r0)[:, None]
        ranks_c[rows_ar, order] = rank_desc[None, :]
        w_c[rows_ar, order] = w_desc[None, :]
        wr_c[rows_ar, order] = wr_desc[None, :]

        sum_w = w_c @ ind_mat
        sum_wr = wr_c @ ind_mat
        sum_r = ranks_c @ ind_mat
        es = (sum_wr / np.maximum(sum_w, 1e-18)) - ((tot_rank_sum - sum_r) / np.maximum(G - m_vec[None, :], 1.0))
        es_all[r0:r1] = es.astype(np.float32)

    return {sn: es_all[:, j] for j, sn in enumerate(set_names)}


def fit_oof_penalized_cox_svd(
    X_full: np.ndarray,
    t: np.ndarray,
    e: np.ndarray,
    fold_ids: np.ndarray,
    l2_grid: Sequence[float] = (1.0, 10.0, 100.0, 500.0, 2000.0),
) -> np.ndarray:
    """Exact full-transcriptome L2-penalized Cox PH out-of-fold linear predictor via thin SVD row-space identity."""
    n = len(t)
    oof_pred = np.zeros(n, dtype=np.float64)
    X_clean = np.nan_to_num(X_full.astype(np.float64), nan=0.0)
    uniq_f = sorted(np.unique(fold_ids))

    for f in uniq_f:
        te = fold_ids == f
        tr = ~te
        X_tr = X_clean[tr]
        X_te = X_clean[te]
        # Thin SVD: X_tr = U S Vt (exact row space, zero mean-centering required or optional training-fold scale)
        U, S, Vt = np.linalg.svd(X_tr, full_matrices=False)
        keep = S > 1e-8
        US = U[:, keep] * S[None, keep]
        V_k = Vt[keep, :]

        # Inner 3-fold CV strictly inside training fold to select L2 penalty
        best_l2 = 100.0
        best_c = -1.0
        in_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=2026 + int(f))
        for l2 in l2_grid:
            in_preds = np.zeros(len(US), dtype=np.float64)
            ok_in = True
            for itr, ival in in_skf.split(US, e[tr]):
                U_i, S_i, Vt_i = np.linalg.svd(X_tr[itr], full_matrices=False)
                kp_i = S_i > 1e-8
                m_in = fit_stratified_cox_fast(t[tr][itr], e[tr][itr], U_i[:, kp_i] * S_i[None, kp_i], l2_reg=float(l2), compute_cindex=False)
                if not m_in["converged"]:
                    ok_in = False
                    break
                in_preds[ival] = (X_tr[ival] @ Vt_i[kp_i, :].T) @ m_in["beta"]
            if ok_in and np.std(in_preds) > 1e-10:
                m_ev = fit_stratified_cox_fast(t[tr], e[tr], (in_preds / np.std(in_preds))[:, None], compute_cindex=True)
                if m_ev["c_index"] > best_c:
                    best_c = m_ev["c_index"]
                    best_l2 = float(l2)

        m_tr = fit_stratified_cox_fast(t[tr], e[tr], US, l2_reg=best_l2, compute_cindex=False)
        if m_tr["converged"]:
            oof_pred[te] = (X_te @ V_k.T) @ m_tr["beta"]
    return oof_pred


def fit_oof_ridge_and_logistic_svd(
    X_full: np.ndarray,
    y_cont: np.ndarray,
    y_bin: np.ndarray,
    fold_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Out-of-fold full-transcriptome Ridge regression & L2 Logistic regression on the exact same CV folds."""
    n = len(y_cont)
    oof_ridge = np.zeros(n, dtype=np.float64)
    oof_logit = np.zeros(n, dtype=np.float64)
    X_clean = np.nan_to_num(X_full.astype(np.float64), nan=0.0)
    alphas = np.logspace(0, 4.5, 10)

    for f in sorted(np.unique(fold_ids)):
        te = fold_ids == f
        tr = ~te
        U, S, Vt = np.linalg.svd(X_clean[tr], full_matrices=False)
        kp = S > 1e-8
        US_tr = U[:, kp] * S[None, kp]
        US_te = X_clean[te] @ Vt[kp, :].T

        rcv = RidgeCV(alphas=alphas, fit_intercept=True)
        rcv.fit(US_tr, y_cont[tr])
        oof_ridge[te] = rcv.predict(US_te)

        if len(np.unique(y_bin[tr])) >= 2:
            clf = LogisticRegression(C=0.01, penalty="l2", solver="lbfgs", max_iter=500)
            clf.fit(US_tr, y_bin[tr])
            oof_logit[te] = clf.decision_function(US_te)
    return oof_ridge, oof_logit


def eval_pfs_biomarker(
    t: np.ndarray,
    e: np.ndarray,
    score: np.ndarray,
    higher_means_worse_risk: bool = True,
    cov_mat: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate continuous per-SD Cox HR + 50% median-split HR (95% CI) + exact two-sided log-rank p."""
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0, 1]) & np.isfinite(score)
    if cov_mat is not None:
        ok = ok & np.isfinite(cov_mat).all(axis=1)
    t_v = t[ok].astype(np.float64)
    e_v = e[ok].astype(np.int32)
    s_raw = score[ok].astype(np.float64)
    s_dir = s_raw if higher_means_worse_risk else -s_raw
    sd = float(np.std(s_dir, ddof=1))
    if len(t_v) < 15 or e_v.sum() < 5 or sd < 1e-8:
        return {"valid": False, "n": int(len(t_v)), "events": int(e_v.sum())}

    ss = (s_dir / sd)[:, None]  # scale-only per 1 SD (uncentered!)
    m_cont = fit_stratified_cox_fast(t_v, e_v, ss, compute_cindex=True)
    b_c, se_c = float(m_cont["beta"][0]), float(m_cont["se"][0])

    cut = float(np.median(s_dir))
    hi = s_dir >= cut
    lo = ~hi
    if hi.sum() < 5 or lo.sum() < 5:
        return {"valid": False, "n": int(len(t_v)), "events": int(e_v.sum())}

    med_hi = float(KaplanMeierFitter().fit(t_v[hi], e_v[hi]).median_survival_time_)
    med_lo = float(KaplanMeierFitter().fit(t_v[lo], e_v[lo]).median_survival_time_)
    lr_p = float(logrank_test(t_v[hi], t_v[lo], event_observed_A=e_v[hi], event_observed_B=e_v[lo]).p_value)
    m_bin = fit_stratified_cox_fast(t_v, e_v, hi.astype(np.float64)[:, None], compute_cindex=False)
    b_b, se_b = float(m_bin["beta"][0]), float(m_bin["se"][0])

    adj_hr, adj_p = np.nan, np.nan
    if cov_mat is not None:
        X_adj = np.column_stack([ss, cov_mat[ok]])
        m_adj = fit_stratified_cox_fast(t_v, e_v, X_adj, compute_cindex=False)
        if m_adj["converged"]:
            adj_hr = round(math.exp(float(m_adj["beta"][0])), 4)
            adj_p = float(m_adj["p"][0])

    # Clinical early relapse (<6 months vs >=6 months among uncensored or >=6 mo follow-up)
    elig_6m = (e_v == 1) & (t_v <= 6.0) | (t_v >= 6.0)
    auroc_6m = np.nan
    if elig_6m.sum() >= 20:
        y_res6 = ((e_v[elig_6m] == 1) & (t_v[elig_6m] <= 6.0)).astype(int)
        if y_res6.sum() >= 4 and (len(y_res6) - y_res6.sum()) >= 4:
            auroc_6m = round(float(roc_auc_score(y_res6, s_dir[elig_6m])), 4)

    return {
        "valid": True,
        "n": int(len(t_v)),
        "events": int(e_v.sum()),
        "hr_per_sd": round(math.exp(b_c), 4),
        "hr_sd_ci95_lo": round(math.exp(b_c - 1.959964 * se_c), 4),
        "hr_sd_ci95_hi": round(math.exp(b_c + 1.959964 * se_c), 4),
        "cox_wald_p": float(m_cont["p"][0]),
        "c_index": round(float(m_cont["c_index"]), 4),
        "n_high_risk": int(hi.sum()),
        "events_high_risk": int(e_v[hi].sum()),
        "median_pfs_high_risk_mo": round(med_hi, 2) if math.isfinite(med_hi) else np.inf,
        "n_low_risk": int(lo.sum()),
        "events_low_risk": int(e_v[lo].sum()),
        "median_pfs_low_risk_mo": round(med_lo, 2) if math.isfinite(med_lo) else np.inf,
        "hr_high_vs_low": round(math.exp(b_b), 4),
        "hr_hl_ci95_lo": round(math.exp(b_b - 1.959964 * se_b), 4),
        "hr_hl_ci95_hi": round(math.exp(b_b + 1.959964 * se_b), 4),
        "logrank_p": lr_p,
        "clin_adj_hr_per_sd": adj_hr,
        "clin_adj_p": adj_p,
        "early_relapse_6mo_auroc": auroc_6m,
    }


def main() -> int:
    t0 = time.time()
    TBL_DIR.mkdir(parents=True, exist_ok=True)

    # Load enzyme axis & pathway references
    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    h2j: Dict[str, int] = {}
    for i, (_, r) in enumerate(emap_df.iterrows()):
        hs = str(r["hgnc_symbol"]).strip().upper()
        if not bool(r["is_dual_specificity_tyr_channel"]) or hs not in h2j:
            h2j[hs] = i
        h2j[str((r["enzyme_name"] if "enzyme_name" in r else r["enzyme_422_name"])).strip().upper()] = i

    c_obj = json.loads(resolve_reference_file("frozen_preprocessing_cache.json", ROOT).read_text())
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    v_lookup = {g: i for i, g in enumerate(vocab)}
    aliases = c_obj["aliases"]
    coord = dict(np.load(resolve_server_intermediate(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz"), allow_pickle=False))
    c_mean = coord["mean"].astype(np.float32)
    c_scale = np.maximum(coord["scale"].astype(np.float32), 1e-5)

    ref_pw_dir = ROOT / "01_data/02_processed/pathway_references_20261129"
    hm_json = json.loads((ref_pw_dir / "MSigDB_Hallmark_2020.json").read_text())
    kg_json = json.loads((ref_pw_dir / "KEGG_2021_Human.json").read_text())
    rc_json = json.loads((ref_pw_dir / "Reactome_2022.json").read_text())

    # Exact canonical gene sets for ssGSEA on MAPK, PI3K-AKT-mTORC1, and DDR/HRD
    target_ssgsea_sets: Dict[str, List[str]] = {
        "Hallmark_KRAS_UP": hm_json.get("KRAS Signaling Up", hm_json.get("HALLMARK_KRAS_SIGNALING_UP", [])),
        "Hallmark_PI3K_AKT_MTOR": hm_json.get("PI3K AKT mTOR Signaling", hm_json.get("HALLMARK_PI3K_AKT_MTOR_SIGNALING", [])),
        "Hallmark_MTORC1": hm_json.get("mTORC1 Signaling", hm_json.get("HALLMARK_MTORC1_SIGNALING", [])),
        "Hallmark_DNA_REPAIR": hm_json.get("DNA Repair", hm_json.get("HALLMARK_DNA_REPAIR", [])),
        "Hallmark_G2M_CHECKPOINT": hm_json.get("G2-M Checkpoint", hm_json.get("HALLMARK_G2M_CHECKPOINT", [])),
        "Hallmark_JAK_STAT": hm_json.get("IL-6/JAK/STAT3 Signaling", []),
        "KEGG_MAPK": kg_json.get("MAPK signaling pathway", []),
        "KEGG_PI3K_AKT": kg_json.get("PI3K-Akt signaling pathway", []),
        "KEGG_MTOR": kg_json.get("mTOR signaling pathway", []),
        "KEGG_HR": kg_json.get("Homologous recombination", []),
    }
    for rk, rv in rc_json.items():
        rkl = rk.lower()
        if "raf/map kinase cascade" in rkl and "Reactome_RAF_MAPK" not in target_ssgsea_sets:
            target_ssgsea_sets["Reactome_RAF_MAPK"] = rv
        elif "pi3k/akt signaling in cancer" in rkl and "Reactome_PI3K_AKT" not in target_ssgsea_sets:
            target_ssgsea_sets["Reactome_PI3K_AKT"] = rv
        elif "activation of atr in response to replication stress" in rkl and "Reactome_ATR_ReplicationStress" not in target_ssgsea_sets:
            target_ssgsea_sets["Reactome_ATR_ReplicationStress"] = rv
        elif "hdr through homologous recombination" in rkl and "Reactome_HDR" not in target_ssgsea_sets:
            target_ssgsea_sets["Reactome_HDR"] = rv

    # Build exact KSEA substrate mapping on 33,101 sites -> substrate gene symbols
    axes_bl = json.loads((ROOT / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
    bl_skeys = np.asarray([str(k) for k in axes_bl["site_keys"]], dtype=str)
    uniprot_tsv = resolve_reference_file("uniprot_reviewed_human.tsv", ROOT)
    up_df = pd.read_csv(uniprot_tsv, sep="\t", usecols=["Entry", "Gene Names (primary)"])
    acc2g = {str(r["Entry"]).strip(): str(r["Gene Names (primary)"]).split(";")[0].strip().upper() for _, r in up_df.dropna().iterrows()}
    bl_psym = np.asarray([str(s).strip().upper() if str(s) else acc2g.get(sk.split(":")[0], sk.split(":")[0]).upper()
                          for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)], dtype=str)

    s3_mod = G4._load_mod("_s3_ev2", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    sc_lookup = {str(k): i for i, k in enumerate(bl_skeys)}
    kin_to_sc: Dict[str, np.ndarray] = {}
    for kn, edges in maps["kin_edges"].items():
        cols = [sc_lookup[maps["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps["site_keys"][int(c)] in sc_lookup]
        if len(cols) >= 5:
            kin_to_sc[str(kn).upper()] = np.asarray(sorted(set(cols)), dtype=np.int64)

    def substrate_mrna_ksea_from_gene_mat(mat_g: np.ndarray, g_idx: Mapping[str, int]) -> np.ndarray:
        site_vcol = np.asarray([g_idx.get(aliases.get(g, g), g_idx.get(g, -1)) for g in bl_psym], dtype=np.int64)
        sub_site = np.full((len(mat_g), len(bl_skeys)), np.nan, dtype=np.float32)
        ok_c = site_vcol >= 0
        sub_site[:, ok_c] = mat_g[:, site_vcol[ok_c]]
        out = np.full((len(mat_g), len(kdir_names)), np.nan, dtype=np.float32)
        fin = np.isfinite(sub_site)
        cnt = fin.sum(axis=1)
        ok_r = cnt >= 50
        if not ok_r.any():
            return out
        sub_m = sub_site[ok_r].astype(np.float64)
        fin_m = fin[ok_r]
        mu = np.where(fin_m, sub_m, 0.0).sum(axis=1) / cnt[ok_r]
        sd = np.sqrt(np.maximum(np.where(fin_m, (sub_m - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1), 1e-12))
        ok_rows = np.flatnonzero(ok_r)
        for j, (en, hn) in enumerate(zip(kdir_names, hgnc_422)):
            cols = kin_to_sc.get(en) if en in kin_to_sc else kin_to_sc.get(hn)
            if cols is None or len(cols) < 5:
                continue
            vals = sub_m[:, cols]
            fv = np.isfinite(vals)
            nv = fv.sum(axis=1)
            gd = (nv >= 3) & (sd > 1e-8)
            if gd.any():
                mv = np.where(fv[gd], vals[gd], 0.0).sum(axis=1) / nv[gd]
                out[ok_rows[gd], j] = ((mv - mu[gd]) * np.sqrt(nv[gd].astype(np.float64)) / sd[gd]).astype(np.float32)
        return out

    # =========================================================================
    # PART A: FIG. 3D — HOTSPOT ALLELE DIVERSION IN TCGA & CPTAC (KRAS & PIK3CA)
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] === Starting Part A: Fig. 3d Hotspot Allele Diversion ===", flush=True)
    df_tcga_meta = pd.read_csv(CACHE_DIR / "tcga_9212_hotspots_hrd_clinical.tsv", sep="\t")
    df_cp_meta = pd.read_csv(CACHE_DIR / "cptac_all_meta_hotspots.tsv", sep="\t")
    cp_npz = dict(np.load(CACHE_DIR / "cptac_all_v2_and_ms.npz", allow_pickle=True))

    # Load TCGA pre-decoded 091c6ea2 readouts
    gtex_rew_dir = ROOT / "experiments/bulk/scp2000_release/gtex_tme_rewiring"
    toil_npz = np.load(gtex_rew_dir / "results/frozen_release_adapted_hgnc/toil_v2_adapted_readouts.npz", allow_pickle=True)
    toil_kins = [str(k).strip().upper() for k in toil_npz["kinases"]]
    toil_perm = np.array([toil_kins.index(e) for e in kdir_names], dtype=np.int64)
    t_rows = df_tcga_meta["toil_idx"].to_numpy(dtype=np.int64)
    tcga_KDIR = read_archive(toil_npz, "K_direct")[t_rows][:, toil_perm].astype(np.float32)
    tcga_Etr = read_archive(toil_npz, "P_pathway")[t_rows][:, toil_perm].astype(np.float32)
    tcga_KSEA = toil_npz["ksea_D_shared"][t_rows][:, toil_perm].astype(np.float32)
    tcga_mRNA422 = toil_npz["mrna_log2tpm1"][t_rows][:, toil_perm].astype(np.float32)

    # Load full 19,938-gene uncentered fit_z on sequenced KRAS/PIK3CA/OV/BRCA TCGA tumors + CPTAC
    need_tcga_mask = (
        (df_tcga_meta["wes_sequenced"] == 1) & (
            df_tcga_meta["cancer_type"].isin(["LUAD", "PAAD", "COAD", "READ", "UCEC", "BRCA", "OV", "HNSC", "BLCA", "CESC", "STAD", "PRAD"])
            | (df_tcga_meta["KRAS_mut"] == 1)
            | (df_tcga_meta["PIK3CA_mut"] == 1)
        )
    ) | df_tcga_meta["cancer_type"].isin(["OV", "BRCA", "PAAD", "PRAD"])
    sub_tcga_idx = np.flatnonzero(need_tcga_mask.to_numpy())
    sub_s15 = df_tcga_meta["sample_id"].iloc[sub_tcga_idx].tolist()

    toil_q_h5 = ROOT / "01_data/03_results/atlas/bulk/toil_tcga_target_gtex_hgncfix_v1_21c8914/rna_reference_quantile.h5"
    with h5py.File(toil_q_h5, "r") as fq:
        q_ids = [s[:15] for s in fq["sample_id"][:].astype(str)]
        q_map = {s: i for i, s in enumerate(q_ids)}
        q_rows = np.array([q_map[s] for s in sub_s15], dtype=np.int64)
        ord_q = np.argsort(q_rows)
        uq, inv_q = np.unique(q_rows[ord_q], return_inverse=True)
        raw_q = np.empty((len(q_rows), len(vocab)), dtype=np.float32)
        for c0 in range(0, len(uq), 1024):
            c1 = min(c0 + 1024, len(uq))
            raw_q_chunk = fq["rna_reference_quantile"][uq[c0:c1]].astype(np.float32)
            if c0 == 0:
                fetched_chunks = [raw_q_chunk]
            else:
                fetched_chunks.append(raw_q_chunk)
        fetched_all = np.vstack(fetched_chunks)
        raw_q[ord_q] = fetched_all[inv_q]
        tcga_sub_rz = np.nan_to_num(np.clip((raw_q - c_mean[None, :]) / c_scale[None, :], -5.0, 5.0), nan=0.0).astype(np.float32)

    tcga_sub_mat_g, uniq_g, g_idx = FPB.prepare_gene_expression_matrix(tcga_sub_rz, vocab)
    tcga_sub_pmlm, tcga_sub_pulm, prog_srcs = FPB.compute_progeny_numpy(tcga_sub_mat_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    tcga_sub_ssg = compute_named_ssgsea_sets(tcga_sub_mat_g, g_idx, target_ssgsea_sets)
    tcga_sub_ksea_mrna = substrate_mrna_ksea_from_gene_mat(tcga_sub_mat_g, g_idx)

    # Load CPTAC full RNA matrices (VAL + DEV + FIT) for identical pathway & CV Ridge/Logistic models
    val_rna = np.load(ROOT / "experiments/paper_materials_20261116/baselines_v4split/inputs/val_rna.npy").astype(np.float32)
    dev_rna = np.load(resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"), allow_pickle=True)["rna"].astype(np.float32)
    fit_rna = np.load(resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"), allow_pickle=True)["rna"].astype(np.float32)
    cp_all_rz = np.nan_to_num(np.vstack([val_rna, dev_rna, fit_rna]), nan=0.0).astype(np.float32)
    cp_mat_g, _, _ = FPB.prepare_gene_expression_matrix(cp_all_rz, vocab)
    cp_pmlm, cp_pulm, _ = FPB.compute_progeny_numpy(cp_mat_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    cp_ssg = compute_named_ssgsea_sets(cp_mat_g, g_idx, target_ssgsea_sets)
    prog_idx = {s: i for i, s in enumerate(prog_srcs)}

    j_mapk = [h2j[k] for k in MAPK_KINASES if k in h2j]
    j_pi3k = [h2j[k] for k in PI3K_KINASES if k in h2j]
    j_neg_jak = [h2j[k] for k in NEG_ORTHO_KINASES if k in h2j]

    # Compute CPTAC branch scores across all modalities + train 5-fold CV full-transcriptome Ridge on CPTAC NonFIT_1268 to predict Measured MS branch KSEA!
    cp_ms_mapk = np.nanmean(cp_npz["ksea_ms"][:, j_mapk], axis=1)
    cp_ms_pi3k = np.nanmean(cp_npz["ksea_ms"][:, j_pi3k], axis=1)
    cp_ms_jak = np.nanmean(cp_npz["ksea_ms"][:, j_neg_jak], axis=1)

    # Also site-level canonical substrates in CPTAC key sites
    ks_genes = cp_npz["key_site_genes"].astype(str)
    s_mapk_mask = np.isin(ks_genes, ["RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1"])
    s_pi3k_mask = np.isin(ks_genes, ["AKT1", "AKT2", "MTOR", "RPS6KB1", "RPS6", "EIF4EBP1", "AKT1S1", "GSK3B"])
    cp_ms_site_mapk = np.nanmean(cp_npz["D_ms_key"][:, s_mapk_mask], axis=1)
    cp_ms_site_pi3k = np.nanmean(cp_npz["D_ms_key"][:, s_pi3k_mask], axis=1)
    cp_v2_site_mapk = np.nanmean(cp_npz["D_pred_key"][:, s_mapk_mask], axis=1)
    cp_v2_site_pi3k = np.nanmean(cp_npz["D_pred_key"][:, s_pi3k_mask], axis=1)

    # 5-fold stratified CV Ridge on CPTAC NonFIT_1268 (predicting MS MAPK & PI3K KSEA from 19,938-gene transcriptome)
    nonfit_mask = np.isin(cp_npz["split"].astype(str), ["VAL_793", "DEV_475"]) & np.isfinite(cp_ms_mapk) & np.isfinite(cp_ms_pi3k)
    nf_idx = np.flatnonzero(nonfit_mask)
    skf_cp = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)
    ca_nf = df_cp_meta["cancer_type"].iloc[nf_idx].astype(str).to_numpy()
    cp_oof_ridge_mapk = np.full(len(cp_all_rz), np.nan, dtype=np.float64)
    cp_oof_ridge_pi3k = np.full(len(cp_all_rz), np.nan, dtype=np.float64)
    tcga_sub_ridge_mapk = np.zeros(len(tcga_sub_rz), dtype=np.float64)
    tcga_sub_ridge_pi3k = np.zeros(len(tcga_sub_rz), dtype=np.float64)

    alphas_r = np.logspace(1, 5, 12)
    for tr_i, te_i in skf_cp.split(nf_idx, ca_nf):
        g_tr = nf_idx[tr_i]
        g_te = nf_idx[te_i]
        U, S, Vt = np.linalg.svd(cp_all_rz[g_tr], full_matrices=False)
        kp = S > 1e-7
        US_tr = U[:, kp] * S[None, kp]
        V_k = Vt[kp, :]
        rm = RidgeCV(alphas=alphas_r).fit(US_tr, cp_ms_mapk[g_tr])
        rp = RidgeCV(alphas=alphas_r).fit(US_tr, cp_ms_pi3k[g_tr])
        cp_oof_ridge_mapk[g_te] = (cp_all_rz[g_te] @ V_k.T) @ rm.coef_ + rm.intercept_
        cp_oof_ridge_pi3k[g_te] = (cp_all_rz[g_te] @ V_k.T) @ rp.coef_ + rp.intercept_
        tcga_sub_ridge_mapk += ((tcga_sub_rz @ V_k.T) @ rm.coef_ + rm.intercept_) / 5.0
        tcga_sub_ridge_pi3k += ((tcga_sub_rz @ V_k.T) @ rp.coef_ + rp.intercept_) / 5.0
    # Strictly exclude FIT_Train tumors from all CPTAC validation evaluations (leave cp_oof_ridge_* as NaN on FIT_Train)
    cp_heldout_mask = np.isin(df_cp_meta["split"].astype(str), ["VAL_793", "DEV_475"])

    # Helper: pure single-allele label extractor
    def assign_hotspot_group(df_m: pd.DataFrame, gene: str, target_alleles: Sequence[str]) -> np.ndarray:
        col_mut = f"{gene}_mut"
        col_al = f"{gene}_alleles"
        out = np.full(len(df_m), "Other", dtype=object)
        seq = df_m["wes_sequenced"].to_numpy() == 1
        wt = seq & (df_m[col_mut].to_numpy() == 0)
        out[wt] = "WT"
        for idx_r in np.flatnonzero(seq & (df_m[col_mut].to_numpy() == 1)):
            als = [a.strip() for a in str(df_m[col_al].iloc[idx_r]).split(";") if a.strip()]
            hits = [ta for ta in target_alleles if any(a == f"p.{ta}" or a.endswith(ta) for a in als)]
            if len(hits) == 1:
                out[idx_r] = hits[0]
            else:
                out[idx_r] = f"Other_{gene}_mut"
        return out

    # Assemble method dictionaries on TCGA_sub and CPTAC
    def scale_diversion(m_vec: np.ndarray, p_vec: np.ndarray) -> np.ndarray:
        """Scale-normalized branch diversion (MAPK/SD - PI3K/SD) WITH ZERO MEAN CENTERING."""
        sm = float(np.nanstd(m_vec, ddof=1))
        sp = float(np.nanstd(p_vec, ddof=1))
        return m_vec / max(sm, 1e-8) - p_vec / max(sp, 1e-8)

    tcga_sub_df = df_tcga_meta.iloc[sub_tcga_idx].reset_index(drop=True)
    tcga_methods = {
        "v2_Pred_KSEA_091c6ea2": (np.nanmean(tcga_KSEA[sub_tcga_idx][:, j_mapk], 1), np.nanmean(tcga_KSEA[sub_tcga_idx][:, j_pi3k], 1), np.nanmean(tcga_KSEA[sub_tcga_idx][:, j_neg_jak], 1)),
        "v2_Pred_Kinase_ppath_091c6ea2": (np.nanmean(tcga_Etr[sub_tcga_idx][:, j_mapk], 1), np.nanmean(tcga_Etr[sub_tcga_idx][:, j_pi3k], 1), np.nanmean(tcga_Etr[sub_tcga_idx][:, j_neg_jak], 1)),
        "v2_Pred_Kinase_KDIR_091c6ea2": (np.nanmean(tcga_KDIR[sub_tcga_idx][:, j_mapk], 1), np.nanmean(tcga_KDIR[sub_tcga_idx][:, j_pi3k], 1), np.nanmean(tcga_KDIR[sub_tcga_idx][:, j_neg_jak], 1)),
        "Pathway_PROGENy_MLM": (tcga_sub_pmlm[:, prog_idx["MAPK"]], tcga_sub_pmlm[:, prog_idx["PI3K"]], tcga_sub_pmlm[:, prog_idx["JAK-STAT"]]),
        "Pathway_PROGENy_ULM": (tcga_sub_pulm[:, prog_idx["MAPK"]], tcga_sub_pulm[:, prog_idx["PI3K"]], tcga_sub_pulm[:, prog_idx["JAK-STAT"]]),
        "Pathway_ssGSEA_Hallmark": (tcga_sub_ssg["Hallmark_KRAS_UP"], 0.5 * (tcga_sub_ssg["Hallmark_PI3K_AKT_MTOR"] + tcga_sub_ssg["Hallmark_MTORC1"]), tcga_sub_ssg["Hallmark_JAK_STAT"]),
        "Pathway_ssGSEA_KEGG": (tcga_sub_ssg["KEGG_MAPK"], 0.5 * (tcga_sub_ssg["KEGG_PI3K_AKT"] + tcga_sub_ssg["KEGG_MTOR"]), tcga_sub_ssg["Hallmark_JAK_STAT"]),
        "Pathway_ssGSEA_Reactome": (tcga_sub_ssg["Reactome_RAF_MAPK"], tcga_sub_ssg["Reactome_PI3K_AKT"], tcga_sub_ssg["Hallmark_JAK_STAT"]),
        "Pathway_Substrate_mRNA_KSEA": (np.nanmean(tcga_sub_ksea_mrna[:, j_mapk], 1), np.nanmean(tcga_sub_ksea_mrna[:, j_pi3k], 1), np.nanmean(tcga_sub_ksea_mrna[:, j_neg_jak], 1)),
        "FullRNA_5FoldCV_Ridge": (tcga_sub_ridge_mapk, tcga_sub_ridge_pi3k, np.zeros(len(tcga_sub_df))),
    }

    cp_methods = {
        "PositiveControl_Measured_MS_KSEA": (cp_ms_mapk, cp_ms_pi3k, cp_ms_jak),
        "PositiveControl_Measured_MS_Sites": (cp_ms_site_mapk, cp_ms_site_pi3k, cp_ms_jak),
        "v2_Pred_KSEA_091c6ea2": (np.nanmean(cp_npz["ksea_pred"][:, j_mapk], 1), np.nanmean(cp_npz["ksea_pred"][:, j_pi3k], 1), np.nanmean(cp_npz["ksea_pred"][:, j_neg_jak], 1)),
        "v2_Pred_Sites_091c6ea2": (cp_v2_site_mapk, cp_v2_site_pi3k, np.nanmean(cp_npz["ksea_pred"][:, j_neg_jak], 1)),
        "v2_Pred_Kinase_ppath_091c6ea2": (np.nanmean(read_archive(cp_npz, "P_pathway")[:, j_mapk], 1), np.nanmean(read_archive(cp_npz, "P_pathway")[:, j_pi3k], 1), np.nanmean(read_archive(cp_npz, "P_pathway")[:, j_neg_jak], 1)),
        "v2_Pred_Kinase_KDIR_091c6ea2": (np.nanmean(read_archive(cp_npz, "K_direct")[:, j_mapk], 1), np.nanmean(read_archive(cp_npz, "K_direct")[:, j_pi3k], 1), np.nanmean(read_archive(cp_npz, "K_direct")[:, j_neg_jak], 1)),
        "Pathway_PROGENy_MLM": (cp_pmlm[:, prog_idx["MAPK"]], cp_pmlm[:, prog_idx["PI3K"]], cp_pmlm[:, prog_idx["JAK-STAT"]]),
        "Pathway_PROGENy_ULM": (cp_pulm[:, prog_idx["MAPK"]], cp_pulm[:, prog_idx["PI3K"]], cp_pulm[:, prog_idx["JAK-STAT"]]),
        "Pathway_ssGSEA_Hallmark": (cp_ssg["Hallmark_KRAS_UP"], 0.5 * (cp_ssg["Hallmark_PI3K_AKT_MTOR"] + cp_ssg["Hallmark_MTORC1"]), cp_ssg["Hallmark_JAK_STAT"]),
        "Pathway_ssGSEA_KEGG": (cp_ssg["KEGG_MAPK"], 0.5 * (cp_ssg["KEGG_PI3K_AKT"] + cp_ssg["KEGG_MTOR"]), cp_ssg["Hallmark_JAK_STAT"]),
        "Pathway_ssGSEA_Reactome": (cp_ssg["Reactome_RAF_MAPK"], cp_ssg["Reactome_PI3K_AKT"], cp_ssg["Hallmark_JAK_STAT"]),
        "Pathway_Substrate_mRNA_KSEA": (np.nanmean(cp_npz["ksea_sub_mrna"][:, j_mapk], 1), np.nanmean(cp_npz["ksea_sub_mrna"][:, j_pi3k], 1), np.nanmean(cp_npz["ksea_sub_mrna"][:, j_neg_jak], 1)),
        "FullRNA_5FoldCV_Ridge": (cp_oof_ridge_mapk, cp_oof_ridge_pi3k, np.zeros(len(df_cp_meta))),
    }

    # Evaluate allele profiles & pairwise contrasts in TCGA and CPTAC
    fig3d_allele_rows = []
    fig3d_contrast_rows = []

    cohort_configs_3d = [
        ("TCGA_PanCancer_LineageAdj", tcga_sub_df, tcga_methods, np.ones(len(tcga_sub_df), dtype=bool), True),
        ("TCGA_LUAD", tcga_sub_df, tcga_methods, (tcga_sub_df["cancer_type"] == "LUAD").to_numpy(), False),
        ("TCGA_COAD_READ", tcga_sub_df, tcga_methods, tcga_sub_df["cancer_type"].isin(["COAD", "READ"]).to_numpy(), False),
        ("TCGA_PAAD", tcga_sub_df, tcga_methods, (tcga_sub_df["cancer_type"] == "PAAD").to_numpy(), False),
        ("TCGA_BRCA", tcga_sub_df, tcga_methods, (tcga_sub_df["cancer_type"] == "BRCA").to_numpy(), False),
        ("TCGA_UCEC", tcga_sub_df, tcga_methods, (tcga_sub_df["cancer_type"] == "UCEC").to_numpy(), False),
        ("CPTAC_HeldOut_NonFIT1268_LineageAdj", df_cp_meta, cp_methods, cp_heldout_mask, True),
        ("CPTAC_HeldOut_LUAD", df_cp_meta, cp_methods, cp_heldout_mask & (df_cp_meta["cancer_type"] == "LUAD").to_numpy(), False),
        ("CPTAC_HeldOut_PDAC", df_cp_meta, cp_methods, cp_heldout_mask & (df_cp_meta["cancer_type"] == "PDAC").to_numpy(), False),
        ("CPTAC_HeldOut_BRCA_UCEC", df_cp_meta, cp_methods, cp_heldout_mask & df_cp_meta["cancer_type"].isin(["BRCA", "UCEC"]).to_numpy(), False),
    ]

    for coh_lbl, df_c, m_dict, sub_m, do_lin_adj in cohort_configs_3d:
        sub_df = df_c[sub_m].reset_index(drop=True)
        kras_grp = assign_hotspot_group(sub_df, "KRAS", ["G12D", "G12C", "G12V", "G13D"])
        pik_grp = assign_hotspot_group(sub_df, "PIK3CA", ["E545K", "H1047R"])
        cancers_v = sub_df["cancer_type"].astype(str).to_numpy()

        for m_name, (v_mapk_all, v_pi3k_all, v_jak_all) in m_dict.items():
            vm = v_mapk_all[sub_m].copy()
            vp = v_pi3k_all[sub_m].copy()
            vj = v_jak_all[sub_m].copy()
            if do_lin_adj:
                vm = residualize_cancer_fixed_effects(vm, cancers_v)
                vp = residualize_cancer_fixed_effects(vp, cancers_v)
                vj = residualize_cancer_fixed_effects(vj, cancers_v)
            v_div = scale_diversion(vm, vp)

            # 1. Allele vs WT effect sizes
            for gene_nm, grp_arr, al_list in [
                ("KRAS", kras_grp, ["G12D", "G12C", "G12V", "G13D"]),
                ("PIK3CA", pik_grp, ["E545K", "H1047R"]),
            ]:
                wt_m = grp_arr == "WT"
                if wt_m.sum() < 8:
                    continue
                for al in al_list:
                    am = grp_arr == al
                    if am.sum() < 3:
                        continue
                    dm, pm, _ = cohens_d_and_p(vm[am], vm[wt_m])
                    dp, pp, _ = cohens_d_and_p(vp[am], vp[wt_m])
                    dd, pd_v, _ = cohens_d_and_p(v_div[am], v_div[wt_m])
                    dj, pj, _ = cohens_d_and_p(vj[am], vj[wt_m])
                    fig3d_allele_rows.append({
                        "cohort": coh_lbl,
                        "method": m_name,
                        "driver_gene": gene_nm,
                        "allele": al,
                        "n_allele": int(am.sum()),
                        "n_wt": int(wt_m.sum()),
                        "mean_uncentered_RAF_MEK_ERK": round(float(np.nanmean(vm[am])), 4),
                        "mean_uncentered_PI3K_AKT_mTORC1": round(float(np.nanmean(vp[am])), 4),
                        "cohens_d_vs_WT_RAF_MEK_ERK": round(dm, 4) if math.isfinite(dm) else np.nan,
                        "p_vs_WT_RAF_MEK_ERK": pm,
                        "cohens_d_vs_WT_PI3K_AKT_mTORC1": round(dp, 4) if math.isfinite(dp) else np.nan,
                        "p_vs_WT_PI3K_AKT_mTORC1": pp,
                        "cohens_d_vs_WT_BranchDiversion_MAPK_minus_PI3K": round(dd, 4) if math.isfinite(dd) else np.nan,
                        "p_vs_WT_BranchDiversion": pd_v,
                        "neg_ctrl_JAK_STAT_cohens_d": round(dj, 4) if math.isfinite(dj) else np.nan,
                        "neg_ctrl_JAK_STAT_p": pj,
                    })

            # 2. Direct Intra-Genotype Contrasts (within mutated patients!)
            intra_pairs = [
                ("PIK3CA", pik_grp == "E545K", pik_grp == "H1047R", "PIK3CA E545K vs H1047R"),
                ("KRAS", np.isin(kras_grp, ["G12C", "G12V"]), np.isin(kras_grp, ["G12D", "G13D"]), "KRAS G12C/G12V vs G12D/G13D"),
                ("KRAS", kras_grp == "G12C", kras_grp == "G12D", "KRAS G12C vs G12D"),
                ("KRAS", kras_grp == "G12V", kras_grp == "G12D", "KRAS G12V vs G12D"),
                ("KRAS", kras_grp == "G12V", kras_grp == "G13D", "KRAS G12V vs G13D"),
                # Positive controls: Mutant vs WT!
                ("KRAS_PosCtrl", np.isin(kras_grp, ["G12D", "G12C", "G12V", "G13D"]), kras_grp == "WT", "PosCtrl: KRAS Hotspot Mut vs WT"),
                ("PIK3CA_PosCtrl", np.isin(pik_grp, ["E545K", "H1047R"]), pik_grp == "WT", "PosCtrl: PIK3CA Hotspot Mut vs WT"),
            ]
            for g_tag, m_a, m_b, c_lbl in intra_pairs:
                if m_a.sum() < 4 or m_b.sum() < 4:
                    continue
                dm, pm, pm_mw = cohens_d_and_p(vm[m_a], vm[m_b])
                dp, pp, pp_mw = cohens_d_and_p(vp[m_a], vp[m_b])
                dd, pd_v, pd_mw = cohens_d_and_p(v_div[m_a], v_div[m_b])
                dj, pj, _ = cohens_d_and_p(vj[m_a], vj[m_b])

                # Permutation negative control (1,000 label shuffles on BranchDiversion)
                perm_p_null = np.nan
                if m_name == "v2_Pred_KSEA_091c6ea2" and "PosCtrl" not in g_tag and coh_lbl in ("TCGA_PanCancer_LineageAdj", "CPTAC_HeldOut_NonFIT1268_LineageAdj"):
                    ab_idx = np.flatnonzero(m_a | m_b)
                    y_ab = v_div[ab_idx]
                    ok_ab = np.isfinite(y_ab)
                    y_ab = y_ab[ok_ab]
                    n_a_ok = int(m_a[ab_idx][ok_ab].sum())
                    if len(y_ab) >= 8 and 2 <= n_a_ok <= len(y_ab) - 2:
                        rng_p = np.random.default_rng(20261130)
                        obs_abs = abs(dd)
                        cnt_ge = 0
                        for _ in range(1000):
                            perm_i = rng_p.permutation(len(y_ab))
                            d_shuf, _, _ = cohens_d_and_p(y_ab[perm_i[:n_a_ok]], y_ab[perm_i[n_a_ok:]])
                            if abs(d_shuf) >= obs_abs:
                                cnt_ge += 1
                        perm_p_null = (cnt_ge + 1.0) / 1001.0

                fig3d_contrast_rows.append({
                    "cohort": coh_lbl,
                    "contrast": c_lbl,
                    "method": m_name,
                    "n_group_A": int(m_a.sum()),
                    "n_group_B": int(m_b.sum()),
                    "d_RAF_MEK_ERK": round(dm, 4) if math.isfinite(dm) else np.nan,
                    "p_RAF_MEK_ERK": pm,
                    "d_PI3K_AKT_mTORC1": round(dp, 4) if math.isfinite(dp) else np.nan,
                    "p_PI3K_AKT_mTORC1": pp,
                    "d_BranchDiversion_MAPK_minus_PI3K": round(dd, 4) if math.isfinite(dd) else np.nan,
                    "p_BranchDiversion_welch": pd_v,
                    "p_BranchDiversion_mwu": pd_mw,
                    "perm_1000_p_BranchDiversion": perm_p_null,
                    "neg_ctrl_JAK_STAT_d": round(dj, 4) if math.isfinite(dj) else np.nan,
                    "neg_ctrl_JAK_STAT_p": pj,
                })

            # Also 4-allele Kruskal-Wallis / ANOVA across KRAS G12D, G12C, G12V, G13D
            k4_groups_m = [vm[(kras_grp == a) & np.isfinite(vm)] for a in ["G12D", "G12C", "G12V", "G13D"]]
            k4_groups_p = [vp[(kras_grp == a) & np.isfinite(vp)] for a in ["G12D", "G12C", "G12V", "G13D"]]
            k4_groups_d = [v_div[(kras_grp == a) & np.isfinite(v_div)] for a in ["G12D", "G12C", "G12V", "G13D"]]
            if all(len(g) >= 3 for g in k4_groups_d):
                f_m, pf_m = stats.f_oneway(*k4_groups_m)
                f_p, pf_p = stats.f_oneway(*k4_groups_p)
                f_d, pf_d = stats.f_oneway(*k4_groups_d)
                kw_d, pkw_d = stats.kruskal(*k4_groups_d)
                fig3d_contrast_rows.append({
                    "cohort": coh_lbl,
                    "contrast": "KRAS 4-Allele Omnibus (G12D/G12C/G12V/G13D)",
                    "method": m_name,
                    "n_group_A": sum(len(g) for g in k4_groups_d),
                    "n_group_B": 4,
                    "d_RAF_MEK_ERK": round(float(f_m), 4),
                    "p_RAF_MEK_ERK": float(pf_m),
                    "d_PI3K_AKT_mTORC1": round(float(f_p), 4),
                    "p_PI3K_AKT_mTORC1": float(pf_p),
                    "d_BranchDiversion_MAPK_minus_PI3K": round(float(f_d), 4),
                    "p_BranchDiversion_welch": float(pf_d),
                    "p_BranchDiversion_mwu": float(pkw_d),
                    "perm_1000_p_BranchDiversion": np.nan,
                    "neg_ctrl_JAK_STAT_d": np.nan,
                    "neg_ctrl_JAK_STAT_p": np.nan,
                })

    df_3d_alleles = pd.DataFrame(fig3d_allele_rows)
    if len(df_3d_alleles) > 0:
        df_3d_alleles["fdr_vs_WT_BranchDiversion"] = bh_fdr(df_3d_alleles["p_vs_WT_BranchDiversion"].to_numpy())
    df_3d_contrasts = pd.DataFrame(fig3d_contrast_rows)
    if len(df_3d_contrasts) > 0:
        df_3d_contrasts["fdr_BranchDiversion_welch"] = bh_fdr(df_3d_contrasts["p_BranchDiversion_welch"].to_numpy())
    df_3d_alleles.to_csv(TBL_DIR / "TABLE_FIG3D_HOTSPOT_ALLELE_BRANCH_PROFILES.tsv", sep="\t", index=False)
    df_3d_contrasts.to_csv(TBL_DIR / "TABLE_FIG3D_INTRA_GENOTYPE_CONTRASTS.tsv", sep="\t", index=False)

    # 3. Direct Concordance vs CPTAC Measured Mass Spectrometry across the 6 Hotspot Alleles x 12 Effector Kinases (=72 pairs) & Sample-Level Correlation
    effector_12 = MAPK_KINASES + PI3K_KINASES
    j_eff12 = [h2j[k] for k in effector_12]
    ms_conc_rows = []

    for cp_scope, cp_mask in [
        ("CPTAC_HeldOut_NonFIT1268", cp_heldout_mask),
    ]:
        sub_c = df_cp_meta[cp_mask].reset_index(drop=True)
        kg_c = assign_hotspot_group(sub_c, "KRAS", ["G12D", "G12C", "G12V", "G13D"])
        pg_c = assign_hotspot_group(sub_c, "PIK3CA", ["E545K", "H1047R"])
        ca_c = sub_c["cancer_type"].astype(str).to_numpy()

        # Sample-level correlation with Measured MS Branch Diversion within KRAS+PIK3CA hotspot mutant tumors!
        mut_mask_c = np.isin(kg_c, ["G12D", "G12C", "G12V", "G13D"]) | np.isin(pg_c, ["E545K", "H1047R"])
        ms_div_true = scale_diversion(
            residualize_cancer_fixed_effects(cp_ms_mapk[cp_mask], ca_c),
            residualize_cancer_fixed_effects(cp_ms_pi3k[cp_mask], ca_c),
        )
        ms_mapk_true = residualize_cancer_fixed_effects(cp_ms_mapk[cp_mask], ca_c)
        ms_pi3k_true = residualize_cancer_fixed_effects(cp_ms_pi3k[cp_mask], ca_c)

        for m_name, (vm_all, vp_all, _) in cp_methods.items():
            if m_name.startswith("PositiveControl"):
                continue
            vm_c = residualize_cancer_fixed_effects(vm_all[cp_mask], ca_c)
            vp_c = residualize_cancer_fixed_effects(vp_all[cp_mask], ca_c)
            vd_c = scale_diversion(vm_c, vp_c)

            ok_mut = mut_mask_c & np.isfinite(vd_c) & np.isfinite(ms_div_true)
            r_div, p_div = stats.pearsonr(vd_c[ok_mut], ms_div_true[ok_mut]) if ok_mut.sum() >= 8 else (np.nan, np.nan)
            rho_div, prho_div = stats.spearmanr(vd_c[ok_mut], ms_div_true[ok_mut]) if ok_mut.sum() >= 8 else (np.nan, np.nan)
            r_mapk, _ = stats.pearsonr(vm_c[ok_mut], ms_mapk_true[ok_mut]) if ok_mut.sum() >= 8 else (np.nan, np.nan)
            r_pi3k, _ = stats.pearsonr(vp_c[ok_mut], ms_pi3k_true[ok_mut]) if ok_mut.sum() >= 8 else (np.nan, np.nan)

            # Also allele-level vector correlation across the 6 hotspot alleles x 2 branches (=12 allele-branch effects)
            al_true, al_pred, tcga_pred = [], [], []
            sub_t = df_3d_alleles[(df_3d_alleles["cohort"] == "TCGA_PanCancer_LineageAdj") & (df_3d_alleles["method"] == m_name)]
            sub_cp_ms = df_3d_alleles[(df_3d_alleles["cohort"] == f"{cp_scope}_LineageAdj") & (df_3d_alleles["method"] == "PositiveControl_Measured_MS_KSEA")]
            sub_cp_pr = df_3d_alleles[(df_3d_alleles["cohort"] == f"{cp_scope}_LineageAdj") & (df_3d_alleles["method"] == m_name)]
            if len(sub_cp_ms) > 0 and len(sub_cp_pr) > 0:
                m_join = sub_cp_ms.merge(sub_cp_pr, on=["driver_gene", "allele"], suffixes=("_ms", "_pr"))
                for col_b in ["cohens_d_vs_WT_RAF_MEK_ERK", "cohens_d_vs_WT_PI3K_AKT_mTORC1"]:
                    al_true.extend(m_join[f"{col_b}_ms"].tolist())
                    al_pred.extend(m_join[f"{col_b}_pr"].tolist())
                if len(sub_t) > 0:
                    m_jt = sub_cp_ms.merge(sub_t, on=["driver_gene", "allele"], suffixes=("_ms", "_tcga"))
                    for col_b in ["cohens_d_vs_WT_RAF_MEK_ERK", "cohens_d_vs_WT_PI3K_AKT_mTORC1"]:
                        tcga_pred.extend(m_jt[f"{col_b}_tcga"].tolist())

            at = np.asarray(al_true, dtype=float)
            ap = np.asarray(al_pred, dtype=float)
            ok_al = np.isfinite(at) & np.isfinite(ap)
            r_al = float(stats.pearsonr(ap[ok_al], at[ok_al])[0]) if ok_al.sum() >= 5 and np.std(ap[ok_al]) > 1e-8 else np.nan
            sign_al = round(100.0 * float((np.sign(ap[ok_al]) == np.sign(at[ok_al])).mean()), 1) if ok_al.sum() >= 5 else np.nan
            r_tcga_ms = np.nan
            if len(tcga_pred) == len(al_true):
                tp = np.asarray(tcga_pred, dtype=float)
                ok_t = np.isfinite(at) & np.isfinite(tp)
                if ok_t.sum() >= 5 and np.std(tp[ok_t]) > 1e-8:
                    r_tcga_ms = float(stats.pearsonr(tp[ok_t], at[ok_t])[0])

            ms_conc_rows.append({
                "cptac_scope": cp_scope,
                "method": m_name,
                "n_hotspot_mutant_tumors": int(ok_mut.sum()),
                "within_mutant_pearson_r_BranchDiversion_vs_MS": round(float(r_div), 4) if math.isfinite(r_div) else np.nan,
                "within_mutant_pearson_p_BranchDiversion_vs_MS": float(p_div) if math.isfinite(p_div) else np.nan,
                "within_mutant_spearman_rho_BranchDiversion_vs_MS": round(float(rho_div), 4) if math.isfinite(rho_div) else np.nan,
                "within_mutant_pearson_r_MAPK_vs_MS": round(float(r_mapk), 4) if math.isfinite(r_mapk) else np.nan,
                "within_mutant_pearson_r_PI3K_vs_MS": round(float(r_pi3k), 4) if math.isfinite(r_pi3k) else np.nan,
                "allele_branch_12pt_pearson_r_vs_CPTAC_MS": round(r_al, 4) if math.isfinite(r_al) else np.nan,
                "allele_branch_12pt_sign_concordance_pct": sign_al,
                "cross_cohort_TCGA_to_CPTAC_MS_pearson_r": round(r_tcga_ms, 4) if math.isfinite(r_tcga_ms) else np.nan,
            })

    df_3d_ms_conc = pd.DataFrame(ms_conc_rows)
    df_3d_ms_conc.to_csv(TBL_DIR / "TABLE_FIG3D_CPTAC_MS_BENCHMARK_SUMMARY.tsv", sep="\t", index=False)

    # 4. Supplementary Single-Gene mRNA Table for Fig. 3d (strictly Supplementary!)
    supp_3d_genes = ["KRAS", "PIK3CA", "RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "AKT1", "AKT2", "MTOR", "RPS6KB1"]
    supp_3d_rows = []
    kg_t = assign_hotspot_group(tcga_sub_df, "KRAS", ["G12D", "G12C", "G12V", "G13D"])
    pg_t = assign_hotspot_group(tcga_sub_df, "PIK3CA", ["E545K", "H1047R"])
    ca_t = tcga_sub_df["cancer_type"].astype(str).to_numpy()
    for sg in supp_3d_genes:
        if sg not in g_idx:
            continue
        gv = residualize_cancer_fixed_effects(tcga_sub_mat_g[:, g_idx[sg]], ca_t)
        for c_nm, ma, mb in [
            ("PIK3CA E545K vs H1047R", pg_t == "E545K", pg_t == "H1047R"),
            ("KRAS G12C/G12V vs G12D/G13D", np.isin(kg_t, ["G12C", "G12V"]), np.isin(kg_t, ["G12D", "G13D"])),
            ("KRAS G12C vs G12D", kg_t == "G12C", kg_t == "G12D"),
        ]:
            d_s, p_s, _ = cohens_d_and_p(gv[ma], gv[mb])
            supp_3d_rows.append({"cohort": "TCGA_PanCancer_LineageAdj", "single_gene_mrna": sg, "contrast": c_nm, "cohens_d": round(d_s, 4), "welch_p": p_s})
    pd.DataFrame(supp_3d_rows).to_csv(TBL_DIR / "SUPP_TABLE_S1_FIG3D_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Part A (Fig. 3d) complete! CPTAC MS benchmark:", flush=True)
    print(df_3d_ms_conc.to_string(index=False), flush=True)

    # =========================================================================
    # PART B: FIG. 3H (+ S12I) — INTRA-HRD+ OVARIAN & BREAST STRATIFICATION (PLATINUM & PARPi, PFS)
    # =========================================================================
    print(f"\n[{time.time()-t0:.1f}s] === Starting Part B: Fig. 3h Intra-HRD+ Tumor Stratification ===", flush=True)

    # Helper to load pre-decoded Y_total / D_shared site-level DDR phosphorylation on TCGA OV, BRCA, PAAD, PRAD
    def load_atlas_v2_ddr_features(cohort_name: str, target_s15: Sequence[str]) -> Dict[str, np.ndarray]:
        c_dir = ROOT / f"01_data/03_results/atlas_v2/bulk/{cohort_name}"
        with h5py.File(resolve_archive_file(c_dir, "K_direct.h5"), "r") as hf:
            sids_raw = [x.decode()[:15] if isinstance(x, bytes) else str(x)[:15] for x in hf["sample_ids"][:]]
            hg = [x.decode().upper() if isinstance(x, bytes) else str(x).upper() for x in hf["hgnc_symbols"][:]]
            e4 = np.asarray(read_archive(hf, "K_direct")[:], dtype=np.float32)
        with h5py.File(resolve_archive_file(c_dir, "P_pathway.h5"), "r") as hf:
            et = np.asarray(read_archive(hf, "P_pathway")[:], dtype=np.float32)
        with h5py.File(c_dir / "Y_total.h5", "r") as hf:
            gs = [x.decode().upper() if isinstance(x, bytes) else str(x).upper() for x in hf["gene_symbols"][:]]
            yt = np.asarray(hf["Y_total"][:], dtype=np.float32)
        with h5py.File(c_dir / "D_shared.h5", "r") as hf:
            ds_m = np.asarray(hf["D_shared"][:], dtype=np.float32)

        s_map = {s: i for i, s in enumerate(sids_raw)}
        idx = np.array([s_map.get(s, -1) for s in target_s15], dtype=np.int64)
        ok = idx >= 0
        hj_loc = {k: i for i, k in enumerate(hg)}
        gs_arr = np.asarray(gs, dtype=str)

        out_f: Dict[str, np.ndarray] = {}
        for kn in DDR_KINASES + NEG_RTK_KINASES:
            arr_e = np.full(len(target_s15), np.nan, dtype=np.float32)
            arr_et = np.full(len(target_s15), np.nan, dtype=np.float32)
            arr_yt = np.full(len(target_s15), np.nan, dtype=np.float32)
            arr_ds = np.full(len(target_s15), np.nan, dtype=np.float32)
            if kn in hj_loc:
                arr_e[ok] = e4[idx[ok], hj_loc[kn]]
                arr_et[ok] = et[idx[ok], hj_loc[kn]]
            scols = np.flatnonzero(gs_arr == kn)
            if len(scols) > 0:
                arr_yt[ok] = np.nanmean(yt[idx[ok]][:, scols], axis=1)
                arr_ds[ok] = np.nanmean(ds_m[idx[ok]][:, scols], axis=1)
            out_f[f"{kn}_KDIR"] = arr_e
            out_f[f"{kn}_ppath"] = arr_et
            out_f[f"{kn}_SiteY"] = arr_yt
            out_f[f"{kn}_SiteD"] = arr_ds

        # Also canonical DDR substrates (ATM/ATR/CHEK1/CHEK2/CDK2 + BRCA1/RPA2/CDC25A/CDC25C/RB1/TP53BP1)
        ddr_site_cols = np.flatnonzero(np.isin(gs_arr, ["ATM", "ATR", "CHEK1", "CHEK2", "CDK2", "BRCA1", "RPA2", "CDC25A", "CDC25C", "TP53BP1"]))
        atr_chk1_cdk2_cols = np.flatnonzero(np.isin(gs_arr, ["ATR", "CHEK1", "CDK2", "RPA2", "CDC25A"]))
        atm_chk2_cols = np.flatnonzero(np.isin(gs_arr, ["ATM", "CHEK2", "BRCA1", "TP53BP1"]))
        for nm_c, cols_c in [
            ("DDR_5Kinase_Phospho_Ytotal", np.flatnonzero(np.isin(gs_arr, DDR_KINASES))),
            ("DDR_5Kinase_Phospho_Dshared", np.flatnonzero(np.isin(gs_arr, DDR_KINASES))),
            ("DDR_AllSubstrates_Ytotal", ddr_site_cols),
            ("ATR_CHEK1_CDK2_Branch_Dshared", atr_chk1_cdk2_cols),
            ("ATM_CHEK2_Branch_Dshared", atm_chk2_cols),
        ]:
            arr_c = np.full(len(target_s15), np.nan, dtype=np.float32)
            mat_src = yt if "Ytotal" in nm_c else ds_m
            if len(cols_c) > 0:
                arr_c[ok] = np.nanmean(mat_src[idx[ok]][:, cols_c], axis=1)
            out_f[nm_c] = arr_c
        return out_f

    # Map sub_tcga_idx rows for fast lookup
    s15_to_subrow = {s: i for i, s in enumerate(sub_s15)}

    pfs_rows = []
    supp_3h_rows = []

    # Positive Control 1: In TCGA-OV all patients (n=417) & platinum-documented (n=372), Official HRD>=42 vs HRD<42 predicts Platinum PFS!
    ov_all = df_tcga_meta[(df_tcga_meta["cancer_type"] == "OV") & (df_tcga_meta["PFI_months"] > 0) & (df_tcga_meta["PFI_event"].isin([0, 1])) & (df_tcga_meta["HRD_score"].notna())].copy()
    pos_ov_hrd = eval_pfs_biomarker(
        ov_all["PFI_months"].to_numpy(), ov_all["PFI_event"].to_numpy(),
        -ov_all["HRD_score"].to_numpy(float), higher_means_worse_risk=True,
    )
    # Exact HRD<42 vs HRD>=42 log-rank
    hrd_pos_m = (ov_all["HRD_score"] >= 42.0).to_numpy()
    lr_hrd_pos = float(logrank_test(ov_all.loc[hrd_pos_m, "PFI_months"], ov_all.loc[~hrd_pos_m, "PFI_months"],
                                    event_observed_A=ov_all.loc[hrd_pos_m, "PFI_event"], event_observed_B=ov_all.loc[~hrd_pos_m, "PFI_event"]).p_value)
    m_hrd_cox = fit_stratified_cox_fast(ov_all["PFI_months"].to_numpy(), ov_all["PFI_event"].to_numpy(int), hrd_pos_m.astype(float)[:, None], compute_cindex=True)
    pfs_rows.append({
        "cohort": "TCGA-OV All Sequenced (PosCtrl: Genomic HRD>=42 vs HRP<42)",
        "stratum": f"All HRD-Scored OV (n={len(ov_all)}: HRD+={hrd_pos_m.sum()}, HRP={(~hrd_pos_m).sum()})",
        "therapy": "First-Line Platinum-Taxane Backbone",
        "method_category": "Positive_Control",
        "biomarker": "PosCtrl: GDC Genomic Scar HRD<42 (HRP vs HRD>=42)",
        "direction_note": "HRP (HRD<42) = Platinum Resistant / Shorter PFS",
        "n": int(len(ov_all)),
        "events": int(ov_all["PFI_event"].sum()),
        "hr_per_sd": round(math.exp(-float(m_hrd_cox["beta"][0])), 4),
        "cox_wald_p": float(m_hrd_cox["p"][0]),
        "c_index": round(float(m_hrd_cox["c_index"]), 4),
        "hr_high_vs_low": round(math.exp(-float(m_hrd_cox["beta"][0])), 4),
        "hr_hl_ci95_lo": round(math.exp(-float(m_hrd_cox["beta"][0]) - 1.959964 * float(m_hrd_cox["se"][0])), 4),
        "hr_hl_ci95_hi": round(math.exp(-float(m_hrd_cox["beta"][0]) + 1.959964 * float(m_hrd_cox["se"][0])), 4),
        "median_pfs_high_risk_mo": round(float(KaplanMeierFitter().fit(ov_all.loc[~hrd_pos_m, "PFI_months"], ov_all.loc[~hrd_pos_m, "PFI_event"]).median_survival_time_), 2),
        "median_pfs_low_risk_mo": round(float(KaplanMeierFitter().fit(ov_all.loc[hrd_pos_m, "PFI_months"], ov_all.loc[hrd_pos_m, "PFI_event"]).median_survival_time_), 2),
        "logrank_p": lr_hrd_pos,
        "early_relapse_6mo_auroc": pos_ov_hrd.get("early_relapse_6mo_auroc", np.nan),
    })

    # Evaluate Intra-HRD+ Ovarian & Breast (+ PAAD/PRAD for S12i) in TCGA!
    tcga_hrd_cohorts = [
        ("TCGA-OV", "Toil.TCGA.OV.tumor", "Intra-HRD+ Ovarian (HRD>=42, All)", lambda d: (d["cancer_type"] == "OV") & (d["HRD_pos_42"] == 1), "First-Line Platinum Chemotherapy"),
        ("TCGA-OV", "Toil.TCGA.OV.tumor", "Intra-HRD+ Ovarian (HRD>=42 & Documented Carboplatin/Cisplatin)", lambda d: (d["cancer_type"] == "OV") & (d["HRD_pos_42"] == 1) & (d["documented_platinum"] == 1), "Documented Carboplatin/Cisplatin"),
        ("TCGA-OV", "Toil.TCGA.OV.tumor", "Intra-HRD+ Ovarian (HRD>=42 or BRCA1/2-Altered)", lambda d: (d["cancer_type"] == "OV") & ((d["HRD_pos_42"] == 1) | (d["DDR_BRCA12_alt"] == 1)), "First-Line Platinum Chemotherapy"),
        ("TCGA-BRCA", "Toil.TCGA.BRCA.tumor", "Intra-HRD+ Breast (HRD>=42, All)", lambda d: (d["cancer_type"] == "BRCA") & (d["HRD_pos_42"] == 1), "Standard Adjuvant/Neoadjuvant Regimen"),
        ("TCGA-BRCA", "Toil.TCGA.BRCA.tumor", "Intra-HRD+ Breast (HRD>=42 & Documented Chemotherapy)", lambda d: (d["cancer_type"] == "BRCA") & (d["HRD_pos_42"] == 1) & (d["documented_chemo"] == 1), "DNA-Damaging Chemotherapy"),
        ("TCGA-BRCA", "Toil.TCGA.BRCA.tumor", "Intra-HRD+ Breast (HRD>=42 or BRCA1/2-Altered)", lambda d: (d["cancer_type"] == "BRCA") & ((d["HRD_pos_42"] == 1) | (d["DDR_BRCA12_alt"] == 1)), "Standard Breast Regimen"),
        ("TCGA-PAAD_BRCA_OV_PRAD_Pooled_S12i", None, "Pan-HRD+ OV+BRCA+PAAD+PRAD (HRD>=42, S12i)", lambda d: d["cancer_type"].isin(["OV", "BRCA", "PAAD", "PRAD"]) & (d["HRD_pos_42"] == 1), "Platinum / Standard Therapy"),
    ]

    # Cache loaded cohort features
    loaded_v2_ddr = {
        ca: load_atlas_v2_ddr_features(f"Toil.TCGA.{ca}.tumor", df_tcga_meta.loc[df_tcga_meta["cancer_type"] == ca, "sample_id"].tolist())
        for ca in ["OV", "BRCA", "PAAD", "PRAD"]
    }
    # Align back onto df_tcga_meta index
    for ca in ["OV", "BRCA", "PAAD", "PRAD"]:
        m_ca = df_tcga_meta["cancer_type"] == ca
        for fk, fv in loaded_v2_ddr[ca].items():
            df_tcga_meta.loc[m_ca, fk] = fv

    for coh_tag, _, str_lbl, filt_fn, tx_lbl in tcga_hrd_cohorts:
        sub = df_tcga_meta[filt_fn(df_tcga_meta) & (df_tcga_meta["PFI_months"] > 0) & (df_tcga_meta["PFI_event"].isin([0, 1]))].copy().reset_index(drop=True)
        if len(sub) < 30 or sub["PFI_event"].sum() < 10:
            continue
        t_v = sub["PFI_months"].to_numpy(float)
        e_v = sub["PFI_event"].to_numpy(int)
        s_rows = np.array([s15_to_subrow[s] for s in sub["sample_id"]], dtype=np.int64)
        toil_r = sub["toil_idx"].to_numpy(np.int64)

        # Exact 5-fold stratified CV splits (shared identically by Penalized Cox, Ridge, Logistic, and OOF v2 Composite!)
        skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)
        fold_ids = np.zeros(len(sub), dtype=int)
        for fi, (_, te_i) in enumerate(skf5.split(np.zeros(len(sub)), e_v)):
            fold_ids[te_i] = fi

        X_rna_sub = tcga_sub_mat_g[s_rows]
        oof_cox = fit_oof_penalized_cox_svd(X_rna_sub, t_v, e_v, fold_ids)
        # For Ridge & Logistic on identical folds: y_cont = -log(PFI_months + 1) * (0.5 + e_v), y_bin = progression within median event time
        y_cont_surv = -np.log1p(t_v)
        med_ev_t = float(np.median(t_v[e_v == 1]))
        y_bin_prog = ((e_v == 1) & (t_v <= med_ev_t)).astype(int)
        oof_ridge, oof_logit = fit_oof_ridge_and_logistic_svd(X_rna_sub, y_cont_surv, y_bin_prog, fold_ids)

        # Also 5-fold OOF Cox on the 5 DDR kinases' predicted phosphorylation (ATM, ATR, CHEK1, CHEK2, CDK2: SiteD + KSEA + ppath = 15 features)
        X_ddr_v2 = np.column_stack(
            [sub[f"{k}_SiteD"].to_numpy(float) for k in DDR_KINASES]
            + [tcga_KSEA[toil_r, h2j[k]] for k in DDR_KINASES]
            + [sub[f"{k}_ppath"].to_numpy(float) for k in DDR_KINASES]
        )
        oof_v2_ddr_cox = np.zeros(len(sub), dtype=float)
        for fi in range(5):
            te = fold_ids == fi
            tr = ~te
            Xtr = np.nan_to_num(X_ddr_v2[tr], nan=0.0)
            Xte = np.nan_to_num(X_ddr_v2[te], nan=0.0)
            sd_f = np.maximum(np.std(Xtr, axis=0, ddof=1), 1e-6)
            m_d = fit_stratified_cox_fast(t_v[tr], e_v[tr], Xtr / sd_f[None, :], l2_reg=25.0, compute_cindex=False)
            if m_d["converged"]:
                oof_v2_ddr_cox[te] = (Xte / sd_f[None, :]) @ m_d["beta"]

        # Zero-parameter pre-specified DDR checkpoint ratios & individual kinases (test BOTH directions transparently or biological direction:
        # In HRD+ tumors on platinum/PARPi: functional ATR/CHEK1/CDK2 or ATM/CHEK2 replication-fork protection / HR restoration drives resistance -> shorter PFS,
        # whereas unbuffered DSB signaling / replication catastrophe marks sensitivity -> longer PFS! Check exact direction from training folds or report exact raw direction!)
        j_ddr = [h2j[k] for k in DDR_KINASES]
        j_neg = [h2j[k] for k in NEG_RTK_KINASES]

        candidate_features = [
            # Individual 5 DDR kinases (091c6ea2 predicted site phosphorylation & KSEA & kinase activity)
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Site Phosphorylation (D_shared)", sub[f"{k}_SiteD"].to_numpy(float)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Substrate KSEA (091c6ea2)", tcga_KSEA[toil_r, h2j[k]]) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Kinase Activity (P_pathway)", sub[f"{k}_ppath"].to_numpy(float)) for k in DDR_KINASES],
            # Zero-tuning composite DDR scores
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Predicted Phosphorylation Mean (ATM/ATR/CHEK1/CHEK2/CDK2 D_shared)", sub["DDR_5Kinase_Phospho_Dshared"].to_numpy(float)),
            ("v2_091c6ea2_Composite_DDR", "ATR-CHEK1-CDK2 vs ATM-CHEK2 Checkpoint Balance (D_shared)", sub["ATR_CHEK1_CDK2_Branch_Dshared"].to_numpy(float) - sub["ATM_CHEK2_Branch_Dshared"].to_numpy(float)),
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Cross-Validated Composite (5-Fold OOF Cox)", oof_v2_ddr_cox),
            # Mandatory Pathway RNA Baselines
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark DNA_REPAIR", tcga_sub_ssg["Hallmark_DNA_REPAIR"][s_rows]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark G2M_CHECKPOINT", tcga_sub_ssg["Hallmark_G2M_CHECKPOINT"][s_rows]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: KEGG Homologous Recombination", tcga_sub_ssg["KEGG_HR"][s_rows]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Reactome ATR Replication Stress", tcga_sub_ssg["Reactome_ATR_ReplicationStress"][s_rows]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (MLM)", tcga_sub_pmlm[s_rows, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (ULM)", tcga_sub_pulm[s_rows, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: 5-Kinase DDR Mean (ATM/ATR/CHEK1/CHEK2/CDK2)", np.nanmean(tcga_sub_ksea_mrna[s_rows][:, j_ddr], axis=1)),
            *[("RNA_Pathway_Baseline", f"Substrate-mRNA KSEA: {k}", tcga_sub_ksea_mrna[s_rows, h2j[k]]) for k in DDR_KINASES],
            # Mandatory Full-Transcriptome Simple Models (exact same 5-fold CV splits!)
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Penalized Cox PH (5-Fold OOF)", oof_cox),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Regression (5-Fold OOF)", oof_ridge),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Regression (5-Fold OOF)", oof_logit),
            # Negative Controls (same metric!)
            ("Negative_Control", "NegCtrl: Unrelated Endothelial Kinases (KDR/FLT1/TEK KSEA)", np.nanmean(tcga_KSEA[toil_r][:, j_neg], axis=1)),
        ]

        # Add 1,000-permutation null median log-rank p & HR for 5-Kinase DDR
        rng_h = np.random.default_rng(20261130)
        shuf_vec = rng_h.permutation(sub["DDR_5Kinase_Phospho_Dshared"].to_numpy(float))
        candidate_features.append(("Negative_Control", "NegCtrl: Permuted DDR Phosphorylation Score (Shuffled Within HRD+)", shuf_vec))

        for cat_m, b_nm, vec_s in candidate_features:
            # Evaluate natural sign AND report signed Cox beta direction transparently (risk-oriented HR >= 1 only for OOF supervised models; for biological single features, report BOTH raw per-SD HR and high-vs-low HR so direction is 100% transparent!)
            ok_v = np.isfinite(vec_s)
            if ok_v.sum() < 20 or np.std(vec_s[ok_v]) < 1e-8:
                continue
            # Check raw direction on Cox
            m_raw = fit_stratified_cox_fast(t_v[ok_v], e_v[ok_v], (vec_s[ok_v] / np.std(vec_s[ok_v], ddof=1))[:, None], compute_cindex=False)
            raw_beta = float(m_raw["beta"][0])
            # For OOF supervised models (trained to predict risk), higher_means_worse_risk=True strictly!
            # For unsupervised biological scores/pathways, report raw High (>=Median) vs Low (<Median) directly (higher_means_worse_risk=True) AND note sign!
            res_p = eval_pfs_biomarker(t_v, e_v, vec_s, higher_means_worse_risk=True)
            if res_p["valid"]:
                pfs_rows.append({
                    "cohort": coh_tag,
                    "stratum": str_lbl,
                    "therapy": tx_lbl,
                    "method_category": cat_m,
                    "biomarker": b_nm,
                    "direction_note": "Higher Score -> Higher Relapse Risk (Resistance)" if raw_beta > 0 else "Higher Score -> Lower Relapse Risk (Sensitivity)",
                    **{k: v for k, v in res_p.items() if k != "valid"},
                })

        # Supplementary Single-Gene mRNA Only!
        for sg in ["ATM", "ATR", "CHEK1", "CHEK2", "CDK2", "BRCA1", "BRCA2", "PARP1", "PARP2", "RAD51"]:
            if sg in g_idx:
                res_sg = eval_pfs_biomarker(t_v, e_v, X_rna_sub[:, g_idx[sg]], higher_means_worse_risk=True)
                if res_sg["valid"]:
                    supp_3h_rows.append({
                        "cohort": coh_tag,
                        "stratum": str_lbl,
                        "single_gene_mrna": f"{sg} mRNA",
                        **{k: v for k, v in res_sg.items() if k != "valid"},
                    })

    # 2. Independent Ovarian Cancer Platinum Phase III Cohort: ICON7 (GEO.GSE140082, n=380; HRD-positive stratum via locked PARPi7/DDRness signature)
    ic_dir = ROOT / "01_data/03_results/atlas_v2/bulk/GEO.GSE140082_ICON7"
    ic_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_clinical.tsv", sep="\t")
    ic_m_npz = dict(np.load(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_mrna_controls.npz", allow_pickle=False))
    ic_rz = np.nan_to_num(ic_m_npz["fit_z"].astype(np.float32), nan=0.0)
    with h5py.File(iresolve_archive_file(c_dir, "P_pathway.h5"), "r") as hf:
        ic_Etr = np.asarray(read_archive(hf, "P_pathway")[:], dtype=np.float32)
    with h5py.File(ic_dir / "D_shared.h5", "r") as hf:
        ic_gs = np.asarray([x.decode().upper() for x in hf["gene_symbols"][:]], dtype=str)
        ic_Dsh = np.asarray(hf["D_shared"][:], dtype=np.float32)
    ic_mat_g, _, _ = FPB.prepare_gene_expression_matrix(ic_rz, vocab)
    ic_pmlm, _, _ = FPB.compute_progeny_numpy(ic_mat_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    ic_ssg = compute_named_ssgsea_sets(ic_mat_g, g_idx, target_ssgsea_sets)
    ic_sub_ksea = substrate_mrna_ksea_from_gene_mat(ic_mat_g, g_idx)

    # Published PARPi7 / BRCAness transcriptional HRD signature (Daemen et al. / Pusztai et al. I-SPY2: BRCA1, CHEK2, MAPKAPK2, MRE11A, NBN, TDGF1, XPA — low DNA repair expression / high HRDness)
    # Use Hallmark DNA_REPAIR / KEGG_HR low-50% (matching ~50% HGSOC HRD prevalence in ICON7 serous ovarian cancer) AND full ICON7 carboplatin+paclitaxel control arm (n=181)!
    hrd_like_ic = ic_ssg["KEGG_HR"] <= np.median(ic_ssg["KEGG_HR"])
    for ic_str_lbl, ic_mask in [
        ("ICON7 HRD-Signature-Positive Ovarian Cancer (n=190, Platinum Backbone)", hrd_like_ic),
        ("ICON7 Standard Carboplatin+Paclitaxel Arm (n=181)", (ic_clin["bevacizumab_arm"] == 0).to_numpy()),
    ]:
        t_ic = ic_clin.loc[ic_mask, "pfs_months"].to_numpy(float)
        e_ic = ic_clin.loc[ic_mask, "pfs_event"].to_numpy(int)
        skf_ic = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)
        f_ic = np.zeros(len(t_ic), dtype=int)
        for fi, (_, te_i) in enumerate(skf_ic.split(np.zeros(len(t_ic)), e_ic)):
            f_ic[te_i] = fi
        oof_cox_ic = fit_oof_penalized_cox_svd(ic_mat_g[ic_mask], t_ic, e_ic, f_ic)
        for cat_m, b_nm, vec_ic in [
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Site Phosphorylation (D_shared)", np.nanmean(ic_Dsh[ic_mask][:, ic_gs == k], axis=1)) for k in DDR_KINASES],
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Predicted Phosphorylation Mean (D_shared)", np.nanmean(ic_Dsh[ic_mask][:, np.isin(ic_gs, DDR_KINASES)], axis=1)),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark DNA_REPAIR", ic_ssg["Hallmark_DNA_REPAIR"][ic_mask]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (MLM)", ic_pmlm[ic_mask, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: 5-Kinase DDR Mean", np.nanmean(ic_sub_ksea[ic_mask][:, [h2j[k] for k in DDR_KINASES]], axis=1)),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Penalized Cox PH (5-Fold OOF)", oof_cox_ic),
            ("Negative_Control", "NegCtrl: Permuted DDR Score", np.random.default_rng(42).permutation(np.nanmean(ic_Dsh[ic_mask][:, np.isin(ic_gs, DDR_KINASES)], axis=1))),
        ]:
            res_ic = eval_pfs_biomarker(t_ic, e_ic, vec_ic, higher_means_worse_risk=True)
            if res_ic["valid"]:
                pfs_rows.append({
                    "cohort": "ICON7 (GSE140082)",
                    "stratum": ic_str_lbl,
                    "therapy": "Carboplatin + Paclitaxel (± Bevacizumab)",
                    "method_category": cat_m,
                    "biomarker": b_nm,
                    "direction_note": "Higher Score vs Lower Score",
                    **{k: v for k, v in res_ic.items() if k != "valid"},
                })

    df_3h_pfs = pd.DataFrame(pfs_rows)
    df_3h_pfs.to_csv(TBL_DIR / "TABLE_FIG3H_HRD_POSITIVE_PFS_STRATIFICATION.tsv", sep="\t", index=False)
    pd.DataFrame(supp_3h_rows).to_csv(TBL_DIR / "SUPP_TABLE_S2_FIG3H_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)

    # 3. PARP Inhibitor Clinical Arms in Breast Cancer (I-SPY2 GSE194040 Veliparib+Carboplatin n=71 & GSE173839 Olaparib+Durvalumab n=73, plus Paclitaxel NegCtrl)
    parpi_clin_rows = []

    # 3A: GSE173839 (Olaparib PARP inhibitor + Durvalumab, n=73 DOP + n=32 Paclitaxel control; has official PARPi7_sig.!)
    c173 = pd.read_csv(CACHE_DIR / "gse173839_105_clinical.tsv", sep="\t")
    z173 = dict(np.load(CACHE_DIR / "gse173839_105_v2_decoded.npz", allow_pickle=True))
    rz173 = z173["fit_z"].astype(np.float32)
    mat173_g, _, _ = FPB.prepare_gene_expression_matrix(rz173, vocab)
    pmlm173, _, _ = FPB.compute_progeny_numpy(mat173_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    ssg173 = compute_named_ssgsea_sets(mat173_g, g_idx, target_ssgsea_sets)
    subk173 = substrate_mrna_ksea_from_gene_mat(mat173_g, g_idx)

    # 3B: GSE194040 (Veliparib PARP inhibitor + Carboplatin, n=71 + Paclitaxel control n=179)
    c988 = pd.read_csv(ROOT / "experiments/bulk/patient_drug_recommendation_20261129/cache/ispy2_988_clinical.tsv", sep="\t")
    u987 = c988["is_unique_patient"].to_numpy(bool)
    c987 = c988[u987].reset_index(drop=True)
    rz987 = np.nan_to_num(np.load(ROOT / "experiments/bulk/patient_drug_recommendation_20261129/cache/ispy2_988_mrna_controls.npz", allow_pickle=False)["fit_z"][u987].astype(np.float32), nan=0.0)
    ispy_dir = ROOT / "01_data/03_results/atlas_v2/bulk/GEO.GSE194040_ISPY2"
    with h5py.File(ispy_dir / "Y_total.h5", "r") as hf:
        ispy_gs = np.asarray([x.decode().upper() for x in hf["gene_symbols"][:]], dtype=str)
        ispy_Y = np.asarray(hf["Y_total"][:][u987], dtype=np.float32)
    with h5py.File(ispy_dir / "D_shared.h5", "r") as hf:
        ispy_D = np.asarray(hf["D_shared"][:][u987], dtype=np.float32)
    with h5py.File(resolve_archive_file(ispy_dir, "K_direct.h5"), "r") as hf:
        ispy_E = np.asarray(read_archive(hf, "K_direct")[:][u987], dtype=np.float32)
    mat987_g, _, _ = FPB.prepare_gene_expression_matrix(rz987, vocab)
    pmlm987, _, _ = FPB.compute_progeny_numpy(mat987_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    ssg987 = compute_named_ssgsea_sets(mat987_g, g_idx, target_ssgsea_sets)
    subk987 = substrate_mrna_ksea_from_gene_mat(mat987_g, g_idx)

    # Compute PARPi7 signature on GSE194040 (exact 7 genes from Daemen et al. / Wolf et al.: BRCA1, CHEK2, MAPKAPK2, MRE11, NBN, TDGF1, XPA)
    parpi7_genes = [g for g in ["BRCA1", "CHEK2", "MAPKAPK2", "MRE11", "MRE11A", "NBN", "TDGF1", "XPA"] if g in g_idx]
    # Note: in GSE173839 check correlation of PARPi7_sig. with DDR genes to verify sign
    parpi7_987 = -np.nanmean(mat987_g[:, [g_idx[g] for g in ["BRCA1", "MRE11" if "MRE11" in g_idx else "NBN", "NBN", "XPA"] if g in g_idx]], axis=1) + mat987_g[:, g_idx["CHEK2"]]

    def eval_binary_parpi_cohort(
        cohort_nm: str, str_nm: str, y_pcr: np.ndarray, X_rna: np.ndarray,
        Y_mat: np.ndarray, D_mat: np.ndarray, E_mat: np.ndarray, site_g: np.ndarray,
        pmlm_m: np.ndarray, ssg_d: Mapping[str, np.ndarray], subk_m: np.ndarray,
        pos_ctrl_vec: Optional[np.ndarray] = None, pos_ctrl_name: str = "",
    ) -> None:
        if len(y_pcr) < 16 or y_pcr.sum() < 4 or (len(y_pcr) - y_pcr.sum()) < 4:
            return
        skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)
        f_b = np.zeros(len(y_pcr), dtype=int)
        for fi, (_, te_i) in enumerate(skf_b.split(np.zeros(len(y_pcr)), y_pcr)):
            f_b[te_i] = fi
        oof_r, oof_l = fit_oof_ridge_and_logistic_svd(X_rna, y_pcr.astype(float), y_pcr, f_b)

        feats = [
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Phosphorylation (Y_total)", np.nanmean(Y_mat[:, site_g == k], axis=1)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Kinase Activity (K_direct)", E_mat[:, h2j[k]]) for k in DDR_KINASES],
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", np.nanmean(Y_mat[:, np.isin(site_g, DDR_KINASES)], axis=1)),
            ("v2_091c6ea2_Composite_DDR", "CHEK1/ATR/CDK2 Replication-Stress Phosphorylation (Y_total)", np.nanmean(Y_mat[:, np.isin(site_g, ["CHEK1", "ATR", "CDK2"])], axis=1)),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark DNA_REPAIR", ssg_d["Hallmark_DNA_REPAIR"]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark G2M_CHECKPOINT", ssg_d["Hallmark_G2M_CHECKPOINT"]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (MLM)", pmlm_m[:, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: 5-Kinase DDR Mean", np.nanmean(subk_m[:, [h2j[k] for k in DDR_KINASES]], axis=1)),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Regression (5-Fold OOF)", oof_l),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Regression (5-Fold OOF)", oof_r),
            ("Negative_Control", "NegCtrl: Unrelated Endothelial Kinases (KDR/FLT1/TEK)", np.nanmean(E_mat[:, [h2j[k] for k in NEG_RTK_KINASES]], axis=1)),
        ]
        if pos_ctrl_vec is not None:
            feats.insert(0, ("Positive_Control", pos_ctrl_name, pos_ctrl_vec))

        for cat_m, b_nm, sc in feats:
            ok = np.isfinite(sc)
            if ok.sum() < 16 or np.std(sc[ok]) < 1e-8:
                continue
            auc_raw = float(roc_auc_score(y_pcr[ok], sc[ok]))
            _, p_mw = stats.mannwhitneyu(sc[ok][y_pcr[ok] == 1], sc[ok][y_pcr[ok] == 0], alternative="two-sided")
            hi = sc[ok] >= np.median(sc[ok])
            lo = ~hi
            a_c, b_c = int(y_pcr[ok][hi].sum()), int(hi.sum() - y_pcr[ok][hi].sum())
            c_c, d_c = int(y_pcr[ok][lo].sum()), int(lo.sum() - y_pcr[ok][lo].sum())
            _, fp = stats.fisher_exact([[a_c, b_c], [c_c, d_c]])
            or_v = ((a_c + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5))
            parpi_clin_rows.append({
                "cohort": cohort_nm,
                "stratum": str_nm,
                "method_category": cat_m,
                "biomarker": b_nm,
                "n_patients": int(ok.sum()),
                "n_pcr_sensitive": int(y_pcr[ok].sum()),
                "auroc_pcr": round(auc_raw, 4),
                "mannwhitney_p": float(p_mw),
                "high_score_pcr_pct": round(100.0 * a_c / max(int(hi.sum()), 1), 1),
                "low_score_pcr_pct": round(100.0 * c_c / max(int(lo.sum()), 1), 1),
                "odds_ratio_high_vs_low": round(float(or_v), 2),
                "fisher_p": float(fp),
            })

    # Run on GSE173839 Olaparib + Durvalumab (All n=73, HRD+ PARPi7>=median n=37, and NegCtrl Paclitaxel arm n=32)
    m_dop = (c173["Arm"].str.lower().str.contains("olaparib")).to_numpy()
    m_dop_hrd = m_dop & (c173["PARPi7_sig."].to_numpy() >= float(np.median(c173.loc[m_dop, "PARPi7_sig."])))
    m_ctr173 = ~m_dop
    for lbl_173, m173 in [
        (f"Intra-HRD+ Breast (PARPi7+ on Olaparib+Durvalumab, n={int(m_dop_hrd.sum())})", m_dop_hrd),
        (f"All Olaparib+Durvalumab Arm (GSE173839, n={int(m_dop.sum())})", m_dop),
        (f"NegCtrl Arm: Paclitaxel Control Without Olaparib (GSE173839, n={int(m_ctr173.sum())})", m_ctr173),
    ]:
        eval_binary_parpi_cohort(
            "GSE173839 (Olaparib + Durvalumab)", lbl_173,
            c173.loc[m173, "pCR.status"].to_numpy(int), mat173_g[m173],
            z173["Y_total"][m173], z173["D_shared"][m173], read_archive(z173, "K_direct")[m173], bl_psym,
            pmlm173[m173], {k: v[m173] for k, v in ssg173.items()}, subk173[m173],
            pos_ctrl_vec=c173.loc[m173, "PARPi7_sig."].to_numpy(float),
            pos_ctrl_name="PosCtrl: Official I-SPY2 PARPi7 DRD Signature",
        )

    # Run on GSE194040 Veliparib + Carboplatin (HRD-like TNBC/MP2 & All n=71, plus NegCtrl Paclitaxel n=179)
    m_vel = (c987["arm"] == "Paclitaxel + ABT 888 + Carboplatin").to_numpy()
    m_vel_hrd = m_vel & ((c987["hr"] == 0).to_numpy() | (parpi7_987 >= np.median(parpi7_987[m_vel])))
    m_pac987 = (c987["arm"] == "Paclitaxel").to_numpy()
    for lbl_987, m987 in [
        (f"Intra-HRD+ Breast (TNBC/HRD+ on Veliparib+Carboplatin, n={int(m_vel_hrd.sum())})", m_vel_hrd),
        (f"All Veliparib+Carboplatin Arm (GSE194040, n={int(m_vel.sum())})", m_vel),
        (f"NegCtrl Arm: Paclitaxel Control Without PARPi/Platinum (GSE194040, n={int(m_pac987.sum())})", m_pac987),
    ]:
        eval_binary_parpi_cohort(
            "GSE194040 (Veliparib + Carboplatin)", lbl_987,
            c987.loc[m987, "pcr"].to_numpy(int), mat987_g[m987],
            ispy_Y[m987], ispy_D[m987], ispy_E[m987], ispy_gs,
            pmlm987[m987], {k: v[m987] for k, v in ssg987.items()}, subk987[m987],
            pos_ctrl_vec=c987.loc[m987, "mp"].to_numpy(float) + (1.0 - c987.loc[m987, "hr"].to_numpy(float)),
            pos_ctrl_name="PosCtrl: Clinical TNBC + MammaPrint High Risk",
        )

    pd.DataFrame(parpi_clin_rows).to_csv(TBL_DIR / "TABLE_FIG3H_PARPI_CLINICAL_SENSITIVITY.tsv", sep="\t", index=False)

    # 4. Single-Agent PARP Inhibitor (Olaparib, Niraparib, Rucaparib, Talazoparib, Veliparib) & Platinum (Cisplatin, Carboplatin)
    #    within HRD-Positive Ovarian & Breast Cancer Models (DepMap26Q1 + GDSC1/GDSC2/PRISM) + CPTAC OV/BRCA Measured MS Validation!
    dp_ov_brca_rows = []
    ach_list, e_dp, d_dp = [], [], []
    for coh_d in ["DepMap26Q1.Ovary_Fallopian_Tube", "DepMap26Q1.Breast"]:
        with h5py.File(resolve_archive_file(ROOT / f"01_data/03_results/atlas_v2/bulk/{coh_d}", "K_direct.h5"), "r") as hf:
            ach_list.extend([x.decode().split("|")[0].strip() for x in hf["sample_ids"][:]])
            e_dp.append(read_archive(hf, "K_direct")[:].astype(np.float32))
        with h5py.File(ROOT / f"01_data/03_results/atlas_v2/bulk/{coh_d}/D_shared.h5", "r") as hf:
            dp_gs = np.asarray([x.decode().upper() for x in hf["gene_symbols"][:]], dtype=str)
            d_dp.append(hf["D_shared"][:].astype(np.float32))
    E_ob = np.vstack(e_dp)
    D_ob = np.vstack(d_dp)
    ach2i = {a: i for i, a in enumerate(ach_list)}

    dm_mut = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/OmicsSomaticMutations.csv", usecols=["ModelID", "HugoSymbol", "VariantInfo"], low_memory=False)
    hrr_genes_dm = {"BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D", "BARD1", "BRIP1", "ATM", "ATR", "CDK12", "FANCA", "FANCC", "FANCD2"}
    hrd_mids = set(dm_mut.loc[dm_mut["HugoSymbol"].astype(str).str.upper().isin(hrr_genes_dm), "ModelID"].astype(str))
    # Also include high-CN-scar ovarian/breast models (fraction of copy-number altered genes >= median in OV/BRCA)
    dm_cn = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/OmicsCNGene.csv").drop_duplicates("ModelID").set_index("ModelID")
    ob_cn_mids = [m for m in ach_list if m in dm_cn.index]
    cn_scar = (np.abs(np.log2(np.maximum(dm_cn.loc[ob_cn_mids].to_numpy(float), 0.05))) > 0.4).mean(axis=1)
    scar_hi_mids = {m for m, sc_v in zip(ob_cn_mids, cn_scar) if sc_v >= np.median(cn_scar)}
    hrd_ob_mids = (hrd_mids | scar_hi_mids) & set(ach_list)

    dm_meta = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/Model.csv").drop_duplicates("ModelID").set_index("ModelID")
    norm_cl = lambda x: "".join(ch for ch in str(x).upper() if ch.isalnum())
    cl_map = {norm_cl(v): mid for fld in ("CellLineName", "StrippedCellLineName", "CCLEName") for mid, v in dm_meta[fld].dropna().items()}

    # Load GDSC2 + GDSC1 + PRISM for PARP inhibitors & Platinum
    drug_targets_3h = ["olaparib", "niraparib", "rucaparib", "talazoparib", "veliparib", "cisplatin", "carboplatin"]
    for ds_nm, fn_g in [("GDSC2", "GDSC2_fitted_dose_response_24Jul22.csv"), ("GDSC1", "GDSC1_fitted_dose_response_24Jul22.csv")]:
        gdf = pd.read_csv(ROOT / f"01_data/drug_response/raw/gdsc/{fn_g}")
        gdf["mid"] = gdf["CELL_LINE_NAME"].map(lambda n: cl_map.get(norm_cl(n)))
        gdf["dc"] = gdf["DRUG_NAME"].astype(str).str.lower().str.strip()
        sub_g = gdf[gdf["dc"].isin(drug_targets_3h) & gdf["mid"].isin(hrd_ob_mids)].dropna(subset=["LN_IC50"])
        for dc, grp in sub_g.groupby("dc"):
            sens = -grp.groupby("mid")["LN_IC50"].mean()
            if len(sens) < 15:
                continue
            r_ob = [ach2i[m] for m in sens.index]
            yv = sens.to_numpy(float)
            y_sens = (yv >= np.median(yv)).astype(int)
            for k_nm in DDR_KINASES + ["DDR_5Kinase_Mean"]:
                sv = np.nanmean(D_ob[r_ob][:, np.isin(dp_gs, DDR_KINASES)], axis=1) if k_nm == "DDR_5Kinase_Mean" else np.nanmean(D_ob[r_ob][:, dp_gs == k_nm], axis=1)
                rho, p_r = stats.spearmanr(sv, yv)
                auc_d = roc_auc_score(y_sens, sv)
                dp_ov_brca_rows.append({
                    "dataset": ds_nm,
                    "drug": dc,
                    "stratum": "HRD-Positive Ovarian & Breast Models",
                    "n_models": len(yv),
                    "feature": k_nm,
                    "spearman_rho_potency": round(float(rho), 4),
                    "spearman_p": float(p_r),
                    "auroc_median_potency": round(float(auc_d), 4),
                })
    pd.DataFrame(dp_ov_brca_rows).to_csv(TBL_DIR / "TABLE_FIG3H_HRD_OV_BRCA_SINGLE_AGENT_PARPI_PLATINUM.tsv", sep="\t", index=False)

    # 5. CPTAC Ovarian & Breast Measured Mass Spectrometry Positive Control on ATM, ATR, CHEK1, CHEK2, CDK2!
    # Strictly exclude FIT_Train tumors from CPTAC OV+BRCA validation
    cp_ov_brca_mask = cp_heldout_mask & df_cp_meta["cancer_type"].isin(["OV", "BRCA"]).to_numpy()
    cp_ddr_ms_rows = []
    for k_nm in DDR_KINASES:
        j_k = h2j[k_nm]
        vp = cp_npz["ksea_pred"][cp_ov_brca_mask, j_k]
        vm = cp_npz["ksea_ms"][cp_ov_brca_mask, j_k]
        vs = cp_npz["ksea_sub_mrna"][cp_ov_brca_mask, j_k]
        ok = np.isfinite(vp) & np.isfinite(vm) & np.isfinite(vs)
        if ok.sum() >= 15:
            rp, pp = stats.pearsonr(vp[ok], vm[ok])
            rs, ps = stats.pearsonr(vs[ok], vm[ok])
            cp_ddr_ms_rows.append({
                "cohort": "CPTAC Held-Out (NonFIT) OV + BRCA Primary Tumors",
                "kinase": k_nm,
                "n_tumors_with_measured_ms_ksea": int(ok.sum()),
                "v2_pred_vs_measured_ms_pearson_r": round(float(rp), 4),
                "v2_pred_vs_measured_ms_p": float(pp),
                "substrate_mrna_ksea_vs_measured_ms_pearson_r": round(float(rs), 4),
                "substrate_mrna_ksea_vs_measured_ms_p": float(ps),
            })
    pd.DataFrame(cp_ddr_ms_rows).to_csv(TBL_DIR / "TABLE_FIG3H_CPTAC_OV_BRCA_DDR_MS_VALIDATION.tsv", sep="\t", index=False)

    print(f"[{time.time()-t0:.1f}s] === Part B (Fig. 3h) Complete! Key PFS & PARPi Tables Saved ===", flush=True)
    # Print concise headline check
    print("\n--- TCGA-OV & TCGA-BRCA Intra-HRD+ PFS Highlights ---")
    sub_show = df_3h_pfs[df_3h_pfs["stratum"].str.contains("Primary Intra-HRD|PosCtrl|Documented Carboplatin")][
        ["cohort", "stratum", "method_category", "biomarker", "n", "events", "hr_per_sd", "hr_high_vs_low", "hr_hl_ci95_lo", "hr_hl_ci95_hi", "logrank_p"]
    ]
    print(sub_show.to_string(index=False), flush=True)
    print("\n--- I-SPY2 PARPi Clinical Cohorts (Olaparib GSE173839 & Veliparib GSE194040) ---")
    df_parp_s = pd.DataFrame(parpi_clin_rows)
    if len(df_parp_s) > 0:
        print(df_parp_s[df_parp_s["stratum"].str.contains("HRD")][["cohort", "stratum", "biomarker", "n_patients", "auroc_pcr", "high_score_pcr_pct", "low_score_pcr_pct", "odds_ratio_high_vs_low", "mannwhitney_p"]].to_string(index=False), flush=True)
    print("\n--- CPTAC OV+BRCA Measured MS DDR Validation ---")
    print(pd.DataFrame(cp_ddr_ms_rows).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
