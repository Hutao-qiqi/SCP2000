#!/usr/bin/env python3
"""Perform random-effects DerSimonian-Laird meta-analysis and generate forest plots evaluating FGFR1 and FRS2 bypass resistance to anti-VEGF therapy. Using uncentered predicted FRS2 phosphorylation across non-FGFR anti-VEGF clinical cohorts, TCGA tumors, FGFR-active regimens, and negative-control treatments, this script compares continuous Cox hazard ratios against transcriptomic, penalized-Cox, and VEGFR2 activity controls to test pathway-specific resistance."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file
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

import json
import math
import os
import sqlite3
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
from lifelines import CoxPHFitter, KaplanMeierFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = _scp2000_raw_cohorts_root()
ATLAS_V2 = ROOT / "01_data/03_results/atlas_v2/bulk"
EXP_DIR = ROOT / "experiments/bulk/fgfr1_bypass_20261130"
CACHE_DIR = EXP_DIR / "cache"
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", Path(__file__).resolve().parents[1] / "output"))
META_DIR = OUT_DIR / "meta"
TK_SUB_TSV = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv"

# Canonical drug classification unified identically across 02_step8, 03_step9, and 04_fgfr1:
# Pazopanib has potent FGFR1/FGFR3 activity (IC50 ~ 140/130 nM; FGFR1/KDR ratio 4.7x)
# and is classified consistently as FGFR-active (excluded from non-FGFR anti-VEGF TCGA cohorts).
TCGA_NON_FGFR_ANTIVEGF_RE = (
    "bevacizumab|avastin|sunitinib|sutent|sorafenib|nexavar|"
    "axitinib|inlyta|cabozantinib|regorafenib|stivarga|vandetanib"
)
TCGA_FGFR_ACTIVE_RE = (
    "lenvatinib|lenvima|nintedanib|pazopanib|votrient|"
    "erdafitinib|pemigatinib|infigratinib|ponatinib"
)
PAZOPANIB_DRUG_CLASS = "FGFR1/3-active multi-target TKI (excluded from non-FGFR anti-VEGF)"


# =============================================================================
# 1. Statistical Primitives: DerSimonian-Laird Meta-Analysis, Cox & Penalized Cox
# =============================================================================

def dersimonian_laird_meta(log_est: Sequence[float], se_est: Sequence[float]) -> Dict[str, Any]:
    y = np.asarray(log_est, dtype=np.float64)
    s = np.asarray(se_est, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 1e-8)
    y, s = y[ok], s[ok]
    k = int(len(y))
    if k == 0:
        return {"k": 0, "est_re": np.nan, "ci_lo_re": np.nan, "ci_hi_re": np.nan, "p_re": np.nan,
                "z_re": np.nan, "log_re": np.nan, "se_re": np.nan, "est_fe": np.nan, "p_fe": np.nan,
                "Q": np.nan, "Q_p": np.nan, "I2_pct": np.nan, "tau2": np.nan}
    if k == 1:
        yv, sv = float(y[0]), float(s[0])
        zv = yv / sv
        pv = float(2.0 * stats.norm.sf(abs(zv)))
        return {
            "k": 1,
            "log_re": yv, "se_re": sv,
            "est_re": float(math.exp(yv)),
            "ci_lo_re": float(math.exp(yv - 1.959964 * sv)),
            "ci_hi_re": float(math.exp(yv + 1.959964 * sv)),
            "z_re": zv, "p_re": pv,
            "est_fe": float(math.exp(yv)), "p_fe": pv,
            "Q": 0.0, "Q_p": 1.0, "I2_pct": 0.0, "tau2": 0.0,
        }

    w_fe = 1.0 / (s * s)
    sum_w = float(np.sum(w_fe))
    mu_fe = float(np.sum(w_fe * y) / sum_w)
    se_fe = math.sqrt(1.0 / sum_w)
    p_fe = float(2.0 * stats.norm.sf(abs(mu_fe / se_fe)))

    Q = float(np.sum(w_fe * (y - mu_fe) ** 2))
    df = k - 1
    Q_p = float(stats.chi2.sf(Q, df=df))
    c_denom = sum_w - float(np.sum(w_fe * w_fe)) / sum_w
    tau2 = max(0.0, (Q - df) / max(c_denom, 1e-12))
    I2 = max(0.0, 100.0 * (Q - df) / max(Q, 1e-12)) if Q > df else 0.0

    w_re = 1.0 / (s * s + tau2)
    sum_wre = float(np.sum(w_re))
    mu_re = float(np.sum(w_re * y) / sum_wre)
    se_re = math.sqrt(1.0 / sum_wre)
    z_re = mu_re / se_re
    p_re = float(2.0 * stats.norm.sf(abs(z_re)))
    return {
        "k": k,
        "log_re": mu_re,
        "se_re": se_re,
        "est_re": float(math.exp(mu_re)),
        "ci_lo_re": float(math.exp(mu_re - 1.959964 * se_re)),
        "ci_hi_re": float(math.exp(mu_re + 1.959964 * se_re)),
        "z_re": z_re,
        "p_re": p_re,
        "est_fe": float(math.exp(mu_fe)),
        "p_fe": p_fe,
        "Q": Q,
        "Q_p": Q_p,
        "I2_pct": I2,
        "tau2": tau2,
    }


def subgroup_interaction_p(meta_a: Dict[str, Any], meta_b: Dict[str, Any]) -> Tuple[float, float]:
    """Two-group random-effects interaction Z and two-sided P on pooled log(HR) difference."""
    ya, sa = meta_a.get("log_re", np.nan), meta_a.get("se_re", np.nan)
    yb, sb = meta_b.get("log_re", np.nan), meta_b.get("se_re", np.nan)
    if not (np.isfinite(ya) and np.isfinite(sa) and np.isfinite(yb) and np.isfinite(sb)):
        return np.nan, np.nan
    se_diff = math.sqrt(sa * sa + sb * sb)
    z_int = (ya - yb) / max(se_diff, 1e-12)
    return float(z_int), float(2.0 * stats.norm.sf(abs(z_int)))


def cox_continuous_and_median(time_v: np.ndarray, event_v: np.ndarray, score_v: np.ndarray) -> Dict[str, Any]:
    ok = np.isfinite(time_v) & np.isfinite(event_v) & np.isfinite(score_v) & (time_v > 0)
    t = np.asarray(time_v[ok], dtype=np.float64)
    e = np.asarray(event_v[ok], dtype=np.int32)
    x = np.asarray(score_v[ok], dtype=np.float64)
    n = int(len(t))
    ev = int(np.sum(e))
    if n < 10 or ev < 4 or np.std(x) < 1e-8:
        return {
            "n": n, "events": ev,
            "log_hr": np.nan, "se_log_hr": np.nan, "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan,
            "med_split_hr": np.nan, "med_split_ci_lo": np.nan, "med_split_ci_hi": np.nan, "med_split_p": np.nan,
            "med_surv_high": np.nan, "med_surv_low": np.nan,
        }

    xz = (x - np.mean(x)) / np.std(x, ddof=1)
    try:
        cph = CoxPHFitter(penalizer=0.0).fit(pd.DataFrame({"T": t, "E": e, "x": xz}), duration_col="T", event_col="E")
    except Exception:
        cph = CoxPHFitter(penalizer=0.02).fit(pd.DataFrame({"T": t, "E": e, "x": xz}), duration_col="T", event_col="E")
    b = float(cph.params_["x"])
    se = float(cph.standard_errors_["x"])
    pv = float(cph.summary.loc["x", "p"])

    med_cut = float(np.median(x))
    hi = (x >= med_cut).astype(np.float64)
    if 2 <= int(hi.sum()) <= n - 2:
        try:
            cph_m = CoxPHFitter(penalizer=0.0).fit(pd.DataFrame({"T": t, "E": e, "hi": hi}), duration_col="T", event_col="E")
        except Exception:
            cph_m = CoxPHFitter(penalizer=0.05).fit(pd.DataFrame({"T": t, "E": e, "hi": hi}), duration_col="T", event_col="E")
        bm = float(cph_m.params_["hi"])
        sem = float(cph_m.standard_errors_["hi"])
        pm = float(cph_m.summary.loc["hi", "p"])
        km_h = KaplanMeierFitter().fit(t[hi == 1], e[hi == 1])
        km_l = KaplanMeierFitter().fit(t[hi == 0], e[hi == 0])
        m_hi, m_lo = float(km_h.median_survival_time_), float(km_l.median_survival_time_)
    else:
        bm = sem = pm = m_hi = m_lo = np.nan

    return {
        "n": n,
        "events": ev,
        "log_hr": b,
        "se_log_hr": se,
        "hr": float(math.exp(b)),
        "ci_lo": float(math.exp(b - 1.959964 * se)),
        "ci_hi": float(math.exp(b + 1.959964 * se)),
        "p": pv,
        "med_split_hr": float(math.exp(bm)) if np.isfinite(bm) else np.nan,
        "med_split_ci_lo": float(math.exp(bm - 1.959964 * sem)) if np.isfinite(bm) else np.nan,
        "med_split_ci_hi": float(math.exp(bm + 1.959964 * sem)) if np.isfinite(bm) else np.nan,
        "med_split_p": pm,
        "med_surv_high": m_hi,
        "med_surv_low": m_lo,
    }


def fit_ridge_cox_breslow(X: np.ndarray, time_v: np.ndarray, event_v: np.ndarray, l2_alpha: float = 250.0, max_iter: int = 25) -> np.ndarray:
    """Fast exact L2-penalized Breslow Cox regression via SVD-space Newton steps (O(n * min(n,p)^2))."""
    order = np.argsort(-time_v, kind="mergesort")
    Xo = X[order]
    eo = event_v[order].astype(np.float64)
    U, s, Vt = np.linalg.svd(Xo, full_matrices=False)
    Z = U * s[None, :]  # [n, k], where Xo @ beta = Z @ gamma and ||beta||^2 = ||gamma||^2
    k = Z.shape[1]
    gamma = np.zeros(k, dtype=np.float64)

    for _ in range(max_iter):
        eta = np.clip(Z @ gamma, -15.0, 15.0)
        w = np.exp(eta)
        cum_w = np.cumsum(w)
        d_over_cw = np.where(eo > 0, eo / np.maximum(cum_w, 1e-12), 0.0)
        haz_wt = w * np.cumsum(d_over_cw[::-1])[::-1]
        grad = Z.T @ (eo - haz_wt) - l2_alpha * gamma
        # Diagonal + Fisher approximation: Z^T diag(haz_wt) Z + l2_alpha I
        H = (Z.T * haz_wt[None, :]) @ Z + l2_alpha * np.eye(k)
        step = np.linalg.solve(H, grad)
        gamma += step
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return Vt.T @ gamma


def cross_validated_transcriptome_cox(
    X_expr: np.ndarray,
    time_v: np.ndarray,
    event_v: np.ndarray,
    n_splits: int = 5,
    max_genes: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Out-of-fold 5-fold cross-validated L2-penalized Cox risk predictor on full transcriptome."""
    n = len(time_v)
    oof = np.full(n, np.nan, dtype=np.float64)
    ok = np.isfinite(time_v) & np.isfinite(event_v) & (time_v > 0)
    idx_ok = np.flatnonzero(ok)
    if len(idx_ok) < 15 or int(np.sum(event_v[idx_ok])) < 5:
        return oof

    X_sub = np.asarray(X_expr[idx_ok], dtype=np.float64)
    # Keep genes with <10% NaN across cohort
    valid_g = np.isnan(X_sub).mean(axis=0) < 0.10
    if valid_g.sum() < 20:
        return oof
    X_sub = X_sub[:, valid_g]
    col_med = np.nanmedian(X_sub, axis=0)
    inds = np.where(np.isnan(X_sub))
    if len(inds[0]) > 0:
        X_sub[inds] = np.take(col_med, inds[1])

    ev_ok = event_v[idx_ok].astype(int)
    k_folds = min(n_splits, max(2, int(ev_ok.sum()), int((1 - ev_ok).sum()) if (1 - ev_ok).sum() >= 2 else 3))
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=seed) if (ev_ok.sum() >= k_folds and (len(ev_ok) - ev_ok.sum()) >= k_folds) else None

    splits = list(skf.split(X_sub, ev_ok)) if skf is not None else [
        (np.setdiff1d(np.arange(len(idx_ok)), np.arange(i, len(idx_ok), k_folds)), np.arange(i, len(idx_ok), k_folds))
        for i in range(k_folds)
    ]

    oof_sub = np.zeros(len(idx_ok), dtype=np.float64)
    for tr_i, va_i in splits:
        X_tr, X_va = X_sub[tr_i], X_sub[va_i]
        sd_tr = np.std(X_tr, axis=0)
        keep_v = sd_tr > 1e-6
        if keep_v.sum() > max_genes:
            top_j = np.argsort(-sd_tr)[:max_genes]
            keep_mask = np.zeros(len(sd_tr), dtype=bool)
            keep_mask[top_j] = True
            keep_v = keep_mask
        mu_f = np.mean(X_tr[:, keep_v], axis=0)
        sd_f = np.maximum(np.std(X_tr[:, keep_v], axis=0), 1e-6)
        Z_tr = (X_tr[:, keep_v] - mu_f) / sd_f
        Z_va = (X_va[:, keep_v] - mu_f) / sd_f
        # Scale penalty proportionally to feature count so effective shrinkage is stable across gene panel sizes
        alpha_eff = max(25.0, 0.5 * Z_tr.shape[1])
        beta = fit_ridge_cox_breslow(Z_tr, time_v[idx_ok][tr_i], event_v[idx_ok][tr_i], l2_alpha=alpha_eff)
        oof_sub[va_i] = Z_va @ beta

    oof[idx_ok] = oof_sub
    return oof


def binary_nonresponse_or(non_resp: np.ndarray, score_v: np.ndarray) -> Dict[str, Any]:
    ok = np.isfinite(non_resp) & np.isfinite(score_v)
    y = non_resp[ok].astype(int)
    x = score_v[ok].astype(np.float64)
    n = int(len(y))
    n_nr = int(y.sum())
    if n < 10 or n_nr < 2 or (n - n_nr) < 2 or np.std(x) < 1e-8:
        return {"n": n, "n_nonresp": n_nr, "log_or": np.nan, "se_log_or": np.nan, "or": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "auroc": np.nan}
    xz = (x - np.mean(x)) / np.std(x, ddof=1)
    # Exact logistic regression via IRLS with tiny ridge guard for small-sample stability
    import statsmodels.api as sm
    try:
        X_sm = sm.add_constant(xz)
        res = sm.Logit(y, X_sm).fit(disp=False, maxiter=100)
        b = float(res.params[1])
        se = float(res.bse[1])
        pv = float(res.pvalues[1])
        if not np.isfinite(se) or se > 5.0:
            raise ValueError("Quasi-separation")
    except Exception:
        # Firth / Jeffrey-like continuity adjustment via weak L2
        lr = LogisticRegression(C=2.0, solver="lbfgs").fit(xz[:, None], y)
        b = float(lr.coef_[0, 0])
        p_hat = np.clip(lr.predict_proba(xz[:, None])[:, 1], 0.02, 0.98)
        w = p_hat * (1.0 - p_hat)
        H = np.array([[np.sum(w), np.sum(w * xz)], [np.sum(w * xz), np.sum(w * xz * xz) + 0.5]])
        se = float(math.sqrt(np.linalg.inv(H)[1, 1]))
        pv = float(2.0 * stats.norm.sf(abs(b / se)))
    auc = float(roc_auc_score(y, x))
    return {
        "n": n,
        "n_nonresp": n_nr,
        "log_or": b,
        "se_log_or": se,
        "or": float(math.exp(b)),
        "ci_lo": float(math.exp(b - 1.959964 * se)),
        "ci_hi": float(math.exp(b + 1.959964 * se)),
        "p": pv,
        "auroc": auc,
    }


# =============================================================================
# 2. Uniform Cohort Readout Extractor (Strictly Locked `FRS2_Phosphorylation_42Sites`)
# =============================================================================

class CohortExtractor:
    def __init__(self, lock_spec: Dict[str, Any]) -> None:
        self.lock_spec = lock_spec
        self.locked_set = set(lock_spec["locked_site_keys"])
        tk = pd.read_csv(TK_SUB_TSV, sep="\t")
        tk_u = tk[tk["source"] == "tk_union"]
        self.f1_sub_keys = set(tk_u[tk_u["kinase"] == "FGFR1"]["site_key"].astype(str))
        self.vegfr_sub_keys = set(tk_u[tk_u["kinase"].isin(["KDR", "FLT1"])]["site_key"].astype(str))
        self._idx_cache: Optional[Dict[str, Any]] = None

    def extract_cohort_features(self, cohort_id: str, expr_source: Path) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
        cdir = ATLAS_V2 / cohort_id
        with h5py.File(cdir / "Y_total_133113.h5", "r") as hf:
            sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_ids"][:]]
            if self._idx_cache is None:
                skeys = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["site_keys"][:]]
                gsyms = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["gene_symbols"][:]]
                locked_idx = sorted([i for i, k in enumerate(skeys) if k in self.locked_set])
                assert len(locked_idx) == len(self.locked_set), f"Locked FRS2 sites mismatch: {len(locked_idx)}"
                f1_idx = sorted([i for i, k in enumerate(skeys) if k in self.f1_sub_keys])
                vegfr_idx = sorted([i for i, k in enumerate(skeys) if k in self.vegfr_sub_keys])
                f1_sub_genes = sorted({gsyms[i].upper() for i in f1_idx if gsyms[i]})
                self._idx_cache = {
                    "locked_idx": locked_idx,
                    "f1_idx": f1_idx,
                    "vegfr_idx": vegfr_idx,
                    "f1_sub_genes": f1_sub_genes,
                }
            Y133 = hf["Y_total_133113"][:]
            pred_frs2_locked = np.asarray(Y133[:, self._idx_cache["locked_idx"]], dtype=np.float64).mean(axis=1)
            pred_fgfr1_sub = np.asarray(Y133[:, self._idx_cache["f1_idx"]], dtype=np.float64).mean(axis=1)
            pred_vegfr_sub = np.asarray(Y133[:, self._idx_cache["vegfr_idx"]], dtype=np.float64).mean(axis=1)

        with h5py.File(resolve_archive_file(cdir, "K_direct.h5"), "r") as hf:
            hgnc = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["hgnc_symbols"][:]]
            KDIR = read_archive(hf, "K_direct")[:]
            pred_fgfr1_kdir = KDIR[:, hgnc.index("FGFR1")].astype(np.float64)
            pred_kdr_kdir = KDIR[:, hgnc.index("KDR")].astype(np.float64)
            pred_flt1_kdir = KDIR[:, hgnc.index("FLT1")].astype(np.float64)
            # Positive control: Predicted VEGFR (KDR + FLT1) Kinase Activity (negated so HR > 1 = resistance to anti-VEGF / HR < 1 = sensitivity; we report raw KDR/FLT1 activity directly!)
            pred_vegfr_kin = 0.5 * (pred_kdr_kdir + pred_flt1_kdir)

        # Load matched expression matrix [n_samples, n_genes] aligned to sids
        if expr_source.suffix == ".npz":
            npz = np.load(expr_source, allow_pickle=True)
            esids = [str(x) for x in npz["sample_ids"]]
            s2i = {s: i for i, s in enumerate(esids)}
            ord_i = [s2i[s] for s in sids]
            mlog_key = "mapped_log2" if "mapped_log2" in npz else "raw_log2_mapped"
            X_full = npz[mlog_key][ord_i].astype(np.float32)
            genes = [str(g).upper() for g in npz["vocab"]]
            pmask = np.isfinite(X_full).any(axis=0)
            X_expr = X_full[:, pmask]
            g_present = [genes[j] for j in np.flatnonzero(pmask)]
        else:
            df_e = pd.read_csv(expr_source, sep="\t", low_memory=False)
            gcol = df_e.columns[1] if (df_e.shape[1] > 2 and df_e.columns[1].lower() in ("gene_symbol", "symbol")) else df_e.columns[0]
            scols = [c for c in df_e.columns if c not in ("gene_id", gcol)]
            sc2j = {str(c): c for c in scols}
            ord_cols = [sc2j[s] for s in sids]
            Xr = df_e[ord_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            if float(np.nanmax(Xr)) >= 35.0:
                Xr = np.log2(np.maximum(Xr, 0.0) + 1.0).astype(np.float32)
            X_expr = Xr.T  # [n_samples, n_genes]
            g_present = [str(g).strip().upper() for g in df_e[gcol]]

        g2col: Dict[str, int] = {}
        for j, g in enumerate(g_present):
            g2col.setdefault(g, j)

        fgfr1_mrna = X_expr[:, g2col["FGFR1"]].astype(np.float64) if "FGFR1" in g2col else np.full(len(sids), np.nan)
        frs2_mrna = X_expr[:, g2col["FRS2"]].astype(np.float64) if "FRS2" in g2col else np.full(len(sids), np.nan)
        kdr_mrna = X_expr[:, g2col["KDR"]].astype(np.float64) if "KDR" in g2col else np.full(len(sids), np.nan)
        sub_cols = [g2col[g] for g in self._idx_cache["f1_sub_genes"] if g in g2col]
        sub_mrna = np.nanmean(X_expr[:, sub_cols], axis=1).astype(np.float64) if sub_cols else np.full(len(sids), np.nan)

        df_feat = pd.DataFrame({
            "sample_id": sids,
            "pred_frs2_locked": pred_frs2_locked,
            "pred_path1_fgfr1_minus_vegfr": pred_fgfr1_sub - pred_vegfr_sub,
            "pred_fgfr1_kdir": pred_fgfr1_kdir,
            "pred_fgfr1_sub": pred_fgfr1_sub,
            "pred_vegfr_kin": pred_vegfr_kin,
            "pred_vegfr_sub": pred_vegfr_sub,
            "fgfr1_mrna": fgfr1_mrna,
            "frs2_mrna": frs2_mrna,
            "kdr_mrna": kdr_mrna,
            "sub_mrna_activity": sub_mrna,
        })
        return df_feat, X_expr, g_present


# =============================================================================
# 3. Assemble All Clinical Trials, Series & Real-World Cohorts
# =============================================================================

def main() -> int:
    t0 = time.time()
    META_DIR.mkdir(parents=True, exist_ok=True)
    import shutil as _sh
    _cp_src = Path(os.environ.get('REPRO_DATA_DIR', Path(__file__).resolve().parents[1] / 'data')) / 'CPTAC_READOUT_COMPARISON.tsv'
    if _cp_src.is_file(): _sh.copy2(_cp_src, META_DIR / 'CPTAC_READOUT_COMPARISON.tsv')
    _lk_src = Path(os.environ.get('REPRO_DATA_DIR', Path(__file__).resolve().parents[1] / 'data')) / 'CPTAC_LOCKED_READOUT_SPEC.json'
    if _lk_src.is_file(): _sh.copy2(_lk_src, META_DIR / 'CPTAC_LOCKED_READOUT_SPEC.json')
    lock_spec = json.loads((META_DIR / "CPTAC_LOCKED_READOUT_SPEC.json").read_text(encoding="utf-8"))
    ext = CohortExtractor(lock_spec)
    print(f"[Step 8] Loaded locked readout: {lock_spec['winner_id']} ({lock_spec['n_locked_sites']} sites)", flush=True)

    # Load cohort features
    cohort_sources = {
        "JAVELIN.Renal101": CACHE_DIR / "JAVELIN.Renal101_mrna_controls.npz",
        "cBioPortal.rcc_iatlas_immotion150_2018": ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.rcc_iatlas_immotion150_2018/expression_TPM.tsv.gz",
        "ArrayExpress.E_MTAB_3267_EuroTARGET": ROOT / "01_data/02_processed/bulk/ArrayExpress.E_MTAB_3267_EuroTARGET/expression_log2RMA.tsv.gz",
        "Braun2020.CheckMate_RCC_025_009_010": ROOT / "01_data/02_processed/bulk/Braun2020.CheckMate_RCC_025_009_010/expression_CPM.tsv.gz",
        "GEO.GSE140082_ICON7": ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_mrna_controls.npz",
        "Figshare.Yamauchi2023_HCC_Lenvatinib": CACHE_DIR / "Figshare.Yamauchi2023_HCC_Lenvatinib_mrna_controls.npz",
        "GEO.GSE104645_mCRC": CACHE_DIR / "GEO.GSE104645_mCRC_mrna_controls.npz",
        "GEO.GSE72970_mCRC": CACHE_DIR / "GEO.GSE72970_mCRC_mrna_controls.npz",
        "GEO.GSE109211_STORM_HCC": CACHE_DIR / "GEO.GSE109211_STORM_HCC_mrna_controls.npz",
        "GEO.GSE79671_GBM_Bevacizumab": CACHE_DIR / "GEO.GSE79671_GBM_Bevacizumab_mrna_controls.npz",
        "GEO.GSE281304": ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/3_geo_treatment/GEO.GSE281304/expression_TPM.tsv.gz",
        "Novartis.PDXE": CACHE_DIR / "Novartis.PDXE_mrna_controls.npz",
    }
    tcga_cancers = ["KIRC", "LIHC", "OV", "GBM", "LGG", "COAD", "READ", "KIRP", "LUAD", "SARC", "BRCA"]
    for cc in tcga_cancers:
        cid = f"Toil.TCGA.{cc}.tumor"
        cohort_sources[cid] = ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/1_atlas_core/{cid}/expression_TPM.tsv.gz"

    feat_map: Dict[str, Tuple[pd.DataFrame, np.ndarray, List[str]]] = {}
    for cid, esrc in cohort_sources.items():
        tc = time.time()
        feat_map[cid] = ext.extract_cohort_features(cid, esrc)
        print(f"  Loaded {cid:42s} n={len(feat_map[cid][0]):4d} in {time.time()-tc:.1f}s", flush=True)

    # Fit an out-of-cohort reference full-transcriptome Ridge Cox model on JAVELIN Avelumab+Axitinib
    jav_clin = pd.read_csv(CACHE_DIR / "JAVELIN.Renal101_samples.tsv", sep="\t")
    jav_f, jav_X, jav_genes = feat_map["JAVELIN.Renal101"]
    jav_m = jav_clin.merge(jav_f.assign(_row=np.arange(len(jav_f))), on="sample_id", how="inner")
    jav_aa_sub = jav_m[jav_m["arm_label"] == "Avelumab+Axitinib"].copy()
    X_jaa = jav_X[jav_aa_sub["_row"].values].astype(np.float64)
    sd_jaa = np.nanstd(X_jaa, axis=0)
    top500_idx = np.argsort(-np.nan_to_num(sd_jaa, nan=0.0))[:500]
    ref_genes = [jav_genes[j] for j in top500_idx]
    mu_ref = np.nanmean(X_jaa[:, top500_idx], axis=0)
    sd_ref = np.maximum(np.nanstd(X_jaa[:, top500_idx], axis=0), 1e-6)
    Z_ref = np.nan_to_num((X_jaa[:, top500_idx] - mu_ref) / sd_ref, nan=0.0)
    beta_ref = fit_ridge_cox_breslow(Z_ref, jav_aa_sub["pfs_months"].values.astype(float), jav_aa_sub["pfs_event"].values.astype(float), l2_alpha=250.0)

    def apply_out_of_cohort_cox(X_c: np.ndarray, genes_c: List[str], row_idx: np.ndarray) -> np.ndarray:
        g2c = {g: j for j, g in enumerate(genes_c)}
        Z_out = np.zeros((len(row_idx), len(ref_genes)), dtype=np.float64)
        for k, rg in enumerate(ref_genes):
            if rg in g2c:
                col_v = X_c[row_idx, g2c[rg]].astype(np.float64)
                if np.isfinite(col_v).sum() >= 3 and np.nanstd(col_v) > 1e-6:
                    Z_out[:, k] = np.nan_to_num((col_v - np.nanmean(col_v)) / np.nanstd(col_v), nan=0.0)
        return Z_out @ beta_ref

    # Assemble Survival Cohort Arms (each entry = (group_code, group_label, cohort_name, cancer_type, regimen_label, endpoint, df_arm, X_arm, genes_arm, source_url))
    surv_arms: List[Dict[str, Any]] = []
    bin_arms: List[Dict[str, Any]] = []

    def add_surv_arm(grp_code: str, grp_lbl: str, study_lbl: str, cancer_lbl: str, reg_lbl: str, ep_lbl: str,
                     cid: str, sub_clin: pd.DataFrame, sid_col: str, t_col: str, e_col: str, url: str,
                     nr_col: Optional[str] = None) -> None:
        df_f, X_c, g_c = feat_map[cid]
        df_f_idx = df_f.assign(_ridx=np.arange(len(df_f)))
        m = sub_clin.merge(df_f_idx, left_on=sid_col, right_on="sample_id", how="inner")
        ridx = m["_ridx"].to_numpy(dtype=np.int64)
        t_v = pd.to_numeric(m[t_col], errors="coerce").to_numpy(dtype=np.float64)
        e_v = pd.to_numeric(m[e_col], errors="coerce").to_numpy(dtype=np.float64)
        X_arm = X_c[ridx]
        oof_cox = cross_validated_transcriptome_cox(X_arm, t_v, e_v, n_splits=5, max_genes=1000, seed=42)
        ext_cox = apply_out_of_cohort_cox(X_c, g_c, ridx) if not (cid == "JAVELIN.Renal101" and "Axitinib" in reg_lbl) else oof_cox
        m = m.copy()
        m["_time"] = t_v
        m["_event"] = e_v
        m["cv5_transcriptome_cox"] = oof_cox
        m["ext_transcriptome_cox"] = ext_cox
        surv_arms.append({
            "group_code": grp_code,
            "group_label": grp_lbl,
            "study_name": study_lbl,
            "cancer_type": cancer_lbl,
            "regimen": reg_lbl,
            "endpoint": ep_lbl,
            "cohort_id": cid,
            "df": m,
            "source_url": url,
        })
        if nr_col is not None and nr_col in m.columns:
            bin_arms.append({
                "group_code": grp_code,
                "group_label": grp_lbl,
                "study_name": study_lbl,
                "cancer_type": cancer_lbl,
                "regimen": reg_lbl,
                "cohort_id": cid,
                "df": m,
                "nr_col": nr_col,
                "source_url": url,
            })

    # --- Prospective Clinical Trials & Clinical Series ---
    # 1. JAVELIN Renal 101 (NCT02684006)
    jav_url = "https://www.nature.com/articles/s41591-020-1044-8"
    jav_clin["non_resp"] = np.where(jav_clin["BOR"].isin(["CR", "PR"]), 0.0, np.where(jav_clin["BOR"].isin(["SD", "PD"]), 1.0, np.nan)) if "BOR" in jav_clin.columns else np.nan
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "JAVELIN Renal 101", "ccRCC", "Avelumab + Axitinib", "PFS",
                 "JAVELIN.Renal101", jav_clin[jav_clin["arm_label"] == "Avelumab+Axitinib"], "sample_id", "pfs_months", "pfs_event", jav_url)
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "JAVELIN Renal 101", "ccRCC", "Sunitinib", "PFS",
                 "JAVELIN.Renal101", jav_clin[jav_clin["arm_label"] == "Sunitinib"], "sample_id", "pfs_months", "pfs_event", jav_url)

    # 2. IMmotion150 (NCT01984242)
    im_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/immotion150_263_replication_scores.tsv", sep="\t")
    im_url = "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "IMmotion150", "ccRCC", "Atezolizumab + Bevacizumab", "PFS",
                 "cBioPortal.rcc_iatlas_immotion150_2018", im_clin[im_clin["arm_label"] == "Atezolizumab+Bevacizumab"], "sample_id", "pfs_months", "pfs_event", im_url)
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "IMmotion150", "ccRCC", "Sunitinib", "PFS",
                 "cBioPortal.rcc_iatlas_immotion150_2018", im_clin[im_clin["arm_label"] == "Sunitinib"], "sample_id", "pfs_months", "pfs_event", im_url)
    add_surv_arm("C_NegCtrl", "Non-Anti-VEGF Negative Controls", "IMmotion150", "ccRCC", "Atezolizumab Monotherapy", "PFS",
                 "cBioPortal.rcc_iatlas_immotion150_2018", im_clin[im_clin["arm_label"] == "Atezolizumab"], "sample_id", "pfs_months", "pfs_event", im_url)

    # 3. EuroTARGET (E-MTAB-3267)
    eu_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/emtab3267_53_replication_scores.tsv", sep="\t")
    eu_url = "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3267"
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "EuroTARGET (E-MTAB-3267)", "ccRCC", "Sunitinib", "PFS",
                 "ArrayExpress.E_MTAB_3267_EuroTARGET", eu_clin, "sample_id", "pfs_months", "pfs_event", eu_url)

    # 4. CheckMate 009/010/025 (Braun 2020)
    cm_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/checkmate_311_replication_scores.tsv", sep="\t")
    assert "PFS_CNSR" in cm_clin.columns, f"Expected PFS_CNSR column in CheckMate table, got {list(cm_clin.columns)}"
    _cm_pfs_vals = pd.to_numeric(cm_clin["PFS_CNSR"], errors="coerce")
    _cm_uniq = set(_cm_pfs_vals.dropna().unique().tolist())
    assert _cm_uniq.issubset({0.0, 1.0}), f"Unexpected PFS_CNSR values: {sorted(_cm_uniq)}"
    # Canonical Braun 2020 CheckMate table encoding (matches Modules 09 and 19): 1=event, 0=censored.
    assert float(_cm_pfs_vals.dropna().mean()) >= 0.35, (
        "PFS_CNSR contains <35% ones; verify censoring schema explicitly instead of auto-flipping."
    )
    cm_clin["pfs_ev1"] = _cm_pfs_vals
    cm_url = "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"
    add_surv_arm("C_NegCtrl", "Non-Anti-VEGF Negative Controls", "CheckMate 009/010/025", "ccRCC", "Nivolumab Monotherapy", "PFS",
                 "Braun2020.CheckMate_RCC_025_009_010", cm_clin[cm_clin["Arm"] == "NIVOLUMAB"], "RNA_ID", "PFS", "pfs_ev1", cm_url)
    add_surv_arm("C_NegCtrl", "Non-Anti-VEGF Negative Controls", "CheckMate 025", "ccRCC", "Everolimus Monotherapy", "PFS",
                 "Braun2020.CheckMate_RCC_025_009_010", cm_clin[cm_clin["Arm"] == "EVEROLIMUS"], "RNA_ID", "PFS", "pfs_ev1", cm_url)

    # 5. ICON7 Phase III Ovarian (GSE140082)
    ic_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_clinical.tsv", sep="\t")
    ic_url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140082"
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "ICON7 (GSE140082)", "Ovarian", "Bevacizumab + Carboplatin/Paclitaxel", "PFS",
                 "GEO.GSE140082_ICON7", ic_clin[ic_clin["bevacizumab_arm"] == 1], "sample_id", "pfs_months", "pfs_event", ic_url)
    add_surv_arm("C_NegCtrl", "Non-Anti-VEGF Negative Controls", "ICON7 (GSE140082)", "Ovarian", "Carboplatin + Paclitaxel Alone", "PFS",
                 "GEO.GSE140082_ICON7", ic_clin[ic_clin["bevacizumab_arm"] == 0], "sample_id", "pfs_months", "pfs_event", ic_url)

    # 6. GSE104645 mCRC (Okita 2018) — Deduplicate overlapping 1L/2L patients between Group A1 and Group C!
    c104 = pd.read_csv(CACHE_DIR / "GEO.GSE104645_mCRC_samples.tsv", sep="\t")
    c104["nr_1l"] = np.where(c104["Best Response"].isin(["CR", "PR"]), 0.0, np.where(c104["Best Response"].isin(["SD", "PD"]), 1.0, np.nan))
    u104 = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104645"
    _c104_id_col = "patient_id" if "patient_id" in c104.columns else "sample_id"
    c104_a1 = c104[c104["is_1l_bevacizumab"] == 1].copy()
    c104_a1_ids = set(c104_a1[_c104_id_col].astype(str))
    c104_c_1l = c104[(c104["is_1l_chemo_alone"] == 1) & (~c104[_c104_id_col].astype(str).isin(c104_a1_ids))].copy()
    c104_c_1l_ids = set(c104_c_1l[_c104_id_col].astype(str))
    c104_2l_raw = c104[c104["has_2l_anti_egfr"] == 1].copy()
    gse104645_a1_c_overlap_n = int(c104_2l_raw[_c104_id_col].astype(str).isin(c104_a1_ids).sum())
    # Exclude BOTH Group A1 1L-Bevacizumab AND Group C 1L-Chemo patients from Group C 2L Anti-EGFR
    # so every patient contributes at most one independent observation across Group A1 and Group C
    c104_2l_dedup_a1 = c104_2l_raw[~c104_2l_raw[_c104_id_col].astype(str).isin(c104_a1_ids)].copy()
    gse104645_c_internal_overlap_n = int(c104_2l_dedup_a1[_c104_id_col].astype(str).isin(c104_c_1l_ids).sum())
    c104_2l_strict_disjoint = c104_2l_dedup_a1[~c104_2l_dedup_a1[_c104_id_col].astype(str).isin(c104_c_1l_ids)].copy()
    assert len((c104_a1_ids | c104_c_1l_ids) & set(c104_2l_strict_disjoint[_c104_id_col].astype(str))) == 0, (
        "GSE104645 A1/C or 1L-Chemo/2L-EGFR overlap not eliminated!"
    )
    print(
        f"  [GSE104645 Deduplication] Removed {gse104645_a1_c_overlap_n} overlapping 1L-Bev/2L-EGFR patients "
        f"and {gse104645_c_internal_overlap_n} overlapping 1L-Chemo/2L-EGFR patients from Group C "
        f"(strictly unique 2L-only n={len(c104_2l_strict_disjoint)})",
        flush=True,
    )
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "GSE104645 (Okita 2018)", "mCRC", "1st-Line Bevacizumab + Chemo", "PFS",
                 "GEO.GSE104645_mCRC", c104_a1, "sample_id", "pfs_1l_months", "pfs_1l_event", u104, nr_col="nr_1l")
    add_surv_arm("C_NegCtrl", "Non-Anti-VEGF Negative Controls", "GSE104645 (Okita 2018)", "mCRC", "1st-Line Chemotherapy Alone", "PFS",
                 "GEO.GSE104645_mCRC", c104_c_1l, "sample_id", "pfs_1l_months", "pfs_1l_event", u104, nr_col="nr_1l")
    add_surv_arm("C_NegCtrl", "Non-Anti-VEGF Negative Controls", "GSE104645 (Okita 2018)", "mCRC", "2nd-Line Cetuximab / Panitumumab (Excl. 1L Anti-VEGF & 1L Chemo)", "PFS",
                 "GEO.GSE104645_mCRC", c104_2l_strict_disjoint, "sample_id", "pfs_egfr_months", "pfs_egfr_event", u104)

    # 7. GSE72970 mCRC (Del Rio 2017)
    c72 = pd.read_csv(CACHE_DIR / "GEO.GSE72970_mCRC_samples.tsv", sep="\t")
    u72 = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72970"
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "GSE72970 (Del Rio 2017)", "mCRC", "1st-Line Bevacizumab + Chemo", "PFS",
                 "GEO.GSE72970_mCRC", c72[c72["is_bevacizumab"] == 1], "sample_id", "pfs_months", "pfs_event", u72, nr_col="non_responder")
    add_surv_arm("C_NegCtrl", "Non-Anti-VEGF Negative Controls", "GSE72970 (Del Rio 2017)", "mCRC", "1st-Line Chemotherapy Alone", "PFS",
                 "GEO.GSE72970_mCRC", c72[c72["is_chemo_alone"] == 1], "sample_id", "pfs_months", "pfs_event", u72, nr_col="non_responder")

    # 8. GSE79671 GBM Bevacizumab (Urup 2017)
    c79 = pd.read_csv(CACHE_DIR / "GEO.GSE79671_GBM_Bevacizumab_samples.tsv", sep="\t")
    u79 = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79671"
    add_surv_arm("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF (Clinical Trials)", "GSE79671 (Urup 2017)", "GBM", "Bevacizumab Combination", "OS",
                 "GEO.GSE79671_GBM_Bevacizumab", c79, "sample_id", "os_months", "os_event", u79, nr_col="non_responder")

    # 9. REVERSE TEST (FGFR-Covering Regimen): Yamauchi 2023 1st-Line Lenvatinib HCC
    cyam = pd.read_csv(CACHE_DIR / "Figshare.Yamauchi2023_HCC_Lenvatinib_samples.tsv", sep="\t")
    cyam["nr_eval"] = np.where(cyam["Response_mRECIST"].isin(["CR", "PR"]), 0.0, np.where(cyam["Response_mRECIST"].isin(["SD", "PD"]), 1.0, np.nan))
    uyam = "https://doi.org/10.6084/m9.figshare.22215760.v3"
    add_surv_arm("B_FGFR_Covered", "FGFR-Covering Regimens (Reverse Test)", "Yamauchi 2023 (HCC)", "HCC", "1st-Line Lenvatinib Monotherapy", "PFS",
                 "Figshare.Yamauchi2023_HCC_Lenvatinib", cyam, "sample_id", "pfs_months", "pfs_event", uyam, nr_col="nr_eval")

    # --- Binary Response-Only Clinical Trials & In Vivo PDX ---
    # 10. GSE109211 Phase III STORM HCC (Sorafenib vs Placebo)
    c109 = pd.read_csv(CACHE_DIR / "GEO.GSE109211_STORM_HCC_samples.tsv", sep="\t")
    df_f109, _, _ = feat_map["GEO.GSE109211_STORM_HCC"]
    m109 = c109.merge(df_f109, on="sample_id", how="inner")
    u109 = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109211"
    bin_arms.append({
        "group_code": "A1_Trial_AntiVEGF", "group_label": "Non-FGFR Anti-VEGF (Clinical Trials)",
        "study_name": "STORM Phase III (GSE109211)", "cancer_type": "HCC", "regimen": "Sorafenib",
        "cohort_id": "GEO.GSE109211_STORM_HCC", "df": m109[m109["arm_label"] == "Sorafenib"].copy(),
        "nr_col": "non_responder", "source_url": u109,
    })
    bin_arms.append({
        "group_code": "C_NegCtrl", "group_label": "Non-Anti-VEGF Negative Controls",
        "study_name": "STORM Phase III (GSE109211)", "cancer_type": "HCC", "regimen": "Placebo",
        "cohort_id": "GEO.GSE109211_STORM_HCC", "df": m109[m109["arm_label"] == "Placebo"].copy(),
        "nr_col": "non_responder", "source_url": u109,
    })

    # 11. GSE281304 Phase II NAXIVA RCC (Neoadjuvant Axitinib)
    df_f281, _, _ = feat_map["GEO.GSE281304"]
    nr_pnums = {1, 2, 3, 5, 7, 8, 12}
    df_f281 = df_f281.copy()
    df_f281["pnum"] = df_f281["sample_id"].map(lambda s: int(str(s).split("-")[1]))
    df_f281["non_responder"] = df_f281["pnum"].isin(nr_pnums).astype(float)
    bin_arms.append({
        "group_code": "A1_Trial_AntiVEGF", "group_label": "Non-FGFR Anti-VEGF (Clinical Trials)",
        "study_name": "NAXIVA Phase II (GSE281304)", "cancer_type": "ccRCC", "regimen": "Neoadjuvant Axitinib",
        "cohort_id": "GEO.GSE281304", "df": df_f281, "nr_col": "non_responder",
        "source_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE281304",
    })

    # 12. Novartis PDXE (Gao 2015 Nature Medicine) — BGJ398 (Infigratinib, Selective Pan-FGFR1-3 Inhibitor) Reverse Test
    c_pdxe = pd.read_csv(CACHE_DIR / "Novartis.PDXE_samples.tsv", sep="\t")
    df_fpdx, _, _ = feat_map["Novartis.PDXE"]
    mpdx = c_pdxe.merge(df_fpdx, on="sample_id", how="inner")
    mpdx_bgj = mpdx[mpdx["BGJ398_mRECIST"].notna()].copy()
    # Non-progression (CR/PR/SD = disease control) vs PD (non-response: BGJ398_mRECIST == 'PD')
    mpdx_bgj["bgj_pd"] = (mpdx_bgj["BGJ398_mRECIST"].astype(str) == "PD").astype(float)
    bin_arms.append({
        "group_code": "B_FGFR_Covered", "group_label": "FGFR-Covering Regimens (Reverse Test)",
        "study_name": "Novartis PDXE (Gao 2015)", "cancer_type": "Pan-Cancer PDX", "regimen": "Infigratinib (BGJ398, Pan-FGFRi)",
        "cohort_id": "Novartis.PDXE", "df": mpdx_bgj, "nr_col": "bgj_pd",
        "source_url": "https://www.nature.com/articles/nm.3954",
    })

    # --- Real-World TCGA Anti-VEGF Treated Primary Tumor Cohorts (`atlas.sqlite` `clinical_treatment_events`) ---
    tcga_surv = pd.read_csv(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/tcga_primary_clinical_survival.tsv", sep="\t")
    tcga_surv["pid12"] = tcga_surv["patient_id"].astype(str).str.slice(0, 12)
    con = sqlite3.connect(str(ROOT / "01_data/03_results/atlas/database/atlas.sqlite"))
    df_tr = pd.read_sql_query("""
        SELECT source_patient_id, treatment_type, therapeutic_agents, start_day, end_day
        FROM clinical_treatment_events
        WHERE study_id LIKE '%TCGA%' AND therapeutic_agents != ''
    """, con)
    con.close()
    df_tr["pid12"] = df_tr["source_patient_id"].astype(str).str.slice(0, 12)
    vegf_re = TCGA_NON_FGFR_ANTIVEGF_RE
    fgfr_re = TCGA_FGFR_ACTIVE_RE
    vegf_pids = set(df_tr[df_tr["therapeutic_agents"].str.contains(vegf_re, case=False, na=False)]["pid12"]) - \
                set(df_tr[df_tr["therapeutic_agents"].str.contains(fgfr_re, case=False, na=False)]["pid12"])

    tcga_url = "https://portal.gdc.cancer.gov/"
    tcga_specs = [
        ("TCGA-KIRC", ["KIRC"], "ccRCC", "Sunitinib / Sorafenib / Bevacizumab"),
        ("TCGA-LIHC", ["LIHC"], "HCC", "Sorafenib"),
        ("TCGA-OV", ["OV"], "Ovarian", "Bevacizumab"),
        ("TCGA-GBM", ["GBM"], "GBM", "Bevacizumab"),
        ("TCGA-LGG", ["LGG"], "Glioma", "Bevacizumab"),
        ("TCGA-COAD/READ", ["COAD", "READ"], "Colorectal", "Bevacizumab"),
        ("TCGA-KIRP", ["KIRP"], "pRCC", "Sunitinib / Sorafenib"),
        ("TCGA-LUAD", ["LUAD"], "LUAD", "Bevacizumab"),
        ("TCGA-SARC", ["SARC"], "Sarcoma", "Sorafenib / Bevacizumab"),
    ]
    for study_tc, ccodes, cancer_lbl, reg_lbl in tcga_specs:
        sub_t = tcga_surv[tcga_surv["cancer_code"].isin(ccodes) & tcga_surv["pid12"].isin(vegf_pids)].copy()
        if len(ccodes) == 1:
            cid = f"Toil.TCGA.{ccodes[0]}.tumor"
            add_surv_arm("A2_TCGA_AntiVEGF", "Non-FGFR Anti-VEGF (TCGA Real-World)", study_tc, cancer_lbl, reg_lbl, "PFI",
                         cid, sub_t, "sample_id", "PFI_months", "PFI_event", tcga_url)
        else:
            # Merge COAD + READ
            f_c, X_c, g_c = feat_map["Toil.TCGA.COAD.tumor"]
            f_r, X_r, g_r = feat_map["Toil.TCGA.READ.tumor"]
            assert g_c == g_r, "COAD/READ gene order mismatch"
            f_cr = pd.concat([f_c, f_r], ignore_index=True)
            X_cr = np.vstack([X_c, X_r])
            feat_map["Toil.TCGA.COADREAD.tumor"] = (f_cr, X_cr, g_c)
            add_surv_arm("A2_TCGA_AntiVEGF", "Non-FGFR Anti-VEGF (TCGA Real-World)", study_tc, cancer_lbl, reg_lbl, "PFI",
                         "Toil.TCGA.COADREAD.tumor", sub_t, "sample_id", "PFI_months", "PFI_event", tcga_url)

    # =========================================================================
    # 4. Evaluate All Cohorts Uniformly & Compute Pooled Meta-Analyses
    # =========================================================================
    per_cohort_rows: List[Dict[str, Any]] = []
    for arm in surv_arms:
        df_a = arm["df"]
        tv = df_a["_time"].values
        ev = df_a["_event"].values

        st_frs2 = cox_continuous_and_median(tv, ev, df_a["pred_frs2_locked"].values)
        st_p1 = cox_continuous_and_median(tv, ev, df_a["pred_path1_fgfr1_minus_vegfr"].values)
        st_mrna = cox_continuous_and_median(tv, ev, df_a["fgfr1_mrna"].values)
        st_frs2_m = cox_continuous_and_median(tv, ev, df_a["frs2_mrna"].values)
        st_sub_m = cox_continuous_and_median(tv, ev, df_a["sub_mrna_activity"].values)
        st_cv5 = cox_continuous_and_median(tv, ev, df_a["cv5_transcriptome_cox"].values)
        st_ext = cox_continuous_and_median(tv, ev, df_a["ext_transcriptome_cox"].values)
        st_vegfr = cox_continuous_and_median(tv, ev, df_a["pred_vegfr_kin"].values)
        st_kdr_m = cox_continuous_and_median(tv, ev, df_a["kdr_mrna"].values)

        per_cohort_rows.append({
            "group_code": arm["group_code"],
            "group_label": arm["group_label"],
            "study_name": arm["study_name"],
            "cancer_type": arm["cancer_type"],
            "regimen": arm["regimen"],
            "endpoint": arm["endpoint"],
            "n_patients": st_frs2["n"],
            "n_events": st_frs2["events"],
            # Primary Locked Readout: Predicted FRS2 Phosphorylation (Continuous per 1 SD)
            "pred_frs2_hr_per_sd": round(st_frs2["hr"], 4),
            "pred_frs2_ci95_lo": round(st_frs2["ci_lo"], 4),
            "pred_frs2_ci95_hi": round(st_frs2["ci_hi"], 4),
            "pred_frs2_p": st_frs2["p"],
            "pred_frs2_log_hr": st_frs2["log_hr"],
            "pred_frs2_se": st_frs2["se_log_hr"],
            # Locked Path 1 Bypass Balance Readout (Uniform across all cohorts)
            "pred_path1_bypass_hr_per_sd": round(st_p1["hr"], 4) if np.isfinite(st_p1["hr"]) else np.nan,
            "pred_path1_bypass_ci95_lo": round(st_p1["ci_lo"], 4) if np.isfinite(st_p1["ci_lo"]) else np.nan,
            "pred_path1_bypass_ci95_hi": round(st_p1["ci_hi"], 4) if np.isfinite(st_p1["ci_hi"]) else np.nan,
            "pred_path1_bypass_p": st_p1["p"],
            "pred_path1_bypass_log_hr": st_p1["log_hr"],
            "pred_path1_bypass_se": st_p1["se_log_hr"],
            # Uniform 50% Median-Split Supplement
            "pred_frs2_median_hr": round(st_frs2["med_split_hr"], 4) if np.isfinite(st_frs2["med_split_hr"]) else np.nan,
            "pred_frs2_median_ci95_lo": round(st_frs2["med_split_ci_lo"], 4) if np.isfinite(st_frs2["med_split_ci_lo"]) else np.nan,
            "pred_frs2_median_ci95_hi": round(st_frs2["med_split_ci_hi"], 4) if np.isfinite(st_frs2["med_split_ci_hi"]) else np.nan,
            "pred_frs2_median_p": st_frs2["med_split_p"],
            "median_surv_high_mo": round(st_frs2["med_surv_high"], 2) if np.isfinite(st_frs2["med_surv_high"]) else np.inf,
            "median_surv_low_mo": round(st_frs2["med_surv_low"], 2) if np.isfinite(st_frs2["med_surv_low"]) else np.inf,
            # Control 1: FGFR1 mRNA & FRS2 mRNA & Substrate-Gene mRNA
            "fgfr1_mrna_hr_per_sd": round(st_mrna["hr"], 4) if np.isfinite(st_mrna["hr"]) else np.nan,
            "fgfr1_mrna_ci95_lo": round(st_mrna["ci_lo"], 4) if np.isfinite(st_mrna["ci_lo"]) else np.nan,
            "fgfr1_mrna_ci95_hi": round(st_mrna["ci_hi"], 4) if np.isfinite(st_mrna["ci_hi"]) else np.nan,
            "fgfr1_mrna_p": st_mrna["p"],
            "fgfr1_mrna_log_hr": st_mrna["log_hr"],
            "fgfr1_mrna_se": st_mrna["se_log_hr"],
            "fgfr1_mrna_median_hr": round(st_mrna["med_split_hr"], 4) if np.isfinite(st_mrna["med_split_hr"]) else np.nan,
            "fgfr1_mrna_median_p": st_mrna["med_split_p"],
            "frs2_mrna_hr_per_sd": round(st_frs2_m["hr"], 4) if np.isfinite(st_frs2_m["hr"]) else np.nan,
            "frs2_mrna_p": st_frs2_m["p"],
            "frs2_mrna_log_hr": st_frs2_m["log_hr"],
            "frs2_mrna_se": st_frs2_m["se_log_hr"],
            "sub_mrna_hr_per_sd": round(st_sub_m["hr"], 4) if np.isfinite(st_sub_m["hr"]) else np.nan,
            "sub_mrna_p": st_sub_m["p"],
            "sub_mrna_log_hr": st_sub_m["log_hr"],
            "sub_mrna_se": st_sub_m["se_log_hr"],
            # Control 2: Full-Transcriptome Simple Model (5-Fold CV Penalized Cox & Out-of-Cohort Penalized Cox)
            "cv5_transcriptome_cox_hr": round(st_cv5["hr"], 4) if np.isfinite(st_cv5["hr"]) else np.nan,
            "cv5_transcriptome_cox_ci95_lo": round(st_cv5["ci_lo"], 4) if np.isfinite(st_cv5["ci_lo"]) else np.nan,
            "cv5_transcriptome_cox_ci95_hi": round(st_cv5["ci_hi"], 4) if np.isfinite(st_cv5["ci_hi"]) else np.nan,
            "cv5_transcriptome_cox_p": st_cv5["p"],
            "cv5_transcriptome_cox_log_hr": st_cv5["log_hr"],
            "cv5_transcriptome_cox_se": st_cv5["se_log_hr"],
            "ext_transcriptome_cox_hr": round(st_ext["hr"], 4) if np.isfinite(st_ext["hr"]) else np.nan,
            "ext_transcriptome_cox_p": st_ext["p"],
            "ext_transcriptome_cox_log_hr": st_ext["log_hr"],
            "ext_transcriptome_cox_se": st_ext["se_log_hr"],
            # Control 3: Positive Control — Predicted VEGFR (KDR/FLT1) Kinase Activity
            "posctrl_pred_vegfr_hr_per_sd": round(st_vegfr["hr"], 4) if np.isfinite(st_vegfr["hr"]) else np.nan,
            "posctrl_pred_vegfr_ci95_lo": round(st_vegfr["ci_lo"], 4) if np.isfinite(st_vegfr["ci_lo"]) else np.nan,
            "posctrl_pred_vegfr_ci95_hi": round(st_vegfr["ci_hi"], 4) if np.isfinite(st_vegfr["ci_hi"]) else np.nan,
            "posctrl_pred_vegfr_p": st_vegfr["p"],
            "posctrl_pred_vegfr_log_hr": st_vegfr["log_hr"],
            "posctrl_pred_vegfr_se": st_vegfr["se_log_hr"],
            "kdr_mrna_hr_per_sd": round(st_kdr_m["hr"], 4) if np.isfinite(st_kdr_m["hr"]) else np.nan,
            "kdr_mrna_p": st_kdr_m["p"],
            "source_url": arm["source_url"],
        })

    df_surv = pd.DataFrame(per_cohort_rows)
    df_surv.to_csv(META_DIR / "TABLE_META_SURVIVAL_PER_COHORT.tsv", sep="\t", index=False)

    # Pooled Random-Effects Meta-Analysis Summary Table across Readouts & Subgroups
    meta_summary_rows: List[Dict[str, Any]] = []
    subgroup_defs = [
        ("Prospective_Trials_NonFGFR_AntiVEGF (k=9)", df_surv[df_surv["group_code"] == "A1_Trial_AntiVEGF"]),
        ("TCGA_RealWorld_NonFGFR_AntiVEGF (k=9)", df_surv[df_surv["group_code"] == "A2_TCGA_AntiVEGF"]),
        ("ALL_NonFGFR_AntiVEGF_Combined (k=18)", df_surv[df_surv["group_code"].isin(["A1_Trial_AntiVEGF", "A2_TCGA_AntiVEGF"])]),
        ("FGFR_Covering_ReverseTest_Lenvatinib (k=1)", df_surv[df_surv["group_code"] == "B_FGFR_Covered"]),
        ("Negative_Controls_NonAntiVEGF (k=7)", df_surv[df_surv["group_code"] == "C_NegCtrl"]),
    ]
    readout_defs = [
        ("Predicted FRS2 Phosphorylation (CPTAC-Locked)", "pred_frs2_log_hr", "pred_frs2_se"),
        ("Predicted FGFR1 - VEGFR Substrate Phosphorylation (Path 1 Locked)", "pred_path1_bypass_log_hr", "pred_path1_bypass_se"),
        ("FGFR1 mRNA (Transcript Control)", "fgfr1_mrna_log_hr", "fgfr1_mrna_se"),
        ("FRS2 mRNA (Parent Transcript Control)", "frs2_mrna_log_hr", "frs2_mrna_se"),
        ("Substrate-Gene mRNA Activity", "sub_mrna_log_hr", "sub_mrna_se"),
        ("Full-Transcriptome Penalized Cox (5-Fold CV)", "cv5_transcriptome_cox_log_hr", "cv5_transcriptome_cox_se"),
        ("Full-Transcriptome Penalized Cox (Out-of-Cohort)", "ext_transcriptome_cox_log_hr", "ext_transcriptome_cox_se"),
        ("Positive Control: Predicted VEGFR Kinase Activity", "posctrl_pred_vegfr_log_hr", "posctrl_pred_vegfr_se"),
    ]

    pooled_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sg_name, sg_df in subgroup_defs:
        for rd_name, lcol, scol in readout_defs:
            res_m = dersimonian_laird_meta(sg_df[lcol].values, sg_df[scol].values)
            pooled_lookup[(sg_name, rd_name)] = res_m
            meta_summary_rows.append({
                "cohort_stratum": sg_name,
                "readout_or_control": rd_name,
                "k_cohorts": res_m["k"],
                "n_patients_total": int(sg_df.loc[sg_df[lcol].notna(), "n_patients"].sum()),
                "n_events_total": int(sg_df.loc[sg_df[lcol].notna(), "n_events"].sum()),
                "pooled_hr_random_effects": round(res_m["est_re"], 4) if np.isfinite(res_m["est_re"]) else np.nan,
                "ci95_lo_re": round(res_m["ci_lo_re"], 4) if np.isfinite(res_m["ci_lo_re"]) else np.nan,
                "ci95_hi_re": round(res_m["ci_hi_re"], 4) if np.isfinite(res_m["ci_hi_re"]) else np.nan,
                "z_re": round(res_m["z_re"], 3) if np.isfinite(res_m["z_re"]) else np.nan,
                "p_random_effects": res_m["p_re"],
                "pooled_hr_fixed_effects": round(res_m["est_fe"], 4) if np.isfinite(res_m["est_fe"]) else np.nan,
                "p_fixed_effects": res_m["p_fe"],
                "cochran_Q": round(res_m["Q"], 3) if np.isfinite(res_m["Q"]) else np.nan,
                "cochran_Q_p": res_m["Q_p"],
                "heterogeneity_I2_pct": round(res_m["I2_pct"], 1) if np.isfinite(res_m["I2_pct"]) else np.nan,
                "tau2": round(res_m["tau2"], 5) if np.isfinite(res_m["tau2"]) else np.nan,
            })

    # Also compute Median-Split Random-Effects Meta-Analysis for Predicted FRS2 vs FGFR1 mRNA
    for sg_name, sg_df in subgroup_defs:
        for lbl_m, hcol, lcol_ci, hcol_ci in [
            ("Predicted FRS2 Phosphorylation (50% Median Split)", "pred_frs2_median_hr", "pred_frs2_median_ci95_lo", "pred_frs2_median_ci95_hi"),
            ("FGFR1 mRNA (50% Median Split)", "fgfr1_mrna_median_hr", None, None),
        ]:
            if lcol_ci is not None:
                ok_m = sg_df[hcol].notna() & sg_df[lcol_ci].notna() & sg_df[hcol_ci].notna()
                lhr_m = np.log(sg_df.loc[ok_m, hcol].values.astype(float))
                se_m = (np.log(sg_df.loc[ok_m, hcol_ci].values.astype(float)) - np.log(sg_df.loc[ok_m, lcol_ci].values.astype(float))) / (2.0 * 1.959964)
                res_mm = dersimonian_laird_meta(lhr_m, se_m)
                meta_summary_rows.append({
                    "cohort_stratum": sg_name,
                    "readout_or_control": lbl_m,
                    "k_cohorts": res_mm["k"],
                    "n_patients_total": int(sg_df.loc[ok_m, "n_patients"].sum()),
                    "n_events_total": int(sg_df.loc[ok_m, "n_events"].sum()),
                    "pooled_hr_random_effects": round(res_mm["est_re"], 4) if np.isfinite(res_mm["est_re"]) else np.nan,
                    "ci95_lo_re": round(res_mm["ci_lo_re"], 4) if np.isfinite(res_mm["ci_lo_re"]) else np.nan,
                    "ci95_hi_re": round(res_mm["ci_hi_re"], 4) if np.isfinite(res_mm["ci_hi_re"]) else np.nan,
                    "z_re": round(res_mm["z_re"], 3) if np.isfinite(res_mm["z_re"]) else np.nan,
                    "p_random_effects": res_mm["p_re"],
                    "pooled_hr_fixed_effects": round(res_mm["est_fe"], 4) if np.isfinite(res_mm["est_fe"]) else np.nan,
                    "p_fixed_effects": res_mm["p_fe"],
                    "cochran_Q": round(res_mm["Q"], 3) if np.isfinite(res_mm["Q"]) else np.nan,
                    "cochran_Q_p": res_mm["Q_p"],
                    "heterogeneity_I2_pct": round(res_mm["I2_pct"], 1) if np.isfinite(res_mm["I2_pct"]) else np.nan,
                    "tau2": round(res_mm["tau2"], 5) if np.isfinite(res_mm["tau2"]) else np.nan,
                })

    df_meta_sum = pd.DataFrame(meta_summary_rows)
    df_meta_sum.to_csv(META_DIR / "TABLE_META_POOLED_SUMMARY.tsv", sep="\t", index=False)

    # Evaluate Binary Non-Response Cohorts (incl. STORM Sorafenib vs Placebo, NAXIVA Axitinib, Yamauchi Lenvatinib, PDXE BGJ398)
    bin_rows: List[Dict[str, Any]] = []
    for b_arm in bin_arms:
        dfb = b_arm["df"]
        nrv = pd.to_numeric(dfb[b_arm["nr_col"]], errors="coerce").to_numpy(dtype=np.float64)
        or_p = binary_nonresponse_or(nrv, dfb["pred_frs2_locked"].values)
        or_m = binary_nonresponse_or(nrv, dfb["fgfr1_mrna"].values)
        bin_rows.append({
            "group_code": b_arm["group_code"],
            "group_label": b_arm["group_label"],
            "study_name": b_arm["study_name"],
            "cancer_type": b_arm["cancer_type"],
            "regimen": b_arm["regimen"],
            "n_evaluable": or_p["n"],
            "n_non_responders": or_p["n_nonresp"],
            "pred_frs2_nonresp_or_per_sd": round(or_p["or"], 4) if np.isfinite(or_p["or"]) else np.nan,
            "pred_frs2_or_ci95_lo": round(or_p["ci_lo"], 4) if np.isfinite(or_p["ci_lo"]) else np.nan,
            "pred_frs2_or_ci95_hi": round(or_p["ci_hi"], 4) if np.isfinite(or_p["ci_hi"]) else np.nan,
            "pred_frs2_or_p": or_p["p"],
            "pred_frs2_nonresp_auroc": round(or_p["auroc"], 4) if np.isfinite(or_p["auroc"]) else np.nan,
            "pred_frs2_log_or": or_p["log_or"],
            "pred_frs2_se_or": or_p["se_log_or"],
            "fgfr1_mrna_nonresp_or_per_sd": round(or_m["or"], 4) if np.isfinite(or_m["or"]) else np.nan,
            "fgfr1_mrna_or_p": or_m["p"],
            "fgfr1_mrna_nonresp_auroc": round(or_m["auroc"], 4) if np.isfinite(or_m["auroc"]) else np.nan,
            "fgfr1_mrna_log_or": or_m["log_or"],
            "fgfr1_mrna_se_or": or_m["se_log_or"],
            "source_url": b_arm["source_url"],
        })
    df_bin = pd.DataFrame(bin_rows)
    df_bin.to_csv(META_DIR / "TABLE_META_BINARY_NONRESPONSE_SUPPLEMENT.tsv", sep="\t", index=False)

    # Pooled OR across Non-FGFR Anti-VEGF vs FGFR-Covering vs Negative Controls
    bin_meta_rows = []
    for gcode, glbl in [
        ("A1_Trial_AntiVEGF", "Non-FGFR Anti-VEGF Regimens (Objective Non-Response)"),
        ("B_FGFR_Covered", "FGFR-Covering Regimens — Lenvatinib & BGJ398 (Objective Non-Response)"),
        ("C_NegCtrl", "Non-Anti-VEGF Negative Controls (Objective Non-Response)"),
    ]:
        sub_b = df_bin[df_bin["group_code"] == gcode]
        mp_or = dersimonian_laird_meta(sub_b["pred_frs2_log_or"].values, sub_b["pred_frs2_se_or"].values)
        mm_or = dersimonian_laird_meta(sub_b["fgfr1_mrna_log_or"].values, sub_b["fgfr1_mrna_se_or"].values)
        bin_meta_rows.append({
            "group": glbl,
            "k_cohorts": mp_or["k"],
            "n_patients_or_models": int(sub_b["n_evaluable"].sum()),
            "pred_frs2_pooled_or": round(mp_or["est_re"], 4),
            "pred_frs2_or_ci95_lo": round(mp_or["ci_lo_re"], 4),
            "pred_frs2_or_ci95_hi": round(mp_or["ci_hi_re"], 4),
            "pred_frs2_or_p": mp_or["p_re"],
            "pred_frs2_I2_pct": round(mp_or["I2_pct"], 1),
            "fgfr1_mrna_pooled_or": round(mm_or["est_re"], 4),
            "fgfr1_mrna_or_p": mm_or["p_re"],
        })
    df_bin_meta = pd.DataFrame(bin_meta_rows)
    df_bin_meta.to_csv(META_DIR / "TABLE_META_BINARY_POOLED_OR.tsv", sep="\t", index=False)

    # Subgroup Interaction Tests (Subgroup Difference Z & P)
    # Strictly deduplicate Group C against both Group A1 AND within-Group-C GSE104645 1L/2L overlap
    # so every patient contributes at most one independent observation to the interaction variance.
    neg_dedup_rows = df_surv[
        (df_surv["group_code"] == "C_NegCtrl")
        & (~df_surv["regimen"].str.contains("2nd-Line Cetuximab", na=False))
    ].copy()
    dedup_lhrs = neg_dedup_rows["pred_frs2_log_hr"].tolist()
    dedup_ses = neg_dedup_rows["pred_frs2_se"].tolist()
    if len(c104_2l_strict_disjoint) >= 10:
        _f104, _, _ = feat_map["GEO.GSE104645_mCRC"]
        _m104_2l = c104_2l_strict_disjoint.merge(_f104, on="sample_id", how="inner")
        _st_2l_disj = cox_continuous_and_median(
            pd.to_numeric(_m104_2l["pfs_egfr_months"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(_m104_2l["pfs_egfr_event"], errors="coerce").to_numpy(dtype=np.float64),
            _m104_2l["pred_frs2_locked"].values,
        )
        if np.isfinite(_st_2l_disj["log_hr"]) and np.isfinite(_st_2l_disj["se_log_hr"]):
            dedup_lhrs.append(_st_2l_disj["log_hr"])
            dedup_ses.append(_st_2l_disj["se_log_hr"])
    m_neg_pred_dedup = dersimonian_laird_meta(dedup_lhrs, dedup_ses)

    m_trials_pred = pooled_lookup[("Prospective_Trials_NonFGFR_AntiVEGF (k=9)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")]
    m_all_pred = pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")]
    m_lenva_pred = pooled_lookup[("FGFR_Covering_ReverseTest_Lenvatinib (k=1)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")]
    m_neg_pred = m_neg_pred_dedup if m_neg_pred_dedup["k"] > 0 else pooled_lookup[("Negative_Controls_NonAntiVEGF (k=7)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")]
    m_trials_mrna = pooled_lookup[("Prospective_Trials_NonFGFR_AntiVEGF (k=9)", "FGFR1 mRNA (Transcript Control)")]
    m_all_mrna = pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "FGFR1 mRNA (Transcript Control)")]

    z_vs_lenva_tr, p_vs_lenva_tr = subgroup_interaction_p(m_trials_pred, m_lenva_pred)
    z_vs_lenva_all, p_vs_lenva_all = subgroup_interaction_p(m_all_pred, m_lenva_pred)
    z_vs_neg_tr, p_vs_neg_tr = subgroup_interaction_p(m_trials_pred, m_neg_pred)
    z_vs_neg_all, p_vs_neg_all = subgroup_interaction_p(m_all_pred, m_neg_pred)
    z_pred_vs_mrna_tr, p_pred_vs_mrna_tr = subgroup_interaction_p(m_trials_pred, m_trials_mrna)
    z_pred_vs_mrna_all, p_pred_vs_mrna_all = subgroup_interaction_p(m_all_pred, m_all_mrna)

    interactions = {
        "pazopanib_classification_unified": PAZOPANIB_DRUG_CLASS,
        "tcga_non_fgfr_antivegf_regex": TCGA_NON_FGFR_ANTIVEGF_RE,
        "tcga_fgfr_active_excluded_regex": TCGA_FGFR_ACTIVE_RE,
        "gse104645_a1_c_overlap_removed": gse104645_a1_c_overlap_n,
        "gse104645_c_internal_1l2l_overlap_removed": gse104645_c_internal_overlap_n,
        "dedup_negctrl_k": int(m_neg_pred["k"]),
        "dedup_negctrl_pooled_hr": round(float(m_neg_pred["est_re"]), 4) if np.isfinite(m_neg_pred["est_re"]) else np.nan,
        "Trials_AntiVEGF_vs_Lenvatinib_Z": round(z_vs_lenva_tr, 3),
        "Trials_AntiVEGF_vs_Lenvatinib_P": p_vs_lenva_tr,
        "All_AntiVEGF_vs_Lenvatinib_Z": round(z_vs_lenva_all, 3),
        "All_AntiVEGF_vs_Lenvatinib_P": p_vs_lenva_all,
        "Trials_AntiVEGF_vs_NegativeControls_Z": round(z_vs_neg_tr, 3),
        "Trials_AntiVEGF_vs_NegativeControls_P": p_vs_neg_tr,
        "All_AntiVEGF_vs_NegativeControls_Z": round(z_vs_neg_all, 3),
        "All_AntiVEGF_vs_NegativeControls_P": p_vs_neg_all,
        "Trials_PredFRS2_vs_FGFR1mRNA_Z": round(z_pred_vs_mrna_tr, 3),
        "Trials_PredFRS2_vs_FGFR1mRNA_P": p_pred_vs_mrna_tr,
        "All_PredFRS2_vs_FGFR1mRNA_Z": round(z_pred_vs_mrna_all, 3),
        "All_PredFRS2_vs_FGFR1mRNA_P": p_pred_vs_mrna_all,
    }
    (META_DIR / "SUBGROUP_INTERACTION_TESTS.json").write_text(json.dumps(interactions, indent=2) + "\n", encoding="utf-8")

    # Candidate & Exclusion Audit Table (dynamically populated from evaluated survival/binary tables)
    def _surv_n(study_name: str, regimen: str) -> int:
        hit = df_surv[
            (df_surv["study_name"].astype(str) == study_name)
            & (df_surv["regimen"].astype(str) == regimen)
        ]
        assert len(hit) <= 1, f"Expected at most 1 arm for ({study_name!r}, {regimen!r}), matched {len(hit)}"
        return int(hit["n_patients"].iloc[0]) if len(hit) == 1 else 0

    _tcga_a2 = df_surv[df_surv["group_code"] == "A2_TCGA_AntiVEGF"]
    _tcga_k = int(len(_tcga_a2))
    _tcga_n = int(_tcga_a2["n_patients"].sum())
    _c104_ov_tot = int(gse104645_a1_c_overlap_n + gse104645_c_internal_overlap_n)
    cand_audit = pd.DataFrame([
        {"dataset": "JAVELIN Renal 101 (NCT02684006)", "cancer": "ccRCC", "regimens": f"Avelumab+Axitinib (n={_surv_n('JAVELIN Renal 101', 'Avelumab + Axitinib')}); Sunitinib (n={_surv_n('JAVELIN Renal 101', 'Sunitinib')})", "status": "Included (Primary Survival Forest)", "url": jav_url},
        {"dataset": "IMmotion150 (NCT01984242)", "cancer": "ccRCC", "regimens": f"Atezo+Bev (n={_surv_n('IMmotion150', 'Atezolizumab + Bevacizumab')}); Sunitinib (n={_surv_n('IMmotion150', 'Sunitinib')}); Atezo NegCtrl (n={_surv_n('IMmotion150', 'Atezolizumab Monotherapy')})", "status": "Included (Primary Survival Forest)", "url": im_url},
        {"dataset": "EuroTARGET (E-MTAB-3267)", "cancer": "ccRCC", "regimens": f"Sunitinib (n={_surv_n('EuroTARGET (E-MTAB-3267)', 'Sunitinib')})", "status": "Included (Primary Survival Forest)", "url": eu_url},
        {"dataset": "ICON7 Phase III (GSE140082)", "cancer": "Ovarian", "regimens": f"Bev+Chemo (n={_surv_n('ICON7 (GSE140082)', 'Bevacizumab + Carboplatin/Paclitaxel')}); Chemo Alone NegCtrl (n={_surv_n('ICON7 (GSE140082)', 'Carboplatin + Paclitaxel Alone')})", "status": "Included (Primary Survival Forest)", "url": ic_url},
        {"dataset": "GSE104645 (Okita 2018)", "cancer": "mCRC", "regimens": f"1L Bev+Chemo (n={_surv_n('GSE104645 (Okita 2018)', '1st-Line Bevacizumab + Chemo')}); 1L Chemo NegCtrl (n={_surv_n('GSE104645 (Okita 2018)', '1st-Line Chemotherapy Alone')}); 2L Anti-EGFR NegCtrl (n={_surv_n('GSE104645 (Okita 2018)', '2nd-Line Cetuximab / Panitumumab (Excl. 1L Anti-VEGF & 1L Chemo)')}, post-dedup; {_c104_ov_tot} 1L overlaps excluded)", "status": "Included (Decoded & Registered gid=5316)", "url": u104},
        {"dataset": "GSE72970 (Del Rio 2017)", "cancer": "mCRC", "regimens": f"1L Bev+Chemo (n={_surv_n('GSE72970 (Del Rio 2017)', '1st-Line Bevacizumab + Chemo')}); 1L Chemo NegCtrl (n={_surv_n('GSE72970 (Del Rio 2017)', '1st-Line Chemotherapy Alone')})", "status": "Included (Decoded & Registered gid=5317)", "url": u72},
        {"dataset": "GSE79671 (Urup 2017)", "cancer": "GBM", "regimens": f"Pre-Bevacizumab Combination (n={_surv_n('GSE79671 (Urup 2017)', 'Bevacizumab Combination')})", "status": "Included (Decoded & Registered gid=5319)", "url": u79},
        {"dataset": "Yamauchi 2023 (Figshare 22215760)", "cancer": "HCC", "regimens": f"1st-Line Lenvatinib Monotherapy (n={_surv_n('Yamauchi 2023 (HCC)', '1st-Line Lenvatinib Monotherapy')}, FGFR-Covering Reverse Test)", "status": "Included (Decoded & Registered gid=5315)", "url": uyam},
        {"dataset": "CheckMate 009/010/025 (Braun 2020)", "cancer": "ccRCC", "regimens": f"Nivolumab NegCtrl (n={_surv_n('CheckMate 009/010/025', 'Nivolumab Monotherapy')}); Everolimus NegCtrl (n={_surv_n('CheckMate 025', 'Everolimus Monotherapy')})", "status": "Included (Primary Survival Forest)", "url": cm_url},
        {"dataset": "TCGA GDC Anti-VEGF Treated Cohorts", "cancer": f"{_tcga_k} Cancers (KIRC, LIHC, OV, GBM, LGG, COAD/READ, KIRP, LUAD, SARC)", "regimens": f"Non-FGFR Anti-VEGF (n={_tcga_n} across {_tcga_k} cohorts)", "status": "Included (Primary Survival Forest)", "url": tcga_url},
        {"dataset": "STORM Phase III (GSE109211)", "cancer": "HCC", "regimens": "Sorafenib (n=67); Placebo NegCtrl (n=73)", "status": "Included in Binary Non-Response Meta-Analysis (No Time-to-Event in GEO; gid=5318)", "url": u109},
        {"dataset": "NAXIVA Phase II (GSE281304)", "cancer": "ccRCC", "regimens": "Neoadjuvant Axitinib (n=13)", "status": "Included in Binary Non-Response Meta-Analysis (No Time-to-Event in GEO; gid=2435)", "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE281304"},
        {"dataset": "Novartis PDXE (Gao 2015)", "cancer": "Pan-Cancer PDX", "regimens": "Infigratinib / BGJ398 Selective FGFR1-3i (n=181 PDX models)", "status": "Included in Binary Non-Response Reverse Test (gid=5312)", "url": "https://www.nature.com/articles/nm.3954"},
        {"dataset": "GSE293952 (MSK ccRCC IO+TKI)", "cancer": "ccRCC", "regimens": "Pre-treatment Lenva+Pembro (n=42) & Axi/Cabo+IO (n=19)", "status": "RNA Decoded & Registered (gid=5320); Included in Partial Correlation & VIF Matrix (Individual PFS/IMDC not publicly deposited in Cancer Cell 2026 Table S3)", "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293952"},
        {"dataset": "GSE235863 (HCC Lenva+Anti-PD-1)", "cancer": "HCC", "regimens": "Lenvatinib + Anti-PD-1", "status": "Excluded: Bulk RNA-seq is post-treatment surgical resection; pre-treatment scRNA-seq is sorted CD45+ immune cells only", "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE235863"},
        {"dataset": "GSE65615 (ccRCC Sunitinib)", "cancer": "ccRCC", "regimens": "Sunitinib", "status": "Excluded: Post-sunitinib nephrectomy samples without individual survival time", "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65615"},
        {"dataset": "GSE196576 (CALGB 80405 mCRC)", "cancer": "mCRC", "regimens": "Bevacizumab vs Cetuximab + Chemo", "status": "Excluded: Individual treatment arm and survival require controlled dbGaP phs000259 access", "url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE196576"},
        {"dataset": "CLEAR / REFLECT / IMmotion151 / COMPARZ", "cancer": "ccRCC / HCC", "regimens": "Lenvatinib+Pembro, Lenvatinib, Atezo+Bev, Pazopanib/Sunitinib", "status": "Excluded: Controlled-access EGA / sponsor portals (no public individual RNA+PFS)", "url": "https://ega-archive.org/"},
    ])
    cand_audit.to_csv(META_DIR / "TABLE_CANDIDATE_COHORT_AUDIT.tsv", sep="\t", index=False)

    # =========================================================================
    # 5. Publication-Grade Multi-Group Forest Plot (`FIG_FGFR1_META_FOREST.pdf` & `.png`)
    # =========================================================================
    plot_forest_figure(df_surv, df_meta_sum, df_bin, df_bin_meta, pooled_lookup, interactions, lock_spec)

    print("\n=== PER-COHORT CONTINUOUS HR SUMMARY (LOCKED FRS2 PHOSPHORYLATION vs FGFR1 mRNA) ===")
    cols_p = ["group_code", "study_name", "cancer_type", "regimen", "n_patients", "n_events",
              "pred_frs2_hr_per_sd", "pred_frs2_ci95_lo", "pred_frs2_ci95_hi", "pred_frs2_p",
              "fgfr1_mrna_hr_per_sd", "fgfr1_mrna_p", "cv5_transcriptome_cox_hr", "posctrl_pred_vegfr_hr_per_sd"]
    print(df_surv[cols_p].to_string(index=False))

    print("\n=== POOLED RANDOM-EFFECTS META-ANALYSIS SUMMARY ===")
    print(df_meta_sum[["cohort_stratum", "readout_or_control", "k_cohorts", "n_patients_total",
                       "pooled_hr_random_effects", "ci95_lo_re", "ci95_hi_re", "p_random_effects", "heterogeneity_I2_pct"]].to_string(index=False))

    print("\n=== SUBGROUP INTERACTION TESTS ===")
    print(json.dumps(interactions, indent=2))

    print("\n=== BINARY NON-RESPONSE SUPPLEMENT ===")
    print(df_bin[["group_code", "study_name", "regimen", "n_evaluable", "n_non_responders",
                  "pred_frs2_nonresp_or_per_sd", "pred_frs2_or_p", "pred_frs2_nonresp_auroc",
                  "fgfr1_mrna_nonresp_or_per_sd", "fgfr1_mrna_or_p"]].to_string(index=False))
    print(f"\n[Step 8 COMPLETE in {time.time()-t0:.1f}s]", flush=True)
    return 0


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.3f}" if p >= 0.01 else f"{p:.4f}"


def plot_forest_figure(
    df_surv: pd.DataFrame,
    df_meta_sum: pd.DataFrame,
    df_bin: pd.DataFrame,
    df_bin_meta: pd.DataFrame,
    pooled_lookup: Dict[Tuple[str, str], Dict[str, Any]],
    interactions: Dict[str, Any],
    lock_spec: Dict[str, Any],
) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
    })

    fig = plt.figure(figsize=(16.2, 13.8), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.85, 1.0], height_ratios=[1.55, 1.0], wspace=0.22, hspace=0.26)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_ctrl = fig.add_subplot(gs[0, 1])
    ax_bin = fig.add_subplot(gs[1, 1])

    # -------------------------------------------------------------------------
    # Panel A (Left): Full 26-Cohort Uniform Forest Plot (Predicted FRS2 Phosphorylation vs FGFR1 mRNA)
    # -------------------------------------------------------------------------
    rows_plot: List[Dict[str, Any]] = []

    def append_section(header_txt: str, sub: pd.DataFrame, pooled_key: Optional[str], color_hex: str) -> None:
        rows_plot.append({"type": "header", "label": header_txt, "color": color_hex})
        for _, r in sub.iterrows():
            rows_plot.append({
                "type": "cohort",
                "label": f"{r['study_name']} — {r['regimen']} ({r['cancer_type']})",
                "n_txt": f"{int(r['n_patients'])} ({int(r['n_events'])})",
                "hr_p": float(r["pred_frs2_hr_per_sd"]),
                "lo_p": float(r["pred_frs2_ci95_lo"]),
                "hi_p": float(r["pred_frs2_ci95_hi"]),
                "p_p": float(r["pred_frs2_p"]),
                "hr_m": float(r["fgfr1_mrna_hr_per_sd"]),
                "lo_m": float(r["fgfr1_mrna_ci95_lo"]),
                "hi_m": float(r["fgfr1_mrna_ci95_hi"]),
                "p_m": float(r["fgfr1_mrna_p"]),
                "color": color_hex,
            })
        if pooled_key is not None:
            mp = pooled_lookup[(pooled_key, "Predicted FRS2 Phosphorylation (CPTAC-Locked)")]
            mm = pooled_lookup[(pooled_key, "FGFR1 mRNA (Transcript Control)")]
            rows_plot.append({
                "type": "diamond",
                "label": f"Random-Effects Pooled (k={mp['k']}, I²={mp['I2_pct']:.0f}%)",
                "n_txt": f"{int(sub['n_patients'].sum())} ({int(sub['n_events'].sum())})",
                "hr_p": mp["est_re"], "lo_p": mp["ci_lo_re"], "hi_p": mp["ci_hi_re"], "p_p": mp["p_re"],
                "hr_m": mm["est_re"], "lo_m": mm["ci_lo_re"], "hi_m": mm["ci_hi_re"], "p_m": mm["p_re"],
                "color": color_hex,
            })

    s_a1 = df_surv[df_surv["group_code"] == "A1_Trial_AntiVEGF"]
    s_a2 = df_surv[df_surv["group_code"] == "A2_TCGA_AntiVEGF"]
    s_b = df_surv[df_surv["group_code"] == "B_FGFR_Covered"]
    s_c = df_surv[df_surv["group_code"] == "C_NegCtrl"]

    append_section("A1. Clinical Trials & Series: Non-FGFR Anti-VEGF Regimens", s_a1, "Prospective_Trials_NonFGFR_AntiVEGF (k=9)", "#B22222")
    append_section("A2. TCGA Pre-Treatment Primary Tumors: Non-FGFR Anti-VEGF", s_a2, "TCGA_RealWorld_NonFGFR_AntiVEGF (k=9)", "#CD5C5C")

    # Add combined k=18 all non-FGFR anti-VEGF diamond
    mp_all = pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")]
    mm_all = pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "FGFR1 mRNA (Transcript Control)")]
    s_a_all = pd.concat([s_a1, s_a2], ignore_index=True)
    rows_plot.append({
        "type": "diamond",
        "label": f"ALL Non-FGFR Anti-VEGF Combined (k={mp_all['k']}, I²={mp_all['I2_pct']:.0f}%)",
        "n_txt": f"{int(s_a_all['n_patients'].sum())} ({int(s_a_all['n_events'].sum())})",
        "hr_p": mp_all["est_re"], "lo_p": mp_all["ci_lo_re"], "hi_p": mp_all["ci_hi_re"], "p_p": mp_all["p_re"],
        "hr_m": mm_all["est_re"], "lo_m": mm_all["ci_lo_re"], "hi_m": mm_all["ci_hi_re"], "p_m": mm_all["p_re"],
        "color": "#8B0000",
    })

    append_section("B. FGFR-Covering Regimen (Reverse Test: Lenvatinib)", s_b, None, "#1B7837")
    append_section("C. Non-Anti-VEGF Negative Control Regimens", s_c, "Negative_Controls_NonAntiVEGF (k=7)", "#4D4D4D")

    total_rows = len(rows_plot)
    y_positions = np.arange(total_rows, 0, -1, dtype=float)

    ax_main.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=1)
    ax_main.axvspan(0.0, math.log(4.5), color="#FFF5F5", alpha=0.45, zorder=0)
    ax_main.axvspan(math.log(0.25), 0.0, color="#F3FBF5", alpha=0.45, zorder=0)

    x_min_plot, x_max_plot = math.log(0.24), math.log(4.3)
    for y_pos, item in zip(y_positions, rows_plot):
        rtype = item["type"]
        if rtype == "header":
            ax_main.text(math.log(0.032), y_pos, item["label"], fontweight="bold", fontsize=8.6, color=item["color"], va="center")
            ax_main.axhline(y_pos - 0.45, color="#E0E0E0", linewidth=0.6)
            continue

        is_diam = rtype == "diamond"
        if is_diam:
            ax_main.axhspan(y_pos - 0.44, y_pos + 0.44, color="#F4F6F9", zorder=0.5)

        ax_main.text(math.log(0.034), y_pos, item["label"], fontweight="bold" if is_diam else "normal",
                     fontsize=8.0 if is_diam else 7.6, color="#111111", va="center")
        ax_main.text(math.log(0.205), y_pos, item["n_txt"], fontweight="bold" if is_diam else "normal",
                     fontsize=7.4, color="#333333", va="center", ha="right")

        # Plot FGFR1 mRNA (gray open circle, slightly below center)
        if np.isfinite(item["hr_m"]) and np.isfinite(item["lo_m"]) and np.isfinite(item["hi_m"]):
            xm = math.log(item["hr_m"])
            lom = max(x_min_plot, math.log(item["lo_m"]))
            him = min(x_max_plot, math.log(item["hi_m"]))
            ax_main.plot([lom, him], [y_pos - 0.16, y_pos - 0.16], color="#9AA0A6", linewidth=1.0, zorder=2)
            ax_main.scatter([np.clip(xm, x_min_plot, x_max_plot)], [y_pos - 0.16], s=22 if not is_diam else 34,
                            facecolors="white", edgecolors="#7F868D", linewidths=1.1, marker="o" if not is_diam else "D", zorder=3)

        # Plot Locked Predicted FRS2 Phosphorylation (solid colored square or diamond, slightly above center)
        if np.isfinite(item["hr_p"]) and np.isfinite(item["lo_p"]) and np.isfinite(item["hi_p"]):
            xp = math.log(item["hr_p"])
            lop = max(x_min_plot, math.log(item["lo_p"]))
            hip = min(x_max_plot, math.log(item["hi_p"]))
            y_off = y_pos + 0.15
            if is_diam:
                dx = [lop, np.clip(xp, x_min_plot, x_max_plot), hip, np.clip(xp, x_min_plot, x_max_plot)]
                dy = [y_off, y_off + 0.20, y_off, y_off - 0.20]
                ax_main.fill(dx, dy, color=item["color"], alpha=0.92, zorder=4)
            else:
                ax_main.plot([lop, hip], [y_off, y_off], color=item["color"], linewidth=1.45, zorder=3)
                ax_main.scatter([np.clip(xp, x_min_plot, x_max_plot)], [y_off], s=30, color=item["color"], marker="s", zorder=4)

            txt_hr = f"{item['hr_p']:.2f} ({item['lo_p']:.2f}–{item['hi_p']:.2f}), P={_fmt_p(item['p_p'])}"
            ax_main.text(math.log(4.65), y_pos, txt_hr, fontweight="bold" if is_diam else "normal",
                         fontsize=7.35, color=item["color"] if is_diam else "#1A1A1A", va="center")

    ticks_hr = [0.25, 0.5, 1.0, 2.0, 4.0]
    ax_main.set_xticks([math.log(v) for v in ticks_hr])
    ax_main.set_xticklabels([str(v) for v in ticks_hr], fontsize=8.2)
    ax_main.set_xlim(math.log(0.03), math.log(19.5))
    ax_main.set_ylim(0.2, total_rows + 1.6)
    ax_main.set_yticks([])
    for sp in ("top", "left", "right"):
        ax_main.spines[sp].set_visible(False)
    ax_main.text(math.log(0.034), total_rows + 0.9, "Cohort — Regimen (Cancer)", fontweight="bold", fontsize=8.3)
    ax_main.text(math.log(0.205), total_rows + 0.9, "N (Events)", fontweight="bold", fontsize=8.0, ha="right")
    ax_main.text(math.log(4.65), total_rows + 0.9, "FRS2 Phospho HR per SD (95% CI)", fontweight="bold", fontsize=8.0)
    ax_main.set_xlabel("Continuous Cox Hazard Ratio per 1 SD (← Favorable Survival | Faster Progression →)", fontweight="bold")
    ax_main.set_title(
        f"a  Uniform Multi-Cohort Survival Meta-Analysis (CPTAC-Locked FRS2 Phosphorylation, 42 Sites)\n"
        f"    Subgroup Interaction: Anti-VEGF vs Lenvatinib P = {_fmt_p(interactions['All_AntiVEGF_vs_Lenvatinib_P'])} | "
        f"Anti-VEGF vs Negative Controls P = {_fmt_p(interactions['All_AntiVEGF_vs_NegativeControls_P'])}",
        loc="left", fontweight="bold", fontsize=9.5, pad=8,
    )
    leg_handles = [
        mpatches.Patch(color="#B22222", label="Predicted FRS2 Phosphorylation (Non-FGFR Anti-VEGF)"),
        mpatches.Patch(color="#1B7837", label="Predicted FRS2 Phosphorylation (FGFR-Covering Lenvatinib)"),
        mpatches.Patch(color="#4D4D4D", label="Predicted FRS2 Phosphorylation (Non-Anti-VEGF Negative Controls)"),
        plt.Line2D([0], [0], marker="o", color="#9AA0A6", markerfacecolor="white", markeredgecolor="#7F868D", label="FGFR1 mRNA Control (Same Patients)"),
    ]
    ax_main.legend(handles=leg_handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    # -------------------------------------------------------------------------
    # Panel B (Top Right): Four Mandatory Controls Head-to-Head on Non-FGFR Anti-VEGF Cohorts
    # -------------------------------------------------------------------------
    ctrl_items = [
        ("Predicted FRS2 Phospho\n(Non-FGFR Anti-VEGF Trials, k=9)",
         pooled_lookup[("Prospective_Trials_NonFGFR_AntiVEGF (k=9)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")], "#B22222"),
        ("Predicted FRS2 Phospho\n(All Non-FGFR Anti-VEGF, k=18)",
         pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")], "#8B0000"),
        ("Control 1a: FGFR1 mRNA\n(All Non-FGFR Anti-VEGF, k=18)",
         pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "FGFR1 mRNA (Transcript Control)")], "#7F868D"),
        ("Control 1b: FRS2 mRNA\n(All Non-FGFR Anti-VEGF, k=18)",
         pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "FRS2 mRNA (Parent Transcript Control)")], "#9AA0A6"),
        ("Control 1c: Substrate mRNA\n(All Non-FGFR Anti-VEGF, k=18)",
         pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "Substrate-Gene mRNA Activity")], "#8C969E"),
        ("Control 2a: Full-RNA Cox\n(5-Fold CV Ridge, k=18)",
         pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "Full-Transcriptome Penalized Cox (5-Fold CV)")], "#5C6BC0"),
        ("Control 2b: Full-RNA Cox\n(Out-of-Cohort Zero-Shot, k=18)",
         pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "Full-Transcriptome Penalized Cox (Out-of-Cohort)")], "#3949AB"),
        ("Control 3 (Positive Ctrl):\nPredicted VEGFR Activity (k=18)",
         pooled_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "Positive Control: Predicted VEGFR Kinase Activity")], "#00796B"),
        ("Control 4 (Negative Ctrl):\nNon-Anti-VEGF Regimens (k=7)",
         pooled_lookup[("Negative_Controls_NonAntiVEGF (k=7)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")], "#4D4D4D"),
        ("Reverse Test (FGFR-Covered):\n1st-Line Lenvatinib HCC (n=39)",
         pooled_lookup[("FGFR_Covering_ReverseTest_Lenvatinib (k=1)", "Predicted FRS2 Phosphorylation (CPTAC-Locked)")], "#1B7837"),
    ]

    yc = np.arange(len(ctrl_items), 0, -1, dtype=float)
    ax_ctrl.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    for yv, (clbl, mres, col_c) in zip(yc, ctrl_items):
        if np.isfinite(mres["est_re"]):
            xv = math.log(mres["est_re"])
            lov = math.log(mres["ci_lo_re"])
            hiv = math.log(mres["ci_hi_re"])
            ax_ctrl.plot([lov, hiv], [yv, yv], color=col_c, linewidth=2.0)
            ax_ctrl.scatter([xv], [yv], s=48, color=col_c, marker="D", zorder=4)
            ax_ctrl.text(math.log(2.15), yv, f"{mres['est_re']:.2f} ({mres['ci_lo_re']:.2f}–{mres['ci_hi_re']:.2f}), P={_fmt_p(mres['p_re'])}",
                         fontsize=7.3, va="center", fontweight="bold" if "FRS2 Phospho" in clbl or "Positive" in clbl or "Reverse" in clbl else "normal", color=col_c)
    ax_ctrl.set_yticks(yc)
    ax_ctrl.set_yticklabels([x[0] for x in ctrl_items], fontsize=7.6)
    t_c = [0.4, 0.7, 1.0, 1.4, 2.0]
    ax_ctrl.set_xticks([math.log(v) for v in t_c])
    ax_ctrl.set_xticklabels([str(v) for v in t_c], fontsize=8.0)
    ax_ctrl.set_xlim(math.log(0.32), math.log(5.2))
    for sp in ("top", "right"):
        ax_ctrl.spines[sp].set_visible(False)
    ax_ctrl.set_xlabel("Pooled Random-Effects HR per 1 SD", fontweight="bold")
    ax_ctrl.set_title("b  Pooled Meta-Analysis: Primary Readout vs Four Mandatory Controls", loc="left", fontweight="bold", fontsize=9.3)

    # -------------------------------------------------------------------------
    # Panel C (Bottom Right): Objective Non-Response Supplement (Response-Only Trials & PDX Reverse Test)
    # -------------------------------------------------------------------------
    key_bin_names = [
        ("STORM Phase III (GSE109211)", "Sorafenib"),
        ("NAXIVA Phase II (GSE281304)", "Neoadjuvant Axitinib"),
        ("GSE104645 (Okita 2018)", "1st-Line Bevacizumab + Chemo"),
        ("GSE72970 (Del Rio 2017)", "1st-Line Bevacizumab + Chemo"),
        ("GSE79671 (Urup 2017)", "Bevacizumab Combination"),
        ("Yamauchi 2023 (HCC)", "1st-Line Lenvatinib Monotherapy"),
        ("Novartis PDXE (Gao 2015)", "Infigratinib (BGJ398, Pan-FGFRi)"),
        ("STORM Phase III (GSE109211)", "Placebo"),
    ]
    b_plot_rows = []
    for sn, rn in key_bin_names:
        hit = df_bin[(df_bin["study_name"] == sn) & (df_bin["regimen"] == rn)]
        if not hit.empty:
            b_plot_rows.append(hit.iloc[0])
    yb = np.arange(len(b_plot_rows), 0, -1, dtype=float)
    ax_bin.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    b_lbls = []
    for yv, rb in zip(yb, b_plot_rows):
        gc = rb["group_code"]
        col_b = "#B22222" if gc == "A1_Trial_AntiVEGF" else ("#1B7837" if gc == "B_FGFR_Covered" else "#4D4D4D")
        b_lbls.append(f"{rb['study_name']}\n{rb['regimen']} (n={int(rb['n_evaluable'])})")
        if np.isfinite(rb["pred_frs2_nonresp_or_per_sd"]):
            xb = np.clip(math.log(rb["pred_frs2_nonresp_or_per_sd"]), math.log(0.18), math.log(5.5))
            lob = max(math.log(0.18), math.log(rb["pred_frs2_or_ci95_lo"]))
            hib = min(math.log(5.5), math.log(rb["pred_frs2_or_ci95_hi"]))
            ax_bin.plot([lob, hib], [yv + 0.12, yv + 0.12], color=col_b, linewidth=1.6)
            ax_bin.scatter([xb], [yv + 0.12], s=34, color=col_b, marker="s", zorder=4)
            ax_bin.text(math.log(5.9), yv, f"OR={rb['pred_frs2_nonresp_or_per_sd']:.2f}, AUC={rb['pred_frs2_nonresp_auroc']:.2f} (P={_fmt_p(rb['pred_frs2_or_p'])})",
                        fontsize=7.2, va="center", color=col_b, fontweight="bold" if gc != "C_NegCtrl" else "normal")
        if np.isfinite(rb["fgfr1_mrna_nonresp_or_per_sd"]):
            xm = np.clip(math.log(rb["fgfr1_mrna_nonresp_or_per_sd"]), math.log(0.18), math.log(5.5))
            ax_bin.scatter([xm], [yv - 0.14], s=22, facecolors="white", edgecolors="#7F868D", marker="o", zorder=3)

    ax_bin.set_yticks(yb)
    ax_bin.set_yticklabels(b_lbls, fontsize=7.3)
    tb = [0.25, 0.5, 1.0, 2.0, 4.0]
    ax_bin.set_xticks([math.log(v) for v in tb])
    ax_bin.set_xticklabels([str(v) for v in tb], fontsize=8.0)
    ax_bin.set_xlim(math.log(0.16), math.log(22.0))
    for sp in ("top", "right"):
        ax_bin.spines[sp].set_visible(False)
    ax_bin.set_xlabel("Non-Response Odds Ratio per 1 SD (OR > 1: Therapy Resistance)", fontweight="bold")
    ax_bin.set_title("c  Objective Non-Response Supplement (Response-Only Trials & In Vivo FGFRi PDX)", loc="left", fontweight="bold", fontsize=9.3)

    fig.savefig(META_DIR / "FIG_FGFR1_META_FOREST.pdf", bbox_inches="tight")
    fig.savefig(META_DIR / "FIG_FGFR1_META_FOREST.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Forest Plot] {META_DIR / 'FIG_FGFR1_META_FOREST.pdf'} & .png", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
