#!/usr/bin/env python3
"""Evaluates retrospective survival and regimen-selection performance across renal cell carcinoma clinical trials testing avelumab plus axitinib, sunitinib, atezolizumab plus bevacizumab, and nivolumab. Computes stratified concordance indices, out-of-fold cutpoint validation in JAVELIN Renal 101, and inverse-variance weighted meta-analysis while keeping single-arm CheckMate cohorts separated from randomized CheckMate 025."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive
import os, math, sys, warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import h5py
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats
warnings.filterwarnings('ignore')
PKG_ROOT = Path(os.environ.get('REPRO_PKG_ROOT', Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get('REPRO_DATA_DIR', PKG_ROOT / 'data'))
EXP_DIR = Path(os.environ.get('REPRO_OUT_DIR', PKG_ROOT / 'output'))
(EXP_DIR / 'tables').mkdir(parents=True, exist_ok=True)
(EXP_DIR / '_work_cache').mkdir(parents=True, exist_ok=True)
_SHARED_DIR = str(Path(__file__).resolve().parents[3] / "_shared")
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)
from fast_stratified_cox import fit_stratified_cox_fast, dersimonian_laird_meta as _dl_meta

JAVELIN_LOCKED_ABS_CUTPOINT_BULK = 0.5144305

MOTZER_ANGIO_26 = [
    "NRARP", "RAMP2", "ARHGEF15", "VIP", "NRXN3", "KDR", "SMAD6", "KCNAB1", "CALCRL",
    "NOTCH4", "AQP1", "RAMP3", "TEK", "FLT1", "GATA2", "CACNB2", "ECSCR", "GJA5",
    "ENPP2", "CASQ2", "PTPRB", "TBX2", "ATP1A2", "CD34", "HEY2", "EDNRB",
]
MOTZER_IMMUNO_26 = [
    "CCL5", "CD2", "CD244", "CD247", "CD3E", "CD3G", "CD6", "CD8B", "CD96",
    "CST7", "EOMES", "GFI1", "GPR18", "GRAP2", "IL7R", "ITK", "KCNA3", "KLRD1",
    "NLRC3", "PRF1", "PSTPIP1", "SH2D1A", "SIT1", "THEMIS", "TRAT1", "XCL2",
]
IMMOTION_ANGIO_6 = ["VEGFA", "KDR", "ESM1", "PECAM1", "ANGPTL4", "CD34"]
IMMOTION_TEFF_5 = ["CD8A", "EOMES", "PRF1", "IFNG", "CD274"]


def _count_comparable_pairs(t: np.ndarray, e: np.ndarray) -> float:
    ord_g = np.argsort(t, kind="mergesort")
    t_s, e_s = t[ord_g], e[ord_g]
    ev_pos = np.flatnonzero(e_s == 1)
    if len(ev_pos) == 0:
        return 0.0
    right_pos = np.searchsorted(t_s, t_s[ev_pos], side="right")
    left_pos = np.searchsorted(t_s, t_s[ev_pos], side="left")
    n_strictly_gt = len(t_s) - right_pos
    c_prefix = np.concatenate([[0], np.cumsum(e_s == 0)])
    n_tied_cens = c_prefix[right_pos] - c_prefix[left_pos]
    return float(np.sum(n_strictly_gt + n_tied_cens))


def compute_stratified_concordance(
    t: np.ndarray,
    e: np.ndarray,
    risk: np.ndarray,
    strata: Optional[np.ndarray] = None,
    arm: Optional[np.ndarray] = None,
    require_two_arms: bool = False,
) -> float:
    """Compute exact Harrell's C-index strictly within strata (weighted by comparable pairs).

    Never forms cross-stratum pairs; when `require_two_arms=True`, excludes single-arm strata
    (e.g., CheckMate 009/010) so they cannot dilute or contaminate randomized CheckMate 025.
    """
    t = np.asarray(t, dtype=np.float64)
    e = np.asarray(e, dtype=np.int32)
    risk = np.asarray(risk, dtype=np.float64)
    if strata is None:
        groups = [np.arange(len(t), dtype=np.int64)]
    else:
        st_arr = np.asarray(strata)
        groups = [np.flatnonzero(st_arr == sv) for sv in np.unique(st_arr)]

    num_pairs = 0.0
    c_weighted = 0.0
    for g in groups:
        if len(g) < 5 or int(e[g].sum()) < 2:
            continue
        if require_two_arms and arm is not None and len(np.unique(arm[g])) < 2:
            continue
        if strata is not None and float(np.std(risk[g])) <= 1e-12:
            continue
        n_pairs_g = _count_comparable_pairs(t[g], e[g])
        if n_pairs_g <= 0.0:
            continue
        try:
            cg = float(concordance_index(t[g], -risk[g], e[g]))
        except (ValueError, ZeroDivisionError):
            continue
        c_weighted += cg * n_pairs_g
        num_pairs += n_pairs_g
    return float(c_weighted / num_pairs) if num_pairs > 0.0 else float("nan")


def eval_single_regimen_survival(
    t: np.ndarray,
    e: np.ndarray,
    score: np.ndarray,
    cutpoint: Optional[float] = None,
    strata: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0, 1]) & np.isfinite(score)
    t, e, x = t[ok].astype(np.float64), e[ok].astype(np.int32), score[ok].astype(np.float64)
    st_ok = None if strata is None else np.asarray(strata)[ok]
    is_stratified = (st_ok is not None) and (len(np.unique(st_ok)) > 1)
    if len(t) < 15 or e.sum() < 6 or np.std(x, ddof=1) < 1e-7:
        return {"valid": False}
    xs = (x / np.std(x, ddof=1))[:, None]
    m = fit_stratified_cox_fast(t, e, xs, strata=st_ok, compute_cindex=True)
    m0 = fit_stratified_cox_fast(t, e, np.zeros_like(xs), strata=st_ok, l2_reg=1.0, max_iter=1, compute_cindex=False)
    lrt_chi2 = max(0.0, 2.0 * float(m["ll"] - m0["ll"]))
    lrt_p = float(stats.chi2.sf(lrt_chi2, df=1))
    b, se = float(m["beta"][0]), float(m["se"][0])
    c_strat = compute_stratified_concordance(t, e, xs[:, 0] * b, strata=st_ok)

    cut = float(np.median(x)) if cutpoint is None else float(cutpoint)
    hi = x >= cut
    lo = ~hi
    med_hi, med_lo, lr_p, km_hr, km_lo, km_hi = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    if hi.sum() >= 5 and lo.sum() >= 5:
        mk = fit_stratified_cox_fast(t, e, hi.astype(np.float64)[:, None], strata=st_ok, compute_cindex=False)
        bk, sek = float(mk["beta"][0]), float(mk["se"][0])
        km_hr = math.exp(bk)
        km_lo = math.exp(bk - 1.959964 * sek)
        km_hi = math.exp(bk + 1.959964 * sek)
        if is_stratified:
            med_hi, med_lo = np.nan, np.nan
            lr_p = float(mk["p"][0])
        else:
            med_hi = float(KaplanMeierFitter().fit(t[hi], e[hi]).median_survival_time_)
            med_lo = float(KaplanMeierFitter().fit(t[lo], e[lo]).median_survival_time_)
            lr_p = float(logrank_test(t[hi], t[lo], event_observed_A=e[hi], event_observed_B=e[lo]).p_value)

    return {
        "valid": True,
        "stratification": "trial_stratified" if is_stratified else "single_trial",
        "n": int(len(t)),
        "events": int(e.sum()),
        "log_hr_per_sd": b,
        "se_log_hr": se,
        "hr_per_sd": round(math.exp(b), 4),
        "ci95_lo": round(math.exp(b - 1.959964 * se), 4),
        "ci95_hi": round(math.exp(b + 1.959964 * se), 4),
        "wald_p": float(m["p"][0]),
        "lrt_p": lrt_p,
        "c_index": round(c_strat, 4) if math.isfinite(c_strat) else np.nan,
        "cutpoint_used": round(cut, 5),
        "n_high": int(hi.sum()),
        "events_high": int(e[hi].sum()),
        "median_high_months": (np.nan if is_stratified else (round(med_hi, 2) if math.isfinite(med_hi) else np.inf)),
        "n_low": int(lo.sum()),
        "events_low": int(e[lo].sum()),
        "median_low_months": (np.nan if is_stratified else (round(med_lo, 2) if math.isfinite(med_lo) else np.inf)),
        "hr_high_vs_low": round(km_hr, 4) if math.isfinite(km_hr) else np.nan,
        "hr_hl_ci95_lo": round(km_lo, 4) if math.isfinite(km_lo) else np.nan,
        "hr_hl_ci95_hi": round(km_hi, 4) if math.isfinite(km_hi) else np.nan,
        "logrank_p": lr_p,
    }


def eval_regimen_selection(
    t: np.ndarray,
    e: np.ndarray,
    regimen_exp: np.ndarray,
    score_vec: np.ndarray,
    cutpoint: Optional[float] = None,
    higher_favors_control_monotherapy: bool = True,
    strata: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0, 1]) & np.isin(regimen_exp, [0, 1]) & np.isfinite(score_vec)
    t, e, a, raw_x = t[ok].astype(np.float64), e[ok].astype(np.int32), regimen_exp[ok].astype(np.float64), score_vec[ok].astype(np.float64)
    st_ok = None if strata is None else np.asarray(strata)[ok]
    is_stratified = (st_ok is not None) and (len(np.unique(st_ok)) > 1)
    s_sel = -raw_x if higher_favors_control_monotherapy else raw_x
    cut_raw = float(np.median(raw_x)) if cutpoint is None else float(cutpoint)
    if cutpoint is None and higher_favors_control_monotherapy:
        combo_mask = (-raw_x) >= float(np.median(-raw_x))
    elif cutpoint is None and not higher_favors_control_monotherapy:
        combo_mask = raw_x >= float(np.median(raw_x))
    else:
        combo_mask = (raw_x <= cut_raw) if higher_favors_control_monotherapy else (raw_x >= cut_raw)

    ss = s_sel / np.std(s_sel, ddof=1)
    X_mi = np.column_stack([a, ss, ss * a])
    mi = fit_stratified_cox_fast(t, e, X_mi, strata=st_ok, compute_cindex=True)
    m_noint = fit_stratified_cox_fast(t, e, np.column_stack([a, ss]), strata=st_ok, compute_cindex=False)
    lrt_stat = max(0.0, 2.0 * float(mi["ll"] - m_noint["ll"]))
    lrt_p = float(stats.chi2.sf(lrt_stat, df=1))
    bi, sei = float(mi["beta"][2]), float(mi["se"][2])
    c_mi_strat = compute_stratified_concordance(t, e, X_mi @ mi["beta"], strata=st_ok, arm=a, require_two_arms=False)

    gb = combo_mask.astype(np.float64)
    mi_bin = fit_stratified_cox_fast(t, e, np.column_stack([a, gb, gb * a]), strata=st_ok, compute_cindex=False)

    strata_out = {}
    for st_key, msk in [("Low_VEGFR_or_Combo_Preferred", combo_mask), ("High_VEGFR_or_Monotherapy_Sufficient", ~combo_mask)]:
        ts, es, as_ = t[msk], e[msk], a[msk]
        sts = None if st_ok is None else st_ok[msk]
        t1 = as_ == 1
        t0 = as_ == 0
        if t1.sum() >= 5 and t0.sum() >= 5:
            cs = fit_stratified_cox_fast(ts, es, as_[:, None], strata=sts, compute_cindex=True)
            bs, ses = float(cs["beta"][0]), float(cs["se"][0])
            if is_stratified:
                # Never pool single-arm trials (e.g., CheckMate 009/010) into randomized CheckMate 025 KM medians or C-index.
                med1 = np.nan
                med0 = np.nan
                lr = float(cs["p"][0])
                c_sub = compute_stratified_concordance(ts, es, as_ * bs, strata=sts, arm=as_, require_two_arms=True)
            else:
                med1 = float(KaplanMeierFitter().fit(ts[t1], es[t1]).median_survival_time_)
                med0 = float(KaplanMeierFitter().fit(ts[t0], es[t0]).median_survival_time_)
                lr = float(logrank_test(ts[t1], ts[t0], event_observed_A=es[t1], event_observed_B=es[t0]).p_value)
                c_sub = compute_stratified_concordance(ts, es, as_ * bs, strata=None, arm=as_, require_two_arms=False)
            strata_out[st_key] = {
                "n_total": int(len(ts)),
                "n_exp": int(t1.sum()),
                "events_exp": int(es[t1].sum()),
                "median_exp_months": (np.nan if is_stratified else (round(med1, 2) if math.isfinite(med1) else np.inf)),
                "n_ctrl": int(t0.sum()),
                "events_ctrl": int(es[t0].sum()),
                "median_ctrl_months": (np.nan if is_stratified else (round(med0, 2) if math.isfinite(med0) else np.inf)),
                "hr_exp_vs_ctrl": round(math.exp(bs), 4),
                "ci95_lo": round(math.exp(bs - 1.959964 * ses), 4),
                "ci95_hi": round(math.exp(bs + 1.959964 * ses), 4),
                "logrank_p": lr,
                "wald_p": float(cs["p"][0]),
                "c_index": round(c_sub, 4) if math.isfinite(c_sub) else np.nan,
            }
        else:
            strata_out[st_key] = {"n_total": int(len(ts))}

    return {
        "stratification": "trial_stratified" if is_stratified else "single_trial",
        "n_total": int(len(t)),
        "events_total": int(e.sum()),
        "cutpoint_value": round(cut_raw, 5),
        "regimen_diff_log_hr": bi,
        "regimen_diff_se": sei,
        "regimen_diff_hr": round(math.exp(bi), 4),
        "regimen_diff_ci95_lo": round(math.exp(bi - 1.959964 * sei), 4),
        "regimen_diff_ci95_hi": round(math.exp(bi + 1.959964 * sei), 4),
        "regimen_diff_p": float(mi["p"][2]),
        "regimen_diff_lrt_p": lrt_p,
        "stratum_regimen_diff_p": float(mi_bin["p"][2]),
        "c_index": round(c_mi_strat, 4) if math.isfinite(c_mi_strat) else np.nan,
        "strata": strata_out,
    }


def run_javelin_cross_validation(
    jav_pt: pd.DataFrame,
    jav_E: np.ndarray,
    jav_Emal: np.ndarray,
    h2j: Dict[str, int],
    jav_motzer: np.ndarray,
    jav_teff: np.ndarray,
) -> pd.DataFrame:
    """Out-of-fold 10-fold & 5-fold stratified cross-validation on JAVELIN Renal 101 (n=726)."""
    t = jav_pt["pfs_months"].to_numpy(dtype=np.float64)
    e = jav_pt["pfs_event"].to_numpy(dtype=np.int32)
    a = jav_pt["arm_indicator"].to_numpy(dtype=np.float64)
    n = len(t)

    # Stratify folds jointly by (regimen x event) with deterministic seed
    strata_key = (a.astype(int) * 2 + e).astype(int)
    cv_rows = []

    j_vegfr = [h2j["KDR"], h2j["FLT1"], h2j["TEK"]]
    j_imminf = [h2j["ITK"], h2j["LCK"], h2j["ZAP70"], h2j["IRAK1"], h2j["RIPK2"]]

    vegfr_bulk = np.mean(jav_E[:, j_vegfr], axis=1)
    vegfr_tum = np.mean(jav_Emal[:, j_vegfr], axis=1)
    comp_bulk = np.mean(jav_E[:, j_imminf], axis=1) - vegfr_bulk
    comp_tum = np.mean(jav_E[:, j_imminf], axis=1) - vegfr_tum

    for k_folds in (10, 5):
        rng = np.random.default_rng(20261129 + k_folds)
        fold_id = np.zeros(n, dtype=int)
        for sv in np.unique(strata_key):
            idx_s = np.flatnonzero(strata_key == sv)
            perm = rng.permutation(idx_s)
            for pos, ii in enumerate(perm):
                fold_id[ii] = pos % k_folds

        # Out-of-fold group assignments and out-of-fold learned empirical Cox regimen-difference score
        oof_grp_vegfr_bulk = np.zeros(n, dtype=bool)
        oof_grp_vegfr_tum = np.zeros(n, dtype=bool)
        oof_grp_comp_bulk = np.zeros(n, dtype=bool)
        oof_grp_comp_tum = np.zeros(n, dtype=bool)
        oof_emp_score = np.zeros(n, dtype=np.float64)
        oof_grp_emp = np.zeros(n, dtype=bool)

        for f in range(k_folds):
            te = fold_id == f
            tr = ~te

            # 1. Fixed biological KDR/FLT1/TEK mean: only training-fold median cutpoint applied to held-out fold
            oof_grp_vegfr_bulk[te] = (-vegfr_bulk[te]) >= float(np.median(-vegfr_bulk[tr]))
            oof_grp_vegfr_tum[te] = (-vegfr_tum[te]) >= float(np.median(-vegfr_tum[tr]))

            # 2. Composite score with training-fold z-standardization & training-fold median cutpoint
            c_tr_b = comp_bulk[tr]
            oof_grp_comp_bulk[te] = comp_bulk[te] >= float(np.median(c_tr_b))
            c_tr_t = comp_tum[tr]
            oof_grp_comp_tum[te] = comp_tum[te] >= float(np.median(c_tr_t))

            # 3. Fully out-of-fold empirical regimen-selection score: fit separate arm-specific Cox slopes on training fold ONLY!
            tr_aa = tr & (a == 1)
            tr_su = tr & (a == 0)
            # Screen 422 enzymes strictly inside training fold: beta_su - beta_aa (higher = sunitinib worse & ave+axi better)
            sd_tr = np.maximum(np.std(jav_E[tr], axis=0, ddof=1), 1e-6)
            Z_tr = jav_E / sd_tr[None, :]
            diff_z = np.zeros(jav_E.shape[1], dtype=np.float64)
            for j_enz in range(jav_E.shape[1]):
                m_aa = fit_stratified_cox_fast(t[tr_aa], e[tr_aa], Z_tr[tr_aa, j_enz:j_enz+1], compute_cindex=False)
                m_su = fit_stratified_cox_fast(t[tr_su], e[tr_su], Z_tr[tr_su, j_enz:j_enz+1], compute_cindex=False)
                if m_aa["converged"] and m_su["converged"]:
                    diff_z[j_enz] = (float(m_su["beta"][0]) - float(m_aa["beta"][0])) / math.sqrt(float(m_su["se"][0])**2 + float(m_aa["se"][0])**2 + 1e-12)
            # Top 5 sunitinib-sensitive (negative diff_z) & top 5 sunitinib-resistant/combo-rescued (positive diff_z) learned strictly in training fold
            pos5 = np.argsort(diff_z)[-5:]
            neg5 = np.argsort(diff_z)[:5]
            tr_sc = np.mean(Z_tr[tr][:, pos5], axis=1) - np.mean(Z_tr[tr][:, neg5], axis=1)
            te_sc = np.mean(Z_tr[te][:, pos5], axis=1) - np.mean(Z_tr[te][:, neg5], axis=1)
            oof_emp_score[te] = te_sc / max(float(np.std(tr_sc, ddof=1)), 1e-6)
            oof_grp_emp[te] = te_sc >= float(np.median(tr_sc))

        m_ang_z = (jav_motzer - float(np.mean(jav_motzer))) / max(float(np.std(jav_motzer, ddof=1)), 1e-8)
        m_tef_z = (jav_teff - float(np.mean(jav_teff))) / max(float(np.std(jav_teff, ddof=1)), 1e-8)
        for label_m, grp_bool, cont_s in [
            ("Zero-Parameter Predicted KDR/FLT1/TEK Kinase Activity (Bulk, Out-of-Fold Median Cut)", oof_grp_vegfr_bulk, -vegfr_bulk),
            ("Zero-Parameter Predicted KDR/FLT1/TEK Kinase Activity (Deconvolved Tumor Compartment, Out-of-Fold Median Cut)", oof_grp_vegfr_tum, -vegfr_tum),
            ("JAVELIN Custom Immune/Inflammatory-minus-VEGFR Score (Bulk, Out-of-Fold Cutpoint)", oof_grp_comp_bulk, comp_bulk),
            ("JAVELIN Custom Immune/Inflammatory-minus-VEGFR Score (With Tumor Compartment VEGFR, Out-of-Fold Cutpoint)", oof_grp_comp_tum, comp_tum),
            ("Fully Out-of-Fold Re-Selected Top-5/Bottom-5 Kinase Score (Strict Training-Fold Feature & Cutpoint Selection)", oof_grp_emp, oof_emp_score),
        ]:
            ss = (cont_s - float(np.mean(cont_s))) / max(float(np.std(cont_s, ddof=1)), 1e-8)
            mi = fit_stratified_cox_fast(t, e, np.column_stack([a, ss, ss * a]), compute_cindex=True)
            gb = grp_bool.astype(float)
            mb = fit_stratified_cox_fast(t, e, np.column_stack([a, gb, gb * a]), compute_cindex=False)
            # Live 1-df nested LRT controlling for Motzer Angio26 + Teff5 main effects & arm interactions (ZERO hardcoded constants)
            m_ni_mot = fit_stratified_cox_fast(t, e, np.column_stack([a, m_ang_z, m_tef_z, m_ang_z * a, m_tef_z * a, ss]), compute_cindex=False)
            m_fl_mot = fit_stratified_cox_fast(t, e, np.column_stack([a, m_ang_z, m_tef_z, m_ang_z * a, m_tef_z * a, ss, ss * a]), compute_cindex=False)
            inc_p_note = float(stats.chi2.sf(max(0.0, 2.0 * (float(m_fl_mot["ll"]) - float(m_ni_mot["ll"]))), df=1))

            for s_tag, msk in [("Combo_Preferred_Group (Out-of-Fold)", grp_bool), ("Sunitinib_Sufficient_Group (Out-of-Fold)", ~grp_bool)]:
                ts, es, as_ = t[msk], e[msk], a[msk]
                t1, t0 = (as_ == 1), (as_ == 0)
                med1 = float(KaplanMeierFitter().fit(ts[t1], es[t1]).median_survival_time_)
                med0 = float(KaplanMeierFitter().fit(ts[t0], es[t0]).median_survival_time_)
                lr = float(logrank_test(ts[t1], ts[t0], event_observed_A=es[t1], event_observed_B=es[t0]).p_value)
                cs = fit_stratified_cox_fast(ts, es, as_[:, None], compute_cindex=True)
                bs, ses = float(cs["beta"][0]), float(cs["se"][0])
                cv_rows.append({
                    "cv_scheme": f"{k_folds}-Fold Stratified Out-of-Fold CV",
                    "selector_description": label_m,
                    "patient_group": s_tag,
                    "n_patients": int(len(ts)),
                    "avelumab_axitinib_n": int(t1.sum()),
                    "avelumab_axitinib_median_pfs_months": round(med1, 2),
                    "sunitinib_n": int(t0.sum()),
                    "sunitinib_median_pfs_months": round(med0, 2),
                    "hr_avelumab_axitinib_vs_sunitinib": round(math.exp(bs), 4),
                    "ci95_lo": round(math.exp(bs - 1.959964 * ses), 4),
                    "ci95_hi": round(math.exp(bs + 1.959964 * ses), 4),
                    "logrank_p": lr,
                    "c_index_within_group": round(float(cs["c_index"]), 4),
                    "oof_stratum_regimen_diff_p": float(mb["p"][2]),
                    "continuous_regimen_diff_p": float(mi["p"][2]),
                    "overall_model_c_index": round(float(mi["c_index"]), 4),
                    "incremental_p_over_motzer_signatures": inc_p_note,
                })
    return pd.DataFrame(cv_rows)


def ivw_meta(log_hrs: Sequence[float], ses: Sequence[float]) -> Dict[str, float]:
    """Compute both inverse-variance fixed-effect (IV-FE) and DerSimonian-Laird random-effects (DL-RE) meta-analysis."""

    res = _dl_meta(log_hrs, ses)
    i2 = float(res.get("i2_pct", float("nan")))
    use_re = math.isfinite(i2) and i2 > 0.0
    return {
        "pooled_hr": round(float(res["hr_fe"]), 4),
        "ci95_lo": round(float(res["ci95_lo_fe"]), 4),
        "ci95_hi": round(float(res["ci95_hi_fe"]), 4),
        "p_value": float(res["p_fe"]),
        "pooled_hr_dl_re": round(float(res["hr_re"]), 4),
        "ci95_lo_dl_re": round(float(res["ci95_lo_re"]), 4),
        "ci95_hi_dl_re": round(float(res["ci95_hi_re"]), 4),
        "p_value_dl_re": float(res["p_re"]),
        "tau2": round(float(res["tau2"]), 6),
        "heterogeneity_Q": round(float(res["Q"]), 3),
        "I2_percent": round(i2, 1),
        "recommended_model": "DL-RE" if use_re else "IV-FE",
    }


def build_gene_sig_matrix(log2_expr: np.ndarray, gene_syms: Sequence[str], sig_list: Sequence[str]) -> np.ndarray:
    s2i: Dict[str, List[int]] = {}
    for idx, g in enumerate(gene_syms):
        gu = str(g).strip().upper()
        if gu:
            s2i.setdefault(gu, []).append(idx)
    cols = []
    for g in sig_list:
        gu = g.strip().upper()
        if gu in s2i:
            ii = s2i[gu]
            cols.append(log2_expr[:, ii[0]] if len(ii) == 1 else np.nanmedian(log2_expr[:, ii], axis=1))
    return np.nanmean(np.column_stack(cols), axis=1)


def main() -> int:
    jav_pt = pd.read_csv(DATA_DIR / "javelin_726_clinical_and_signatures.tsv", sep="\t")
    imm_clin = pd.read_csv(DATA_DIR / "immotion150_263_clinical.tsv", sep="\t")
    cm_clin = pd.read_csv(DATA_DIR / "checkmate_311_clinical.tsv", sep="\t")
    em_clin = pd.read_csv(DATA_DIR / "emtab3267_53_clinical.tsv", sep="\t")

    with h5py.File(DATA_DIR / "clinical_trials_decoded_v2.h5", "r") as ht:
        hgnc = [x.decode() if isinstance(x, bytes) else str(x) for x in ht["hgnc_symbols"][:]]
        jav_E = np.asarray(read_archive(ht, "javelin_726/K_direct")[:], dtype=np.float32)
        jav_y_vg = np.asarray(ht["javelin_726/Y133_VEGFR"][:], dtype=np.float64)
        jav_y_tcr = np.asarray(ht["javelin_726/Y133_TCR"][:], dtype=np.float64)
        jav_y_fgfr1 = np.asarray(ht["javelin_726/Y133_FGFR1"][:], dtype=np.float64)
        jav_y_comp = np.asarray(ht["javelin_726/Y133_ImmMinusVEGFR"][:], dtype=np.float64)
        jav_Etr = np.asarray(read_archive(ht, "javelin_726/P_pathway")[:], dtype=np.float32)
        jav_Emal = np.asarray(ht["javelin_726/Emal_trans"][:], dtype=np.float32)
        jav_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in ht["javelin_726/sig_genes"][:]]
        jav_log2cpm = np.asarray(ht["javelin_726/sig_log2cpm"][:], dtype=np.float64)

        imm_E = np.asarray(read_archive(ht, "immotion150_263/K_direct")[:], dtype=np.float32)
        imm_y_vg = np.asarray(ht["immotion150_263/Y133_VEGFR"][:], dtype=np.float64)
        imm_y_tcr = np.asarray(ht["immotion150_263/Y133_TCR"][:], dtype=np.float64)
        imm_y_fgfr1 = np.asarray(ht["immotion150_263/Y133_FGFR1"][:], dtype=np.float64)
        imm_y_comp = np.asarray(ht["immotion150_263/Y133_ImmMinusVEGFR"][:], dtype=np.float64)
        imm_Etr = np.asarray(read_archive(ht, "immotion150_263/P_pathway")[:], dtype=np.float32)
        imm_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in ht["immotion150_263/sig_genes"][:]]
        imm_log2cpm = np.asarray(ht["immotion150_263/sig_log2cpm"][:], dtype=np.float64)

        cm_E = np.asarray(read_archive(ht, "checkmate_311/K_direct")[:], dtype=np.float32)
        cm_y_vg = np.asarray(ht["checkmate_311/Y133_VEGFR"][:], dtype=np.float64)
        cm_y_tcr = np.asarray(ht["checkmate_311/Y133_TCR"][:], dtype=np.float64)
        cm_y_fgfr1 = np.asarray(ht["checkmate_311/Y133_FGFR1"][:], dtype=np.float64)
        cm_y_comp = np.asarray(ht["checkmate_311/Y133_ImmMinusVEGFR"][:], dtype=np.float64)
        cm_Etr = np.asarray(read_archive(ht, "checkmate_311/P_pathway")[:], dtype=np.float32)
        cm_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in ht["checkmate_311/sig_genes"][:]]
        cm_log2cpm = np.asarray(ht["checkmate_311/sig_log2cpm"][:], dtype=np.float64)

        em_E = np.asarray(read_archive(ht, "emtab3267_53/K_direct")[:], dtype=np.float32)
        em_y_vg = np.asarray(ht["emtab3267_53/Y133_VEGFR"][:], dtype=np.float64)
        em_Etr = np.asarray(read_archive(ht, "emtab3267_53/P_pathway")[:], dtype=np.float32)
        em_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in ht["emtab3267_53/sig_genes"][:]]
        em_log2rma = np.asarray(ht["emtab3267_53/sig_log2rma"][:], dtype=np.float64)

    h2j = {h: i for i, h in enumerate(hgnc)}
    jav_scores = {
        "VEGFR_PredActivity_Bulk": jav_y_vg,
        "VEGFR_PredActivity_Tumor": np.mean(jav_Emal[:, [h2j["KDR"], h2j["FLT1"], h2j["TEK"]]], axis=1),
        "VEGFR_mRNA": build_gene_sig_matrix(jav_log2cpm, jav_genes, ["KDR", "FLT1", "TEK"]),
        "Motzer_Angio26": build_gene_sig_matrix(jav_log2cpm, jav_genes, MOTZER_ANGIO_26),
        "IMmotion_Angio6": build_gene_sig_matrix(jav_log2cpm, jav_genes, IMMOTION_ANGIO_6),
        "IMmotion_Teff5": build_gene_sig_matrix(jav_log2cpm, jav_genes, IMMOTION_TEFF_5),
        "TCR_Kinase_PredActivity": jav_y_tcr,
        "FGFR1_PredActivity_Bulk": jav_y_fgfr1,
        "FGFR1_PredActivity_Tumor": jav_Emal[:, h2j["FGFR1"]],
        "ImmInf_minus_VEGFR_PredActivity": jav_y_comp,
    }
    global JAVELIN_LOCKED_ABS_CUTPOINT_BULK
    JAVELIN_LOCKED_ABS_CUTPOINT_BULK = float(np.median(jav_y_vg))
    df_jav_cv = run_javelin_cross_validation(jav_pt, jav_E, jav_Emal, h2j, jav_scores["Motzer_Angio26"], jav_scores["IMmotion_Teff5"])
    df_jav_cv.to_csv(EXP_DIR / "tables/TABLE1B_JAVELIN_CROSS_VALIDATED_REGIMEN_SELECTION.tsv", sep="\t", index=False)

    imm_scores = {
        "VEGFR_PredActivity_Bulk": imm_y_vg,
        "VEGFR_mRNA": build_gene_sig_matrix(imm_log2cpm, imm_genes, ["KDR", "FLT1", "TEK"]),
        "Motzer_Angio26": build_gene_sig_matrix(imm_log2cpm, imm_genes, MOTZER_ANGIO_26),
        "IMmotion_Angio6": build_gene_sig_matrix(imm_log2cpm, imm_genes, IMMOTION_ANGIO_6),
        "IMmotion_Teff5": build_gene_sig_matrix(imm_log2cpm, imm_genes, IMMOTION_TEFF_5),
        "TCR_Kinase_PredActivity": imm_y_tcr,
        "FGFR1_PredActivity_Bulk": imm_y_fgfr1,
        "ImmInf_minus_VEGFR_PredActivity": imm_y_comp,
    }
    cm_scores = {
        "VEGFR_PredActivity_Bulk": cm_y_vg,
        "VEGFR_mRNA": build_gene_sig_matrix(cm_log2cpm, cm_genes, ["KDR", "FLT1", "TEK"]),
        "Motzer_Angio26": build_gene_sig_matrix(cm_log2cpm, cm_genes, MOTZER_ANGIO_26),
        "IMmotion_Angio6": build_gene_sig_matrix(cm_log2cpm, cm_genes, IMMOTION_ANGIO_6),
        "IMmotion_Teff5": build_gene_sig_matrix(cm_log2cpm, cm_genes, IMMOTION_TEFF_5),
        "TCR_Kinase_PredActivity": cm_y_tcr,
        "FGFR1_PredActivity_Bulk": cm_y_fgfr1,
        "ImmInf_minus_VEGFR_PredActivity": cm_y_comp,
    }
    em_scores = {
        "VEGFR_PredActivity_Bulk": em_y_vg,
        "VEGFR_mRNA": build_gene_sig_matrix(em_log2rma, em_genes, ["KDR", "FLT1", "TEK"]),
        "Motzer_Angio26": build_gene_sig_matrix(em_log2rma, em_genes, MOTZER_ANGIO_26),
        "IMmotion_Angio6": build_gene_sig_matrix(em_log2rma, em_genes, IMMOTION_ANGIO_6),
        "IMmotion_Teff5": build_gene_sig_matrix(em_log2rma, em_genes, IMMOTION_TEFF_5),
    }
    for tag, df_c, sc_d in [
        ("javelin_726", jav_pt[["sample_id", "arm_label", "arm_indicator", "pfs_months", "pfs_event"]].copy(), jav_scores),
        ("immotion150_263", imm_clin.copy(), imm_scores),
        ("checkmate_311", cm_clin.copy(), cm_scores),
        ("emtab3267_53", em_clin.copy(), em_scores),
    ]:
        out_c = df_c.copy()
        for k_s, v_s in sc_d.items():
            out_c[k_s] = v_s
        out_c.to_csv(EXP_DIR / f"_work_cache/{tag}_replication_scores.tsv", sep="\t", index=False)
    # Regimen selection across randomized trials
    cm_cohort_strata = cm_clin["Cohort"].astype(str).to_numpy()
    regimen_configs = [
        ("JAVELIN Renal 101 (Phase III)", "Avelumab + Axitinib vs Sunitinib", "PFS",
         jav_pt["pfs_months"].to_numpy(), jav_pt["pfs_event"].to_numpy(), jav_pt["arm_indicator"].to_numpy(), jav_scores, np.ones(len(jav_pt), dtype=bool), None),
        ("IMmotion150 (Randomized Controlled Trial)", "Atezolizumab + Bevacizumab vs Sunitinib", "PFS",
         imm_clin["pfs_months"].to_numpy(), imm_clin["pfs_event"].to_numpy(), (imm_clin["arm_label"] == "Atezolizumab+Bevacizumab").to_numpy(float),
         imm_scores, imm_clin["arm_label"].isin(["Atezolizumab+Bevacizumab", "Sunitinib"]).to_numpy(), None),
        ("IMmotion150 (Randomized Controlled Trial)", "Atezolizumab Monotherapy vs Sunitinib", "PFS",
         imm_clin["pfs_months"].to_numpy(), imm_clin["pfs_event"].to_numpy(), (imm_clin["arm_label"] == "Atezolizumab").to_numpy(float),
         imm_scores, imm_clin["arm_label"].isin(["Atezolizumab", "Sunitinib"]).to_numpy(), None),
        # Pure-randomized Phase III CheckMate 025 (n=250) reported separately from trial-stratified pooled CheckMate 009/010/025
        ("CheckMate 025 (Phase III RCT, Pure Randomized)", "Nivolumab vs Everolimus", "PFS",
         pd.to_numeric(cm_clin["PFS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["PFS_CNSR"], errors="coerce").to_numpy(),
         (cm_clin["Arm"] == "NIVOLUMAB").to_numpy(float), cm_scores, (cm_clin["Cohort"] == "CM-025").to_numpy(), None),
        ("CheckMate 025 (Phase III RCT, Pure Randomized)", "Nivolumab vs Everolimus", "OS",
         pd.to_numeric(cm_clin["OS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["OS_CNSR"], errors="coerce").to_numpy(),
         (cm_clin["Arm"] == "NIVOLUMAB").to_numpy(float), cm_scores, (cm_clin["Cohort"] == "CM-025").to_numpy(), None),
        ("CheckMate 025/009/010 (Trial-Stratified Pooled)", "Nivolumab vs Everolimus", "PFS",
         pd.to_numeric(cm_clin["PFS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["PFS_CNSR"], errors="coerce").to_numpy(),
         (cm_clin["Arm"] == "NIVOLUMAB").to_numpy(float), cm_scores, np.ones(len(cm_clin), dtype=bool), cm_cohort_strata),
        ("CheckMate 025/009/010 (Trial-Stratified Pooled)", "Nivolumab vs Everolimus", "OS",
         pd.to_numeric(cm_clin["OS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["OS_CNSR"], errors="coerce").to_numpy(),
         (cm_clin["Arm"] == "NIVOLUMAB").to_numpy(float), cm_scores, np.ones(len(cm_clin), dtype=bool), cm_cohort_strata),
    ]

    selector_specs = [
        ("VEGFR_PredActivity_Bulk", "Predicted KDR/FLT1/TEK Kinase Activity (50% Median Cutpoint)", None, True),
        ("VEGFR_PredActivity_Bulk", "Predicted KDR/FLT1/TEK Kinase Activity (JAVELIN Locked Cutpoint = 0.5144)", JAVELIN_LOCKED_ABS_CUTPOINT_BULK, True),
        ("VEGFR_mRNA", "KDR/FLT1/TEK mRNA Expression Mean (50% Median Cutpoint)", None, True),
        ("Motzer_Angio26", "Motzer 26-Gene Angiogenesis Signature (50% Median Cutpoint)", None, True),
        ("IMmotion_Angio6", "IMmotion 6-Gene Angiogenesis Signature (50% Median Cutpoint)", None, True),
        ("IMmotion_Teff5", "IMmotion 5-Gene T-Effector Signature (50% Median Cutpoint)", None, False),
        ("TCR_Kinase_PredActivity", "Predicted LCK/ZAP70/ITK T-Cell Kinase Activity (50% Median Cutpoint)", None, False),
        ("ImmInf_minus_VEGFR_PredActivity", "JAVELIN Custom Immune/Inflammatory-minus-VEGFR Score (50% Median Cutpoint)", None, False),
    ]

    tx_rows = []
    for trial_nm, comp_nm, ep_nm, t_all, e_all, a_all, s_dict, msk_sub, strata_all in regimen_configs:
        strata_sub = None if strata_all is None else strata_all[msk_sub]
        for s_key, s_disp, cut_v, hi_ctrl in selector_specs:
            if s_key not in s_dict:
                continue
            res = eval_regimen_selection(
                t_all[msk_sub], e_all[msk_sub], a_all[msk_sub], s_dict[s_key][msk_sub],
                cutpoint=cut_v, higher_favors_control_monotherapy=hi_ctrl,
                strata=strata_sub,
            )
            s_c = res["strata"].get("Low_VEGFR_or_Combo_Preferred", {})
            s_m = res["strata"].get("High_VEGFR_or_Monotherapy_Sufficient", {})
            tx_rows.append({
                "trial": trial_nm,
                "analysis_role": "sensitivity_trial_stratified" if res["stratification"] == "trial_stratified" else "primary_rct",
                "stratification": res["stratification"],
                "regimen_comparison": comp_nm,
                "endpoint": ep_nm,
                "biomarker_key": s_key,
                "biomarker_label": s_disp,
                "higher_favors_control_monotherapy": bool(hi_ctrl),
                "combo_preferred_stratum_direction": "Low" if hi_ctrl else "High",
                "monotherapy_sufficient_stratum_direction": "High" if hi_ctrl else "Low",
                "cutpoint_rule": "JAVELIN_Locked_Numeric_0.51443" if cut_v is not None else "Cohort_50pct_Median",
                "cutpoint_value": res["cutpoint_value"],
                "n_patients": res["n_total"],
                "events": res["events_total"],
                "low_vegfr_group_n": s_c.get("n_total", 0),
                "low_vegfr_experimental_median_months": s_c.get("median_exp_months", np.nan),
                "low_vegfr_control_median_months": s_c.get("median_ctrl_months", np.nan),
                "low_vegfr_hr_experimental_vs_control": s_c.get("hr_exp_vs_ctrl", np.nan),
                "low_vegfr_ci95_lo": s_c.get("ci95_lo", np.nan),
                "low_vegfr_ci95_hi": s_c.get("ci95_hi", np.nan),
                "low_vegfr_logrank_p": s_c.get("logrank_p", np.nan),
                "high_vegfr_group_n": s_m.get("n_total", 0),
                "high_vegfr_experimental_median_months": s_m.get("median_exp_months", np.nan),
                "high_vegfr_control_median_months": s_m.get("median_ctrl_months", np.nan),
                "high_vegfr_hr_experimental_vs_control": s_m.get("hr_exp_vs_ctrl", np.nan),
                "high_vegfr_ci95_lo": s_m.get("ci95_lo", np.nan),
                "high_vegfr_ci95_hi": s_m.get("ci95_hi", np.nan),
                "high_vegfr_logrank_p": s_m.get("logrank_p", np.nan),
                "regimen_selection_hr": res["regimen_diff_hr"],
                "regimen_selection_ci95_lo": res["regimen_diff_ci95_lo"],
                "regimen_selection_ci95_hi": res["regimen_diff_ci95_hi"],
                "regimen_selection_p": res["regimen_diff_p"],
                "regimen_selection_lrt_p": res["regimen_diff_lrt_p"],
                "stratum_regimen_diff_p": res["stratum_regimen_diff_p"],
                "c_index": res["c_index"],
                "_log_hr": res["regimen_diff_log_hr"],
                "_se": res["regimen_diff_se"],
            })
        if "JAVELIN" in trial_nm:
            res_t = eval_regimen_selection(
                t_all[msk_sub], e_all[msk_sub], a_all[msk_sub], s_dict["VEGFR_PredActivity_Tumor"][msk_sub],
                cutpoint=None, higher_favors_control_monotherapy=True,
                strata=strata_sub,
            )
            sc_t = res_t["strata"]["Low_VEGFR_or_Combo_Preferred"]
            sm_t = res_t["strata"]["High_VEGFR_or_Monotherapy_Sufficient"]
            tx_rows.append({
                "trial": trial_nm,
                "analysis_role": "sensitivity_trial_stratified" if res_t["stratification"] == "trial_stratified" else "primary_rct",
                "stratification": res_t["stratification"],
                "regimen_comparison": comp_nm,
                "endpoint": ep_nm,
                "biomarker_key": "VEGFR_PredActivity_Tumor",
                "biomarker_label": "Predicted KDR/FLT1/TEK Kinase Activity (Deconvolved Tumor Compartment, 50% Median Cutpoint)",
                "higher_favors_control_monotherapy": True,
                "combo_preferred_stratum_direction": "Low",
                "monotherapy_sufficient_stratum_direction": "High",
                "cutpoint_rule": "Cohort_50pct_Median",
                "cutpoint_value": res_t["cutpoint_value"],
                "n_patients": res_t["n_total"],
                "events": res_t["events_total"],
                "low_vegfr_group_n": sc_t["n_total"],
                "low_vegfr_experimental_median_months": sc_t["median_exp_months"],
                "low_vegfr_control_median_months": sc_t["median_ctrl_months"],
                "low_vegfr_hr_experimental_vs_control": sc_t["hr_exp_vs_ctrl"],
                "low_vegfr_ci95_lo": sc_t["ci95_lo"],
                "low_vegfr_ci95_hi": sc_t["ci95_hi"],
                "low_vegfr_logrank_p": sc_t["logrank_p"],
                "high_vegfr_group_n": sm_t["n_total"],
                "high_vegfr_experimental_median_months": sm_t["median_exp_months"],
                "high_vegfr_control_median_months": sm_t["median_ctrl_months"],
                "high_vegfr_hr_experimental_vs_control": sm_t["hr_exp_vs_ctrl"],
                "high_vegfr_ci95_lo": sm_t["ci95_lo"],
                "high_vegfr_ci95_hi": sm_t["ci95_hi"],
                "high_vegfr_logrank_p": sm_t["logrank_p"],
                "regimen_selection_hr": res_t["regimen_diff_hr"],
                "regimen_selection_ci95_lo": res_t["regimen_diff_ci95_lo"],
                "regimen_selection_ci95_hi": res_t["regimen_diff_ci95_hi"],
                "regimen_selection_p": res_t["regimen_diff_p"],
                "regimen_selection_lrt_p": res_t["regimen_diff_lrt_p"],
                "stratum_regimen_diff_p": res_t["stratum_regimen_diff_p"],
                "c_index": res_t["c_index"],
                "_log_hr": res_t["regimen_diff_log_hr"],
                "_se": res_t["regimen_diff_se"],
            })

    df_tx = pd.DataFrame(tx_rows)
    meta_rows = []
    sub_io_vegf = df_tx[
        df_tx["regimen_comparison"].isin(["Avelumab + Axitinib vs Sunitinib", "Atezolizumab + Bevacizumab vs Sunitinib"])
        & (df_tx["cutpoint_rule"] == "Cohort_50pct_Median")
    ]
    for bkey, g in sub_io_vegf.groupby("biomarker_key"):
        if len(g) == 2:
            m = ivw_meta(g["_log_hr"].tolist(), g["_se"].tolist())
            meta_rows.append({
                "pooled_analysis": "Immune Checkpoint + Anti-VEGF Combination vs Sunitinib (JAVELIN Renal 101 + IMmotion150, n=903)",
                "biomarker_key": bkey,
                "biomarker_label": g["biomarker_label"].iloc[0],
                "n_patients_total": int(g["n_patients"].sum()),
                "events_total": int(g["events"].sum()),
                **m,
            })

    df_tx_clean = df_tx.drop(columns=["_log_hr", "_se"])
    df_tx_clean.to_csv(EXP_DIR / "tables/TABLE1A_CLINICAL_TRIALS_REGIMEN_SELECTION_REPLICATION.tsv", sep="\t", index=False)

    # Single-regimen survival across all 4 cohorts
    reg_single = [
        ("JAVELIN Renal 101", "Sunitinib Monotherapy (n=372)", "PFS",
         jav_pt["pfs_months"].to_numpy(), jav_pt["pfs_event"].to_numpy(), jav_scores, (jav_pt["arm_indicator"] == 0).to_numpy()),
        ("JAVELIN Renal 101", "Avelumab + Axitinib (n=354)", "PFS",
         jav_pt["pfs_months"].to_numpy(), jav_pt["pfs_event"].to_numpy(), jav_scores, (jav_pt["arm_indicator"] == 1).to_numpy()),
        ("IMmotion150", "Sunitinib Monotherapy (n=89)", "PFS",
         imm_clin["pfs_months"].to_numpy(), imm_clin["pfs_event"].to_numpy(), imm_scores, (imm_clin["arm_label"] == "Sunitinib").to_numpy()),
        ("IMmotion150", "Atezolizumab + Bevacizumab (n=88)", "PFS",
         imm_clin["pfs_months"].to_numpy(), imm_clin["pfs_event"].to_numpy(), imm_scores, (imm_clin["arm_label"] == "Atezolizumab+Bevacizumab").to_numpy()),
        ("IMmotion150", "Atezolizumab Monotherapy (n=86)", "PFS",
         imm_clin["pfs_months"].to_numpy(), imm_clin["pfs_event"].to_numpy(), imm_scores, (imm_clin["arm_label"] == "Atezolizumab").to_numpy()),
        ("E-MTAB-3267 EuroTARGET", "Sunitinib First-Line Monotherapy (n=53)", "PFS",
         em_clin["pfs_months"].to_numpy(), em_clin["pfs_event"].to_numpy(), em_scores, np.ones(len(em_clin), dtype=bool)),
        ("CheckMate 025 (Phase III)", "Nivolumab Monotherapy (n=120)", "PFS",
         pd.to_numeric(cm_clin["PFS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["PFS_CNSR"], errors="coerce").to_numpy(),
         cm_scores, ((cm_clin["Cohort"] == "CM-025") & (cm_clin["Arm"] == "NIVOLUMAB")).to_numpy()),
        ("CheckMate 025 (Phase III)", "Everolimus Monotherapy (n=130)", "PFS",
         pd.to_numeric(cm_clin["PFS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["PFS_CNSR"], errors="coerce").to_numpy(),
         cm_scores, ((cm_clin["Cohort"] == "CM-025") & (cm_clin["Arm"] == "EVEROLIMUS")).to_numpy()),
        ("CheckMate 025 (Phase III)", "Nivolumab Monotherapy (n=120)", "OS",
         pd.to_numeric(cm_clin["OS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["OS_CNSR"], errors="coerce").to_numpy(),
         cm_scores, ((cm_clin["Cohort"] == "CM-025") & (cm_clin["Arm"] == "NIVOLUMAB")).to_numpy()),
        ("CheckMate 025 (Phase III)", "Everolimus Monotherapy (n=130)", "OS",
         pd.to_numeric(cm_clin["OS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["OS_CNSR"], errors="coerce").to_numpy(),
         cm_scores, ((cm_clin["Cohort"] == "CM-025") & (cm_clin["Arm"] == "EVEROLIMUS")).to_numpy()),
        ("CheckMate 025/009/010 (Trial-Stratified Sensitivity)", "Nivolumab Trial-Stratified Monotherapy (n=181)", "PFS",
         pd.to_numeric(cm_clin["PFS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["PFS_CNSR"], errors="coerce").to_numpy(),
         cm_scores, (cm_clin["Arm"] == "NIVOLUMAB").to_numpy(), cm_cohort_strata),
        ("CheckMate 025/009/010 (Trial-Stratified Sensitivity)", "Nivolumab Trial-Stratified Monotherapy (n=181)", "OS",
         pd.to_numeric(cm_clin["OS"], errors="coerce").to_numpy(), pd.to_numeric(cm_clin["OS_CNSR"], errors="coerce").to_numpy(),
         cm_scores, (cm_clin["Arm"] == "NIVOLUMAB").to_numpy(), cm_cohort_strata),
    ]

    arm_rows = []
    for rec_s in reg_single:
        if len(rec_s) == 8:
            c_nm, a_nm, ep_nm, t_a, e_a, sc_d, msk, st_all_s = rec_s
            st_sub_s = st_all_s[msk]
        else:
            c_nm, a_nm, ep_nm, t_a, e_a, sc_d, msk = rec_s
            st_sub_s = None
        for bkey in ("VEGFR_PredActivity_Bulk", "VEGFR_mRNA", "Motzer_Angio26", "IMmotion_Angio6", "IMmotion_Teff5", "TCR_Kinase_PredActivity", "FGFR1_PredActivity_Bulk"):
            if bkey not in sc_d:
                continue
            r = eval_single_regimen_survival(t_a[msk], e_a[msk], sc_d[bkey][msk], strata=st_sub_s)
            if r["valid"]:
                arm_rows.append({
                    "cohort": c_nm,
                    "regimen": a_nm,
                    "endpoint": ep_nm,
                    "biomarker_key": bkey,
                    **{k: v for k, v in r.items() if k != "valid"},
                })

    df_arms = pd.DataFrame(arm_rows)
    sun_sub = df_arms[df_arms["regimen"].str.startswith("Sunitinib") & (df_arms["endpoint"] == "PFS")]
    for bkey, g in sun_sub.groupby("biomarker_key"):
        if len(g) >= 2:
            m = ivw_meta(g["log_hr_per_sd"].tolist(), g["se_log_hr"].tolist())
            meta_rows.append({
                "pooled_analysis": f"First-Line Sunitinib Monotherapy PFS ({len(g)} Independent Cohorts: JAVELIN + IMmotion150 + E-MTAB-3267, n={int(g['n'].sum())})",
                "biomarker_key": bkey,
                "biomarker_label": bkey,
                "n_patients_total": int(g["n"].sum()),
                "events_total": int(g["events"].sum()),
                **m,
            })

    df_arms.drop(columns=["log_hr_per_sd", "se_log_hr"]).to_csv(
        EXP_DIR / "tables/TABLE2_SINGLE_REGIMEN_SURVIVAL_ALL_COHORTS.tsv", sep="\t", index=False
    )
    df_meta = pd.DataFrame(meta_rows)
    df_meta.to_csv(EXP_DIR / "tables/TABLE3_POOLED_CLINICAL_COHORTS_META_ANALYSIS.tsv", sep="\t", index=False)

    print("=== JAVELIN 10-FOLD CV SUMMARY ===", flush=True)
    print(df_jav_cv[df_jav_cv["cv_scheme"].str.startswith("10")][
        ["selector_description", "patient_group", "avelumab_axitinib_median_pfs_months", "sunitinib_median_pfs_months", "hr_avelumab_axitinib_vs_sunitinib", "logrank_p", "oof_stratum_regimen_diff_p", "incremental_p_over_motzer_signatures"]
    ].to_string(index=False), flush=True)

    print("\n=== TABLE 1A: REGIMEN SELECTION ACROSS TRIALS ===", flush=True)
    print(df_tx_clean[[
        "trial", "regimen_comparison", "endpoint", "biomarker_key", "cutpoint_rule",
        "low_vegfr_experimental_median_months", "low_vegfr_control_median_months", "low_vegfr_hr_experimental_vs_control", "low_vegfr_logrank_p",
        "high_vegfr_experimental_median_months", "high_vegfr_control_median_months", "high_vegfr_hr_experimental_vs_control", "high_vegfr_logrank_p",
        "regimen_selection_hr", "regimen_selection_p", "c_index"
    ]].to_string(index=False), flush=True)

    print("\n=== TABLE 2: SINGLE-REGIMEN SURVIVAL ===", flush=True)
    print(df_arms[df_arms["biomarker_key"].isin(["VEGFR_PredActivity_Bulk", "VEGFR_mRNA", "Motzer_Angio26", "IMmotion_Angio6", "TCR_Kinase_PredActivity"])][
        ["cohort", "regimen", "endpoint", "biomarker_key", "n", "events", "hr_per_sd", "ci95_lo", "ci95_hi", "wald_p", "c_index", "median_high_months", "median_low_months", "logrank_p"]
    ].to_string(index=False), flush=True)

    print("\n=== TABLE 3: META-ANALYSIS ===", flush=True)
    print(df_meta.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
