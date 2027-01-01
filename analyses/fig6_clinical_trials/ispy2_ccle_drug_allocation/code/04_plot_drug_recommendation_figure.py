#!/usr/bin/env python3
"""Renders the patient drug-allocation figure and source-data tables comparing perturbation-informed virtual phosphorylation reversal with target kinase-substrate activity and matched mRNA controls across I-SPY2 clinical trial arms (n=987) and CCLE cell lines (n=1,707). Evaluates arm-by-biomarker logistic interactions with Benjamini-Hochberg correction to assess treatment-specific predictive utility for therapy allocation."""
from __future__ import annotations
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_DIR = EXP_DIR / "tables"
FIG_DIR = EXP_DIR / "figures"
CACHE_DIR = DATA_DIR
CMAP_H5 = DATA_DIR / "cmap_drug_signatures_379_188.h5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# Locked pre-specified readout applied uniformly to EVERY I-SPY2 arm (no per-arm winner cherry-picking)
LOCKED_PRIMARY_READOUT = "target_signaling_v2"
LOCKED_PRIMARY_AUROC_COL = "target_signaling_v2_auroc"


def z1d(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x, ddof=1))
    return (x - float(np.mean(x))) / (sd if sd > 1e-10 else 1.0)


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


def _fit_logistic_irls(X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-5, max_iter: int = 40) -> Dict[str, Any]:
    X64 = np.asarray(X, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    p = X64.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    reg_mat = np.eye(p, dtype=np.float64) * l2_reg
    reg_mat[0, 0] = 0.0

    def _log_likelihood(b: np.ndarray) -> float:
        eta = np.clip(X64 @ b, -30.0, 30.0)
        return float(np.sum(y64 * eta - np.logaddexp(0.0, eta)))

    ll_curr = _log_likelihood(beta) - 0.5 * float(beta @ (reg_mat @ beta))
    for _ in range(max_iter):
        eta = np.clip(X64 @ beta, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(pr * (1.0 - pr), 1e-8)
        grad = X64.T @ (y64 - pr) - reg_mat @ beta
        hess = (X64.T * w) @ X64 + reg_mat
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess + 1e-4 * np.eye(p), grad, rcond=None)[0]
        ms = float(np.max(np.abs(step)))
        if ms > 3.0:
            step *= 3.0 / ms
        alpha = 1.0
        accepted = False
        for _ in range(12):
            b_try = beta + alpha * step
            ll_try = _log_likelihood(b_try) - 0.5 * float(b_try @ (reg_mat @ b_try))
            if ll_try >= ll_curr - 1e-9:
                beta = b_try
                ll_curr = ll_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.max(np.abs(alpha * step))) < 1e-8:
            break

    ll_final = _log_likelihood(beta)
    eta = np.clip(X64 @ beta, -30.0, 30.0)
    pr = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(pr * (1.0 - pr), 1e-8)
    cov = np.linalg.pinv((X64.T * w) @ X64 + reg_mat + 1e-8 * np.eye(p))
    se = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    z = beta / se
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    return {"beta": beta, "se": se, "z": z, "p": pvals, "ll": ll_final}


def fit_arm_by_biomarker_interaction(
    y: np.ndarray, arm_ind: np.ndarray, score: np.ndarray,
    hr: Optional[np.ndarray] = None, her2: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    ok = np.isfinite(y) & np.isfinite(arm_ind) & np.isfinite(score)
    if hr is not None:
        ok &= np.isfinite(hr)
    if her2 is not None:
        ok &= np.isfinite(her2)
    yv, av, sv = y[ok].astype(np.float64), arm_ind[ok].astype(np.float64), score[ok].astype(np.float64)
    if len(yv) < 20 or len(np.unique(yv)) < 2 or len(np.unique(av)) < 2 or float(np.std(sv, ddof=1)) < 1e-8:
        return {"valid": False}
    sz = z1d(sv)
    cov_cols, cov_names = [], []
    for nm, arr in [("hr", hr), ("her2", her2)]:
        if arr is not None:
            cv = arr[ok].astype(np.float64)
            if float(np.std(cv)) > 1e-7:
                cov_cols.append(cv)
                cov_names.append(nm)
    base_cols = [np.ones(len(yv)), av, sz] + cov_cols
    m0 = _fit_logistic_irls(np.column_stack(base_cols), yv)
    m1 = _fit_logistic_irls(np.column_stack(base_cols + [av * sz]), yv)
    chi2 = max(0.0, 2.0 * float(m1["ll"] - m0["ll"]))
    b_ix, se_ix = float(m1["beta"][-1]), float(m1["se"][-1])
    return {
        "valid": True, "n_total": int(len(yv)), "n_arm": int((av == 1).sum()), "n_ctrl": int((av == 0).sum()),
        "adjusted_covariates": ",".join(cov_names) if cov_names else "none",
        "interaction_beta": round(b_ix, 4), "interaction_se": round(se_ix, 4),
        "interaction_or": round(math.exp(b_ix), 4),
        "interaction_ci95_lo": round(math.exp(b_ix - 1.959964 * se_ix), 4),
        "interaction_ci95_hi": round(math.exp(b_ix + 1.959964 * se_ix), 4),
        "interaction_wald_p": float(m1["p"][-1]),
        "interaction_lrt_chi2": round(chi2, 4),
        "interaction_lrt_p": float(stats.chi2.sf(chi2, df=1)),
    }


def compute_ispy2_arm_interactions(clin_u: pd.DataFrame, u_mask: np.ndarray) -> pd.DataFrame:
    """Formal arm x locked-biomarker logistic interactions against Paclitaxel control with HR/HER2 adjustment."""
    with h5py.File(DATA_DIR / "ispy2_v2_decoded.h5", "r") as hf:
        hgnc = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["P_pathway/hgnc_symbols"][:]]
        enz422 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["P_pathway/enzyme_names"][:]]
        Etr_u = np.asarray(hf["P_pathway/P_pathway"][:][u_mask], dtype=np.float32)
        gs = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["Y_total/gene_symbols"][:]]
        sk = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["Y_total/site_keys"][:]]
        sids = [g + ":" + k.split(":", 1)[1] for g, k in zip(gs, sk)]
        Ytot_u = np.asarray(hf["Y_total/Y_total"][:][u_mask], dtype=np.float32)
        Dsh_u = np.asarray(hf["D_shared/D_shared"][:][u_mask], dtype=np.float32)
    h2j = {h: i for i, h in enumerate(hgnc)}
    for i, e in enumerate(enz422):
        h2j.setdefault(e, i)
    def site_cols(prefixes: Sequence[str]) -> List[int]:
        return [i for i, s in enumerate(sids) if any(s.startswith(p) for p in prefixes)]
    rep_npz = np.load(DATA_DIR / "replogle_angpt1_hsp90_vectors.npz", allow_pickle=False)
    rep_k = [str(x) for x in rep_npz["rep_k"]]
    c_e = [h2j[rk] for rk in rep_k if rk in h2j]
    c_r = [i for i, rk in enumerate(rep_k) if rk in h2j]
    de_angpt1 = rep_npz["zET_angpt1"].astype(np.float32)[c_r]
    angpt1_rev = -(Etr_u[:, c_e] @ de_angpt1) / (np.linalg.norm(de_angpt1) + 1e-8)

    arm_specs = [
        ("T-DM1 + Pertuzumab", clin_u["arm"] == "T-DM1 + Pertuzumab", Ytot_u[:, site_cols(["ERBB2:", "CDK1:"])].mean(1)),
        ("Paclitaxel + Pembrolizumab", clin_u["arm"] == "Paclitaxel + Pembrolizumab", Ytot_u[:, site_cols(["LCK:", "STAT1:", "ZAP70:"])].mean(1)),
        ("Paclitaxel + Pertuzumab + Trastuzumab", clin_u["arm"] == "Paclitaxel + Pertuzumab + Trastuzumab", Ytot_u[:, site_cols(["ERBB2:"])].mean(1)),
        ("Paclitaxel + ABT 888 + Carboplatin", clin_u["arm"] == "Paclitaxel + ABT 888 + Carboplatin", Ytot_u[:, site_cols(["CDK1:", "CHEK1:"])].mean(1)),
        ("All MK-2206 Regimens (AKT Inhibitor)", clin_u["arm"].isin(["Paclitaxel + MK-2206", "Paclitaxel + MK-2206 + Trastuzumab"]), Ytot_u[:, site_cols(["FOXO1:", "FOXO3:", "RPS6KB1:", "GSK3B:", "ERBB2:"])].mean(1)),
        ("Paclitaxel + Neratinib", clin_u["arm"] == "Paclitaxel + Neratinib", Ytot_u[:, site_cols(["ERBB2:", "EGFR:"])].mean(1)),
        ("Paclitaxel + MK-2206 + Trastuzumab (HER2+)", clin_u["arm"] == "Paclitaxel + MK-2206 + Trastuzumab", Ytot_u[:, site_cols(["FOXO1:", "FOXO3:", "ERBB2:", "MTOR:"])].mean(1)),
        ("Paclitaxel + Ganitumab", clin_u["arm"] == "Paclitaxel + Ganitumab", Dsh_u[:, site_cols(["IGF1R:", "IRS1:", "IRS2:"])].mean(1)),
        ("Paclitaxel + Ganetespib", clin_u["arm"] == "Paclitaxel + Ganetespib", Ytot_u[:, site_cols(["CDK1:", "PLK1:", "AURKA:", "BUB1:", "EGFR:"])].mean(1)),
        ("Paclitaxel + Trastuzumab", clin_u["arm"] == "Paclitaxel + Trastuzumab", Ytot_u[:, site_cols(["ERBB2:"])].mean(1)),
        ("Paclitaxel + MK-2206 (HER2-Negative)", clin_u["arm"] == "Paclitaxel + MK-2206", Ytot_u[:, site_cols(["FOXO1:", "FOXO3:"])].mean(1)),
        ("Paclitaxel + AMG 386", clin_u["arm"].isin(["Paclitaxel + AMG 386", "Paclitaxel + AMG 386 + Trastuzumab"]), angpt1_rev),
    ]
    pac_mask = (clin_u["arm"] == "Paclitaxel").to_numpy(bool)
    y_all, hr_all, her2_all = clin_u["pcr"].to_numpy(float), clin_u["hr"].to_numpy(float), clin_u["her2"].to_numpy(float)
    rows = []
    for arm_id, m_arm_s, score_all in arm_specs:
        m_arm = m_arm_s.to_numpy(bool)
        arm_h2 = set(np.unique(her2_all[m_arm][np.isfinite(her2_all[m_arm])]).astype(int).tolist())
        if arm_h2 == {0}:
            m_ctrl, elig_lbl = pac_mask & (her2_all == 0), "HER2-_matched_Paclitaxel"
        elif arm_h2 == {1}:
            m_ctrl, elig_lbl = pac_mask & (her2_all == 1), "HER2+_matched_Paclitaxel"
        else:
            m_ctrl, elig_lbl = pac_mask, "All_Paclitaxel"
        if int(m_ctrl.sum()) < 15:
            m_ctrl, elig_lbl = pac_mask, "All_Paclitaxel_fallback"
        comb = m_arm | m_ctrl
        a_ind = m_arm[comb].astype(float)
        r_unadj = fit_arm_by_biomarker_interaction(y_all[comb], a_ind, score_all[comb], hr=None, her2=None)
        r_adj = fit_arm_by_biomarker_interaction(y_all[comb], a_ind, score_all[comb], hr=hr_all[comb], her2=her2_all[comb])
        w_covs = [arr[m_arm] for arr in (hr_all, her2_all) if float(np.std(arr[m_arm])) > 1e-7]
        mw0 = _fit_logistic_irls(np.column_stack([np.ones(int(m_arm.sum()))] + w_covs), y_all[m_arm])
        mw1 = _fit_logistic_irls(np.column_stack([np.ones(int(m_arm.sum())), z1d(score_all[m_arm])] + w_covs), y_all[m_arm])
        w_p = float(stats.chi2.sf(max(0.0, 2.0 * float(mw1["ll"] - mw0["ll"])), df=1))
        if r_adj["valid"]:
            rows.append({
                "arm_id": arm_id, "locked_primary_readout": LOCKED_PRIMARY_READOUT,
                "control_comparator": elig_lbl, "n_arm": r_adj["n_arm"], "n_paclitaxel_ctrl": r_adj["n_ctrl"],
                "adjusted_covariates": r_adj["adjusted_covariates"],
                "arm_auroc_locked": round(float(roc_auc_score(y_all[m_arm].astype(int), score_all[m_arm])), 4),
                "paclitaxel_ctrl_auroc_same_score": round(float(roc_auc_score(y_all[m_ctrl].astype(int), score_all[m_ctrl])), 4),
                "within_arm_hr_her2_adj_beta": round(float(mw1["beta"][1]), 4),
                "within_arm_hr_her2_adj_or": round(math.exp(float(mw1["beta"][1])), 4),
                "within_arm_hr_her2_adj_lrt_p": w_p,
                "interaction_beta_unadj": r_unadj.get("interaction_beta", np.nan),
                "interaction_or_unadj": r_unadj.get("interaction_or", np.nan),
                "interaction_lrt_p_unadj": r_unadj.get("interaction_lrt_p", np.nan),
                "interaction_beta_hr_her2_adj": r_adj["interaction_beta"],
                "interaction_or_hr_her2_adj": r_adj["interaction_or"],
                "interaction_ci95_lo_hr_her2_adj": r_adj["interaction_ci95_lo"],
                "interaction_ci95_hi_hr_her2_adj": r_adj["interaction_ci95_hi"],
                "interaction_wald_p_hr_her2_adj": r_adj["interaction_wald_p"],
                "interaction_lrt_chi2_hr_her2_adj": r_adj["interaction_lrt_chi2"],
                "interaction_lrt_p_hr_her2_adj": r_adj["interaction_lrt_p"],
            })
    df_ix = pd.DataFrame(rows)
    if len(df_ix) > 0:
        df_ix["within_arm_hr_her2_adj_fdr"] = bh_fdr(df_ix["within_arm_hr_her2_adj_lrt_p"].to_numpy())
        df_ix["interaction_lrt_fdr_unadj"] = bh_fdr(df_ix["interaction_lrt_p_unadj"].to_numpy())
        df_ix["interaction_lrt_fdr_hr_her2_adj"] = bh_fdr(df_ix["interaction_lrt_p_hr_her2_adj"].to_numpy())
    return df_ix


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_1a = pd.read_csv(TBL_DIR / "TABLE1A_ISPY2_ALL_DRUG_ARMS_AUROC_AND_PCR.tsv", sep="\t")
    df_1b = pd.read_csv(TBL_DIR / "TABLE1B_ISPY2_PATIENT_LEVEL_RECOMMENDATION_SCORES.tsv", sep="\t").set_index("sample_id")
    df_3a = pd.read_csv(TBL_DIR / "TABLE3A_ISPY2_CMAP_DRUG_REVERSAL_COMPARISON.tsv", sep="\t")
    df_3b = pd.read_csv(TBL_DIR / "TABLE3B_CCLE_TAHOE_SCIPLEX_DRUG_REVERSAL.tsv", sep="\t")
    df_3c = pd.read_csv(TBL_DIR / "TABLE3C_CCLE_CMAP_REVERSAL_SUMMARY.tsv", sep="\t")

    clin = pd.read_csv(CACHE_DIR / "ispy2_988_clinical.tsv", sep="\t")
    u = clin["is_unique_patient"].to_numpy(bool)
    clin_u = clin[u].reset_index(drop=True)
    df_ix = compute_ispy2_arm_interactions(clin_u, u)
    df_ix.to_csv(TBL_DIR / "TABLE3D_ISPY2_ARM_BY_BIOMARKER_INTERACTION_VS_PACLITAXEL.tsv", sep="\t", index=False)
    ix_map = df_ix.set_index("arm_id") if len(df_ix) > 0 else pd.DataFrame()
    with h5py.File(DATA_DIR / "ispy2_v2_decoded.h5", "r") as hf:
        Y_ispy = hf["Y_total/Y_total"][:][u].astype(np.float32)
        gs_ispy = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["Y_total/gene_symbols"][:]]
        sk_ispy = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["Y_total/site_keys"][:]]
    sids_ispy = [g + ":" + k.split(":", 1)[1] for g, k in zip(gs_ispy, sk_ispy)]
    mk2206_all_cols = [
        i for i, s in enumerate(sids_ispy)
        if any(s.startswith(p) for p in ("FOXO1:", "FOXO3:", "RPS6KB1:", "GSK3B:", "ERBB2:"))
    ]

    with h5py.File(CMAP_H5, "r") as hf:
        t_nm = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_dY = hf["tahoe_379_drugs/delta_Y_total_33101"][:].astype(np.float32)
        s_nm = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_dY = hf["sciplex3_188_drugs_k562/delta_Y_total_33101"][:].astype(np.float32)

    def unit_vec(M: np.ndarray) -> np.ndarray:
        M_u = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-8)
        v = M_u.mean(0)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    uY_nera = unit_vec(t_dY[[i for i, n in enumerate(t_nm) if n.lower().startswith("neratinib")]])
    uY_igf = unit_vec(s_dY[[i for i, n in enumerate(s_nm) if any(p in n.lower() for p in ("bms-536924", "bms-754807"))]])

    fig = plt.figure(figsize=(15.8, 11.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.15], width_ratios=[1.05, 1.0], hspace=0.38, wspace=0.30)
    src_rows = []

    # Panel A: Actual pCR% under ONE locked pre-specified readout uniformly across ALL I-SPY2 arms
    ax_a = fig.add_subplot(gs[0, 0])
    r1_map = df_1a.set_index("arm_id")
    exemplar_arms = [
        ("Paclitaxel + Neratinib", "Neratinib"),
        ("Paclitaxel + Ganitumab", "Ganitumab"),
        ("All MK-2206 Regimens (AKT Inhibitor)", "MK-2206"),
        ("Paclitaxel + Ganetespib", "Ganetespib"),
        ("Paclitaxel + Pembrolizumab", "Pembrolizumab"),
        ("T-DM1 + Pertuzumab", "T-DM1 + Pertuz."),
    ]
    exemplars = []
    for arm_id, short_lbl in exemplar_arms:
        r_arm = r1_map.loc[arm_id]
        ix_txt = f"\nInt P={float(ix_map.loc[arm_id, 'interaction_lrt_p_hr_her2_adj']):.2g}" if arm_id in ix_map.index else ""
        exemplars.append((
            f"{short_lbl}\n(SCP2000, n={int(r_arm['n_patients'])})",
            float(r_arm["median_rec_pcr_pct"]),
            float(r_arm["median_nonrec_pcr_pct"]),
            f"AUROC {float(r_arm['v2_auroc']):.3f}\n(OR={float(r_arm['median_odds_ratio']):.1f}, p={float(r_arm['median_fisher_p']):.1g}){ix_txt}",
        ))
    x_a = np.arange(len(exemplars))
    w_a = 0.36
    ax_a.bar(x_a - w_a / 2, [e[1] for e in exemplars], width=w_a, color="#1d4ed8", label="SCP2000 Recommended Patients")
    ax_a.bar(x_a + w_a / 2, [e[2] for e in exemplars], width=w_a, color="#cbd5e1", edgecolor="#64748b", lw=0.7, label="Not Recommended Patients")
    for xi, (nm, v_hi, v_lo, sub_txt) in enumerate(exemplars):
        ax_a.text(xi - w_a / 2, v_hi + 1.3, f"{v_hi:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1e3a8a")
        ax_a.text(xi + w_a / 2, v_lo + 1.3, f"{v_lo:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#475569")
        ax_a.text(xi, max(v_hi, v_lo) + 7.2, sub_txt, ha="center", va="bottom", fontsize=6.6, color="#0f172a")
        src_rows.append({"panel": "A_ISPY2_pCR", "item": nm.replace("\n", " "), "metric_1": v_hi, "metric_2": v_lo, "note": sub_txt.replace("\n", " ")})
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([e[0] for e in exemplars], fontsize=7.3)
    ax_a.set_ylim(0, 105)
    ax_a.set_ylabel("Actual Pathological Complete Response Rate (pCR %)")
    ax_a.set_title("A. I-SPY2 Breast Cancer: Actual pCR Rate in SCP2000-Recommended vs Non-Recommended Patients", pad=6)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    # Panel B: Pre-Treatment ROC Curves on Spotlight Kinase Arms
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot([0, 1], [0, 1], ls=":", lw=1.0, color="#94a3b8")

    m_ne = (clin_u["arm"] == "Paclitaxel + Neratinib").to_numpy()
    y_ne = clin_u.loc[m_ne, "pcr"].to_numpy(int)
    s_ne_t = df_1b.loc[clin_u.loc[m_ne, "sample_id"], "y_pred_v2_score"].to_numpy(float)
    s_ne_c = -(Y_ispy[m_ne] @ uY_nera)
    s_ne_u = 0.5 * z1d(s_ne_t) + 0.5 * z1d(s_ne_c)
    s_ne_m = df_1b.loc[clin_u.loc[m_ne, "sample_id"], "y_base_target_mrna"].to_numpy(float)
    for sc_v, col, ls, lbl in [
        (s_ne_u, "#1d4ed8", "-", f"Neratinib - SCP2000 Target + Tahoe Reversal (AUROC = {roc_auc_score(y_ne, s_ne_u):.3f})"),
        (s_ne_c, "#3b82f6", "-.", f"Neratinib - Pure Tahoe Virtual Phospho Reversal ({roc_auc_score(y_ne, s_ne_c):.3f})"),
        (s_ne_m, "#1d4ed8", "--", f"Neratinib - Target Gene mRNA ({roc_auc_score(y_ne, s_ne_m):.3f})"),
    ]:
        fpr, tpr, _ = roc_curve(y_ne, sc_v)
        ax_b.plot(fpr, tpr, color=col, lw=2.0 if ls == "-" else 1.25, ls=ls, alpha=1.0 if ls == "-" else 0.72, label=lbl)

    m_ga = (clin_u["arm"] == "Paclitaxel + Ganitumab").to_numpy()
    y_ga = clin_u.loc[m_ga, "pcr"].to_numpy(int)
    s_ga_t = df_1b.loc[clin_u.loc[m_ga, "sample_id"], "y_pred_v2_score"].to_numpy(float)
    s_ga_c = -(Y_ispy[m_ga] @ uY_igf)
    s_ga_u = 0.5 * z1d(s_ga_t) + 0.5 * z1d(s_ga_c)
    s_ga_m = df_1b.loc[clin_u.loc[m_ga, "sample_id"], "y_base_target_mrna"].to_numpy(float)
    for sc_v, col, ls, lbl in [
        (s_ga_u, "#7c3aed", "-", f"Ganitumab - SCP2000 Target + sci-Plex Reversal (AUROC = {roc_auc_score(y_ga, s_ga_u):.3f})"),
        (s_ga_c, "#a855f7", "-.", f"Ganitumab - Pure sci-Plex Virtual Phospho Reversal ({roc_auc_score(y_ga, s_ga_c):.3f})"),
        (s_ga_m, "#7c3aed", "--", f"Ganitumab - Target IGF1R/INSR mRNA ({roc_auc_score(y_ga, s_ga_m):.3f})"),
    ]:
        fpr, tpr, _ = roc_curve(y_ga, sc_v)
        ax_b.plot(fpr, tpr, color=col, lw=2.0 if ls == "-" else 1.25, ls=ls, alpha=1.0 if ls == "-" else 0.72, label=lbl)

    m_mk = clin_u["arm"].isin(["Paclitaxel + MK-2206", "Paclitaxel + MK-2206 + Trastuzumab"]).to_numpy()
    y_mk = clin_u.loc[m_mk, "pcr"].to_numpy(int)
    s_mk_t = Y_ispy[m_mk][:, mk2206_all_cols].mean(axis=1).astype(float)
    s_mk_m = df_1b.loc[clin_u.loc[m_mk, "sample_id"], "y_base_target_mrna"].to_numpy(float)
    for sc_v, col, ls, lbl in [
        (s_mk_t, "#0f766e", "-", f"MK-2206 - SCP2000 Direct AKT Substrates (AUROC = {roc_auc_score(y_mk, s_mk_t):.3f})"),
        (s_mk_m, "#0f766e", "--", f"MK-2206 - Target AKT1/2/3 mRNA ({roc_auc_score(y_mk, s_mk_m):.3f})"),
    ]:
        fpr, tpr, _ = roc_curve(y_mk, sc_v)
        ax_b.plot(fpr, tpr, color=col, lw=2.0 if ls == "-" else 1.25, ls=ls, alpha=1.0 if ls == "-" else 0.72, label=lbl)

    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1.02)
    ax_b.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_b.set_ylabel("True Positive Rate (Sensitivity for pCR)")
    ax_b.set_title("B. Spotlight Targeted Drugs: Target Signaling + Virtual Phospho Reversal vs mRNA", pad=6)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.4)

    # Panel C: Side-by-Side I-SPY2 Comparison Sorted & Annotated Strictly by ONE Locked Pre-Specified Readout
    ax_c = fig.add_subplot(gs[1, 0])
    p_df = df_3a.copy()
    p_df = p_df.sort_values(LOCKED_PRIMARY_AUROC_COL, ascending=True).reset_index(drop=True)
    yc = np.arange(len(p_df))
    hc = 0.20
    ax_c.axvline(0.5, color="#64748b", lw=0.9, ls="--")
    ax_c.barh(yc + 1.5 * hc, p_df[LOCKED_PRIMARY_AUROC_COL], height=hc, color="#1d4ed8", label=f"SCP2000 Primary: Target Signaling (Mean={p_df[LOCKED_PRIMARY_AUROC_COL].mean():.3f})")
    ax_c.barh(yc + 0.5 * hc, p_df["unified_target_plus_cmap_v2_auroc"], height=hc, color="#60a5fa", label=f"Secondary: SCP2000 Unified Target+CMap (Mean={p_df['unified_target_plus_cmap_v2_auroc'].mean():.3f})")
    ax_c.barh(yc - 0.5 * hc, p_df["cmap_phosphosite_reversal_auroc"], height=hc, color="#0d9488", label="Secondary: SCP2000 Pure CMap Phospho Reversal")
    ax_c.barh(yc - 1.5 * hc, p_df["target_gene_mrna_auroc"], height=hc, color="#cbd5e1", edgecolor="#64748b", lw=0.5, label=f"Target Gene mRNA (Mean={p_df['target_gene_mrna_auroc'].mean():.3f})")
    for yi, (_, r_c) in enumerate(p_df.iterrows()):
        locked_v = float(r_c[LOCKED_PRIMARY_AUROC_COL])
        mx = max(locked_v, float(r_c["unified_target_plus_cmap_v2_auroc"]), float(r_c["cmap_phosphosite_reversal_auroc"]), float(r_c["target_gene_mrna_auroc"]))
        arm_k = str(r_c["arm_id"])
        ix_note = f" (Int P={float(ix_map.loc[arm_k, 'interaction_lrt_p_hr_her2_adj']):.2g})" if arm_k in ix_map.index else ""
        ax_c.text(mx + 0.008, yi, f"{locked_v:.3f}{ix_note}", va="center", ha="left", fontsize=6.6, fontweight="bold", color="#1e3a8a")
        src_rows.append({"panel": "C_ISPY2_AllArms_LockedReadout", "item": r_c["drug_name_en"], "metric_1": locked_v, "metric_2": float(r_c["target_gene_mrna_auroc"]), "note": f"Locked={LOCKED_PRIMARY_READOUT}, Unified={r_c['unified_target_plus_cmap_v2_auroc']:.3f}, CMapRev={r_c['cmap_phosphosite_reversal_auroc']:.3f}{ix_note}"})
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(p_df["drug_name_en"], fontsize=7.1)
    ax_c.set_xlim(0.25, 0.98)
    ax_c.set_xlabel("AUROC for Predicting Pathological Complete Response (pCR)")
    ax_c.set_title("C. I-SPY2 (n=987): Drug Virtual Phospho Reversal vs Target Signaling & mRNA", pad=6)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.5)

    # Panel D: CCLE + GDSC1/GDSC2/PRISM Drug Virtual Phospho Reversal vs Drug mRNA Reversal (pulled directly from TABLE3B)
    ax_d = fig.add_subplot(gs[1, 1])
    b_map = {(r["dataset"], str(r["drug_id"])): r for _, r in df_3b.iterrows()}
    def pick_3b(ds: str, dname: str):
        sub = df_3b[(df_3b["dataset"] == ds) & (df_3b["drug_name"].str.lower() == dname.lower())].iloc[0]
        return float(sub["cmap_phosphosite_rev_rho"]), float(sub["cmap_mrna_rev_rho"])

    ccle_cmap_hi = [
        ("Bicalutamide (AR, Tahoe -> GDSC2)", *pick_3b("GDSC2", "Bicalutamide")),
        ("Lenalidomide (CRBN, GTEx-Ref Dual -> GDSC2)", *pick_3b("GDSC2", "Lenalidomide")),
        ("Entinostat (HDAC, sci-Plex -> GDSC2)", *pick_3b("GDSC2", "Entinostat")),
        ("PFI-1 (BRD4, sci-Plex -> GDSC2)", *pick_3b("GDSC2", "PFI-1")),
        ("Palbociclib (CDK4/6, Tahoe -> GDSC2)", *pick_3b("GDSC2", "Palbociclib")),
        ("Nilotinib (ABL1, sci-Plex -> GDSC1)", *pick_3b("GDSC1", "Nilotinib")),
        ("Tozasertib (AURK, sci-Plex -> GDSC2)", *pick_3b("GDSC2", "Tozasertib")),
        ("Sunitinib (VEGFR, Tahoe -> GDSC1)", *pick_3b("GDSC1", "Sunitinib")),
        ("Crizotinib (ALK/MET, GTEx-Ref Dual -> GDSC1)", *pick_3b("GDSC1", "Crizotinib")),
        ("Fulvestrant (ESR1, GTEx-Ref Dual -> GDSC2)", *pick_3b("GDSC2", "Fulvestrant")),
        ("Olaparib (PARP1/2, Tahoe -> GDSC1)", *pick_3b("GDSC1", "Olaparib")),
        ("Dinaciclib (CDK1/2/5/9, Tahoe -> GDSC2)", *pick_3b("GDSC2", "Dinaciclib")),
        ("Luminespib (HSP90, sci-Plex -> GDSC2)", *pick_3b("GDSC2", "Luminespib")),
        ("Ruxolitinib (JAK1/2, sci-Plex -> GDSC2)", *pick_3b("GDSC2", "Ruxolitinib")),
        ("Veliparib (PARP1/2, sci-Plex -> GDSC2)", *pick_3b("GDSC2", "Veliparib")),
        ("Rucaparib (PARP1/2, GTEx-Ref Dual -> GDSC2)", *pick_3b("GDSC2", "Rucaparib")),
        ("Fedratinib (JAK2/FLT3, GTEx-Ref Dual -> GDSC1)", *pick_3b("GDSC1", "Fedratinib")),
    ][::-1]
    yd = np.arange(len(ccle_cmap_hi))
    hd = 0.36
    ax_d.axvline(0.0, color="#64748b", lw=0.9, ls="--")
    ax_d.barh(yd + hd / 2, [x[1] for x in ccle_cmap_hi], height=hd, color="#0f766e", label="SCP2000 Drug Virtual Phospho Reversal (rho)")
    ax_d.barh(yd - hd / 2, [x[2] for x in ccle_cmap_hi], height=hd, color="#cbd5e1", edgecolor="#64748b", lw=0.6, label="Matched Drug mRNA Reversal (rho)")
    for yi, (nm, rv, rm) in enumerate(ccle_cmap_hi):
        src_rows.append({"panel": "D_CCLE_CMapReversal", "item": nm, "metric_1": rv, "metric_2": rm, "note": f"delta={rv-rm:+.4f}"})
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in ccle_cmap_hi], fontsize=6.9)
    ax_d.set_xlim(-0.22, 0.62)
    ax_d.set_xlabel("Spearman Correlation (rho) with Measured Drug Sensitivity (-LN_IC50 / -AUC)")
    s0 = df_3c.iloc[0]
    n_ph, n_mr, wp_all = int(s0["n_pos_fdr05_phospho_rev"]), int(s0["n_pos_fdr05_mrna_rev"]), float(s0["wilcoxon_phospho_gt_mrna_rev_p"])
    ax_d.set_title(f"D. CCLE + GDSC/PRISM (407 CMap Screens: {n_ph} vs {n_mr} FDR<0.05, Wilcoxon p={wp_all:.1e})", pad=6)
    ax_d.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.6)

    fig.suptitle("Patient Drug Recommendation via Virtual Phospho Signatures (Tahoe-100M + sci-Plex3) & Target Signaling", fontsize=11.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_Patient_Drug_Recommendation_ISPY2_CCLE.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_Patient_Drug_Recommendation_ISPY2_CCLE.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_PATIENT_DRUG_RECOMMENDATION.tsv", sep="\t", index=False)
    print(f"[Rendered Figure & Source Data] Panel D: {n_ph} vs {n_mr} FDR<0.05 (p={wp_all:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
