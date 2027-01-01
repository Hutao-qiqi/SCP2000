#!/usr/bin/env python3
"""Fits a joint competing-interactions Cox proportional hazards model with Breslow ties on the
JAVELIN Renal 101 clinical trial cohort (n=726) using portable path resolution. Outputs
standardized hazard ratio and interaction statistics in a tab-separated table to test
whether predicted kinase activity adds independent treatment-interaction signal alongside
competing clinical and transcriptomic covariates.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT / "analyses" / "_shared") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "analyses" / "_shared"))
from paths import get_source_data_root, require_tier2_path, resolve_source_data_path


def _zscore(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    sd = float(np.std(arr))
    if not np.isfinite(sd) or sd <= 1e-12:
        raise ValueError("Cannot standardize constant or non-finite predictor vector.")
    return (arr - float(np.mean(arr))) / sd


def fit_cox_breslow(tv: np.ndarray, ev: np.ndarray, X: np.ndarray):
    """Fit Breslow partial-likelihood Cox PH model via damped Newton-Raphson."""
    order = np.argsort(-tv)
    t_s, e_s, X_s = tv[order], ev[order], X[order]

    def nll_grad_hess(beta: np.ndarray):
        xb = X_s @ beta
        exb = np.exp(np.clip(xb, -40, 40))
        ll = 0.0
        g = np.zeros_like(beta)
        H = np.zeros((len(beta), len(beta)))
        cum_exb = 0.0
        cum_xexb = np.zeros_like(beta)
        cum_xxexb = np.zeros((len(beta), len(beta)))
        i, n = 0, len(t_s)
        while i < n:
            j = i
            while j < n and t_s[j] == t_s[i]:
                j += 1
            cum_exb += exb[i:j].sum()
            cum_xexb += (X_s[i:j] * exb[i:j, None]).sum(axis=0)
            cum_xxexb += X_s[i:j].T @ (X_s[i:j] * exb[i:j, None])
            d_ev = e_s[i:j].sum()
            if d_ev > 0:
                s_x = (X_s[i:j] * e_s[i:j, None]).sum(axis=0)
                ll += xb[i:j].dot(e_s[i:j]) - d_ev * np.log(cum_exb)
                r1 = cum_xexb / cum_exb
                r2 = cum_xxexb / cum_exb
                g += s_x - d_ev * r1
                H -= d_ev * (r2 - np.outer(r1, r1))
            i = j
        return -ll, -g, -H

    b = np.zeros(X.shape[1], dtype=float)
    for _ in range(30):
        _, g_v, H_v = nll_grad_hess(b)
        step = np.linalg.solve(H_v + 1e-9 * np.eye(len(b)), g_v)
        b -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    _, _, H_v = nll_grad_hess(b)
    se = np.sqrt(np.diag(np.linalg.inv(H_v)))
    pv = 2.0 * (1.0 - norm.cdf(np.abs(b / se)))
    f_v, _, _ = nll_grad_hess(b)
    return b, se, pv, -f_v


def build_fig6d_joint_cox_table(input_tsv: Path, output_tsv: Path) -> Path:
    df = pd.read_csv(input_tsv, sep="\t")
    required_cols = [
        "pfs_months", "pfs_event", "arm_indicator",
        "ImmInf_minus_VEGFR_PredActivity", "IMmotion_Teff5", "Motzer_Angio26",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in {input_tsv}: {missing}")

    t = df["pfs_months"].to_numpy(float)
    e = df["pfs_event"].to_numpy(float)
    arm = df["arm_indicator"].to_numpy(float)
    s_scp = _zscore(df["ImmInf_minus_VEGFR_PredActivity"].to_numpy(float))
    s_mot = _zscore(_zscore(df["IMmotion_Teff5"].to_numpy(float)) - _zscore(df["Motzer_Angio26"].to_numpy(float)))
    n_pat = int(len(df))
    n_ev = int(np.nansum(e))

    b_s, se_s, pv_s, _ = fit_cox_breslow(t, e, np.column_stack([arm, s_scp, arm * s_scp]))
    b_m, se_m, pv_m, _ = fit_cox_breslow(t, e, np.column_stack([arm, s_mot, arm * s_mot]))
    _, _, _, ll_base_m = fit_cox_breslow(t, e, np.column_stack([arm, s_scp, s_mot, arm * s_mot]))
    _, _, _, ll_base_s = fit_cox_breslow(t, e, np.column_stack([arm, s_scp, s_mot, arm * s_scp]))
    b_j, se_j, pv_j, ll_j = fit_cox_breslow(t, e, np.column_stack([arm, s_scp, s_mot, arm * s_scp, arm * s_mot]))

    rows = [
        {
            "trial": f"JAVELIN Renal 101 (Phase III, n={n_pat})",
            "model_specification": "Single_Biomarker_Cox_Interaction",
            "interaction_term": "Arm x SCP2000_ImmInf_minus_VEGFR_133k",
            "n_patients": n_pat,
            "n_events": n_ev,
            "interaction_hr_per_sd": round(float(np.exp(b_s[2])), 4),
            "ci95_lo": round(float(np.exp(b_s[2] - 1.96 * se_s[2])), 4),
            "ci95_hi": round(float(np.exp(b_s[2] + 1.96 * se_s[2])), 4),
            "wald_p": float(f"{pv_s[2]:.6g}"),
            "nested_lrt_p": np.nan,
        },
        {
            "trial": f"JAVELIN Renal 101 (Phase III, n={n_pat})",
            "model_specification": "Single_Biomarker_Cox_Interaction",
            "interaction_term": "Arm x Published_Motzer_Teff5_minus_Angio26_RNA",
            "n_patients": n_pat,
            "n_events": n_ev,
            "interaction_hr_per_sd": round(float(np.exp(b_m[2])), 4),
            "ci95_lo": round(float(np.exp(b_m[2] - 1.96 * se_m[2])), 4),
            "ci95_hi": round(float(np.exp(b_m[2] + 1.96 * se_m[2])), 4),
            "wald_p": float(f"{pv_m[2]:.6g}"),
            "nested_lrt_p": np.nan,
        },
        {
            "trial": f"JAVELIN Renal 101 (Phase III, n={n_pat})",
            "model_specification": "Joint_HeadToHead_Competing_Interactions_Cox",
            "interaction_term": "Arm x SCP2000_ImmInf_minus_VEGFR_133k (co-adjusted for Arm x Motzer_RNA)",
            "n_patients": n_pat,
            "n_events": n_ev,
            "interaction_hr_per_sd": round(float(np.exp(b_j[3])), 4),
            "ci95_lo": round(float(np.exp(b_j[3] - 1.96 * se_j[3])), 4),
            "ci95_hi": round(float(np.exp(b_j[3] + 1.96 * se_j[3])), 4),
            "wald_p": round(float(pv_j[3]), 5),
            "nested_lrt_p": round(float(1.0 - chi2.cdf(2.0 * (ll_j - ll_base_m), 1)), 5),
        },
        {
            "trial": f"JAVELIN Renal 101 (Phase III, n={n_pat})",
            "model_specification": "Joint_HeadToHead_Competing_Interactions_Cox",
            "interaction_term": "Arm x Published_Motzer_Teff5_minus_Angio26_RNA (co-adjusted for Arm x SCP2000)",
            "n_patients": n_pat,
            "n_events": n_ev,
            "interaction_hr_per_sd": round(float(np.exp(b_j[4])), 4),
            "ci95_lo": round(float(np.exp(b_j[4] - 1.96 * se_j[4])), 4),
            "ci95_hi": round(float(np.exp(b_j[4] + 1.96 * se_j[4])), 4),
            "wald_p": round(float(pv_j[4]), 5),
            "nested_lrt_p": round(float(1.0 - chi2.cdf(2.0 * (ll_j - ll_base_s), 1)), 5),
        },
    ]
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_tsv, sep="\t", index=False)
    print(f"Wrote {output_tsv}")
    return output_tsv


def main() -> int:
    in_override = os.environ.get("FIG6A_JAVELIN_TSV", "").strip()
    in_tsv = Path(in_override) if in_override else resolve_source_data_path("Fig6", "Fig6a_JAVELIN_726_Patients.tsv")
    if not in_tsv.exists():
        for alt in (
            get_source_data_root() / "curated_panels" / "Fig6a_JAVELIN_726_Patients.tsv",
            get_source_data_root() / "registered_panels" / "Fig6a_JAVELIN_726_Patients.tsv",
            get_source_data_root() / "Fig6a_JAVELIN_726_Patients.tsv",
        ):
            if alt.exists():
                in_tsv = alt
                break
    require_tier2_path(in_tsv, description="Fig6a_JAVELIN_726_Patients.tsv", module_id="19_intra_genotype_rct_stratification", tier=1)
    out_dir = Path(os.environ.get("REPRO_OUT_DIR", str(Path(__file__).resolve().parents[1] / "output" / "tables")))
    build_fig6d_joint_cox_table(in_tsv, out_dir / "Fig6d_JAVELIN_Joint_HeadToHead_Cox.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
