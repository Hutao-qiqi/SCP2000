#!/usr/bin/env python3
"""Validates therapeutic efficacy and drug-sensitivity prediction for IGF1R signaling across I-SPY2 neoadjuvant breast cancer arms (ganitumab n=106 versus paclitaxel control n=179), CCLE cell-line inhibitor screens (n=1,707), and patient-derived xenograft models (PDXE n=399; NCI PDMR n=1,160). Compares uncentered predicted signaling against receptor mRNA using AUROC, Spearman correlation, and partial correlation."""
from __future__ import annotations
import os, pickle, shutil

from collections import defaultdict
import glob
import math
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_DIR = EXP_DIR / "tables"
CMAP_H5 = DATA_DIR / "cmap_drug_signatures_igf1r.h5"


def urow(v: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0)
    return x / max(float(np.linalg.norm(x)), 1e-8)


def z1(v: np.ndarray) -> np.ndarray:
    return (v - np.mean(v)) / max(float(np.std(v, ddof=1)), 1e-8)


def auroc_ci_p(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 20261130) -> Tuple[float, float, float, float]:
    ok = np.isfinite(y) & np.isfinite(s)
    yv, sv = y[ok].astype(int), s[ok].astype(float)
    auc = float(roc_auc_score(yv, sv))
    p_mw = float(stats.mannwhitneyu(sv[yv == 1], sv[yv == 0], alternative="two-sided").pvalue)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(yv == 1), np.flatnonzero(yv == 0)
    bs = [roc_auc_score(yv[np.concatenate([ip, in_])], sv[np.concatenate([ip, in_])])
          for ip, in_ in ((rng.choice(pos, len(pos), True), rng.choice(neg, len(neg), True)) for _ in range(n_boot))]
    return round(auc, 4), round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4), p_mw


def spearman_ci_p(x: np.ndarray, y: np.ndarray, n_boot: int = 500, seed: int = 20261130) -> Tuple[float, float, float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok].astype(float), y[ok].astype(float)
    if len(xv) < 10 or np.std(xv) < 1e-10 or np.std(yv) < 1e-10:
        return np.nan, np.nan, np.nan, np.nan
    rho, p = stats.spearmanr(xv, yv)
    rng = np.random.default_rng(seed)
    n = len(xv)
    bs = []
    for _ in range(n_boot):
        ii = rng.integers(0, n, size=n)
        if np.std(xv[ii]) > 1e-10 and np.std(yv[ii]) > 1e-10:
            bs.append(stats.spearmanr(xv[ii], yv[ii])[0])
    lo, hi = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))) if bs else (float(rho), float(rho))
    return round(float(rho), 4), round(lo, 4), round(hi, 4), float(p)



def partial_corr(y: np.ndarray, x: np.ndarray, covs: np.ndarray, rank_transform: bool = True) -> Tuple[float, float]:
    """Partial Spearman (or Pearson) correlation between y and x controlling for covs."""
    yv = np.asarray(y, dtype=np.float64)
    xv = np.asarray(x, dtype=np.float64)
    C = np.asarray(covs, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    ok = np.isfinite(yv) & np.isfinite(xv) & np.all(np.isfinite(C), axis=1)
    n = int(ok.sum())
    if n < C.shape[1] + 8:
        return np.nan, np.nan
    yk, xk, Ck = yv[ok], xv[ok], C[ok]
    if rank_transform:
        yk = stats.rankdata(yk)
        xk = stats.rankdata(xk)
        Ck = np.column_stack([stats.rankdata(Ck[:, j]) for j in range(Ck.shape[1])])
    A = np.column_stack([np.ones(n), Ck])
    ey = yk - A @ np.linalg.lstsq(A, yk, rcond=None)[0]
    ex = xk - A @ np.linalg.lstsq(A, xk, rcond=None)[0]
    if float(np.std(ey)) < 1e-10 or float(np.std(ex)) < 1e-10:
        return 0.0, 1.0
    r = float(np.corrcoef(ey, ex)[0, 1])
    df = max(1, n - C.shape[1] - 2)
    t_v = r * math.sqrt(df / max(1.0 - r * r, 1e-12))
    return round(r, 4), float(2.0 * stats.t.sf(abs(t_v), df=df))


def eval_binary_row(scope_n: str, b_label: str, y_arr: np.ndarray, vec: np.ndarray) -> dict:
    ok = np.isfinite(vec) & np.isfinite(y_arr)
    yk, vk = y_arr[ok].astype(int), vec[ok].astype(float)
    auc, lo, hi, pmw = auroc_ci_p(yk, vk)
    hi_g = vk >= np.median(vk)
    lo_g = ~hi_g
    a, b = int(yk[hi_g].sum()), int(hi_g.sum() - yk[hi_g].sum())
    c, d = int(yk[lo_g].sum()), int(lo_g.sum() - yk[lo_g].sum())
    _, fp = stats.fisher_exact([[a, b], [c, d]])
    or_v = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return {
        "cohort": scope_n, "biomarker": b_label, "n_patients": int(len(yk)), "n_pcr": int(yk.sum()),
        "auroc": auc, "auroc_ci95_low": lo, "auroc_ci95_high": hi, "mann_whitney_p": pmw,
        "high_group_pcr_pct": round(100.0 * a / max(hi_g.sum(), 1), 1), "high_group_counts": f"{a}/{int(hi_g.sum())}",
        "low_group_pcr_pct": round(100.0 * c / max(lo_g.sum(), 1), 1), "low_group_counts": f"{c}/{int(lo_g.sum())}",
        "odds_ratio": round(float(or_v), 2), "fisher_p": float(fp),
    }


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)

    with h5py.File(CMAP_H5, "r") as hf:
        vocab = [x.decode() for x in hf["axes/rna_vocab_19938"][:]]
        s_nm = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_dY = hf["sciplex3_188_drugs_k562/delta_Y_total_33101"][:]
        s_dD = hf["sciplex3_188_drugs_k562/delta_D_shared_33101"][:]
        s_dR = hf["sciplex3_188_drugs_k562/delta_rna_fit_z_19938"][:]
        t_nm = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_moa = [x.decode() for x in hf["tahoe_379_drugs/moa_fine"][:]]
        t_dY = hf["tahoe_379_drugs/delta_Y_total_33101"][:]
        t_dR = hf["tahoe_379_drugs/delta_rna_fit_z_19938"][:]

    g2j = {g: i for i, g in enumerate(vocab)}
    igf_ii = [i for i, n in enumerate(s_nm) if any(k in n.lower() for k in ["bms-536924", "bms-754807"])]
    uY_igf1r = urow(np.mean([urow(s_dY[i]) for i in igf_ii], axis=0))

    def cmap_pair(specs: List[Tuple[str, str, str]]) -> Tuple[np.ndarray, np.ndarray, str]:
        ys, rs, matched = [], [], []
        for src, mode, key in specs:
            if src == "tahoe":
                for i, (n, m) in enumerate(zip(t_nm, t_moa)):
                    if (m == key) if mode == "moa" else (key.lower() in n.lower()):
                        ys.append(urow(t_dY[i])); rs.append(urow(t_dR[i])); matched.append(n)
            else:
                for i, n in enumerate(s_nm):
                    if key.lower() in n.lower():
                        ys.append(urow(s_dY[i])); rs.append(urow(s_dR[i])); matched.append(n)
        return urow(np.mean(ys, axis=0)), urow(np.mean(rs, axis=0)), "; ".join(dict.fromkeys(matched))

    # =========================================================================
    # LAYER 3: I-SPY2 Ganitumab Arm (n=106) vs. Paclitaxel Control Arm (n=179)
    # =========================================================================
    clin_ispy = pd.read_csv(DATA_DIR / "ispy2_988_clinical.tsv", sep="\t")
    u_mask = clin_ispy["is_unique_patient"].to_numpy(bool)
    clin_u = clin_ispy[u_mask].reset_index(drop=True)
    clin_u["pid_str"] = clin_u["patient_id"].astype(str).str.replace(".0", "", regex=False).str.strip()
    mc_ispy = dict(np.load(DATA_DIR / "ispy2_988_mrna_controls.npz", allow_pickle=False))
    R_ispy_raw = mc_ispy["raw_log2_mapped"][u_mask].astype(float)
    df_pt_rec = pd.read_csv(DATA_DIR / "ispy2_patient_target_mrna_ref.tsv", sep="\t").set_index("sample_id")

    with h5py.File(DATA_DIR / "igf1r_multiomics_v2_decoded.h5", "r") as ho:
        gs_ispy = [x.decode() for x in ho["ispy2/gene_symbols"][:]]
        Y_ispy = ho["ispy2/Y_total"][:][u_mask].astype(float)
        D_ispy = ho["ispy2/D_shared"][:][u_mask].astype(float)
        F0_ispy = (ho["ispy2/F0"][:][u_mask].astype(float) if "F0" in ho["ispy2"] else (Y_ispy - D_ispy))
        hgnc_ispy = [x.decode() for x in ho["ispy2/hgnc_symbols"][:]]
    h2j_ispy = {h: i for i, h in enumerate(hgnc_ispy)}

    igf_irs_cols = [i for i, g in enumerate(gs_ispy) if g in ("IGF1R", "IRS1", "IRS2")]
    dsh_pw_all = D_ispy[:, igf_irs_cols].mean(1)
    f0_pw_all = F0_ispy[:, igf_irs_cols].mean(1)
    rev_site_all = -(Y_ispy @ uY_igf1r)
    rev_f0_all = -(F0_ispy @ uY_igf1r)
    pw_mrna_cols = [g2j[g] for g in ("IGF1R", "IRS1", "IRS2", "AKT1", "AKT2", "MTOR") if g in g2j]
    pw_mrna_all = np.nanmean(R_ispy_raw[:, pw_mrna_cols], axis=1)

    gan_m = (clin_u["arm"] == "Paclitaxel + Ganitumab").to_numpy()
    ctr_m = (clin_u["arm"] == "Paclitaxel").to_numpy()
    gan_y = clin_u.loc[gan_m, "pcr"].to_numpy(int)
    ctr_y = clin_u.loc[ctr_m, "pcr"].to_numpy(int)

    # Pure uncentered 091c6ea2 virtual phosphorylation drug reversal (BMS-536924/754807 cosine reversal on Y_total; ZERO K_direct, ZERO mitotic kinases!)
    s_orig_gan = rev_site_all[gan_m]
    s_orig_ctr = rev_site_all[ctr_m]

    rppa298_p = pd.read_csv(DATA_DIR / "ispy2_gse298828_rppa_patient_aligned.tsv", sep="\t")
    rppa298_p["pid_str"] = rppa298_p["pid_str"].astype(str).str.strip()

    gan_df = clin_u[gan_m].copy()
    gan_df["IGF1R_mRNA_log2"] = R_ispy_raw[gan_m, g2j["IGF1R"]]
    gan_df["IGF1R_INSR_mRNA_z"] = df_pt_rec.loc[gan_df["sample_id"], "y_base_target_mrna"].to_numpy(float)
    gan_df["v2_Predicted_IGF1R_Signaling_Score"] = s_orig_gan
    gan_df["v2_Pure_Virtual_Phospho_Score"] = rev_site_all[gan_m]
    gan_df["F0_Predicted_Parent_Protein_Score"] = rev_f0_all[gan_m]
    gan_df["Pathway_mRNA_Composite"] = pw_mrna_all[gan_m]
    gan_merged = gan_df.merge(
        rppa298_p[["pid_str", "IGF-1 Rec beta total", "IGF1R Y1131/IR Y1146", "IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151", "IRS1 S612", "AKT S473", "AKT T308", "mTOR S2448", "FOXO1 T24/FOXO3a T32"]],
        on="pid_str", how="left"
    )
    gan_merged.to_csv(TBL_DIR / "TABLE_L3_ISPY2_GANITUMAB_PATIENT_SCORES.tsv", sep="\t", index=False)

    cov_gan_mrna = np.column_stack([R_ispy_raw[gan_m, g2j["IGF1R"]], pw_mrna_all[gan_m]])
    cov_ctr_mrna = np.column_stack([R_ispy_raw[ctr_m, g2j["IGF1R"]], pw_mrna_all[ctr_m]])
    def _eval_l3_with_partial(scope_n: str, b_label: str, y_arr: np.ndarray, vec: np.ndarray, cov_m: np.ndarray, cov_f0: np.ndarray) -> dict:
        row = eval_binary_row(scope_n, b_label, y_arr, vec)
        prm, ppm = partial_corr(y_arr, vec, cov_m, rank_transform=False)
        prf, ppf = partial_corr(y_arr, vec, cov_f0, rank_transform=False)
        row["partial_r_vs_pcr_adj_target_pathway_mrna"] = prm
        row["partial_p_vs_pcr_adj_target_pathway_mrna"] = ppm
        row["partial_r_vs_pcr_adj_f0"] = prf
        row["partial_p_vs_pcr_adj_f0"] = ppf
        return row
    df_l3 = pd.DataFrame([
        _eval_l3_with_partial("Paclitaxel + Ganitumab Arm (GSE194040)", "v2 Predicted IGF1R Signaling Activity (Primary)", gan_y, s_orig_gan, cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("Paclitaxel Control Arm (GSE194040)", "v2 Predicted IGF1R Signaling Activity (Control Arm)", ctr_y, s_orig_ctr, cov_ctr_mrna, rev_f0_all[ctr_m]),
        _eval_l3_with_partial("Paclitaxel + Ganitumab Arm (GSE194040)", "RNA-Predicted Parent Protein F0 Baseline (IGF1R Reversal)", gan_y, rev_f0_all[gan_m], cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("Paclitaxel Control Arm (GSE194040)", "RNA-Predicted Parent Protein F0 Baseline (Control Arm)", ctr_y, rev_f0_all[ctr_m], cov_ctr_mrna, rev_f0_all[ctr_m]),
        _eval_l3_with_partial("Paclitaxel + Ganitumab Arm (GSE194040)", "RNA-Predicted Parent Protein F0 Baseline (IGF1R/IRS1/IRS2 Mean)", gan_y, f0_pw_all[gan_m], cov_gan_mrna, f0_pw_all[gan_m]),
        _eval_l3_with_partial("Paclitaxel + Ganitumab Arm (GSE194040)", "v2 Direct Pathway Stoichiometry D_shared (IGF1R/IRS1/IRS2, No Mitotic Kinases)", gan_y, dsh_pw_all[gan_m], cov_gan_mrna, f0_pw_all[gan_m]),
        _eval_l3_with_partial("Paclitaxel Control Arm (GSE194040)", "v2 Direct Pathway Stoichiometry D_shared (Control Arm)", ctr_y, dsh_pw_all[ctr_m], cov_ctr_mrna, f0_pw_all[ctr_m]),
        _eval_l3_with_partial("Paclitaxel + Ganitumab Arm (GSE194040)", "Pathway mRNA Expression Baseline (IGF1R/IRS1/IRS2/AKT1/AKT2/MTOR)", gan_y, pw_mrna_all[gan_m], cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("Paclitaxel + Ganitumab Arm (GSE194040)", "IGF1R/INSR Target mRNA Expression", gan_y, gan_merged["IGF1R_INSR_mRNA_z"].to_numpy(float), cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("Paclitaxel + Ganitumab Arm (GSE194040)", "IGF1R Single-Gene mRNA Expression", gan_y, gan_merged["IGF1R_mRNA_log2"].to_numpy(float), cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("Paclitaxel Control Arm (GSE194040)", "IGF1R Single-Gene mRNA Expression (Control Arm)", ctr_y, R_ispy_raw[ctr_m, g2j["IGF1R"]], cov_ctr_mrna, rev_f0_all[ctr_m]),
        _eval_l3_with_partial("LCM-RPPA Matched Ganitumab Subset (GSE298828)", "Measured LCM-RPPA Total IGF1R Protein", gan_y, gan_merged["IGF-1 Rec beta total"].to_numpy(float), cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("LCM-RPPA Matched Ganitumab Subset (GSE298828)", "Measured LCM-RPPA Phospho-IGF1R Y1135/Y1136", gan_y, gan_merged["IGF-1 Rec Y1135/Y1136_Insulin Rec Y1150/Y1151"].to_numpy(float), cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("LCM-RPPA Matched Ganitumab Subset (GSE298828)", "Measured LCM-RPPA Phospho-IRS1 S612", gan_y, gan_merged["IRS1 S612"].to_numpy(float), cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("LCM-RPPA Matched Ganitumab Subset (GSE298828)", "Measured LCM-RPPA Phospho-AKT S473", gan_y, gan_merged["AKT S473"].to_numpy(float), cov_gan_mrna, rev_f0_all[gan_m]),
        _eval_l3_with_partial("LCM-RPPA Matched Ganitumab Subset (GSE298828)", "Measured LCM-RPPA Phospho-mTOR S2448", gan_y, gan_merged["mTOR S2448"].to_numpy(float), cov_gan_mrna, rev_f0_all[gan_m]),
    ])
    df_l3.to_csv(TBL_DIR / "TABLE_L3_ISPY2_GANITUMAB_CLINICAL_AND_RPPA.tsv", sep="\t", index=False)

    # =========================================================================
    # LAYER 7: Novartis PDXE + NCI PDMR — Drug Virtual Phosphorylation Reversal
    # vs. Drug Virtual mRNA Reversal, Target mRNA, and IGF1R mRNA
    # =========================================================================
    shutil.copy2(DATA_DIR / "public_igf1r_trial_literature_audit.tsv", TBL_DIR / "TABLE_L3B_PUBLIC_IGF1R_TRIAL_AUDIT.tsv")
    mean_u_bms = np.mean([urow(s_dY[i]) for i in igf_ii], axis=0)
    norm_mean_u_bms = max(float(np.linalg.norm(mean_u_bms)), 1e-8)
    with (DATA_DIR / "ccle_20_igf1r_inhibitor_screens.pkl").open("rb") as fh:
        l4_pk = pickle.load(fh)
    s_rev_ccle = -np.mean(l4_pk["Y_dot_bms2_ccle"].astype(np.float64), axis=1) / norm_mean_u_bms
    igf1r_mrna_ccle = l4_pk["igf1r_mrna_ccle"].astype(np.float64)
    l4_rows = []
    s_f0_ccle = (
        -np.mean(l4_pk["F0_dot_bms2_ccle"].astype(np.float64), axis=1) / norm_mean_u_bms
        if "F0_dot_bms2_ccle" in l4_pk else None
    )
    for sc in l4_pk["screens"]:
        rr = sc["rows_idx"]
        yv = sc["y_sens"]
        rv, vl, vh, vp = spearman_ci_p(s_rev_ccle[rr], yv, n_boot=500, seed=20261130)
        rm, ml, mh, mp = spearman_ci_p(igf1r_mrna_ccle[rr], yv, n_boot=500, seed=20261130)
        prm, ppm = partial_corr(yv, s_rev_ccle[rr], igf1r_mrna_ccle[rr], rank_transform=True)
        if s_f0_ccle is not None:
            rf0, _, _, pf0 = spearman_ci_p(s_f0_ccle[rr], yv, n_boot=500, seed=20261130)
            prf, ppf = partial_corr(yv, s_rev_ccle[rr], s_f0_ccle[rr], rank_transform=True)
        else:
            rf0 = pf0 = prf = ppf = np.nan
        l4_rows.append({
            "screen_database": sc["screen_database"], "screen_id": sc["screen_id"],
            "drug_name": sc["drug_name"], "sensitivity_metric": sc["sensitivity_metric"],
            "n_cell_lines": int(len(yv)),
            "v2_spearman_rho": rv, "v2_ci95_low": vl, "v2_ci95_high": vh, "v2_p_value": vp,
            "f0_parent_protein_spearman_rho": rf0, "f0_parent_protein_p_value": pf0,
            "igf1r_mrna_spearman_rho": rm, "igf1r_mrna_ci95_low": ml, "igf1r_mrna_ci95_high": mh, "igf1r_mrna_p_value": mp,
            "partial_spearman_rho_v2_adj_igf1r_mrna": prm, "partial_spearman_p_v2_adj_igf1r_mrna": ppm,
            "partial_spearman_rho_v2_adj_f0": prf, "partial_spearman_p_v2_adj_f0": ppf,
            "delta_rho_v2_minus_mrna": round(rv - rm, 4),
        })
    pd.DataFrame(l4_rows).to_csv(TBL_DIR / "TABLE_L4_CCLE_IGF1R_INHIBITORS_SPEARMAN.tsv", sep="\t", index=False)

    with h5py.File(DATA_DIR / "igf1r_multiomics_v2_decoded.h5", "r") as ho:
        p_sids = [x.decode() for x in ho["pdxe_399/sample_ids"][:]]
        p_Y = ho["pdxe_399/Y_total"][:].astype(float)
        p_F0 = ho["pdxe_399/F0"][:].astype(float) if "F0" in ho["pdxe_399"] else (p_Y - ho["pdxe_399/D_shared"][:].astype(float) if "D_shared" in ho["pdxe_399"] else None)
        p_hg = [x.decode() for x in ho["pdxe_399/hgnc_symbols"][:]]
        m_sids = [x.decode() for x in ho["pdmr_1160/sample_ids"][:]]
        m_Y = ho["pdmr_1160/Y_total"][:].astype(float)
        m_F0 = ho["pdmr_1160/F0"][:].astype(float) if "F0" in ho["pdmr_1160"] else (m_Y - ho["pdmr_1160/D_shared"][:].astype(float) if "D_shared" in ho["pdmr_1160"] else None)
    h2j = {h: i for i, h in enumerate(p_hg)}
    p_R = np.nan_to_num(dict(np.load(DATA_DIR / "pdxe_399_mrna_controls.npz", allow_pickle=False))["raw_log2_mapped"].astype(float), nan=0.0)
    p_map = {s: i for i, s in enumerate(p_sids)}
    m_R = np.nan_to_num(dict(np.load(DATA_DIR / "pdmr_1160_mrna_controls.npz", allow_pickle=False))["raw_log2_mapped"].astype(float), nan=0.0)
    m_map = {s: i for i, s in enumerate(m_sids)}
    pat_to_idx = {}
    for i, s in enumerate(m_sids):
        pat_to_idx.setdefault(s.split("-")[0], []).append(i)

    def match_pdmr(mid: str) -> int:
        if mid in m_map:
            return m_map[mid]
        p0 = str(mid).split("-")[0]
        return pat_to_idx[p0][0] if p0 in pat_to_idx else -1

    mod = pd.read_csv(DATA_DIR / "xeva_pdxe_model.tsv", sep="\t")
    sm = pd.read_csv(DATA_DIR / "xeva_pdxe_sensitivity_model.tsv", sep="\t")
    sb = pd.read_csv(DATA_DIR / "xeva_pdxe_sensitivity_batch.tsv", sep="\t")
    sb["patient.id"] = sb["batch.name"].map(lambda s: str(s).split(".")[0])
    sb["drug"] = sb["batch.name"].map(lambda s: ".".join(str(s).split(".")[1:]))
    m_resp = mod.merge(sm, on="model.id", how="inner")
    m_resp = m_resp[m_resp["patient.id"].isin(p_map)].copy()
    sb_m = sb[sb["patient.id"].isin(p_map)].merge(mod[["patient.id", "tissue"]].drop_duplicates(), on="patient.id", how="inner")

    df_pc = pd.read_csv(DATA_DIR / "pdmr_pubchem_pi3k_akt_mtor_screens.tsv", sep="\t")
    df_pc["idx"] = df_pc["model_id"].map(match_pdmr)
    df_pc_m = df_pc[df_pc["idx"] >= 0]
    df_mp = pd.read_csv(DATA_DIR / "pdmr_mpact_in_vivo_everolimus.tsv", sep="\t")
    df_mp["evero_efsx4"] = pd.to_numeric(df_mp["EFSx4__Everolimus"], errors="coerce")
    df_mp["idx"] = df_mp["PDX model"].map(match_pdmr)
    mp_m = df_mp[df_mp["idx"] >= 0].dropna(subset=["evero_efsx4"]).groupby("idx", as_index=False)["evero_efsx4"].mean()

    pdx_tasks = [
        ("NCI PDMR (Dexheimer 2025)", "Ipatasertib (AKT1/2/3 Inhibitor)", "pdmr_aac", "Ipatasertib", None, [("tahoe", "name", "ipatasertib")], ["AKT1", "AKT2", "AKT3"]),
        ("NCI PDMR (Dexheimer 2025)", "Sapanisertib (mTORC1/2 Inhibitor)", "pdmr_aac", "Sapanisertib", None, [("tahoe", "name", "sapanisertib")], ["MTOR"]),
        ("NCI PDMR (Dexheimer 2025)", "Afuresertib (AKT1/2/3 Inhibitor)", "pdmr_aac", "Afuresertib", None, [("tahoe", "name", "ipatasertib"), ("tahoe", "name", "capivasertib")], ["AKT1", "AKT2", "AKT3"]),
        ("Novartis PDXE (Gao 2015) — Breast", "CLR457 (pan-PI3K Inhibitor)", "pdxe_bar", "CLR457", "BRCA", [("tahoe", "moa", "PI3K/AKT inhibitor")], ["PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG"]),
        ("Novartis PDXE (Gao 2015)", "Figitumumab (anti-IGF1R mAb, single agent)", "pdxe_bar_mab", "figitumumab", None, [("sciplex", "name", "bms-536924"), ("sciplex", "name", "bms-754807")], ["IGF1R"]),
        ("Novartis PDXE (Gao 2015) — Breast", "LFW527 + Everolimus (IGF1R TKI + mTOR)", "pdxe_tgi", "LFW527 + everolimus", "BRCA", [("sciplex", "name", "bms-536924"), ("tahoe", "name", "everolimus")], ["IGF1R", "MTOR"]),
        ("Novartis PDXE (Gao 2015)", "LFW527 + Binimetinib (IGF1R TKI + MEK)", "pdxe_tgi", "LFW527 + binimetinib", None, [("sciplex", "name", "bms-536924"), ("tahoe", "name", "trametinib")], ["IGF1R", "MAP2K1", "MAP2K2"]),
        ("NCI PDMR (Evrard 2025 In Vivo)", "Everolimus (mTOR Inhibitor, In Vivo)", "pdmr_mpact", "Everolimus", None, [("tahoe", "name", "everolimus")], ["MTOR"]),
        ("Novartis PDXE (Gao 2015) — Breast", "Buparlisib / BKM120 (pan-PI3K Inhibitor)", "pdxe_bar", "BKM120", "BRCA", [("tahoe", "name", "bimiralisib"), ("tahoe", "name", "gsk1059615")], ["PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG"]),
        ("Novartis PDXE (Gao 2015) — Breast", "Alpelisib / BYL719 (PI3Ka Inhibitor)", "pdxe_bar", "BYL719", "BRCA", [("tahoe", "moa", "PI3K/AKT inhibitor")], ["PIK3CA"]),
    ]

    l7_rows = []
    for repo_nm, reg_lbl, mode_k, d_raw, tf, cspecs, tgt_genes in pdx_tasks:
        uY_d, uR_d, matched_str = cmap_pair(cspecs)
        if mode_k in ("pdxe_bar", "pdxe_bar_mab"):
            sub = m_resp[(m_resp["drug"] == d_raw) & m_resp["best.average.response"].notna()]
            if tf:
                sub = sub[sub["tissue"] == tf]
            sub = sub.groupby("patient.id", as_index=False)["best.average.response"].mean()
            ii = [p_map[s] for s in sub["patient.id"]]
            y = -sub["best.average.response"].to_numpy(float)
            R_sub, Y_sub = p_R[ii], p_Y[ii]
            F0_sub = p_F0[ii] if p_F0 is not None else None
            ep_nm = "In Vivo Tumor Shrinkage (-BestAvgResponse)"
        elif mode_k == "pdxe_tgi":
            sub = sb_m[(sb_m["drug"] == d_raw) & sb_m["TGI"].notna()]
            if tf:
                sub = sub[sub["tissue"] == tf]
            sub = sub.groupby("patient.id", as_index=False)["TGI"].mean()
            ii = [p_map[s] for s in sub["patient.id"]]
            y = sub["TGI"].to_numpy(float)
            R_sub, Y_sub = p_R[ii], p_Y[ii]
            F0_sub = p_F0[ii] if p_F0 is not None else None
            ep_nm = "Vehicle-Controlled Tumor Growth Inhibition (TGI)"
        elif mode_k == "pdmr_aac":
            sub = df_pc_m[df_pc_m["drug_name"] == d_raw]
            ii = sub["idx"].to_numpy(int)
            y = sub["aac_sensitivity"].to_numpy(float)
            R_sub, Y_sub = m_R[ii], m_Y[ii]
            F0_sub = m_F0[ii] if m_F0 is not None else None
            ep_nm = "Dose-Response Sensitivity (AAC)"
        else:
            ii = mp_m["idx"].to_numpy(int)
            y = mp_m["evero_efsx4"].to_numpy(float)
            R_sub, Y_sub = m_R[ii], m_Y[ii]
            F0_sub = m_F0[ii] if m_F0 is not None else None
            ep_nm = "In Vivo Time-to-Quadrupling Ratio (EFSx4)"

        sv = -(Y_sub @ uY_d)
        ro_lbl = f"v2 Drug Virtual Phosphorylation Reversal ({matched_str})"

        sm_drug_rev = -(R_sub @ uR_d)
        sm_tgt = np.mean(R_sub[:, [g2j[g] for g in tgt_genes if g in g2j]], axis=1)
        sm_igf = R_sub[:, g2j["IGF1R"]]

        sm_pw = np.mean(R_sub[:, pw_mrna_cols], axis=1)
        rv, vlo, vhi, pv = spearman_ci_p(sv, y)
        rm_rev, _, _, pm_rev = spearman_ci_p(sm_drug_rev, y)
        rm_tgt, _, _, pm_tgt = spearman_ci_p(sm_tgt, y)
        rm_igf, mlo, mhi, pm_igf = spearman_ci_p(sm_igf, y)
        prm_tp, ppm_tp = partial_corr(y, sv, np.column_stack([sm_tgt, sm_pw, sm_igf]), rank_transform=True)
        if F0_sub is not None:
            s_f0 = -(F0_sub @ uY_d)
            rf0, _, _, pf0 = spearman_ci_p(s_f0, y)
            prf0, ppf0 = partial_corr(y, sv, s_f0, rank_transform=True)
        else:
            rf0 = pf0 = prf0 = ppf0 = np.nan

        l7_rows.append({
            "pdx_repository": repo_nm,
            "regimen": reg_lbl,
            "endpoint": ep_nm,
            "n_pdx_models": int(len(y)),
            "v2_readout": ro_lbl,
            "v2_spearman_rho": rv,
            "v2_ci95_low": vlo,
            "v2_ci95_high": vhi,
            "v2_p_value": pv,
            "drug_mrna_reversal_spearman_rho": rm_rev,
            "drug_mrna_reversal_p_value": pm_rev,
            "f0_parent_protein_spearman_rho": rf0,
            "f0_parent_protein_p_value": pf0,
            "partial_spearman_rho_v2_adj_target_pathway_mrna": prm_tp,
            "partial_spearman_p_v2_adj_target_pathway_mrna": ppm_tp,
            "partial_spearman_rho_v2_adj_f0": prf0,
            "partial_spearman_p_v2_adj_f0": ppf0,
            "drug_target_mrna_spearman_rho": rm_tgt,
            "drug_target_mrna_p_value": pm_tgt,
            "igf1r_mrna_spearman_rho": rm_igf,
            "igf1r_mrna_ci95_low": mlo,
            "igf1r_mrna_ci95_high": mhi,
            "igf1r_mrna_p_value": pm_igf,
            "delta_rho_v2_minus_drug_mrna_rev": round(rv - rm_rev, 4),
            "delta_rho_v2_minus_igf1r_mrna": round(rv - rm_igf, 4),
        })

    df_l7 = pd.DataFrame(l7_rows)
    df_l7.to_csv(TBL_DIR / "TABLE_L7_PDX_IN_VIVO_EFFICACY.tsv", sep="\t", index=False)

    print("=== LAYER 7 OPTIMIZED DRUG VIRTUAL PHOSPHORYLATION SUMMARY ===")
    print(df_l7[["regimen", "n_pdx_models", "v2_spearman_rho", "v2_p_value", "drug_mrna_reversal_spearman_rho", "drug_target_mrna_spearman_rho", "igf1r_mrna_spearman_rho"]].to_string(index=False))
    w_igf = int((df_l7["v2_spearman_rho"] > df_l7["igf1r_mrna_spearman_rho"]).sum())
    w_rev = int((df_l7["v2_spearman_rho"] > df_l7["drug_mrna_reversal_spearman_rho"]).sum())
    p_w_igf = stats.wilcoxon(df_l7["v2_spearman_rho"], df_l7["igf1r_mrna_spearman_rho"], alternative="greater").pvalue
    p_w_rev = stats.wilcoxon(df_l7["v2_spearman_rho"], df_l7["drug_mrna_reversal_spearman_rho"], alternative="greater").pvalue
    print(f"Wins vs IGF1R mRNA: {w_igf}/{len(df_l7)} (median {df_l7['v2_spearman_rho'].median():+.4f} vs {df_l7['igf1r_mrna_spearman_rho'].median():+.4f}, Wilcoxon p={p_w_igf:.5f})")
    print(f"Wins vs Drug mRNA Reversal: {w_rev}/{len(df_l7)} (median {df_l7['v2_spearman_rho'].median():+.4f} vs {df_l7['drug_mrna_reversal_spearman_rho'].median():+.4f}, Wilcoxon p={p_w_rev:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
