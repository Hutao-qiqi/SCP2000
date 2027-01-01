#!/usr/bin/env python3
"""Integrates Tahoe-100M and sci-Plex3 drug perturbation phospho signatures with a GTEx normal-
tissue reference into I-SPY2 clinical trial and CCLE, GDSC, and PRISM drug-response
evaluations. Computes uncentered cosine and reference-standardized Pearson reversal scores
plus epithelial-versus-hematopoietic dual-context weighting against matched mRNA baselines,
exporting comparison tables that evaluate perturbation-based therapeutic reversal.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive
import os, pickle, re
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
CMAP_H5 = DATA_DIR / "cmap_drug_signatures_379_188.h5"
GTEX_REF_NPZ = DATA_DIR / "gtex_normal_reference_33101_19938.npz"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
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


def zscore_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.nanstd(x, ddof=1))
    return (x - float(np.nanmean(x))) / (sd if sd > 1e-10 else 1.0)


def unit_rows(M: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(nrm, 1e-8)


def row_center_unit(M: np.ndarray) -> np.ndarray:
    Mc = M - M.mean(axis=1, keepdims=True)
    return unit_rows(Mc)


def norm_drug_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.split("(")[0].lower())


def auroc_ci_p(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 20261129) -> Tuple[float, float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    if len(np.unique(s)) <= 1 or y.sum() < 2 or (len(y) - y.sum()) < 2:
        return 0.5, 0.5, 0.5, 1.0
    auc = float(roc_auc_score(y, s))
    _, p_mw = stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided")
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boots = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        if len(np.unique(s[bi])) > 1:
            boots.append(roc_auc_score(y[bi], s[bi]))
    lo, hi = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if boots else (auc, auc)
    return round(auc, 4), round(lo, 4), round(hi, 4), float(p_mw)


def pcr_split(y: np.ndarray, s: np.ndarray, q: float = 0.5) -> Dict[str, Any]:
    hi = s >= float(np.quantile(s, q))
    lo = ~hi
    a, b = int(y[hi].sum()), int(hi.sum() - y[hi].sum())
    c, d = int(y[lo].sum()), int(lo.sum() - y[lo].sum())
    _, fp = stats.fisher_exact([[a, b], [c, d]])
    or_v = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return {
        "rec_n": int(hi.sum()),
        "rec_pcr_pct": round(100.0 * a / max(hi.sum(), 1), 1),
        "nonrec_n": int(lo.sum()),
        "nonrec_pcr_pct": round(100.0 * c / max(lo.sum(), 1), 1),
        "odds_ratio": round(float(or_v), 2),
        "fisher_p": float(fp),
    }


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    A = np.column_stack([np.ones(len(y)), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    prho = float(np.dot(ex, ey) / max(np.linalg.norm(ex) * np.linalg.norm(ey), 1e-12))
    df_deg = max(1, len(y) - 3)
    t_st = prho * np.sqrt(df_deg / max(1e-12, 1.0 - prho**2))
    pp = float(2.0 * stats.t.sf(abs(t_st), df_deg))
    return prho, pp


def main() -> int:
    (EXP_DIR / "tables").mkdir(parents=True, exist_ok=True)
    gtex_ref = dict(np.load(GTEX_REF_NPZ, allow_pickle=False))

    # -------------------------------------------------------------------------
    # 1. Load DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5 (Tahoe-100M 379 + sci-Plex3 188)
    # -------------------------------------------------------------------------
    with h5py.File(CMAP_H5, "r") as hf:
        t_nm = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_dE = read_archive(hf, "tahoe_379_drugs/delta_P_pathway")[:].astype(np.float32)
        t_dK = hf["tahoe_379_drugs/delta_KSEA_422"][:].astype(np.float32)
        t_dY = hf["tahoe_379_drugs/delta_Y_total_33101"][:].astype(np.float32)
        t_dD = hf["tahoe_379_drugs/delta_D_shared_33101"][:].astype(np.float32)
        t_dR = hf["tahoe_379_drugs/delta_rna_fit_z_19938"][:].astype(np.float32)

        s_nm = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_dE = read_archive(hf, "sciplex3_188_drugs_k562/delta_P_pathway")[:].astype(np.float32)
        s_dK = hf["sciplex3_188_drugs_k562/delta_KSEA_422"][:].astype(np.float32)
        s_dY = hf["sciplex3_188_drugs_k562/delta_Y_total_33101"][:].astype(np.float32)
        s_dD = hf["sciplex3_188_drugs_k562/delta_D_shared_33101"][:].astype(np.float32)
        s_dR = hf["sciplex3_188_drugs_k562/delta_rna_fit_z_19938"][:].astype(np.float32)

    print(f"[CMap Loaded] Tahoe={len(t_nm)} drugs, sci-Plex3={len(s_nm)} drugs; GTEx normal reference loaded")

    t_uE, t_uK, t_uY, t_uD, t_uR = map(unit_rows, [t_dE, t_dK, t_dY, t_dD, t_dR])
    s_uE, s_uK, s_uY, s_uD, s_uR = map(unit_rows, [s_dE, s_dK, s_dY, s_dD, s_dR])
    t_spY, t_spR = unit_rows(t_dY - t_dY.mean(0, keepdims=True)), unit_rows(t_dR - t_dR.mean(0, keepdims=True))
    s_spY, s_spR = unit_rows(s_dY - s_dY.mean(0, keepdims=True)), unit_rows(s_dR - s_dR.mean(0, keepdims=True))
    t_cuY, s_cuY = row_center_unit(t_dY), row_center_unit(s_dY)
    t_cuR, s_cuR = row_center_unit(t_dR), row_center_unit(s_dR)

    # -------------------------------------------------------------------------
    # 2. Evaluate I-SPY2 (n=987 unique patients)
    # -------------------------------------------------------------------------
    clin = pd.read_csv(DATA_DIR / "ispy2_988_clinical.tsv", sep="\t")
    u = clin["is_unique_patient"].to_numpy(bool)
    clin_u = clin[u].reset_index(drop=True)
    m_ctrl = dict(np.load(DATA_DIR / "ispy2_988_mrna_controls.npz", allow_pickle=False))
    R_ispy = np.nan_to_num(m_ctrl["fit_z"][u].astype(np.float32), nan=0.0)

    with h5py.File(DATA_DIR / "ispy2_v2_decoded.h5", "r") as hf:
        E_ispy = read_archive(hf, "P_pathway/P_pathway")[:][u].astype(np.float32)
        Y_ispy = hf["Y_total/Y_total"][:][u].astype(np.float32)
        gs_ispy = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["Y_total/gene_symbols"][:]]
        sk_ispy = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["Y_total/site_keys"][:]]
    sids_ispy = [g + ":" + k.split(":", 1)[1] for g, k in zip(gs_ispy, sk_ispy)]
    mk2206_all_cols = [
        i for i, s in enumerate(sids_ispy)
        if any(s.startswith(p) for p in ("FOXO1:", "FOXO3:", "RPS6KB1:", "GSK3B:", "ERBB2:"))
    ]
    mk2206_all_v2_score = Y_ispy[:, mk2206_all_cols].mean(axis=1).astype(np.float64)

    Yz_breast = row_center_unit((Y_ispy - gtex_ref["mu_breast_Y"]) / gtex_ref["sd_breast_Y"])
    Rz_breast = row_center_unit((R_ispy - gtex_ref["mu_breast_R"]) / gtex_ref["sd_breast_R"])

    df_t1a = pd.read_csv(EXP_DIR / "tables/TABLE1A_ISPY2_ALL_DRUG_ARMS_AUROC_AND_PCR.tsv", sep="\t")
    df_pt = pd.read_csv(EXP_DIR / "tables/TABLE1B_ISPY2_PATIENT_LEVEL_RECOMMENDATION_SCORES.tsv", sep="\t").set_index("sample_id")

    t_idx = {n.lower(): i for i, n in enumerate(t_nm)}
    s_idx = {n.lower(): i for i, n in enumerate(s_nm)}

    def fetch_sig(src: str, patterns: Sequence[str]):
        if src == "tahoe":
            ii = sorted({i for p in patterns for k, i in t_idx.items() if k == p.lower() or k.startswith(p.lower())})
            return (
                unit_rows(t_uY[ii].mean(0, keepdims=True))[0],
                unit_rows(t_uK[ii].mean(0, keepdims=True))[0],
                unit_rows(t_uE[ii].mean(0, keepdims=True))[0],
                unit_rows(t_uR[ii].mean(0, keepdims=True))[0],
                unit_rows(t_cuY[ii].mean(0, keepdims=True))[0],
                unit_rows(t_cuR[ii].mean(0, keepdims=True))[0],
                [t_nm[i] for i in ii],
                "Tahoe-100M (50 cancer lines)",
            )
        else:
            ii = sorted({i for p in patterns for k, i in s_idx.items() if p.lower() in k})
            return (
                unit_rows(s_uY[ii].mean(0, keepdims=True))[0],
                unit_rows(s_uK[ii].mean(0, keepdims=True))[0],
                unit_rows(s_uE[ii].mean(0, keepdims=True))[0],
                unit_rows(s_uR[ii].mean(0, keepdims=True))[0],
                unit_rows(s_cuY[ii].mean(0, keepdims=True))[0],
                unit_rows(s_cuR[ii].mean(0, keepdims=True))[0],
                [s_nm[i] for i in ii],
                "sci-Plex3 (K562)",
            )

    ispy_cmap_specs = [
        ("Paclitaxel + Neratinib", clin_u["arm"] == "Paclitaxel + Neratinib", "tahoe", ["neratinib"], "Exact Drug Match (Neratinib)"),
        ("All MK-2206 Regimens (AKT Inhibitor)", clin_u["arm"].isin(["Paclitaxel + MK-2206", "Paclitaxel + MK-2206 + Trastuzumab"]), "tahoe", ["bay1125976", "ipatasertib", "capivasertib"], "Same-Target Allosteric/ATP AKT Inhibitors"),
        ("Paclitaxel + Ganitumab", clin_u["arm"] == "Paclitaxel + Ganitumab", "sciplex", ["bms-536924", "bms-754807"], "Same-Target IGF1R Kinase Inhibitors"),
        ("T-DM1 + Pertuzumab", clin_u["arm"] == "T-DM1 + Pertuzumab", "tahoe", ["tucatinib", "docetaxel"], "Same-Target ERBB2 + Microtubule Payload"),
        ("Paclitaxel + Pertuzumab + Trastuzumab", clin_u["arm"] == "Paclitaxel + Pertuzumab + Trastuzumab", "tahoe", ["tucatinib", "paclitaxel"], "Same-Target Selective ERBB2 + Paclitaxel"),
        ("Paclitaxel + Trastuzumab", clin_u["arm"] == "Paclitaxel + Trastuzumab", "tahoe", ["tucatinib", "paclitaxel"], "Same-Target Selective ERBB2 + Paclitaxel"),
        ("Paclitaxel + ABT 888 + Carboplatin", clin_u["arm"] == "Paclitaxel + ABT 888 + Carboplatin", "sciplex", ["veliparib"], "Exact Drug Match (Veliparib / ABT-888)"),
        ("Paclitaxel + Ganetespib", clin_u["arm"] == "Paclitaxel + Ganetespib", "sciplex", ["luminespib", "tanespimycin", "alvespimycin"], "Same-Target HSP90 Inhibitors"),
        ("Paclitaxel + AMG 386", clin_u["arm"].isin(["Paclitaxel + AMG 386", "Paclitaxel + AMG 386 + Trastuzumab"]), "sciplex", ["tie2 kinase inhibitor", "linifanib"], "Same-Target TIE2/VEGFR Inhibitors"),
        ("Paclitaxel (Standard Chemotherapy)", clin_u["arm"] == "Paclitaxel", "tahoe", ["paclitaxel"], "Exact Drug Match (Paclitaxel)"),
        ("Paclitaxel + Pembrolizumab", clin_u["arm"] == "Paclitaxel + Pembrolizumab", "tahoe", ["paclitaxel"], "Backbone Drug Match (Paclitaxel; Anti-PD-1 is T-cell mAb)"),
    ]

    ispy_rows = []
    for arm_id, m_series, src, pats, match_type in ispy_cmap_specs:
        m = m_series.to_numpy(bool)
        sub = clin_u[m]
        y = sub["pcr"].to_numpy(int)
        uY, uK, uE, uR, cuY, cuR, matched_drugs, lib_nm = fetch_sig(src, pats)

        rev_site = -(Y_ispy[m] @ uY)
        rev_ksea = -(E_ispy[m] @ uK)
        rev_kin = -(E_ispy[m] @ uE)
        rev_v2_comp = 0.5 * zscore_1d(rev_site) + 0.5 * zscore_1d(rev_ksea)
        rev_mrna = -(R_ispy[m] @ uR)

        rev_gtex_site = -(Yz_breast[m] @ cuY)
        rev_gtex_mrna = -(Rz_breast[m] @ cuR)

        r1a = df_t1a[df_t1a["arm_id"] == arm_id].iloc[0]
        if arm_id == "All MK-2206 Regimens (AKT Inhibitor)":
            s_t = mk2206_all_v2_score[m]
        else:
            s_t = df_pt.loc[sub["sample_id"], "y_pred_v2_score"].to_numpy(float)
        s_mt = df_pt.loc[sub["sample_id"], "y_base_target_mrna"].to_numpy(float)

        s_unified_v2 = 0.5 * zscore_1d(s_t) + 0.5 * zscore_1d(rev_site)
        s_unified_mrna = 0.5 * zscore_1d(s_mt) + 0.5 * zscore_1d(rev_mrna)
        s_gtex_uni_v2 = 0.5 * zscore_1d(s_t) + 0.5 * zscore_1d(rev_gtex_site)
        s_gtex_uni_mrna = 0.5 * zscore_1d(s_mt) + 0.5 * zscore_1d(rev_gtex_mrna)

        def fast_auc(s_arr):
            return round(float(roc_auc_score(y, s_arr)), 4) if len(np.unique(s_arr)) > 1 else 0.5
        auc_site, lo_site, hi_site, p_site = auroc_ci_p(y, rev_site)
        auc_ksea = fast_auc(rev_ksea)
        auc_kin = fast_auc(rev_kin)
        auc_v2c = fast_auc(rev_v2_comp)
        auc_rmrna = fast_auc(rev_mrna)
        auc_uni, lo_uni, hi_uni, p_uni = auroc_ci_p(y, s_unified_v2)
        auc_umr = fast_auc(s_unified_mrna)
        auc_gsite = fast_auc(rev_gtex_site)
        auc_gmrna = fast_auc(rev_gtex_mrna)
        auc_guni = fast_auc(s_gtex_uni_v2)
        auc_gumr = fast_auc(s_gtex_uni_mrna)

        sp_site = pcr_split(y, rev_site, 0.5)
        sp_uni = pcr_split(y, s_unified_v2, 0.5)

        ispy_rows.append({
            "arm_id": arm_id,
            "drug_name_en": r1a["drug_name_en"],
            "drug_name_zh": r1a["drug_name_zh"],
            "n_patients": int(len(y)),
            "n_pcr": int(y.sum()),
            "cmap_library": lib_nm,
            "match_type": match_type,
            "matched_cmap_compounds": "; ".join(matched_drugs),
            "cmap_phosphosite_reversal_auroc": auc_site,
            "cmap_phosphosite_ci95_lo": lo_site,
            "cmap_phosphosite_ci95_hi": hi_site,
            "cmap_phosphosite_p": p_site,
            "cmap_ksea_reversal_auroc": auc_ksea,
            "cmap_kinase_reversal_auroc": auc_kin,
            "cmap_composite_phospho_reversal_auroc": auc_v2c,
            "cmap_mrna_reversal_auroc": auc_rmrna,
            "delta_cmap_phospho_vs_mrna_reversal": round(auc_site - auc_rmrna, 4),
            "target_signaling_v2_auroc": float(r1a["v2_auroc"]),
            "target_gene_mrna_auroc": float(r1a["target_mrna_auroc"]),
            "ispy2_receptor_subtype_auroc": float(r1a["ispy2_receptor_subtype_auroc"]),
            "unified_target_plus_cmap_v2_auroc": auc_uni,
            "unified_v2_ci95_lo": lo_uni,
            "unified_v2_ci95_hi": hi_uni,
            "unified_v2_p": p_uni,
            "unified_target_plus_cmap_mrna_auroc": auc_umr,
            "cmap_reversal_rec_pcr_pct": sp_site["rec_pcr_pct"],
            "cmap_reversal_nonrec_pcr_pct": sp_site["nonrec_pcr_pct"],
            "unified_v2_rec_pcr_pct": sp_uni["rec_pcr_pct"],
            "unified_v2_nonrec_pcr_pct": sp_uni["nonrec_pcr_pct"],
            "unified_v2_odds_ratio": sp_uni["odds_ratio"],
            "unified_v2_fisher_p": sp_uni["fisher_p"],
            "gtex_breast_ref_cmap_phospho_auroc": auc_gsite,
            "gtex_breast_ref_cmap_mrna_auroc": auc_gmrna,
            "gtex_breast_ref_unified_v2_auroc": auc_guni,
            "gtex_breast_ref_unified_mrna_auroc": auc_gumr,
        })

    df_ispy_cmap = pd.DataFrame(ispy_rows)
    df_ispy_cmap.to_csv(EXP_DIR / "tables/TABLE3A_ISPY2_CMAP_DRUG_REVERSAL_COMPARISON.tsv", sep="\t", index=False)
    chem_10 = df_ispy_cmap[df_ispy_cmap["arm_id"] != "Paclitaxel + Pembrolizumab"]
    pd.DataFrame([
        {
            "scope": "All_11_ISPY2_Regimens",
            "n_arms": int(len(df_ispy_cmap)),
            "mean_target_signaling_v2_auroc": round(float(df_ispy_cmap["target_signaling_v2_auroc"].mean()), 4),
            "mean_cmap_phosphosite_reversal_auroc": round(float(df_ispy_cmap["cmap_phosphosite_reversal_auroc"].mean()), 4),
            "mean_unified_target_plus_cmap_v2_auroc": round(float(df_ispy_cmap["unified_target_plus_cmap_v2_auroc"].mean()), 4),
            "mean_target_gene_mrna_auroc": round(float(df_ispy_cmap["target_gene_mrna_auroc"].mean()), 4),
            "mean_cmap_mrna_reversal_auroc": round(float(df_ispy_cmap["cmap_mrna_reversal_auroc"].mean()), 4),
            "mean_unified_mrna_auroc": round(float(df_ispy_cmap["unified_target_plus_cmap_mrna_auroc"].mean()), 4),
            "mean_receptor_subtype_auroc": round(float(df_ispy_cmap["ispy2_receptor_subtype_auroc"].mean()), 4),
            "mean_gtex_breast_ref_cmap_phospho_auroc": round(float(df_ispy_cmap["gtex_breast_ref_cmap_phospho_auroc"].mean()), 4),
            "mean_gtex_breast_ref_cmap_mrna_auroc": round(float(df_ispy_cmap["gtex_breast_ref_cmap_mrna_auroc"].mean()), 4),
            "mean_gtex_breast_ref_unified_v2_auroc": round(float(df_ispy_cmap["gtex_breast_ref_unified_v2_auroc"].mean()), 4),
            "mean_gtex_breast_ref_unified_mrna_auroc": round(float(df_ispy_cmap["gtex_breast_ref_unified_mrna_auroc"].mean()), 4),
        },
        {
            "scope": "Chemical_Targeted_10_ISPY2_Regimens",
            "n_arms": int(len(chem_10)),
            "mean_target_signaling_v2_auroc": round(float(chem_10["target_signaling_v2_auroc"].mean()), 4),
            "mean_cmap_phosphosite_reversal_auroc": round(float(chem_10["cmap_phosphosite_reversal_auroc"].mean()), 4),
            "mean_unified_target_plus_cmap_v2_auroc": round(float(chem_10["unified_target_plus_cmap_v2_auroc"].mean()), 4),
            "mean_target_gene_mrna_auroc": round(float(chem_10["target_gene_mrna_auroc"].mean()), 4),
            "mean_cmap_mrna_reversal_auroc": round(float(chem_10["cmap_mrna_reversal_auroc"].mean()), 4),
            "mean_unified_mrna_auroc": round(float(chem_10["unified_target_plus_cmap_mrna_auroc"].mean()), 4),
            "mean_receptor_subtype_auroc": round(float(chem_10["ispy2_receptor_subtype_auroc"].mean()), 4),
            "mean_gtex_breast_ref_cmap_phospho_auroc": round(float(chem_10["gtex_breast_ref_cmap_phospho_auroc"].mean()), 4),
            "mean_gtex_breast_ref_cmap_mrna_auroc": round(float(chem_10["gtex_breast_ref_cmap_mrna_auroc"].mean()), 4),
            "mean_gtex_breast_ref_unified_v2_auroc": round(float(chem_10["gtex_breast_ref_unified_v2_auroc"].mean()), 4),
            "mean_gtex_breast_ref_unified_mrna_auroc": round(float(chem_10["gtex_breast_ref_unified_mrna_auroc"].mean()), 4),
        },
    ]).to_csv(EXP_DIR / "tables/TABLE3D_ISPY2_11ARMS_SUMMARY.tsv", sep="\t", index=False)

    # -------------------------------------------------------------------------
    # 3. Evaluate CCLE + GDSC1/GDSC2/PRISM (1,707 cell lines, 407 CMap screens)
    #    Fully vectorized BLAS pre-multiplication + exact R3 unit-vector identity
    # -------------------------------------------------------------------------
    with h5py.File(DATA_DIR / "ccle_1707_v2_and_mrna.h5", "r") as hc:
        common_a = [x.decode() for x in hc["common_ach"][:]]
        E_c = np.asarray(read_archive(hc, "P_pathway")[:], dtype=np.float32)
        Y_c = np.asarray(hc["Y_total"][:], dtype=np.float32)
        D_c = np.asarray(hc["D_shared"][:], dtype=np.float32)
        R_c = np.asarray(hc["rna_fit_z"][:], dtype=np.float32)
    a2row = {a: i for i, a in enumerate(common_a)}

    Y_c_unit = unit_rows(Y_c)
    R_c_unit = unit_rows(R_c)
    u_solid_Y = gtex_ref["mu_solid_Y"] / max(float(np.linalg.norm(gtex_ref["mu_solid_Y"])), 1e-8)
    u_heme_Y = gtex_ref["mu_heme_Y"] / max(float(np.linalg.norm(gtex_ref["mu_heme_Y"])), 1e-8)
    u_solid_R = gtex_ref["mu_solid_R"] / max(float(np.linalg.norm(gtex_ref["mu_solid_R"])), 1e-8)
    u_heme_R = gtex_ref["mu_heme_R"] / max(float(np.linalg.norm(gtex_ref["mu_heme_R"])), 1e-8)

    sim_sY = np.maximum(Y_c_unit @ u_solid_Y, 0.01)
    sim_hY = np.maximum(Y_c_unit @ u_heme_Y, 0.01)
    w_solid_Y = (sim_sY / (sim_sY + sim_hY)).astype(np.float32)

    sim_sR = np.maximum(R_c_unit @ u_solid_R, 0.01)
    sim_hR = np.maximum(R_c_unit @ u_heme_R, 0.01)
    w_solid_R = (sim_sR / (sim_sR + sim_hR)).astype(np.float32)

    t_norm_map = {k: i for i, n in enumerate(t_nm) if (k := norm_drug_key(n))}
    s_norm_map = {k: i for i, n in enumerate(s_nm) if (k := norm_drug_key(n))}
    dual_keys = set(t_norm_map) & set(s_norm_map)

    # Precompute ALL matrix products once in float32 BLAS
    P_tY, P_sY = -(Y_c @ t_uY.T), -(Y_c @ s_uY.T)
    P_tR, P_sR = -(R_c @ t_uR.T), -(R_c @ s_uR.T)
    P_tspY, P_sspY = -(Y_c @ t_spY.T), -(Y_c @ s_spY.T)
    P_tspR, P_sspR = -(R_c @ t_spR.T), -(R_c @ s_spR.T)
    P_tK, P_sK = -(E_c @ t_uK.T), -(E_c @ s_uK.T)
    P_tE, P_sE = -(E_c @ t_uE.T), -(E_c @ s_uE.T)
    P_tD, P_sD = -(D_c @ t_uD.T), -(D_c @ s_uD.T)

    df_t2a = pd.read_csv(EXP_DIR / "tables/TABLE2A_CCLE_GDSC_PRISM_ALL_DRUGS_SPEARMAN.tsv", sep="\t")
    t2a_map = {(r["dataset"], str(r["drug_id"])): r for _, r in df_t2a.iterrows()}
    with (DATA_DIR / "ccle_aligned_dose_response_screens.pkl").open("rb") as fh:
        screens = pickle.load(fh)["cmap_matched_screens"]

    ccle_rows = []
    dual_rows = []
    for sname, did, dnm, (csrc, ci, cname, ctgt), sens in screens:
        rows = np.asarray([a2row[a] for a in sens.index], dtype=np.int64)
        y = sens.to_numpy(float)
        dkey = norm_drug_key(cname)
        is_dual = dkey in dual_keys

        if csrc == "Tahoe-100M":
            sc_site_single, sc_mrna_single = P_tY[rows, ci], P_tR[rows, ci]
            sc_spec_site, sc_spec_mrna = P_tspY[rows, ci], P_tspR[rows, ci]
            sc_ksea, sc_kin, sc_dsh = P_tK[rows, ci], P_tE[rows, ci], P_tD[rows, ci]
        else:
            sc_site_single, sc_mrna_single = P_sY[rows, ci], P_sR[rows, ci]
            sc_spec_site, sc_spec_mrna = P_sspY[rows, ci], P_sspR[rows, ci]
            sc_ksea, sc_kin, sc_dsh = P_sK[rows, ci], P_sE[rows, ci], P_sD[rows, ci]

        if is_dual:
            ti, si = t_norm_map[dkey], s_norm_map[dkey]
            wy = w_solid_Y[rows]
            wr = w_solid_R[rows]
            c_ts_Y = float(np.dot(t_uY[ti], s_uY[si]))
            c_ts_R = float(np.dot(t_uR[ti], s_uR[si]))
            nrm_y = np.sqrt(np.maximum(wy * wy + (1.0 - wy) ** 2 + 2.0 * wy * (1.0 - wy) * c_ts_Y, 1e-16))
            nrm_r = np.sqrt(np.maximum(wr * wr + (1.0 - wr) ** 2 + 2.0 * wr * (1.0 - wr) * c_ts_R, 1e-16))
            sc_site = (wy * P_tY[rows, ti] + (1.0 - wy) * P_sY[rows, si]) / nrm_y
            sc_mrna = (wr * P_tR[rows, ti] + (1.0 - wr) * P_sR[rows, si]) / nrm_r
        else:
            sc_site = sc_site_single
            sc_mrna = sc_mrna_single

        rho_site, p_site = stats.spearmanr(sc_site, y)
        rho_mrna, p_mrna = stats.spearmanr(sc_mrna, y)
        rho_site_s0, _ = stats.spearmanr(sc_site_single, y)
        rho_mrna_s0, _ = stats.spearmanr(sc_mrna_single, y)
        rho_sp_site, _ = stats.spearmanr(sc_spec_site, y)
        rho_sp_mrna, _ = stats.spearmanr(sc_spec_mrna, y)
        rho_ksea, _ = stats.spearmanr(sc_ksea, y)
        rho_kin, _ = stats.spearmanr(sc_kin, y)
        rho_dsh, _ = stats.spearmanr(sc_dsh, y)
        prho_site_given_mrna, pp_site_given_mrna = partial_spearman(sc_site, y, sc_mrna)

        t2_hit = t2a_map.get((sname, str(did)))
        ccle_rows.append({
            "dataset": sname,
            "drug_id": did,
            "drug_name": dnm,
            "cmap_source": "Tahoe-100M + sci-Plex3 (GTEx Ref-Weighted)" if is_dual else csrc,
            "primary_cmap_source": csrc,
            "is_dual_context_ref_weighted": bool(is_dual),
            "cmap_compound": cname,
            "cmap_targets": ctgt,
            "n_cell_lines": int(len(y)),
            "cmap_phosphosite_rev_rho": round(float(rho_site), 4),
            "cmap_phosphosite_rev_p": float(p_site),
            "cmap_mrna_rev_rho": round(float(rho_mrna), 4),
            "cmap_mrna_rev_p": float(p_mrna),
            "delta_rho_phosphosite_vs_mrna_rev": round(float(rho_site - rho_mrna), 4),
            "partial_rho_phosphosite_controlling_mrna_rev": round(prho_site_given_mrna, 4),
            "partial_p_phosphosite_controlling_mrna_rev": pp_site_given_mrna,
            "single_source_phosphosite_rev_rho": round(float(rho_site_s0), 4),
            "single_source_mrna_rev_rho": round(float(rho_mrna_s0), 4),
            "cmap_spec_phosphosite_rev_rho": round(float(rho_sp_site), 4),
            "cmap_spec_mrna_rev_rho": round(float(rho_sp_mrna), 4),
            "cmap_ksea_rev_rho": round(float(rho_ksea), 4),
            "cmap_kinase_rev_rho": round(float(rho_kin), 4),
            "cmap_dshared_rev_rho": round(float(rho_dsh), 4),
            "target_kinase_v2_rho": float(t2_hit["spearman_rho_v2"]) if t2_hit is not None else np.nan,
            "target_gene_mrna_rho": float(t2_hit["spearman_rho_mrna"]) if t2_hit is not None else np.nan,
        })
        if is_dual:
            ti, si = t_norm_map[dkey], s_norm_map[dkey]
            rho_t_only, _ = stats.spearmanr(P_tY[rows, ti], y)
            rho_s_only, _ = stats.spearmanr(P_sY[rows, si], y)
            dual_rows.append({
                "dataset": sname,
                "drug_id": did,
                "drug_name": dnm,
                "cmap_compound": cname,
                "cmap_targets": ctgt,
                "n_cell_lines": int(len(y)),
                "tahoe_only_phospho_rho": round(float(rho_t_only), 4),
                "sciplex_only_phospho_rho": round(float(rho_s_only), 4),
                "single_source_phospho_rho": round(float(rho_site_s0), 4),
                "gtex_ref_weighted_phospho_rho": round(float(rho_site), 4),
                "gtex_ref_weighted_phospho_p": float(p_site),
                "delta_ref_weighted_vs_single_phospho": round(float(rho_site - rho_site_s0), 4),
                "single_source_mrna_rho": round(float(rho_mrna_s0), 4),
                "gtex_ref_weighted_mrna_rho": round(float(rho_mrna), 4),
                "delta_phospho_vs_mrna_ref_weighted": round(float(rho_site - rho_mrna), 4),
            })

    df_ccle_cmap = pd.DataFrame(ccle_rows).sort_values("cmap_phosphosite_rev_rho", ascending=False).reset_index(drop=True)
    df_ccle_cmap["fdr_phosphosite_rev"] = bh_fdr(df_ccle_cmap["cmap_phosphosite_rev_p"].to_numpy())
    df_ccle_cmap["fdr_mrna_rev"] = bh_fdr(df_ccle_cmap["cmap_mrna_rev_p"].to_numpy())
    df_ccle_cmap["fdr_partial_controlling_mrna"] = bh_fdr(df_ccle_cmap["partial_p_phosphosite_controlling_mrna_rev"].to_numpy())
    df_ccle_cmap.to_csv(EXP_DIR / "tables/TABLE3B_CCLE_TAHOE_SCIPLEX_DRUG_REVERSAL.tsv", sep="\t", index=False)

    df_dual = pd.DataFrame(dual_rows).sort_values("gtex_ref_weighted_phospho_rho", ascending=False).reset_index(drop=True)
    df_dual.to_csv(EXP_DIR / "tables/TABLE3E_CCLE_DUAL_CONTEXT_REFERENCE_WEIGHTING.tsv", sep="\t", index=False)

    s_rows = []
    for lbl, sub in [
        ("All CMap-Matched CCLE Dose-Response Screens (Tahoe-100M + sci-Plex3, GTEx Reference-Weighted)", df_ccle_cmap),
        ("Dual-Context Compounds in Both Epithelial Tahoe-100M & Hematopoietic sci-Plex3 (GTEx Reference-Weighted)", df_ccle_cmap[df_ccle_cmap["is_dual_context_ref_weighted"]]),
        ("Single-Context Tahoe-100M Screens (50-Line Epithelial Signatures)", df_ccle_cmap[(~df_ccle_cmap["is_dual_context_ref_weighted"]) & (df_ccle_cmap["primary_cmap_source"] == "Tahoe-100M")]),
        ("Single-Context sci-Plex3 Screens (K562 Hematopoietic Signatures)", df_ccle_cmap[(~df_ccle_cmap["is_dual_context_ref_weighted"]) & (df_ccle_cmap["primary_cmap_source"] == "sci-Plex3")]),
        ("GDSC1 + GDSC2 IC50 Screens (-LN_IC50)", df_ccle_cmap[df_ccle_cmap["dataset"].isin(["GDSC1", "GDSC2"])]),
        ("Broad PRISM Secondary Screens (-AUC)", df_ccle_cmap[df_ccle_cmap["dataset"] == "PRISM_Secondary"]),
        ("Kinase-Targeted Subset with Both Target & CMap Scores", df_ccle_cmap[df_ccle_cmap["target_kinase_v2_rho"].notna()]),
    ]:
        if len(sub) == 0:
            continue
        wp = float(stats.wilcoxon(sub["cmap_phosphosite_rev_rho"], sub["cmap_mrna_rev_rho"], alternative="greater").pvalue)
        wp_sp = float(stats.wilcoxon(sub["cmap_spec_phosphosite_rev_rho"], sub["cmap_spec_mrna_rev_rho"], alternative="greater").pvalue)
        s_rows.append({
            "scope": lbl,
            "n_screens": int(len(sub)),
            "n_unique_drugs": int(sub["drug_name"].str.upper().nunique()),
            "n_pos_fdr05_phospho_rev": int(((sub["cmap_phosphosite_rev_rho"] > 0) & (sub["fdr_phosphosite_rev"] < 0.05)).sum()),
            "n_pos_fdr05_mrna_rev": int(((sub["cmap_mrna_rev_rho"] > 0) & (sub["fdr_mrna_rev"] < 0.05)).sum()),
            "n_independent_fdr05_beyond_mrna_rev": int(((sub["partial_rho_phosphosite_controlling_mrna_rev"] > 0) & (sub["fdr_partial_controlling_mrna"] < 0.05)).sum()),
            "median_rho_phospho_rev": round(float(sub["cmap_phosphosite_rev_rho"].median()), 4),
            "median_rho_mrna_rev": round(float(sub["cmap_mrna_rev_rho"].median()), 4),
            "phospho_beats_mrna_rev_pct": round(100.0 * float((sub["cmap_phosphosite_rev_rho"] > sub["cmap_mrna_rev_rho"]).mean()), 1),
            "wilcoxon_phospho_gt_mrna_rev_p": wp,
            "median_rho_single_source_phospho_rev": round(float(sub["single_source_phosphosite_rev_rho"].median()), 4),
            "median_rho_single_source_mrna_rev": round(float(sub["single_source_mrna_rev_rho"].median()), 4),
            "median_rho_spec_phospho_rev": round(float(sub["cmap_spec_phosphosite_rev_rho"].median()), 4),
            "median_rho_spec_mrna_rev": round(float(sub["cmap_spec_mrna_rev_rho"].median()), 4),
            "wilcoxon_spec_phospho_gt_mrna_p": wp_sp,
            "median_target_kinase_v2_rho": round(float(sub["target_kinase_v2_rho"].dropna().median()), 4) if sub["target_kinase_v2_rho"].notna().any() else np.nan,
            "median_target_gene_mrna_rho": round(float(sub["target_gene_mrna_rho"].dropna().median()), 4) if sub["target_gene_mrna_rho"].notna().any() else np.nan,
        })

    df_s3 = pd.DataFrame(s_rows)
    df_s3.to_csv(EXP_DIR / "tables/TABLE3C_CCLE_CMAP_REVERSAL_SUMMARY.tsv", sep="\t", index=False)

    wp_dual_gain = float(stats.wilcoxon(df_dual["gtex_ref_weighted_phospho_rho"], df_dual["single_source_phospho_rho"], alternative="greater").pvalue)
    wp_dual_vs_mrna = float(stats.wilcoxon(df_dual["gtex_ref_weighted_phospho_rho"], df_dual["gtex_ref_weighted_mrna_rho"], alternative="greater").pvalue)
    print("\n=== TABLE 3C: CCLE + GDSC1/GDSC2/PRISM CMAP VIRTUAL PHOSPHO REVERSAL SUMMARY ===")
    print(df_s3[["scope", "n_screens", "n_pos_fdr05_phospho_rev", "n_pos_fdr05_mrna_rev", "n_independent_fdr05_beyond_mrna_rev",
                 "median_rho_phospho_rev", "median_rho_mrna_rev", "phospho_beats_mrna_rev_pct", "wilcoxon_phospho_gt_mrna_rev_p"]].to_string(index=False))
    print(f"\n[Dual-Context {len(df_dual)} Screens] Single median={df_dual['single_source_phospho_rho'].median():.4f} -> GTEx Ref-Weighted median={df_dual['gtex_ref_weighted_phospho_rho'].median():.4f} (gain p={wp_dual_gain:.4g}; vs Ref-Weighted mRNA median={df_dual['gtex_ref_weighted_mrna_rho'].median():.4f}, wins={(df_dual['gtex_ref_weighted_phospho_rho'] > df_dual['gtex_ref_weighted_mrna_rho']).sum()}/{len(df_dual)}, p={wp_dual_vs_mrna:.4g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
