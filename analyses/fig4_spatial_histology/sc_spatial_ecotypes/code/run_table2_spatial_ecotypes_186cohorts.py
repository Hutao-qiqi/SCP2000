#!/usr/bin/env python3
"""Construct spatial phospho-ecotype summaries across 186 spatial transcriptomics cohorts and 8,116
niches using substrate-based kinase activity, stoichiometric phosphorylation, parent-protein
abundance, and matched transcript baselines. Evaluates ecotype separation on held-out disjoint
kinases and cross-half splits with cohort-level Wilcoxon tests and Benjamini-Hochberg correction
to prevent circular clustering and pseudoreplication.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


ROOT = _scp2000_raw_cohorts_root()
OUT = Path(__file__).resolve().parents[1] / "output/tables"
EXP_DIR = ROOT / "experiments/bulk/fig4_sc_spatial_phospho_ecotypes_20261201"
H5_ALL = EXP_DIR / "expansion_20261207/all186_spatial_ksea_matrices.h5"

ECO_NAMES = [
    "Eco1_Proliferative_Malignant",
    "Eco2_RTK_Epithelial_Remodeling",
    "Eco3_Immune_Cytotoxic_Niche",
    "Eco4_Stromal_Angio_CAF_Niche",
]

# Assignment axes (19 kinases across 8 submodules -> 4 ecotype assignment axes)
PW_DEFS: List[Tuple[str, List[str]]] = [
    ("CDK1/2",     ["CDK1", "CDK2", "CHEK1"]),
    ("AURKB/PLK1", ["AURKB", "AURKA", "PLK1"]),
    ("ERBB2/EGFR", ["ERBB2", "EGFR"]),
    ("FGFR1/MET",  ["FGFR1", "MET"]),
    ("LCK/ZAP70",  ["LCK", "ZAP70"]),
    ("SYK/JAK2",   ["SYK", "JAK2"]),
    ("PTK2/ROCK1", ["PTK2", "ROCK1", "MYLK"]),
    ("PDGFRB",     ["PDGFRB", "PDGFRA", "TGFBR2"]),
]

ASSIGN_KINASES = {g for _, gs in PW_DEFS for g in gs}

# Strictly disjoint held-out independent signaling/marker candidate panels per ecotype
# (filtered dynamically to KSEA-covered kinases with finite mRNA and ZERO overlap with ASSIGN_KINASES)
HELD_OUT_CANDIDATES: Dict[str, List[str]] = {
    "Eco1_Proliferative_Malignant": [
        "CDK4", "CDK6", "CHEK2", "ATR", "ATM", "TTK", "BUB1", "NEK2", "WEE1", "PKMYT1", "CDK7", "CDC7", "GSK3B", "CSNK2A1",
    ],
    "Eco2_RTK_Epithelial_Remodeling": [
        "IGF1R", "INSR", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RAF1", "BRAF", "ERBB4", "FGFR2", "FGFR3", "EPHA2", "MTOR", "AKT1", "RPS6KB1",
    ],
    "Eco3_Immune_Cytotoxic_Niche": [
        "BTK", "ITK", "JAK1", "JAK3", "TYK2", "FYN", "LYN", "HCK", "TBK1", "IKBKB", "IRAK4", "MAPK14", "CSK", "PRKCQ",
    ],
    "Eco4_Stromal_Angio_CAF_Niche": [
        "ROCK2", "SRC", "KDR", "FLT1", "TGFBR1", "ACVR1", "BMPR1A", "BMPR2", "PAK1", "PAK2", "LIMK1", "AXL", "DDR2", "ABL1", "PRKCA",
    ],
}


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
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


def safe_wilcoxon(x: Sequence[float], y: Sequence[float] | None = None, alternative: str = "greater") -> float:
    diff = np.asarray(x, dtype=np.float64) if y is None else (np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    diff = diff[np.isfinite(diff)]
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 3:
        return np.nan
    try:
        return float(wilcoxon(nz, alternative=alternative).pvalue)
    except Exception:
        return np.nan


def zsc(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    m = np.isfinite(v)
    if not m.any():
        return np.zeros_like(v)
    mu = float(np.nanmean(v[m]))
    sd = float(np.nanstd(v[m]))
    out = (v - mu) / (sd + 1e-12)
    out[~m] = 0.0
    return out


def cohens_d(v: np.ndarray, mask: np.ndarray) -> float:
    x1 = v[mask]
    x0 = v[~mask]
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return np.nan
    s = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / max(n1 + n0 - 2, 1))
    return float((np.mean(x1) - np.mean(x0)) / (s + 1e-12))


def safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(labels) <= len(uniq) or X.shape[1] < 1:
        return np.nan
    Xf = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.std(Xf)) <= 1e-12:
        return 0.0
    return float(silhouette_score(Xf, labels))


def build_feature_axes(
    mat: np.ndarray,
    hgnc: List[str],
    gene_groups: Sequence[Sequence[str]],
    cids: np.ndarray | None = None,
    within_cohort: bool = False,
    valid_mask: np.ndarray | None = None,
    h_idx_map: Dict[str, int] | None = None,
) -> np.ndarray:
    out = np.zeros((len(mat), len(gene_groups)), dtype=np.float64)
    if h_idx_map is not None:
        h_idx = h_idx_map
    else:
        h_idx = {}
        for i, g in enumerate(hgnc):
            if valid_mask is None or bool(valid_mask[i]):
                h_idx.setdefault(g, i)
        for i, g in enumerate(hgnc):
            h_idx.setdefault(g, i)
    for j, gs in enumerate(gene_groups):
        idx = [h_idx[g] for g in gs if g in h_idx]
        if idx:
            out[:, j] = np.nanmean(mat[:, idx], axis=1)
    if within_cohort and cids is not None:
        df = pd.DataFrame(out)
        df["cid"] = cids
        for _, grp in df.groupby("cid"):
            ix = grp.index.to_numpy()
            arr = out[ix]
            mu = np.nanmean(arr, axis=0, keepdims=True)
            mu = np.where(np.isfinite(mu), mu, 0.0)
            arr = np.where(np.isfinite(arr), arr, mu)
            sd = np.std(arr, axis=0, keepdims=True)
            out[ix] = (arr - np.mean(arr, axis=0, keepdims=True)) / np.where(sd > 1e-8, sd, 1.0)
    else:
        for j in range(out.shape[1]):
            out[:, j] = zsc(out[:, j])
    return out


def build_mod8(
    mat: np.ndarray,
    hgnc: List[str],
    cids: np.ndarray | None = None,
    within_cohort: bool = False,
    valid_mask: np.ndarray | None = None,
    h_idx_map: Dict[str, int] | None = None,
) -> np.ndarray:
    return build_feature_axes(
        mat, hgnc, [gs for _, gs in PW_DEFS], cids=cids, within_cohort=within_cohort,
        valid_mask=valid_mask, h_idx_map=h_idx_map,
    )


def resolve_heldout_marker_panels(
    hgnc: List[str], valid: np.ndarray, yk: np.ndarray, mz: np.ndarray
) -> Tuple[List[List[str]], List[int], Dict[str, int]]:
    """Select strictly disjoint held-out signaling markers (ZERO overlap with ASSIGN_KINASES)
    and full held-out kinome indices, strictly 1-to-1 matched across phospho KSEA and mRNA."""
    h_to_i: Dict[str, int] = {}
    for i, g in enumerate(hgnc):
        if g not in h_to_i and bool(valid[i]) and np.isfinite(yk[:, i]).mean() >= 0.80 and np.isfinite(mz[:, i]).mean() >= 0.80:
            h_to_i[g] = i

    heldout_groups: List[List[str]] = []
    used_heldout: set[str] = set()
    for eco_nm in ECO_NAMES:
        selected = [g for g in HELD_OUT_CANDIDATES[eco_nm] if (g in h_to_i and g not in ASSIGN_KINASES and g not in used_heldout)]
        used_heldout.update(selected)
        heldout_groups.append(selected)

    # Hard non-circularity invariant: zero overlap between assignment kinases and held-out evaluation kinases
    assert ASSIGN_KINASES.isdisjoint(used_heldout), f"Leakage between assignment and held-out markers: {ASSIGN_KINASES & used_heldout}"

    # Fallback if a minimal synthetic matrix has fewer named candidates: partition remaining covered non-assign kinases
    if any(len(g) == 0 for g in heldout_groups):
        rem = [g for g in sorted(h_to_i) if g not in ASSIGN_KINASES and g not in used_heldout]
        for ei in range(4):
            if not heldout_groups[ei] and rem:
                chunk = rem[ei::4] or [rem[0]]
                heldout_groups[ei] = chunk
                used_heldout.update(chunk)
        assert ASSIGN_KINASES.isdisjoint(used_heldout)

    all_heldout_idxs = sorted(i for g, i in h_to_i.items() if g not in ASSIGN_KINASES)
    return heldout_groups, all_heldout_idxs, h_to_i


def evaluate_split_half_noncircular(pw_mat: np.ndarray) -> Tuple[float, np.ndarray]:
    """Leave-submodule-out (cross-half) evaluation: assign from Half-A, score on Half-B, and vice versa."""
    half_a = pw_mat[:, [0, 2, 4, 6]]
    half_b = pw_mat[:, [1, 3, 5, 7]]
    lbl_a = np.argmax(half_a, axis=1)
    lbl_b = np.argmax(half_b, axis=1)
    sil_ab = safe_silhouette(half_b, lbl_a)
    sil_ba = safe_silhouette(half_a, lbl_b)
    sil_mean = float(np.nanmean([sil_ab, sil_ba]))
    ds = np.zeros(4, dtype=np.float64)
    for ei in range(4):
        d_ab = cohens_d(half_b[:, ei], lbl_a == ei)
        d_ba = cohens_d(half_a[:, ei], lbl_b == ei)
        ds[ei] = float(np.nanmean([d_ab, d_ba]))
    return sil_mean, ds


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Non-circular spatial ecotype evaluation (186 cohorts).")
    ap.add_argument("--h5-all", type=Path, default=H5_ALL, help="Merged 186-cohort KSEA HDF5 matrix")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="Output tables directory")
    args = ap.parse_args(argv)

    with h5py.File(args.h5_all, "r") as hf:
        cids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["cohort_ids"][:]], dtype=str)
        is_new = hf["is_new_expansion"][:].astype(bool)
        hgnc = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["hgnc_symbols"][:]]
        valid = hf["valid_ksea_mask"][:].astype(bool)
        yk = hf["Y_KSEA_422"][:].astype(np.float64)
        dk = hf["D_KSEA_422"][:].astype(np.float64)
        fk = hf["F0_KSEA_422"][:].astype(np.float64)
        mz = hf["mRNA_z_422"][:].astype(np.float64)

    for mod, gs in PW_DEFS:
        assert all(any(hg == g and bool(valid[i]) for i, hg in enumerate(hgnc)) for g in gs), f"Uncovered assignment kinase in {mod}: {gs}"

    n_total_cohorts = len(set(cids.tolist()))
    assert n_total_cohorts >= 2 and len(cids) >= 8

    # 1. Assignment axes (used ONLY for ecotype labeling, NEVER for silhouette/Cohen's d!)
    pw_p = build_mod8(yk, hgnc, valid_mask=valid)
    pw_m = build_mod8(mz, hgnc, valid_mask=valid)
    eco_p_assign = np.column_stack([
        0.5 * (pw_p[:, 0] + pw_p[:, 1]),
        0.5 * (pw_p[:, 2] + pw_p[:, 3]),
        0.5 * (pw_p[:, 4] + pw_p[:, 5]),
        0.5 * (pw_p[:, 6] + pw_p[:, 7]),
    ])
    eco_m_assign = np.column_stack([
        0.5 * (pw_m[:, 0] + pw_m[:, 1]),
        0.5 * (pw_m[:, 2] + pw_m[:, 3]),
        0.5 * (pw_m[:, 4] + pw_m[:, 5]),
        0.5 * (pw_m[:, 6] + pw_m[:, 7]),
    ])
    lbl_p = np.argmax(eco_p_assign, axis=1)
    lbl_m = np.argmax(eco_m_assign, axis=1)

    # 2. Strictly held-out independent signaling/marker axes (ZERO overlap with ASSIGN_KINASES!)
    heldout_groups, all_heldout_idxs, heldout_h_to_i = resolve_heldout_marker_panels(hgnc, valid, yk, mz)
    eco_p_heldout = build_feature_axes(yk, hgnc, heldout_groups, h_idx_map=heldout_h_to_i)
    eco_m_heldout = build_feature_axes(mz, hgnc, heldout_groups, h_idx_map=heldout_h_to_i)

    # Full held-out kinome matrices (standardized per kinase, strictly excluding ASSIGN_KINASES)
    kin_p_heldout = np.column_stack([zsc(yk[:, j]) for j in all_heldout_idxs]) if all_heldout_idxs else eco_p_heldout
    kin_m_heldout = np.column_stack([zsc(mz[:, j]) for j in all_heldout_idxs]) if all_heldout_idxs else eco_m_heldout

    # Non-circular symmetric held-out silhouettes (primary) & cross-half split-feature silhouettes (secondary)
    sil_p_heldout = round(safe_silhouette(eco_p_heldout, lbl_p), 4)
    sil_m_heldout = round(safe_silhouette(eco_m_heldout, lbl_m), 4)
    sil_p_kinome = round(safe_silhouette(kin_p_heldout, lbl_p), 4)
    sil_m_kinome = round(safe_silhouette(kin_m_heldout, lbl_m), 4)
    sil_p_split, d_p_split = evaluate_split_half_noncircular(pw_p)
    sil_m_split, d_m_split = evaluate_split_half_noncircular(pw_m)

    uniq_cids = sorted(set(cids.tolist()))
    rows_t2: List[Dict[str, Any]] = []
    for ei, enm in enumerate(ECO_NAMES):
        m_p = lbl_p == ei
        m_m = lbl_m == ei
        n_niches = int(m_p.sum())
        df_c = pd.DataFrame({"cid": cids, "in_e": m_p.astype(float)})
        c_frac = df_c.groupby("cid")["in_e"].mean()
        n_coh = int((c_frac >= 0.15).sum())
        rec_pct = round(100.0 * n_coh / n_total_cohorts, 1)
        frac_pct = round(100.0 * n_niches / len(cids), 1)

        # Headline non-circular separation d on strictly held-out independent markers (symmetrically for phospho & mRNA)
        d_p_ho = round(cohens_d(eco_p_heldout[:, ei], m_p), 3)
        d_m_ho_own = round(cohens_d(eco_m_heldout[:, ei], m_m), 3)
        d_m_ho_cross = round(cohens_d(eco_m_heldout[:, ei], m_p), 3)
        rho = round(float(spearmanr(eco_p_heldout[:, ei], eco_m_heldout[:, ei]).statistic), 4)

        # Cohort-level (186 independent cohorts) held-out separation d and paired Wilcoxon test
        coh_d_p, coh_d_m = [], []
        for ucid in uniq_cids:
            cm = cids == ucid
            mp_c = m_p[cm]
            mm_c = m_m[cm]
            if int(mp_c.sum()) >= 2 and int((~mp_c).sum()) >= 2 and int(mm_c.sum()) >= 2 and int((~mm_c).sum()) >= 2:
                dp_c = cohens_d(eco_p_heldout[cm, ei], mp_c)
                dm_c = cohens_d(eco_m_heldout[cm, ei], mm_c)
                if np.isfinite(dp_c) and np.isfinite(dm_c):
                    coh_d_p.append(dp_c)
                    coh_d_m.append(dm_c)

        p_coh_vs_0 = safe_wilcoxon(coh_d_p, None, alternative="greater")
        p_coh_vs_m = safe_wilcoxon(coh_d_p, coh_d_m, alternative="two-sided")

        rows_t2.append({
            "ecotype": enm,
            "evaluation_mode": "non_circular_heldout_independent_markers",
            "heldout_eval_kinases": ";".join(heldout_groups[ei]),
            "n_heldout_eval_kinases": int(len(heldout_groups[ei])),
            "n_spatial_niches": n_niches,
            "n_cohorts_present": n_coh,
            "cohort_recurrence_pct": rec_pct,
            "niche_fraction_pct": frac_pct,
            "phospho_separation_d": d_p_ho,
            "mRNA_separation_d": d_m_ho_own,
            "mRNA_separation_d_cross_phospho_labels": d_m_ho_cross,
            "phospho_silhouette_4eco": sil_p_heldout,
            "mRNA_silhouette_4eco": sil_m_heldout,
            "split_half_phospho_d": round(float(d_p_split[ei]), 3),
            "split_half_mRNA_d": round(float(d_m_split[ei]), 3),
            "split_half_phospho_silhouette": round(sil_p_split, 4),
            "split_half_mRNA_silhouette": round(sil_m_split, 4),
            "heldout_kinome_phospho_silhouette": sil_p_kinome,
            "heldout_kinome_mRNA_silhouette": sil_m_kinome,
            "n_cohorts_tested": int(len(coh_d_p)),
            "cohort_median_phospho_d": round(float(np.median(coh_d_p)), 3) if coh_d_p else np.nan,
            "cohort_median_mRNA_d": round(float(np.median(coh_d_m)), 3) if coh_d_m else np.nan,
            "cohort_wilcoxon_p_phospho_vs_zero": p_coh_vs_0,
            "cohort_wilcoxon_p_phospho_vs_mRNA": p_coh_vs_m,
            "spearman_r_phospho_vs_mRNA": rho,
        })

    df_t2 = pd.DataFrame(rows_t2)
    df_t2["bh_fdr_q_phospho_vs_zero"] = np.round(bh_fdr(df_t2["cohort_wilcoxon_p_phospho_vs_zero"].to_numpy()), 6)
    df_t2["bh_fdr_q_phospho_vs_mRNA"] = np.round(bh_fdr(df_t2["cohort_wilcoxon_p_phospho_vs_mRNA"].to_numpy()), 6)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_t2.to_csv(args.out_dir / "TABLE2_ATLAS_SPATIAL_PHOSPHO_ECOTYPES.tsv", sep="\t", index=False)

    # Full non-circular symmetric sensitivity audit across All 186, Original 88, and Newly Added 98 Visium cohorts
    sens_rows = []
    subsets = [("All_186_Cohorts", np.ones(len(cids), bool))]
    if (~is_new).any():
        subsets.append(("Original_88_Cohorts", ~is_new))
    if is_new.any():
        subsets.append(("New_98_Visium_Cohorts", is_new))

    for sub_name, smask in subsets:
        n_c = int(len(set(cids[smask].tolist())))
        n_u = int(smask.sum())
        yp_s = build_mod8(yk[smask], hgnc, valid_mask=valid)
        ym_s = build_mod8(mz[smask], hgnc, valid_mask=valid)
        ep_a = np.column_stack([0.5*(yp_s[:,0]+yp_s[:,1]), 0.5*(yp_s[:,2]+yp_s[:,3]), 0.5*(yp_s[:,4]+yp_s[:,5]), 0.5*(yp_s[:,6]+yp_s[:,7])])
        em_a = np.column_stack([0.5*(ym_s[:,0]+ym_s[:,1]), 0.5*(ym_s[:,2]+ym_s[:,3]), 0.5*(ym_s[:,4]+ym_s[:,5]), 0.5*(ym_s[:,6]+ym_s[:,7])])
        lp_s, lm_s = np.argmax(ep_a, 1), np.argmax(em_a, 1)

        ep_ho = build_feature_axes(yk[smask], hgnc, heldout_groups, h_idx_map=heldout_h_to_i)
        em_ho = build_feature_axes(mz[smask], hgnc, heldout_groups, h_idx_map=heldout_h_to_i)
        sp_split_s, _ = evaluate_split_half_noncircular(yp_s)
        sm_split_s, _ = evaluate_split_half_noncircular(ym_s)

        # Within-cohort Z unsupervised KMeans(K=4) fitted on assignment axes, evaluated STRICTLY on held-out independent markers
        wd_a = build_mod8(dk[smask], hgnc, cids[smask], within_cohort=True, valid_mask=valid)
        wf_a = build_mod8(fk[smask], hgnc, cids[smask], within_cohort=True, valid_mask=valid)
        wm_a = build_mod8(mz[smask], hgnc, cids[smask], within_cohort=True, valid_mask=valid)
        wd_ho = build_feature_axes(dk[smask], hgnc, heldout_groups, cids=cids[smask], within_cohort=True, h_idx_map=heldout_h_to_i)
        wf_ho = build_feature_axes(fk[smask], hgnc, heldout_groups, cids=cids[smask], within_cohort=True, h_idx_map=heldout_h_to_i)
        wm_ho = build_feature_axes(mz[smask], hgnc, heldout_groups, cids=cids[smask], within_cohort=True, h_idx_map=heldout_h_to_i)
        kd = KMeans(n_clusters=4, n_init=30, random_state=42).fit_predict(wd_a)
        kf = KMeans(n_clusters=4, n_init=30, random_state=42).fit_predict(wf_a)
        km = KMeans(n_clusters=4, n_init=30, random_state=42).fit_predict(wm_a)

        sens_rows.append({
            "subset": sub_name,
            "n_cohorts": n_c,
            "n_spatial_niches": n_u,
            "evaluation_mode": "non_circular_heldout_and_split_half",
            "heldout_4eco_Y_KSEA_silhouette": round(safe_silhouette(ep_ho, lp_s), 4),
            "heldout_4eco_mRNA_own_silhouette": round(safe_silhouette(em_ho, lm_s), 4),
            "heldout_4eco_mRNA_on_phospho_silhouette": round(safe_silhouette(em_ho, lp_s), 4),
            "split_half_Y_KSEA_silhouette": round(sp_split_s, 4),
            "split_half_mRNA_own_silhouette": round(sm_split_s, 4),
            "within_cohort_KMeans4_D_KSEA_heldout_silhouette": round(safe_silhouette(wd_ho, kd), 4),
            "within_cohort_KMeans4_F0_KSEA_heldout_silhouette": round(safe_silhouette(wf_ho, kf), 4),
            "within_cohort_KMeans4_mRNA_heldout_silhouette": round(safe_silhouette(wm_ho, km), 4),
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(args.out_dir / "TABLE2B_SPATIAL_186COHORTS_SYMMETRIC_SENSITIVITY.tsv", sep="\t", index=False)

    # Update Fig4b_Ecotype_8x4_Kinase_Matrix.tsv across all cohorts
    mat_rows = []
    for pj, (mod_lbl, genes) in enumerate(PW_DEFS):
        rec = {"kinase_module": mod_lbl, "core_kinases": ";".join(genes)}
        for ei, eco_nm in enumerate(ECO_NAMES):
            m_e = lbl_p == ei
            rec[f"{eco_nm}_z"] = round(float(np.nanmean(pw_p[m_e, pj])), 4) if m_e.any() else np.nan
        for ei, eco_nm in enumerate(ECO_NAMES):
            m_e = lbl_p == ei
            rec[f"{eco_nm}_active_pct"] = round(100.0 * float(np.mean(pw_p[m_e, pj] > 0.0)), 2) if m_e.any() else np.nan
        for ei, eco_nm in enumerate(ECO_NAMES):
            m_e = lbl_p == ei
            rec[f"{eco_nm}_mRNA_z"] = round(float(np.nanmean(pw_m[m_e, pj])), 4) if m_e.any() else np.nan
        mat_rows.append(rec)
    df_mat = pd.DataFrame(mat_rows)
    df_mat.to_csv(args.out_dir / "Fig4b_Ecotype_8x4_Kinase_Matrix.tsv", sep="\t", index=False)

    # Save per-cohort activity summary table
    df_unit = pd.DataFrame({
        "cohort_id": cids,
        "cohort_batch": np.where(is_new, "New_98_Visium_Expansion", "Original_88_Atlas_v2"),
        "act_0": (eco_p_heldout[:, 0] > 0.0).astype(float) * 100.0,
        "act_1": (eco_p_heldout[:, 1] > 0.0).astype(float) * 100.0,
        "act_2": (eco_p_heldout[:, 2] > 0.0).astype(float) * 100.0,
        "act_3": (eco_p_heldout[:, 3] > 0.0).astype(float) * 100.0,
    })
    df_coh = df_unit.groupby(["cohort_id", "cohort_batch"], as_index=False).agg(
        n_niches=("act_0", "size"),
        Eco1_active_pct=("act_0", "mean"),
        Eco2_active_pct=("act_1", "mean"),
        Eco3_active_pct=("act_2", "mean"),
        Eco4_active_pct=("act_3", "mean"),
    )
    for col in ["Eco1_active_pct", "Eco2_active_pct", "Eco3_active_pct", "Eco4_active_pct"]:
        df_coh[col] = df_coh[col].round(2)
    df_coh.to_csv(args.out_dir / "TABLE2C_PER_COHORT_186_ECOTYPE_ACTIVITY.tsv", sep="\t", index=False)

    print(f"=== TABLE2 NON-CIRCULAR HELD-OUT EVALUATION ({n_total_cohorts} cohorts, {len(cids)} niches) ===")
    print(df_t2[["ecotype", "n_spatial_niches", "n_cohorts_present", "phospho_separation_d", "mRNA_separation_d", "phospho_silhouette_4eco", "mRNA_silhouette_4eco", "cohort_median_phospho_d", "bh_fdr_q_phospho_vs_zero"]].to_string(index=False))
    print("\n=== NON-CIRCULAR SYMMETRIC SENSITIVITY ===")
    print(df_sens.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
