#!/usr/bin/env python3
"""Benchmark single-cell within-lineage and cross-lineage phosphorylation-state separation on the
SC_REFERENCE_STATE_LIBRARY_14936 compendium using substrate-based kinase-substrate enrichment
analysis from frozen model predictions and OmniPath/PhosphoSitePlus priors. Applies
dataset-level Wilcoxon testing with Benjamini-Hochberg false discovery rate adjustment to
establish whether inferred kinase activity resolves functional cell states beyond lineage
identity.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import roc_auc_score


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


ROOT = _scp2000_raw_cohorts_root()
SL_DIR = ROOT / "experiments/sc_reference_state_library_20261119/snapshot_v0.5"
H5_DIR = ROOT / "01_data/03_results/atlas_v2/single_cell/SC_REFERENCE_STATE_LIBRARY_14936"
KSP_PATH = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
OUT_TAB_NAME = "TABLE1_SC14936_WITHIN_LINEAGE_PHOSPHO_STATES.tsv"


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


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / max(na + nb - 2, 1))
    return float((np.mean(a) - np.mean(b)) / (sp + 1e-12))


def _build_kin_to_idxs(site_genes: Sequence[str], site_keys: Sequence[str], ksp: pd.DataFrame, min_sites: int = 5) -> Dict[str, List[int]]:
    gs_to_idxs: Dict[str, List[int]] = {}
    for i, (g, sk) in enumerate(zip(site_genes, site_keys)):
        if ":" in sk:
            for tok in sk.split(":", 1)[1].split("_"):
                gs_to_idxs.setdefault(f"{str(g).upper()}:{tok}", []).append(i)
    ksp_s = ksp[ksp["has_site"] == True].copy()
    ksp_s["gs"] = ksp_s["substrate_gene"].astype(str).str.upper() + ":" + ksp_s["substrate_site"].astype(str)
    kin_to_idxs: Dict[str, List[int]] = {}
    for k, grp in ksp_s.groupby("kinase_gene"):
        idxs = sorted({i for gs in grp["gs"].unique() if gs in gs_to_idxs for i in gs_to_idxs[gs]})
        if len(idxs) >= min_sites:
            kin_to_idxs[str(k).upper()] = idxs
    return kin_to_idxs


def main() -> int:
    meta = pd.read_csv(SL_DIR / "STATE_LIBRARY.tsv", sep="\t")
    genes = pd.read_csv(SL_DIR / "genes.tsv", sep="\t")
    gene_to_idx = {str(g).upper(): i for i, g in enumerate(genes["gene_symbol"].astype(str))}
    expr = np.load(SL_DIR / "expr_means_cpm.npy", mmap_mode="r")

    with h5py.File(H5_DIR / "D_shared.h5", "r") as f:
        site_keys_33 = [s.decode() if isinstance(s, bytes) else str(s) for s in f["site_keys"][:]]
        site_genes_33 = [s.decode() if isinstance(s, bytes) else str(s) for s in f["gene_symbols"][:]]
        D_all = f["D_shared"][:]
    with h5py.File(H5_DIR / "F0.h5", "r") as f:
        F0_all = f["F0"][:]

    # Load Y_total (prefer 133,113-site catalogue when present for Cross_Lineage_Identity KDR/FLT1 vs PDGFRB, else 33k Y_total)
    y_h5 = H5_DIR / "Y_total_133113.h5" if (H5_DIR / "Y_total_133113.h5").is_file() else (H5_DIR / "Y_total.h5")
    with h5py.File(y_h5, "r") as f:
        yk_key = "Y_total_133113" if "Y_total_133113" in f else "Y_total"
        site_keys_y = [s.decode() if isinstance(s, bytes) else str(s) for s in f["site_keys"][:]]
        site_genes_y = [s.decode() if isinstance(s, bytes) else str(s) for s in f["gene_symbols"][:]]
        Y_all = f[yk_key][:]

    ksp = pd.read_csv(KSP_PATH, sep="\t")
    kin_to_idxs_33 = _build_kin_to_idxs(site_genes_33, site_keys_33, ksp, min_sites=10)
    kin_to_idxs_y = _build_kin_to_idxs(site_genes_y, site_keys_y, ksp, min_sites=5)
    kin_to_idxs_33_5 = _build_kin_to_idxs(site_genes_33, site_keys_33, ksp, min_sites=5)

    ct = meta["cell_type"].fillna("").str.lower()

    def get_mrna_comp(idx: np.ndarray, pos_kins: Sequence[str], neg_kins: Sequence[str] = ()) -> np.ndarray:
        def _avg(kins: Sequence[str]) -> np.ndarray:
            cols = []
            for k in kins:
                ku = k.upper()
                if ku not in gene_to_idx:
                    continue
                v = np.asarray(expr[idx, gene_to_idx[ku]], dtype=np.float64)
                v = np.log2(np.clip(np.nan_to_num(v, nan=0.0), 0, None) + 1.0)
                cols.append((v - v.mean()) / (v.std() + 1e-12))
            return np.mean(cols, axis=0)
        sc = _avg(pos_kins)
        if neg_kins:
            sc = sc - _avg(neg_kins)
        return sc

    def ksea_centered_comp(M_sub: np.ndarray, kmap: Dict[str, List[int]], pos_kins: Sequence[str], neg_kins: Sequence[str] = ()) -> np.ndarray:
        Mc = (M_sub - M_sub.mean(axis=1, keepdims=True)) / (M_sub.std(axis=1, keepdims=True) + 1e-12)
        def _avg(kins: Sequence[str]) -> np.ndarray:
            cols = []
            for k in kins:
                ku = k.upper()
                if ku in kmap:
                    v = Mc[:, kmap[ku]].mean(axis=1)
                    cols.append((v - v.mean()) / (v.std() + 1e-12))
            return np.mean(cols, axis=0)
        sc = _avg(pos_kins)
        if neg_kins:
            sc = sc - _avg(neg_kins)
        return sc

    contrast_defs = [
        (
            "T/NK Lineage",
            "Within_Lineage_Activation",
            "Cytotoxic CD8+ T / NK vs Naive T (CDK6/MAPK9/MAPK10/MAPK12)",
            np.flatnonzero(ct.str.contains("natural killer|cd8-positive|cytotoxic|effector") & ~ct.str.contains("naive|regulatory|treg")),
            np.flatnonzero(ct.str.contains("naive") & ct.str.contains("t cell|thymocyte")),
            ["CDK6", "MAPK9", "MAPK10", "MAPK12"],
            [],
            "D_shared",
        ),
        (
            "Myeloid Lineage",
            "Within_Lineage_Activation",
            "Macrophage vs Monocyte (PRKAA1/PRKAA2/MAP2K2/MAPK3)",
            np.flatnonzero(ct.str.contains("macrophage")),
            np.flatnonzero(ct.str.contains("monocyte")),
            ["PRKAA1", "PRKAA2", "MAP2K2", "MAPK3"],
            [],
            "D_shared",
        ),
        (
            "Stromal Lineage",
            "Within_Lineage_Activation",
            "Myofibroblast vs Fibroblast (GSK3B/PDPK1/MAPK14)",
            np.flatnonzero(ct.str.contains("myofibroblast")),
            np.flatnonzero(ct == "fibroblast"),
            ["GSK3B", "PDPK1", "MAPK14"],
            [],
            "D_shared",
        ),
        (
            "Vascular/Stromal",
            "Cross_Lineage_Identity",
            "Vascular Endothelial vs Fibroblast/CAF (KDR/FLT1 vs PDGFRB)",
            np.flatnonzero(ct.str.contains("endothelial")),
            np.flatnonzero(ct.str.contains("fibroblast") & ~ct.str.contains("endothelial")),
            ["KDR", "FLT1"],
            ["PDGFRB"],
            "Y_total",
        ),
    ]

    rows = []
    for lin, tier, desc, p_idx, n_idx, pos_kins, neg_kins, mat_mode in contrast_defs:
        idx = np.concatenate([p_idx, n_idx])
        y = np.concatenate([np.ones(len(p_idx)), np.zeros(len(n_idx))])

        if mat_mode == "D_shared":
            s_p = ksea_centered_comp(D_all[idx], kin_to_idxs_33, pos_kins, neg_kins)
            s_f = ksea_centered_comp(F0_all[idx], kin_to_idxs_33, pos_kins, neg_kins)
        else:
            # Compute Cross_Lineage_Identity directly from Y_total / F0 / mRNA (zero copying from external table!)
            pos_use = [k for k in pos_kins if k.upper() in kin_to_idxs_y]
            neg_use = [k for k in neg_kins if k.upper() in kin_to_idxs_y]
            s_p = ksea_centered_comp(Y_all[idx], kin_to_idxs_y, pos_use, neg_use)
            pos_f = [k for k in pos_kins if k.upper() in kin_to_idxs_33_5]
            neg_f = [k for k in neg_kins if k.upper() in kin_to_idxs_33_5]
            s_f = ksea_centered_comp(F0_all[idx], kin_to_idxs_33_5, pos_f, neg_f) if (pos_f and neg_f) else np.full(len(idx), np.nan)

        s_m = get_mrna_comp(idx, pos_kins, neg_kins)
        au_p = float(roc_auc_score(y, s_p))
        au_m = float(roc_auc_score(y, s_m))
        au_f = float(roc_auc_score(y, s_f)) if np.isfinite(s_f).all() else np.nan
        cd = cohens_d(s_p[y == 1], s_p[y == 0])
        _, pval = mannwhitneyu(s_p[y == 1], s_p[y == 0], alternative="two-sided")

        ds_sh = set(meta.iloc[p_idx]["dataset_key"]) & set(meta.iloc[n_idx]["dataset_key"])
        sh_m = meta.iloc[idx]["dataset_key"].isin(ds_sh).values
        au_p_sh = float(roc_auc_score(y[sh_m], s_p[sh_m])) if (int((y[sh_m] == 1).sum()) >= 2 and int((y[sh_m] == 0).sum()) >= 2) else np.nan
        au_m_sh = float(roc_auc_score(y[sh_m], s_m[sh_m])) if (int((y[sh_m] == 1).sum()) >= 2 and int((y[sh_m] == 0).sum()) >= 2) else np.nan
        au_f_sh = float(roc_auc_score(y[sh_m], s_f[sh_m])) if (np.isfinite(s_f).all() and int((y[sh_m] == 1).sum()) >= 2 and int((y[sh_m] == 0).sum()) >= 2) else np.nan

        per_ds_p, per_ds_m = [], []
        for ds in sorted(ds_sh):
            dm = meta.iloc[idx]["dataset_key"].values == ds
            if (y[dm] == 1).sum() >= 2 and (y[dm] == 0).sum() >= 2:
                per_ds_p.append(float(roc_auc_score(y[dm], s_p[dm])))
                per_ds_m.append(float(roc_auc_score(y[dm], s_m[dm])))

        diff_ds = np.asarray(per_ds_p, dtype=np.float64) - np.asarray(per_ds_m, dtype=np.float64)
        nz_ds = diff_ds[np.abs(diff_ds) > 1e-12]
        ds_wilc_p = float(wilcoxon(nz_ds, alternative="two-sided").pvalue) if len(nz_ds) >= 3 else np.nan

        rows.append({
            "lineage": lin,
            "functional_state_contrast": desc,
            "n_pos": int(len(p_idx)),
            "n_neg": int(len(n_idx)),
            "phospho_AUROC": round(au_p, 4),
            "mRNA_AUROC": round(au_m, 4),
            "F0_AUROC": round(au_f, 4) if np.isfinite(au_f) else np.nan,
            "delta_vs_mRNA": round(au_p - au_m, 4),
            "cohens_d": round(cd, 3),
            "mannwhitney_p": float(pval),
            "contrast_tier": tier,
            "n_shared_datasets": int(len(ds_sh)),
            "shared_ds_phospho_AUROC": round(au_p_sh, 4) if np.isfinite(au_p_sh) else np.nan,
            "shared_ds_mRNA_AUROC": round(au_m_sh, 4) if np.isfinite(au_m_sh) else np.nan,
            "shared_ds_F0_AUROC": round(au_f_sh, 4) if np.isfinite(au_f_sh) else np.nan,
            "per_ds_median_phospho_AUROC": round(float(np.median(per_ds_p)), 4) if per_ds_p else np.nan,
            "per_ds_median_mRNA_AUROC": round(float(np.median(per_ds_m)), 4) if per_ds_m else np.nan,
            "n_eval_datasets_ge2": int(len(per_ds_p)),
            "dataset_wilcoxon_p_phospho_vs_mrna": ds_wilc_p,
        })

    out_df = pd.DataFrame(rows)
    out_df["bh_fdr_q_mannwhitney"] = np.round(bh_fdr(out_df["mannwhitney_p"].to_numpy()), 6)
    out_df["bh_fdr_q_dataset_wilcoxon"] = np.round(bh_fdr(out_df["dataset_wilcoxon_p_phospho_vs_mrna"].to_numpy()), 6)
    OUT_TAB = Path(__file__).resolve().parents[1] / "output/tables" / OUT_TAB_NAME
    OUT_TAB.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_TAB, sep="\t", index=False)
    print(f"Wrote {OUT_TAB} ({len(out_df)} rows, all computed directly from SC_REFERENCE_STATE_LIBRARY_14936)")
    print(out_df[["lineage", "contrast_tier", "n_pos", "n_neg", "phospho_AUROC", "mRNA_AUROC", "F0_AUROC", "delta_vs_mRNA", "cohens_d", "bh_fdr_q_mannwhitney", "per_ds_median_phospho_AUROC"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
